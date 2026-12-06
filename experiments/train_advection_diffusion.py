"""Milestone 1: Train & evaluate PI-WCE-DeepONet on 1D Stochastic Advection-Diffusion."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
})

from src.models import PIWCEDeepONet
from src.solvers import (
    sample_periodic_initial_conditions,
    solve_exact_wce_advection_diffusion,
    solve_mc_advection_diffusion,
)
from src.training import (
    compute_advection_diffusion_wce_loss,
    evaluate_prediction_vs_reference,
)
from src.utils import load_config, resolve_device, set_seed
from src.wce import MultiIndexSet


def normalize_theta(
    v: torch.Tensor,
    nu: torch.Tensor,
    sigma: torch.Tensor,
    cfg_prob: dict,
) -> torch.Tensor:
    """Normalize (v, nu, sigma) to [-1, 1]^3 using config parameter ranges."""
    def _norm(val: torch.Tensor, bounds: list[float]) -> torch.Tensor:
        lo, hi = bounds[0], bounds[1]
        return 2.0 * (val - lo) / (hi - lo) - 1.0

    return torch.stack(
        [
            _norm(v, cfg_prob["advection_range"]),
            _norm(nu, cfg_prob["diffusion_range"]),
            _norm(sigma, cfg_prob["noise_amplitude_range"]),
        ],
        dim=-1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PI-WCE-DeepONet (Benchmark 1)")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    parser.add_argument("--results-dir", type=str, default="results/milestone1")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    set_seed(cfg["seed"])
    device = resolve_device(cfg.get("device", "cuda"))
    print(f"Using device: {device}")

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prob = cfg["problem"]
    wce_cfg = cfg["wce"]
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    e_cfg = cfg["evaluation"]

    epochs = args.epochs if args.epochs is not None else t_cfg["epochs"]
    curriculum_step = wce_cfg["curriculum_epochs_per_order"]
    if args.epochs is not None:
        # Scale curriculum proportionally when overriding epochs for quick runs
        curriculum_step = max(1, epochs // (wce_cfg["chaos_order_P"] + 3))

    index_set = MultiIndexSet(
        num_modes_k=wce_cfg["num_noise_modes_K"],
        max_order_p=wce_cfg["chaos_order_P"],
    )
    chaos_feats = index_set.features(device=device)

    x_sensors = torch.linspace(
        prob["domain_x"][0], prob["domain_x"][1], m_cfg["branch_sensors"] + 1, device=device
    )[:-1]

    model = PIWCEDeepONet(
        branch_sensors=m_cfg["branch_sensors"],
        param_dim=3,
        chaos_feat_dim=chaos_feats.shape[-1],
        branch_hidden_dims=m_cfg["branch_hidden_dims"],
        trunk_hidden_dims=m_cfg["trunk_hidden_dims"],
        chaos_embed_dims=m_cfg["chaos_embed_dims"],
        latent_dim_r=m_cfg["latent_dim_r"],
        activation=m_cfg["activation"],
        periodic_x=True,
        hard_ic_higher_modes=True,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=t_cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=t_cfg["learning_rate"] * 0.05
    )

    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    n_x_col = t_cfg["collocation_x"]
    n_t_col = t_cfg["collocation_t"]
    batch_size = t_cfg["batch_size_functions"]

    history = []
    t_train_start = time.perf_counter()
    pbar = tqdm(range(1, epochs + 1), desc="Training PI-WCE-DeepONet")
    for epoch in pbar:
        model.train()
        active_order = min(wce_cfg["chaos_order_P"], (epoch - 1) // curriculum_step)
        active_end = index_set.order_end[active_order]

        # Sample collocation grids (periodic uniform + random shift for x, stratified for t)
        if t_cfg.get("chaos_aware_sampling", True):
            dx = 1.0 / n_x_col
            x_shift = torch.rand(1, device=device, generator=gen) * dx
            x_col = (torch.linspace(0.0, 1.0 - dx, n_x_col, device=device) + x_shift) % 1.0
            t_edges = torch.linspace(0.0, prob["domain_t"][1], n_t_col, device=device)
            t_col = t_edges.clone()
            dt_col = prob["domain_t"][1] / max(n_t_col - 1, 1)
            t_col[1:-1] = t_col[1:-1] + (
                torch.rand(n_t_col - 2, device=device, generator=gen) - 0.5
            ) * 0.5 * dt_col
        else:
            x_col = torch.linspace(0.0, 1.0, n_x_col + 1, device=device)[:-1]
            t_col = torch.linspace(0.0, prob["domain_t"][1], n_t_col, device=device)

        u0_sensors = sample_periodic_initial_conditions(batch_size, x_sensors, generator=gen)
        # Evaluate same IC on x_col via periodic Fourier interpolation or direct sampling:
        # Here we sample Fourier coefficients and evaluate on both x_sensors and x_col!
        # Let's use a shared helper inline for exact consistency between x_sensors and x_col.
        c0 = torch.empty((batch_size, 1), device=device).uniform_(0.5, 1.5, generator=gen)
        u0_sens = c0.expand(batch_size, x_sensors.numel()).clone()
        u0_col = c0.expand(batch_size, x_col.numel()).clone()
        for k in range(1, 4):
            a_k = torch.empty((batch_size, 1), device=device).uniform_(-0.5, 0.5, generator=gen) / k
            b_k = torch.empty((batch_size, 1), device=device).uniform_(-0.5, 0.5, generator=gen) / k
            ang_s = 2.0 * torch.pi * k * x_sensors.unsqueeze(0)
            ang_c = 2.0 * torch.pi * k * x_col.unsqueeze(0)
            u0_sens = u0_sens + a_k * torch.cos(ang_s) + b_k * torch.sin(ang_s)
            u0_col = u0_col + a_k * torch.cos(ang_c) + b_k * torch.sin(ang_c)

        v = torch.empty(batch_size, device=device).uniform_(*prob["advection_range"], generator=gen)
        nu = torch.empty(batch_size, device=device).uniform_(*prob["diffusion_range"], generator=gen)
        sigma = torch.empty(batch_size, device=device).uniform_(
            *prob["noise_amplitude_range"], generator=gen
        )
        theta_norm = normalize_theta(v, nu, sigma, prob)

        optimizer.zero_grad()
        pred = model(
            u0_sensors=u0_sens,
            theta_norm=theta_norm,
            x_grid=x_col,
            t_grid=t_col,
            chaos_feats=chaos_feats,
            return_derivs=True,
            active_modes_end=active_end,
            noise_amp=sigma,
            chaos_orders=index_set.orders,
        )
        losses = compute_advection_diffusion_wce_loss(
            pred=pred,
            u0_col=u0_col,
            v=v,
            nu=nu,
            sigma=sigma,
            t_grid=t_col,
            index_set=index_set,
            active_order=active_order,
            lambda_ic=t_cfg["lambda_ic"],
            t_max=prob["domain_t"][1],
        )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if epoch % max(1, epochs // 20) == 0 or epoch == epochs:
            rec = {
                "epoch": epoch,
                "active_order": active_order,
                "total": float(losses["total"].item()),
                "pde": float(losses["pde"].item()),
                "ic": float(losses["ic"].item()),
            }
            history.append(rec)
            pbar.set_postfix(
                ord=active_order,
                loss=f"{rec['total']:.2e}",
                pde=f"{rec['pde']:.2e}",
                ic=f"{rec['ic']:.2e}",
            )

    train_wall_sec = time.perf_counter() - t_train_start

    # --- Evaluation on unseen test cases ---
    model.eval()
    x_eval = torch.linspace(0.0, 1.0, 65, device=device)[:-1]
    t_eval = torch.linspace(0.0, prob["domain_t"][1], 21, device=device)

    test_cases = [
        {"v": 0.6, "nu": 0.05, "sigma": 0.20},
        {"v": 0.9, "nu": 0.03, "sigma": 0.28},
    ]
    eval_results = []
    u0_test_list = []
    for idx_case, tc in enumerate(test_cases):
        u0_eval = sample_periodic_initial_conditions(1, x_eval, generator=gen).squeeze(0)
        u0_test_list.append(u0_eval)
        v_t = torch.tensor([tc["v"]], device=device)
        nu_t = torch.tensor([tc["nu"]], device=device)
        sig_t = torch.tensor([tc["sigma"]], device=device)
        theta_t = normalize_theta(v_t, nu_t, sig_t, prob)

        t_inf0 = time.perf_counter()
        with torch.no_grad():
            pred_out = model(
                u0_sensors=u0_eval.unsqueeze(0),
                theta_norm=theta_t,
                x_grid=x_eval,
                t_grid=t_eval,
                chaos_feats=chaos_feats,
                return_derivs=False,
                noise_amp=sig_t,
                chaos_orders=index_set.orders,
            )
        inf_sec = time.perf_counter() - t_inf0
        u_modes_pred = pred_out["u"].squeeze(0)

        u_modes_exact = solve_exact_wce_advection_diffusion(
            u0=u0_eval.unsqueeze(0),
            t_grid=t_eval,
            v=v_t,
            nu=nu_t,
            sigma=sig_t,
            index_set=index_set,
            t_max=prob["domain_t"][1],
        ).squeeze(0)

        mc_ref = solve_mc_advection_diffusion(
            u0=u0_eval,
            t_eval=t_eval,
            v=tc["v"],
            nu=tc["nu"],
            sigma=tc["sigma"],
            num_samples=e_cfg["mc_samples_reference"],
            dt=e_cfg["dt_reference"],
            seed=cfg["seed"] + idx_case + 1,
        )

        metrics = evaluate_prediction_vs_reference(
            u_modes_pred, u_modes_exact, mc_ref, index_set
        )
        metrics["inference_sec"] = inf_sec
        metrics["mc_sec"] = float(mc_ref["elapsed_sec"])
        metrics["speedup"] = float(mc_ref["elapsed_sec"]) / max(inf_sec, 1e-9)
        metrics["params"] = tc
        eval_results.append(metrics)

        if idx_case == 0:
            # Save comparison plot at t = T for first test case
            fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
            x_np = x_eval.cpu().numpy()
            axes[0].plot(x_np, mc_ref["mean"][:, -1].cpu().numpy(), "k-", lw=2, label="MC (10k)")
            axes[0].plot(x_np, u_modes_exact[0, :, -1].cpu().numpy(), "b--", lw=2, label="Exact WCE")
            axes[0].plot(x_np, u_modes_pred[0, :, -1].cpu().numpy(), "r:", lw=2.5, label="PI-WCE-DeepONet")
            axes[0].set_title(f"Mean E[u(x, T=1)] (sigma={tc['sigma']})")
            axes[0].set_xlabel("x")
            axes[0].legend()

            var_pred = (u_modes_pred[1:] ** 2).sum(dim=0)[:, -1].cpu().numpy()
            var_exact = (u_modes_exact[1:] ** 2).sum(dim=0)[:, -1].cpu().numpy()
            axes[1].plot(x_np, mc_ref["var"][:, -1].cpu().numpy(), "k-", lw=2, label="MC (10k)")
            axes[1].plot(x_np, var_exact, "b--", lw=2, label="Exact WCE")
            axes[1].plot(x_np, var_pred, "r:", lw=2.5, label="PI-WCE-DeepONet")
            axes[1].set_title(f"Variance Var[u(x, T=1)] (sigma={tc['sigma']})")
            axes[1].set_xlabel("x")
            axes[1].legend()

            plt.tight_layout()
            plt.savefig(out_dir / "benchmark1_comparison.pdf", bbox_inches="tight")
            plt.savefig(out_dir / "benchmark1_comparison.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

    summary = {
        "device": str(device),
        "epochs": epochs,
        "train_wall_sec": train_wall_sec,
        "config": cfg,
        "history": history,
        "eval_results": eval_results,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    torch.save(model.state_dict(), out_dir / "checkpoint.pt")
    print(f"Saved results to {out_dir}")
    for i, res in enumerate(eval_results):
        print(
            f"[Test {i}] relL2(E[u])={res['rel_l2_mean_vs_exact']:.4f}, "
            f"relL2(Var[u])={res['rel_l2_var_vs_exact']:.4f}, "
            f"W1={res['wasserstein_1_final']:.4f}, "
            f"Speedup={res['speedup']:.1f}x"
        )


if __name__ == "__main__":
    main()
