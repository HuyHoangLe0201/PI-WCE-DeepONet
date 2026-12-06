"""Benchmark 3: Train & evaluate Label-Free PI-WCE-DeepONet on 1D Stochastic Allen-Cahn."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from src.models import PIWCEDeepONet
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_mc_allen_cahn_1d,
)
from src.training import (
    compute_allen_cahn_wce_loss,
    mean_wasserstein_1,
    reconstruct_wce_samples,
    relative_l2_error,
)
from src.utils import load_config, resolve_device, set_seed
from src.wce import MultiIndexSet, WickTripleProduct


def normalize_ac_theta(eps: torch.Tensor, sigma: torch.Tensor, prob: dict) -> torch.Tensor:
    def _norm(val: torch.Tensor, bounds: list[float]) -> torch.Tensor:
        return 2.0 * (val - bounds[0]) / (bounds[1] - bounds[0]) - 1.0

    return torch.stack(
        [
            _norm(eps, prob["eps_range"]),
            _norm(sigma, prob["noise_amplitude_range"]),
        ],
        dim=-1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PI-WCE-DeepONet on Stochastic Allen-Cahn")
    parser.add_argument("--config", type=str, default="configs/allen_cahn.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--results-dir", type=str, default="results/milestone3_allen_cahn")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    set_seed(cfg["seed"])
    device = resolve_device(cfg.get("device", "cuda"))
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prob = cfg["problem"]
    wce_cfg = cfg["wce"]
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    e_cfg = cfg["evaluation"]

    epochs = args.epochs if args.epochs is not None else t_cfg["epochs"]
    curriculum_step = max(1, epochs // (wce_cfg["chaos_order_P"] + 3))

    m_total = wce_cfg["num_spatial_modes_Kx"] * wce_cfg["num_temporal_modes_Kt"]
    index_set = MultiIndexSet(num_modes_k=m_total, max_order_p=wce_cfg["chaos_order_P"])
    triple_product = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)

    x_sensors = torch.linspace(0.0, 1.0, m_cfg["branch_sensors"] + 1, device=device)[:-1]
    model = PIWCEDeepONet(
        branch_sensors=m_cfg["branch_sensors"],
        param_dim=2,
        chaos_feat_dim=chaos_feats.shape[-1],
        branch_hidden_dims=m_cfg["branch_hidden_dims"],
        trunk_hidden_dims=m_cfg["trunk_hidden_dims"],
        chaos_embed_dims=m_cfg["chaos_embed_dims"],
        latent_dim_r=m_cfg["latent_dim_r"],
        activation=m_cfg["activation"],
        periodic_x=True,
        hard_ic_higher_modes=True,
        hard_ic_mode0=True,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=t_cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=t_cfg["learning_rate"] * 0.05
    )

    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    n_x_col = t_cfg["collocation_x"]
    n_t_col = t_cfg["collocation_t"]
    batch_size = t_cfg["batch_size_functions"]

    t0 = time.perf_counter()
    pbar = tqdm(range(1, epochs + 1), desc="PI-WCE-DeepONet (Allen-Cahn)")
    for epoch in pbar:
        model.train()
        active_order = min(wce_cfg["chaos_order_P"], (epoch - 1) // curriculum_step)
        active_end = index_set.order_end[active_order]

        dx = 1.0 / n_x_col
        x_shift = torch.rand(1, device=device, generator=gen) * dx
        x_col = (torch.linspace(0.0, 1.0 - dx, n_x_col, device=device) + x_shift) % 1.0
        t_col = torch.linspace(0.0, prob["domain_t"][1], n_t_col, device=device)

        c0 = torch.empty((batch_size, 1), device=device).uniform_(-0.3, 0.3, generator=gen)
        u0_s = c0.expand(batch_size, x_sensors.numel()).clone()
        u0_c = c0.expand(batch_size, x_col.numel()).clone()
        for k in range(1, 3):
            a_k = torch.empty((batch_size, 1), device=device).uniform_(-0.5, 0.5, generator=gen) / k
            b_k = torch.empty((batch_size, 1), device=device).uniform_(-0.5, 0.5, generator=gen) / k
            u0_s = u0_s + a_k * torch.cos(2.0 * torch.pi * k * x_sensors.unsqueeze(0)) + b_k * torch.sin(2.0 * torch.pi * k * x_sensors.unsqueeze(0))
            u0_c = u0_c + a_k * torch.cos(2.0 * torch.pi * k * x_col.unsqueeze(0)) + b_k * torch.sin(2.0 * torch.pi * k * x_col.unsqueeze(0))

        eps = torch.empty(batch_size, device=device).uniform_(*prob["eps_range"], generator=gen)
        sigma = torch.empty(batch_size, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
        theta_norm = normalize_ac_theta(eps, sigma, prob)

        optimizer.zero_grad()
        pred = model(
            u0_sensors=u0_s,
            theta_norm=theta_norm,
            x_grid=x_col,
            t_grid=t_col,
            chaos_feats=chaos_feats,
            return_derivs=True,
            active_modes_end=active_end,
            noise_amp=sigma,
            chaos_orders=index_set.orders,
        )
        losses = compute_allen_cahn_wce_loss(
            pred=pred,
            u0_col=u0_c,
            eps=eps,
            sigma=sigma,
            x_grid=x_col,
            t_grid=t_col,
            index_set=index_set,
            triple_product=triple_product,
            num_modes_kx=wce_cfg["num_spatial_modes_Kx"],
            num_modes_kt=wce_cfg["num_temporal_modes_Kt"],
            active_order=active_order,
            noise_type=prob["noise_type"],
            lambda_ic=t_cfg["lambda_ic"],
            t_max=prob["domain_t"][1],
        )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if epoch % max(1, epochs // 15) == 0 or epoch == epochs:
            pbar.set_postfix(ord=active_order, pde=f"{losses['pde'].item():.2e}")

    train_sec = time.perf_counter() - t0
    model.eval()
    t_eval = torch.linspace(0.0, prob["domain_t"][1], 21, device=device)
    eval_gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 777)

    test_cases = [
        {"name": "In-Distribution", "eps": 0.08, "sigma": 0.12},
        {"name": "OOD-HighNoise", "eps": 0.06, "sigma": 0.28},
    ]
    eval_results = []
    for idx_c, tc in enumerate(test_cases):
        u0_eval = sample_periodic_initial_conditions(1, x_sensors, num_harmonics=2, generator=eval_gen).squeeze(0) - 0.5
        eps_t = torch.tensor([tc["eps"]], device=device)
        sig_t = torch.tensor([tc["sigma"]], device=device)
        theta_t = normalize_ac_theta(eps_t, sig_t, prob)

        t_inf0 = time.perf_counter()
        with torch.no_grad():
            u_modes = model(
                u0_sensors=u0_eval.unsqueeze(0),
                theta_norm=theta_t,
                x_grid=x_sensors,
                t_grid=t_eval,
                chaos_feats=chaos_feats,
                return_derivs=False,
                noise_amp=sig_t,
                chaos_orders=index_set.orders,
            )["u"].squeeze(0)
        inf_sec = time.perf_counter() - t_inf0

        mc_ref = solve_mc_allen_cahn_1d(
            u0=u0_eval,
            t_eval=t_eval,
            eps=tc["eps"],
            sigma=tc["sigma"],
            num_modes_kx=wce_cfg["num_spatial_modes_Kx"],
            noise_type=prob["noise_type"],
            num_samples=e_cfg["mc_samples_reference"],
            dt=e_cfg["dt_reference"],
            seed=cfg["seed"] + 3000 + idx_c,
        )
        mean_p, var_p = compute_wce_statistics(u_modes)
        samples_p = reconstruct_wce_samples(
            u_modes[:, :, -1], index_set, num_samples=mc_ref["samples_final"].shape[0]
        )
        w1 = mean_wasserstein_1(
            samples_p.detach().cpu().numpy(),
            mc_ref["samples_final"].detach().cpu().numpy(),
        )
        eval_results.append({
            "regime": tc["name"],
            "params": tc,
            "rel_l2_mean": relative_l2_error(mean_p, mc_ref["mean"]),
            "rel_l2_var": relative_l2_error(var_p, mc_ref["var"]),
            "wasserstein_1": w1,
            "speedup": float(mc_ref["elapsed_sec"]) / max(inf_sec, 1e-9),
        })

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"device": str(device), "train_sec": train_sec, "eval_results": eval_results}, f, indent=2)
    torch.save(model.state_dict(), out_dir / "checkpoint.pt")
    for res in eval_results:
        print(
            f"[{res['regime']}] relL2(E[u])={res['rel_l2_mean']:.4f}, "
            f"relL2(Var[u])={res['rel_l2_var']:.4f}, W1={res['wasserstein_1']:.4f}, "
            f"Speedup={res['speedup']:.1f}x"
        )


if __name__ == "__main__":
    main()
