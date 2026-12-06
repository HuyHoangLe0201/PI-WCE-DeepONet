"""Milestone 2: 1D Stochastic Burgers with space-time white noise.

Compares Label-Free PI-WCE-DeepONet (0 MC labels) against a Data-Driven WCE-NO
baseline (Expanding the Chaos style) on both In-Distribution and OOD noise regimes.
"""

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
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_mc_burgers_1d,
)
from src.training import (
    compute_burgers_wce_loss,
    mean_wasserstein_1,
    reconstruct_wce_samples,
    relative_l2_error,
)
from src.utils import load_config, resolve_device, set_seed
from src.wce import MultiIndexSet, WickTripleProduct


def normalize_burgers_theta(
    nu: torch.Tensor, sigma: torch.Tensor, prob: dict
) -> torch.Tensor:
    def _norm(val: torch.Tensor, bounds: list[float]) -> torch.Tensor:
        return 2.0 * (val - bounds[0]) / (bounds[1] - bounds[0]) - 1.0

    return torch.stack(
        [
            _norm(nu, prob["viscosity_range"]),
            _norm(sigma, prob["noise_amplitude_range"]),
        ],
        dim=-1,
    )


def sample_ic_pair(
    batch_size: int,
    x_sensors: torch.Tensor,
    x_col: torch.Tensor,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = x_sensors.device
    c0 = torch.empty((batch_size, 1), device=device).uniform_(0.3, 0.8, generator=gen)
    u0_s = c0.expand(batch_size, x_sensors.numel()).clone()
    u0_c = c0.expand(batch_size, x_col.numel()).clone()
    for k in range(1, 3):
        a_k = torch.empty((batch_size, 1), device=device).uniform_(-0.35, 0.35, generator=gen) / k
        b_k = torch.empty((batch_size, 1), device=device).uniform_(-0.35, 0.35, generator=gen) / k
        ang_s = 2.0 * torch.pi * k * x_sensors.unsqueeze(0)
        ang_c = 2.0 * torch.pi * k * x_col.unsqueeze(0)
        u0_s = u0_s + a_k * torch.cos(ang_s) + b_k * torch.sin(ang_s)
        u0_c = u0_c + a_k * torch.cos(ang_c) + b_k * torch.sin(ang_c)
    return u0_s, u0_c


def build_model(m_cfg: dict, chaos_feat_dim: int, device: torch.device) -> PIWCEDeepONet:
    return PIWCEDeepONet(
        branch_sensors=m_cfg["branch_sensors"],
        param_dim=2,
        chaos_feat_dim=chaos_feat_dim,
        branch_hidden_dims=m_cfg["branch_hidden_dims"],
        trunk_hidden_dims=m_cfg["trunk_hidden_dims"],
        chaos_embed_dims=m_cfg["chaos_embed_dims"],
        latent_dim_r=m_cfg["latent_dim_r"],
        activation=m_cfg["activation"],
        periodic_x=True,
        hard_ic_higher_modes=True,
        hard_ic_mode0=True,
    ).to(device)


def train_pi_wce_deeponet(
    cfg: dict,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    x_sensors: torch.Tensor,
    chaos_feats: torch.Tensor,
    device: torch.device,
    epochs: int,
) -> tuple[PIWCEDeepONet, float]:
    prob = cfg["problem"]
    wce_cfg = cfg["wce"]
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    model = build_model(m_cfg, chaos_feats.shape[-1], device)
    optimizer = torch.optim.Adam(model.parameters(), lr=t_cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=t_cfg["learning_rate"] * 0.05
    )

    curriculum_step = max(1, epochs // (wce_cfg["chaos_order_P"] + 3))
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    n_x_col = t_cfg["collocation_x"]
    n_t_col = t_cfg["collocation_t"]
    batch_size = t_cfg["batch_size_functions"]

    t0 = time.perf_counter()
    pbar = tqdm(range(1, epochs + 1), desc="PI-WCE-DeepONet (Label-Free)")
    for epoch in pbar:
        model.train()
        active_order = min(wce_cfg["chaos_order_P"], (epoch - 1) // curriculum_step)
        active_end = index_set.order_end[active_order]

        dx = 1.0 / n_x_col
        x_shift = torch.rand(1, device=device, generator=gen) * dx
        x_col = (torch.linspace(0.0, 1.0 - dx, n_x_col, device=device) + x_shift) % 1.0
        t_col = torch.linspace(0.0, prob["domain_t"][1], n_t_col, device=device)

        u0_s, u0_c = sample_ic_pair(batch_size, x_sensors, x_col, gen)
        nu = torch.empty(batch_size, device=device).uniform_(*prob["viscosity_range"], generator=gen)
        sigma = torch.empty(batch_size, device=device).uniform_(
            *prob["noise_amplitude_range"], generator=gen
        )
        theta_norm = normalize_burgers_theta(nu, sigma, prob)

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
        losses = compute_burgers_wce_loss(
            pred=pred,
            u0_col=u0_c,
            nu=nu,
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

    return model, time.perf_counter() - t0


def train_wceno_baseline(
    cfg: dict,
    index_set: MultiIndexSet,
    x_sensors: torch.Tensor,
    chaos_feats: torch.Tensor,
    device: torch.device,
    epochs: int,
) -> tuple[PIWCEDeepONet, float]:
    """Data-driven WCE-NO baseline supervised on a limited set of MC trajectories."""
    prob = cfg["problem"]
    wce_cfg = cfg["wce"]
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    n_cases = t_cfg["wceno_train_cases"]
    n_mc = t_cfg["wceno_mc_samples"]
    t_data = torch.linspace(0.0, prob["domain_t"][1], 11, device=device)

    gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 999)
    u0_train = sample_periodic_initial_conditions(n_cases, x_sensors, num_harmonics=2, generator=gen)
    nu_train = torch.empty(n_cases, device=device).uniform_(*prob["viscosity_range"], generator=gen)
    sig_train = torch.empty(n_cases, device=device).uniform_(
        *prob["noise_amplitude_range"], generator=gen
    )

    t_data_gen0 = time.perf_counter()
    mean_targets, var_targets = [], []
    for i in tqdm(range(n_cases), desc=f"Generating {n_cases} MC labels for WCE-NO"):
        mc = solve_mc_burgers_1d(
            u0=u0_train[i],
            t_eval=t_data,
            nu=float(nu_train[i].item()),
            sigma=float(sig_train[i].item()),
            num_modes_kx=wce_cfg["num_spatial_modes_Kx"],
            noise_type=prob["noise_type"],
            num_samples=n_mc,
            dt=cfg["evaluation"]["dt_reference"],
            seed=cfg["seed"] + 1000 + i,
        )
        mean_targets.append(mc["mean"])
        var_targets.append(mc["var"])
    data_gen_sec = time.perf_counter() - t_data_gen0

    mean_tgt = torch.stack(mean_targets, dim=0)  # (N_cases, N_x, N_t)
    var_tgt = torch.stack(var_targets, dim=0)
    theta_train = normalize_burgers_theta(nu_train, sig_train, prob)

    model = build_model(m_cfg, chaos_feats.shape[-1], device)
    optimizer = torch.optim.Adam(model.parameters(), lr=t_cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=t_cfg["learning_rate"] * 0.05
    )

    t0 = time.perf_counter()
    for _ in tqdm(range(1, epochs + 1), desc="WCE-NO Baseline (Supervised)"):
        model.train()
        optimizer.zero_grad()
        pred = model(
            u0_sensors=u0_train,
            theta_norm=theta_train,
            x_grid=x_sensors,
            t_grid=t_data,
            chaos_feats=chaos_feats,
            return_derivs=False,
            noise_amp=sig_train,
            chaos_orders=index_set.orders,
        )["u"]
        mean_p, var_p = compute_wce_statistics(pred)
        loss = ((mean_p - mean_tgt) ** 2).mean() + 10.0 * ((var_p - var_tgt) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

    return model, data_gen_sec + (time.perf_counter() - t0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & Compare on 1D Stochastic Burgers")
    parser.add_argument("--config", type=str, default="configs/burgers.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--results-dir", type=str, default="results/milestone2_burgers")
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

    m_total = wce_cfg["num_spatial_modes_Kx"] * wce_cfg["num_temporal_modes_Kt"]
    index_set = MultiIndexSet(num_modes_k=m_total, max_order_p=wce_cfg["chaos_order_P"])
    triple_product = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)
    print(f"Device: {device} | Space-Time modes M={m_total} | WCE modes J={index_set.num_indices}")

    x_sensors = torch.linspace(0.0, 1.0, m_cfg["branch_sensors"] + 1, device=device)[:-1]
    pi_epochs = args.epochs if args.epochs is not None else t_cfg["epochs"]
    wceno_epochs = max(100, pi_epochs // 2) if args.epochs is not None else t_cfg["wceno_epochs"]

    pi_model, pi_sec = train_pi_wce_deeponet(
        cfg, index_set, triple_product, x_sensors, chaos_feats, device, pi_epochs
    )
    wceno_model, wceno_sec = train_wceno_baseline(
        cfg, index_set, x_sensors, chaos_feats, device, wceno_epochs
    )

    # Evaluate In-Distribution and OOD Extrapolation
    pi_model.eval()
    wceno_model.eval()
    t_eval = torch.linspace(0.0, prob["domain_t"][1], 21, device=device)
    eval_gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 555)

    test_suite = [
        {"name": "In-Distribution", "nu": 0.04, "sigma": 0.15},
        {"name": "OOD-HighNoise", "nu": 0.03, "sigma": 0.30},
    ]

    comparison = []
    for idx_case, tc in enumerate(test_suite):
        u0_eval = sample_periodic_initial_conditions(1, x_sensors, num_harmonics=2, generator=eval_gen).squeeze(0)
        nu_t = torch.tensor([tc["nu"]], device=device)
        sig_t = torch.tensor([tc["sigma"]], device=device)
        theta_t = normalize_burgers_theta(nu_t, sig_t, prob)

        mc_ref = solve_mc_burgers_1d(
            u0=u0_eval,
            t_eval=t_eval,
            nu=tc["nu"],
            sigma=tc["sigma"],
            num_modes_kx=wce_cfg["num_spatial_modes_Kx"],
            noise_type=prob["noise_type"],
            num_samples=e_cfg["mc_samples_reference"],
            dt=e_cfg["dt_reference"],
            seed=cfg["seed"] + 2000 + idx_case,
        )

        row = {"regime": tc["name"], "params": tc, "mc_sec": float(mc_ref["elapsed_sec"])}
        for label, mdl in [("pi_wce_deeponet", pi_model), ("wceno_baseline", wceno_model)]:
            t_inf0 = time.perf_counter()
            with torch.no_grad():
                u_modes = mdl(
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
            mean_p, var_p = compute_wce_statistics(u_modes)
            samples_p = reconstruct_wce_samples(
                u_modes[:, :, -1], index_set, num_samples=mc_ref["samples_final"].shape[0]
            )
            w1 = mean_wasserstein_1(
                samples_p.detach().cpu().numpy(),
                mc_ref["samples_final"].detach().cpu().numpy(),
            )
            row[label] = {
                "rel_l2_mean": relative_l2_error(mean_p, mc_ref["mean"]),
                "rel_l2_var": relative_l2_error(var_p, mc_ref["var"]),
                "wasserstein_1": w1,
                "speedup": float(mc_ref["elapsed_sec"]) / max(inf_sec, 1e-9),
            }
        comparison.append(row)

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    x_np = x_sensors.cpu().numpy()
    for col_idx, tc in enumerate(test_suite):
        u0_eval = sample_periodic_initial_conditions(
            1, x_sensors, num_harmonics=2,
            generator=torch.Generator(device=device).manual_seed(cfg["seed"] + 555 + col_idx * 0)
        )
        # Re-use comparison summary print; plot final variance for OOD vs ID
        axes[col_idx].bar(
            ["PI-WCE-DeepONet\n(Label-Free)", "WCE-NO\n(16 MC cases)"],
            [
                comparison[col_idx]["pi_wce_deeponet"]["rel_l2_mean"],
                comparison[col_idx]["wceno_baseline"]["rel_l2_mean"],
            ],
            color=["#2563eb", "#f97316"],
        )
        axes[col_idx].set_ylabel("Relative L2 Error of E[u]")
        axes[col_idx].set_title(f"{tc['name']} (sigma={tc['sigma']})")
    plt.tight_layout()
    plt.savefig(out_dir / "burgers_comparison.pdf", bbox_inches="tight")
    plt.savefig(out_dir / "burgers_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    out_payload = {
        "device": str(device),
        "num_spacetime_modes_M": m_total,
        "num_wce_modes_J": index_set.num_indices,
        "pi_train_sec": pi_sec,
        "wceno_total_sec": wceno_sec,
        "comparison": comparison,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    torch.save(pi_model.state_dict(), out_dir / "checkpoint.pt")

    for row in comparison:
        pi_r = row["pi_wce_deeponet"]
        no_r = row["wceno_baseline"]
        print(
            f"[{row['regime']}] PI-WCE: meanL2={pi_r['rel_l2_mean']:.4f}, varL2={pi_r['rel_l2_var']:.4f}, W1={pi_r['wasserstein_1']:.4f} | "
            f"WCE-NO: meanL2={no_r['rel_l2_mean']:.4f}, varL2={no_r['rel_l2_var']:.4f}, W1={no_r['wasserstein_1']:.4f}"
        )


if __name__ == "__main__":
    main()
