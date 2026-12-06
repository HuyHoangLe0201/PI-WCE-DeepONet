"""Ablation study on Benchmark 1: Full vs. No-Curriculum vs. Soft-IC."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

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
from experiments.train_advection_diffusion import normalize_theta


def run_variant(
    name: str,
    cfg: dict,
    epochs: int,
    use_curriculum: bool,
    use_hard_ic: bool,
    device: torch.device,
) -> dict:
    set_seed(cfg["seed"])
    prob = cfg["problem"]
    wce_cfg = cfg["wce"]
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    index_set = MultiIndexSet(wce_cfg["num_noise_modes_K"], wce_cfg["chaos_order_P"])
    chaos_feats = index_set.features(device=device)
    x_sensors = torch.linspace(0.0, 1.0, m_cfg["branch_sensors"] + 1, device=device)[:-1]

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
        hard_ic_higher_modes=use_hard_ic,
        hard_ic_mode0=use_hard_ic,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=t_cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=t_cfg["learning_rate"] * 0.05
    )
    curriculum_step = max(1, epochs // (wce_cfg["chaos_order_P"] + 3))
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    n_x, n_t, bs = t_cfg["collocation_x"], t_cfg["collocation_t"], t_cfg["batch_size_functions"]

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        active_order = (
            min(wce_cfg["chaos_order_P"], (epoch - 1) // curriculum_step)
            if use_curriculum
            else wce_cfg["chaos_order_P"]
        )
        active_end = index_set.order_end[active_order]

        x_col = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
        t_col = torch.linspace(0.0, 1.0, n_t, device=device)
        u0 = sample_periodic_initial_conditions(bs, x_sensors, generator=gen)
        v = torch.empty(bs, device=device).uniform_(*prob["advection_range"], generator=gen)
        nu = torch.empty(bs, device=device).uniform_(*prob["diffusion_range"], generator=gen)
        sigma = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
        theta = normalize_theta(v, nu, sigma, prob)

        optimizer.zero_grad()
        pred = model(
            u0_sensors=u0,
            theta_norm=theta,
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
            u0_col=u0,
            v=v,
            nu=nu,
            sigma=sigma,
            t_grid=t_col,
            index_set=index_set,
            active_order=active_order,
            lambda_ic=t_cfg["lambda_ic"],
        )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
    train_sec = time.perf_counter() - t0

    model.eval()
    x_eval = torch.linspace(0.0, 1.0, 65, device=device)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21, device=device)
    u0_eval = sample_periodic_initial_conditions(1, x_eval, generator=gen).squeeze(0)
    v_t, nu_t, sig_t = torch.tensor([0.6], device=device), torch.tensor([0.05], device=device), torch.tensor([0.20], device=device)
    with torch.no_grad():
        u_pred = model(
            u0_eval.unsqueeze(0),
            normalize_theta(v_t, nu_t, sig_t, prob),
            x_eval,
            t_eval,
            chaos_feats,
            return_derivs=False,
            noise_amp=sig_t,
            chaos_orders=index_set.orders,
        )["u"].squeeze(0)
    u_exact = solve_exact_wce_advection_diffusion(u0_eval.unsqueeze(0), t_eval, v_t, nu_t, sig_t, index_set).squeeze(0)
    mc_ref = solve_mc_advection_diffusion(u0_eval, t_eval, 0.6, 0.05, 0.20, num_samples=2000, dt=0.002, seed=42)
    metrics = evaluate_prediction_vs_reference(u_pred, u_exact, mc_ref, index_set)
    metrics["variant"] = name
    metrics["train_sec"] = train_sec
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--results-dir", type=str, default="results/ablation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.get("device", "cuda"))
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = [
        ("Full PI-WCE-DeepONet", True, True),
        ("No Curriculum", False, True),
        ("Soft IC Only", True, False),
    ]
    results = []
    for name, curr, hard_ic in variants:
        res = run_variant(name, cfg, args.epochs, curr, hard_ic, device)
        results.append(res)
        print(
            f"[{name}] relL2(E[u])={res['rel_l2_mean_vs_exact']:.4f}, "
            f"relL2(Var[u])={res['rel_l2_var_vs_exact']:.4f}, "
            f"W1={res['wasserstein_1_final']:.4f}"
        )

    with open(out_dir / "ablation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
