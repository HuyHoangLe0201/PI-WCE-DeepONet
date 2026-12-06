"""Baseline evaluation: Vanilla PI-DeepONet + Karhunen-Loeve on 1D Stochastic Burgers."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm

from src.models.vanilla_kl_deeponet import VanillaKLPIDeepONet
from src.solvers import sample_periodic_initial_conditions, solve_mc_burgers_1d
from src.training import mean_wasserstein_1, relative_l2_error
from src.utils import load_config, resolve_device, set_seed
from src.wce import eval_spacetime_basis
from experiments.train_burgers_and_compare import normalize_burgers_theta, sample_ic_pair


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Vanilla KL-PI-DeepONet on Burgers")
    parser.add_argument("--config", type=str, default="configs/burgers.yaml")
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--results-dir", type=str, default="results/q1_kl_baseline")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = resolve_device(cfg.get("device", "cuda"))
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prob = cfg["problem"]
    wce_cfg = cfg["wce"]
    m_cfg = cfg["model"]
    kx = wce_cfg["num_spatial_modes_Kx"]
    kt = wce_cfg["num_temporal_modes_Kt"]
    m_total = kx * kt

    x_sensors = torch.linspace(0.0, 1.0, m_cfg["branch_sensors"] + 1, device=device)[:-1]
    model = VanillaKLPIDeepONet(
        branch_sensors=m_cfg["branch_sensors"],
        param_dim=2,
        kl_dim_m=m_total,
        hidden_dims=[128, 128, 128],
        latent_dim_r=64,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=5e-5)

    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    bs = 16
    n_pts = 512

    t0 = time.perf_counter()
    for _ in tqdm(range(1, args.epochs + 1), desc="Vanilla KL-PI-DeepONet"):
        model.train()
        u0_s, _ = sample_ic_pair(bs, x_sensors, x_sensors, gen)
        nu = torch.empty(bs, device=device).uniform_(*prob["viscosity_range"], generator=gen)
        sigma = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
        theta = normalize_burgers_theta(nu, sigma, prob)
        xi = torch.randn((bs, m_total), device=device, generator=gen)

        x_p = torch.rand((bs, n_pts, 1), device=device, generator=gen, requires_grad=True)
        t_p = torch.rand((bs, n_pts, 1), device=device, generator=gen, requires_grad=True)

        u = model(u0_s, theta, xi, x_p, t_p)
        u_t = torch.autograd.grad(u.sum(), t_p, create_graph=True)[0].squeeze(-1)
        u_x = torch.autograd.grad(u.sum(), x_p, create_graph=True)[0].squeeze(-1)
        u_xx = torch.autograd.grad(u_x.sum(), x_p, create_graph=True)[0].squeeze(-1)

        # Evaluate truncated space-time noise dW_KL/dt = sum_m xi_m psi_m(x, t)
        psi_vals = []
        for b_i in range(bs):
            # Evaluate pointwise via 1D basis functions
            pass
        # Vectorized evaluation of psi_m(x_p, t_p):
        from src.wce.basis import eval_cosine_basis
        from src.wce.spacetime_basis import eval_spatial_fourier_basis
        e_x = eval_spatial_fourier_basis(x_p.squeeze(-1), kx)  # (B, N_p, K_x)
        m_t = eval_cosine_basis(t_p.squeeze(-1), kt)  # (B, N_p, K_t)
        psi_p = torch.einsum("bpi,bpj->bpij", m_t, e_x).reshape(bs, n_pts, m_total)
        dw_dt = torch.einsum("bm,bpm->bp", xi, psi_p)

        # Wong-Zakai / Stratonovich-to-Ito correction: -0.5 * sigma^2 * K_x * u
        ito_corr = 0.5 * (sigma.unsqueeze(1) ** 2) * kx * u
        res_pde = u_t + u * u_x - nu.unsqueeze(1) * u_xx + ito_corr - sigma.unsqueeze(1) * u * dw_dt

        # IC at t=0
        t_zero = torch.zeros((bs, x_sensors.numel(), 1), device=device)
        x_s_exp = x_sensors.view(1, -1, 1).expand(bs, -1, 1)
        u_ic = model(u0_s, theta, xi, x_s_exp, t_zero)
        loss_ic = ((u_ic - u0_s) ** 2).mean()

        # Periodic BC at x=0 and x=1
        t_bc = torch.rand((bs, 64, 1), device=device, generator=gen)
        u_0 = model(u0_s, theta, xi, torch.zeros_like(t_bc), t_bc)
        u_1 = model(u0_s, theta, xi, torch.ones_like(t_bc), t_bc)
        loss_bc = ((u_0 - u_1) ** 2).mean()

        loss = (res_pde ** 2).mean() + 10.0 * loss_ic + 10.0 * loss_bc
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    train_sec = time.perf_counter() - t0
    model.eval()
    t_eval = torch.linspace(0.0, 1.0, 21, device=device)
    eval_gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 555)
    test_suite = [
        {"name": "In-Distribution", "nu": 0.04, "sigma": 0.15},
        {"name": "OOD-HighNoise", "nu": 0.03, "sigma": 0.30},
    ]
    results = []
    n_mc_inf = 500
    for idx_c, tc in enumerate(test_suite):
        u0_eval = sample_periodic_initial_conditions(1, x_sensors, num_harmonics=2, generator=eval_gen).squeeze(0)
        nu_t = torch.tensor([tc["nu"]], device=device)
        sig_t = torch.tensor([tc["sigma"]], device=device)
        theta_t = normalize_burgers_theta(nu_t, sig_t, prob)

        mc_ref = solve_mc_burgers_1d(
            u0_eval, t_eval, tc["nu"], tc["sigma"], num_modes_kx=kx,
            noise_type=prob["noise_type"], num_samples=cfg["evaluation"]["mc_samples_reference"],
            dt=cfg["evaluation"]["dt_reference"], seed=cfg["seed"] + 2000 + idx_c,
        )

        # Inference requires running N_mc forward passes over xi
        t_inf0 = time.perf_counter()
        with torch.no_grad():
            xi_inf = torch.randn((n_mc_inf, m_total), device=device)
            xx, tt = torch.meshgrid(x_sensors, t_eval, indexing="ij")
            xp = xx.reshape(1, -1, 1).expand(n_mc_inf, -1, 1)
            tp = tt.reshape(1, -1, 1).expand(n_mc_inf, -1, 1)
            u_preds = model(
                u0_eval.unsqueeze(0).expand(n_mc_inf, -1),
                theta_t.expand(n_mc_inf, -1),
                xi_inf,
                xp,
                tp,
            ).reshape(n_mc_inf, x_sensors.numel(), t_eval.numel())
        inf_sec = time.perf_counter() - t_inf0

        mean_p = u_preds.mean(dim=0)
        var_p = u_preds.var(dim=0, unbiased=False)
        w1 = mean_wasserstein_1(
            u_preds[:, :, -1].cpu().numpy(), mc_ref["samples_final"].cpu().numpy()
        )
        results.append({
            "regime": tc["name"],
            "rel_l2_mean": relative_l2_error(mean_p, mc_ref["mean"]),
            "rel_l2_var": relative_l2_error(var_p, mc_ref["var"]),
            "wasserstein_1": w1,
            "speedup": float(mc_ref["elapsed_sec"]) / max(inf_sec, 1e-9),
        })

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"device": str(device), "train_sec": train_sec, "results": results}, f, indent=2)
    for r in results:
        print(f"[KL-PI-DeepONet | {r['regime']}] meanL2={r['rel_l2_mean']:.4f}, varL2={r['rel_l2_var']:.4f}, W1={r['wasserstein_1']:.4f}")


if __name__ == "__main__":
    main()
