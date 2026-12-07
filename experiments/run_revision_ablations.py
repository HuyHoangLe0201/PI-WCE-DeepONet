"""Controlled CPU ablations addressing peer-review Major Concerns 1, 5, and 7:

1. Controlled 3-seed 2x2 factorial ablation on shared-trunk (v1) nonlinear 1D Stochastic
   Burgers (M=6, J=28): Triangular Stop-Gradient (False/True) x Causal Weighting (0.0/1.0)
   with unweighted Parseval shell weights (1.0, 1.0, 1.0).
2. Two-tier (v2-matched) rank-decoupled space-time noise scaling (Kx in {1, 3, 5}, Kt=5, P=2 ->
   J in {21, 136, 351}) with r in {64, 128, 256, 384} (removing the r < J bottleneck in Table 7)
   on 1D cylindrical multiplicative Advection-Diffusion.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List

import torch

from experiments.revision_utils import (
    normalize_advdiff_theta,
    normalize_burgers_theta,
    solve_classical_wce_advdiff_vec,
    solve_classical_wce_burgers_vec,
)
from experiments.run_10baselines_suite import _sample_ic_pair
from experiments.run_kaggle_v3_suite import _build_t_col
from src.models import PIWCEDeepONet
from src.solvers import compute_wce_statistics, sample_periodic_initial_conditions
from src.training import compute_burgers_wce_loss, relative_l2_error
from src.training.loss import aggregate_wce_residual_loss
from src.utils import load_config, set_seed
from src.wce import MultiIndexSet, WickTripleProduct, eval_spatial_fourier_basis, eval_spacetime_basis


def _agg(vals: List[float]) -> Dict:
    return {
        "mean": float(statistics.mean(vals)),
        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        "seeds": [float(v) for v in vals],
    }


def _make_bur_ablation_model(feats_dim: int, num_modes: int) -> PIWCEDeepONet:
    return PIWCEDeepONet(
        64, 2, feats_dim, [96, 96], [96, 96], [48, 48],
        latent_dim_r=48, num_fourier_x=6, num_fourier_t=3,
        hard_ic_higher_modes=True, hard_ic_mode0=True,
        max_wce_modes=num_modes, use_modified_mlp=False,
        decoupled_mean_net=False, decoupled_order1_net=False,
    )


def run_2x2_burgers_ablation(epochs: int = 300) -> Dict:
    print(f"\n=== [Ablation A] 2x2 Stop-Grad x Causal on Shared-Trunk Burgers (M=6, J=28, {epochs} ep) ===", flush=True)
    device = torch.device("cpu")
    cfg = load_config("configs/burgers_v3.yaml")
    prob = cfg["problem"]
    kx, kt, p_ord = 3, 2, 2
    idx_set = MultiIndexSet(kx * kt, p_ord)
    triple = WickTripleProduct(idx_set)
    feats = idx_set.features()

    x_sens = torch.linspace(0.0, 1.0, 65)[:-1]
    x_col = torch.linspace(0.0, 1.0, 25)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)

    u0_test = sample_periodic_initial_conditions(1, x_sens, generator=torch.Generator().manual_seed(2026)).squeeze(0)
    wce_id = solve_classical_wce_burgers_vec(u0_test, 0.04, 0.15, idx_set, triple, kx, kt, dt=1e-3, t_record=t_eval)
    wce_ood = solve_classical_wce_burgers_vec(u0_test, 0.03, 0.30, idx_set, triple, kx, kt, dt=1e-3, t_record=t_eval)
    m_id, v_id = compute_wce_statistics(wce_id)
    m_ood, v_ood = compute_wce_statistics(wce_ood)

    th_id = normalize_burgers_theta(torch.tensor([0.04]), torch.tensor([0.15]), prob)
    th_ood = normalize_burgers_theta(torch.tensor([0.03]), torch.tensor([0.30]), prob)

    cells = [
        ("NoSG_NoCausal", False, 0.0),
        ("SG_NoCausal", True, 0.0),
        ("NoSG_Causal", False, 1.0),
        ("SG_Causal", True, 1.0),
    ]
    seeds = [42, 43, 44]
    bs = 4

    # Dry-run 5 steps for ETA sanity check
    probe_m = _make_bur_ablation_model(feats.shape[-1], idx_set.num_indices)
    gen_p = torch.Generator().manual_seed(0)
    t_p0 = time.perf_counter()
    for _ in range(5):
        probe_m.zero_grad()
        tc = _build_t_col(8, 2, 0.1, device, gen_p)
        u0_s, u0_c = _sample_ic_pair(bs, x_sens, x_col, gen_p)
        nu = torch.empty(bs).uniform_(*prob["viscosity_range"], generator=gen_p)
        sig = torch.empty(bs).uniform_(*prob["noise_amplitude_range"], generator=gen_p)
        pred = probe_m(u0_s, normalize_burgers_theta(nu, sig, prob), x_col, tc, feats, return_derivs=True, noise_amp=sig, chaos_orders=idx_set.orders)
        loss = compute_burgers_wce_loss(
            pred, u0_c, nu, sig, x_col, tc, idx_set, triple, kx, kt, p_ord,
            parseval_loss=True, causal_eps=1.0, order0_weight=1.0, order1_weight=1.0, order2_weight=1.0,
            use_triangular_stopgrad=True,
        )["total"]
        loss.backward()
    step_ms = (time.perf_counter() - t_p0) * 1000.0 / 5.0
    eta_min = (step_ms / 1000.0) * epochs * len(cells) * len(seeds) / 60.0
    print(f"  Measured step={step_ms:.1f}ms -> Ablation A ETA for 12x{epochs} runs: {eta_min:.2f} min", flush=True)

    summary: Dict[str, Dict] = {}
    for cell_name, use_sg, causal_eps in cells:
        seed_rows = []
        for s in seeds:
            set_seed(s)
            mdl = _make_bur_ablation_model(feats.shape[-1], idx_set.num_indices)
            opt = torch.optim.Adam(mdl.parameters(), lr=3e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
            gen = torch.Generator().manual_seed(s)
            t0 = time.perf_counter()
            for _ in range(epochs):
                mdl.train()
                opt.zero_grad()
                shift = float(torch.rand(1, generator=gen))
                x_sh = (x_col + shift) % 1.0
                t_col = _build_t_col(8, 2, 0.1, device, gen)
                u0_s, u0_c = _sample_ic_pair(bs, x_sens, x_sh, gen)
                nu = torch.empty(bs).uniform_(*prob["viscosity_range"], generator=gen)
                sig = torch.empty(bs).uniform_(*prob["noise_amplitude_range"], generator=gen)
                th = normalize_burgers_theta(nu, sig, prob)
                pred = mdl(u0_s, th, x_sh, t_col, feats, return_derivs=True, noise_amp=sig, chaos_orders=idx_set.orders)
                losses = compute_burgers_wce_loss(
                    pred, u0_c, nu, sig, x_sh, t_col, idx_set, triple, kx, kt, p_ord,
                    lambda_ic=10.0, parseval_loss=True, causal_eps=causal_eps,
                    order0_weight=1.0, order1_weight=1.0, order2_weight=1.0,
                    use_triangular_stopgrad=use_sg,
                )
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
            train_s = time.perf_counter() - t0
            mdl.eval()
            with torch.no_grad():
                u_p_id = mdl(u0_test.unsqueeze(0), th_id, x_sens, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([0.15]), chaos_orders=idx_set.orders)["u"].squeeze(0)
                u_p_ood = mdl(u0_test.unsqueeze(0), th_ood, x_sens, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([0.30]), chaos_orders=idx_set.orders)["u"].squeeze(0)
            mp_id, vp_id = compute_wce_statistics(u_p_id)
            mp_ood, vp_ood = compute_wce_statistics(u_p_ood)
            row = {
                "seed": s, "train_sec": train_s,
                "id_mean": relative_l2_error(mp_id, m_id),
                "id_var": relative_l2_error(vp_id, v_id),
                "ood_mean": relative_l2_error(mp_ood, m_ood),
                "ood_var": relative_l2_error(vp_ood, v_ood),
                "ood_p0": relative_l2_error(u_p_ood[idx_set.orders == 0], wce_ood[idx_set.orders == 0]),
                "ood_p1": relative_l2_error(u_p_ood[idx_set.orders == 1], wce_ood[idx_set.orders == 1]),
                "ood_p2": relative_l2_error(u_p_ood[idx_set.orders == 2], wce_ood[idx_set.orders == 2]),
            }
            seed_rows.append(row)
            print(f"    [{cell_name} s={s}] ID E={row['id_mean']:.4f} V={row['id_var']:.4f} | OOD E={row['ood_mean']:.4f} V={row['ood_var']:.4f} ({train_s:.1f}s)", flush=True)
        summary[cell_name] = {
            "use_triangular_stopgrad": use_sg,
            "causal_eps": causal_eps,
            "agg": {k: _agg([r[k] for r in seed_rows]) for k in seed_rows[0] if k != "seed"},
        }
    return {"config": {"Kx": kx, "Kt": kt, "M": 6, "J": 28, "r": 48, "epochs": epochs, "bs": bs, "nx": 24, "nt": 10, "seeds": seeds}, "cells": summary}


def _spacetime_advdiff_loss(
    pred: Dict[str, torch.Tensor],
    u0_col: torch.Tensor,
    v: torch.Tensor,
    nu: torch.Tensor,
    sigma: torch.Tensor,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    index_set: MultiIndexSet,
    kx: int,
    kt: int,
    causal_eps: float = 1.0,
) -> Dict[str, torch.Tensor]:
    u, u_t, u_x, u_xx = pred["u"], pred["u_t"], pred["u_x"], pred["u_xx"]
    j_act = u.shape[1]
    forcing = torch.zeros_like(u)
    if index_set.coupling_target.numel() > 0:
        mask = index_set.coupling_target < j_act
        if mask.any():
            psi = eval_spacetime_basis(x_grid, t_grid, num_modes_kx=kx, num_modes_kt=kt)
            tgt = index_set.coupling_target[mask]
            src = index_set.coupling_source[mask]
            mode = index_set.coupling_mode[mask]
            w = index_set.coupling_weight[mask]
            terms = u[:, src].detach() * (w.view(1, -1, 1, 1) * psi[mode].unsqueeze(0))
            forcing.index_add_(1, tgt, terms)
            forcing = forcing * sigma.view(-1, 1, 1, 1)
    res = u_t + v.view(-1, 1, 1, 1) * u_x - nu.view(-1, 1, 1, 1) * u_xx - forcing
    orders_act = index_set.orders[:j_act].float()
    sig_scale = torch.pow(sigma.view(-1, 1), orders_act.view(1, -1)).view(-1, j_act, 1, 1).clamp_min(1e-6)
    loss_pde = aggregate_wce_residual_loss(
        res / sig_scale, index_set.orders[:j_act], active_order=index_set.p,
        parseval_loss=True, causal_eps=causal_eps, order0_weight=5.0, order1_weight=2.0, order2_weight=0.5,
    )
    loss_ic = ((u[:, 0, :, 0] - u0_col) ** 2).mean()
    return {"total": loss_pde + 10.0 * loss_ic, "pde": loss_pde, "ic": loss_ic}


def solve_mc_advection_diffusion_spacetime_ref(
    u0: torch.Tensor, x_grid: torch.Tensor, t_eval: torch.Tensor, v: float, nu: float, sigma: float,
    num_modes_kx: int = 9, num_samples: int = 10000, dt: float = 1e-3, seed: int = 314,
) -> Dict[str, torch.Tensor]:
    """Reference space-time MC solver for cylindrical Advection-Diffusion (Kx >= 1)."""
    n_x = u0.numel()
    n_steps = int(round(float(t_eval[-1].item()) / dt))
    e_x = eval_spatial_fourier_basis(x_grid, num_modes_kx)
    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x)
    omega = (2.0 * math.pi * freqs).unsqueeze(0)
    mult = torch.exp(-nu * (omega ** 2) * dt) * torch.complex(torch.cos(-v * omega * dt), torch.sin(-v * omega * dt))
    eval_steps = {int(round(float(t.item()) / dt)): i for i, t in enumerate(t_eval)}
    u = u0.unsqueeze(0).expand(num_samples, n_x).clone()
    mean_out = torch.zeros((n_x, t_eval.numel()))
    var_out = torch.zeros((n_x, t_eval.numel()))
    if 0 in eval_steps:
        mean_out[:, 0], var_out[:, 0] = u.mean(dim=0), u.var(dim=0, unbiased=False)
    gen = torch.Generator().manual_seed(seed)
    sqrt_dt = math.sqrt(dt)
    for st in range(1, n_steps + 1):
        u_det = torch.fft.irfft(torch.fft.rfft(u, dim=-1) * mult, n=n_x, dim=-1)
        dw = (torch.randn((num_samples, num_modes_kx), generator=gen) * sqrt_dt) @ e_x.t()
        u = u_det * torch.exp(sigma * dw - 0.5 * (sigma ** 2) * num_modes_kx * dt)
        if st in eval_steps:
            idx_e = eval_steps[st]
            mean_out[:, idx_e], var_out[:, idx_e] = u.mean(dim=0), u.var(dim=0, unbiased=False)
    return {"mean": mean_out, "var": var_out}


def run_rank_decoupled_kx5_study(epochs: int = 220) -> Dict:
    print(f"\n=== [Ablation B] Two-Tier Rank-Decoupled Kx=5 (J=351) Study on Space-Time AdvDiff ({epochs} ep) ===", flush=True)
    device = torch.device("cpu")
    cfg = load_config("configs/advdiff_v3.yaml")
    prob = cfg["problem"]
    x_sens = torch.linspace(0.0, 1.0, 65)[:-1]
    x_col = torch.linspace(0.0, 1.0, 25)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    u0_test = sample_periodic_initial_conditions(1, x_sens, generator=torch.Generator().manual_seed(2026)).squeeze(0)

    v_t, nu_t, sig_t = 0.6, 0.05, 0.20
    th_test = normalize_advdiff_theta(torch.tensor([v_t]), torch.tensor([nu_t]), torch.tensor([sig_t]), prob)
    mc_kx9 = solve_mc_advection_diffusion_spacetime_ref(u0_test, x_sens, t_eval, v_t, nu_t, sig_t)

    configs = [
        ("Kx1_r384", 1, 5, 384),
        ("Kx3_r384", 3, 5, 384),
        ("Kx5_r64", 5, 5, 64),
        ("Kx5_r128", 5, 5, 128),
        ("Kx5_r256", 5, 5, 256),
        ("Kx5_r384", 5, 5, 384),
    ]
    bs = 4
    rows = []
    for tag, kx, kt, r_dim in configs:
        set_seed(42)
        idx = MultiIndexSet(kx * kt, 2)
        feats = idx.features()
        wce_ref = solve_classical_wce_advdiff_vec(u0_test, v_t, nu_t, sig_t, idx, kx, kt, dt=1e-3, t_record=t_eval)
        mw_ref, vw_ref = compute_wce_statistics(wce_ref)

        mdl = PIWCEDeepONet(
            64, 3, feats.shape[-1], [64, 64], [64, 64], [48, 48],
            latent_dim_r=r_dim, num_fourier_x=6, num_fourier_t=5,
            hard_ic_higher_modes=True, hard_ic_mode0=True,
            max_wce_modes=idx.num_indices, use_modified_mlp=False,
            decoupled_mean_net=True, mean_latent_dim_r=32,
            decoupled_order1_net=False,
        )
        opt = torch.optim.Adam(mdl.parameters(), lr=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
        gen = torch.Generator().manual_seed(42)
        t0 = time.perf_counter()
        for _ in range(epochs):
            mdl.train()
            opt.zero_grad()
            shift = float(torch.rand(1, generator=gen))
            x_sh = (x_col + shift) % 1.0
            t_col = _build_t_col(8, 2, 0.1, device, gen)
            u0_s, u0_c = _sample_ic_pair(bs, x_sens, x_sh, gen)
            v_b = torch.empty(bs).uniform_(*prob["advection_range"], generator=gen)
            nu_b = torch.empty(bs).uniform_(*prob["diffusion_range"], generator=gen)
            sig_b = torch.empty(bs).uniform_(*prob["noise_amplitude_range"], generator=gen)
            th_b = normalize_advdiff_theta(v_b, nu_b, sig_b, prob)
            pred = mdl(u0_s, th_b, x_sh, t_col, feats, return_derivs=True, noise_amp=sig_b, chaos_orders=idx.orders)
            losses = _spacetime_advdiff_loss(pred, u0_c, v_b, nu_b, sig_b, x_sh, t_col, idx, kx, kt, causal_eps=1.0)
            losses["total"].backward()
            mdl.clip_grad_norm_by_hierarchy(1.0)
            opt.step()
            sched.step()
        train_s = time.perf_counter() - t0
        mdl.eval()
        with torch.no_grad():
            u_p = mdl(u0_test.unsqueeze(0), th_test, x_sens, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([sig_t]), chaos_orders=idx.orders)["u"].squeeze(0)
        mp, vp = compute_wce_statistics(u_p)
        row = {
            "tag": tag, "Kx": kx, "Kt": kt, "M": kx * kt, "J": idx.num_indices, "r": r_dim,
            "train_sec": train_s,
            "nn_vs_wce_mean": relative_l2_error(mp, mw_ref),
            "nn_vs_wce_var": relative_l2_error(vp, vw_ref),
            "wce_vs_kx9_var": relative_l2_error(vw_ref, mc_kx9["var"]),
            "nn_vs_kx9_var": relative_l2_error(vp, mc_kx9["var"]),
        }
        rows.append(row)
        print(f"    [{tag} J={idx.num_indices}, r={r_dim}] vs_WCE E={row['nn_vs_wce_mean']:.4f} V={row['nn_vs_wce_var']:.4f} | vs_Kx9 V={row['nn_vs_kx9_var']:.4f} ({train_s:.1f}s)", flush=True)
    return {"config": {"epochs": epochs, "bs": bs, "nx": 24, "nt": 10, "v": v_t, "nu": nu_t, "sigma": sig_t}, "rows": rows}


def main() -> None:
    out_dir = Path("results/revision")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    res_a = run_2x2_burgers_ablation(epochs=300)
    res_b = run_rank_decoupled_kx5_study(epochs=220)
    out = {"burgers_2x2_stopgrad_causal": res_a, "advdiff_kx5_rank_decoupled": res_b}
    out_path = out_dir / "controlled_ablations.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} (total {time.perf_counter()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
