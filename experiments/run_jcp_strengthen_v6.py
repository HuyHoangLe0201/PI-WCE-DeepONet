"""JCP Pre-Submission Strengthening CPU Audit Suite (Paper A).

Zero GPU retraining: evaluates frozen 3-seed v3 checkpoints strictly on CPU
with torch.set_num_threads(4), saving incremental JSON to results/revision/jcp_strengthen_v6.json.

Blocks:
1. Exact radial-orthogonal modal error decomposition (B_tot = B_lin + B_quad),
   front vs. smooth region localization, and explicit 3-seed ensemble aggregation audit.
2. Controlled 150-case predictive validation of Gamma(a) (30 unseen ICs x 5 viscosities,
   within-nu correlation, partial correlation, grouped 5-fold IC CV, LOVO CV).
3. Selective prediction Risk-Coverage curves on fresh 50-IC test set (calibrated on 20 dev ICs),
   comparing R_phys vs. Theorem-2 rescaled E_res, hybrid query cost, and reliability-conditioned N*(tau, p).
4. Strictly matched 2x2 factorial AD microbenchmark (Monolithic vs. Separable x Reverse AD vs. Forward JVP)
   across 1D (Nx in {32, 64, 128, 256}) and 2D spatial grids.
5. Multi-IC common-denominator error budget & chi_V distribution with split-half MC sampling floor.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.func import jvp as f_jvp

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "revision"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from experiments.revision_utils import (
    load_selected_v3_ensemble,
    normalize_ac_theta,
    normalize_advdiff_theta,
    normalize_burgers_theta,
    solve_classical_wce_allen_cahn_vec,
    solve_classical_wce_burgers_vec,
)
from src.models.pi_wce_deeponet import build_mlp
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_exact_wce_advection_diffusion,
    solve_mc_allen_cahn_1d,
    solve_mc_burgers_1d,
)
from src.training import (
    compute_allen_cahn_wce_loss,
    compute_burgers_wce_loss,
    relative_l2_error,
)
from src.wce import MultiIndexSet, WickTripleProduct


def mean_std(vals: list[float]) -> dict:
    return {
        "mean": float(statistics.mean(vals)),
        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        "values": [float(v) for v in vals],
    }


def iqr_summary(vals: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "median": float(np.median(vals)),
        "q25": float(np.percentile(vals, 25)),
        "q75": float(np.percentile(vals, 75)),
        "p90": float(np.percentile(vals, 90)),
    }


def pearson_and_spearman(x_vals: np.ndarray, y_vals: np.ndarray) -> dict[str, float]:
    if np.std(x_vals) < 1e-14 or np.std(y_vals) < 1e-14:
        return {"pearson_r": float("nan"), "spearman_rho": float("nan")}
    r = float(np.corrcoef(x_vals, y_vals)[0, 1])
    rx = np.argsort(np.argsort(x_vals)).astype(np.float64)
    ry = np.argsort(np.argsort(y_vals)).astype(np.float64)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    return {"pearson_r": r, "spearman_rho": rho}


def partial_corr(x: np.ndarray, y: np.ndarray, controls: np.ndarray) -> dict[str, float]:
    """Compute Pearson and rank-based partial correlation between x and y given control columns."""
    c_mat = np.column_stack([np.ones(len(x)), controls])
    bx, *_ = np.linalg.lstsq(c_mat, x, rcond=None)
    by, *_ = np.linalg.lstsq(c_mat, y, rcond=None)
    rx = x - c_mat @ bx
    ry = y - c_mat @ by
    pr = float(np.corrcoef(rx, ry)[0, 1])

    # Rank partial correlation via residualizing ranks on ranked controls
    rk_x = np.argsort(np.argsort(x)).astype(np.float64)
    rk_y = np.argsort(np.argsort(y)).astype(np.float64)
    rk_c = np.column_stack(
        [np.ones(len(x))]
        + [np.argsort(np.argsort(controls[:, j])).astype(np.float64) for j in range(controls.shape[1])]
    )
    bxr, *_ = np.linalg.lstsq(rk_c, rk_x, rcond=None)
    byr, *_ = np.linalg.lstsq(rk_c, rk_y, rcond=None)
    prho = float(np.corrcoef(rk_x - rk_c @ bxr, rk_y - rk_c @ byr)[0, 1])
    return {"partial_pearson_r": pr, "partial_spearman_rho": prho}


def bootstrap_stat_ci(vals: np.ndarray, stat_fn, n_boot: int = 2000, seed: int = 777) -> dict:
    rng = np.random.default_rng(seed)
    n = vals.shape[0]
    est = float(stat_fn(vals))
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(stat_fn(vals[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"est": est, "ci95": [float(lo), float(hi)]}


def compute_residuals_pair(
    model,
    u0_batch: torch.Tensor,
    theta_batch: torch.Tensor,
    sig_batch: torch.Tensor,
    phys_batch: torch.Tensor,
    kind: str,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    idx_set: MultiIndexSet,
    tri_15: WickTripleProduct,
    feats: torch.Tensor,
    ords: torch.Tensor,
) -> dict[str, np.ndarray]:
    """Compute R_phys, Theorem-2 rescaled E_res, and order-1 residual R_{p=1} per batch item."""
    model.zero_grad(set_to_none=True)
    pred = model(
        u0_batch, theta_batch, x_grid, t_grid, feats,
        return_derivs=True, noise_amp=sig_batch, chaos_orders=ords,
    )
    fn = compute_burgers_wce_loss if kind == "burgers" else compute_allen_cahn_wce_loss
    ld = fn(
        pred, u0_batch, phys_batch, sig_batch, x_grid, t_grid, idx_set, tri_15,
        3, 5, 2, parseval_loss=True, causal_eps=1.0,
        order0_weight=10.0, order1_weight=2.0, order2_weight=0.5,
        return_residual=True,
    )
    res = ld["residual"].detach()  # (B, J, Nx, Nt)
    # Unrescaled L2 residual norm across (J, Nx, Nt): sqrt( sum_gamma mean_{x,t} R_gamma^2 )
    r_phys = torch.sqrt((res ** 2).mean(dim=2).sum(dim=1).mean(dim=1)).numpy()
    # Order-1 shell physical residual
    o1_mask = ords == 1
    r_p1 = torch.sqrt((res[:, o1_mask] ** 2).mean(dim=2).sum(dim=1).mean(dim=1)).numpy()

    # Theorem-2 rescaled residual E_res^2 = ||u0 - I_Ns[u0]||_2^2 + int_0^T sum_gamma ||sigma^{-|gamma|} R_gamma||_2^2 dt
    sig_scales = torch.pow(sig_batch.view(-1, 1), ords.float().view(1, -1)).view(-1, idx_set.num_indices, 1, 1)
    res_rescaled = res / sig_scales.clamp_min(1e-8)
    u0_pred = pred["u"][:, 0, :, 0].detach()
    ic_err_sq = ((u0_batch - u0_pred) ** 2).mean(dim=1)  # L2^2 on [0, 1)
    pde_res_t = (res_rescaled ** 2).mean(dim=2).sum(dim=1)  # (B, Nt)
    pde_int = torch.trapezoid(pde_res_t, t_grid, dim=1)
    e_res = torch.sqrt(ic_err_sq + pde_int).numpy()
    return {"R_phys": r_phys, "R_p1": r_p1, "E_res_Thm2": e_res}


def _solve_wce_chunked(
    solver_fn,
    u0_batch: torch.Tensor,
    phys_p: float,
    sig_p: float,
    idx_set: MultiIndexSet,
    tri_15: WickTripleProduct,
    dt: float,
    t_record: torch.Tensor,
    chunk_b: int = 15,
) -> torch.Tensor:
    """Solve vectorized Classical WCE in chunks of B <= chunk_b to avoid fallback chunking."""
    parts = []
    for start in range(0, u0_batch.shape[0], chunk_b):
        sub = u0_batch[start : start + chunk_b]
        res = solver_fn(sub, phys_p, sig_p, idx_set, tri_15, 3, 5, dt=dt, t_record=t_record)
        assert torch.all(torch.isfinite(res)), "Non-finite Classical WCE state"
        parts.append(res)
    return torch.cat(parts, dim=0)


def compute_gamma_and_reeff(u0_batch: torch.Tensor, u_mean_traj: torch.Tensor, nu_val: float, x_grid: torch.Tensor, t_eval: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Compute Gamma(a) and Re_eff for a batch u_mean_traj of shape (B, Nx, Nt)."""
    nx = x_grid.numel()
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=x_grid.device)
    omega = 2.0 * math.pi * freqs
    du_bar = torch.fft.irfft(1j * omega.view(1, -1, 1) * torch.fft.rfft(u_mean_traj, dim=1), n=nx, dim=1)
    comp = torch.clamp(-du_bar, min=0.0).max(dim=1).values  # (B, Nt)
    gamma = torch.trapezoid(comp, t_eval, dim=1).numpy()
    amp_fluc = (u0_batch - u0_batch.mean(dim=1, keepdim=True)).abs().max(dim=1).values.numpy()
    re_eff = amp_fluc * 1.0 / nu_val
    return gamma, re_eff


# ----------------------------------------------------------------------
# Block 1: Exact Modal Error Decomposition, Front Localization & Seed Audit
# ----------------------------------------------------------------------
def run_block1(ad_models, ad_cfg, ad_idx, bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, tri_15, x_grid, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block 1/5] Modal radial-orthogonal decomposition, front localization & seed-aggregation audit...", flush=True)
    nx = x_grid.numel()
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=x_grid.device)
    omega = 2.0 * math.pi * freqs
    u0_can = sample_periodic_initial_conditions(1, x_grid, generator=torch.Generator().manual_seed(2026)).squeeze(0)

    specs = [
        ("burgers_id", "burgers", 0.04, 0.15),
        ("burgers_ood", "burgers", 0.03, 0.30),
        ("burgers_low_nu", "burgers", 0.015, 0.15),
        ("ac_id", "allen_cahn", 0.08, 0.12),
        ("ac_ood", "allen_cahn", 0.06, 0.28),
    ]

    decomp_res = {}
    for name, kind, phys_p, sig_p in specs:
        if kind == "burgers":
            u_wce = solve_classical_wce_burgers_vec(u0_can, phys_p, sig_p, bg_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval)
            models, cfg, idx_set = bg_models, bg_cfg, bg_idx
            th = normalize_burgers_theta(torch.tensor([phys_p]), torch.tensor([sig_p]), cfg["problem"])
        else:
            u_wce = solve_classical_wce_allen_cahn_vec(u0_can, phys_p, sig_p, ac_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval)
            models, cfg, idx_set = ac_models, ac_cfg, ac_idx
            th = normalize_ac_theta(torch.tensor([phys_p]), torch.tensor([sig_p]), cfg["problem"])

        u_pos_ref = u_wce[1:].double()  # (J-1, Nx, Nt)
        v_ref = (u_pos_ref ** 2).sum(dim=0)  # (Nx, Nt)
        v_int_tot = float(v_ref.sum().item())

        # Base-flow spatial gradient for Front vs Smooth localization (t > 0 included on all grid points)
        u0_bar = u_wce[0].double()
        du_dx_signed = torch.fft.irfft(1j * omega.unsqueeze(1) * torch.fft.rfft(u0_bar, dim=0), n=nx, dim=0)
        du_bar_dx = du_dx_signed.abs()
        du_comp = torch.clamp(-du_dx_signed, min=0.0)
        q80 = float(torch.quantile(du_bar_dx.reshape(-1), 0.80).item())
        qc80 = float(torch.quantile(du_comp.reshape(-1), 0.80).item())
        front_q80 = du_bar_dx >= q80
        smooth_q80 = ~front_q80
        comp_front_q80 = du_comp >= qc80
        front_abs2 = du_bar_dx >= 2.0

        feats, ords = idx_set.features(), idx_set.orders
        sig_t = torch.tensor([sig_p])
        seed_rows = []
        u_hat_all = []
        for s_id, mdl in models:
            with torch.no_grad():
                u_hat = mdl(
                    u0_can.unsqueeze(0), th, x_grid, t_eval, feats,
                    return_derivs=False, noise_amp=sig_t, chaos_orders=ords,
                )["u"].squeeze(0).double()
            u_hat_all.append(u_hat)
            u_pos_hat = u_hat[1:]
            v_hat = (u_pos_hat ** 2).sum(dim=0)
            e_vec = u_pos_hat - u_pos_ref  # (J-1, Nx, Nt)

            cross = 2.0 * (u_pos_ref * e_vec).sum(dim=0)
            e_sq = (e_vec ** 2).sum(dim=0)
            dv = v_hat - v_ref
            assert float((cross + e_sq - dv).abs().max().item()) < 1e-11

            b_lin = float(cross.sum().item() / v_int_tot)
            b_quad = float(e_sq.sum().item() / v_int_tot)
            b_tot = float(dv.sum().item() / v_int_tot)
            assert abs(b_lin + b_quad - b_tot) < 1e-10

            # Radial vs orthogonal modal decomposition where v_ref > 1e-14
            v_pos_mask = v_ref > 1e-14
            dot_eu = (e_vec * u_pos_ref).sum(dim=0)
            e_par_sq = torch.where(v_pos_mask, (dot_eu ** 2) / v_ref.clamp_min(1e-30), torch.zeros_like(v_ref))
            e_perp_sq = (e_sq - e_par_sq).clamp_min(0.0)
            e_tot_sq_sum = float(e_sq[v_pos_mask].sum().item())
            rad_share = float(e_par_sq[v_pos_mask].sum().item() / max(e_tot_sq_sum, 1e-30))
            orth_share = float(e_perp_sq[v_pos_mask].sum().item() / max(e_tot_sq_sum, 1e-30))

            # Regional front vs smooth metrics
            dv_sq_tot = float((dv ** 2).sum().item())
            def _reg(mask: torch.Tensor) -> dict:
                v_reg = float(v_ref[mask].sum().item())
                return {
                    "b_lin_reg": float(cross[mask].sum().item() / max(v_reg, 1e-30)),
                    "b_quad_reg": float(e_sq[mask].sum().item() / max(v_reg, 1e-30)),
                    "b_tot_reg": float(dv[mask].sum().item() / max(v_reg, 1e-30)),
                    "sq_err_share": float((dv[mask] ** 2).sum().item() / max(dv_sq_tot, 1e-30)),
                    "var_energy_share": float(v_reg / v_int_tot),
                }

            seed_rows.append({
                "seed": s_id,
                "B_lin": b_lin,
                "B_quad": b_quad,
                "B_tot": b_tot,
                "radial_err_share": rad_share,
                "orth_err_share": orth_share,
                "ev": float(relative_l2_error(v_hat, v_ref)),
                "front_q80": _reg(front_q80),
                "smooth_q80": _reg(smooth_q80),
                "comp_front_q80": _reg(comp_front_q80),
                "front_abs2_frac": float(front_abs2.float().mean().item()),
                "front_abs2_sq_share": float((dv[front_abs2] ** 2).sum().item() / max(dv_sq_tot, 1e-30)) if front_abs2.any() else 0.0,
            })

        # Canonical seed-aggregation audit
        u_stack = torch.stack(u_hat_all, dim=0)  # (S, J, Nx, Nt)
        v_seeds = (u_stack[:, 1:] ** 2).sum(dim=1)  # (S, Nx, Nt)
        v_mean_seeds = v_seeds.mean(dim=0)
        u_ens = u_stack.mean(dim=0)
        v_of_u_ens = (u_ens[1:] ** 2).sum(dim=0)
        dispersion = (v_mean_seeds - v_of_u_ens).clamp_min(0.0)

        decomp_res[name] = {
            "q80_grad_thresh": q80,
            "B_lin": mean_std([r["B_lin"] for r in seed_rows]),
            "B_quad": mean_std([r["B_quad"] for r in seed_rows]),
            "B_tot": mean_std([r["B_tot"] for r in seed_rows]),
            "radial_err_share": mean_std([r["radial_err_share"] for r in seed_rows]),
            "orth_err_share": mean_std([r["orth_err_share"] for r in seed_rows]),
            "front_q80": {
                k: mean_std([r["front_q80"][k] for r in seed_rows])
                for k in ("b_lin_reg", "b_quad_reg", "b_tot_reg", "sq_err_share", "var_energy_share")
            },
            "smooth_q80": {
                k: mean_std([r["smooth_q80"][k] for r in seed_rows])
                for k in ("b_lin_reg", "b_quad_reg", "b_tot_reg", "sq_err_share", "var_energy_share")
            },
            "comp_front_q80": {
                k: mean_std([r["comp_front_q80"][k] for r in seed_rows])
                for k in ("b_lin_reg", "b_quad_reg", "b_tot_reg", "sq_err_share", "var_energy_share")
            },
            "front_abs2_area_frac": seed_rows[0]["front_abs2_frac"],
            "front_abs2_sq_share": mean_std([r["front_abs2_sq_share"] for r in seed_rows]),
            "seed_agg_canonical": {
                "mean_per_seed_EV": float(statistics.mean([r["ev"] for r in seed_rows])),
                "ev_of_mean_var": float(relative_l2_error(v_mean_seeds, v_ref)),
                "ev_of_mean_coeff_var": float(relative_l2_error(v_of_u_ens, v_ref)),
                "interseed_dispersion_rel": float(dispersion.sum().item() / v_int_tot),
            },
        }
        print(
            f"  {name}: B_tot={decomp_res[name]['B_tot']['mean']:+.4f} = B_lin({decomp_res[name]['B_lin']['mean']:+.4f}) "
            f"+ B_quad({decomp_res[name]['B_quad']['mean']:+.4f}), rad={decomp_res[name]['radial_err_share']['mean']*100:.1f}%, "
            f"front20%_sq_share={decomp_res[name]['front_q80']['sq_err_share']['mean']*100:.1f}%, "
            f"disp={decomp_res[name]['seed_agg_canonical']['interseed_dispersion_rel']*100:.2f}%",
            flush=True,
        )

    # Locked 30-IC seed-aggregation audit
    u0_lock = sample_periodic_initial_conditions(30, x_grid, generator=torch.Generator().manual_seed(20261215))
    v_ad = torch.full((30,), 0.6); nu_ad = torch.full((30,), 0.05); s_ad = torch.full((30,), 0.20)
    u_wce_ad = solve_exact_wce_advection_diffusion(u0_lock, t_eval, v_ad, nu_ad, s_ad, ad_idx)
    u_wce_bg = _solve_wce_chunked(solve_classical_wce_burgers_vec, u0_lock, 0.04, 0.15, bg_idx, tri_15, dt=2e-3, t_record=t_eval, chunk_b=15)
    u_wce_ac = _solve_wce_chunked(solve_classical_wce_allen_cahn_vec, u0_lock, 0.08, 0.12, ac_idx, tri_15, dt=2e-3, t_record=t_eval, chunk_b=15)

    seed_agg_locked = {}
    for bname, kind, models, cfg, idx_set, u_wce in [
        ("advdiff_t0", "advdiff", ad_models, ad_cfg, ad_idx, u_wce_ad),
        ("ac_id", "allen_cahn", ac_models, ac_cfg, ac_idx, u_wce_ac),
        ("burgers_id", "burgers", bg_models, bg_cfg, bg_idx, u_wce_bg),
    ]:
        if kind == "advdiff":
            th = normalize_advdiff_theta(v_ad, nu_ad, s_ad, cfg["problem"]); sig_b = s_ad
        elif kind == "burgers":
            th = normalize_burgers_theta(torch.full((30,), 0.04), torch.full((30,), 0.15), cfg["problem"]); sig_b = torch.full((30,), 0.15)
        else:
            th = normalize_ac_theta(torch.full((30,), 0.08), torch.full((30,), 0.12), cfg["problem"]); sig_b = torch.full((30,), 0.12)
        feats, ords = idx_set.features(), idx_set.orders
        u_seeds = []
        for _, mdl in models:
            with torch.no_grad():
                uh = mdl(u0_lock, th, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=ords)["u"].double()
            u_seeds.append(uh)
        u_st = torch.stack(u_seeds, dim=0)  # (S, 30, J, Nx, Nt)
        v_ref = (u_wce[:, 1:].double() ** 2).sum(dim=1)  # (30, Nx, Nt)
        v_s = (u_st[:, :, 1:] ** 2).sum(dim=2)  # (S, 30, Nx, Nt)
        v_mean_s = v_s.mean(dim=0)
        v_ens_c = (u_st.mean(dim=0)[:, 1:] ** 2).sum(dim=1)

        ev_per_seed_ic = np.zeros(30)
        ev_mean_var_ic = np.zeros(30)
        ev_coeff_var_ic = np.zeros(30)
        disp_ic = np.zeros(30)
        for i in range(30):
            ev_per_seed_ic[i] = float(np.mean([float(relative_l2_error(v_s[s, i], v_ref[i])) for s in range(len(models))]))
            ev_mean_var_ic[i] = float(relative_l2_error(v_mean_s[i], v_ref[i]))
            ev_coeff_var_ic[i] = float(relative_l2_error(v_ens_c[i], v_ref[i]))
            disp_ic[i] = float((v_mean_s[i] - v_ens_c[i]).clamp_min(0.0).sum().item() / v_ref[i].sum().item())

        seed_agg_locked[bname] = {
            "med_per_seed_EV": float(np.median(ev_per_seed_ic)),
            "mean_per_seed_EV": float(np.mean(ev_per_seed_ic)),
            "med_ev_of_mean_var": float(np.median(ev_mean_var_ic)),
            "mean_ev_of_mean_var": float(np.mean(ev_mean_var_ic)),
            "med_ev_of_mean_coeff_var": float(np.median(ev_coeff_var_ic)),
            "mean_ev_of_mean_coeff_var": float(np.mean(ev_coeff_var_ic)),
            "mean_interseed_dispersion_rel": float(np.mean(disp_ic)),
        }
        print(
            f"  Locked30 SeedAudit {bname}: per_seed_med={seed_agg_locked[bname]['med_per_seed_EV']:.4f}, "
            f"mean_var_med={seed_agg_locked[bname]['med_ev_of_mean_var']:.4f}, "
            f"mean_coeff_var_med={seed_agg_locked[bname]['med_ev_of_mean_coeff_var']:.4f}, "
            f"disp={seed_agg_locked[bname]['mean_interseed_dispersion_rel']*100:.2f}%",
            flush=True,
        )

    print(f"  [Block 1 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {"canonical_decomposition": decomp_res, "locked_30ic_seed_audit": seed_agg_locked}


# ----------------------------------------------------------------------
# Block 2: Controlled 150-Case Predictive Validation of Gamma(a)
# ----------------------------------------------------------------------
def _fit_eval_ols(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray) -> tuple[np.ndarray, float]:
    a_tr = np.column_stack([np.ones(len(x_tr)), x_tr])
    a_te = np.column_stack([np.ones(len(x_te)), x_te])
    beta, *_ = np.linalg.lstsq(a_tr, y_tr, rcond=None)
    pred = a_te @ beta
    rmse = float(np.sqrt(np.mean((y_te - pred) ** 2)))
    return pred, rmse


def run_block2(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block 2/5] Running 150-case controlled Gamma(a) predictive validation (30 ICs x 5 viscosities)...", flush=True)
    n_ic = 30
    nus = [0.015, 0.025, 0.04, 0.06, 0.08]
    sig_val = 0.15
    u0_30 = sample_periodic_initial_conditions(n_ic, x_grid, generator=torch.Generator().manual_seed(20261216))
    feats, ords = bg_idx.features(), bg_idx.orders
    sig_b = torch.full((n_ic,), sig_val)

    records = []
    within_nu = {}
    for nu_v in nus:
        u_wce = _solve_wce_chunked(solve_classical_wce_burgers_vec, u0_30, nu_v, sig_val, bg_idx, tri_15, dt=2e-3, t_record=t_eval, chunk_b=15)
        gamma_arr, re_arr = compute_gamma_and_reeff(u0_30, u_wce[:, 0], nu_v, x_grid, t_eval)
        th = normalize_burgers_theta(torch.full((n_ic,), nu_v), sig_b, bg_cfg["problem"])
        phys_b = torch.full((n_ic,), nu_v)

        ev_mat = np.zeros((len(bg_models), n_ic), dtype=np.float64)
        rp_mat = np.zeros((len(bg_models), n_ic), dtype=np.float64)
        er_mat = np.zeros((len(bg_models), n_ic), dtype=np.float64)
        for si, (_, mdl) in enumerate(bg_models):
            with torch.no_grad():
                u_hat = mdl(
                    u0_30, th, x_grid, t_eval, feats,
                    return_derivs=False, noise_amp=sig_b, chaos_orders=ords,
                )["u"]
            for i in range(n_ic):
                _, vp = compute_wce_statistics(u_hat[i])
                _, vr = compute_wce_statistics(u_wce[i])
                ev_mat[si, i] = float(relative_l2_error(vp, vr))
            res_d = compute_residuals_pair(mdl, u0_30, th, sig_b, phys_b, "burgers", x_grid, t_eval, bg_idx, tri_15, feats, ords)
            rp_mat[si] = res_d["R_phys"]
            er_mat[si] = res_d["E_res_Thm2"]

        ev_mean = ev_mat.mean(axis=0)
        rp_mean = rp_mat.mean(axis=0)
        er_mean = er_mat.mean(axis=0)
        within_nu[str(nu_v)] = {
            "E_V_mean": float(np.mean(ev_mean)),
            "E_V_median": float(np.median(ev_mean)),
            "Gamma_mean": float(np.mean(gamma_arr)),
            "Gamma_vs_EV": pearson_and_spearman(gamma_arr, ev_mean),
            "Re_eff_vs_EV": pearson_and_spearman(re_arr, ev_mean),
            "R_phys_vs_EV": pearson_and_spearman(rp_mean, ev_mean),
        }
        print(
            f"  nu={nu_v:.3f}: E_V={np.mean(ev_mean):.4f}, Gamma={np.mean(gamma_arr):.3f}, "
            f"rho(Gamma,E_V)={within_nu[str(nu_v)]['Gamma_vs_EV']['spearman_rho']:.3f}, "
            f"rho(Re_eff,E_V)={within_nu[str(nu_v)]['Re_eff_vs_EV']['spearman_rho']:.3f}",
            flush=True,
        )
        for i in range(n_ic):
            records.append({
                "ic_id": i,
                "nu": nu_v,
                "inv_nu": 1.0 / nu_v,
                "Re_eff": float(re_arr[i]),
                "Gamma": float(gamma_arr[i]),
                "R_phys": float(rp_mean[i]),
                "E_res": float(er_mean[i]),
                "E_V": float(ev_mean[i]),
            })

    # Partial correlations over all 150 instances
    ic_ids = np.array([r["ic_id"] for r in records], dtype=np.int64)
    nu_arr = np.array([r["nu"] for r in records], dtype=np.float64)
    inv_nu = np.array([r["inv_nu"] for r in records], dtype=np.float64)
    re_eff = np.array([r["Re_eff"] for r in records], dtype=np.float64)
    gamma = np.array([r["Gamma"] for r in records], dtype=np.float64)
    r_phys = np.array([r["R_phys"] for r in records], dtype=np.float64)
    e_v = np.array([r["E_V"] for r in records], dtype=np.float64)
    log_ev = np.log(e_v)

    pcorr = {
        "pooled_Gamma_vs_EV": pearson_and_spearman(gamma, e_v),
        "pooled_Re_vs_EV": pearson_and_spearman(re_eff, e_v),
        "pooled_invnu_vs_EV": pearson_and_spearman(inv_nu, e_v),
        "pooled_Rphys_vs_EV": pearson_and_spearman(r_phys, e_v),
        "Gamma_given_log_inv_nu": partial_corr(gamma, log_ev, np.log(inv_nu)[:, None]),
        "Gamma_given_log_Re_eff": partial_corr(gamma, log_ev, np.log(re_eff)[:, None]),
        "Gamma_given_both": partial_corr(gamma, log_ev, np.column_stack([np.log(inv_nu), np.log(re_eff)])),
    }

    # Predictive models M1..M5 on log(E_V)
    models_spec = {
        "M1_log_inv_nu": np.log(inv_nu)[:, None],
        "M2_log_Re_eff": np.log(re_eff)[:, None],
        "M3_Gamma": gamma[:, None],
        "M4_Gamma_plus_log_Rphys": np.column_stack([gamma, np.log(r_phys)]),
        "M5_log_Re_plus_Gamma": np.column_stack([np.log(re_eff), gamma]),
    }

    # Grouped 5-fold CV by IC (deterministic IC splits 0..5, 6..11, ..., 24..29)
    ss_tot = float(np.sum((log_ev - np.mean(log_ev)) ** 2))
    cv_summary = {}
    cv_preds = {}
    for mname, x_mat in models_spec.items():
        oof_pred = np.zeros_like(log_ev)
        for fold in range(5):
            test_mask = (ic_ids >= fold * 6) & (ic_ids < (fold + 1) * 6)
            oof_pred[test_mask], _ = _fit_eval_ols(x_mat[~test_mask], log_ev[~test_mask], x_mat[test_mask], log_ev[test_mask])
        rmse_ic = float(np.sqrt(np.mean((log_ev - oof_pred) ** 2)))
        r2_ic = float(1.0 - np.sum((log_ev - oof_pred) ** 2) / ss_tot)
        cv_preds[mname] = oof_pred

        # Leave-One-Viscosity-Out (5-fold by nu)
        lovo_pred = np.zeros_like(log_ev)
        for nu_v in nus:
            test_mask = np.isclose(nu_arr, nu_v)
            lovo_pred[test_mask], _ = _fit_eval_ols(x_mat[~test_mask], log_ev[~test_mask], x_mat[test_mask], log_ev[test_mask])
        rmse_lovo = float(np.sqrt(np.mean((log_ev - lovo_pred) ** 2)))
        r2_lovo = float(1.0 - np.sum((log_ev - lovo_pred) ** 2) / ss_tot)

        cv_summary[mname] = {
            "ic_5fold_rmse_logEV": rmse_ic,
            "ic_5fold_R2_logEV": r2_ic,
            "lovo_rmse_logEV": rmse_lovo,
            "lovo_R2_logEV": r2_lovo,
        }
        print(
            f"  Model {mname}: IC-CV R2={r2_ic:.4f} (RMSE={rmse_ic:.4f}), "
            f"LOVO R2={r2_lovo:.4f} (RMSE={rmse_lovo:.4f})",
            flush=True,
        )

    # Grouped bootstrap by IC (n_ic=30 clusters) for CV R2 difference (M4 - M2) and (M3 - M2)
    rng_b = np.random.default_rng(2026)
    boot_m3_m2, boot_m4_m2 = [], []
    for _ in range(2000):
        samp_ics = rng_b.integers(0, n_ic, size=n_ic)
        idx_list = np.concatenate([np.where(ic_ids == ic)[0] for ic in samp_ics])
        yb = log_ev[idx_list]
        tot_b = float(np.sum((yb - np.mean(yb)) ** 2))
        r2_2 = 1.0 - float(np.sum((yb - cv_preds["M2_log_Re_eff"][idx_list]) ** 2)) / tot_b
        r2_3 = 1.0 - float(np.sum((yb - cv_preds["M3_Gamma"][idx_list]) ** 2)) / tot_b
        r2_4 = 1.0 - float(np.sum((yb - cv_preds["M4_Gamma_plus_log_Rphys"][idx_list]) ** 2)) / tot_b
        boot_m3_m2.append(r2_3 - r2_2)
        boot_m4_m2.append(r2_4 - r2_2)

    pcorr["delta_R2_M3_minus_M2"] = {
        "est": cv_summary["M3_Gamma"]["ic_5fold_R2_logEV"] - cv_summary["M2_log_Re_eff"]["ic_5fold_R2_logEV"],
        "ci95": [float(np.percentile(boot_m3_m2, 2.5)), float(np.percentile(boot_m3_m2, 97.5))],
    }
    pcorr["delta_R2_M4_minus_M2"] = {
        "est": cv_summary["M4_Gamma_plus_log_Rphys"]["ic_5fold_R2_logEV"] - cv_summary["M2_log_Re_eff"]["ic_5fold_R2_logEV"],
        "ci95": [float(np.percentile(boot_m4_m2, 2.5)), float(np.percentile(boot_m4_m2, 97.5))],
    }
    print(f"  [Block 2 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "within_viscosity": within_nu,
        "correlations_and_partial": pcorr,
        "cv_models": cv_summary,
        "scatter_points": records,  # 150 compact dicts for Fig 13(a)
    }


# ----------------------------------------------------------------------
# Block 3: Selective Prediction Risk-Coverage Curves & Reliability N*(tau, p)
# ----------------------------------------------------------------------
def _risk_coverage_metrics(score: np.ndarray, ev: np.ndarray, tau: float, coverages: np.ndarray) -> dict:
    """Lower score = more confident/accepted."""
    n = len(ev)
    order = np.argsort(score, kind="mergesort")
    fail_sorted = (ev[order] > tau).astype(np.float64)
    risks = []
    for c in coverages:
        k = max(1, min(n, int(round(float(c) * n))))
        risks.append(float(np.mean(fail_sorted[:k])))
    aurc = float(np.trapezoid(risks, coverages) / max(coverages[-1] - coverages[0], 1e-12))
    return {"coverages": [float(c) for c in coverages], "risks": risks, "aurc": aurc}


def run_block3(bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, tri_15, x_grid, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block 3/5] Selective prediction Risk-Coverage (20 dev ICs -> fresh 50 test ICs) + hybrid cost...", flush=True)
    coverages = np.linspace(0.20, 1.00, 17)

    # 1) Burgers (nu=0.04, sig=0.15) calibration on 20 dev ICs (seed 54321), test on 50 fresh ICs (seed 20261217)
    u0_dev = sample_periodic_initial_conditions(20, x_grid, generator=torch.Generator().manual_seed(54321))
    u0_test50 = sample_periodic_initial_conditions(50, x_grid, generator=torch.Generator().manual_seed(20261217))

    def _eval_burgers_set(u0_set: torch.Tensor, sig_val: float) -> dict[str, np.ndarray]:
        nb = u0_set.shape[0]
        u_wce = _solve_wce_chunked(solve_classical_wce_burgers_vec, u0_set, 0.04, sig_val, bg_idx, tri_15, dt=2e-3, t_record=t_eval, chunk_b=15)
        gamma_arr, _ = compute_gamma_and_reeff(u0_set, u_wce[:, 0], 0.04, x_grid, t_eval)
        th = normalize_burgers_theta(torch.full((nb,), 0.04), torch.full((nb,), sig_val), bg_cfg["problem"])
        sig_b = torch.full((nb,), sig_val)
        phys_b = torch.full((nb,), 0.04)
        feats, ords = bg_idx.features(), bg_idx.orders

        ev_m = np.zeros((3, nb))
        rp_m = np.zeros((3, nb))
        er_m = np.zeros((3, nb))
        rp1_m = np.zeros((3, nb))
        for si, (_, mdl) in enumerate(bg_models):
            with torch.no_grad():
                u_hat = mdl(u0_set, th, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=ords)["u"]
            for i in range(nb):
                _, vp = compute_wce_statistics(u_hat[i])
                _, vr = compute_wce_statistics(u_wce[i])
                ev_m[si, i] = float(relative_l2_error(vp, vr))
            rd = compute_residuals_pair(mdl, u0_set, th, sig_b, phys_b, "burgers", x_grid, t_eval, bg_idx, tri_15, feats, ords)
            rp_m[si] = rd["R_phys"]
            rp1_m[si] = rd["R_p1"]
            er_m[si] = rd["E_res_Thm2"]
        return {
            "E_V": ev_m.mean(axis=0),
            "R_phys": rp_m.mean(axis=0),
            "R_p1": rp1_m.mean(axis=0),
            "E_res_Thm2": er_m.mean(axis=0),
            "Gamma": gamma_arr,
        }

    bg_dev = _eval_burgers_set(u0_dev, 0.15)
    bg_test = _eval_burgers_set(u0_test50, 0.15)
    bg_small_noise = _eval_burgers_set(u0_test50[:30], 0.05)

    # Calibrate combined predictor (Gamma, log R_phys) -> log(E_V) strictly on 20 dev ICs
    x_cal = np.column_stack([np.ones(20), bg_dev["Gamma"], np.log(bg_dev["R_phys"])])
    beta_cal, *_ = np.linalg.lstsq(x_cal, np.log(bg_dev["E_V"]), rcond=None)
    comb_test_score = np.column_stack([np.ones(50), bg_test["Gamma"], np.log(bg_test["R_phys"])]) @ beta_cal

    bg_scores = {
        "R_phys": bg_test["R_phys"],
        "E_res_Thm2": bg_test["E_res_Thm2"],
        "R_p1": bg_test["R_p1"],
        "Gamma": bg_test["Gamma"],
        "Combined": comb_test_score,
    }
    bg_rc = {}
    for tau in (0.05, 0.10, 0.20):
        base_fail = float(np.mean(bg_test["E_V"] > tau))
        t_key = f"{int(tau*100)}%"
        bg_rc[t_key] = {"Random": {"coverages": [float(c) for c in coverages], "risks": [base_fail] * len(coverages), "aurc": base_fail}}
        for sname, sarr in bg_scores.items():
            bg_rc[t_key][sname] = _risk_coverage_metrics(sarr, bg_test["E_V"], tau, coverages)

    # Measure single-query CPU check latency T_check on Burgers (1 IC, mean over 3 seeds or single seed model post-warmup)
    u0_1 = u0_test50[:1]
    th_1 = normalize_burgers_theta(torch.tensor([0.04]), torch.tensor([0.15]), bg_cfg["problem"])
    sig_1 = torch.tensor([0.15]); phys_1 = torch.tensor([0.04])
    feats_bg, ords_bg = bg_idx.features(), bg_idx.orders
    mdl_bg = bg_models[0][1]
    t_chk = []
    for it in range(7):
        t_s = time.perf_counter()
        _ = compute_residuals_pair(mdl_bg, u0_1, th_1, sig_1, phys_1, "burgers", x_grid, t_eval, bg_idx, tri_15, feats_bg, ords_bg)
        dt_chk = (time.perf_counter() - t_s)
        if it >= 2:
            t_chk.append(dt_chk)
    t_check_bg_s = float(statistics.median(t_chk))

    # 2) Allen-Cahn (eps=0.08, sig=0.12) on fresh 50 ICs
    u_wce_ac50 = _solve_wce_chunked(solve_classical_wce_allen_cahn_vec, u0_test50, 0.08, 0.12, ac_idx, tri_15, dt=2e-3, t_record=t_eval, chunk_b=15)
    th_ac = normalize_ac_theta(torch.full((50,), 0.08), torch.full((50,), 0.12), ac_cfg["problem"])
    sig_ac = torch.full((50,), 0.12); phys_ac = torch.full((50,), 0.08)
    feats_ac, ords_ac = ac_idx.features(), ac_idx.orders
    ac_ev, ac_rp, ac_er, ac_rp1 = np.zeros((3, 50)), np.zeros((3, 50)), np.zeros((3, 50)), np.zeros((3, 50))
    for si, (_, mdl) in enumerate(ac_models):
        with torch.no_grad():
            u_hat = mdl(u0_test50, th_ac, x_grid, t_eval, feats_ac, return_derivs=False, noise_amp=sig_ac, chaos_orders=ords_ac)["u"]
        for i in range(50):
            _, vp = compute_wce_statistics(u_hat[i])
            _, vr = compute_wce_statistics(u_wce_ac50[i])
            ac_ev[si, i] = float(relative_l2_error(vp, vr))
        rd = compute_residuals_pair(mdl, u0_test50, th_ac, sig_ac, phys_ac, "allen_cahn", x_grid, t_eval, ac_idx, tri_15, feats_ac, ords_ac)
        ac_rp[si] = rd["R_phys"]; ac_rp1[si] = rd["R_p1"]; ac_er[si] = rd["E_res_Thm2"]
    ac_ev_ic = ac_ev.mean(axis=0)
    ac_rc = {}
    for tau in (0.02, 0.05, 0.10):
        base_fail = float(np.mean(ac_ev_ic > tau))
        t_key = f"{int(tau*100)}%"
        ac_rc[t_key] = {"Random": {"coverages": [float(c) for c in coverages], "risks": [base_fail] * len(coverages), "aurc": base_fail}}
        for sname, sarr in [("R_phys", ac_rp.mean(axis=0)), ("E_res_Thm2", ac_er.mean(axis=0)), ("R_p1", ac_rp1.mean(axis=0))]:
            ac_rc[t_key][sname] = _risk_coverage_metrics(sarr, ac_ev_ic, tau, coverages)

    # Small-noise residual comparison at sigma=0.05 on 50 Burgers ICs
    bg_small_corr = {
        "R_phys_vs_EV": pearson_and_spearman(bg_small_noise["R_phys"], bg_small_noise["E_V"]),
        "E_res_Thm2_vs_EV": pearson_and_spearman(bg_small_noise["E_res_Thm2"], bg_small_noise["E_V"]),
        "R_p1_vs_EV": pearson_and_spearman(bg_small_noise["R_p1"], bg_small_noise["E_V"]),
        "Gamma_vs_EV": pearson_and_spearman(bg_small_noise["Gamma"], bg_small_noise["E_V"]),
        "E_V_median": float(np.median(bg_small_noise["E_V"])),
    }

    # Hybrid cost on Burgers In-Dist using T_infer=0.01575s, T_WCE=3.889s, T_check=t_check_bg_s
    t_inf_bg, t_wce_bg = 0.01575, 3.889
    hybrid_rows = []
    for c_target in (0.50, 0.70, 0.80, 0.90):
        idx_c = int(round((c_target - 0.20) / 0.05))
        t_hyb = t_inf_bg + t_check_bg_s + (1.0 - c_target) * t_wce_bg
        hybrid_rows.append({
            "coverage": c_target,
            "T_hybrid_s": t_hyb,
            "speedup_vs_WCE": t_wce_bg / t_hyb,
            "fail_risk_20pct_Rphys": bg_rc["20%"]["R_phys"]["risks"][idx_c],
            "fail_risk_20pct_Combined": bg_rc["20%"]["Combined"]["risks"][idx_c],
            "fail_risk_20pct_Random": bg_rc["20%"]["Random"]["risks"][idx_c],
        })

    # Reliability-conditioned break-even N*(tau, p) from locked 30-IC rates
    locked_rates = {
        "AdvDiff_T0": {"n_star": 3709, "rates": {"2%": 0.967, "5%": 1.000, "10%": 1.000, "20%": 1.000}},
        "AllenCahn_ID": {"n_star": 436, "rates": {"2%": 0.700, "5%": 0.900, "10%": 0.967, "20%": 1.000}},
        "Burgers_ID": {"n_star": 751, "rates": {"2%": 0.000, "5%": 0.100, "10%": 0.300, "20%": 0.833}},
    }
    n_star_rel = {}
    for bname, binfo in locked_rates.items():
        n_star_rel[bname] = {}
        for tau_s, s_rate in binfo["rates"].items():
            n_star_rel[bname][tau_s] = {
                "S_tau": s_rate,
                "p90": binfo["n_star"] if s_rate >= 0.90 else f"Not att. (S={s_rate*100:.1f}%)",
                "p95": binfo["n_star"] if s_rate >= 0.95 else f"Not att. (S={s_rate*100:.1f}%)",
            }

    print(
        f"  Burgers 50-IC AURC(20%): Random={bg_rc['20%']['Random']['aurc']:.4f}, "
        f"R_phys={bg_rc['20%']['R_phys']['aurc']:.4f}, E_res={bg_rc['20%']['E_res_Thm2']['aurc']:.4f}, "
        f"Combined={bg_rc['20%']['Combined']['aurc']:.4f}; T_check={t_check_bg_s*1e3:.1f}ms",
        flush=True,
    )
    print(f"  [Block 3 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "calib_20ic_beta": [float(v) for v in beta_cal],
        "burgers_50ic_test_stats": {
            "E_V_med": float(np.median(bg_test["E_V"])),
            "corr_R_phys": pearson_and_spearman(bg_test["R_phys"], bg_test["E_V"]),
            "corr_E_res": pearson_and_spearman(bg_test["E_res_Thm2"], bg_test["E_V"]),
            "corr_Gamma": pearson_and_spearman(bg_test["Gamma"], bg_test["E_V"]),
            "corr_Combined": pearson_and_spearman(comb_test_score, bg_test["E_V"]),
        },
        "burgers_50ic_risk_coverage": bg_rc,
        "burgers_50ic_small_noise_sig005": bg_small_corr,
        "ac_50ic_test_stats": {
            "E_V_med": float(np.median(ac_ev_ic)),
            "corr_R_phys": pearson_and_spearman(ac_rp.mean(axis=0), ac_ev_ic),
            "corr_E_res": pearson_and_spearman(ac_er.mean(axis=0), ac_ev_ic),
        },
        "ac_50ic_risk_coverage": ac_rc,
        "T_check_burgers_s": t_check_bg_s,
        "hybrid_cost_burgers": hybrid_rows,
        "reliability_conditioned_N_star": n_star_rel,
    }


# ----------------------------------------------------------------------
# Block 4: Matched 2x2 Factorial AD Microbenchmark Across 1D & 2D Grids
# ----------------------------------------------------------------------
class MatchedMonolithicNet(nn.Module):
    """Monolithic shared trunk (dim_in -> [128,128,128] -> r) supporting Reverse AD and Forward JVP."""

    def __init__(self, branch_in: int, coord_dim: int, chaos_feat_dim: int, r: int = 128) -> None:
        super().__init__()
        self.branch = build_mlp(branch_in, [128, 128, 128], r, activation="tanh")
        self.trunk = build_mlp(coord_dim, [128, 128, 128], r, activation="tanh")
        self.chaos = build_mlp(chaos_feat_dim, [64, 64], r, activation="tanh")
        self.coord_dim = coord_dim

    def step_rev_ad(self, u0: torch.Tensor, theta: torch.Tensor, coords: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        b = self.branch(torch.cat([u0, theta], dim=-1))  # (B, r)
        c = self.chaos(feats)  # (J, r)
        tau = self.trunk(coords)  # (N_p, r)
        if self.coord_dim == 2:
            # 1D + t: compute exact Jacobian of trunk R^r wrt (x, t) via vectorized per-latent-dim?
            # Fair Reverse AD directly on trunk(coords) outputs r channels via r reverse passes OR modewise:
            # Use vectorized JVP-vs-VJP fairness: compute vjp per r latent channel? Actually trunk_out is (N_p, r):
            # Reverse AD computes du_m/d(x,t) over each output channel m=1..J or latent r=1..r; compare standard modewise vs matched JVP!
            # Use trunk reverse AD per latent dim? Wait: standard PyTorch reverse AD on scalar u_m requires J passes;
            # on trunk(coords) of width r=128 requires r passes. Let's run standard reverse AD over trunk's min(J, r) or explicit modewise J!
            g_t_cols, g_x_cols, g_xx_cols = [], [], []
            for r_i in range(tau.shape[1]):
                g1 = torch.autograd.grad(tau[:, r_i].sum(), coords, create_graph=True)[0]
                gx_i, gt_i = g1[:, 0], g1[:, 1]
                gxx_i = torch.autograd.grad(gx_i.sum(), coords, create_graph=True)[0][:, 0]
                g_x_cols.append(gx_i); g_t_cols.append(gt_i); g_xx_cols.append(gxx_i)
            tau_x = torch.stack(g_x_cols, dim=-1)
            tau_t = torch.stack(g_t_cols, dim=-1)
            tau_xx = torch.stack(g_xx_cols, dim=-1)
            u = torch.einsum("br,mr,pr->bmp", b, c, tau)
            ux = torch.einsum("br,mr,pr->bmp", b, c, tau_x)
            ut = torch.einsum("br,mr,pr->bmp", b, c, tau_t)
            uxx = torch.einsum("br,mr,pr->bmp", b, c, tau_xx)
            return ((ut + u * ux - 0.05 * uxx) ** 2).mean()
        else:
            # 2D + t: coords = [x, y, t]
            g_t_cols, g_x_cols, g_y_cols, g_lap_cols = [], [], [], []
            for r_i in range(tau.shape[1]):
                g1 = torch.autograd.grad(tau[:, r_i].sum(), coords, create_graph=True)[0]
                gx_i, gy_i, gt_i = g1[:, 0], g1[:, 1], g1[:, 2]
                gxx_i = torch.autograd.grad(gx_i.sum(), coords, create_graph=True)[0][:, 0]
                gyy_i = torch.autograd.grad(gy_i.sum(), coords, create_graph=True)[0][:, 1]
                g_x_cols.append(gx_i); g_y_cols.append(gy_i); g_t_cols.append(gt_i); g_lap_cols.append(gxx_i + gyy_i)
            tau_x = torch.stack(g_x_cols, dim=-1); tau_y = torch.stack(g_y_cols, dim=-1)
            tau_t = torch.stack(g_t_cols, dim=-1); tau_lap = torch.stack(g_lap_cols, dim=-1)
            u = torch.einsum("br,mr,pr->bmp", b, c, tau)
            ux = torch.einsum("br,mr,pr->bmp", b, c, tau_x)
            uy = torch.einsum("br,mr,pr->bmp", b, c, tau_y)
            ut = torch.einsum("br,mr,pr->bmp", b, c, tau_t)
            ulap = torch.einsum("br,mr,pr->bmp", b, c, tau_lap)
            return ((ut + 0.3 * ux + 0.3 * uy - 0.05 * ulap + 0.0 * u) ** 2).mean()

    def step_fwd_jvp(self, u0: torch.Tensor, theta: torch.Tensor, coords: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        b = self.branch(torch.cat([u0, theta], dim=-1))
        c = self.chaos(feats)
        ones = torch.ones_like(coords[:, 0]); zeros = torch.zeros_like(coords[:, 0])
        if self.coord_dim == 2:
            ex = torch.stack([ones, zeros], dim=-1); et = torch.stack([zeros, ones], dim=-1)
            tau, tau_x = f_jvp(self.trunk, (coords,), (ex,))
            _, tau_t = f_jvp(self.trunk, (coords,), (et,))
            _, tau_xx = f_jvp(lambda z: f_jvp(self.trunk, (z,), (ex,))[1], (coords,), (ex,))
            u = torch.einsum("br,mr,pr->bmp", b, c, tau)
            ux = torch.einsum("br,mr,pr->bmp", b, c, tau_x)
            ut = torch.einsum("br,mr,pr->bmp", b, c, tau_t)
            uxx = torch.einsum("br,mr,pr->bmp", b, c, tau_xx)
            return ((ut + u * ux - 0.05 * uxx) ** 2).mean()
        else:
            ex = torch.stack([ones, zeros, zeros], dim=-1)
            ey = torch.stack([zeros, ones, zeros], dim=-1)
            et = torch.stack([zeros, zeros, ones], dim=-1)
            tau, tau_x = f_jvp(self.trunk, (coords,), (ex,))
            _, tau_y = f_jvp(self.trunk, (coords,), (ey,))
            _, tau_t = f_jvp(self.trunk, (coords,), (et,))
            _, tau_xx = f_jvp(lambda z: f_jvp(self.trunk, (z,), (ex,))[1], (coords,), (ex,))
            _, tau_yy = f_jvp(lambda z: f_jvp(self.trunk, (z,), (ey,))[1], (coords,), (ey,))
            u = torch.einsum("br,mr,pr->bmp", b, c, tau)
            ux = torch.einsum("br,mr,pr->bmp", b, c, tau_x)
            uy = torch.einsum("br,mr,pr->bmp", b, c, tau_y)
            ut = torch.einsum("br,mr,pr->bmp", b, c, tau_t)
            ulap = torch.einsum("br,mr,pr->bmp", b, c, tau_xx + tau_yy)
            return ((ut + 0.3 * ux + 0.3 * uy - 0.05 * ulap + 0.0 * u) ** 2).mean()


class MatchedSeparableNet(nn.Module):
    """Separable trunk (1D/2D space + 1D time -> [128,128,128] -> r) supporting Reverse AD and Forward JVP."""

    def __init__(self, branch_in: int, is_2d: bool, chaos_feat_dim: int, r: int = 128) -> None:
        super().__init__()
        self.is_2d = is_2d
        self.branch = build_mlp(branch_in, [128, 128, 128], r, activation="tanh")
        self.trunk_x = build_mlp(1, [128, 128, 128], r, activation="tanh")
        self.trunk_y = build_mlp(1, [128, 128, 128], r, activation="tanh") if is_2d else None
        self.trunk_t = build_mlp(1, [128, 128, 128], r, activation="tanh")
        self.chaos = build_mlp(chaos_feat_dim, [64, 64], r, activation="tanh")

    def _contract_1d(self, b, c, tx, tx_x, tx_xx, tt, tt_t) -> torch.Tensor:
        bc = torch.einsum("br,mr->bmr", b, c)  # (B, J, r)
        nx, nt, r = tx.shape[0], tt.shape[0], tx.shape[1]
        def _g(ax, at):
            xt = (ax[:, None, :] * at[None, :, :]).reshape(nx * nt, r)
            return torch.einsum("bmr,pr->bmp", bc, xt)
        u = _g(tx, tt); ux = _g(tx_x, tt); ut = _g(tx, tt_t); uxx = _g(tx_xx, tt)
        return ((ut + u * ux - 0.05 * uxx) ** 2).mean()

    def _contract_2d(self, b, c, tx, tx_x, tx_xx, ty, ty_y, ty_yy, tt, tt_t) -> torch.Tensor:
        bc = torch.einsum("br,mr->bmr", b, c)
        nx, ny, nt, r = tx.shape[0], ty.shape[0], tt.shape[0], tx.shape[1]
        def _g(ax, ay, at):
            xyt = (ax[:, None, None, :] * ay[None, :, None, :] * at[None, None, :, :]).reshape(nx * ny * nt, r)
            return torch.einsum("bmr,pr->bmp", bc, xyt)
        u = _g(tx, ty, tt)
        ux = _g(tx_x, ty, tt)
        uy = _g(tx, ty_y, tt)
        ut = _g(tx, ty, tt_t)
        ulap = _g(tx_xx, ty, tt) + _g(tx, ty_yy, tt)
        return ((ut + 0.3 * ux + 0.3 * uy - 0.05 * ulap + 0.0 * u) ** 2).mean()

    def step_rev_ad(self, u0, theta, grids, feats) -> torch.Tensor:
        b = self.branch(torch.cat([u0, theta], dim=-1))
        c = self.chaos(feats)
        if not self.is_2d:
            xg, tg = grids
            tx = self.trunk_x(xg[:, None]); tt = self.trunk_t(tg[:, None])
            gx_l, gxx_l, gt_l = [], [], []
            for ri in range(tx.shape[1]):
                gx = torch.autograd.grad(tx[:, ri].sum(), xg, create_graph=True)[0]
                gxx = torch.autograd.grad(gx.sum(), xg, create_graph=True)[0]
                gt = torch.autograd.grad(tt[:, ri].sum(), tg, create_graph=True)[0]
                gx_l.append(gx); gxx_l.append(gxx); gt_l.append(gt)
            return self._contract_1d(b, c, tx, torch.stack(gx_l, -1), torch.stack(gxx_l, -1), tt, torch.stack(gt_l, -1))
        else:
            xg, yg, tg = grids
            tx = self.trunk_x(xg[:, None]); ty = self.trunk_y(yg[:, None]); tt = self.trunk_t(tg[:, None])
            gx_l, gxx_l, gy_l, gyy_l, gt_l = [], [], [], [], []
            for ri in range(tx.shape[1]):
                gx = torch.autograd.grad(tx[:, ri].sum(), xg, create_graph=True)[0]
                gxx = torch.autograd.grad(gx.sum(), xg, create_graph=True)[0]
                gy = torch.autograd.grad(ty[:, ri].sum(), yg, create_graph=True)[0]
                gyy = torch.autograd.grad(gy.sum(), yg, create_graph=True)[0]
                gt = torch.autograd.grad(tt[:, ri].sum(), tg, create_graph=True)[0]
                gx_l.append(gx); gxx_l.append(gxx); gy_l.append(gy); gyy_l.append(gyy); gt_l.append(gt)
            return self._contract_2d(
                b, c, tx, torch.stack(gx_l, -1), torch.stack(gxx_l, -1),
                ty, torch.stack(gy_l, -1), torch.stack(gyy_l, -1), tt, torch.stack(gt_l, -1),
            )

    def step_fwd_jvp(self, u0, theta, grids, feats) -> torch.Tensor:
        b = self.branch(torch.cat([u0, theta], dim=-1))
        c = self.chaos(feats)
        if not self.is_2d:
            xg, tg = grids
            ox, ot = torch.ones_like(xg), torch.ones_like(tg)
            fx = lambda z: self.trunk_x(z[:, None])
            ft = lambda z: self.trunk_t(z[:, None])
            tx, tx_x = f_jvp(fx, (xg,), (ox,))
            _, tx_xx = f_jvp(lambda z: f_jvp(fx, (z,), (ox,))[1], (xg,), (ox,))
            tt, tt_t = f_jvp(ft, (tg,), (ot,))
            return self._contract_1d(b, c, tx, tx_x, tx_xx, tt, tt_t)
        else:
            xg, yg, tg = grids
            ox, oy, ot = torch.ones_like(xg), torch.ones_like(yg), torch.ones_like(tg)
            fx = lambda z: self.trunk_x(z[:, None])
            fy = lambda z: self.trunk_y(z[:, None])
            ft = lambda z: self.trunk_t(z[:, None])
            tx, tx_x = f_jvp(fx, (xg,), (ox,))
            _, tx_xx = f_jvp(lambda z: f_jvp(fx, (z,), (ox,))[1], (xg,), (ox,))
            ty, ty_y = f_jvp(fy, (yg,), (oy,))
            _, ty_yy = f_jvp(lambda z: f_jvp(fy, (z,), (oy,))[1], (yg,), (oy,))
            tt, tt_t = f_jvp(ft, (tg,), (ot,))
            return self._contract_2d(b, c, tx, tx_x, tx_xx, ty, ty_y, ty_yy, tt, tt_t)


def _time_bench(fn, model: nn.Module, n_warm: int = 2, n_rep: int = 5) -> dict:
    times = []
    peak_bytes = 0
    for it in range(n_warm + n_rep):
        model.zero_grad(set_to_none=True)
        if it == n_warm:
            tracemalloc.start()
        t_s = time.perf_counter()
        loss = fn()
        loss.backward()
        dt = (time.perf_counter() - t_s) * 1000.0
        if it == n_warm:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        if it >= n_warm:
            times.append(dt)
    return {"median_ms": float(statistics.median(times)), "peak_mem_mb": float(peak_bytes / (1024.0 ** 2))}


def run_block4a_1d() -> list:
    t0 = time.perf_counter()
    print("[Block 4a/5] Matched 2x2 factorial AD microbenchmark (1D J=136, B=8, r=128)...", flush=True)
    device = torch.device("cpu")
    bs, r = 8, 128

    idx_136 = MultiIndexSet(15, 2)
    feats_136 = idx_136.features(device=device)
    u0_1d = torch.randn(bs, 64, device=device)
    th_1d = torch.randn(bs, 2, device=device)
    t_grid_1d = torch.linspace(0.0, 1.0, 24, device=device)

    rows_1d = []
    for nx in (32, 64, 128, 256):
        xg = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
        xx, tt = torch.meshgrid(xg, t_grid_1d, indexing="ij")
        xt = torch.stack([xx.reshape(-1), tt.reshape(-1)], dim=-1)

        mono = MatchedMonolithicNet(66, 2, feats_136.shape[-1], r=r)
        sep = MatchedSeparableNet(66, False, feats_136.shape[-1], r=r)

        res_mr = _time_bench(lambda: mono.step_rev_ad(u0_1d, th_1d, xt.detach().clone().requires_grad_(True), feats_136), mono, n_warm=1, n_rep=2)
        res_mj = _time_bench(lambda: mono.step_fwd_jvp(u0_1d, th_1d, xt, feats_136), mono)
        res_sr = _time_bench(lambda: sep.step_rev_ad(u0_1d, th_1d, (xg.detach().clone().requires_grad_(True), t_grid_1d.detach().clone().requires_grad_(True)), feats_136), sep)
        res_sj = _time_bench(lambda: sep.step_fwd_jvp(u0_1d, th_1d, (xg, t_grid_1d), feats_136), sep)

        row = {
            "nx": nx, "nt": 24, "np": nx * 24, "J": 136,
            "mono_rev_ad": res_mr, "mono_fwd_jvp": res_mj,
            "sep_rev_ad": res_sr, "sep_fwd_jvp": res_sj,
        }
        rows_1d.append(row)
        print(
            f"  1D Nx={nx:3d} (Np={nx*24:4d}): MonoRev={res_mr['median_ms']:.1f}ms, MonoJVP={res_mj['median_ms']:.1f}ms, "
            f"SepRev={res_sr['median_ms']:.1f}ms, SepJVP={res_sj['median_ms']:.1f}ms",
            flush=True,
        )

    print(f"  [Block 4a done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return rows_1d


def run_block4b_2d() -> list:
    t0 = time.perf_counter()
    print("[Block 4b/5] Matched 2x2 factorial AD microbenchmark (2D grids, B=8, r=128)...", flush=True)
    device = torch.device("cpu")
    bs, r = 8, 128

    idx_136 = MultiIndexSet(15, 2)
    feats_136 = idx_136.features(device=device)
    idx_55 = MultiIndexSet(9, 2)
    feats_55 = idx_55.features(device=device)
    u0_2d = torch.randn(bs, 144, device=device)
    th_2d = torch.randn(bs, 2, device=device)

    rows_2d = []
    for nxy, nt, j_m, feats in [(10, 10, 55, feats_55), (14, 10, 55, feats_55), (20, 10, 55, feats_55), (14, 10, 136, feats_136)]:
        xg = torch.linspace(0.0, 1.0, nxy + 1, device=device)[:-1]
        yg = torch.linspace(0.0, 1.0, nxy + 1, device=device)[:-1]
        tg = torch.linspace(0.0, 0.5, nt, device=device)
        xx, yy, tt = torch.meshgrid(xg, yg, tg, indexing="ij")
        xyt = torch.stack([xx.reshape(-1), yy.reshape(-1), tt.reshape(-1)], dim=-1)

        mono = MatchedMonolithicNet(146, 3, feats.shape[-1], r=r)
        sep = MatchedSeparableNet(146, True, feats.shape[-1], r=r)

        res_mr = _time_bench(lambda: mono.step_rev_ad(u0_2d, th_2d, xyt.detach().clone().requires_grad_(True), feats), mono, n_warm=1, n_rep=2)
        res_mj = _time_bench(lambda: mono.step_fwd_jvp(u0_2d, th_2d, xyt, feats), mono)
        res_sr = _time_bench(lambda: sep.step_rev_ad(u0_2d, th_2d, (xg.detach().clone().requires_grad_(True), yg.detach().clone().requires_grad_(True), tg.detach().clone().requires_grad_(True)), feats), sep)
        res_sj = _time_bench(lambda: sep.step_fwd_jvp(u0_2d, th_2d, (xg, yg, tg), feats), sep)

        row = {
            "grid": f"{nxy}x{nxy}x{nt}", "np": nxy * nxy * nt, "J": j_m,
            "mono_rev_ad": res_mr, "mono_fwd_jvp": res_mj,
            "sep_rev_ad": res_sr, "sep_fwd_jvp": res_sj,
            "speedup_sepjvp_vs_monojvp": res_mj["median_ms"] / res_sj["median_ms"],
        }
        rows_2d.append(row)
        print(
            f"  2D {row['grid']} (Np={row['np']:4d}, J={j_m}): MonoRev={res_mr['median_ms']:.1f}ms, "
            f"MonoJVP={res_mj['median_ms']:.1f}ms, SepRev={res_sr['median_ms']:.1f}ms, "
            f"SepJVP={res_sj['median_ms']:.1f}ms (SepJVP/MonoJVP={row['speedup_sepjvp_vs_monojvp']:.2f}x faster)",
            flush=True,
        )

    print(f"  [Block 4b done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return rows_2d


# ----------------------------------------------------------------------
# Block 5: Multi-IC Common-Denominator Error Budget & chi_V Distribution
# ----------------------------------------------------------------------
def run_block5(bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, tri_15, x_grid, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block 5/5] Multi-IC common-denominator error budget & chi_V distribution (12 ICs x 4 regimes, 2k MC split)...", flush=True)
    n_ic = 12
    u0_12 = sample_periodic_initial_conditions(n_ic, x_grid, generator=torch.Generator().manual_seed(20261218))

    regimes = [
        ("burgers_id", "burgers", 0.04, 0.15, bg_models, bg_cfg, bg_idx),
        ("burgers_low_nu", "burgers", 0.02, 0.15, bg_models, bg_cfg, bg_idx),
        ("ac_id", "allen_cahn", 0.08, 0.12, ac_models, ac_cfg, ac_idx),
        ("ac_ood", "allen_cahn", 0.06, 0.28, ac_models, ac_cfg, ac_idx),
    ]

    budget = {}
    for rname, kind, phys_p, sig_p, models, cfg, idx_set in regimes:
        if kind == "burgers":
            u_wce = _solve_wce_chunked(solve_classical_wce_burgers_vec, u0_12, phys_p, sig_p, idx_set, tri_15, dt=2e-3, t_record=t_eval, chunk_b=15)
            th = normalize_burgers_theta(torch.full((n_ic,), phys_p), torch.full((n_ic,), sig_p), cfg["problem"])
            mc_fn = solve_mc_burgers_1d
        else:
            u_wce = _solve_wce_chunked(solve_classical_wce_allen_cahn_vec, u0_12, phys_p, sig_p, idx_set, tri_15, dt=2e-3, t_record=t_eval, chunk_b=15)
            th = normalize_ac_theta(torch.full((n_ic,), phys_p), torch.full((n_ic,), sig_p), cfg["problem"])
            mc_fn = solve_mc_allen_cahn_1d

        sig_b = torch.full((n_ic,), sig_p)
        feats, ords = idx_set.features(), idx_set.orders
        v_nn_all = []
        for _, mdl in models:
            with torch.no_grad():
                u_hat = mdl(u0_12, th, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=ords)["u"]
            v_nn_all.append((u_hat[:, 1:] ** 2).sum(dim=1))  # (12, Nx, Nt)

        e_nn_mc, e_wce_mc, e_tot_mc, chi_v, mc_floor = [], [], [], [], []
        for i in range(n_ic):
            mc1 = mc_fn(u0_12[i], t_eval, phys_p, sig_p, num_modes_kx=3, num_samples=1000, dt=1e-3, seed=5000 + i * 2)
            mc2 = mc_fn(u0_12[i], t_eval, phys_p, sig_p, num_modes_kx=3, num_samples=1000, dt=1e-3, seed=5001 + i * 2)
            v_mc1, v_mc2 = mc1["var"], mc2["var"]
            v_mc = 0.5 * (v_mc1 + v_mc2)
            denom = float(torch.linalg.norm(v_mc).clamp_min(1e-18).item())
            # Independent split-half sampling uncertainty of the 2k average: ||V_1 - V_2|| / (2 ||V_mc||)
            mc_floor.append(float(torch.linalg.norm(v_mc1 - v_mc2).item() / (2.0 * denom)))

            _, v_wce = compute_wce_statistics(u_wce[i])
            d_wce = v_wce - v_mc
            nw = float(torch.linalg.norm(d_wce).item())

            enn_s, etot_s, chi_s = [], [], []
            for s_idx in range(len(models)):
                d_nn = v_nn_all[s_idx][i] - v_wce
                d_tot = v_nn_all[s_idx][i] - v_mc
                nnn = float(torch.linalg.norm(d_nn).item())
                ntot = float(torch.linalg.norm(d_tot).item())
                # Verify exact interaction identity: ||d_tot||^2 = ||d_nn||^2 + ||d_wce||^2 + 2 <d_nn, d_wce>
                ip = float((d_nn * d_wce).sum().item())
                assert abs((nnn ** 2 + nw ** 2 + 2.0 * ip) - ntot ** 2) / max(ntot ** 2, 1e-12) < 1e-5
                enn_s.append(nnn / denom)
                etot_s.append(ntot / denom)
                chi_s.append(ip / max(nnn * nw, 1e-18))

            e_wce_mc.append(nw / denom)
            e_nn_mc.append(statistics.mean(enn_s))
            e_tot_mc.append(statistics.mean(etot_s))
            chi_v.append(statistics.mean(chi_s))

        budget[rname] = {
            "e_nn_mc_norm": iqr_summary(np.array(e_nn_mc)),
            "e_wce_mc_norm": iqr_summary(np.array(e_wce_mc)),
            "e_tot_mc_norm": iqr_summary(np.array(e_tot_mc)),
            "chi_V": iqr_summary(np.array(chi_v)),
            "mc_half_noise_floor": iqr_summary(np.array(mc_floor)),
            "frac_negative_chi_V": float(np.mean(np.array(chi_v) < 0.0)),
        }
        print(
            f"  Budget {rname}: e_NN={budget[rname]['e_nn_mc_norm']['median']:.4f}, "
            f"e_WCE={budget[rname]['e_wce_mc_norm']['median']:.4f}, "
            f"e_tot={budget[rname]['e_tot_mc_norm']['median']:.4f}, "
            f"chi_V={budget[rname]['chi_V']['median']:+.3f} (neg={budget[rname]['frac_negative_chi_V']*100:.0f}%), "
            f"MC_floor={budget[rname]['mc_half_noise_floor']['median']:.4f}",
            flush=True,
        )

    print(f"  [Block 5 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return budget


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=str, nargs="+", default=["1", "2", "3", "4a", "4b", "5"])
    args = parser.parse_args()
    blocks = set(args.blocks)
    if "4" in blocks:
        blocks.update({"4a", "4b"})

    t_start = time.time()
    torch.set_num_threads(4)
    device = torch.device("cpu")
    x_grid = torch.linspace(0.0, 1.0, 65, device=device)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21, device=device)

    out_path = RESULTS_DIR / "jcp_strengthen_v6.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    need_bg_ac = any(b in blocks for b in ("1", "2", "3", "5"))
    need_ad = "1" in blocks

    if need_ad:
        ad_models, ad_cfg, ad_idx = load_selected_v3_ensemble("advdiff", device=device)
    if need_bg_ac:
        bg_models, bg_cfg, bg_idx = load_selected_v3_ensemble("burgers", device=device)
        ac_models, ac_cfg, ac_idx = load_selected_v3_ensemble("allen_cahn", device=device)
        tri_15 = WickTripleProduct(bg_idx).to(device)

    def _save():
        out["elapsed_s"] = time.time() - t_start
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    if "1" in blocks:
        out["block1_modal_seed_audit"] = run_block1(ad_models, ad_cfg, ad_idx, bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, tri_15, x_grid, t_eval)
        _save()
    if "2" in blocks:
        out["block2_controlled_150"] = run_block2(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval)
        _save()
    if "3" in blocks:
        out["block3_selective_prediction"] = run_block3(bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, tri_15, x_grid, t_eval)
        _save()
    if "4a" in blocks:
        b4 = out.get("block4_ad_factorial", {})
        b4["grid_1d_j136"] = run_block4a_1d()
        out["block4_ad_factorial"] = b4
        _save()
    if "4b" in blocks:
        b4 = out.get("block4_ad_factorial", {})
        b4["grid_2d"] = run_block4b_2d()
        out["block4_ad_factorial"] = b4
        _save()
    if "5" in blocks:
        out["block5_error_budget"] = run_block5(bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, tri_15, x_grid, t_eval)
        _save()

    print(f"Saved JCP strengthen audit to {out_path} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
