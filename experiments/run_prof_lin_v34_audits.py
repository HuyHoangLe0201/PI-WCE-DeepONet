"""Phase 1 zero-retraining statistical, diagnostic, and consistency audits for v34 (Prof. Lin).

Blocks:
  1. A7  : Out-of-sample 90%/95% prediction intervals on untouched 75-case holdout (M6 & M_red),
           IC-cluster-adjusted variance check, and orthogonalized matched-Gamma_det vs 1/nu audit.
  2. A8  : Pre-registered selective prediction (Ens3 Combined pre-selected on dev20+val50),
           expanded calibration set n_cal=100 (fresh disjoint seed 20261222), Learn-then-Test (LTT)
           Bonferroni-10 FWER threshold selection, exact 95% Clopper-Pearson CIs on realized coverage,
           hybrid break-even N_hyb^*, and true-negative stress test on nu=0.015 and sigma=0.35.
  3. A9  : Non-band-limited C^0 piecewise-linear (periodic tent) IC aliasing test on frozen
           Burgers and Allen-Cahn 3-seed ensembles vs fine-grid (Nx=256) and sensor-grid (Nx=64) WCE.
  4. A18 : Markovian rollout per-window (s=1..S) error growth and out-of-band (k>3) Fourier energy
           shift diagnostic on Adv-Diff OOD (T=4, S=4) and Allen-Cahn ID/OOD (T=3, S=3).
  5. A12 : Expanded checkpoint development study for tab:val_metric_study (all deduplicated
           architecture-compatible Burgers v3 checkpoints across kaggle_v3_final, _sweep_v3, _sweep_v4ft).
  6. L70/L72/L81/L82 & A16 :
           - Log-log slopes of mean-shift gradient int||d_x(U_0 - u_det)||_inf & Z_0 vs sigma
           - Full quantile summaries (min/P25/med/P75/P90/max) of Cor. 3 across 50 Burgers cases
           - Locked 30-IC per-shell errors (e1, e2, B_tot) for Burgers ID and OOD
  7. A6 & A11 :
           - Unified CPU seed-999 3,000-MC variance bootstrap SEs for Adv-Diff Test 0 & Test 1
           - Converged 8,000-ep Burgers fine-tuning comparison (init / ctrl eps_c=1.0 / c0 eps_c=0.0)

Saves JSON to results/revision/prof_lin_v34_audits.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.stats
import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "revision"
sys.path.insert(0, str(ROOT))

from experiments.audit_markovian_rollout import _run_markov_rollout
from experiments.revision_utils import (
    load_selected_v3_ensemble,
    normalize_ac_theta,
    normalize_advdiff_theta,
    normalize_burgers_theta,
    solve_classical_wce_allen_cahn_vec,
    solve_classical_wce_burgers_vec,
)
from experiments.run_kaggle_v3_suite import build_v3_model
from experiments.study_val_metrics_cpu import _compute_metrics_from_residual, _spearman
from experiments.sweep_v4_finetune_cpu import DEV_REGIMES, _load_v3_cfg_and_ckpt
from experiments.run_jcp_strengthen_v6 import (
    _solve_wce_chunked,
    compute_gamma_and_reeff,
    compute_residuals_pair,
    pearson_and_spearman,
)
from experiments.run_jcp_strengthen_v7 import (
    clopper_pearson_lcb,
    clopper_pearson_ucb,
    solve_det_burgers_vec,
    upsample_fourier_ic,
)
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_deterministic_advection_diffusion,
    solve_exact_wce_advection_diffusion,
    solve_mc_advection_diffusion,
    solve_mc_allen_cahn_1d,
)
from src.training import compute_burgers_wce_loss, relative_l2_error
from src.utils import load_config
from src.wce import MultiIndexSet, WickTripleProduct, eval_wick_hermite_basis


def _cp_two_sided(k: int, n: int, alpha: float = 0.05) -> List[float]:
    if n <= 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(scipy.stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(scipy.stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [lo, hi]


def _quantiles(arr: Sequence[float]) -> Dict[str, float]:
    a = np.asarray([v for v in arr if v is not None and np.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "min": float(np.min(a)),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "p75": float(np.percentile(a, 75)),
        "p90": float(np.percentile(a, 90)),
        "max": float(np.max(a)),
        "mean": float(np.mean(a)),
    }


def _trig_interp_eval(u0_sens: torch.Tensor, x_eval: torch.Tensor) -> torch.Tensor:
    """Evaluate exact periodic trigonometric interpolant I_{N_s}[u_0](x_eval)."""
    # u0_sens: (B, N_s), x_eval: (N_ref,) in [0, 1)
    bs, ns = u0_sens.shape
    assert ns % 2 == 0
    spec = torch.fft.rfft(u0_sens.double(), dim=-1)  # (B, ns//2 + 1)
    ks = torch.arange(ns // 2 + 1, dtype=torch.float64, device=u0_sens.device)
    weights = torch.full((ns // 2 + 1,), 2.0 / ns, dtype=torch.float64, device=u0_sens.device)
    weights[0] = 1.0 / ns
    weights[-1] = 1.0 / ns
    # Real part of sum_k (w_k * spec_k) * exp(i 2 pi k x)
    angles = 2.0 * math.pi * ks.unsqueeze(1) * x_eval.double().unsqueeze(0)  # (K, N_ref)
    cos_m = torch.cos(angles)
    sin_m = torch.sin(angles)
    re_c = spec.real * weights.unsqueeze(0)
    im_c = spec.imag * weights.unsqueeze(0)
    return re_c @ cos_m - im_c @ sin_m


def _sample_c0_tent_ics(n_ic: int, x_grid: torch.Tensor, seed: int = 20261225) -> torch.Tensor:
    """Non-band-limited C^0 periodic piecewise-linear (tent) ICs with k^{-2} Fourier decay."""
    gen = torch.Generator().manual_seed(seed)
    base = torch.empty((n_ic, 1)).uniform_(0.6, 1.2, generator=gen)
    amp = torch.empty((n_ic, 1)).uniform_(0.3, 0.7, generator=gen)
    apex = torch.empty((n_ic, 1)).uniform_(0.0, 1.0, generator=gen)
    xg = x_grid.cpu().double().unsqueeze(0)
    d = torch.abs((xg - apex.double() + 0.5) % 1.0 - 0.5)  # in [0, 0.5]
    tent = 1.0 - 4.0 * d  # +1 at apex, -1 at antipode
    return (base.double() + amp.double() * tent).to(x_grid.dtype)


# ---------------------------------------------------------------------------
# Block 1: A7 — Out-of-sample 90%/95% Prediction Intervals & Orthogonalized Design
# ---------------------------------------------------------------------------
def run_block1_a7(x_grid: torch.Tensor, t_eval: torch.Tensor) -> dict:
    t0 = time.perf_counter()
    print("[Block 1/7] A7: Holdout 90%/95% prediction intervals & orthogonalized Gamma_det vs 1/nu...", flush=True)
    v6 = json.loads((RESULTS_DIR / "jcp_strengthen_v6.json").read_text(encoding="utf-8"))
    v9 = json.loads((RESULTS_DIR / "jcp_strengthen_v9.json").read_text(encoding="utf-8"))
    pts_tr = v6["block2_controlled_150"]["scatter_points"]
    recs_ho = v9["block3_independent_75case_red_confirm"]["records"]

    # Recompute exact standalone Gamma_det on the 150 training sweep cases (matches v7/v8 identically)
    n_ic_tr = 30
    nus_tr = [0.015, 0.025, 0.04, 0.06, 0.08]
    u0_30 = sample_periodic_initial_conditions(n_ic_tr, x_grid, generator=torch.Generator().manual_seed(20261216))
    gdet_map = {}
    for nu_v in nus_tr:
        u_det = solve_det_burgers_vec(u0_30, nu_v, dt=2e-3, t_record=t_eval)
        g_det, _ = compute_gamma_and_reeff(u0_30, u_det, nu_v, x_grid, t_eval)
        for i in range(n_ic_tr):
            gdet_map[(i, nu_v)] = float(g_det[i])

    tr_nu = np.array([r["nu"] for r in pts_tr], dtype=np.float64)
    tr_ic = np.array([r["ic_id"] for r in pts_tr], dtype=np.int64)
    tr_gd = np.array([gdet_map[(r["ic_id"], r["nu"])] for r in pts_tr], dtype=np.float64)
    tr_ev = np.array([r["E_V"] for r in pts_tr], dtype=np.float64)
    tr_y = np.log(tr_ev)

    ho_nu = np.array([r["nu"] for r in recs_ho], dtype=np.float64)
    ho_gd = np.array([r["Gamma_det"] for r in recs_ho], dtype=np.float64)
    ho_ev = np.array([r["E_V_mean3"] for r in recs_ho], dtype=np.float64)
    ho_y = np.log(ho_ev)
    ss_tot_ho = float(np.sum((ho_y - np.mean(ho_y)) ** 2))

    # 1) Unrestricted M6: log E_V = b0 + a * log(1/nu) + b * log(Gamma_det)
    x_tr_m6 = np.column_stack([np.ones(len(tr_y)), np.log(1.0 / tr_nu), np.log(tr_gd)])
    x_ho_m6 = np.column_stack([np.ones(len(ho_y)), np.log(1.0 / ho_nu), np.log(ho_gd)])
    beta_m6, *_ = np.linalg.lstsq(x_tr_m6, tr_y, rcond=None)
    res_tr_m6 = tr_y - x_tr_m6 @ beta_m6
    df_m6 = len(tr_y) - 3
    s_m6 = float(np.sqrt(np.sum(res_tr_m6 ** 2) / df_m6))
    xtx_inv_m6 = np.linalg.inv(x_tr_m6.T @ x_tr_m6)
    pred_ho_m6 = x_ho_m6 @ beta_m6
    se_pi_m6 = s_m6 * np.sqrt(1.0 + np.sum((x_ho_m6 @ xtx_inv_m6) * x_ho_m6, axis=1))

    # 2) Reduced M_red: log E_V = log C_red + log(Gamma_det / nu*)  (L=1, T=1 => nu*=nu)
    off_tr = np.log(tr_gd / tr_nu)
    off_ho = np.log(ho_gd / ho_nu)
    log_cred = float(np.mean(tr_y - off_tr))
    res_tr_red = (tr_y - off_tr) - log_cred
    df_red = len(tr_y) - 1
    s_red = float(np.sqrt(np.sum(res_tr_red ** 2) / df_red))
    pred_ho_red = log_cred + off_ho
    se_pi_red = s_red * np.sqrt(1.0 + 1.0 / len(tr_y))

    # Also IC-cluster-adjusted variance (treating 30 ICs as effective n_eff for mean uncertainty)
    ic_means_red = np.array([np.mean(res_tr_red[tr_ic == i]) for i in range(n_ic_tr)])
    se_mean_cl = float(np.std(ic_means_red, ddof=1) / math.sqrt(n_ic_tr))
    se_pi_red_cl = np.sqrt(s_red ** 2 + se_mean_cl ** 2)

    def _pi_stats(y_true, y_pred, se_vec, df, se_cl_vec=None):
        res = y_true - y_pred
        r2 = float(1.0 - np.sum(res ** 2) / ss_tot_ho)
        rmse = float(np.sqrt(np.mean(res ** 2)))
        mult = np.exp(np.abs(res))
        out = {
            "r2_holdout": r2,
            "log_rmse_holdout": rmse,
            "med_mult_err": float(np.median(mult)),
            "p90_mult_err": float(np.percentile(mult, 90)),
            "mean_log_bias": float(np.mean(res)),
            "train_s_res": float(np.mean(se_vec)),
        }
        for cov in (0.90, 0.95):
            tq = float(scipy.stats.t.ppf(0.5 + 0.5 * cov, df))
            inside = np.abs(res) <= tq * se_vec
            k_in = int(np.sum(inside))
            out[f"pi{int(cov*100)}_coverage"] = float(k_in / len(y_true))
            out[f"pi{int(cov*100)}_k_of_n"] = f"{k_in}/{len(y_true)}"
            out[f"pi{int(cov*100)}_cp95"] = _cp_two_sided(k_in, len(y_true))
            out[f"pi{int(cov*100)}_mean_mult_halfwidth"] = float(np.exp(tq * np.mean(se_vec)))
            if se_cl_vec is not None:
                in_cl = np.abs(res) <= tq * se_cl_vec
                out[f"pi{int(cov*100)}_cluster_coverage"] = float(np.mean(in_cl))
        return out

    m6_stats = _pi_stats(ho_y, pred_ho_m6, se_pi_m6, df_m6)
    red_stats = _pi_stats(ho_y, pred_ho_red, np.full_like(ho_y, se_pi_red), df_red, np.full_like(ho_y, se_pi_red_cl))

    # 3) Orthogonalized design check across combined 225 cases (150 + 75)
    all_nu = np.concatenate([tr_nu, ho_nu])
    all_gd = np.concatenate([tr_gd, ho_gd])
    all_ev = np.concatenate([tr_ev, ho_ev])
    all_y = np.log(all_ev)
    all_inv_nu = 1.0 / all_nu

    # Narrow Gamma_det slices spanning multiple distinct viscosities
    slice_defs = [
        ("1.0-1.5", 1.0, 1.5),
        ("1.5-2.0", 1.5, 2.0),
        ("2.0-2.6", 2.0, 2.6),
        ("2.6-3.4", 2.6, 3.4),
        ("3.4-4.5", 3.4, 4.5),
    ]
    matched_gamma_slices = []
    for lbl, lo, hi in slice_defs:
        m = (all_gd >= lo) & (all_gd < hi)
        nus_present = sorted(set(float(v) for v in all_nu[m]))
        if int(np.sum(m)) >= 8 and len(nus_present) >= 2:
            c = pearson_and_spearman(np.log(all_inv_nu[m]), all_y[m])
            # OLS slope of log E_V vs log(1/nu) controlling for residual variation in log(Gamma_det)
            xs = np.column_stack([np.ones(int(np.sum(m))), np.log(all_inv_nu[m]), np.log(all_gd[m])])
            bs, *_ = np.linalg.lstsq(xs, all_y[m], rcond=None)
            # Also partial corr of log(1/nu) with log E_V given log(Gamma_det)
            matched_gamma_slices.append({
                "slice": lbl,
                "n": int(np.sum(m)),
                "distinct_nus": nus_present,
                "gamma_range": [float(np.min(all_gd[m])), float(np.max(all_gd[m]))],
                "ev_range": [float(np.min(all_ev[m])), float(np.max(all_ev[m]))],
                "pearson_r_log_invnu": float(c["pearson_r"]),
                "spearman_rho_invnu": float(c["spearman_rho"]),
                "slope_log_invnu_ctrl_gamma": float(bs[1]),
            })

    # Fixed-viscosity R^2(log Gamma_det, log E_V) across all 8 viscosities
    fixed_nu_r2 = []
    for nu_v in sorted(set(float(v) for v in all_nu)):
        m = np.isclose(all_nu, nu_v)
        xg = np.column_stack([np.ones(int(np.sum(m))), np.log(all_gd[m])])
        bg, *_ = np.linalg.lstsq(xg, all_y[m], rcond=None)
        yg_hat = xg @ bg
        ss_t = float(np.sum((all_y[m] - np.mean(all_y[m])) ** 2))
        r2_v = float(1.0 - np.sum((all_y[m] - yg_hat) ** 2) / max(ss_t, 1e-30))
        sp_v = pearson_and_spearman(all_gd[m], all_ev[m])["spearman_rho"]
        fixed_nu_r2.append({
            "nu": nu_v,
            "n": int(np.sum(m)),
            "is_holdout_nu": bool(nu_v in (0.02, 0.035, 0.05)),
            "r2_log_gamma": r2_v,
            "slope_b": float(bg[1]),
            "spearman_rho": float(sp_v),
        })

    # Compare variance explained by Gamma_det vs 1/nu in 225-case log-space
    x_full_225 = np.column_stack([np.ones(len(all_y)), np.log(all_inv_nu), np.log(all_gd)])
    b_225, *_ = np.linalg.lstsq(x_full_225, all_y, rcond=None)
    corr_predictors = float(np.corrcoef(np.log(all_inv_nu), np.log(all_gd))[0, 1])

    print(
        f"  M6 holdout: R2={m6_stats['r2_holdout']:.4f}, PI90={m6_stats['pi90_k_of_n']} ({m6_stats['pi90_coverage']*100:.1f}%), "
        f"PI95={m6_stats['pi95_k_of_n']} ({m6_stats['pi95_coverage']*100:.1f}%)",
        flush=True,
    )
    print(
        f"  M_red holdout: R2={red_stats['r2_holdout']:.4f}, PI90={red_stats['pi90_k_of_n']} ({red_stats['pi90_coverage']*100:.1f}%), "
        f"PI95={red_stats['pi95_k_of_n']} ({red_stats['pi95_coverage']*100:.1f}%), C_red={math.exp(log_cred):.6f}",
        flush=True,
    )
    print(f"  Matched-Gamma slices ({len(matched_gamma_slices)}): {[(s['slice'], s['n'], round(s['spearman_rho_invnu'],3), round(s['slope_log_invnu_ctrl_gamma'],3)) for s in matched_gamma_slices]}", flush=True)
    print(f"  [Block 1 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "train_n": len(tr_y),
        "holdout_n": len(ho_y),
        "c_red_fit": float(math.exp(log_cred)),
        "m6_params_fit": [float(v) for v in beta_m6],
        "m6_s_res": s_m6,
        "m_red_s_res": s_red,
        "m6_holdout": m6_stats,
        "m_red_holdout": red_stats,
        "predictor_corr_log_invnu_log_gamma_225": corr_predictors,
        "full_225_fit": [float(v) for v in b_225],
        "matched_gamma_slices": matched_gamma_slices,
        "fixed_nu_r2": fixed_nu_r2,
    }


# ---------------------------------------------------------------------------
# Block 2: A8 & Audit Sec 4.3 — n_cal=100, Learn-then-Test, Coverage CIs & True-Negative Test
# ---------------------------------------------------------------------------
def _eval_burgers_selective(
    u0_set: torch.Tensor,
    nu_val: float,
    sig_val: float,
    bg_models,
    bg_cfg,
    bg_idx,
    tri_15,
    x_grid: torch.Tensor,
    t_eval: torch.Tensor,
    chunk_wce: int = 25,
) -> dict:
    nb = u0_set.shape[0]
    feats, ords = bg_idx.features(), bg_idx.orders
    u_wce = _solve_wce_chunked(
        solve_classical_wce_burgers_vec, u0_set, nu_val, sig_val, bg_idx, tri_15,
        dt=2e-3, t_record=t_eval, chunk_b=chunk_wce,
    )
    u_det = solve_det_burgers_vec(u0_set, nu_val, dt=2e-3, t_record=t_eval)
    gamma_det, _ = compute_gamma_and_reeff(u0_set, u_det, nu_val, x_grid, t_eval)
    th = normalize_burgers_theta(torch.full((nb,), nu_val), torch.full((nb,), sig_val), bg_cfg["problem"])
    sig_b = torch.full((nb,), sig_val)
    phys_b = torch.full((nb,), nu_val)

    v_ref = (u_wce[:, 1:] ** 2).sum(dim=1)
    v_seeds = []
    ev_s = np.zeros((3, nb))
    rp_s = np.zeros((3, nb))
    for si, (_, mdl) in enumerate(bg_models):
        with torch.no_grad():
            uh = mdl(u0_set, th, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=ords)["u"]
        v_hat = (uh[:, 1:] ** 2).sum(dim=1)
        v_seeds.append(v_hat)
        for i in range(nb):
            ev_s[si, i] = float(relative_l2_error(v_hat[i], v_ref[i]))
        rp_list = []
        for st in range(0, nb, 50):
            rd = compute_residuals_pair(
                mdl, u0_set[st : st + 50], th[st : st + 50], sig_b[st : st + 50],
                phys_b[st : st + 50], "burgers", x_grid, t_eval, bg_idx, tri_15, feats, ords
            )
            rp_list.append(rd["R_phys"])
        rp_s[si] = np.concatenate(rp_list)

    v_ens = torch.stack(v_seeds, dim=0).mean(dim=0)
    ev_ens = np.array([float(relative_l2_error(v_ens[i], v_ref[i])) for i in range(nb)])
    return {
        "Gamma_det": gamma_det,
        "s42": {"E_V": ev_s[0], "R_phys": rp_s[0]},
        "ens3": {"E_V": ev_ens, "R_phys": rp_s.mean(axis=0)},
    }


def run_block2_a8(bg_models, bg_cfg, bg_idx, tri_15, x_grid: torch.Tensor, t_eval: torch.Tensor) -> dict:
    t0 = time.perf_counter()
    print("[Block 2/7] A8: Pre-registered Ens3 Combined (n_cal=100, LTT, coverage CIs) & true-negative test...", flush=True)
    # Match exact frozen beta from dev20 (seed 54321) reported in App C.6 / v7
    beta_ens3 = np.array([-2.5372, 0.6307, 0.3141], dtype=np.float64)
    # Verify exact beta recomputation on dev20 (seed 54321)
    u0_dev20 = sample_periodic_initial_conditions(20, x_grid, generator=torch.Generator().manual_seed(54321))
    dev_d = _eval_burgers_selective(u0_dev20, 0.04, 0.15, bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval, chunk_wce=20)
    x_dev = np.column_stack([np.ones(20), dev_d["Gamma_det"], np.log(dev_d["ens3"]["R_phys"])])
    beta_recomp, *_ = np.linalg.lstsq(x_dev, np.log(dev_d["ens3"]["E_V"]), rcond=None)
    print(f"  dev20 beta_ens3 recomputed={np.round(beta_recomp, 4).tolist()} (v7 ref={beta_ens3.tolist()})", flush=True)
    beta_ens3 = beta_recomp

    def _score_comb(d_obj: dict) -> np.ndarray:
        return np.column_stack([np.ones(len(d_obj["Gamma_det"])), d_obj["Gamma_det"], np.log(d_obj["ens3"]["R_phys"])]) @ beta_ens3

    # Expanded disjoint calibration set n_cal = 100 (seed 20261222)
    print("  Solving n_cal=100 (seed 20261222)...", flush=True)
    u0_cal100 = sample_periodic_initial_conditions(100, x_grid, generator=torch.Generator().manual_seed(20261222))
    cal_d = _eval_burgers_selective(u0_cal100, 0.04, 0.15, bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval, chunk_wce=15)
    print(f"  n_cal=100 done ({time.perf_counter()-t0:.1f}s); solving test200 (seed 20261218)...", flush=True)
    s_cal_comb = _score_comb(cal_d)
    s_cal_gam = cal_d["Gamma_det"]
    ev_cal = cal_d["ens3"]["E_V"]

    # Untouched 200-IC test set (exact seed 20261218) — verify exact parity 44/200 Ens3 & 49/200 S42!
    u0_test200 = sample_periodic_initial_conditions(200, x_grid, generator=torch.Generator().manual_seed(20261218))
    tst_d = _eval_burgers_selective(u0_test200, 0.04, 0.15, bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval, chunk_wce=15)
    tau = 0.20
    n_fail_ens = int(np.sum(tst_d["ens3"]["E_V"] > tau))
    n_fail_s42 = int(np.sum(tst_d["s42"]["E_V"] > tau))
    print(f"  200-IC parity check: Ens3 unscreened={n_fail_ens}/200 (expected 44/200), S42={n_fail_s42}/200 (expected 49/200)", flush=True)
    if n_fail_ens != 44 or n_fail_s42 != 49:
        raise RuntimeError(f"200-IC parity mismatch: got Ens3={n_fail_ens}/200, S42={n_fail_s42}/200")

    s_tst_comb = _score_comb(tst_d)
    s_tst_gam = tst_d["Gamma_det"]
    ev_tst = tst_d["ens3"]["E_V"]

    # Learn-then-Test (LTT) on n_cal = 100 ONLY (pre-specified grid of 10 quantiles q40..q85, delta=0.05, alpha=0.05)
    q_grid = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    alpha_target = 0.05
    delta_fwer = 0.05
    alpha_bonf = delta_fwer / len(q_grid)

    def _run_ltt(s_cal, s_tst, ev_c, ev_t, rule_name: str, t_check_s: float, t_inf_s: float, t_wce_s: float, t_tr_s: float, mode_comb: bool):
        ltt_rows = []
        valid_e2e = []
        valid_cond = []
        for q in q_grid:
            lam = float(np.quantile(s_cal, q))
            acc_c = s_cal <= lam
            n_acc_c = int(np.sum(acc_c))
            k_c = int(np.sum(ev_c[acc_c] > tau)) if n_acc_c > 0 else 0
            p_e2e = clopper_pearson_ucb(k_c, len(ev_c), alpha=alpha_bonf)
            p_cond = clopper_pearson_ucb(k_c, n_acc_c, alpha=alpha_bonf) if n_acc_c > 0 else 1.0
            row = {
                "q_nom": q, "lambda": lam,
                "cal_n_acc": n_acc_c, "cal_k": k_c,
                "cal_e2e_ucb_bonf10": p_e2e, "cal_cond_ucb_bonf10": p_cond,
                "passes_e2e": bool(p_e2e <= alpha_target),
                "passes_cond": bool(p_cond <= alpha_target),
            }
            ltt_rows.append(row)
            if row["passes_e2e"]:
                valid_e2e.append(row)
            if row["passes_cond"]:
                valid_cond.append(row)

        def _eval_cutoff(lam: float, label: str, q_nom: float | None):
            acc = s_tst <= lam
            n_acc = int(np.sum(acc))
            k = int(np.sum(ev_t[acc] > tau)) if n_acc > 0 else 0
            c_real = float(n_acc / len(ev_t))
            cond_r = float(k / n_acc) if n_acc > 0 else 0.0
            e2e_r = float(k / len(ev_t))
            if mode_comb:
                t_hyb = t_inf_s + t_check_s + (1.0 - c_real) * t_wce_s
            else:
                t_hyb = t_check_s + c_real * t_inf_s + (1.0 - c_real) * t_wce_s
            speedup = t_wce_s / t_hyb
            n_star = int(math.ceil(t_tr_s / (t_wce_s - t_hyb))) if t_wce_s > t_hyb else None
            return {
                "label": label,
                "q_nom": q_nom,
                "lambda_ncal100": lam,
                "n_acc": n_acc,
                "n_test": len(ev_t),
                "realized_cov": c_real,
                "realized_cov_cp95": _cp_two_sided(n_acc, len(ev_t)),
                "k_fail": k,
                "cond_risk": cond_r,
                "cond_risk_pt_ucb95": clopper_pearson_ucb(k, n_acc, 0.05),
                "e2e_risk": e2e_r,
                "e2e_risk_pt_ucb95": clopper_pearson_ucb(k, len(ev_t), 0.05),
                "t_hyb_s": t_hyb,
                "speedup": speedup,
                "n_hyb_star": n_star,
            }

        fixed_evals = {}
        for q_nom in (0.50, 0.70, 0.80):
            lam = float(np.quantile(s_cal, q_nom))
            fixed_evals[f"q{int(q_nom*100)}"] = _eval_cutoff(lam, f"{rule_name}_q{int(q_nom*100)}", q_nom)
        if valid_e2e:
            best_e2e = max(valid_e2e, key=lambda r: r["lambda"])
            fixed_evals["LTT_e2e_alpha05"] = _eval_cutoff(best_e2e["lambda"], f"{rule_name}_LTT_e2e", best_e2e["q_nom"])
        else:
            fixed_evals["LTT_e2e_alpha05"] = None
        if valid_cond:
            best_cond = max(valid_cond, key=lambda r: r["lambda"])
            fixed_evals["LTT_cond_alpha05"] = _eval_cutoff(best_cond["lambda"], f"{rule_name}_LTT_cond", best_cond["q_nom"])
        else:
            fixed_evals["LTT_cond_alpha05"] = None

        return {"ltt_grid": ltt_rows, "eval_200ic": fixed_evals}

    # Timings matching Table 9 (tab:hybrid_amortization)
    t_wce_s = 3.889
    t_tr_ens = 8765.3
    t_inf_ens = 0.05999
    t_chk_comb = 0.9929
    t_chk_gam = 0.2039

    ens_comb_res = _run_ltt(s_cal_comb, s_tst_comb, ev_cal, ev_tst, "Ens3_Combined", t_chk_comb, t_inf_ens, t_wce_s, t_tr_ens, True)
    ens_gam_res = _run_ltt(s_cal_gam, s_tst_gam, ev_cal, ev_tst, "Ens3_GammaDet", t_chk_gam, t_inf_ens, t_wce_s, t_tr_ens, False)

    # Also true-negative stress test (Audit Sec 4.3): apply frozen Ens3 Combined q70 & LTT_cond cutoffs (ZERO recalibration!)
    lam_q70 = ens_comb_res["eval_200ic"]["q70"]["lambda_ncal100"]
    lam_ltt_e2e = ens_comb_res["eval_200ic"]["LTT_e2e_alpha05"]["lambda_ncal100"] if ens_comb_res["eval_200ic"]["LTT_e2e_alpha05"] else None
    lam_ltt_cond = ens_comb_res["eval_200ic"]["LTT_cond_alpha05"]["lambda_ncal100"] if ens_comb_res["eval_200ic"]["LTT_cond_alpha05"] else None

    tn_tests = {}
    for tag, nu_v, sig_v, seed_v in [
        ("low_nu_0.015_sig_0.15", 0.015, 0.15, 20261223),
        ("ood_nu_0.030_sig_0.35", 0.030, 0.35, 20261224),
    ]:
        u0_tn = sample_periodic_initial_conditions(20, x_grid, generator=torch.Generator().manual_seed(seed_v))
        d_tn = _eval_burgers_selective(u0_tn, nu_v, sig_v, bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval, chunk_wce=20)
        s_tn = _score_comb(d_tn)
        ev_tn = d_tn["ens3"]["E_V"]
        fail_tn = ev_tn > tau
        row = {
            "n": 20, "nu": nu_v, "sigma": sig_v, "seed": seed_v,
            "mean_EV": float(np.mean(ev_tn)), "median_EV": float(np.median(ev_tn)),
            "n_true_failures": int(np.sum(fail_tn)),
            "true_failure_rate": float(np.mean(fail_tn)),
            "q70_accepted": int(np.sum(s_tn <= lam_q70)),
            "q70_rejected_rate": float(np.mean(s_tn > lam_q70)),
            "q70_false_accepts": int(np.sum((s_tn <= lam_q70) & fail_tn)),
            "q70_tnr": float(np.sum((s_tn > lam_q70) & fail_tn) / max(int(np.sum(fail_tn)), 1)),
        }
        if lam_ltt_e2e is not None:
            row["ltt_e2e_accepted"] = int(np.sum(s_tn <= lam_ltt_e2e))
            row["ltt_e2e_rejected_rate"] = float(np.mean(s_tn > lam_ltt_e2e))
            row["ltt_e2e_false_accepts"] = int(np.sum((s_tn <= lam_ltt_e2e) & fail_tn))
        if lam_ltt_cond is not None:
            row["ltt_cond_accepted"] = int(np.sum(s_tn <= lam_ltt_cond))
            row["ltt_cond_rejected_rate"] = float(np.mean(s_tn > lam_ltt_cond))
            row["ltt_cond_false_accepts"] = int(np.sum((s_tn <= lam_ltt_cond) & fail_tn))
        tn_tests[tag] = row
        print(f"  True-neg [{tag}]: fail={row['n_true_failures']}/20, med E_V={row['median_EV']:.3f}, q70 rej={row['q70_rejected_rate']*100:.1f}%, FA={row['q70_false_accepts']}", flush=True)

    for k, v in ens_comb_res["eval_200ic"].items():
        if v is not None:
            print(f"  Ens3 Comb [{k}] (lam={v['lambda_ncal100']:.4f}): cov={v['realized_cov']*100:.1f}% {np.round([c*100 for c in v['realized_cov_cp95']],1).tolist()}, "
                  f"k={v['k_fail']}/{v['n_acc']}, pt_ucb={v['cond_risk_pt_ucb95']*100:.2f}%, e2e_ucb={v['e2e_risk_pt_ucb95']*100:.2f}%, sp={v['speedup']:.2f}x, N*={v['n_hyb_star']}", flush=True)

    print(f"  [Block 2 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "beta_ens3_dev20": [float(v) for v in beta_ens3],
        "n_cal": 100,
        "cal_seed": 20261222,
        "cal_unscreened_fail_ens3": int(np.sum(ev_cal > tau)),
        "test200_seed": 20261218,
        "test200_unscreened_fail_ens3": n_fail_ens,
        "test200_unscreened_fail_s42": n_fail_s42,
        "ens3_combined": ens_comb_res,
        "ens3_gamma_det": ens_gam_res,
        "true_negative_stress_tests": tn_tests,
    }


# ---------------------------------------------------------------------------
# Block 3: A9 — Non-Band-Limited C^0 Periodic Tent IC Aliasing Test
# ---------------------------------------------------------------------------
def run_block3_a9(bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, tri_15, x_grid: torch.Tensor, t_eval: torch.Tensor) -> dict:
    t0 = time.perf_counter()
    print("[Block 3/7] A9: Non-band-limited C^0 periodic tent IC aliasing test...", flush=True)
    n_ic = 8
    x_fine = torch.linspace(0.0, 1.0, 1025)[:-1]
    x_256 = torch.linspace(0.0, 1.0, 257)[:-1]
    u0_fine = _sample_c0_tent_ics(n_ic, x_fine, seed=20261225)  # (8, 1024)
    u0_64 = u0_fine[:, ::16].float()
    u0_256 = u0_fine[:, ::4].float()

    # Exact trigonometric interpolation aliasing error ||u0 - I_{64}[u0]||_{L^2(0,1)} on 1024-pt grid
    u0_interp_fine = _trig_interp_eval(u0_64, x_fine)
    alias_l2 = torch.sqrt(((u0_fine.double() - u0_interp_fine) ** 2).mean(dim=1))
    alias_rel = alias_l2 / torch.sqrt((u0_fine.double() ** 2).mean(dim=1))
    print(f"  C^0 tent IC aliasing: abs L2 mean={alias_l2.mean():.5f} (max={alias_l2.max():.5f}), rel mean={alias_rel.mean():.5f}", flush=True)

    # Also compare sensor-grid Fourier energy fraction beyond k=3
    spec_f = torch.fft.rfft(u0_64.double(), dim=1)
    p_all = (spec_f.abs() ** 2)[:, 1:]  # exclude DC
    p_oob = p_all[:, 3:].sum(dim=1) / p_all.sum(dim=1).clamp_min(1e-30)

    out = {
        "n_ic": n_ic,
        "seed": 20261225,
        "alias_l2_abs_mean": float(alias_l2.mean()),
        "alias_l2_abs_max": float(alias_l2.max()),
        "alias_l2_rel_mean": float(alias_rel.mean()),
        "oob_k_gt3_ac_energy_frac_mean": float(p_oob.mean()),
    }
    for name, kind, phys_v, sig_v, mdls, cfg, idx in [
        ("burgers_id", "burgers", 0.04, 0.15, bg_models, bg_cfg, bg_idx),
        ("allen_cahn_id", "allen_cahn", 0.08, 0.12, ac_models, ac_cfg, ac_idx),
    ]:
        if kind == "burgers":
            wce_64 = solve_classical_wce_burgers_vec(u0_64, phys_v, sig_v, idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval)
            wce_256 = _solve_wce_chunked(solve_classical_wce_burgers_vec, u0_256, phys_v, sig_v, idx, tri_15, dt=5e-4, t_record=t_eval, chunk_b=4)
            th = normalize_burgers_theta(torch.full((n_ic,), phys_v), torch.full((n_ic,), sig_v), cfg["problem"])
        else:
            wce_64 = solve_classical_wce_allen_cahn_vec(u0_64, phys_v, sig_v, idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval)
            wce_256 = _solve_wce_chunked(solve_classical_wce_allen_cahn_vec, u0_256, phys_v, sig_v, idx, tri_15, dt=5e-4, t_record=t_eval, chunk_b=4)
            th = normalize_ac_theta(torch.full((n_ic,), phys_v), torch.full((n_ic,), sig_v), cfg["problem"])

        wce_256_sub = wce_256[:, :, ::4, :]
        m64, v64 = wce_64[:, 0], (wce_64[:, 1:] ** 2).sum(dim=1)
        m256, v256 = wce_256_sub[:, 0], (wce_256_sub[:, 1:] ** 2).sum(dim=1)
        wce_alias_m = [float(relative_l2_error(m64[i], m256[i])) for i in range(n_ic)]
        wce_alias_v = [float(relative_l2_error(v64[i], v256[i])) for i in range(n_ic)]

        feats, ords = idx.features(), idx.orders
        sig_b = torch.full((n_ic,), sig_v)
        em_64, ev_64, em_256, ev_256 = [], [], [], []
        for _, mdl in mdls:
            with torch.no_grad():
                uh = mdl(u0_64, th, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=ords)["u"]
            mp, vp = uh[:, 0], (uh[:, 1:] ** 2).sum(dim=1)
            em_64.append(float(np.mean([relative_l2_error(mp[i], m64[i]) for i in range(n_ic)])))
            ev_64.append(float(np.mean([relative_l2_error(vp[i], v64[i]) for i in range(n_ic)])))
            em_256.append(float(np.mean([relative_l2_error(mp[i], m256[i]) for i in range(n_ic)])))
            ev_256.append(float(np.mean([relative_l2_error(vp[i], v256[i]) for i in range(n_ic)])))

        out[name] = {
            "wce64_vs_wce256_mean": float(np.mean(wce_alias_m)),
            "wce64_vs_wce256_var": float(np.mean(wce_alias_v)),
            "nn_vs_wce64_mean": {"mean": float(np.mean(em_64)), "std": float(np.std(em_64, ddof=1)), "seeds": em_64},
            "nn_vs_wce64_var": {"mean": float(np.mean(ev_64)), "std": float(np.std(ev_64, ddof=1)), "seeds": ev_64},
            "nn_vs_wce256_mean": {"mean": float(np.mean(em_256)), "std": float(np.std(em_256, ddof=1)), "seeds": em_256},
            "nn_vs_wce256_var": {"mean": float(np.mean(ev_256)), "std": float(np.std(ev_256, ddof=1)), "seeds": ev_256},
        }
        print(
            f"  {name}: WCE64 vs WCE256 E={np.mean(wce_alias_m):.4f} V={np.mean(wce_alias_v):.4f} | "
            f"NN vs WCE64 E={np.mean(em_64):.4f} V={np.mean(ev_64):.4f} | NN vs WCE256 E={np.mean(em_256):.4f} V={np.mean(ev_256):.4f}",
            flush=True,
        )

    print(f"  [Block 3 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return out


# ---------------------------------------------------------------------------
# Block 4: A18 — Markovian Rollout Per-Window Error & IC-Shift Diagnostics
# ---------------------------------------------------------------------------
def _ic_shift_stats(paths_cur: torch.Tensor) -> dict:
    # paths_cur: (n_paths, N_x)
    nx = paths_cur.shape[1]
    spec = torch.fft.rfft(paths_cur.double(), dim=1)
    p = spec.abs() ** 2
    p_ac = p[:, 1:].sum(dim=1)
    p_oob = p[:, 4:].sum(dim=1)  # k >= 4
    frac_oob = (p_oob / p_ac.clamp_min(1e-30)).numpy()
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx)
    omega = 2.0 * math.pi * freqs
    du = torch.fft.irfft(1j * omega.unsqueeze(0) * spec, n=nx, dim=1)
    grad_l2 = torch.sqrt((du ** 2).mean(dim=1)).numpy()
    oor = ((paths_cur < 0.5) | (paths_cur > 1.5)).float().mean().item()
    return {
        "oob_k_gt3_ac_frac_mean": float(np.mean(frac_oob)),
        "oob_k_gt3_ac_frac_p90": float(np.percentile(frac_oob, 90)),
        "grad_l2_mean": float(np.mean(grad_l2)),
        "out_of_05_15_frac": float(oor),
    }


def _rollout_with_shift(model, u0, th_norm, sigma, x_grid, feats, idx_set, num_win, spw, n_paths=2048, chunk_size=256, rollout_seed=123):
    t_win = torch.linspace(0.0, 1.0, spw + 1, device=u0.device, dtype=u0.dtype)
    gen = torch.Generator(device=u0.device).manual_seed(rollout_seed)
    nx = u0.numel()
    paths_cur = u0.unsqueeze(0).expand(n_paths, nx).clone()
    mean_segs, var_segs, shifts = [], [], []
    with torch.no_grad():
        for w_idx in range(num_win):
            shifts.append({"window_in": w_idx + 1, **_ic_shift_stats(paths_cur)})
            xi = torch.randn((n_paths, idx_set.k), device=u0.device, generator=gen)
            h_vals = eval_wick_hermite_basis(xi, idx_set)
            next_paths = torch.empty((n_paths, nx, spw + 1), device=u0.device, dtype=u0.dtype)
            if w_idx == 0:
                sig_t = torch.tensor([sigma], device=u0.device, dtype=u0.dtype)
                modes = model(u0.unsqueeze(0), th_norm, x_grid, t_win, feats, noise_amp=sig_t, chaos_orders=idx_set.orders, return_derivs=False)["u"][0]
                next_paths = torch.einsum("nj,jxt->nxt", h_vals, modes)
            else:
                for st in range(0, n_paths, chunk_size):
                    en = min(n_paths, st + chunk_size)
                    cb = en - st
                    modes_b = model(
                        paths_cur[st:en], th_norm.expand(cb, -1), x_grid, t_win, feats,
                        noise_amp=torch.full((cb,), sigma, device=u0.device, dtype=u0.dtype),
                        chaos_orders=idx_set.orders, return_derivs=False,
                    )["u"]
                    next_paths[st:en] = torch.einsum("nj,njxt->nxt", h_vals[st:en], modes_b)
            sl = slice(None) if w_idx == 0 else slice(1, None)
            mean_segs.append(next_paths[:, :, sl].mean(dim=0))
            var_segs.append(next_paths[:, :, sl].var(dim=0, unbiased=False))
            paths_cur = next_paths[:, :, -1]
    return torch.cat(mean_segs, dim=-1), torch.cat(var_segs, dim=-1), shifts


def run_block4_a18(ad_models, ad_cfg, ad_idx, ac_models, ac_cfg, ac_idx, x_grid: torch.Tensor) -> dict:
    t0 = time.perf_counter()
    print("[Block 4/7] A18: Markovian rollout per-window error growth & IC shift diagnostics...", flush=True)
    nx = x_grid.numel()
    out = {}

    # 1) Adv-Diff OOD (T=4, S=4, v=0.5, nu=0.04, sigma=0.35)
    u0_ad = 1.0 + 0.25 * torch.sin(2.0 * math.pi * x_grid) + 0.15 * torch.cos(4.0 * math.pi * x_grid)
    th_ad = normalize_advdiff_theta(torch.tensor([0.5]), torch.tensor([0.04]), torch.tensor([0.35]), ad_cfg["problem"])
    spw = 20
    t_full_4 = torch.linspace(0.0, 4.0, 4 * spw + 1)
    u_det = solve_deterministic_advection_diffusion(u0_ad.unsqueeze(0), t_full_4, torch.tensor([0.5]), torch.tensor([0.04]))[0]
    var_ex = (u_det ** 2) * (torch.exp((0.35 ** 2) * t_full_4).unsqueeze(0) - 1.0)
    ad_feats = ad_idx.features()
    win_rows_ad = [[] for _ in range(4)]
    for s_id, mdl in ad_models:
        mp, vp, sh = _rollout_with_shift(mdl, u0_ad, th_ad, 0.35, x_grid, ad_feats, ad_idx, 4, spw, n_paths=2048, rollout_seed=100 + s_id)
        for w in range(4):
            a, b = w * spw, (w + 1) * spw + 1
            win_rows_ad[w].append({
                "e_mean": float(relative_l2_error(mp[:, a:b], u_det[:, a:b])),
                "e_var": float(relative_l2_error(vp[:, a:b], var_ex[:, a:b])),
                **sh[w],
            })
    out["advdiff_ood_T4_S4"] = [
        {
            "window": w + 1,
            "e_mean_mean": float(np.mean([r["e_mean"] for r in win_rows_ad[w]])),
            "e_var_mean": float(np.mean([r["e_var"] for r in win_rows_ad[w]])),
            "oob_k_gt3_ac_frac_mean": float(np.mean([r["oob_k_gt3_ac_frac_mean"] for r in win_rows_ad[w]])),
            "grad_l2_mean": float(np.mean([r["grad_l2_mean"] for r in win_rows_ad[w]])),
            "out_of_05_15_frac": float(np.mean([r["out_of_05_15_frac"] for r in win_rows_ad[w]])),
        }
        for w in range(4)
    ]

    # 2) Allen-Cahn In-Dist (sigma=0.20) & OOD (sigma=0.28), T=3, S=3, eps=0.08
    ac_feats = ac_idx.features()
    u0_ac = 0.75 + 0.20 * torch.sin(2.0 * math.pi * x_grid) - 0.12 * torch.cos(4.0 * math.pi * x_grid)
    spw_ac = 10
    t_full_3 = torch.linspace(0.0, 3.0, 3 * spw_ac + 1)
    for tag, sig_v, mc_s in [("allen_cahn_id_T3_S3", 0.20, 777), ("allen_cahn_ood_T3_S3", 0.28, 778)]:
        mc_ref = solve_mc_allen_cahn_1d(
            u0_ac, t_full_3, eps=0.08, sigma=sig_v, num_modes_kx=3, num_samples=10000, dt=1e-3, seed=mc_s,
        )
        m_ref, v_ref = mc_ref["mean"], mc_ref["var"]
        th_ac = normalize_ac_theta(torch.tensor([0.08]), torch.tensor([sig_v]), ac_cfg["problem"])
        win_rows = [[] for _ in range(3)]
        for s_id, mdl in ac_models:
            mp, vp, sh = _rollout_with_shift(mdl, u0_ac, th_ac, sig_v, x_grid, ac_feats, ac_idx, 3, spw_ac, n_paths=2048, rollout_seed=200 + s_id)
            for w in range(3):
                a, b = w * spw_ac, (w + 1) * spw_ac + 1
                win_rows[w].append({
                    "e_mean": float(relative_l2_error(mp[:, a:b], m_ref[:, a:b])),
                    "e_var": float(relative_l2_error(vp[:, a:b], v_ref[:, a:b])),
                    **sh[w],
                })
        out[tag] = [
            {
                "window": w + 1,
                "e_mean_mean": float(np.mean([r["e_mean"] for r in win_rows[w]])),
                "e_var_mean": float(np.mean([r["e_var"] for r in win_rows[w]])),
                "oob_k_gt3_ac_frac_mean": float(np.mean([r["oob_k_gt3_ac_frac_mean"] for r in win_rows[w]])),
                "grad_l2_mean": float(np.mean([r["grad_l2_mean"] for r in win_rows[w]])),
                "out_of_05_15_frac": float(np.mean([r["out_of_05_15_frac"] for r in win_rows[w]])),
            }
            for w in range(3)
        ]

    for k, rows in out.items():
        print(f"  [{k}]:", [(r["window"], round(r["e_var_mean"], 4), round(r["oob_k_gt3_ac_frac_mean"]*100, 2), round(r["out_of_05_15_frac"]*100, 1)) for r in rows], flush=True)
    print(f"  [Block 4 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return out


# ---------------------------------------------------------------------------
# Block 5: A12 — Expanded Development Checkpoint Study for tab:val_metric_study
# ---------------------------------------------------------------------------
def run_block5_a12(x_grid: torch.Tensor) -> dict:
    t0 = time.perf_counter()
    print("[Block 5/7] A12: Expanded deduplicated Burgers checkpoint validation-metric study...", flush=True)
    device = torch.device("cpu")
    cfg_base = load_config("configs/burgers_v3.yaml")
    prob, wce_cfg, t_cfg = cfg_base["problem"], cfg_base["wce"], cfg_base["training"]
    kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
    index_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=wce_cfg["chaos_order_P"])
    triple = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)
    orders = index_set.orders.to(device)

    # Collect unique checkpoint paths by SHA256
    candidates: List[Tuple[str, Path, bool]] = []
    for base_pat in [
        "results/kaggle_v3_final/burgers_v3_s*/*.pt",
        "results/_sweep_v3/*/burgers_v3_s*/*.pt",
        "results/_sweep_v4ft/*/burgers_v3_s*/*.pt",
    ]:
        for p in sorted(ROOT.glob(base_pat)):
            is_s42 = "s42" in str(p)
            candidates.append((str(p.relative_to(ROOT)), p, is_s42))

    seen_sha = set()
    ckpts = []
    for lbl, p, is_s42 in candidates:
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        if h in seen_sha:
            continue
        seen_sha.add(h)
        ckpts.append((lbl, p, is_s42))
    print(f"  Found {len(ckpts)} unique Burgers v3 candidate checkpoints (from {len(candidates)} files)", flush=True)

    # Val batch identical to study_val_metrics_cpu.py
    val_gen = torch.Generator(device="cpu").manual_seed(777)
    u0_val = sample_periodic_initial_conditions(8, x_grid, generator=val_gen)
    nu_val_t = torch.empty(8).uniform_(*prob["viscosity_range"], generator=val_gen)
    sig_val_t = torch.empty(8).uniform_(*prob["noise_amplitude_range"], generator=val_gen)
    th_val = normalize_burgers_theta(nu_val_t, sig_val_t, prob)
    t_val = torch.linspace(0.0, 1.0, 101)
    t_one = torch.tensor([1.0])

    # Precompute 1-IC (seed 3030) and 10-IC (seed 4040) Classical WCE terminal refs for dev_in & dev_edge
    u0_dev1 = sample_periodic_initial_conditions(1, x_grid, generator=torch.Generator().manual_seed(3030))
    u0_dev10 = sample_periodic_initial_conditions(10, x_grid, generator=torch.Generator().manual_seed(4040))
    ref_1 = {}
    ref_10 = {}
    for rname, nu_v, sig_v in DEV_REGIMES:
        w1 = solve_classical_wce_burgers_vec(u0_dev1, nu_v, sig_v, index_set, triple, kx, kt, dt=1e-3, t_record=t_one)[:, :, :, -1]
        w10 = solve_classical_wce_burgers_vec(u0_dev10, nu_v, sig_v, index_set, triple, kx, kt, dt=2e-3, t_record=t_one)[:, :, :, -1]
        th_r = normalize_burgers_theta(torch.tensor([nu_v]), torch.tensor([sig_v]), prob)
        ref_1[rname] = {"th": th_r, "sig": torch.tensor([sig_v]), "m": w1[0, 0], "v": (w1[0, 1:] ** 2).sum(dim=0)}
        ref_10[rname] = {"th": th_r.expand(10, -1), "sig": torch.full((10,), sig_v), "m": w10[:, 0], "v": (w10[:, 1:] ** 2).sum(dim=1)}

    rows = []
    skipped = []
    for lbl, p, is_s42 in ckpts:
        try:
            cfg, sd = _load_v3_cfg_and_ckpt(p, device)
            mdl = build_v3_model(cfg, 2, chaos_feats.shape[-1], index_set.num_indices, device)
            mdl.load_state_dict(sd)
            mdl.eval()
        except Exception as exc:
            skipped.append({"label": lbl, "reason": str(exc)[:100]})
            continue

        mdl.zero_grad(set_to_none=True)
        pred_v = mdl(u0_val, th_val, x_grid, t_val, chaos_feats, return_derivs=True, noise_amp=sig_val_t, chaos_orders=orders)
        ld = compute_burgers_wce_loss(
            pred_v, u0_val, nu_val_t, sig_val_t, x_grid, t_val, index_set, triple, kx, kt, index_set.p,
            lambda_ic=t_cfg["lambda_ic"], parseval_loss=True, causal_eps=0.0,
            order0_weight=1.0, order1_weight=1.0, order2_weight=1.0, return_residual=True,
        )
        vm = _compute_metrics_from_residual(ld["residual"].detach(), sig_val_t, orders)

        em1, ev1, em10, ev10 = [], [], [], []
        with torch.no_grad():
            for rname, _, _ in DEV_REGIMES:
                o1 = mdl(u0_dev1, ref_1[rname]["th"], x_grid, t_one, chaos_feats, return_derivs=False, noise_amp=ref_1[rname]["sig"], chaos_orders=orders)["u"][0, :, :, -1]
                em1.append(float(relative_l2_error(o1[0], ref_1[rname]["m"])))
                ev1.append(float(relative_l2_error((o1[1:] ** 2).sum(dim=0), ref_1[rname]["v"])))
                o10 = mdl(u0_dev10, ref_10[rname]["th"], x_grid, t_one, chaos_feats, return_derivs=False, noise_amp=ref_10[rname]["sig"], chaos_orders=orders)["u"][:, :, :, -1]
                em10.append(float(np.mean([relative_l2_error(o10[i, 0], ref_10[rname]["m"][i]) for i in range(10)])))
                ev10.append(float(np.mean([relative_l2_error((o10[i, 1:] ** 2).sum(dim=0), ref_10[rname]["v"][i]) for i in range(10)])))
        rows.append({
            "label": lbl, "is_s42": is_s42, **vm,
            "mean1": float(np.mean(em1)), "var1": float(np.mean(ev1)),
            "mean10": float(np.mean(em10)), "var10": float(np.mean(ev10)),
        })

    def _corr_block(sub_rows):
        keys = ["M0_sigma_norm", "M1_weighted", "M2_physical", "phys_p1", "phys_p2"]
        res = {"n": len(sub_rows)}
        for k in keys:
            xs = [r[k] for r in sub_rows]
            res[k] = {
                "var1": _spearman(xs, [r["var1"] for r in sub_rows]),
                "mean1": _spearman(xs, [r["mean1"] for r in sub_rows]),
                "var10": _spearman(xs, [r["var10"] for r in sub_rows]),
                "mean10": _spearman(xs, [r["mean10"] for r in sub_rows]),
            }
        return res

    c_all = _corr_block(rows)
    c_s42 = _corr_block([r for r in rows if r["is_s42"]])
    print(f"  Evaluated N_all={c_all['n']} (skipped={len(skipped)}), N_s42={c_s42['n']}", flush=True)
    for k in ("M0_sigma_norm", "M1_weighted", "M2_physical", "phys_p1", "phys_p2"):
        print(f"    {k:15s}: var1={c_all[k]['var1']:+.3f} (s42 {c_s42[k]['var1']:+.3f}), var10={c_all[k]['var10']:+.3f} (s42 {c_s42[k]['var10']:+.3f})", flush=True)
    print(f"  [Block 5 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {"n_all": c_all["n"], "n_s42": c_s42["n"], "skipped": skipped, "corr_all": c_all, "corr_s42": c_s42}


# ---------------------------------------------------------------------------
# Block 6: L70/L72/L81/L82 & A16 — Mean-Shift Grad Slope, Cor3 Quantiles, Locked 30-IC Shells
# ---------------------------------------------------------------------------
def run_block6_diagnostics(bg_models, bg_cfg, bg_idx, tri_15, x_grid: torch.Tensor, t_eval: torch.Tensor) -> dict:
    t0 = time.perf_counter()
    print("[Block 6/7] Mean-shift gradient slope (A16/L82), Cor. 3 quantiles (L72/L81), locked 30-IC shells (L70)...", flush=True)
    nx = x_grid.numel()
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx)
    omega = 2.0 * math.pi * freqs
    feats, ords = bg_idx.features(), bg_idx.orders

    # 1) Exact log-log slope of int_0^T ||d_x(U_0 - u_det)||_inf dt and int_0^T ||d_x(Z_0 - u_det)||_inf dt
    u0_can = sample_periodic_initial_conditions(1, x_grid, generator=torch.Generator().manual_seed(2026)).squeeze(0)
    u_det = solve_det_burgers_vec(u0_can, 0.04, dt=1e-3, t_record=t_eval).double()
    sigmas = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    u0_shift_vals, z0_shift_vals, o1_grad_vals, o2_grad_vals = [], [], [], []
    p1_mask = ords == 1
    p2_mask = ords == 2
    for sig_v in sigmas:
        uc = solve_classical_wce_burgers_vec(u0_can, 0.04, sig_v, bg_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval).double()
        th = normalize_burgers_theta(torch.tensor([0.04]), torch.tensor([sig_v]), bg_cfg["problem"])
        with torch.no_grad():
            uh = bg_models[0][1](u0_can.unsqueeze(0), th, x_grid, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([sig_v]), chaos_orders=ords)["u"][0].double()
        z = 0.5 * (uc + uh)

        def _int_sup_dx(field_2d):
            df = torch.fft.irfft(1j * omega.unsqueeze(1) * torch.fft.rfft(field_2d, dim=0), n=nx, dim=0)
            sup_t = df.abs().amax(dim=0).numpy()
            return float(np.trapezoid(sup_t, t_eval.numpy()))

        u0_shift_vals.append(_int_sup_dx(uc[0] - u_det))
        z0_shift_vals.append(_int_sup_dx(z[0] - u_det))
        o1_grad_vals.append(max(_int_sup_dx(z[m]) for m in torch.where(p1_mask)[0].tolist()))
        o2_grad_vals.append(max(_int_sup_dx(z[m]) for m in torch.where(p2_mask)[0].tolist()))

    lx = np.log(np.array(sigmas))
    slope_u0 = float(np.polyfit(lx, np.log(np.maximum(u0_shift_vals, 1e-30)), 1)[0])
    slope_z0 = float(np.polyfit(lx, np.log(np.maximum(z0_shift_vals, 1e-30)), 1)[0])
    slope_o1 = float(np.polyfit(lx, np.log(np.maximum(o1_grad_vals, 1e-30)), 1)[0])
    slope_o2 = float(np.polyfit(lx, np.log(np.maximum(o2_grad_vals, 1e-30)), 1)[0])
    print(f"  Grad log-log slopes: cl_mean_shift={slope_u0:.3f} (theory 2.0), Z0_shift={slope_z0:.3f}, Z_o1={slope_o1:.3f}, Z_o2={slope_o2:.3f}", flush=True)

    # 2) Full Cor. 3 quantile distributions from v8
    v8 = json.loads((RESULTS_DIR / "jcp_strengthen_v8.json").read_text(encoding="utf-8"))
    recs = v8["block1_cor3_effectivity"]["eval_50_records"]
    cor3_dist = {}
    for mkey in ("s42", "ens3"):
        cor3_dist[mkey] = {
            "int_beta_hat": _quantiles([r[mkey]["int_beta_hat"] for r in recs]),
            "eta_T": _quantiles([r[mkey]["eta_beta_T"] for r in recs]),
            "ieff_T": _quantiles([r[mkey]["ieff_beta_T"] for r in recs]),
            "i_v_l1": _quantiles([r[mkey]["i_v_l1"] for r in recs if r[mkey].get("i_v_l1") is not None]),
            "i_v_l2": _quantiles([r[mkey]["i_v_l2"] for r in recs if r[mkey].get("i_v_l2") is not None]),
            "eq37_rel_finite_count": int(sum(1 for r in recs if r[mkey].get("q_nonvac", False))),
            "eq39_rel_finite_count": int(sum(1 for r in recs if r[mkey].get("l2_nonvac", False))),
        }

    # Check exact key names inside v8 recs for safety
    sample_m = recs[0]["s42"]
    if "i_v_l1" not in sample_m:
        # Compute directly from saved v8 fields
        for mkey in ("s42", "ens3"):
            i_l1_vals, i_l2_vals, q_nv, l2_nv = [], [], 0, 0
            for r in recs:
                rm = r[mkey]
                if rm.get("q_lb_pos", False) or (rm.get("sqrt_Q_hat_T", 0.0) > rm.get("eta_beta_T", 1e9)):
                    q_nv += 1
                if "i_var_l1_T" in rm:
                    i_l1_vals.append(rm["i_var_l1_T"])
                if "i_v_l2" in rm:
                    i_l2_vals.append(rm["i_v_l2"])
            cor3_dist[mkey]["available_keys"] = sorted(sample_m.keys())
            cor3_dist[mkey]["i_l1_check"] = _quantiles(i_l1_vals) if i_l1_vals else None

    # 3) Locked 30-IC per-shell errors (e1, e2, B_tot, B1, B2) on Burgers ID & OOD
    u0_lock = sample_periodic_initial_conditions(30, x_grid, generator=torch.Generator().manual_seed(20261215))
    locked_shells = {}
    for tag, nu_v, sig_v in [("burgers_id", 0.04, 0.15), ("burgers_ood", 0.03, 0.30)]:
        u_wce = _solve_wce_chunked(solve_classical_wce_burgers_vec, u0_lock, nu_v, sig_v, bg_idx, tri_15, dt=2e-3, t_record=t_eval, chunk_b=15)
        th = normalize_burgers_theta(torch.full((30,), nu_v), torch.full((30,), sig_v), bg_cfg["problem"])
        sig_b = torch.full((30,), sig_v)
        e1_ic, e2_ic, bt_ic, b1_ic, b2_ic = [], [], [], [], []
        for _, mdl in bg_models:
            with torch.no_grad():
                uh = mdl(u0_lock, th, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=ords)["u"]
            for i in range(30):
                e1_ic.append(float(relative_l2_error(uh[i, p1_mask], u_wce[i, p1_mask])))
                e2_ic.append(float(relative_l2_error(uh[i, p2_mask], u_wce[i, p2_mask])))
                v_ref = (u_wce[i, 1:] ** 2).sum(dim=0)
                v_hat = (uh[i, 1:] ** 2).sum(dim=0)
                v_tot = float(v_ref.sum().item())
                bt_ic.append(float((v_hat - v_ref).sum().item() / max(v_tot, 1e-30)))
                b1_ic.append(float(((uh[i, p1_mask] ** 2).sum(dim=0) - (u_wce[i, p1_mask] ** 2).sum(dim=0)).sum().item() / max(v_tot, 1e-30)))
                b2_ic.append(float(((uh[i, p2_mask] ** 2).sum(dim=0) - (u_wce[i, p2_mask] ** 2).sum(dim=0)).sum().item() / max(v_tot, 1e-30)))
        locked_shells[tag] = {
            "e1": _quantiles(e1_ic), "e2": _quantiles(e2_ic),
            "B_tot": _quantiles(bt_ic), "B1": _quantiles(b1_ic), "B2": _quantiles(b2_ic),
        }
        print(f"  Locked 30-IC [{tag}]: e1 med={locked_shells[tag]['e1']['median']:.4f}, e2 med={locked_shells[tag]['e2']['median']:.4f}, B_tot med={locked_shells[tag]['B_tot']['median']*100:+.2f}%", flush=True)

    print(f"  [Block 6 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "gradient_scaling": {
            "sigmas": sigmas,
            "cl_mean_shift_vals": u0_shift_vals,
            "z0_shift_vals": z0_shift_vals,
            "o1_grad_vals": o1_grad_vals,
            "o2_grad_vals": o2_grad_vals,
            "slope_cl_mean_shift": slope_u0,
            "slope_z0_shift": slope_z0,
            "slope_o1_grad": slope_o1,
            "slope_o2_grad": slope_o2,
        },
        "cor3_distributions": cor3_dist,
        "locked_30ic_burgers_shells": locked_shells,
    }


# ---------------------------------------------------------------------------
# Block 7: A6 (Unified Seed-999 AD Bootstrap SEs) & A11 (Converged v4ft ctrl vs c0)
# ---------------------------------------------------------------------------
def run_block7_a6_a11(ad_models, ad_cfg, ad_idx, bg_cfg, bg_idx, tri_15, x_grid: torch.Tensor, t_eval: torch.Tensor) -> dict:
    t0 = time.perf_counter()
    print("[Block 7/7] A6: Unified seed-999 AD bootstrap SEs & A11: Converged v4ft ctrl vs c0...", flush=True)
    # 1) Unified seed-999 3,000-MC on Adv-Diff Test 0 and Test 1
    u0_ad = sample_periodic_initial_conditions(1, x_grid, generator=torch.Generator().manual_seed(15))
    ad_feats, ad_ords = ad_idx.features(), ad_idx.orders
    ad_out = {}
    rng = np.random.default_rng(2026)
    for tname, v_val, nu_val, sig_val in [("Test0", 0.6, 0.05, 0.20), ("Test1", 0.9, 0.03, 0.28)]:
        dt_mc = 1e-3
        mc = solve_mc_advection_diffusion(
            u0_ad.squeeze(0), t_eval, float(v_val), float(nu_val), float(sig_val),
            num_samples=3000, dt=dt_mc, seed=999,
        )
        m_mc, v_mc = mc["mean"], mc["var"]
        # Reproduce exact seed-999 Milstein Z(t) factor for full space-time bootstrap SD
        u_det_ad = solve_deterministic_advection_diffusion(
            u0_ad, t_eval, torch.tensor([v_val]), torch.tensor([nu_val])
        )[0]
        gen_mc = torch.Generator().manual_seed(999)
        sqrt_dt = math.sqrt(dt_mc)
        z_cur = torch.ones((3000, 1))
        eval_steps = {int(round(float(tv) / dt_mc)): i for i, tv in enumerate(t_eval.tolist())}
        z_rec = torch.empty((3000, t_eval.numel()))
        if 0 in eval_steps:
            z_rec[:, eval_steps[0]] = 1.0
        for st in range(1, int(round(1.0 / dt_mc)) + 1):
            dw = torch.randn((3000, 1), generator=gen_mc) * sqrt_dt
            z_cur = z_cur * (1.0 + sig_val * dw + 0.5 * (sig_val ** 2) * (dw ** 2 - dt_mc))
            if st in eval_steps:
                z_rec[:, eval_steps[st]] = z_cur.squeeze(1)
        z_var_mc = z_rec.var(dim=0, unbiased=False)
        v_mc_repro = (u_det_ad ** 2) * z_var_mc.unsqueeze(0)
        repro_err = float((v_mc_repro - v_mc).abs().max().item())
        assert repro_err < 1e-5, f"seed-999 Milstein repro mismatch: {repro_err}"

        ex_modes = solve_exact_wce_advection_diffusion(
            u0_ad, t_eval, torch.tensor([v_val]), torch.tensor([nu_val]), torch.tensor([sig_val]), ad_idx, t_max=1.0
        )[0]
        m_ex, v_ex = ex_modes[0], (ex_modes[1:] ** 2).sum(dim=0)
        v_ex_norm = float(torch.linalg.norm(v_ex))
        boot_rel_mc = []
        boot_rel_ex = []
        for _ in range(200):
            idx_b = rng.integers(0, 3000, size=3000)
            vb = (u_det_ad ** 2) * z_rec[idx_b].var(dim=0, unbiased=False).unsqueeze(0)
            boot_rel_mc.append(float(torch.linalg.norm(v_ex - vb) / torch.linalg.norm(vb)))
            boot_rel_ex.append(float(torch.linalg.norm(v_ex - vb) / v_ex_norm))

        th = normalize_advdiff_theta(torch.tensor([v_val]), torch.tensor([nu_val]), torch.tensor([sig_val]), ad_cfg["problem"])
        em_ex, ev_ex, em_mc, ev_mc = [], [], [], []
        for _, mdl in ad_models:
            with torch.no_grad():
                uh = mdl(u0_ad, th, x_grid, t_eval, ad_feats, return_derivs=False, noise_amp=torch.tensor([sig_val]), chaos_orders=ad_ords)["u"][0]
            mp, vp = uh[0], (uh[1:] ** 2).sum(dim=0)
            em_ex.append(float(relative_l2_error(mp, m_ex)))
            ev_ex.append(float(relative_l2_error(vp, v_ex)))
            em_mc.append(float(relative_l2_error(mp, m_mc)))
            ev_mc.append(float(relative_l2_error(vp, v_mc)))

        ad_out[tname] = {
            "exact_vs_mc_norm_mc": float(relative_l2_error(v_ex, v_mc)),
            "exact_vs_mc_norm_ex": float(torch.linalg.norm(v_ex - v_mc) / v_ex_norm),
            "exact_vs_mc_mean": float(relative_l2_error(m_ex, m_mc)),
            "mc_var_rel_boot_sd_200": float(np.std(boot_rel_mc, ddof=1)),
            "mc_var_rel_ex_boot_sd_200": float(np.std(boot_rel_ex, ddof=1)),
            "pi_vs_exact_mean": [float(np.mean(em_ex)), float(np.std(em_ex, ddof=1))],
            "pi_vs_exact_var": [float(np.mean(ev_ex)), float(np.std(ev_ex, ddof=1))],
            "pi_vs_mc_mean": [float(np.mean(em_mc)), float(np.std(em_mc, ddof=1))],
            "pi_vs_mc_var": [float(np.mean(ev_mc)), float(np.std(ev_mc, ddof=1))],
        }
        print(f"  AD {tname} seed-999: Ex vs MC={ad_out[tname]['exact_vs_mc_norm_mc']:.4f} (boot SD {ad_out[tname]['mc_var_rel_boot_sd_200']:.4f}), "
              f"PI vs MC={ad_out[tname]['pi_vs_mc_var'][0]:.4f}+-{ad_out[tname]['pi_vs_mc_var'][1]:.4f}, "
              f"PI vs Ex={ad_out[tname]['pi_vs_exact_var'][0]:.4f}+-{ad_out[tname]['pi_vs_exact_var'][1]:.4f}", flush=True)

    # 2) Converged 8,000-ep Burgers v4ft checkpoints: init vs ctrl (eps_c=1.0) vs c0 (eps_c=0.0)
    u0_can = sample_periodic_initial_conditions(1, x_grid, generator=torch.Generator().manual_seed(2026)).squeeze(0)
    feats_bg, ords_bg = bg_idx.features(), bg_idx.orders
    wce_id = solve_classical_wce_burgers_vec(u0_can, 0.04, 0.15, bg_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval)
    wce_ood = solve_classical_wce_burgers_vec(u0_can, 0.03, 0.30, bg_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval)
    v4ft_out = {}
    for var_name, ckpt_rel in [
        ("base_s42_8k", "results/kaggle_v3_final/burgers_v3_s42/checkpoint.pt"),
        ("ctrl_eps1.0_ft400", "results/_sweep_v4ft/ctrl/burgers_v3_s42/checkpoint.pt"),
        ("c0_eps0.0_ft400", "results/_sweep_v4ft/c0/burgers_v3_s42/checkpoint.pt"),
        ("ctrl_last_eps1.0_ft400", "results/_sweep_v4ft/ctrl_last/burgers_v3_s42/checkpoint.pt"),
    ]:
        p = ROOT / ckpt_rel
        if not p.exists():
            continue
        cfg, sd = _load_v3_cfg_and_ckpt(p, torch.device("cpu"))
        mdl = build_v3_model(cfg, 2, feats_bg.shape[-1], bg_idx.num_indices, torch.device("cpu"))
        mdl.load_state_dict(sd)
        mdl.eval()
        r_d = {}
        for rname, nu_v, sig_v, ref in [("In-Dist", 0.04, 0.15, wce_id), ("OOD", 0.03, 0.30, wce_ood)]:
            th = normalize_burgers_theta(torch.tensor([nu_v]), torch.tensor([sig_v]), bg_cfg["problem"])
            with torch.no_grad():
                uh = mdl(u0_can.unsqueeze(0), th, x_grid, t_eval, feats_bg, return_derivs=False, noise_amp=torch.tensor([sig_v]), chaos_orders=ords_bg)["u"][0]
            r_d[rname] = {
                "mean_err": float(relative_l2_error(uh[0], ref[0])),
                "var_err": float(relative_l2_error((uh[1:] ** 2).sum(dim=0), (ref[1:] ** 2).sum(dim=0))),
            }
        v4ft_out[var_name] = r_d
        print(f"  v4ft [{var_name}]: ID E={r_d['In-Dist']['mean_err']:.4f} V={r_d['In-Dist']['var_err']:.4f} | OOD E={r_d['OOD']['mean_err']:.4f} V={r_d['OOD']['var_err']:.4f}", flush=True)

    print(f"  [Block 7 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {"advdiff_seed999_unified": ad_out, "burgers_v4ft_causal_check": v4ft_out}


def main() -> None:
    t_start = time.perf_counter()
    torch.set_num_threads(4)
    device = torch.device("cpu")
    x_grid = torch.linspace(0.0, 1.0, 65, device=device)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21, device=device)

    ad_models, ad_cfg, ad_idx = load_selected_v3_ensemble("advdiff", device=device)
    bg_models, bg_cfg, bg_idx = load_selected_v3_ensemble("burgers", device=device)
    ac_models, ac_cfg, ac_idx = load_selected_v3_ensemble("allen_cahn", device=device)
    tri_15 = WickTripleProduct(bg_idx).to(device)

    out_path = ROOT / "results" / "revision" / "prof_lin_v34_audits.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {}

    results["block1_a7_pi_and_ortho"] = run_block1_a7(x_grid, t_eval)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["block2_a8_ncal100_ltt_tn"] = run_block2_a8(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["block3_a9_c0_tent_aliasing"] = run_block3_a9(bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, tri_15, x_grid, t_eval)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["block4_a18_markovian_shift"] = run_block4_a18(ad_models, ad_cfg, ad_idx, ac_models, ac_cfg, ac_idx, x_grid)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["block5_a12_val_metric_expanded"] = run_block5_a12(x_grid)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["block6_grad_cor3_shells"] = run_block6_diagnostics(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["block7_a6_a11_checks"] = run_block7_a6_a11(ad_models, ad_cfg, ad_idx, bg_cfg, bg_idx, tri_15, x_grid, t_eval)
    results["total_elapsed_s"] = float(time.perf_counter() - t_start)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL PHASE 1 AUDITS COMPLETE in {results['total_elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
