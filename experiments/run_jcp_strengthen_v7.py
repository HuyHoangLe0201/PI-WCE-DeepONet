"""Final JCP Pre-Submission Strengthening CPU Audit Suite (Paper A, v7).

Zero GPU retraining: evaluates frozen 3-seed v3 checkpoints and vectorized Classical WCE
references strictly on CPU (`torch.set_num_threads(4)`), saving incremental results to
`results/revision/jcp_strengthen_v7.json`.

Blocks:
A. Table 10 equal-complexity regressions (M7..M10), Double Holdout (6 unseen ICs x 1 unseen nu),
   empirical scaling relation E_V ~ C * nu^{-a} * Gamma^b with IC-bootstrap CIs, and check
   against pure standalone deterministic Burgers Gamma_det.
B. Spatial & temporal reference convergence audit (Nx in {64, 128, 256}, dt in {1e-3, 5e-4, 2.5e-4})
   on 3 representative Burgers profiles at nu in {0.015, 0.02, 0.04} (K_x=3, K_t=5, P=2).
C. Nonlinear modal compression Gamma_J(T) (Proposition 9) numerical validation: exact flux-Jacobian
   symmetry check, O(sigma) scaling on canonical Burgers, and 50-case (10 ICs x 5 nu) correlation check.
D. Normalized front error concentration C_F multi-IC bootstrap CIs (30 locked ICs) and 5-mask
   threshold sensitivity sweep (q in {5%, 10%, 15%, 20%, 30%, 40%}).
E. Fresh 200-IC fixed-threshold selective reliability (20 dev -> 30 calib -> 200 fresh test),
   exact one-sided 95% Clopper-Pearson binomial UCBs/LCBs, normalized tie-averaged AURC_{0.2}
   with paired bootstrap CI, decomposed T_check = T_det + T_res + T_score, and matched
   single-seed (seed 42) vs. 3-seed ensemble hybrid amortization N_hybrid^*.
F. Fixed-K_t (=4) chaos-order refinement (P in {1, 2, 3}) and 3-IC high-MC (10,000-path)
   reference audit for Table 5 (separating chaos truncation, closure, and MC sampling noise).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import scipy.stats
import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "revision"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from experiments.revision_utils import (
    load_selected_v3_ensemble,
    normalize_ac_theta,
    normalize_burgers_theta,
    solve_classical_wce_allen_cahn_vec,
    solve_classical_wce_burgers_vec,
)
from experiments.run_jcp_strengthen_v6 import (
    _fit_eval_ols,
    _solve_wce_chunked,
    compute_gamma_and_reeff,
    compute_residuals_pair,
    partial_corr,
    pearson_and_spearman,
)
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_mc_allen_cahn_1d,
    solve_mc_burgers_1d,
)
from src.training import relative_l2_error
from src.wce import MultiIndexSet, WickTripleProduct, eval_spacetime_basis


def clopper_pearson_ucb(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) binomial upper confidence bound."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(scipy.stats.beta.ppf(1.0 - alpha, k + 1, n - k))


def clopper_pearson_lcb(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) binomial lower confidence bound."""
    if n <= 0 or k <= 0:
        return 0.0
    return float(scipy.stats.beta.ppf(alpha, k, n - k + 1))


def solve_det_burgers_vec(
    u0_batch: torch.Tensor,
    nu: float,
    dt: float = 2e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
) -> torch.Tensor:
    """Standalone deterministic 1D periodic Burgers solver (exact Heun + spectral diffusion + 2/3 dealias)."""
    squeeze_out = u0_batch.ndim == 1
    if squeeze_out:
        u0_batch = u0_batch.unsqueeze(0)
    bs, n_x = u0_batch.shape
    device = u0_batch.device
    n_steps = int(round(t_max / dt))

    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device)
    omega = 2.0 * math.pi * freqs
    dealias_mask = (freqs.abs() <= (n_x // 3)).to(torch.complex64)
    exp_full = torch.exp(-nu * (omega ** 2) * dt)

    u = u0_batch.clone()
    rec_map: dict[int, list[int]] = {}
    u_rec: torch.Tensor | None = None
    if t_record is not None:
        u_rec = torch.zeros((bs, n_x, int(t_record.numel())), device=device, dtype=u.dtype)
        for out_idx, tv in enumerate(t_record.detach().cpu().tolist()):
            st = int(round(float(tv) / dt))
            rec_map.setdefault(st, []).append(out_idx)
        for out_idx in rec_map.get(0, []):
            u_rec[:, :, out_idx] = u

    for step in range(n_steps):
        u_hat1 = torch.fft.rfft(u, dim=-1) * dealias_mask
        ux1 = torch.fft.irfft(1j * omega * u_hat1, n=n_x, dim=-1)
        k1 = -u * ux1
        u_stage = torch.fft.irfft(torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1)

        u_hat2 = torch.fft.rfft(u_stage, dim=-1) * dealias_mask
        ux2 = torch.fft.irfft(1j * omega * u_hat2, n=n_x, dim=-1)
        k2 = -u_stage * ux2
        u_det_diff = torch.fft.irfft(torch.fft.rfft(u + 0.5 * dt * k1, dim=-1) * exp_full, n=n_x, dim=-1)
        u = u_det_diff + 0.5 * dt * k2

        if u_rec is not None:
            for out_idx in rec_map.get(step + 1, []):
                u_rec[:, :, out_idx] = u

    out = u_rec if u_rec is not None else u
    return out.squeeze(0) if squeeze_out else out


def upsample_fourier_ic(u0_64: torch.Tensor, target_nx: int) -> torch.Tensor:
    """Exact trigonometric interpolation of bandlimited K_IC<=3 periodic IC to higher grid resolution."""
    if u0_64.shape[-1] == target_nx:
        return u0_64.clone()
    n_src = u0_64.shape[-1]
    spec = torch.fft.rfft(u0_64, dim=-1) * (target_nx / float(n_src))
    pad_spec = torch.zeros((*u0_64.shape[:-1], target_nx // 2 + 1), dtype=spec.dtype, device=spec.device)
    pad_spec[..., : spec.shape[-1]] = spec
    return torch.fft.irfft(pad_spec, n=target_nx, dim=-1)


def normalized_aurc_tie_aware(score: np.ndarray, ev: np.ndarray, tau: float, c0: float = 0.20) -> dict:
    """Compute exact tie-averaged normalized partial AURC_{c0} = (1 / (1 - c0)) * int_{c0}^1 R(c) dc."""
    n = len(ev)
    order = np.argsort(score, kind="mergesort")
    s_sorted = score[order]
    f_sorted = (ev[order] > tau).astype(np.float64)

    # Tie-group risk averaging so ordering among exact ties never leaks label order
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(s_sorted[j] - s_sorted[i]) <= 1e-15:
            j += 1
        if j - i > 1:
            f_sorted[i:j] = float(np.mean(f_sorted[i:j]))
        i = j

    ks = np.arange(1, n + 1, dtype=np.float64)
    c_grid = ks / float(n)
    r_grid = np.cumsum(f_sorted) / ks

    # Piecewise-linear interpolation onto dense trapezoidal grid on [c0, 1.0]
    cov_pts = np.unique(np.concatenate([[c0], c_grid[c_grid > c0], [1.0]]))
    r_pts = np.interp(cov_pts, c_grid, r_grid)
    aurc = float(np.trapezoid(r_pts, cov_pts) / max(1.0 - c0, 1e-12))

    # Also report standard 5% coverage grid for clean display consistency
    c_disp = np.linspace(0.20, 1.00, 17)
    r_disp = np.interp(c_disp, c_grid, r_grid)
    return {
        "aurc_02": aurc,
        "c_disp": [float(v) for v in c_disp],
        "r_disp": [float(v) for v in r_disp],
        "c_grid": [float(v) for v in c_grid],
        "r_grid": [float(v) for v in r_grid],
    }


# ----------------------------------------------------------------------
# Block A: Table 10 Equal-Complexity, Double Holdout & Empirical Scaling Law
# ----------------------------------------------------------------------
def run_block_a(x_grid: torch.Tensor, t_eval: torch.Tensor) -> dict:
    t0 = time.perf_counter()
    print("[Block A/6] Equal-complexity regressions (M7..M10), Double Holdout, Scaling Law & Gamma_det...", flush=True)
    v6 = json.loads((RESULTS_DIR / "jcp_strengthen_v6.json").read_text(encoding="utf-8"))
    pts = v6["block2_controlled_150"]["scatter_points"]

    n_ic = 30
    nus = [0.015, 0.025, 0.04, 0.06, 0.08]
    u0_30 = sample_periodic_initial_conditions(n_ic, x_grid, generator=torch.Generator().manual_seed(20261216))

    # Compute initial compressive slope S0 = T * ||(-d_x u0)_+||_inf
    nx = x_grid.numel()
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=x_grid.device)
    omega = 2.0 * math.pi * freqs
    du0_dx = torch.fft.irfft(1j * omega.unsqueeze(0) * torch.fft.rfft(u0_30, dim=1), n=nx, dim=1)
    s0_per_ic = torch.clamp(-du0_dx, min=0.0).max(dim=1).values.numpy()  # T = 1.0

    # Compute standalone deterministic Gamma_det per (nu, ic)
    gamma_det_map: dict[tuple[int, float], float] = {}
    for nu_v in nus:
        u_det = solve_det_burgers_vec(u0_30, nu_v, dt=2e-3, t_record=t_eval)
        g_det, _ = compute_gamma_and_reeff(u0_30, u_det, nu_v, x_grid, t_eval)
        for ic_i in range(n_ic):
            gamma_det_map[(ic_i, nu_v)] = float(g_det[ic_i])

    # Assemble parallel arrays (order matches v6 scatter_points)
    ic_ids = np.array([r["ic_id"] for r in pts], dtype=np.int64)
    nu_arr = np.array([r["nu"] for r in pts], dtype=np.float64)
    inv_nu = np.array([r["inv_nu"] for r in pts], dtype=np.float64)
    re_eff = np.array([r["Re_eff"] for r in pts], dtype=np.float64)
    gamma_wce_mean = np.array([r["Gamma"] for r in pts], dtype=np.float64)
    gamma_det = np.array([gamma_det_map[(r["ic_id"], r["nu"])] for r in pts], dtype=np.float64)
    s0_arr = np.array([float(s0_per_ic[r["ic_id"]]) for r in pts], dtype=np.float64)
    r_phys = np.array([r["R_phys"] for r in pts], dtype=np.float64)
    e_v = np.array([r["E_V"] for r in pts], dtype=np.float64)
    log_ev = np.log(e_v)

    gamma_rel_diff = np.abs(gamma_det - gamma_wce_mean) / gamma_wce_mean
    print(
        f"  Gamma_det vs WCE-mean Gamma: max_rel_diff={np.max(gamma_rel_diff):.4f}, "
        f"mean_rel_diff={np.mean(gamma_rel_diff):.4f}, r={np.corrcoef(gamma_det, gamma_wce_mean)[0,1]:.6f}",
        flush=True,
    )

    def _eval_suite(g_vec: np.ndarray) -> dict:
        specs = {
            "M1_log_inv_nu": np.log(inv_nu)[:, None],
            "M2_log_Re_eff": np.log(re_eff)[:, None],
            "M3_Gamma": g_vec[:, None],
            "M3b_log_Gamma": np.log(g_vec)[:, None],
            "M4b_log_Gamma_plus_log_Rphys": np.column_stack([np.log(g_vec), np.log(r_phys)]),
            "M6_log_invnu_plus_log_Gamma": np.column_stack([np.log(inv_nu), np.log(g_vec)]),
            "M7_log_invnu_plus_log_Re_eff": np.column_stack([np.log(inv_nu), np.log(re_eff)]),
            "M8_log_invnu_plus_log_S0": np.column_stack([np.log(inv_nu), np.log(s0_arr)]),
            "M9_log_invnu_plus_log_Gamma_plus_log_Rphys": np.column_stack([np.log(inv_nu), np.log(g_vec), np.log(r_phys)]),
            "M10_log_invnu_plus_log_Re_eff_plus_log_Gamma": np.column_stack([np.log(inv_nu), np.log(re_eff), np.log(g_vec)]),
        }
        ss_tot = float(np.sum((log_ev - np.mean(log_ev)) ** 2))
        cv_res, preds_ic, preds_lovo, preds_dbl = {}, {}, {}, {}

        for mname, x_mat in specs.items():
            # 1) IC 5-fold CV
            oof_ic = np.zeros_like(log_ev)
            for fold in range(5):
                tm = (ic_ids >= fold * 6) & (ic_ids < (fold + 1) * 6)
                oof_ic[tm], _ = _fit_eval_ols(x_mat[~tm], log_ev[~tm], x_mat[tm], log_ev[tm])
            # 2) LOVO 5-fold CV
            oof_lovo = np.zeros_like(log_ev)
            for nu_v in nus:
                tm = np.isclose(nu_arr, nu_v)
                oof_lovo[tm], _ = _fit_eval_ols(x_mat[~tm], log_ev[~tm], x_mat[tm], log_ev[tm])
            # 3) Double Holdout (25 blocks: 6 unseen ICs x 1 unseen nu, train on 24 ICs x 4 nus = 96 pts)
            oof_dbl = np.zeros_like(log_ev)
            fold_dbl_rmses = []
            for fold in range(5):
                ic_te = (ic_ids >= fold * 6) & (ic_ids < (fold + 1) * 6)
                for nu_v in nus:
                    nu_te = np.isclose(nu_arr, nu_v)
                    tm = ic_te & nu_te
                    tr = (~ic_te) & (~nu_te)
                    oof_dbl[tm], f_rmse = _fit_eval_ols(x_mat[tr], log_ev[tr], x_mat[tm], log_ev[tm])
                    fold_dbl_rmses.append(f_rmse)

            preds_ic[mname] = oof_ic
            preds_lovo[mname] = oof_lovo
            preds_dbl[mname] = oof_dbl
            cv_res[mname] = {
                "ic_5fold_R2": float(1.0 - np.sum((log_ev - oof_ic) ** 2) / ss_tot),
                "ic_5fold_rmse": float(np.sqrt(np.mean((log_ev - oof_ic) ** 2))),
                "lovo_R2": float(1.0 - np.sum((log_ev - oof_lovo) ** 2) / ss_tot),
                "lovo_rmse": float(np.sqrt(np.mean((log_ev - oof_lovo) ** 2))),
                "double_R2": float(1.0 - np.sum((log_ev - oof_dbl) ** 2) / ss_tot),
                "double_rmse": float(np.sqrt(np.mean((log_ev - oof_dbl) ** 2))),
                "double_fold_rmse_mean_std": [float(np.mean(fold_dbl_rmses)), float(np.std(fold_dbl_rmses, ddof=1))],
            }

        # Grouped IC-cluster bootstrap 95% CIs (2000 draws) on Delta R^2
        rng = np.random.default_rng(2026)
        pairs = [
            ("M10_minus_M7", "M10_log_invnu_plus_log_Re_eff_plus_log_Gamma", "M7_log_invnu_plus_log_Re_eff"),
            ("M6_minus_M7", "M6_log_invnu_plus_log_Gamma", "M7_log_invnu_plus_log_Re_eff"),
            ("M6_minus_M8", "M6_log_invnu_plus_log_Gamma", "M8_log_invnu_plus_log_S0"),
            ("M6_minus_M2", "M6_log_invnu_plus_log_Gamma", "M2_log_Re_eff"),
            ("M9_minus_M6", "M9_log_invnu_plus_log_Gamma_plus_log_Rphys", "M6_log_invnu_plus_log_Gamma"),
        ]
        delta_ci = {}
        for pname, ma, mb in pairs:
            delta_ci[pname] = {}
            for split_lbl, pdict, k_r2 in [
                ("ic_5fold", preds_ic, "ic_5fold_R2"),
                ("lovo", preds_lovo, "lovo_R2"),
                ("double", preds_dbl, "double_R2"),
            ]:
                boots = []
                for _ in range(2000):
                    s_ics = rng.integers(0, n_ic, size=n_ic)
                    idx = np.concatenate([np.where(ic_ids == ic)[0] for ic in s_ics])
                    yb = log_ev[idx]
                    tot_b = float(np.sum((yb - np.mean(yb)) ** 2))
                    r2_a = 1.0 - float(np.sum((yb - pdict[ma][idx]) ** 2)) / tot_b
                    r2_b = 1.0 - float(np.sum((yb - pdict[mb][idx]) ** 2)) / tot_b
                    boots.append(r2_a - r2_b)
                delta_ci[pname][split_lbl] = {
                    "est": cv_res[ma][k_r2] - cv_res[mb][k_r2],
                    "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                }

        # Empirical scaling relation E_V ~ C * nu^{-a} * Gamma^b
        x_scale = np.column_stack([np.ones(len(log_ev)), np.log(inv_nu), np.log(g_vec)])
        beta_full, *_ = np.linalg.lstsq(x_scale, log_ev, rcond=None)
        logC_full, a_full, b_full = float(beta_full[0]), float(beta_full[1]), float(beta_full[2])

        # IC-bootstrap CI on (C, a, b)
        b_c, b_a, b_b = [], [], []
        for _ in range(2000):
            s_ics = rng.integers(0, n_ic, size=n_ic)
            idx = np.concatenate([np.where(ic_ids == ic)[0] for ic in s_ics])
            bb, *_ = np.linalg.lstsq(x_scale[idx], log_ev[idx], rcond=None)
            b_c.append(math.exp(float(bb[0]))); b_a.append(float(bb[1])); b_b.append(float(bb[2]))

        # Fold-to-fold parameter variability across IC 5-fold, LOVO, Double
        def _fold_params(masks_list):
            cs, as_, bs_ = [], [], []
            for tr in masks_list:
                bf, *_ = np.linalg.lstsq(x_scale[tr], log_ev[tr], rcond=None)
                cs.append(math.exp(float(bf[0]))); as_.append(float(bf[1])); bs_.append(float(bf[2]))
            return {
                "C_mean_std_range": [float(np.mean(cs)), float(np.std(cs, ddof=1)), float(np.min(cs)), float(np.max(cs))],
                "a_mean_std_range": [float(np.mean(as_)), float(np.std(as_, ddof=1)), float(np.min(as_)), float(np.max(as_))],
                "b_mean_std_range": [float(np.mean(bs_)), float(np.std(bs_, ddof=1)), float(np.min(bs_)), float(np.max(bs_))],
            }

        ic_masks = [~((ic_ids >= f * 6) & (ic_ids < (f + 1) * 6)) for f in range(5)]
        lovo_masks = [~np.isclose(nu_arr, nv) for nv in nus]
        dbl_masks = [
            (~((ic_ids >= f * 6) & (ic_ids < (f + 1) * 6))) & (~np.isclose(nu_arr, nv))
            for f in range(5) for nv in nus
        ]

        # Held-out multiplicative error metrics: factor = max(pred/obs, obs/pred)
        def _mult_metrics(oof_log: np.ndarray) -> dict:
            pred_ev = np.exp(oof_log)
            fac = np.maximum(pred_ev / e_v, e_v / pred_ev)
            return {
                "geom_rmse_factor": float(math.exp(float(np.sqrt(np.mean((log_ev - oof_log) ** 2))))),
                "median_mult_factor": float(np.median(fac)),
                "p90_mult_factor": float(np.percentile(fac, 90)),
                "median_abs_rel_err": float(np.median(np.abs(pred_ev - e_v) / e_v)),
                "pearson_EV_obs_pred": float(np.corrcoef(e_v, pred_ev)[0, 1]),
                "spearman_EV_obs_pred": pearson_and_spearman(e_v, pred_ev)["spearman_rho"],
            }

        m6_k = "M6_log_invnu_plus_log_Gamma"
        scaling = {
            "full_fit": {
                "C": math.exp(logC_full),
                "a": a_full,
                "b": b_full,
                "C_ci95": [float(np.percentile(b_c, 2.5)), float(np.percentile(b_c, 97.5))],
                "a_ci95": [float(np.percentile(b_a, 2.5)), float(np.percentile(b_a, 97.5))],
                "b_ci95": [float(np.percentile(b_b, 2.5)), float(np.percentile(b_b, 97.5))],
            },
            "fold_variability": {
                "ic_5fold": _fold_params(ic_masks),
                "lovo": _fold_params(lovo_masks),
                "double_holdout": _fold_params(dbl_masks),
            },
            "heldout_error": {
                "ic_5fold": _mult_metrics(preds_ic[m6_k]),
                "lovo": _mult_metrics(preds_lovo[m6_k]),
                "double_holdout": _mult_metrics(preds_dbl[m6_k]),
            },
            "obs_vs_pred_double": [
                {"nu": float(nu_arr[i]), "Gamma": float(g_vec[i]), "obs_EV": float(e_v[i]),
                 "pred_EV_double": float(math.exp(preds_dbl[m6_k][i])),
                 "pred_EV_iccv": float(math.exp(preds_ic[m6_k][i]))}
                for i in range(len(e_v))
            ],
        }
        return {"cv_models": cv_res, "delta_R2_ci": delta_ci, "empirical_scaling": scaling}

    suite_det = _eval_suite(gamma_det)
    suite_wce_mean = _eval_suite(gamma_wce_mean)
    print(f"  Using standalone Gamma_det: M6 IC-CV R2={suite_det['cv_models']['M6_log_invnu_plus_log_Gamma']['ic_5fold_R2']:.4f}, "
          f"LOVO R2={suite_det['cv_models']['M6_log_invnu_plus_log_Gamma']['lovo_R2']:.4f}, "
          f"Double R2={suite_det['cv_models']['M6_log_invnu_plus_log_Gamma']['double_R2']:.4f}", flush=True)
    print(f"  Equal-complexity M10 - M7 (IC-CV / Double): "
          f"{suite_det['delta_R2_ci']['M10_minus_M7']['ic_5fold']['est']:+.4f} {suite_det['delta_R2_ci']['M10_minus_M7']['ic_5fold']['ci95']} / "
          f"{suite_det['delta_R2_ci']['M10_minus_M7']['double']['est']:+.4f} {suite_det['delta_R2_ci']['M10_minus_M7']['double']['ci95']}", flush=True)
    ff = suite_det["empirical_scaling"]["full_fit"]
    print(f"  Empirical scaling: E_V ~ {ff['C']:.4f} * nu^(-{ff['a']:.3f}) * Gamma^{ff['b']:.3f} "
          f"(a CI {ff['a_ci95']}, b CI {ff['b_ci95']})", flush=True)
    print(f"  [Block A done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "gamma_det_vs_wce_mean": {
            "max_rel_diff": float(np.max(gamma_rel_diff)),
            "mean_rel_diff": float(np.mean(gamma_rel_diff)),
            "pearson_r": float(np.corrcoef(gamma_det, gamma_wce_mean)[0, 1]),
        },
        "suite_gamma_det": suite_det,
        "suite_gamma_wce_mean_check": {
            "cv_models": suite_wce_mean["cv_models"],
            "delta_R2_M10_minus_M7": suite_wce_mean["delta_R2_ci"]["M10_minus_M7"],
        },
    }


# ----------------------------------------------------------------------
# Block B: Spatial & Temporal Reference Convergence Audit
# ----------------------------------------------------------------------
def run_block_b(bg_models, bg_cfg, bg_idx, tri_15, x_grid_64, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block B/6] Spatial & temporal reference convergence audit (Nx in {64,128,256}, dt in {1e-3,5e-4,2.5e-4})...", flush=True)
    # 3 representative ICs: canonical + high-Gamma unseen + median-Gamma unseen from locked set
    u0_can = sample_periodic_initial_conditions(1, x_grid_64, generator=torch.Generator().manual_seed(2026)).squeeze(0)
    u0_lock10 = sample_periodic_initial_conditions(10, x_grid_64, generator=torch.Generator().manual_seed(20261215))
    u_det10 = solve_det_burgers_vec(u0_lock10, 0.04, dt=2e-3, t_record=t_eval)
    g10, _ = compute_gamma_and_reeff(u0_lock10, u_det10, 0.04, x_grid_64, t_eval)
    order10 = np.argsort(g10)
    idx_med = int(order10[5])
    idx_hi = int(order10[-1])

    u0_3_64 = torch.stack([u0_can, u0_lock10[idx_med], u0_lock10[idx_hi]], dim=0)  # (3, 64)
    u0_3_128 = upsample_fourier_ic(u0_3_64, 128)
    u0_3_256 = upsample_fourier_ic(u0_3_64, 256)
    u0_by_nx = {64: u0_3_64, 128: u0_3_128, 256: u0_3_256}

    # Evaluate frozen 3-seed Burgers models once on Nx=64 (u0_64 sensors) and Nx=256 (to verify on fine grid too)
    feats, ords = bg_idx.features(), bg_idx.orders
    x_grid_128 = torch.linspace(0.0, 1.0, 129)[:-1]
    x_grid_256 = torch.linspace(0.0, 1.0, 257)[:-1]
    grid_by_nx = {64: x_grid_64, 128: x_grid_128, 256: x_grid_256}

    nus = [0.015, 0.02, 0.04]
    sig_val = 0.15
    grid_configs = [
        (64, 2e-3), (64, 1e-3), (64, 5e-4), (64, 2.5e-4),
        (128, 1e-3), (128, 5e-4), (128, 2.5e-4),
        (256, 1e-3), (256, 5e-4), (256, 2.5e-4),
    ]

    def _eval_front_and_bias(u_ref_all: torch.Tensor, u_hat_seeds: list[torch.Tensor]) -> dict:
        # u_ref_all: (3, J, Nx, Nt), u_hat_seeds: list of 3 tensors (3, J, Nx, Nt)
        nx = u_ref_all.shape[2]
        freqs = torch.fft.rfftfreq(nx, d=1.0 / nx)
        omega = 2.0 * math.pi * freqs
        ev_ics, b_lin_ics, rad_ics, cf_ics = [], [], [], []
        for i in range(3):
            ur = u_ref_all[i].double()
            u_pos_ref = ur[1:]
            v_ref = (u_pos_ref ** 2).sum(dim=0)
            v_tot = float(v_ref.sum().item())
            u0_bar = ur[0]
            du_signed = torch.fft.irfft(1j * omega.unsqueeze(1) * torch.fft.rfft(u0_bar, dim=0), n=nx, dim=0)
            du_comp = torch.clamp(-du_signed, min=0.0).reshape(-1)
            k_top = max(1, int(round(0.20 * du_comp.numel())))
            top_idx = torch.topk(du_comp, k_top, sorted=False).indices
            mask_f = torch.zeros_like(du_comp, dtype=torch.bool)
            mask_f[top_idx] = True
            mask_f = mask_f.view(v_ref.shape)
            v_f_share = float(v_ref[mask_f].sum().item() / max(v_tot, 1e-30))

            ev_s, bl_s, rad_s, cf_s = [], [], [], []
            for uh in u_hat_seeds:
                uhi = uh[i].double()
                u_pos_hat = uhi[1:]
                v_hat = (u_pos_hat ** 2).sum(dim=0)
                e_vec = u_pos_hat - u_pos_ref
                cross = 2.0 * (u_pos_ref * e_vec).sum(dim=0)
                e_sq = (e_vec ** 2).sum(dim=0)
                dv = v_hat - v_ref

                ev_s.append(float(relative_l2_error(v_hat, v_ref)))
                bl_s.append(float(cross.sum().item() / max(v_tot, 1e-30)))
                v_pos_mask = v_ref > 1e-14
                dot_eu = (e_vec * u_pos_ref).sum(dim=0)
                e_par_sq = torch.where(v_pos_mask, (dot_eu ** 2) / v_ref.clamp_min(1e-30), torch.zeros_like(v_ref))
                rad_s.append(float(e_par_sq[v_pos_mask].sum().item() / max(float(e_sq[v_pos_mask].sum().item()), 1e-30)))
                dv_f_share = float((dv[mask_f] ** 2).sum().item() / max(float((dv ** 2).sum().item()), 1e-30))
                cf_s.append(dv_f_share / max(v_f_share, 1e-30))

            ev_ics.append(float(np.mean(ev_s)))
            b_lin_ics.append(float(np.mean(bl_s)))
            rad_ics.append(float(np.mean(rad_s)))
            cf_ics.append(float(np.mean(cf_s)))
        return {
            "E_V_mean3": float(np.mean(ev_ics)),
            "E_V_canon": ev_ics[0],
            "B_linear_mean3": float(np.mean(b_lin_ics)),
            "B_linear_canon": b_lin_ics[0],
            "rad_share_mean3": float(np.mean(rad_ics)),
            "C_F_top20_mean3": float(np.mean(cf_ics)),
            "C_F_top20_canon": cf_ics[0],
        }

    results_by_nu = {}
    for nu_v in nus:
        th = normalize_burgers_theta(torch.full((3,), nu_v), torch.full((3,), sig_val), bg_cfg["problem"])
        sig_b = torch.full((3,), sig_val)
        u_hat_by_nx = {}
        for nx_v in (64, 128, 256):
            u_hat_by_nx[nx_v] = []
            for _, mdl in bg_models:
                with torch.no_grad():
                    uh = mdl(u0_3_64, th, grid_by_nx[nx_v], t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=ords)["u"]
                u_hat_by_nx[nx_v].append(uh)

        solved = {}
        for nx_v, dt_v in grid_configs:
            key = f"Nx{nx_v}_dt{dt_v:.4g}"
            try:
                u_wce = solve_classical_wce_burgers_vec(
                    u0_by_nx[nx_v], nu_v, sig_val, bg_idx, tri_15, 3, 5, dt=dt_v, t_record=t_eval
                )
                assert torch.all(torch.isfinite(u_wce)), "Non-finite state"
                solved[(nx_v, dt_v)] = u_wce
            except Exception as exc:
                print(f"    [WARN] nu={nu_v}, {key} failed ({exc}); marking unstable", flush=True)
                solved[(nx_v, dt_v)] = None

        fine_ref = solved[(256, 2.5e-4)]
        assert fine_ref is not None
        # Subsample dyadic to 64 points
        fine_64 = fine_ref[:, :, ::4, :]
        fine_mean_64 = fine_64[:, 0, :, :]
        fine_var_64 = (fine_64[:, 1:] ** 2).sum(dim=1)

        rows = []
        for nx_v, dt_v in grid_configs:
            u_wce = solved[(nx_v, dt_v)]
            if u_wce is None:
                rows.append({"Nx": nx_v, "dt": dt_v, "status": "unstable_cfl"})
                continue
            stride = nx_v // 64
            u_sub = u_wce[:, :, ::stride, :]
            m_sub = u_sub[:, 0, :, :]
            v_sub = (u_sub[:, 1:] ** 2).sum(dim=1)
            e_grid_mean = float(np.mean([float(relative_l2_error(m_sub[i], fine_mean_64[i])) for i in range(3)]))
            e_grid_var = float(np.mean([float(relative_l2_error(v_sub[i], fine_var_64[i])) for i in range(3)]))

            g_arr, _ = compute_gamma_and_reeff(u0_by_nx[nx_v], u_wce[:, 0], nu_v, grid_by_nx[nx_v], t_eval)
            # Metrics evaluated on full native Nx grid AND on subsampled 64-pt grid
            mech_native = _eval_front_and_bias(u_wce, u_hat_by_nx[nx_v])
            mech_64 = _eval_front_and_bias(u_sub, u_hat_by_nx[64])
            rows.append({
                "Nx": nx_v,
                "dt": dt_v,
                "status": "ok",
                "E_grid_mean": e_grid_mean,
                "E_grid_var": e_grid_var,
                "Gamma_mean3": float(np.mean(g_arr)),
                "Gamma_canon": float(g_arr[0]),
                "native_metrics": mech_native,
                "sub64_metrics": mech_64,
            })
            print(
                f"  nu={nu_v:.3f} Nx={nx_v:3d} dt={dt_v:.4g}: E_grid^E={e_grid_mean:.4e}, E_grid^V={e_grid_var:.4e}, "
                f"Gamma={np.mean(g_arr):.3f}, B_lin={mech_native['B_linear_mean3']:+.3f}, C_F={mech_native['C_F_top20_mean3']:.2f}x",
                flush=True,
            )
        results_by_nu[str(nu_v)] = rows

    print(f"  [Block B done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "ic_indices_in_seed20261215": {"median_gamma_idx": idx_med, "high_gamma_idx": idx_hi},
        "by_nu": results_by_nu,
    }


# ----------------------------------------------------------------------
# Block C: Nonlinear Modal Compression Gamma_J(T) (Proposition 9)
# ----------------------------------------------------------------------
def _precompute_triple_scatter(idx_set: MultiIndexSet, tri: WickTripleProduct) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    j_modes = idx_set.num_indices
    idx_a = tri.idx_a.long()
    idx_b = tri.idx_b.long()
    idx_c = tri.idx_c.long()
    vals = tri.values.double()
    flat_bg = idx_c * j_modes + idx_b  # A_{gamma, beta}(Z) = sum_alpha C_{alpha, beta, gamma} Z_alpha
    return idx_a, flat_bg, vals, j_modes


def compute_modal_gamma_J(
    z_fields: torch.Tensor,
    idx_a: torch.Tensor,
    flat_bg: torch.Tensor,
    vals: torch.Tensor,
    j_modes: int,
    x_grid: torch.Tensor,
    t_eval: torch.Tensor,
) -> tuple[float, np.ndarray]:
    """Compute Gamma_J(T) = int_0^T max_x [lambda_max(-d_x A(Z(x, t)))]_+ dt exactly.

    Uses exact Rayleigh diagonal lower bound (lambda_max >= max_i H_ii) and Gershgorin
    upper bound (lambda_max <= max_i sum_j |H_ij|) per time slice to skip interior
    nodes that cannot attain max_x lambda_max, then evaluates exact numpy eigvalsh.
    """
    _, nx, nt = z_fields.shape
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=z_fields.device)
    omega = 2.0 * math.pi * freqs
    dz = torch.fft.irfft(1j * omega.view(1, -1, 1) * torch.fft.rfft(z_fields.double(), dim=1), n=nx, dim=1)  # (J, Nx, Nt)
    dz_flat = dz.permute(1, 2, 0).reshape(nx * nt, j_modes)  # (Nx*Nt, J)

    h_flat = torch.zeros((nx * nt, j_modes * j_modes), dtype=torch.float64)
    h_flat.index_add_(1, flat_bg, (-dz_flat[:, idx_a]) * vals.view(1, -1))
    h_np = h_flat.view(nx, nt, j_modes, j_modes).numpy()

    g_j_t = np.zeros(nt, dtype=np.float64)
    for ti in range(nt):
        hm = h_np[:, ti]  # (Nx, J, J)
        diags = np.diagonal(hm, axis1=1, axis2=2)  # (Nx, J)
        row_abs = np.sum(np.abs(hm), axis=2) - np.abs(diags)
        ub_x = np.max(diags + row_abs, axis=1)  # exact Gershgorin UB per x
        lb_t = max(0.0, float(np.max(diags)))   # exact Rayleigh LB at time t
        cand = np.where(ub_x >= lb_t - 1e-12)[0]
        if len(cand) > 0:
            eigs = np.linalg.eigvalsh(hm[cand])[:, -1]
            g_j_t[ti] = max(0.0, float(np.max(eigs)))
        else:
            g_j_t[ti] = lb_t
    gamma_j = float(np.trapezoid(g_j_t, t_eval.numpy()))
    return gamma_j, g_j_t


def run_block_c(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block C/6] Proposition 9 Gamma_J(T) validation: algebraic check, sigma-sweep, 50-case correlation...", flush=True)
    idx_a, flat_bg, vals, j_modes = _precompute_triple_scatter(bg_idx, tri_15)
    feats, ords = bg_idx.features(), bg_idx.orders
    nx = x_grid.numel()
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx)
    omega = 2.0 * math.pi * freqs

    # Precompute exact ||C_alpha||_op and sym(S_psi) norm
    c_op_norms = torch.zeros(j_modes, dtype=torch.float64)
    for alpha in range(1, j_modes):
        mask = tri_15.idx_a == alpha
        if mask.any():
            mat = torch.zeros((j_modes, j_modes), dtype=torch.float64)
            mat[tri_15.idx_c[mask].long(), tri_15.idx_b[mask].long()] += tri_15.values[mask].double()
            c_op_norms[alpha] = float(torch.linalg.norm(mat, ord=2).item())

    # sym S_psi norm across (Nx, Nt)
    psi_all = eval_spacetime_basis(x_grid, t_eval, 3, 5, t_max=1.0).double()  # (M, Nx, Nt)
    tgt = bg_idx.coupling_target.long()
    src = bg_idx.coupling_source.long()
    mode = bg_idx.coupling_mode.long()
    wt = bg_idx.coupling_weight.double()
    sym_spsi_t = []
    for ti in range(t_eval.numel()):
        s_mats = torch.zeros((nx, j_modes, j_modes), dtype=torch.float64)
        for ci in range(tgt.numel()):
            s_mats[:, int(tgt[ci]), int(src[ci])] += float(wt[ci]) * psi_all[int(mode[ci]), :, ti]
        sym_m = 0.5 * (s_mats + s_mats.transpose(-1, -2))
        eigs = torch.linalg.eigvalsh(sym_m)
        sym_spsi_t.append(float(eigs.abs().max().item()))
    int_sym_spsi = float(np.trapezoid(sym_spsi_t, t_eval.numpy()))

    # 1) Exact flux factorization F(U) - F(U_hat) = A(Z) E check on canonical Burgers ID
    u0_can = sample_periodic_initial_conditions(1, x_grid, generator=torch.Generator().manual_seed(2026)).squeeze(0)
    u_cl = solve_classical_wce_burgers_vec(u0_can, 0.04, 0.15, bg_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval).double()
    th_id = normalize_burgers_theta(torch.tensor([0.04]), torch.tensor([0.15]), bg_cfg["problem"])
    with torch.no_grad():
        u_hat = bg_models[0][1](u0_can.unsqueeze(0), th_id, x_grid, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([0.15]), chaos_orders=ords)["u"].squeeze(0).double()
    e_field = u_cl - u_hat  # (J, Nx, Nt)
    z_field = 0.5 * (u_cl + u_hat)

    # F_gamma(U) = 0.5 * sum C_{a,b,c} U_a U_b
    f_u = 0.5 * tri_15.product(u_cl.permute(2, 0, 1), u_cl.permute(2, 0, 1)).permute(1, 2, 0)
    f_uh = 0.5 * tri_15.product(u_hat.permute(2, 0, 1), u_hat.permute(2, 0, 1)).permute(1, 2, 0)
    lhs_flux = f_u - f_uh
    # A(Z) E
    z_perm = z_field.permute(1, 2, 0).reshape(nx * t_eval.numel(), j_modes)
    a_flat = torch.zeros((nx * t_eval.numel(), j_modes * j_modes), dtype=torch.float64)
    a_flat.index_add_(1, flat_bg, z_perm[:, idx_a] * vals.view(1, -1))
    a_mats = a_flat.view(nx * t_eval.numel(), j_modes, j_modes)
    sym_a_err = float((a_mats - a_mats.transpose(-1, -2)).abs().max().item())
    e_perm = e_field.permute(1, 2, 0).reshape(nx * t_eval.numel(), j_modes, 1)
    rhs_flux = torch.bmm(a_mats, e_perm).view(nx, t_eval.numel(), j_modes).permute(2, 0, 1)
    flux_rel_err = float((lhs_flux - rhs_flux).norm().item() / lhs_flux.norm().item())
    print(f"  Algebraic exactness: sym(A(Z)) max err={sym_a_err:.2e}, flux identity rel err={flux_rel_err:.2e}", flush=True)

    # 2) Small-noise sigma sweep on canonical Burgers (nu=0.04)
    u_det_can = solve_det_burgers_vec(u0_can, 0.04, dt=1e-3, t_record=t_eval).double()
    du_det_can = torch.fft.irfft(1j * omega.unsqueeze(1) * torch.fft.rfft(u_det_can, dim=0), n=nx, dim=0)
    gamma_det_can = float(np.trapezoid(torch.clamp(-du_det_can, min=0.0).max(dim=0).values.numpy(), t_eval.numpy()))

    sigmas = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
    sigma_rows = []
    for sig_v in sigmas:
        u_cl_s = solve_classical_wce_burgers_vec(u0_can, 0.04, sig_v, bg_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval).double()
        th_s = normalize_burgers_theta(torch.tensor([0.04]), torch.tensor([sig_v]), bg_cfg["problem"])
        with torch.no_grad():
            uh_s = bg_models[0][1](u0_can.unsqueeze(0), th_s, x_grid, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([sig_v]), chaos_orders=ords)["u"].squeeze(0).double()
        gj_cl, _ = compute_modal_gamma_J(u_cl_s, idx_a, flat_bg, vals, j_modes, x_grid, t_eval)
        gj_mid, _ = compute_modal_gamma_J(0.5 * (u_cl_s + uh_s), idx_a, flat_bg, vals, j_modes, x_grid, t_eval)

        # Weyl upper bound using ||d_x Z_alpha||_inf
        z_mid = 0.5 * (u_cl_s + uh_s)
        dz_cl = torch.fft.irfft(1j * omega.view(1, -1, 1) * torch.fft.rfft(u_cl_s, dim=1), n=nx, dim=1)
        dz0_diff = (dz_cl[0] - du_det_can).abs().max(dim=0).values.numpy()
        int_z0_diff = float(np.trapezoid(dz0_diff, t_eval.numpy()))
        weyl_higher = 0.0
        o1_grad_int = 0.0
        o2_grad_int = 0.0
        for a in range(1, j_modes):
            da_inf = dz_cl[a].abs().max(dim=0).values.numpy()
            da_int = float(np.trapezoid(da_inf, t_eval.numpy()))
            weyl_higher += float(c_op_norms[a].item()) * da_int
            if int(ords[a]) == 1:
                o1_grad_int = max(o1_grad_int, da_int)
            elif int(ords[a]) == 2:
                o2_grad_int = max(o2_grad_int, da_int)

        sigma_rows.append({
            "sigma": sig_v,
            "Gamma_det": gamma_det_can,
            "Gamma_J_cl": gj_cl,
            "Gamma_J_mid_s42": gj_mid,
            "abs_diff_cl_det": abs(gj_cl - gamma_det_can),
            "abs_diff_mid_det": abs(gj_mid - gamma_det_can),
            "weyl_bound_cl": int_z0_diff + weyl_higher,
            "int_dz0_diff_cl": int_z0_diff,
            "weyl_higher_cl": weyl_higher,
            "max_o1_grad_int": o1_grad_int,
            "max_o2_grad_int": o2_grad_int,
        })
        print(
            f"  sigma={sig_v:.2f}: Gamma_det={gamma_det_can:.4f}, Gamma_J(cl)={gj_cl:.4f}, "
            f"Gamma_J(mid)={gj_mid:.4f}, |diff_cl|={abs(gj_cl-gamma_det_can):.4e}, Weyl={int_z0_diff+weyl_higher:.4f}",
            flush=True,
        )
    # Log-log slope of |Gamma_J_cl - Gamma_det| vs sigma on sig in [0.02, 0.20]
    sig_sub = np.array([r["sigma"] for r in sigma_rows[:-1]])
    diff_sub = np.array([max(r["abs_diff_cl_det"], 1e-12) for r in sigma_rows[:-1]])
    slope_gj = float(np.polyfit(np.log(sig_sub), np.log(diff_sub), 1)[0])
    slope_weyl = float(np.polyfit(np.log(sig_sub), np.log([r["weyl_higher_cl"] for r in sigma_rows[:-1]]), 1)[0])
    slope_o1 = float(np.polyfit(np.log(sig_sub), np.log([r["max_o1_grad_int"] for r in sigma_rows[:-1]]), 1)[0])
    slope_o2 = float(np.polyfit(np.log(sig_sub), np.log([r["max_o2_grad_int"] for r in sigma_rows[:-1]]), 1)[0])
    print(f"  Empirical log-log slopes: |Gamma_J_cl-Gamma_det|={slope_gj:.3f}, Weyl_higher={slope_weyl:.3f}, o1_grad={slope_o1:.3f}, o2_grad={slope_o2:.3f}", flush=True)

    # 3) 50-case check (first 10 ICs of seed 20261216 x 5 viscosities)
    nus = [0.015, 0.025, 0.04, 0.06, 0.08]
    u0_10 = sample_periodic_initial_conditions(10, x_grid, generator=torch.Generator().manual_seed(20261216))
    recs50 = []
    within50 = {}
    for nu_v in nus:
        u_wce = solve_classical_wce_burgers_vec(u0_10, nu_v, 0.15, bg_idx, tri_15, 3, 5, dt=2e-3, t_record=t_eval)
        u_det = solve_det_burgers_vec(u0_10, nu_v, dt=2e-3, t_record=t_eval)
        g_det_arr, _ = compute_gamma_and_reeff(u0_10, u_det, nu_v, x_grid, t_eval)
        th = normalize_burgers_theta(torch.full((10,), nu_v), torch.full((10,), 0.15), bg_cfg["problem"])
        sig_b = torch.full((10,), 0.15)
        with torch.no_grad():
            uh0 = bg_models[0][1](u0_10, th, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=ords)["u"]
        ev_s = np.zeros((3, 10))
        for si, (_, mdl) in enumerate(bg_models):
            with torch.no_grad():
                uh = mdl(u0_10, th, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=ords)["u"]
            for i in range(10):
                _, vp = compute_wce_statistics(uh[i]); _, vr = compute_wce_statistics(u_wce[i])
                ev_s[si, i] = float(relative_l2_error(vp, vr))
        ev_mean = ev_s.mean(axis=0)
        g_cl_arr, g_mid_arr = np.zeros(10), np.zeros(10)
        for i in range(10):
            g_cl_arr[i], _ = compute_modal_gamma_J(u_wce[i], idx_a, flat_bg, vals, j_modes, x_grid, t_eval)
            g_mid_arr[i], _ = compute_modal_gamma_J(0.5 * (u_wce[i] + uh0[i]), idx_a, flat_bg, vals, j_modes, x_grid, t_eval)
            recs50.append({
                "nu": nu_v, "ic_id": i, "E_V": float(ev_mean[i]),
                "Gamma_det": float(g_det_arr[i]), "Gamma_J_cl": float(g_cl_arr[i]), "Gamma_J_mid": float(g_mid_arr[i]),
            })
        within50[str(nu_v)] = {
            "rho_Gamma_det": pearson_and_spearman(g_det_arr, ev_mean)["spearman_rho"],
            "rho_Gamma_J_cl": pearson_and_spearman(g_cl_arr, ev_mean)["spearman_rho"],
            "rho_Gamma_J_mid": pearson_and_spearman(g_mid_arr, ev_mean)["spearman_rho"],
            "mean_rel_diff_mid_det": float(np.mean(np.abs(g_mid_arr - g_det_arr) / g_det_arr)),
        }
    gdet50 = np.array([r["Gamma_det"] for r in recs50])
    gcl50 = np.array([r["Gamma_J_cl"] for r in recs50])
    gmid50 = np.array([r["Gamma_J_mid"] for r in recs50])
    ev50 = np.array([r["E_V"] for r in recs50])

    # 4) Canonical stability-exponent audit on Burgers ID, OOD, Low-nu
    stab_audit = {}
    for sname, nu_v, sig_v in [("burgers_id", 0.04, 0.15), ("burgers_ood", 0.03, 0.30), ("burgers_low_nu", 0.015, 0.15)]:
        uc = solve_classical_wce_burgers_vec(u0_can, nu_v, sig_v, bg_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval).double()
        th = normalize_burgers_theta(torch.tensor([nu_v]), torch.tensor([sig_v]), bg_cfg["problem"])
        with torch.no_grad():
            uh = bg_models[0][1](u0_can.unsqueeze(0), th, x_grid, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([sig_v]), chaos_orders=ords)["u"].squeeze(0).double()
        gj_m, _ = compute_modal_gamma_J(0.5 * (uc + uh), idx_a, flat_bg, vals, j_modes, x_grid, t_eval)
        dx = 1.0 / nx
        e_norm_t = float(torch.sqrt(((uc[:, :, -1] - uh[:, :, -1]) ** 2).sum(dim=0).mean()).item())
        exp_prop9 = 0.5 * gj_m + sig_v * int_sym_spsi
        stab_audit[sname] = {
            "Gamma_J_mid": gj_m,
            "half_Gamma_J": 0.5 * gj_m,
            "sigma_int_sym_Spsi": sig_v * int_sym_spsi,
            "prop9_exponent": exp_prop9,
            "E_L2_T": e_norm_t,
        }

    print(f"  50-case pooled log(E_V) r: Gamma_det={np.corrcoef(np.log(gdet50), np.log(ev50))[0,1]:.4f}, "
          f"Gamma_J_cl={np.corrcoef(np.log(gcl50), np.log(ev50))[0,1]:.4f}, "
          f"Gamma_J_mid={np.corrcoef(np.log(gmid50), np.log(ev50))[0,1]:.4f}", flush=True)
    print(f"  [Block C done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "sym_A_max_err": sym_a_err,
        "flux_identity_rel_err": flux_rel_err,
        "int_sym_Spsi": int_sym_spsi,
        "sigma_sweep_canon": sigma_rows,
        "loglog_slopes": {
            "abs_GammaJ_cl_minus_Gamma_det": slope_gj,
            "weyl_higher_term": slope_weyl,
            "max_o1_grad_int": slope_o1,
            "max_o2_grad_int": slope_o2,
        },
        "eval_50_cases": {
            "within_nu": within50,
            "pooled_corr_Gamma_det_vs_GammaJ_mid": pearson_and_spearman(gdet50, gmid50),
            "pooled_corr_log_Gamma_det_logEV": pearson_and_spearman(np.log(gdet50), np.log(ev50)),
            "pooled_corr_log_GammaJ_cl_logEV": pearson_and_spearman(np.log(gcl50), np.log(ev50)),
            "pooled_corr_log_GammaJ_mid_logEV": pearson_and_spearman(np.log(gmid50), np.log(ev50)),
            "records": recs50,
        },
        "canonical_stability_audit": stab_audit,
    }


# ----------------------------------------------------------------------
# Block D: Normalized Front Concentration C_F Multi-IC CIs & 5-Mask Sweep
# ----------------------------------------------------------------------
def _eval_five_masks_for_regime(
    u_wce_30: torch.Tensor,
    u_hat_seeds_30: list[torch.Tensor],
    quantiles: tuple[float, ...],
    x_grid: torch.Tensor,
) -> dict:
    """Evaluate exact multi-IC C_F, B_lin, rad_share, and 5-mask threshold sweep over 30 ICs."""
    nb, j_modes, nx, nt = u_wce_30.shape
    n_tot = nx * nt
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx)
    omega = 2.0 * math.pi * freqs
    rng_rand = np.random.default_rng(98765)

    n_seeds = len(u_hat_seeds_30)
    b_tot_ic = np.zeros(nb)
    b_lin_ic = np.zeros(nb)
    b_quad_ic = np.zeros(nb)
    rad_share_ic = np.zeros(nb)

    mask_names = ["compressive_grad", "expansive_grad", "abs_grad", "ref_variance", "random"]
    cf_ic = {m: {q: np.zeros(nb) for q in quantiles} for m in mask_names}
    err_share_ic = {m: {q: np.zeros(nb) for q in quantiles} for m in mask_names}
    var_share_ic = {m: {q: np.zeros(nb) for q in quantiles} for m in mask_names}

    # Pre-sample 30 fixed random permutations for consistent random spatial-temporal masks
    rand_orders = [rng_rand.permutation(n_tot) for _ in range(25)]

    for i in range(nb):
        ur = u_wce_30[i].double()
        u_pos_ref = ur[1:]
        v_ref = (u_pos_ref ** 2).sum(dim=0)
        v_tot = float(v_ref.sum().item())
        du_signed = torch.fft.irfft(1j * omega.unsqueeze(1) * torch.fft.rfft(ur[0], dim=0), n=nx, dim=0)

        scores = {
            "compressive_grad": torch.clamp(-du_signed, min=0.0).reshape(-1),
            "expansive_grad": torch.clamp(du_signed, min=0.0).reshape(-1),
            "abs_grad": du_signed.abs().reshape(-1),
            "ref_variance": v_ref.reshape(-1),
        }
        # Exact top-k indices per score (equal subset cardinality across all masks!)
        sorted_desc = {m: torch.argsort(sc, descending=True) for m, sc in scores.items()}

        bt_s, bl_s, bq_s, rd_s = [], [], [], []
        cf_s = {m: {q: [] for q in quantiles} for m in mask_names}
        es_s = {m: {q: [] for q in quantiles} for m in mask_names}
        vs_s = {m: {q: [] for q in quantiles} for m in mask_names}

        for si in range(n_seeds):
            uh = u_hat_seeds_30[si][i].double()
            u_pos_hat = uh[1:]
            v_hat = (u_pos_hat ** 2).sum(dim=0)
            e_vec = u_pos_hat - u_pos_ref
            cross = 2.0 * (u_pos_ref * e_vec).sum(dim=0)
            e_sq = (e_vec ** 2).sum(dim=0)
            dv_sq = ((v_hat - v_ref) ** 2).reshape(-1)
            dv_sq_tot = float(dv_sq.sum().item())
            v_flat = v_ref.reshape(-1)

            bl_s.append(float(cross.sum().item() / max(v_tot, 1e-30)))
            bq_s.append(float(e_sq.sum().item() / max(v_tot, 1e-30)))
            bt_s.append(float((v_hat - v_ref).sum().item() / max(v_tot, 1e-30)))

            v_pos = v_ref > 1e-14
            dot_eu = (e_vec * u_pos_ref).sum(dim=0)
            e_par_sq = torch.where(v_pos, (dot_eu ** 2) / v_ref.clamp_min(1e-30), torch.zeros_like(v_ref))
            rd_s.append(float(e_par_sq[v_pos].sum().item() / max(float(e_sq[v_pos].sum().item()), 1e-30)))

            for q in quantiles:
                k_top = max(1, int(round(q * n_tot)))
                for m in ("compressive_grad", "expansive_grad", "abs_grad", "ref_variance"):
                    idx = sorted_desc[m][:k_top]
                    e_sh = float(dv_sq[idx].sum().item() / max(dv_sq_tot, 1e-30))
                    v_sh = float(v_flat[idx].sum().item() / max(v_tot, 1e-30))
                    es_s[m][q].append(e_sh)
                    vs_s[m][q].append(v_sh)
                    cf_s[m][q].append(e_sh / max(v_sh, 1e-30))
                # Average over 25 random masks of identical cardinality k_top
                e_r_acc, v_r_acc, c_r_acc = [], [], []
                for perm in rand_orders:
                    idx_r = torch.from_numpy(perm[:k_top])
                    er = float(dv_sq[idx_r].sum().item() / max(dv_sq_tot, 1e-30))
                    vr = float(v_flat[idx_r].sum().item() / max(v_tot, 1e-30))
                    e_r_acc.append(er); v_r_acc.append(vr); c_r_acc.append(er / max(vr, 1e-30))
                es_s["random"][q].append(float(np.mean(e_r_acc)))
                vs_s["random"][q].append(float(np.mean(v_r_acc)))
                cf_s["random"][q].append(float(np.mean(c_r_acc)))

        b_tot_ic[i] = float(np.mean(bt_s))
        b_lin_ic[i] = float(np.mean(bl_s))
        b_quad_ic[i] = float(np.mean(bq_s))
        rad_share_ic[i] = float(np.mean(rd_s))
        for m in mask_names:
            for q in quantiles:
                cf_ic[m][q][i] = float(np.mean(cf_s[m][q]))
                err_share_ic[m][q][i] = float(np.mean(es_s[m][q]))
                var_share_ic[m][q][i] = float(np.mean(vs_s[m][q]))

    def _boot_mean_ci(arr: np.ndarray) -> dict:
        rng = np.random.default_rng(12345)
        boots = [float(np.mean(arr[rng.integers(0, nb, size=nb)])) for _ in range(2000)]
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "iqr": [float(np.percentile(arr, 25)), float(np.percentile(arr, 75))],
            "ci95_mean": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        }

    out = {
        "B_tot": _boot_mean_ci(b_tot_ic),
        "B_linear": _boot_mean_ci(b_lin_ic),
        "B_quadratic": _boot_mean_ci(b_quad_ic),
        "radial_sq_share": _boot_mean_ci(rad_share_ic),
        "masks": {},
    }
    for m in mask_names:
        out["masks"][m] = {}
        for q in quantiles:
            out["masks"][m][f"{int(round(q*100))}%"] = {
                "C_F": _boot_mean_ci(cf_ic[m][q]),
                "err_share": _boot_mean_ci(err_share_ic[m][q]),
                "var_share": _boot_mean_ci(var_share_ic[m][q]),
            }
    return out


def run_block_d(bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, tri_15, x_grid, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block D/6] 30-IC C_F bootstrap CIs + 5-mask threshold sweep (q in {5,10,15,20,30,40}%)...", flush=True)
    quantiles = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40)

    # First check canonical nu=0.020 vs nu=0.015 explicit values to align text 100%
    u0_can = sample_periodic_initial_conditions(1, x_grid, generator=torch.Generator().manual_seed(2026)).squeeze(0)
    canon_checks = {}
    for label, kind, phys_p, sig_p in [
        ("burgers_id_0.04", "burgers", 0.04, 0.15),
        ("burgers_ood_0.03", "burgers", 0.03, 0.30),
        ("burgers_low_0.02", "burgers", 0.02, 0.15),
        ("burgers_low_0.015", "burgers", 0.015, 0.15),
        ("ac_id_0.08", "allen_cahn", 0.08, 0.12),
        ("ac_ood_0.06", "allen_cahn", 0.06, 0.28),
    ]:
        if kind == "burgers":
            u_wce = solve_classical_wce_burgers_vec(u0_can, phys_p, sig_p, bg_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval).unsqueeze(0)
            th = normalize_burgers_theta(torch.tensor([phys_p]), torch.tensor([sig_p]), bg_cfg["problem"])
            mdls, feats, ords = bg_models, bg_idx.features(), bg_idx.orders
        else:
            u_wce = solve_classical_wce_allen_cahn_vec(u0_can, phys_p, sig_p, ac_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval).unsqueeze(0)
            th = normalize_ac_theta(torch.tensor([phys_p]), torch.tensor([sig_p]), ac_cfg["problem"])
            mdls, feats, ords = ac_models, ac_idx.features(), ac_idx.orders
        uh_s = []
        for _, mdl in mdls:
            with torch.no_grad():
                uh = mdl(u0_can.unsqueeze(0), th, x_grid, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([sig_p]), chaos_orders=ords)["u"]
            uh_s.append(uh)
        res_c = _eval_five_masks_for_regime(u_wce, uh_s, (0.20,), x_grid)
        cf20 = res_c["masks"]["compressive_grad"]["20%"]
        canon_checks[label] = {
            "B_tot": res_c["B_tot"]["mean"],
            "B_lin": res_c["B_linear"]["mean"],
            "B_quad": res_c["B_quadratic"]["mean"],
            "rad_share": res_c["radial_sq_share"]["mean"],
            "comp20_err_share": cf20["err_share"]["mean"],
            "comp20_var_share": cf20["var_share"]["mean"],
            "comp20_C_F": cf20["C_F"]["mean"],
            "abs20_err_share": res_c["masks"]["abs_grad"]["20%"]["err_share"]["mean"],
        }
        print(f"  Canon {label}: B_tot={canon_checks[label]['B_tot']*100:+.2f}%, rad={canon_checks[label]['rad_share']*100:.1f}%, "
              f"err20={canon_checks[label]['comp20_err_share']*100:.1f}%, var20={canon_checks[label]['comp20_var_share']*100:.1f}%, "
              f"C_F={canon_checks[label]['comp20_C_F']:.2f}x", flush=True)

    # Multi-IC 30 locked ICs (seed 20261215)
    u0_lock = sample_periodic_initial_conditions(30, x_grid, generator=torch.Generator().manual_seed(20261215))
    multi_ic = {}
    for rname, kind, phys_p, sig_p in [
        ("burgers_id", "burgers", 0.04, 0.15),
        ("burgers_ood", "burgers", 0.03, 0.30),
        ("burgers_low_nu_0.02", "burgers", 0.02, 0.15),
        ("burgers_low_nu_0.015", "burgers", 0.015, 0.15),
        ("ac_id", "allen_cahn", 0.08, 0.12),
    ]:
        if kind == "burgers":
            u_wce = _solve_wce_chunked(solve_classical_wce_burgers_vec, u0_lock, phys_p, sig_p, bg_idx, tri_15, dt=2e-3, t_record=t_eval, chunk_b=15)
            th = normalize_burgers_theta(torch.full((30,), phys_p), torch.full((30,), sig_p), bg_cfg["problem"])
            mdls, feats, ords = bg_models, bg_idx.features(), bg_idx.orders
        else:
            u_wce = _solve_wce_chunked(solve_classical_wce_allen_cahn_vec, u0_lock, phys_p, sig_p, ac_idx, tri_15, dt=2e-3, t_record=t_eval, chunk_b=15)
            th = normalize_ac_theta(torch.full((30,), phys_p), torch.full((30,), sig_p), ac_cfg["problem"])
            mdls, feats, ords = ac_models, ac_idx.features(), ac_idx.orders
        sig_b = torch.full((30,), sig_p)
        uh_s = []
        for _, mdl in mdls:
            with torch.no_grad():
                uh = mdl(u0_lock, th, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=ords)["u"]
            uh_s.append(uh)
        res_m = _eval_five_masks_for_regime(u_wce, uh_s, quantiles, x_grid)
        multi_ic[rname] = res_m
        cf20 = res_m["masks"]["compressive_grad"]["20%"]
        print(f"  30-IC {rname}: rad={res_m['radial_sq_share']['mean']*100:.1f}% {res_m['radial_sq_share']['ci95_mean']}, "
              f"C_F(20%)={cf20['C_F']['mean']:.2f}x [{cf20['C_F']['ci95_mean'][0]:.2f}, {cf20['C_F']['ci95_mean'][1]:.2f}], "
              f"abs_grad C_F={res_m['masks']['abs_grad']['20%']['C_F']['mean']:.2f}x", flush=True)

    print(f"  [Block D done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {"canonical_exact": canon_checks, "locked30_five_mask_sweep": multi_ic}


# ----------------------------------------------------------------------
# Block E: Fresh 200-IC Selective Reliability, Binomial UCBs & Hybrid Costs
# ----------------------------------------------------------------------
def run_block_e(bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, ad_models, ad_cfg, ad_idx, tri_15, x_grid, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block E/6] Fresh 200-IC fixed-threshold selective reliability + decomposed T_check + 1-seed vs 3-seed amortization...", flush=True)
    feats, ords = bg_idx.features(), bg_idx.orders

    def _eval_burgers_batch(u0_set: torch.Tensor) -> dict:
        nb = u0_set.shape[0]
        u_wce = _solve_wce_chunked(solve_classical_wce_burgers_vec, u0_set, 0.04, 0.15, bg_idx, tri_15, dt=2e-3, t_record=t_eval, chunk_b=15)
        u_det = solve_det_burgers_vec(u0_set, 0.04, dt=2e-3, t_record=t_eval)
        gamma_det, _ = compute_gamma_and_reeff(u0_set, u_det, 0.04, x_grid, t_eval)
        th = normalize_burgers_theta(torch.full((nb,), 0.04), torch.full((nb,), 0.15), bg_cfg["problem"])
        sig_b = torch.full((nb,), 0.15)
        phys_b = torch.full((nb,), 0.04)

        v_ref = (u_wce[:, 1:] ** 2).sum(dim=1)  # (nb, Nx, Nt)
        v_seeds = []
        ev_s = np.zeros((3, nb))
        rp_s = np.zeros((3, nb))
        rp1_s = np.zeros((3, nb))
        er_s = np.zeros((3, nb))

        for si, (_, mdl) in enumerate(bg_models):
            with torch.no_grad():
                uh = mdl(u0_set, th, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=ords)["u"]
            v_hat = (uh[:, 1:] ** 2).sum(dim=1)
            v_seeds.append(v_hat)
            for i in range(nb):
                ev_s[si, i] = float(relative_l2_error(v_hat[i], v_ref[i]))
            # Compute residuals in chunks of <=50 to keep memory low
            rp_list, rp1_list, er_list = [], [], []
            for st in range(0, nb, 50):
                rd = compute_residuals_pair(mdl, u0_set[st : st + 50], th[st : st + 50], sig_b[st : st + 50], phys_b[st : st + 50], "burgers", x_grid, t_eval, bg_idx, tri_15, feats, ords)
                rp_list.append(rd["R_phys"]); rp1_list.append(rd["R_p1"]); er_list.append(rd["E_res_Thm2"])
            rp_s[si] = np.concatenate(rp_list); rp1_s[si] = np.concatenate(rp1_list); er_s[si] = np.concatenate(er_list)

        v_ens = torch.stack(v_seeds, dim=0).mean(dim=0)
        ev_ens = np.array([float(relative_l2_error(v_ens[i], v_ref[i])) for i in range(nb)])
        return {
            "Gamma_det": gamma_det,
            "s42": {"E_V": ev_s[0], "R_phys": rp_s[0], "R_p1": rp1_s[0], "E_res": er_s[0]},
            "ens3": {"E_V": ev_ens, "E_V_per_seed_mean": ev_s.mean(axis=0), "R_phys": rp_s.mean(axis=0), "R_p1": rp1_s.mean(axis=0), "E_res": er_s.mean(axis=0)},
        }

    # Three completely disjoint IC cohorts: 20 dev (54321), 30 calib (20261215), 200 test (20261218)
    u0_dev20 = sample_periodic_initial_conditions(20, x_grid, generator=torch.Generator().manual_seed(54321))
    u0_cal30 = sample_periodic_initial_conditions(30, x_grid, generator=torch.Generator().manual_seed(20261215))
    u0_test200 = sample_periodic_initial_conditions(200, x_grid, generator=torch.Generator().manual_seed(20261218))
    u0_test50 = sample_periodic_initial_conditions(50, x_grid, generator=torch.Generator().manual_seed(20261217))

    dev_d = _eval_burgers_batch(u0_dev20)
    cal_d = _eval_burgers_batch(u0_cal30)
    test200_d = _eval_burgers_batch(u0_test200)
    test50_d = _eval_burgers_batch(u0_test50)

    def _run_selective_mode(dev_m, cal_m, tst_m, g_dev, g_cal, g_tst, tag: str) -> dict:
        # 1) Fit score weights purely on 20 dev ICs
        x_dev = np.column_stack([np.ones(20), g_dev, np.log(dev_m["R_phys"])])
        beta, *_ = np.linalg.lstsq(x_dev, np.log(dev_m["E_V"]), rcond=None)
        s_cal_comb = np.column_stack([np.ones(30), g_cal, np.log(cal_m["R_phys"])]) @ beta
        s_tst_comb = np.column_stack([np.ones(len(g_tst)), g_tst, np.log(tst_m["R_phys"])]) @ beta

        scores_cal = {"E_res": cal_m["E_res"], "R_phys": cal_m["R_phys"], "R_p1": cal_m["R_p1"], "Gamma_det": g_cal, "Combined": s_cal_comb}
        scores_tst = {"E_res": tst_m["E_res"], "R_phys": tst_m["R_phys"], "R_p1": tst_m["R_p1"], "Gamma_det": g_tst, "Combined": s_tst_comb}

        n_tst = len(g_tst)
        out_m = {"beta_dev20": [float(v) for v in beta], "unscreened": {}, "aurc_02": {}, "fixed_threshold_200ic": {}, "paired_aurc_diff": {}}
        for tau in (0.10, 0.20):
            t_key = f"{int(tau*100)}%"
            n_fail_all = int(np.sum(tst_m["E_V"] > tau))
            out_m["unscreened"][t_key] = {
                "n_fail": n_fail_all, "n": n_tst, "rate": float(n_fail_all / n_tst),
                "ucb95": clopper_pearson_ucb(n_fail_all, n_tst),
            }
            out_m["aurc_02"][t_key] = {"Random": {"aurc_02": float(n_fail_all / n_tst)}}
            for sname, sarr in scores_tst.items():
                out_m["aurc_02"][t_key][sname] = normalized_aurc_tie_aware(sarr, tst_m["E_V"], tau, c0=0.20)

            # Paired 2000-resample bootstrap CI for AURC(Gamma_det) - AURC(Combined) and AURC(R_phys) - AURC(Combined)
            rng_p = np.random.default_rng(777 + int(tau * 100))
            diff_gc, diff_rc = [], []
            ag0 = out_m["aurc_02"][t_key]["Gamma_det"]["aurc_02"]
            ac0 = out_m["aurc_02"][t_key]["Combined"]["aurc_02"]
            ar0 = out_m["aurc_02"][t_key]["R_phys"]["aurc_02"]
            for _ in range(2000):
                idx = rng_p.integers(0, n_tst, size=n_tst)
                evb = tst_m["E_V"][idx]
                ag_b = normalized_aurc_tie_aware(scores_tst["Gamma_det"][idx], evb, tau, 0.20)["aurc_02"]
                ac_b = normalized_aurc_tie_aware(scores_tst["Combined"][idx], evb, tau, 0.20)["aurc_02"]
                ar_b = normalized_aurc_tie_aware(scores_tst["R_phys"][idx], evb, tau, 0.20)["aurc_02"]
                diff_gc.append(ag_b - ac_b)
                diff_rc.append(ar_b - ac_b)
            out_m["paired_aurc_diff"][t_key] = {
                "Gamma_minus_Combined": {"est": ag0 - ac0, "ci95": [float(np.percentile(diff_gc, 2.5)), float(np.percentile(diff_gc, 97.5))]},
                "Rphys_minus_Combined": {"est": ar0 - ac0, "ci95": [float(np.percentile(diff_rc, 2.5)), float(np.percentile(diff_rc, 97.5))]},
            }

            # Fixed-threshold evaluation: thresholds frozen from 30 calibration ICs!
            out_m["fixed_threshold_200ic"][t_key] = {}
            for sname in ("Gamma_det", "R_phys", "E_res", "Combined"):
                out_m["fixed_threshold_200ic"][t_key][sname] = {}
                for c_tgt in (0.50, 0.70, 0.80):
                    q_thresh = float(np.quantile(scores_cal[sname], c_tgt))
                    acc_mask = scores_tst[sname] <= q_thresh
                    n_acc = int(np.sum(acc_mask))
                    k_fail = int(np.sum(tst_m["E_V"][acc_mask] > tau)) if n_acc > 0 else 0
                    c_real = float(n_acc / n_tst)
                    cond_risk = float(k_fail / n_acc) if n_acc > 0 else 0.0
                    ucb95 = clopper_pearson_ucb(k_fail, n_acc)
                    hyb_fail = float(k_fail / n_tst)
                    hyb_ucb95 = clopper_pearson_ucb(k_fail, n_tst)
                    out_m["fixed_threshold_200ic"][t_key][sname][f"{int(c_tgt*100)}%"] = {
                        "q_thresh_calib30": q_thresh,
                        "target_cov": c_tgt,
                        "realized_cov": c_real,
                        "n_acc": n_acc,
                        "n_test": n_tst,
                        "k_fail": k_fail,
                        "cond_risk": cond_risk,
                        "cond_risk_ucb95": ucb95,
                        "e2e_hybrid_fail_rate": hyb_fail,
                        "e2e_hybrid_fail_ucb95": hyb_ucb95,
                    }
        print(f"  200-IC ({tag}) tau=20% unscreened={out_m['unscreened']['20%']['rate']*100:.1f}% "
              f"[UCB {out_m['unscreened']['20%']['ucb95']*100:.1f}%]; "
              f"AURC02: Rand={out_m['aurc_02']['20%']['Random']['aurc_02']:.4f}, "
              f"Gamma={out_m['aurc_02']['20%']['Gamma_det']['aurc_02']:.4f}, "
              f"Comb={out_m['aurc_02']['20%']['Combined']['aurc_02']:.4f}, "
              f"Rphys={out_m['aurc_02']['20%']['R_phys']['aurc_02']:.4f}", flush=True)
        for c_lbl in ("50%", "70%", "80%"):
            rr = out_m["fixed_threshold_200ic"]["20%"]["Combined"][c_lbl]
            rg = out_m["fixed_threshold_200ic"]["20%"]["Gamma_det"][c_lbl]
            print(f"    Fixed q({c_lbl}) Comb: real={rr['realized_cov']*100:.1f}% ({rr['n_acc']}/200), "
                  f"k={rr['k_fail']}, risk={rr['cond_risk']*100:.2f}% (UCB {rr['cond_risk_ucb95']*100:.2f}%, hyb {rr['e2e_hybrid_fail_rate']*100:.2f}%) | "
                  f"Gamma_det: real={rg['realized_cov']*100:.1f}%, k={rg['k_fail']}, risk={rg['cond_risk']*100:.2f}% (UCB {rg['cond_risk_ucb95']*100:.2f}%)", flush=True)
        return out_m

    sel_200_s42 = _run_selective_mode(dev_d["s42"], cal_d["s42"], test200_d["s42"], dev_d["Gamma_det"], cal_d["Gamma_det"], test200_d["Gamma_det"], "seed42")
    sel_200_ens = _run_selective_mode(dev_d["ens3"], cal_d["ens3"], test200_d["ens3"], dev_d["Gamma_det"], cal_d["Gamma_det"], test200_d["Gamma_det"], "ens3")

    # Also compute exact tie-averaged normalized AURC_0.2 paired CI + UCBs for the v6 50-IC set
    sel_50_ens = _run_selective_mode(dev_d["ens3"], cal_d["ens3"], test50_d["ens3"], dev_d["Gamma_det"], cal_d["Gamma_det"], test50_d["Gamma_det"], "50ic_ens3")
    ucb_50_table = {
        "c50_0_of_25": {"k": 0, "n": 25, "obs": 0.0, "ucb95": clopper_pearson_ucb(0, 25)},
        "c70_1_of_35": {"k": 1, "n": 35, "obs": 1 / 35.0, "ucb95": clopper_pearson_ucb(1, 35)},
        "c80_4_of_40": {"k": 4, "n": 40, "obs": 4 / 40.0, "ucb95": clopper_pearson_ucb(4, 40)},
    }

    # 2) Decomposed CPU screening latency on 1 query IC (4 CPU threads)
    u0_1 = u0_test200[:1]
    th_1 = normalize_burgers_theta(torch.tensor([0.04]), torch.tensor([0.15]), bg_cfg["problem"])
    sig_1 = torch.tensor([0.15]); phys_1 = torch.tensor([0.04])

    def _bench_ms(fn, n_warm=3, n_rep=10) -> float:
        times = []
        for it in range(n_warm + n_rep):
            ts = time.perf_counter()
            fn()
            dt = (time.perf_counter() - ts) * 1000.0
            if it >= n_warm:
                times.append(dt)
        return float(statistics.median(times))

    def _det_step():
        ud = solve_det_burgers_vec(u0_1, 0.04, dt=2e-3, t_record=t_eval)
        _ = compute_gamma_and_reeff(u0_1, ud, 0.04, x_grid, t_eval)

    def _infer_1():
        with torch.no_grad():
            _ = bg_models[0][1](u0_1, th_1, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_1, chaos_orders=ords)["u"]

    def _infer_3():
        with torch.no_grad():
            for _, mdl in bg_models:
                _ = mdl(u0_1, th_1, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_1, chaos_orders=ords)["u"]

    def _res_1():
        _ = compute_residuals_pair(bg_models[0][1], u0_1, th_1, sig_1, phys_1, "burgers", x_grid, t_eval, bg_idx, tri_15, feats, ords)

    def _res_3():
        for _, mdl in bg_models:
            _ = compute_residuals_pair(mdl, u0_1, th_1, sig_1, phys_1, "burgers", x_grid, t_eval, bg_idx, tri_15, feats, ords)

    t_det_ms = _bench_ms(_det_step, 3, 10)
    t_inf1_ms = _bench_ms(_infer_1, 3, 15)
    t_inf3_ms = _bench_ms(_infer_3, 3, 10)
    t_res1_ms = _bench_ms(_res_1, 3, 10)
    t_res3_ms = _bench_ms(_res_3, 2, 6)
    beta_ref = sel_200_s42["beta_dev20"]
    def _score_step():
        _ = beta_ref[0] + beta_ref[1] * 1.8 + beta_ref[2] * math.log(0.5)
    t_score_ms = _bench_ms(_score_step, 5, 50)

    print(f"  Decomposed 1-IC CPU timing (ms): T_det={t_det_ms:.2f}, T_infer(1/3)={t_inf1_ms:.2f}/{t_inf3_ms:.2f}, "
          f"T_res(1/3)={t_res1_ms:.2f}/{t_res3_ms:.2f}, T_score={t_score_ms:.4f}", flush=True)

    # 3) Locked 30-IC single-seed (seed 42) vs 3-seed ensemble pass rates + Clopper-Pearson 95% LCBs
    u_wce_lock = _solve_wce_chunked(solve_classical_wce_burgers_vec, u0_cal30, 0.04, 0.15, bg_idx, tri_15, dt=2e-3, t_record=t_eval, chunk_b=15)
    u_wce_ac = _solve_wce_chunked(solve_classical_wce_allen_cahn_vec, u0_cal30, 0.08, 0.12, ac_idx, tri_15, dt=2e-3, t_record=t_eval, chunk_b=15)

    def _locked_30_audit(models, th_b, sig_b, idx_s, u_wce_ref, bname: str) -> dict:
        fs, os_ = idx_s.features(), idx_s.orders
        vr = (u_wce_ref[:, 1:] ** 2).sum(dim=1)
        v_list = []
        for _, mdl in models:
            with torch.no_grad():
                uh = mdl(u0_cal30, th_b, x_grid, t_eval, fs, return_derivs=False, noise_amp=sig_b, chaos_orders=os_)["u"]
            v_list.append((uh[:, 1:] ** 2).sum(dim=1))
        ev_s42 = np.array([float(relative_l2_error(v_list[0][i], vr[i])) for i in range(30)])
        v_ens = torch.stack(v_list, dim=0).mean(dim=0)
        ev_ens = np.array([float(relative_l2_error(v_ens[i], vr[i])) for i in range(30)])
        res = {"s42": {}, "ens3": {}}
        for mkey, ev_arr in [("s42", ev_s42), ("ens3", ev_ens)]:
            for tau in (0.02, 0.05, 0.10, 0.20):
                k_pass = int(np.sum(ev_arr <= tau))
                res[mkey][f"{int(tau*100)}%"] = {
                    "k_pass": k_pass, "n": 30, "rate": float(k_pass / 30.0),
                    "lcb95": clopper_pearson_lcb(k_pass, 30),
                }
        return res

    th_bg30 = normalize_burgers_theta(torch.full((30,), 0.04), torch.full((30,), 0.15), bg_cfg["problem"])
    th_ac30 = normalize_ac_theta(torch.full((30,), 0.08), torch.full((30,), 0.12), ac_cfg["problem"])
    locked30_bg = _locked_30_audit(bg_models, th_bg30, torch.full((30,), 0.15), bg_idx, u_wce_lock, "Burgers")
    locked30_ac = _locked_30_audit(ac_models, th_ac30, torch.full((30,), 0.12), ac_idx, u_wce_ac, "AllenCahn")

    # 4) Exact hybrid amortization N_hybrid^* tables (Single-seed vs 3-seed ensemble)
    t_train_1 = 2906.268  # exact seed-42 Burgers training time (s) from summary_v3_phys.json
    t_train_3 = 8765.296  # exact 3-seed Burgers sum (s) from summary_v3_phys.json
    t_wce_bg = 3.889
    t_det_s = t_det_ms * 1e-3
    t_inf1_s = t_inf1_ms * 1e-3
    t_inf3_s = t_inf3_ms * 1e-3
    t_chk1_comb_s = (t_det_ms + t_res1_ms + t_score_ms) * 1e-3
    t_chk3_comb_s = (t_det_ms + t_res3_ms + t_score_ms) * 1e-3
    t_chk_gamma_s = (t_det_ms + t_score_ms) * 1e-3

    def _n_hyb(t_tr, c_real, t_inf, t_chk):
        denom = c_real * t_wce_bg - t_inf - t_chk
        if denom <= 0:
            return None
        return int(math.floor(t_tr / denom)) + 1

    hybrid_tables = {"single_seed_42": [], "ensemble_3seed": []}
    for mode_key, t_tr, t_inf, t_chk_c, sel_dict in [
        ("single_seed_42", t_train_1, t_inf1_s, t_chk1_comb_s, sel_200_s42),
        ("ensemble_3seed", t_train_3, t_inf3_s, t_chk3_comb_s, sel_200_ens),
    ]:
        # Unscreened row
        t_u = t_inf
        hybrid_tables[mode_key].append({
            "criterion": "Unscreened", "target_cov": "100%", "realized_cov": 1.0,
            "cond_risk_20": sel_dict["unscreened"]["20%"]["rate"],
            "cond_risk_20_ucb95": sel_dict["unscreened"]["20%"]["ucb95"],
            "T_check_s": 0.0, "T_hybrid_s": t_u, "speedup": t_wce_bg / t_u,
            "N_hybrid_star": _n_hyb(t_tr, 1.0, t_inf, 0.0),
        })
        for crit, t_chk_val in [("Combined", t_chk_c), ("Gamma_det", t_chk_gamma_s)]:
            for c_lbl in ("50%", "70%", "80%"):
                row = sel_dict["fixed_threshold_200ic"]["20%"][crit][c_lbl]
                cr = row["realized_cov"]
                t_hyb = t_inf + t_chk_val + (1.0 - cr) * t_wce_bg
                hybrid_tables[mode_key].append({
                    "criterion": crit, "target_cov": c_lbl, "realized_cov": cr,
                    "n_acc": row["n_acc"], "k_fail": row["k_fail"],
                    "cond_risk_20": row["cond_risk"], "cond_risk_20_ucb95": row["cond_risk_ucb95"],
                    "e2e_fail_20": row["e2e_hybrid_fail_rate"],
                    "T_check_s": t_chk_val, "T_hybrid_s": t_hyb, "speedup": t_wce_bg / t_hyb,
                    "N_hybrid_star": _n_hyb(t_tr, cr, t_inf, t_chk_val),
                })

    print(f"  [Block E done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "fresh_200ic_s42": sel_200_s42,
        "fresh_200ic_ens3": sel_200_ens,
        "fresh_50ic_ens3_norm_aurc": sel_50_ens,
        "ucb_50ic_table": ucb_50_table,
        "timing_decomposed_ms": {
            "T_det_ms": t_det_ms, "T_infer_1seed_ms": t_inf1_ms, "T_infer_3seed_ms": t_inf3_ms,
            "T_res_1seed_ms": t_res1_ms, "T_res_3seed_ms": t_res3_ms, "T_score_ms": t_score_ms,
            "T_check_Gamma_ms": t_det_ms + t_score_ms,
            "T_check_Combined_1seed_ms": t_det_ms + t_res1_ms + t_score_ms,
            "T_check_Combined_3seed_ms": t_det_ms + t_res3_ms + t_score_ms,
        },
        "locked30_single_vs_ens3": {"burgers": locked30_bg, "allen_cahn": locked30_ac},
        "hybrid_amortization_200ic": hybrid_tables,
        "train_times_s": {
            "advdiff_s42": 1016.547, "advdiff_3seed_sum": 3037.295,
            "burgers_s42": t_train_1, "burgers_3seed_sum": t_train_3,
            "ac_s42": 3055.947, "ac_3seed_sum": 9097.899,
        },
    }


# ----------------------------------------------------------------------
# Block F: Fixed-K_t Chaos-Order Refinement (P=1,2,3) & 3-IC High-MC Audit
# ----------------------------------------------------------------------
def run_block_f(bg_models, bg_cfg, ac_models, ac_cfg, x_grid, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block F/6] Fixed-K_t=4 chaos-order (P=1,2,3) & fixed-P=2 temporal-basis (K_t=2..7) audit vs 10k-MC...", flush=True)
    # Use 3 representative ICs (canonical seed 2026 + 2 locked ICs #0, #1)
    u0_can = sample_periodic_initial_conditions(1, x_grid, generator=torch.Generator().manual_seed(2026)).squeeze(0)
    u0_lock2 = sample_periodic_initial_conditions(2, x_grid, generator=torch.Generator().manual_seed(20261215))
    u0_3 = torch.cat([u0_can.unsqueeze(0), u0_lock2], dim=0)  # (3, 64)

    regimes = [
        ("burgers_id", "burgers", 0.04, 0.15, bg_models, bg_cfg),
        ("ac_id", "allen_cahn", 0.08, 0.12, ac_models, ac_cfg),
        ("ac_ood", "allen_cahn", 0.06, 0.28, ac_models, ac_cfg),
    ]

    # Prebuild MultiIndexSet & WickTripleProduct cache for (Kx=3, Kt, P)
    wce_cache = {}
    for kt_v, p_v in [(4, 1), (4, 2), (4, 3), (2, 2), (3, 2), (5, 2), (7, 2)]:
        idx_s = MultiIndexSet(num_modes_k=3 * kt_v, max_order_p=p_v)
        tri_s = WickTripleProduct(idx_s)
        wce_cache[(kt_v, p_v)] = (idx_s, tri_s)

    out_f = {}
    for rname, kind, phys_p, sig_p, mdls, cfg in regimes:
        mc_vars_10k, mc_means_10k, half_splits = [], [], []
        for ic_i in range(3):
            if kind == "burgers":
                r_a = solve_mc_burgers_1d(u0_3[ic_i], t_eval, phys_p, sig_p, num_modes_kx=3, num_samples=5000, dt=5e-4, seed=91000 + ic_i)
                r_b = solve_mc_burgers_1d(u0_3[ic_i], t_eval, phys_p, sig_p, num_modes_kx=3, num_samples=5000, dt=5e-4, seed=92000 + ic_i)
            else:
                r_a = solve_mc_allen_cahn_1d(u0_3[ic_i], t_eval, phys_p, sig_p, num_modes_kx=3, num_samples=5000, dt=5e-4, seed=91000 + ic_i)
                r_b = solve_mc_allen_cahn_1d(u0_3[ic_i], t_eval, phys_p, sig_p, num_modes_kx=3, num_samples=5000, dt=5e-4, seed=92000 + ic_i)
            v_10k = 0.5 * (r_a["var"] + r_b["var"])
            m_10k = 0.5 * (r_a["mean"] + r_b["mean"])
            mc_vars_10k.append(v_10k)
            mc_means_10k.append(m_10k)
            half_splits.append(float(relative_l2_error(r_a["var"], r_b["var"])))

        # Evaluate v3 ensemble predictions against identical 10k-MC and (3,5,2)-WCE
        idx_def, tri_def = wce_cache[(5, 2)]
        feats_d, ords_d = idx_def.features(), idx_def.orders
        th_fn = normalize_burgers_theta if kind == "burgers" else normalize_ac_theta
        th_b = th_fn(torch.full((3,), phys_p), torch.full((3,), sig_p), cfg["problem"])
        sig_b = torch.full((3,), sig_p)
        v_seeds = []
        for _, mdl in mdls:
            with torch.no_grad():
                uh = mdl(u0_3, th_b, x_grid, t_eval, feats_d, return_derivs=False, noise_amp=sig_b, chaos_orders=ords_d)["u"]
            v_seeds.append((uh[:, 1:] ** 2).sum(dim=1))
        v_nn_ens = torch.stack(v_seeds, dim=0).mean(dim=0)
        nn_vs_10k = float(np.mean([float(relative_l2_error(v_nn_ens[i], mc_vars_10k[i])) for i in range(3)]))

        solver = solve_classical_wce_burgers_vec if kind == "burgers" else solve_classical_wce_allen_cahn_vec

        def _run_cfg(kt_v: int, p_v: int) -> dict:
            idx_s, tri_s = wce_cache[(kt_v, p_v)]
            u_wce = solver(u0_3, phys_p, sig_p, idx_s, tri_s, 3, kt_v, dt=2e-3, t_record=t_eval)
            em_list, ev_list, evt_list = [], [], []
            for i in range(3):
                m_w = u_wce[i, 0]
                v_w = (u_wce[i, 1:] ** 2).sum(dim=0)
                em_list.append(float(relative_l2_error(m_w, mc_means_10k[i])))
                ev_list.append(float(relative_l2_error(v_w, mc_vars_10k[i])))
                evt_list.append(float(relative_l2_error(v_w[:, -1], mc_vars_10k[i][:, -1])))
            return {
                "Kt": kt_v, "P": p_v, "M": idx_s.k, "J": idx_s.num_indices,
                "nnz": int(tri_s.values.numel()),
                "rel_mean_mean3": float(np.mean(em_list)),
                "rel_var_mean3": float(np.mean(ev_list)),
                "rel_var_canon": ev_list[0],
                "rel_varT_mean3": float(np.mean(evt_list)),
            }

        fixed_kt4 = [_run_cfg(4, p_v) for p_v in (1, 2, 3)]
        fixed_p2 = [_run_cfg(kt_v, 2) for kt_v in (2, 3, 5, 7)]
        out_f[rname] = {
            "mc_5k_half_split_mean3": float(np.mean(half_splits)),
            "mc_5k_half_split_canon": half_splits[0],
            "nn_ens_vs_10k_mc_mean3": nn_vs_10k,
            "fixed_Kt4_P_sweep": fixed_kt4,
            "fixed_P2_Kt_sweep": fixed_p2,
        }
        print(
            f"  {rname}: 5k/5k split={np.mean(half_splits):.4f}, NN vs 10k-MC={nn_vs_10k:.4f} | "
            f"Fixed Kt=4 (P=1,2,3)={[(r['P'], round(r['rel_var_mean3'],4), round(r['rel_varT_mean3'],4)) for r in fixed_kt4]} | "
            f"Fixed P=2 (Kt=2,3,5,7)={[(r['Kt'], round(r['rel_var_mean3'],4)) for r in fixed_p2]}",
            flush=True,
        )

    print(f"  [Block F done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return out_f


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=str, default="A,B,C,D,E,F", help="Comma-separated subset of A,B,C,D,E,F")
    args = parser.parse_args()
    sel = {b.strip().upper() for b in args.blocks.split(",") if b.strip()}

    torch.set_num_threads(4)
    torch.manual_seed(0)

    out_path = RESULTS_DIR / "jcp_strengthen_v7.json"
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    x_grid = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)

    t_all = time.perf_counter()
    if "A" in sel:
        results["blockA_controlled_150_ext"] = run_block_a(x_grid, t_eval)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if sel & {"B", "C", "D", "E", "F"}:
        ad_models, ad_cfg, ad_idx = load_selected_v3_ensemble("advdiff")
        bg_models, bg_cfg, bg_idx = load_selected_v3_ensemble("burgers")
        ac_models, ac_cfg, ac_idx = load_selected_v3_ensemble("allen_cahn")
        tri_15 = WickTripleProduct(bg_idx)

    if "B" in sel:
        results["blockB_ref_convergence"] = run_block_b(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if "C" in sel:
        results["blockC_nonlinear_gamma_J"] = run_block_c(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if "D" in sel:
        results["blockD_front_sensitivity"] = run_block_d(bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, tri_15, x_grid, t_eval)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if "E" in sel:
        results["blockE_200ic_hybrid"] = run_block_e(bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, ad_models, ad_cfg, ad_idx, tri_15, x_grid, t_eval)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if "F" in sel:
        results["blockF_fixed_kt_mc"] = run_block_f(bg_models, bg_cfg, ac_models, ac_cfg, x_grid, t_eval)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Saved {out_path} (total elapsed={time.perf_counter()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
