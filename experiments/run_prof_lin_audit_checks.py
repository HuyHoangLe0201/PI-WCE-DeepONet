"""Lightweight CPU-only verification checks for Prof. Guang Lin's review (v33, zero retraining).

Check 1 (A1 & A5): Empirical a posteriori audit of Theorem 2 hypotheses:
    - Rescaled L^infty bound M_v = max_alpha max(||v_alpha||_inf, ||v_hat_alpha||_inf)
    - Global L^2(D) first-shell non-degeneracy floor c_0 = ||A_1^sigma||_{L^2(D)}
    Evaluated across tested sigma sweeps on canonical IC (seed=2026) and on the
    locked 30-IC set (seed=20261215) for frozen 3-seed v3 ensembles (Adv-Diff, Burgers, Allen-Cahn).

Check 2 (A4 & A5): Per-viscosity breakdown of Corollary 3 reference-free bounds
    versus generic Proposition 5 Gronwall exponents across the 50-case Burgers sweep
    (aggregating stored results from jcp_strengthen_v8.json and jcp_strengthen_v9.json).

Check 3 (A13): High-precision 1,000,000-path antithetic Milstein MC reference
    for the Appendix B stochastic logistic ODE sanity check (float64, dt_mc=2e-4),
    including variance SE and a K_t=10 truncation check.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "revision"
sys.path.insert(0, str(ROOT))

from experiments.revision_utils import (
    load_selected_v3_ensemble,
    normalize_ac_theta,
    normalize_advdiff_theta,
    normalize_burgers_theta,
    solve_classical_wce_allen_cahn_vec,
    solve_classical_wce_burgers_vec,
)
from src.solvers import (
    sample_periodic_initial_conditions,
    solve_exact_wce_advection_diffusion,
)
from src.wce import MultiIndexSet, WickTripleProduct, eval_cosine_basis


def _l2_spacetime(field: torch.Tensor, t_grid: torch.Tensor, length: float = 1.0) -> torch.Tensor:
    """Compute ||field||_{L^2(Omega x [t0, t1])} with periodic uniform x and trapezoid t.

    field shape: (..., N_x, N_t).
    """
    sq_x = (field ** 2).mean(dim=-2) * length  # (..., N_t)
    val = torch.trapezoid(sq_x, t_grid, dim=-1)
    return torch.sqrt(torch.clamp(val, min=0.0))


def _rescale_batch(u: torch.Tensor, sigma: float, orders: torch.Tensor) -> torch.Tensor:
    """Rescale u_alpha -> v_alpha = sigma^{-|alpha|} u_alpha. u shape: (..., J, N_x, N_t)."""
    scales = torch.tensor(
        [sigma ** (-int(p)) for p in orders.tolist()],
        dtype=u.dtype,
        device=u.device,
    )
    view_shape = [1] * (u.ndim - 3) + [orders.numel(), 1, 1]
    return u * scales.view(*view_shape)


def _stats(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.quantile(arr, 0.90)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def _eval_case_mv_c0(
    u_cl: torch.Tensor,
    u_hats: list[torch.Tensor],
    u_hats_dense: list[torch.Tensor] | None,
    sigma: float,
    orders: torch.Tensor,
    t_eval: torch.Tensor,
) -> dict:
    """Compute M_v and c_0 on a batch (B, J, N_x, N_t) or single (J, N_x, N_t)."""
    if u_cl.ndim == 3:
        u_cl = u_cl.unsqueeze(0)
        u_hats = [h.unsqueeze(0) for h in u_hats]
        if u_hats_dense is not None:
            u_hats_dense = [h.unsqueeze(0) for h in u_hats_dense]

    o1 = orders >= 1
    o_eq1 = orders == 1
    t_mask = t_eval >= 0.1 - 1e-12
    t_sub = t_eval[t_mask]

    v_cl = _rescale_batch(u_cl, sigma, orders)
    a1_cl = (v_cl[:, o_eq1] ** 2).sum(dim=1)  # (B, N_x, N_t)
    v_tot_cl = (u_cl[:, o1] ** 2).sum(dim=1)  # (B, N_x, N_t)

    mv_cl_per = v_cl.abs().amax(dim=(1, 2, 3))
    c0_cl_full = _l2_spacetime(a1_cl, t_eval)
    c0_cl_d01 = _l2_spacetime(a1_cl[:, :, t_mask], t_sub)
    v_cl_norm_sig2 = _l2_spacetime(v_tot_cl, t_eval) / (sigma ** 2)

    mv_nn_list = []
    c0_nn_full_list = []
    c0_nn_d01_list = []
    for h in u_hats:
        vh = _rescale_batch(h, sigma, orders)
        mv_nn_list.append(vh.abs().amax(dim=(1, 2, 3)))
        a1_h = (vh[:, o_eq1] ** 2).sum(dim=1)
        c0_nn_full_list.append(_l2_spacetime(a1_h, t_eval))
        c0_nn_d01_list.append(_l2_spacetime(a1_h[:, :, t_mask], t_sub))

    mv_nn_per = torch.stack(mv_nn_list, dim=0).amax(dim=0)
    c0_nn_full_mean = torch.stack(c0_nn_full_list, dim=0).mean(dim=0)
    c0_nn_d01_mean = torch.stack(c0_nn_d01_list, dim=0).mean(dim=0)
    c0_nn_full_min = torch.stack(c0_nn_full_list, dim=0).amin(dim=0)

    out = {
        "mv_cl": mv_cl_per,
        "mv_nn": mv_nn_per,
        "mv_joint": torch.maximum(mv_cl_per, mv_nn_per),
        "c0_cl_full": c0_cl_full,
        "c0_cl_d01": c0_cl_d01,
        "v_cl_l2_over_sig2": v_cl_norm_sig2,
        "c0_nn_full_mean": c0_nn_full_mean,
        "c0_nn_full_min": c0_nn_full_min,
        "c0_nn_d01_mean": c0_nn_d01_mean,
    }
    if u_hats_dense is not None:
        mv_d = torch.stack(
            [_rescale_batch(h, sigma, orders).abs().amax(dim=(1, 2, 3)) for h in u_hats_dense],
            dim=0,
        ).amax(dim=0)
        out["mv_nn_dense"] = mv_d
    return out


def run_check1_thm2_mv_c0(device: torch.device) -> dict:
    t0 = time.perf_counter()
    print("[Check 1/3] Auditing Theorem 2 empirical M_v and c_0 across sigma sweeps & 30 locked ICs...", flush=True)

    x_grid = torch.linspace(0.0, 1.0, 65, device=device)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 41, device=device)
    x_dense = torch.linspace(0.0, 1.0, 129, device=device)[:-1]
    t_dense = torch.linspace(0.0, 1.0, 81, device=device)

    u0_canon = sample_periodic_initial_conditions(
        1, x_grid, generator=torch.Generator().manual_seed(2026)
    ).to(device)
    u0_locked = sample_periodic_initial_conditions(
        30, x_grid, generator=torch.Generator().manual_seed(20261215)
    ).to(device)

    ad_models, ad_cfg, ad_idx = load_selected_v3_ensemble("advdiff", device=device)
    bg_models, bg_cfg, bg_idx = load_selected_v3_ensemble("burgers", device=device)
    ac_models, ac_cfg, ac_idx = load_selected_v3_ensemble("allen_cahn", device=device)

    ad_feats = ad_idx.features(device=device)
    bg_feats = bg_idx.features(device=device)
    ac_feats = ac_idx.features(device=device)
    tri_15 = WickTripleProduct(bg_idx).to(device)

    def _run_nn(models, u0_b, th_b, x_g, t_g, feats, sig_val, ords):
        sig_b = torch.full((u0_b.shape[0],), float(sig_val), device=device)
        preds = []
        with torch.no_grad():
            for _, mdl in models:
                out = mdl(
                    u0_b, th_b, x_g, t_g, feats,
                    return_derivs=False, noise_amp=sig_b, chaos_orders=ords,
                )["u"]
                preds.append(out)
        return preds

    # Canonical sigma sweeps
    sweeps = {}

    # 1a. Advection-Diffusion (v=0.6, nu=0.05)
    ad_rows = []
    for sig in (0.05, 0.10, 0.15, 0.20, 0.28):
        u_cl = solve_exact_wce_advection_diffusion(
            u0_canon, t_eval, torch.tensor([0.6]), torch.tensor([0.05]), torch.tensor([sig]), ad_idx
        )
        th = normalize_advdiff_theta(
            torch.tensor([0.6]), torch.tensor([0.05]), torch.tensor([sig]), ad_cfg["problem"]
        )
        preds = _run_nn(ad_models, u0_canon, th, x_grid, t_eval, ad_feats, sig, ad_idx.orders)
        preds_d = _run_nn(ad_models, u0_canon, th, x_dense, t_dense, ad_feats, sig, ad_idx.orders)
        res = _eval_case_mv_c0(u_cl, preds, preds_d, sig, ad_idx.orders, t_eval)
        ad_rows.append({
            "v": 0.6, "nu": 0.05, "sigma": sig,
            "M_v_cl": float(res["mv_cl"].item()),
            "M_v_nn": float(res["mv_nn"].item()),
            "M_v_nn_dense": float(res["mv_nn_dense"].item()),
            "M_v_joint": float(res["mv_joint"].item()),
            "c0_cl_full": float(res["c0_cl_full"].item()),
            "c0_cl_d01": float(res["c0_cl_d01"].item()),
            "c0_nn_full_mean": float(res["c0_nn_full_mean"].item()),
            "c0_nn_full_min": float(res["c0_nn_full_min"].item()),
            "v_cl_l2_over_sig2": float(res["v_cl_l2_over_sig2"].item()),
        })
    sweeps["advdiff"] = ad_rows

    # 1b. Burgers (nu=0.04 across sigma, plus low-nu 0.015 at sigma=0.15)
    bg_rows = []
    for nu, sig in [(0.04, 0.05), (0.04, 0.10), (0.04, 0.15), (0.04, 0.20), (0.04, 0.30), (0.015, 0.15)]:
        u_cl = solve_classical_wce_burgers_vec(
            u0_canon, nu, sig, bg_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval
        )
        th = normalize_burgers_theta(torch.tensor([nu]), torch.tensor([sig]), bg_cfg["problem"])
        preds = _run_nn(bg_models, u0_canon, th, x_grid, t_eval, bg_feats, sig, bg_idx.orders)
        preds_d = _run_nn(bg_models, u0_canon, th, x_dense, t_dense, bg_feats, sig, bg_idx.orders)
        res = _eval_case_mv_c0(u_cl, preds, preds_d, sig, bg_idx.orders, t_eval)
        bg_rows.append({
            "nu": nu, "sigma": sig,
            "M_v_cl": float(res["mv_cl"].item()),
            "M_v_nn": float(res["mv_nn"].item()),
            "M_v_nn_dense": float(res["mv_nn_dense"].item()),
            "M_v_joint": float(res["mv_joint"].item()),
            "c0_cl_full": float(res["c0_cl_full"].item()),
            "c0_cl_d01": float(res["c0_cl_d01"].item()),
            "c0_nn_full_mean": float(res["c0_nn_full_mean"].item()),
            "c0_nn_full_min": float(res["c0_nn_full_min"].item()),
            "v_cl_l2_over_sig2": float(res["v_cl_l2_over_sig2"].item()),
        })
    sweeps["burgers"] = bg_rows

    # 1c. Allen-Cahn (eps=0.08 across sigma)
    ac_rows = []
    for sig in (0.05, 0.10, 0.12, 0.20, 0.28):
        u_cl = solve_classical_wce_allen_cahn_vec(
            u0_canon, 0.08, sig, ac_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval
        )
        th = normalize_ac_theta(torch.tensor([0.08]), torch.tensor([sig]), ac_cfg["problem"])
        preds = _run_nn(ac_models, u0_canon, th, x_grid, t_eval, ac_feats, sig, ac_idx.orders)
        preds_d = _run_nn(ac_models, u0_canon, th, x_dense, t_dense, ac_feats, sig, ac_idx.orders)
        res = _eval_case_mv_c0(u_cl, preds, preds_d, sig, ac_idx.orders, t_eval)
        ac_rows.append({
            "eps": 0.08, "sigma": sig,
            "M_v_cl": float(res["mv_cl"].item()),
            "M_v_nn": float(res["mv_nn"].item()),
            "M_v_nn_dense": float(res["mv_nn_dense"].item()),
            "M_v_joint": float(res["mv_joint"].item()),
            "c0_cl_full": float(res["c0_cl_full"].item()),
            "c0_cl_d01": float(res["c0_cl_d01"].item()),
            "c0_nn_full_mean": float(res["c0_nn_full_mean"].item()),
            "c0_nn_full_min": float(res["c0_nn_full_min"].item()),
            "v_cl_l2_over_sig2": float(res["v_cl_l2_over_sig2"].item()),
        })
    sweeps["allen_cahn"] = ac_rows

    # Locked 30-IC distributions at In-Dist regimes
    locked = {}
    # AD (0.6, 0.05, 0.20)
    u_cl_ad = solve_exact_wce_advection_diffusion(
        u0_locked, t_eval, torch.full((30,), 0.6), torch.full((30,), 0.05), torch.full((30,), 0.20), ad_idx
    )
    th_ad = normalize_advdiff_theta(
        torch.full((30,), 0.6), torch.full((30,), 0.05), torch.full((30,), 0.20), ad_cfg["problem"]
    )
    preds_ad = _run_nn(ad_models, u0_locked, th_ad, x_grid, t_eval, ad_feats, 0.20, ad_idx.orders)
    res_ad = _eval_case_mv_c0(u_cl_ad, preds_ad, None, 0.20, ad_idx.orders, t_eval)
    locked["advdiff_id"] = {
        "params": {"v": 0.6, "nu": 0.05, "sigma": 0.20, "seed": 20261215, "n_ic": 30},
        "M_v_cl": _stats(res_ad["mv_cl"].tolist()),
        "M_v_nn": _stats(res_ad["mv_nn"].tolist()),
        "M_v_joint": _stats(res_ad["mv_joint"].tolist()),
        "c0_cl_full": _stats(res_ad["c0_cl_full"].tolist()),
        "c0_nn_full_mean": _stats(res_ad["c0_nn_full_mean"].tolist()),
        "c0_nn_full_min": _stats(res_ad["c0_nn_full_min"].tolist()),
    }

    # Burgers (0.04, 0.15)
    t_bg = time.perf_counter()
    u_cl_bg = solve_classical_wce_burgers_vec(
        u0_locked, 0.04, 0.15, bg_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval
    )
    print(f"  Burgers 30-IC classical WCE solved in {time.perf_counter()-t_bg:.1f}s", flush=True)
    th_bg = normalize_burgers_theta(
        torch.full((30,), 0.04), torch.full((30,), 0.15), bg_cfg["problem"]
    )
    preds_bg = _run_nn(bg_models, u0_locked, th_bg, x_grid, t_eval, bg_feats, 0.15, bg_idx.orders)
    res_bg = _eval_case_mv_c0(u_cl_bg, preds_bg, None, 0.15, bg_idx.orders, t_eval)
    locked["burgers_id"] = {
        "params": {"nu": 0.04, "sigma": 0.15, "seed": 20261215, "n_ic": 30},
        "M_v_cl": _stats(res_bg["mv_cl"].tolist()),
        "M_v_nn": _stats(res_bg["mv_nn"].tolist()),
        "M_v_joint": _stats(res_bg["mv_joint"].tolist()),
        "c0_cl_full": _stats(res_bg["c0_cl_full"].tolist()),
        "c0_nn_full_mean": _stats(res_bg["c0_nn_full_mean"].tolist()),
        "c0_nn_full_min": _stats(res_bg["c0_nn_full_min"].tolist()),
    }

    # Allen-Cahn (0.08, 0.12)
    t_ac = time.perf_counter()
    u_cl_ac = solve_classical_wce_allen_cahn_vec(
        u0_locked, 0.08, 0.12, ac_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval
    )
    print(f"  Allen-Cahn 30-IC classical WCE solved in {time.perf_counter()-t_ac:.1f}s", flush=True)
    th_ac = normalize_ac_theta(
        torch.full((30,), 0.08), torch.full((30,), 0.12), ac_cfg["problem"]
    )
    preds_ac = _run_nn(ac_models, u0_locked, th_ac, x_grid, t_eval, ac_feats, 0.12, ac_idx.orders)
    res_ac = _eval_case_mv_c0(u_cl_ac, preds_ac, None, 0.12, ac_idx.orders, t_eval)
    locked["allen_cahn_id"] = {
        "params": {"eps": 0.08, "sigma": 0.12, "seed": 20261215, "n_ic": 30},
        "M_v_cl": _stats(res_ac["mv_cl"].tolist()),
        "M_v_nn": _stats(res_ac["mv_nn"].tolist()),
        "M_v_joint": _stats(res_ac["mv_joint"].tolist()),
        "c0_cl_full": _stats(res_ac["c0_cl_full"].tolist()),
        "c0_nn_full_mean": _stats(res_ac["c0_nn_full_mean"].tolist()),
        "c0_nn_full_min": _stats(res_ac["c0_nn_full_min"].tolist()),
    }

    print(f"  [Check 1 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "grid_main": {"N_x": 64, "N_t": 41, "L": 1.0, "T": 1.0},
        "grid_dense_nn": {"N_x": 128, "N_t": 81},
        "canonical_seed": 2026,
        "locked_seed": 20261215,
        "canonical_sigma_sweeps": sweeps,
        "locked_30ic": locked,
    }


def run_check2_cor3_by_nu() -> dict:
    t0 = time.perf_counter()
    print("[Check 2/3] Aggregating per-viscosity Corollary 3 audit vs generic Prop 5...", flush=True)
    v8 = json.loads((RESULTS_DIR / "jcp_strengthen_v8.json").read_text(encoding="utf-8"))
    v9 = json.loads((RESULTS_DIR / "jcp_strengthen_v9.json").read_text(encoding="utf-8"))

    recs = v8["block1_cor3_effectivity"]["eval_50_records"]
    v9_audit = v9["block1_nonvac_l2_audit"]

    out: dict = {"n_total": len(recs), "sigma": 0.15, "source_files": ["jcp_strengthen_v8.json", "jcp_strengthen_v9.json"]}
    nus = sorted({float(r["nu"]) for r in recs})
    out["nus"] = nus

    for mode in ("s42", "ens3"):
        by_nu = {}
        for nu in nus:
            sub = [r[mode] for r in recs if abs(float(r["nu"]) - nu) < 1e-12]
            nu_key = str(nu) if str(nu) in v9_audit[mode]["by_nu"] else f"{nu:.3f}".rstrip("0")
            v9_nu = v9_audit[mode]["by_nu"][nu_key]
            by_nu[f"{nu:.3f}"] = {
                "n": len(sub),
                "prop5_exp": _stats([x["prop5_exponent_for_E_norm"] for x in sub]),
                "int_beta_hat": _stats([x["int_beta_hat"] for x in sub]),
                "int_b_hat": _stats([x["int_b_hat"] for x in sub]),
                "eta_beta_T": _stats([x["eta_beta_T"] for x in sub]),
                "ieff_beta_T": _stats([x["ieff_beta_T"] for x in sub]),
                "r_max_median": float(v9_nu["r_max_median"]),
                "r_max_max": float(v9_nu["r_max_max"]),
                "n_t_viol": int(v9_nu["n_t_viol"]),
                "eq37_q_nonvac_count": int(v9_nu["q_nonvac_count"]),
                "eq37_q_nonvac_rate": float(v9_nu["q_nonvac_rate"]),
                "eq37_l1_ieff_min": float(v9_nu["i_v_l1_min"]),
                "eq37_l1_ieff_median": float(v9_nu["i_v_l1_median"]),
                "eq37_l1_ieff_p90": float(v9_nu["i_v_l1_p90"]),
                "eq39_l2_nonvac_count": int(v9_nu["l2_nonvac_count"]),
                "eq39_l2_nonvac_rate": float(v9_nu["l2_nonvac_rate"]),
                "eq39_l2_ieff_min": float(v9_nu["i_v_l2_min"]),
                "eq39_l2_ieff_median": float(v9_nu["i_v_l2_median"]),
                "eq39_l2_ieff_p90": float(v9_nu["i_v_l2_p90"]),
            }
        all_sub = [r[mode] for r in recs]
        ov = v9_audit[mode]["overall"]
        out[mode] = {
            "overall": {
                "n": len(all_sub),
                "prop5_exp": _stats([x["prop5_exponent_for_E_norm"] for x in all_sub]),
                "int_beta_hat": _stats([x["int_beta_hat"] for x in all_sub]),
                "eta_beta_T": _stats([x["eta_beta_T"] for x in all_sub]),
                "ieff_beta_T": _stats([x["ieff_beta_T"] for x in all_sub]),
                "n_t_viol": int(ov["n_t_viol"]),
                "eq37_q_nonvac_count": int(ov["q_nonvac_count"]),
                "eq37_q_nonvac_rate": float(ov["q_nonvac_rate"]),
                "eq37_l1_ieff_median": float(ov["i_v_l1_median"]),
                "eq37_l1_ieff_p90": float(ov["i_v_l1_p90"]),
                "eq39_l2_nonvac_count": int(ov["l2_nonvac_count"]),
                "eq39_l2_nonvac_rate": float(ov["l2_nonvac_rate"]),
                "eq39_l2_ieff_median": float(ov["i_v_l2_median"]),
                "eq39_l2_ieff_p90": float(ov["i_v_l2_p90"]),
            },
            "by_nu": by_nu,
        }
    print(f"  [Check 2 done in {time.perf_counter()-t0:.2f}s]", flush=True)
    return out


def _solve_logistic_wce_rk4(a: float, b: float, sig: float, u0: float, T: float, kt: int, p_ord: int, dt_wce: float = 1e-3) -> dict:
    n_steps = int(round(T / dt_wce))
    t_nodes = torch.linspace(0.0, T, 2 * n_steps + 1, dtype=torch.float64)
    m_all = eval_cosine_basis(t_nodes.float(), kt, t_max=T).double()

    idx_set = MultiIndexSet(num_modes_k=kt, max_order_p=p_ord)
    tri = WickTripleProduct(idx_set)
    ia, ib, ic, val = tri.idx_a, tri.idx_b, tri.idx_c, tri.values.double()
    tgt = idx_set.coupling_target
    src = idx_set.coupling_source
    mode = idx_set.coupling_mode
    wt = idx_set.coupling_weight.double()
    j_m = idx_set.num_indices

    def rhs(y: torch.Tensor, m_vec: torch.Tensor) -> torch.Tensor:
        y2 = torch.zeros_like(y)
        y2.index_add_(0, ic, y[ia] * y[ib] * val)
        dy = a * y - b * y2
        if tgt.numel() > 0:
            dy.index_add_(0, tgt, sig * wt * m_vec[mode] * y[src])
        return dy

    def eval_terms(y_st: torch.Tensor, m_vec: torch.Tensor) -> tuple[float, float, float]:
        y2_st = torch.zeros_like(y_st)
        y2_st.index_add_(0, ic, y_st[ia] * y_st[ib] * val)
        e2_v = float((y_st ** 2).sum().item())
        e3_v = float(torch.dot(y_st, y2_st).item())
        dy_st = rhs(y_st, m_vec)
        rhs_cl = 2.0 * float(torch.dot(y_st, dy_st).item())
        rhs_it = (2.0 * a + sig ** 2) * e2_v - 2.0 * b * e3_v
        return e2_v, rhs_cl, rhs_it

    y = torch.zeros(j_m, dtype=torch.float64)
    y[0] = u0
    e2_arr = np.empty(n_steps + 1, dtype=np.float64)
    rhs_cl_arr = np.empty(n_steps + 1, dtype=np.float64)
    rhs_it_arr = np.empty(n_steps + 1, dtype=np.float64)

    e2_arr[0], rhs_cl_arr[0], rhs_it_arr[0] = eval_terms(y, m_all[0])
    for s in range(n_steps):
        m0, mm, m1 = m_all[2 * s], m_all[2 * s + 1], m_all[2 * s + 2]
        k1 = rhs(y, m0)
        k2 = rhs(y + 0.5 * dt_wce * k1, mm)
        k3 = rhs(y + 0.5 * dt_wce * k2, mm)
        k4 = rhs(y + dt_wce * k3, m1)
        y = y + (dt_wce / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        e2_arr[s + 1], rhs_cl_arr[s + 1], rhs_it_arr[s + 1] = eval_terms(y, m1)

    delta_e2 = float(e2_arr[-1] - e2_arr[0])
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    closed_res = abs(delta_e2 - float(trap(rhs_cl_arr, dx=dt_wce)))
    ito_gap = abs(delta_e2 - float(trap(rhs_it_arr, dx=dt_wce)))
    return {
        "K_t": int(kt),
        "P": int(p_ord),
        "J": int(j_m),
        "nnz": int(ia.numel()),
        "wce_mean_T": float(y[0].item()),
        "wce_var_T": float((y[1:] ** 2).sum().item()),
        "rk4_discrete_res": closed_res,
        "integrated_ito_balance_gap": ito_gap,
    }


def run_check3_logistic_1m() -> dict:
    t0 = time.perf_counter()
    print("[Check 3/3] Running 1,000,000-path antithetic Milstein MC for stochastic logistic ODE...", flush=True)
    a, b, sig, u0, T = 1.0, 0.8, 0.25, 0.5, 1.0
    dt_mc = 2e-4
    n_steps_mc = int(round(T / dt_mc))
    n_batches = 20
    n_half = 25_000  # 50,000 paths per batch -> 1,000,000 total paths
    n_per_batch = 2 * n_half
    n_total = n_batches * n_per_batch
    sqrt_dt = math.sqrt(dt_mc)

    batch_means = []
    batch_vars = []
    batch_pair_mean_vars = []
    sum_u = 0.0
    sum_u2 = 0.0

    for bi in range(n_batches):
        gen = torch.Generator().manual_seed(2026 + bi)
        u_mc = torch.full((n_per_batch,), u0, dtype=torch.float64)
        for _ in range(n_steps_mc):
            z = torch.randn((n_half,), generator=gen, dtype=torch.float64)
            dW = torch.cat([z, -z], dim=0) * sqrt_dt
            drift = a * u_mc - b * (u_mc ** 2)
            u_mc = (
                u_mc
                + drift * dt_mc
                + sig * u_mc * dW
                + 0.5 * (sig ** 2) * u_mc * (dW ** 2 - dt_mc)
            )
        bm = float(u_mc.mean().item())
        bv = float(u_mc.var(unbiased=True).item())
        pm = 0.5 * (u_mc[:n_half] + u_mc[n_half:])
        batch_means.append(bm)
        batch_vars.append(bv)
        batch_pair_mean_vars.append(float(pm.var(unbiased=True).item()))
        sum_u += float(u_mc.sum().item())
        sum_u2 += float((u_mc ** 2).sum().item())
        if (bi + 1) in (1, 5, 10, 15, 20):
            print(f"  MC batch {bi+1}/{n_batches} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    mc_mean = sum_u / n_total
    mc_var = (sum_u2 - n_total * (mc_mean ** 2)) / (n_total - 1)
    # Batch SEs across 20 independent batches (exact for both mean and variance with antithetic coupling)
    mc_mean_se_batch = statistics.stdev(batch_means) / math.sqrt(n_batches)
    mc_var_se_batch = statistics.stdev(batch_vars) / math.sqrt(n_batches)
    # Paired antithetic mean SE pooled across 500k pairs
    mc_mean_se_anti = math.sqrt(statistics.mean(batch_pair_mean_vars) / (n_batches * n_half))

    print(
        f"  1M MC: mean={mc_mean:.6f} (SE_anti={mc_mean_se_anti:.2e}, SE_batch={mc_mean_se_batch:.2e}), "
        f"var={mc_var:.6f} (SE_batch={mc_var_se_batch:.2e}, rel_SE={mc_var_se_batch/mc_var:.4%})",
        flush=True,
    )

    wce_rows = []
    for kt, p_ord in [(5, 1), (5, 2), (5, 3), (5, 4), (10, 2), (10, 3)]:
        tw = time.perf_counter()
        row = _solve_logistic_wce_rk4(a, b, sig, u0, T, kt, p_ord, dt_wce=1e-3)
        row["rel_err_mean_vs_mc"] = abs(row["wce_mean_T"] - mc_mean) / abs(mc_mean)
        row["rel_err_var_vs_mc"] = abs(row["wce_var_T"] - mc_var) / abs(mc_var)
        row["mean_diff_in_se"] = (row["wce_mean_T"] - mc_mean) / mc_mean_se_anti
        row["var_diff_in_se"] = (row["wce_var_T"] - mc_var) / mc_var_se_batch
        wce_rows.append(row)
        print(
            f"  WCE (Kt={kt:2d}, P={p_ord}, J={row['J']:3d}, nnz={row['nnz']:5d}) in {time.perf_counter()-tw:.1f}s: "
            f"mean={row['wce_mean_T']:.6f} (rel={row['rel_err_mean_vs_mc']:.3e}), "
            f"var={row['wce_var_T']:.6f} (rel={row['rel_err_var_vs_mc']:.4%}), "
            f"rk4_res={row['rk4_discrete_res']:.2e}, ito_gap={row['integrated_ito_balance_gap']:.2e}",
            flush=True,
        )

    print(f"  [Check 3 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "params": {
            "a": a, "b": b, "sigma": sig, "u0": u0, "T": T,
            "n_mc": n_total, "n_batches": n_batches, "n_per_batch": n_per_batch,
            "dt_mc": dt_mc, "dt_wce": 1e-3, "seeds": "2026..2045",
        },
        "mc": {
            "mean_T": mc_mean,
            "mean_se_antithetic": mc_mean_se_anti,
            "mean_se_batch20": mc_mean_se_batch,
            "var_T": mc_var,
            "var_se_batch20": mc_var_se_batch,
            "var_rel_se_batch20": mc_var_se_batch / mc_var,
        },
        "wce_orders": wce_rows,
    }


def main() -> None:
    t_all = time.perf_counter()
    torch.set_num_threads(4)
    device = torch.device("cpu")

    out = {
        "check1_thm2_mv_c0": run_check1_thm2_mv_c0(device),
        "check2_cor3_by_nu": run_check2_cor3_by_nu(),
        "check3_logistic_1M": run_check3_logistic_1m(),
        "total_elapsed_s": time.perf_counter() - t_all,
    }
    out_path = ROOT / "results" / "revision" / "prof_lin_audit_checks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved all checks to {out_path} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
