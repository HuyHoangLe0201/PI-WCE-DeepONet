"""Final Pre-Submission JCP Strengthening CPU Audit Suite (Paper A, v9).

Zero GPU retraining: reuses frozen Burgers v3 checkpoints and saved v7/v8 datasets
strictly on CPU (`torch.set_num_threads(4)`), saving results to `results/revision/jcp_strengthen_v9.json`.

Blocks:
1. Corollary 3 Non-Vacuity, Time-Resolved R_max, and Space-Time L^2 Variance Bound Audit (50 Cases):
   - Reads `eval_50_records` from `jcp_strengthen_v8.json` (zero redundant eigensolves).
   - Evaluates space-time L^2 norms ||V_hat||_{L2}, ||V_cl||_{L2} via fast forward passes on the 50 cases.
   - Computes parabolic-dissipation L^4_{x,t} bound D_eta = (T/L + sqrt(2*T/nu))^(1/4) * eta(T),
     space-time L^2 variance bound 2*||V_hat||_{L2}^(1/2)*D_eta + D_eta^2 (and relative E_V bound
     when ||V_hat||_{L2}^(1/2) > D_eta), non-vacuity rates, relative interval width W_Q,
     L^1_x and L^2_{x,t} variance effectivities I_V, and time-resolved peak ratio R_max = 1 / ieff_beta_min_t,
     overall and stratified by nu in {0.015, 0.025, 0.04, 0.06, 0.08}.
2. Spatial Quadrature Refinement of Corollary 3 Estimator (Nx in {64, 128, 256}):
   - Evaluates int_0^T beta_hat(t) dt, eta(T), ||E(T)||_2, I_eff(T), and cubic cancellation error
     on canonical Burgers at nu = 0.04 (In-Dist) and nu = 0.015 (sigma = 0.15) for Seed 42.
3. Independent Out-of-Grid Confirmation of Reduced Scaling Law (E_V ~ 0.00215 * Gamma_det / nu*):
   - Freezes C_red = 0.00215 (zero refitting!).
   - Samples 25 fresh unseen periodic ICs (seed 20261220) at 3 unseen viscosities
     nu in {0.020, 0.035, 0.050} at sigma = 0.15 (75 cases total).
   - Computes predictive R^2 on log E_V, log-RMSE, median multiplicative error, Spearman rho, and bias by nu.
4. Exact Selective-Prediction Parameters & Pre-Inference Gamma_det Hybrid Costs:
   - Extracts exact S_comb formula, dev-20 weights, linear quantile thresholds q_50/q_70/q_80,
     ensemble aggregation rules, and computes pre-inference Gamma_det-only hybrid latency
     T_hybrid^Gamma = T_det + c_real * T_infer + (1 - c_real) * T_WCE and break-even N_hybrid^*.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "revision"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from experiments.revision_utils import (
    load_selected_v3_ensemble,
    normalize_burgers_theta,
    solve_classical_wce_burgers_vec,
)
from experiments.run_jcp_strengthen_v6 import compute_gamma_and_reeff, pearson_and_spearman
from experiments.run_jcp_strengthen_v7 import (
    _precompute_triple_scatter,
    _solve_wce_chunked,
    solve_det_burgers_vec,
    upsample_fourier_ic,
)
from experiments.run_jcp_strengthen_v8 import (
    _assemble_sym_spsi,
    _compute_eta_envelope,
    _compute_spectral_rates,
    _eval_burgers_residual_and_u,
)
from src.solvers import compute_wce_statistics, sample_periodic_initial_conditions
from src.training import compute_burgers_wce_loss, relative_l2_error
from src.wce import WickTripleProduct


def run_block1(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block 1/4] Non-vacuity, R_max, and parabolic-dissipation L^2_{x,t} variance bound audit (50 cases)...", flush=True)
    v8 = json.loads((RESULTS_DIR / "jcp_strengthen_v8.json").read_text(encoding="utf-8"))
    recs50 = v8["block1_cor3_effectivity"]["eval_50_records"]
    feats, ords = bg_idx.features(), bg_idx.orders
    nus = [0.015, 0.025, 0.04, 0.06, 0.08]
    u0_10 = sample_periodic_initial_conditions(10, x_grid, generator=torch.Generator().manual_seed(20261216))

    # Fast forward-only pass on the exact same 50 cases to compute ||V_hat||_{L2} and ||V_cl||_{L2}
    # (periodic L=1, T=1 => space-time L2 norm = sqrt(mean_{x,t} V^2), using trapezoidal or grid mean consistent with relative_l2_error)
    norms_map: dict[tuple[float, int], dict] = {}
    for nu_v in nus:
        u_wce = solve_classical_wce_burgers_vec(u0_10, nu_v, 0.15, bg_idx, tri_15, 3, 5, dt=2e-3, t_record=t_eval).double()
        v_cl = (u_wce[:, 1:] ** 2).sum(dim=1)  # (10, Nx, Nt)
        th = normalize_burgers_theta(torch.full((10,), nu_v), torch.full((10,), 0.15), bg_cfg["problem"])
        sig_b = torch.full((10,), 0.15)
        with torch.no_grad():
            uh_seeds = [
                mdl(u0_10, th, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=ords)["u"].double()
                for _, mdl in bg_models
            ]
        uh_s42 = uh_seeds[0]
        uh_ens = torch.stack(uh_seeds, dim=0).mean(dim=0)
        v_hat_s42 = (uh_s42[:, 1:] ** 2).sum(dim=1)
        v_hat_ens = (uh_ens[:, 1:] ** 2).sum(dim=1)

        for i in range(10):
            # L2(T_L x [0, T]) with uniform x (dx = 1/Nx) and dt = 1/(Nt-1) trapezoidal or uniform mean;
            # Note: Corollary 3 L2_{x,t} integral uses int_0^T int_0^L |V|^2 dx dt. Use exact trapezoid in t and uniform dx = 1/Nx.
            def _l2_xt(field: torch.Tensor) -> float:
                # field: (Nx, Nt)
                mean_x = (field ** 2).mean(dim=0).numpy()  # int_0^1 f(x,t)^2 dx
                return float(math.sqrt(max(float(np.trapezoid(mean_x, t_eval.numpy())), 0.0)))

            norms_map[(nu_v, i)] = {
                "v_cl_l2": _l2_xt(v_cl[i]),
                "s42": {
                    "v_hat_l2": _l2_xt(v_hat_s42[i]),
                    "v_diff_l2": _l2_xt(v_hat_s42[i] - v_cl[i]),
                    "ev_rel_trapz": _l2_xt(v_hat_s42[i] - v_cl[i]) / max(_l2_xt(v_cl[i]), 1e-30),
                },
                "ens3": {
                    "v_hat_l2": _l2_xt(v_hat_ens[i]),
                    "v_diff_l2": _l2_xt(v_hat_ens[i] - v_cl[i]),
                    "ev_rel_trapz": _l2_xt(v_hat_ens[i] - v_cl[i]) / max(_l2_xt(v_cl[i]), 1e-30),
                },
            }

    T_val, L_val = 1.0, 1.0
    out_modes = {}
    for mkey in ("s42", "ens3"):
        rows_full = []
        for rec in recs50:
            nu_v = float(rec["nu"])
            ic_i = int(rec["ic_id"])
            rm = rec[mkey]
            nm = norms_map[(nu_v, ic_i)][mkey]
            v_cl_l2 = norms_map[(nu_v, ic_i)]["v_cl_l2"]
            v_hat_l2 = nm["v_hat_l2"]
            v_diff_l2 = nm["v_diff_l2"]

            eta_T = float(rm["eta_beta_T"])
            err_T = float(rm["err_T"])
            q_true_T = float(rm["q_true_T"])
            q_hat_T = float(rm["q_hat_T"])
            q_lo, q_hi = rm["q_interval_T"]
            l1_err = float(rm["l1_var_err_T"])
            l1_bnd = float(rm["l1_var_bound_T"])

            # Non-vacuous Q criterion: eta(T) < sqrt(Q_hat(T)) <=> Q_lo > 0
            q_nonvac = bool(eta_T < math.sqrt(max(q_hat_T, 0.0)))
            w_q = float((q_hi - q_lo) / max(q_true_T, 1e-30))
            i_v_l1 = float(l1_bnd / max(l1_err, 1e-30))
            r_max = float(1.0 / max(float(rm["ieff_beta_min_t"]), 1e-30))

            # Parabolic-dissipation L4->L2_{x,t} variance bound (Extension of Corollary 3):
            # ||E_+||_{L4(T_L x [0,T]; l2)} <= D_eta = (T/L + sqrt(2T/nu))^(1/4) * eta(T)
            c_gn_sqrt = T_val / L_val + math.sqrt(2.0 * T_val / nu_v)
            d_eta = (c_gn_sqrt ** 0.25) * eta_T
            b_l2_abs = 2.0 * math.sqrt(max(v_hat_l2, 0.0)) * d_eta + (d_eta ** 2)
            l2_nonvac = bool(d_eta < math.sqrt(max(v_hat_l2, 0.0)))
            i_v_l2 = float(b_l2_abs / max(v_diff_l2, 1e-30))
            rel_ev_bnd = (
                float(b_l2_abs / ((math.sqrt(max(v_hat_l2, 0.0)) - d_eta) ** 2))
                if l2_nonvac
                else None
            )

            rows_full.append({
                "nu": nu_v,
                "ic_id": ic_i,
                "ieff_T": float(rm["ieff_beta_T"]),
                "r_max": r_max,
                "t_viol": bool(r_max > 1.0 + 1e-12),
                "q_nonvac": q_nonvac,
                "w_q": w_q,
                "i_v_l1": i_v_l1,
                "d_eta": d_eta,
                "sqrt_v_hat_l2": math.sqrt(max(v_hat_l2, 0.0)),
                "v_diff_l2": v_diff_l2,
                "b_l2_abs": b_l2_abs,
                "l2_bound_valid": bool(v_diff_l2 <= b_l2_abs + 1e-12),
                "l2_nonvac": l2_nonvac,
                "i_v_l2": i_v_l2,
                "rel_ev_bnd": rel_ev_bnd,
                "ev_rel_trapz": float(nm["ev_rel_trapz"]),
                "ev_rel_bnd_valid": bool(rel_ev_bnd is None or nm["ev_rel_trapz"] <= rel_ev_bnd + 1e-12),
            })

        def _agg(sub: list[dict]) -> dict:
            ieffs = np.array([r["ieff_T"] for r in sub])
            rmax = np.array([r["r_max"] for r in sub])
            wq = np.array([r["w_q"] for r in sub])
            iv1 = np.array([r["i_v_l1"] for r in sub])
            iv2 = np.array([r["i_v_l2"] for r in sub])
            return {
                "n": len(sub),
                "ieff_T_min": float(np.min(ieffs)),
                "ieff_T_median": float(np.median(ieffs)),
                "ieff_T_p90": float(np.percentile(ieffs, 90)),
                "ieff_T_max": float(np.max(ieffs)),
                "r_max_median": float(np.median(rmax)),
                "r_max_max": float(np.max(rmax)),
                "n_t_viol": int(sum(1 for r in sub if r["t_viol"])),
                "q_nonvac_count": int(sum(1 for r in sub if r["q_nonvac"])),
                "q_nonvac_rate": float(np.mean([r["q_nonvac"] for r in sub])),
                "w_q_median": float(np.median(wq)),
                "w_q_p90": float(np.percentile(wq, 90)),
                "i_v_l1_min": float(np.min(iv1)),
                "i_v_l1_median": float(np.median(iv1)),
                "i_v_l1_p90": float(np.percentile(iv1, 90)),
                "l2_viol_count": int(sum(1 for r in sub if not r["l2_bound_valid"])),
                "l2_nonvac_count": int(sum(1 for r in sub if r["l2_nonvac"])),
                "l2_nonvac_rate": float(np.mean([r["l2_nonvac"] for r in sub])),
                "i_v_l2_min": float(np.min(iv2)),
                "i_v_l2_median": float(np.median(iv2)),
                "i_v_l2_p90": float(np.percentile(iv2, 90)),
            }

        strat = {str(nu_v): _agg([r for r in rows_full if abs(r["nu"] - nu_v) < 1e-8]) for nu_v in nus}
        overall = _agg(rows_full)
        out_modes[mkey] = {"overall": overall, "by_nu": strat}

        print(
            f"  [{mkey}] overall: R_max med={overall['r_max_median']:.3f}, max={overall['r_max_max']:.3f} (viol={overall['n_t_viol']}/50); "
            f"Q_nonvac={overall['q_nonvac_count']}/50 ({overall['q_nonvac_rate']*100:.0f}%), med W_Q={overall['w_q_median']:.2f}; "
            f"med I_V_L1={overall['i_v_l1_median']:.2f}x; "
            f"L2_xt viol={overall['l2_viol_count']}/50, L2_nonvac={overall['l2_nonvac_count']}/50, med I_V_L2={overall['i_v_l2_median']:.2f}x (min={overall['i_v_l2_min']:.2f}x)",
            flush=True,
        )
        for nu_v in nus:
            s = strat[str(nu_v)]
            print(
                f"    nu={nu_v:.3f}: med I_eff={s['ieff_T_median']:.2f}x, max R_max={s['r_max_max']:.3f}, "
                f"Q_nonvac={s['q_nonvac_count']}/10, med W_Q={s['w_q_median']:.2f}, "
                f"med I_V_L1={s['i_v_l1_median']:.2f}x, med I_V_L2={s['i_v_l2_median']:.2f}x, L2_nonvac={s['l2_nonvac_count']}/10",
                flush=True,
            )

    print(f"  [Block 1 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return out_modes


def run_block2(bg_models, bg_cfg, bg_idx, tri_15, x_grid_64, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block 2/4] Spatial quadrature refinement of Corollary 3 estimator (Nx in {64, 128, 256})...", flush=True)
    idx_a, flat_bg, vals, j_modes = _precompute_triple_scatter(bg_idx, tri_15)
    feats, ords = bg_idx.features(), bg_idx.orders
    mdl = bg_models[0][1]  # seed 42
    u0_64 = sample_periodic_initial_conditions(1, x_grid_64, generator=torch.Generator().manual_seed(2026)).squeeze(0)

    out = {}
    for regime_name, nu_v, sig_v in [("burgers_id_nu0.04", 0.04, 0.15), ("burgers_low_nu0.015", 0.015, 0.15)]:
        out[regime_name] = {}
        th = normalize_burgers_theta(torch.tensor([nu_v]), torch.tensor([sig_v]), bg_cfg["problem"])
        sig_t = torch.tensor([sig_v])
        nu_t = torch.tensor([nu_v])

        for nx_v, dt_ref in [(64, 1e-3), (128, 5e-4), (256, 2.5e-4)]:
            xg = torch.linspace(0.0, 1.0, nx_v + 1)[:-1]
            u0_fine = upsample_fourier_ic(u0_64.unsqueeze(0), nx_v).squeeze(0)
            uc = solve_classical_wce_burgers_vec(u0_fine, nu_v, sig_v, bg_idx, tri_15, 3, 5, dt=dt_ref, t_record=t_eval).double()

            # Evaluate frozen neural model on finer x-grid xg using 64-sensor input u0_64
            mdl.zero_grad(set_to_none=True)
            pred = mdl(
                u0_64.unsqueeze(0), th, xg, t_eval, feats,
                return_derivs=True, noise_amp=sig_t, chaos_orders=ords,
            )
            ld = compute_burgers_wce_loss(
                pred, u0_fine.unsqueeze(0), nu_t, sig_t, xg, t_eval, bg_idx, tri_15,
                3, 5, 2, parseval_loss=True, causal_eps=1.0,
                order0_weight=10.0, order1_weight=2.0, order2_weight=0.5,
                return_residual=True, use_triangular_stopgrad=False,
            )
            uh = pred["u"].detach().double()
            res_hat = ld["residual"].detach().double()
            sym_s = _assemble_sym_spsi(bg_idx, xg, t_eval)
            uh0 = uh.squeeze(0)
            res0 = res_hat.squeeze(0)
            e_field = uc - uh0

            # Cubic cancellation on Nx grid
            freqs_l = torch.fft.rfftfreq(nx_v, d=1.0 / nx_v)
            omega_l = 2.0 * math.pi * freqs_l
            de = torch.fft.irfft(1j * omega_l.view(1, -1, 1) * torch.fft.rfft(e_field, dim=1), n=nx_v, dim=1)
            de_flat = de.permute(1, 2, 0).reshape(nx_v * t_eval.numel(), j_modes)
            ae_flat = torch.zeros((nx_v * t_eval.numel(), j_modes * j_modes), dtype=torch.float64)
            ae_flat.index_add_(1, flat_bg, de_flat[:, idx_a] * vals.view(1, -1))
            ae_mats = ae_flat.view(nx_v, t_eval.numel(), j_modes, j_modes)
            e_xt = e_field.permute(1, 2, 0)
            quad_form_xt = torch.einsum("xtj,xtjk,xtk->xt", e_xt, ae_mats, e_xt)
            max_cubic = float(quad_form_xt.mean(dim=0).abs().max().item())

            rates = _compute_spectral_rates(uh0, sym_s, sig_v, idx_a, flat_bg, vals, j_modes, t_eval)
            e_l2_t = torch.sqrt((e_field ** 2).sum(dim=0).mean(dim=0)).numpy()
            res_l2_t = torch.sqrt((res0 ** 2).sum(dim=0).mean(dim=0)).numpy()
            eta_t = _compute_eta_envelope(float(e_l2_t[0]), res_l2_t, rates["beta_hat_t"], t_eval.numpy())

            row = {
                "Nx": nx_v,
                "dt_ref": dt_ref,
                "int_beta_hat": rates["int_beta_hat"],
                "gamma_hat_J": rates["gamma_hat_J"],
                "eta_T": float(eta_t[-1]),
                "err_T": float(e_l2_t[-1]),
                "ieff_T": float(eta_t[-1] / max(float(e_l2_t[-1]), 1e-30)),
                "r_max": float(np.max(e_l2_t[1:] / np.maximum(eta_t[1:], 1e-30))),
                "max_cubic_cancel_err": max_cubic,
                "int_res_l2": float(np.trapezoid(res_l2_t, t_eval.numpy())),
            }
            out[regime_name][str(nx_v)] = row
            print(
                f"  {regime_name} Nx={nx_v:3d}: int_beta={row['int_beta_hat']:.4f}, eta_T={row['eta_T']:.4f}, "
                f"err_T={row['err_T']:.4f}, I_eff={row['ieff_T']:.2f}x, cubic={row['max_cubic_cancel_err']:.2e}",
                flush=True,
            )

    print(f"  [Block 2 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return out


def run_block3(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block 3/4] Independent 75-case out-of-grid confirmation of frozen C_red = 0.00215...", flush=True)
    c_red_frozen = 0.0021500066836377526
    n_ic = 25
    nus_unseen = [0.020, 0.035, 0.050]
    sig_val = 0.15
    u0_25 = sample_periodic_initial_conditions(n_ic, x_grid, generator=torch.Generator().manual_seed(20261220))
    feats, ords = bg_idx.features(), bg_idx.orders

    records = []
    for nu_v in nus_unseen:
        u_wce = _solve_wce_chunked(solve_classical_wce_burgers_vec, u0_25, nu_v, sig_val, bg_idx, tri_15, dt=2e-3, t_record=t_eval, chunk_b=25)
        u_det = solve_det_burgers_vec(u0_25, nu_v, dt=2e-3, t_record=t_eval)
        g_det_arr, re_arr = compute_gamma_and_reeff(u0_25, u_det, nu_v, x_grid, t_eval)

        th = normalize_burgers_theta(torch.full((n_ic,), nu_v), torch.full((n_ic,), sig_val), bg_cfg["problem"])
        sig_b = torch.full((n_ic,), sig_val)
        ev_mat = np.zeros((len(bg_models), n_ic), dtype=np.float64)
        v_seeds = []
        for si, (_, mdl) in enumerate(bg_models):
            with torch.no_grad():
                uh = mdl(u0_25, th, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=ords)["u"]
            v_seeds.append((uh[:, 1:] ** 2).sum(dim=1))
            for i in range(n_ic):
                _, vp = compute_wce_statistics(uh[i])
                _, vr = compute_wce_statistics(u_wce[i])
                ev_mat[si, i] = float(relative_l2_error(vp, vr))

        v_ref = (u_wce[:, 1:] ** 2).sum(dim=1)
        v_ens = torch.stack(v_seeds, dim=0).mean(dim=0)
        ev_ens = np.array([float(relative_l2_error(v_ens[i], v_ref[i])) for i in range(n_ic)])
        ev_mean3 = ev_mat.mean(axis=0)

        for i in range(n_ic):
            # L=1, T=1 => nu* = nu * T / L^2 = nu
            pred_red = c_red_frozen * float(g_det_arr[i]) / nu_v
            records.append({
                "ic_id": i,
                "nu": nu_v,
                "nu_star": nu_v,
                "Gamma_det": float(g_det_arr[i]),
                "Re_eff": float(re_arr[i]),
                "E_V_mean3": float(ev_mean3[i]),
                "E_V_ens_var": float(ev_ens[i]),
                "pred_EV_red": float(pred_red),
            })

    obs = np.array([r["E_V_mean3"] for r in records])
    obs_ens = np.array([r["E_V_ens_var"] for r in records])
    pred = np.array([r["pred_EV_red"] for r in records])
    nu_arr = np.array([r["nu"] for r in records])
    log_obs = np.log(obs)
    log_pred = np.log(pred)
    log_res = log_obs - log_pred

    ss_tot = float(np.sum((log_obs - np.mean(log_obs)) ** 2))
    r2_oo = float(1.0 - np.sum(log_res ** 2) / ss_tot)
    rmse_oo = float(np.sqrt(np.mean(log_res ** 2)))
    med_mult = float(np.exp(np.median(np.abs(log_res))))
    p90_mult = float(np.exp(np.percentile(np.abs(log_res), 90)))
    corr = pearson_and_spearman(pred, obs)

    # Also evaluate against M_full OLS parameters from v8 (C=0.003098068, a=0.874617, b=1.076025)
    g_arr = np.array([r["Gamma_det"] for r in records])
    pred_full = 0.0030980679691639604 * (nu_arr ** (-0.8746170112235634)) * (g_arr ** 1.0760253691307418)
    log_res_full = log_obs - np.log(pred_full)
    r2_oo_full = float(1.0 - np.sum(log_res_full ** 2) / ss_tot)
    rmse_oo_full = float(np.sqrt(np.mean(log_res_full ** 2)))

    by_nu = {}
    for nu_v in nus_unseen:
        m = np.isclose(nu_arr, nu_v)
        lr = log_res[m]
        lrf = log_res_full[m]
        by_nu[str(nu_v)] = {
            "n": int(np.sum(m)),
            "mean_obs_EV": float(np.mean(obs[m])),
            "mean_Gamma_det": float(np.mean(g_arr[m])),
            "red_mean_log_bias": float(np.mean(lr)),
            "red_log_rmse": float(np.sqrt(np.mean(lr ** 2))),
            "red_med_mult_err": float(np.exp(np.median(np.abs(lr)))),
            "full_mean_log_bias": float(np.mean(lrf)),
            "full_log_rmse": float(np.sqrt(np.mean(lrf ** 2))),
        }

    # Check ens_var target as secondary metric
    log_obs_ens = np.log(obs_ens)
    r2_ens = float(1.0 - np.sum((log_obs_ens - log_pred) ** 2) / float(np.sum((log_obs_ens - np.mean(log_obs_ens)) ** 2)))

    print(
        f"  75-case Out-of-Grid Confirmation (frozen C_red=0.00215): "
        f"R2={r2_oo:.4f}, log-RMSE={rmse_oo:.4f}, med_mult={med_mult:.3f}x, p90_mult={p90_mult:.3f}x, "
        f"rho={corr['spearman_rho']:.4f}, r_log={pearson_and_spearman(log_pred, log_obs)['pearson_r']:.4f} "
        f"(vs M_full R2={r2_oo_full:.4f}, RMSE={rmse_oo_full:.4f}; ens_var R2={r2_ens:.4f})",
        flush=True,
    )
    for nu_v in nus_unseen:
        b = by_nu[str(nu_v)]
        print(
            f"    unseen nu={nu_v:.3f}: mean E_V={b['mean_obs_EV']:.4f}, red bias={b['red_mean_log_bias']:+.4f}, "
            f"red RMSE={b['red_log_rmse']:.4f}, med_mult={b['red_med_mult_err']:.2f}x",
            flush=True,
        )

    print(f"  [Block 3 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "c_red_frozen": c_red_frozen,
        "seed": 20261220,
        "n_ic": n_ic,
        "nus_unseen": nus_unseen,
        "n_total": len(records),
        "r2_reduced": r2_oo,
        "log_rmse_reduced": rmse_oo,
        "med_mult_err_reduced": med_mult,
        "p90_mult_err_reduced": p90_mult,
        "spearman_rho": corr["spearman_rho"],
        "pearson_r_linear": corr["pearson_r"],
        "pearson_r_log": pearson_and_spearman(log_pred, log_obs)["pearson_r"],
        "r2_full_frozen": r2_oo_full,
        "log_rmse_full_frozen": rmse_oo_full,
        "r2_reduced_on_v_ens": r2_ens,
        "by_nu": by_nu,
        "records": records,
    }


def run_block4() -> dict:
    print("[Block 4/4] Extracting exact selective-prediction parameters and pre-inference Gamma_det hybrid costs...", flush=True)
    v7 = json.loads((RESULTS_DIR / "jcp_strengthen_v7.json").read_text(encoding="utf-8"))
    be = v7["blockE_200ic_hybrid"]
    td = be["timing_decomposed_ms"]
    tt = be["train_times_s"]

    t_wce = 3.889
    t_det = td["T_det_ms"] * 1e-3
    t_score = td["T_score_ms"] * 1e-3
    t_inf1 = td["T_infer_1seed_ms"] * 1e-3
    t_inf3 = td["T_infer_3seed_ms"] * 1e-3

    # Note: for Gamma_det-only pre-inference screening, rejected inputs never invoke neural inference:
    # T_hybrid^Gamma = (T_det + T_score) + c_real * T_infer + (1 - c_real) * T_WCE
    pre_inf_gamma = {"single_seed_42": [], "ensemble_3seed": []}
    for mkey, skey, t_tr, t_inf in [
        ("single_seed_42", "fresh_200ic_s42", tt["burgers_s42"], t_inf1),
        ("ensemble_3seed", "fresh_200ic_ens3", tt["burgers_3seed_sum"], t_inf3),
    ]:
        ft = be[skey]["fixed_threshold_200ic"]["20%"]["Gamma_det"]
        for c_lbl in ("50%", "70%", "80%"):
            r = ft[c_lbl]
            cr = r["realized_cov"]
            t_hyb_pre = t_det + t_score + cr * t_inf + (1.0 - cr) * t_wce
            denom = cr * (t_wce - t_inf) - (t_det + t_score)
            n_star_pre = int(math.floor(t_tr / denom)) + 1 if denom > 0 else None
            pre_inf_gamma[mkey].append({
                "target_cov": c_lbl,
                "realized_cov": cr,
                "q_thresh_calib30": r["q_thresh_calib30"],
                "T_hybrid_pre_s": t_hyb_pre,
                "speedup_pre": t_wce / t_hyb_pre,
                "N_hybrid_pre_star": n_star_pre,
            })

    exact_params = {
        "s42": {
            "beta_dev20": be["fresh_200ic_s42"]["beta_dev20"],
            "thresholds_calib30_20pct": {
                "Combined": {q: be["fresh_200ic_s42"]["fixed_threshold_200ic"]["20%"]["Combined"][q]["q_thresh_calib30"] for q in ("50%", "70%", "80%")},
                "Gamma_det": {q: be["fresh_200ic_s42"]["fixed_threshold_200ic"]["20%"]["Gamma_det"][q]["q_thresh_calib30"] for q in ("50%", "70%", "80%")},
            },
        },
        "ens3": {
            "beta_dev20": be["fresh_200ic_ens3"]["beta_dev20"],
            "thresholds_calib30_20pct": {
                "Combined": {q: be["fresh_200ic_ens3"]["fixed_threshold_200ic"]["20%"]["Combined"][q]["q_thresh_calib30"] for q in ("50%", "70%", "80%")},
                "Gamma_det": {q: be["fresh_200ic_ens3"]["fixed_threshold_200ic"]["20%"]["Gamma_det"][q]["q_thresh_calib30"] for q in ("50%", "70%", "80%")},
            },
        },
        "pre_inference_gamma_only_hybrid": pre_inf_gamma,
    }
    print(f"  s42 beta_dev20 = {[round(x, 4) for x in exact_params['s42']['beta_dev20']]}", flush=True)
    print(f"  ens3 beta_dev20 = {[round(x, 4) for x in exact_params['ens3']['beta_dev20']]}", flush=True)
    print(f"  ens3 Comb q50/q70/q80 = { {k: round(v, 4) for k, v in exact_params['ens3']['thresholds_calib30_20pct']['Combined'].items()} }", flush=True)
    print(f"  ens3 Gamma q50/q70/q80 = { {k: round(v, 4) for k, v in exact_params['ens3']['thresholds_calib30_20pct']['Gamma_det'].items()} }", flush=True)
    print(f"  Pre-inference Gamma_det 3-seed: {pre_inf_gamma['ensemble_3seed']}", flush=True)
    return exact_params


def main():
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    bg_models, bg_cfg, bg_idx = load_selected_v3_ensemble("burgers")
    tri_15 = WickTripleProduct(bg_idx)
    x_grid = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)

    # First verify how _eval_burgers_residual_and_u works when nx_v > 64!
    b1 = run_block1(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval)
    b4 = run_block4()
    b3 = run_block3(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval)
    b2 = run_block2(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval)

    out = {
        "block1_nonvac_l2_audit": b1,
        "block2_spatial_refinement": b2,
        "block3_independent_75case_red_confirm": b3,
        "block4_selective_params_and_preinf": b4,
        "elapsed_s": float(time.perf_counter() - t_start),
    }
    out_path = RESULTS_DIR / "jcp_strengthen_v9.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved v9 audit JSON to {out_path} in {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
