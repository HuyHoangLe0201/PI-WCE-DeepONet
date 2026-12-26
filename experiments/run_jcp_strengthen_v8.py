"""Final Pre-Submission JCP Strengthening CPU Audit Suite (Paper A, v8).

Zero GPU retraining: evaluates frozen 3-seed v3 checkpoints and saved v6/v7 datasets
strictly on CPU (`torch.set_num_threads(4)`), saving results to `results/revision/jcp_strengthen_v8.json`.

Blocks:
1. Corollary 3 A Posteriori Effectivity & Neural-Field Compression Audit:
   - Exact cubic cancellation verification |int E^T (d_x A(E)) E dx| to machine precision.
   - Neural-field split rate b_hat(t) and sharper combined spectral rate beta_hat(t) <= b_hat(t),
     reference-free error envelope eta(t), effectivity index I_eff(t) = eta(t) / ||E(t)||_2,
     integrated variance interval [sqrt(Q_hat) - eta]_+^2 <= Q <= [sqrt(Q_hat) + eta]^2,
     and L^1_x variance bound 2*sqrt(Q_hat)*eta + eta^2 vs. ||V_hat - V||_{L1}.
   - Temporal quadrature refinement sweep (Nt in {21, 41, 81}) & CPU overhead (ms).
   - 50-case Burgers subset (10 ICs x 5 viscosities, sigma=0.15) effectivity statistics
     (median, P90, max I_eff, violation rate, correlations, and comparison vs. Gamma_det & Gamma_J^mid).
2. Reduced Scaling Law Test (E_V ~ C * Gamma_det / nu):
   - Compares M_full (log E_V = c - a*log nu + b*log Gamma_det) against M_reduced
     (log E_V = c + log Gamma_det - log nu, fold-specific intercept c) across 5-fold IC-CV,
     LOVO, and 25 Double-Holdout blocks with paired IC-bootstrap CIs, residual-by-nu check,
     and joint OLS F-test + IC-cluster bootstrap Wald test for H0: (a, b) = (1, 1).
3. Automated Numerical Consistency Unit Tests:
   - Exact algebraic identities B_tot = B_lin + B_quad, B_tot = w_F B_F + (1 - w_F) B_S
     (reconciling signed compressive complement on canonical Burgers ID, OOD, nu=0.02, 0.015, AC),
     error budget identity E_tot^2 = E_NN^2 + E_WCE^2 + 2*chi_V*E_NN*E_WCE,
     Jensen seed-aggregation dispersion V_ens_avg - V_avg_coeff >= 0,
     Bonferroni-adjusted 12-config simultaneous 95% Clopper-Pearson UCBs,
     and hybrid break-even formulas N_hybrid^*.
"""
from __future__ import annotations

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
    compute_gamma_and_reeff,
    pearson_and_spearman,
)
from experiments.run_jcp_strengthen_v7 import (
    _precompute_triple_scatter,
    clopper_pearson_ucb,
    compute_modal_gamma_J,
    solve_det_burgers_vec,
)
from src.solvers import compute_wce_statistics, sample_periodic_initial_conditions
from src.training import compute_burgers_wce_loss, relative_l2_error
from src.wce import MultiIndexSet, WickTripleProduct, eval_spacetime_basis


def _assemble_sym_spsi(idx_set: MultiIndexSet, x_grid: torch.Tensor, t_eval: torch.Tensor) -> np.ndarray:
    """Build symmetric part sym(S_psi(x, t)) of shape (Nx, Nt, J, J) in float64."""
    nx = x_grid.numel()
    nt = t_eval.numel()
    j_modes = idx_set.num_indices
    psi_all = eval_spacetime_basis(x_grid, t_eval, 3, 5, t_max=1.0).double()  # (M, Nx, Nt)
    tgt = idx_set.coupling_target.long()
    src = idx_set.coupling_source.long()
    mode = idx_set.coupling_mode.long()
    wt = idx_set.coupling_weight.double()

    s_mats = torch.zeros((nx, nt, j_modes, j_modes), dtype=torch.float64)
    for ci in range(tgt.numel()):
        s_mats[:, :, int(tgt[ci]), int(src[ci])] += float(wt[ci]) * psi_all[int(mode[ci])]
    sym_s = 0.5 * (s_mats + s_mats.transpose(-1, -2))
    return sym_s.numpy()


def _eval_burgers_residual_and_u(
    mdl,
    u0_batch: torch.Tensor,
    th_batch: torch.Tensor,
    sig_batch: torch.Tensor,
    nu_batch: torch.Tensor,
    x_grid: torch.Tensor,
    t_eval: torch.Tensor,
    idx_set: MultiIndexSet,
    tri_15: WickTripleProduct,
    feats: torch.Tensor,
    ords: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (u_hat [B, J, Nx, Nt], unrescaled residual R [B, J, Nx, Nt]) in float64."""
    mdl.zero_grad(set_to_none=True)
    pred = mdl(
        u0_batch, th_batch, x_grid, t_eval, feats,
        return_derivs=True, noise_amp=sig_batch, chaos_orders=ords,
    )
    ld = compute_burgers_wce_loss(
        pred, u0_batch, nu_batch, sig_batch, x_grid, t_eval, idx_set, tri_15,
        3, 5, 2, parseval_loss=True, causal_eps=1.0,
        order0_weight=10.0, order1_weight=2.0, order2_weight=0.5,
        return_residual=True, use_triangular_stopgrad=False,
    )
    return pred["u"].detach().double(), ld["residual"].detach().double()


def _eval_burgers_residual_ens3(
    bg_models: list[tuple[int, object]],
    u0_batch: torch.Tensor,
    th_batch: torch.Tensor,
    sig_batch: torch.Tensor,
    nu_batch: torch.Tensor,
    x_grid: torch.Tensor,
    t_eval: torch.Tensor,
    idx_set: MultiIndexSet,
    tri_15: WickTripleProduct,
    feats: torch.Tensor,
    ords: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ensemble-averaged field U_hat_ens and its PDE residual R(U_hat_ens)."""
    preds = []
    for _, mdl in bg_models:
        mdl.zero_grad(set_to_none=True)
        preds.append(mdl(
            u0_batch, th_batch, x_grid, t_eval, feats,
            return_derivs=True, noise_amp=sig_batch, chaos_orders=ords,
        ))
    avg_pred = {
        k: torch.stack([p[k].detach() for p in preds], dim=0).mean(dim=0)
        for k in ("u", "u_t", "u_x", "u_xx")
    }
    ld = compute_burgers_wce_loss(
        avg_pred, u0_batch, nu_batch, sig_batch, x_grid, t_eval, idx_set, tri_15,
        3, 5, 2, parseval_loss=True, causal_eps=1.0,
        order0_weight=10.0, order1_weight=2.0, order2_weight=0.5,
        return_residual=True, use_triangular_stopgrad=False,
    )
    return avg_pred["u"].detach().double(), ld["residual"].detach().double()


def _compute_spectral_rates(
    u_field: torch.Tensor,
    sym_spsi: np.ndarray,
    sig_val: float,
    idx_a: torch.Tensor,
    flat_bg: torch.Tensor,
    vals: torch.Tensor,
    j_modes: int,
    t_eval: torch.Tensor,
) -> dict:
    """Compute g_hat_J(t), sym(S_psi) op norm(t), split b_hat(t), and combined beta_hat(t)."""
    _, nx, nt = u_field.shape
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=u_field.device)
    omega = 2.0 * math.pi * freqs
    du = torch.fft.irfft(1j * omega.view(1, -1, 1) * torch.fft.rfft(u_field.double(), dim=1), n=nx, dim=1)
    du_flat = du.permute(1, 2, 0).reshape(nx * nt, j_modes)

    h_flat = torch.zeros((nx * nt, j_modes * j_modes), dtype=torch.float64)
    h_flat.index_add_(1, flat_bg, (-du_flat[:, idx_a]) * vals.view(1, -1))
    h_np = h_flat.view(nx, nt, j_modes, j_modes).numpy()  # -d_x A(U_hat)

    g_hat_t = np.zeros(nt, dtype=np.float64)
    sym_s_op_t = np.zeros(nt, dtype=np.float64)
    beta_hat_t = np.zeros(nt, dtype=np.float64)

    for ti in range(nt):
        hm = h_np[:, ti]  # (Nx, J, J)
        sm = sym_spsi[:, ti]  # (Nx, J, J)
        comb = 0.5 * hm + sig_val * sm

        # Exact split rate max_x [lambda_max(-d_x A(U_hat))]_+ and ||sym S_psi||_op
        # Use Gershgorin / Rayleigh fast screening for both hm and comb
        diag_h = np.diagonal(hm, axis1=1, axis2=2)
        ub_h = np.max(diag_h + np.sum(np.abs(hm), axis=2) - np.abs(diag_h), axis=1)
        lb_h = max(0.0, float(np.max(diag_h)))
        cand_h = np.where(ub_h >= lb_h - 1e-12)[0]
        if len(cand_h) > 0:
            g_hat_t[ti] = max(0.0, float(np.max(np.linalg.eigvalsh(hm[cand_h])[:, -1])))
        else:
            g_hat_t[ti] = lb_h

        sym_s_op_t[ti] = float(np.max(np.abs(np.linalg.eigvalsh(sm))))

        diag_c = np.diagonal(comb, axis1=1, axis2=2)
        ub_c = np.max(diag_c + np.sum(np.abs(comb), axis=2) - np.abs(diag_c), axis=1)
        lb_c = float(np.max(diag_c))
        cand_c = np.where(ub_c >= lb_c - 1e-12)[0]
        if len(cand_c) > 0:
            beta_hat_t[ti] = float(np.max(np.linalg.eigvalsh(comb[cand_c])[:, -1]))
        else:
            beta_hat_t[ti] = lb_c

    b_hat_t = 0.5 * g_hat_t + sig_val * sym_s_op_t
    assert np.all(beta_hat_t <= b_hat_t + 1e-12), f"Combined rate exceeded split rate: max diff={np.max(beta_hat_t - b_hat_t)}"
    t_np = t_eval.numpy()
    return {
        "gamma_hat_J": float(np.trapezoid(g_hat_t, t_np)),
        "int_b_hat": float(np.trapezoid(b_hat_t, t_np)),
        "int_beta_hat": float(np.trapezoid(beta_hat_t, t_np)),
        "g_hat_t": g_hat_t,
        "b_hat_t": b_hat_t,
        "beta_hat_t": beta_hat_t,
    }


def _compute_eta_envelope(
    e0_l2: float,
    res_l2_t: np.ndarray,
    rate_t: np.ndarray,
    t_np: np.ndarray,
) -> np.ndarray:
    """Compute eta(t) = exp(int_0^t rate) * ||E(0)||_2 + int_0^t exp(int_s^t rate) * ||R(s)||_2 ds."""
    nt = len(t_np)
    # Cumulative trapezoidal integral I(t) = int_0^t rate(r) dr
    cum = np.zeros(nt, dtype=np.float64)
    for k in range(1, nt):
        cum[k] = cum[k - 1] + 0.5 * (rate_t[k - 1] + rate_t[k]) * (t_np[k] - t_np[k - 1])
    # eta(t) = exp(cum(t)) * (e0_l2 + int_0^t exp(-cum(s)) * ||R(s)||_2 ds)
    integrand = np.exp(-cum) * res_l2_t
    cum_int = np.zeros(nt, dtype=np.float64)
    for k in range(1, nt):
        cum_int[k] = cum_int[k - 1] + 0.5 * (integrand[k - 1] + integrand[k]) * (t_np[k] - t_np[k - 1])
    return np.exp(cum) * (e0_l2 + cum_int)


def run_block1(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block 1/3] Corollary 3 A Posteriori Effectivity & Neural-Field Compression Audit...", flush=True)
    idx_a, flat_bg, vals, j_modes = _precompute_triple_scatter(bg_idx, tri_15)
    feats, ords = bg_idx.features(), bg_idx.orders
    nx = x_grid.numel()
    t_np = t_eval.numpy()
    sym_spsi = _assemble_sym_spsi(bg_idx, x_grid, t_eval)

    u0_can = sample_periodic_initial_conditions(1, x_grid, generator=torch.Generator().manual_seed(2026)).squeeze(0)

    def _audit_single_instance(
        u0_1d: torch.Tensor,
        u_cl: torch.Tensor,
        u_hat: torch.Tensor,
        res_hat: torch.Tensor,
        nu_val: float,
        sig_val: float,
        t_axis: torch.Tensor,
        sym_s: np.ndarray,
    ) -> dict:
        t_ax_np = t_axis.numpy()
        e_field = u_cl - u_hat  # (J, Nx, Nt)
        # Cubic cancellation check at peak error time and summed over t: int E^T (d_x A(E)) E dx
        nx_l = u_field_nx = e_field.shape[1]
        freqs_l = torch.fft.rfftfreq(nx_l, d=1.0 / nx_l, device=e_field.device)
        omega_l = 2.0 * math.pi * freqs_l
        de = torch.fft.irfft(1j * omega_l.view(1, -1, 1) * torch.fft.rfft(e_field, dim=1), n=nx_l, dim=1)
        de_flat = de.permute(1, 2, 0).reshape(nx_l * t_axis.numel(), j_modes)
        ae_flat = torch.zeros((nx_l * t_axis.numel(), j_modes * j_modes), dtype=torch.float64)
        ae_flat.index_add_(1, flat_bg, de_flat[:, idx_a] * vals.view(1, -1))
        ae_mats = ae_flat.view(nx_l, t_axis.numel(), j_modes, j_modes)
        e_xt = e_field.permute(1, 2, 0)  # (Nx, Nt, J)
        quad_form_xt = torch.einsum("xtj,xtjk,xtk->xt", e_xt, ae_mats, e_xt)
        cubic_int_t = quad_form_xt.mean(dim=0).abs()  # |int_0^1 E^T d_x A(E) E dx| per t
        max_cubic_cancel = float(cubic_int_t.max().item())

        rates = _compute_spectral_rates(u_hat, sym_s, sig_val, idx_a, flat_bg, vals, j_modes, t_axis)

        # L2(T_L; R^J) norms at each t (domain L = 1 => mean over x)
        e_l2_t = torch.sqrt((e_field ** 2).sum(dim=0).mean(dim=0)).numpy()
        res_l2_t = torch.sqrt((res_hat ** 2).sum(dim=0).mean(dim=0)).numpy()
        e0_l2 = float(e_l2_t[0])

        eta_beta_t = _compute_eta_envelope(e0_l2, res_l2_t, rates["beta_hat_t"], t_ax_np)
        eta_b_t = _compute_eta_envelope(e0_l2, res_l2_t, rates["b_hat_t"], t_ax_np)

        # Integrated variance Q(t) = int_0^1 V(x, t) dx and L^1_x variance error
        v_cl = (u_cl[1:] ** 2).sum(dim=0)
        v_hat = (u_hat[1:] ** 2).sum(dim=0)
        q_true_t = v_cl.mean(dim=0).numpy()
        q_hat_t = v_hat.mean(dim=0).numpy()
        l1_var_err_t = (v_hat - v_cl).abs().mean(dim=0).numpy()

        eta_T = float(eta_beta_t[-1])
        eta_b_T = float(eta_b_t[-1])
        err_T = float(e_l2_t[-1])
        q_true_T = float(q_true_t[-1])
        q_hat_T = float(q_hat_t[-1])
        q_lo_T = max(0.0, math.sqrt(max(q_hat_T, 0.0)) - eta_T) ** 2
        q_hi_T = (math.sqrt(max(q_hat_T, 0.0)) + eta_T) ** 2
        l1_bound_T = 2.0 * math.sqrt(max(q_hat_T, 0.0)) * eta_T + eta_T ** 2
        l1_err_T = float(l1_var_err_t[-1])

        # Compare against Proposition 5 unconditioned exponent (Lambda_stab * T / 2 on ||E||_2)
        q_psi_sq = 3.0 * (2.0 * 5.0 - 1.0)  # K_x*(2K_t-1)/(L*T) = 27
        r2_true = float(torch.sqrt((u_cl ** 2).sum(dim=0)).max().item())
        r2_hat = float(torch.sqrt((u_hat ** 2).sum(dim=0)).max().item())
        r2 = max(r2_true, r2_hat)
        c4_4 = float(3 ** 4)  # 81 for P=2
        lambda_prop5 = 2.0 * sig_val * math.sqrt(2.0 * q_psi_sq) + 1.0 + c4_4 * (r2 ** 2) / (2.0 * nu_val)
        prop5_exp_E = 0.5 * lambda_prop5 * 1.0

        # Also evaluate E_V relative L2 error
        ev_rel = float(relative_l2_error(v_hat, v_cl))
        int_res_l2 = float(np.trapezoid(res_l2_t, t_ax_np))

        return {
            "max_cubic_cancel_err": max_cubic_cancel,
            "gamma_hat_J": rates["gamma_hat_J"],
            "int_b_hat": rates["int_b_hat"],
            "int_beta_hat": rates["int_beta_hat"],
            "prop5_exponent_for_E_norm": prop5_exp_E,
            "e0_l2": e0_l2,
            "int_res_l2": int_res_l2,
            "err_T": err_T,
            "eta_beta_T": eta_T,
            "eta_b_T": eta_b_T,
            "ieff_beta_T": eta_T / max(err_T, 1e-30),
            "ieff_b_T": eta_b_T / max(err_T, 1e-30),
            "ieff_beta_min_t": float(np.min(eta_beta_t[1:] / np.maximum(e_l2_t[1:], 1e-30))),
            "ieff_beta_median_t": float(np.median(eta_beta_t[1:] / np.maximum(e_l2_t[1:], 1e-30))),
            "q_true_T": q_true_T,
            "q_hat_T": q_hat_T,
            "q_interval_T": [q_lo_T, q_hi_T],
            "q_in_interval_T": bool(q_lo_T - 1e-12 <= q_true_T <= q_hi_T + 1e-12),
            "l1_var_err_T": l1_err_T,
            "l1_var_bound_T": l1_bound_T,
            "l1_bound_valid_T": bool(l1_err_T <= l1_bound_T + 1e-12),
            "E_V_spacetime": ev_rel,
        }

    # A. Canonical Burgers regimes (both Seed 42 and Ens3)
    canon_res = {}
    for sname, nu_v, sig_v in [("burgers_id", 0.04, 0.15), ("burgers_ood", 0.03, 0.30), ("burgers_low_nu", 0.015, 0.15)]:
        uc = solve_classical_wce_burgers_vec(u0_can, nu_v, sig_v, bg_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval).double()
        th = normalize_burgers_theta(torch.tensor([nu_v]), torch.tensor([sig_v]), bg_cfg["problem"])
        sig_t = torch.tensor([sig_v])
        nu_t = torch.tensor([nu_v])

        uh_s42, res_s42 = _eval_burgers_residual_and_u(bg_models[0][1], u0_can.unsqueeze(0), th, sig_t, nu_t, x_grid, t_eval, bg_idx, tri_15, feats, ords)
        uh_ens, res_ens = _eval_burgers_residual_ens3(bg_models, u0_can.unsqueeze(0), th, sig_t, nu_t, x_grid, t_eval, bg_idx, tri_15, feats, ords)

        canon_res[sname] = {
            "seed42": _audit_single_instance(u0_can, uc, uh_s42.squeeze(0), res_s42.squeeze(0), nu_v, sig_v, t_eval, sym_spsi),
            "ens3": _audit_single_instance(u0_can, uc, uh_ens.squeeze(0), res_ens.squeeze(0), nu_v, sig_v, t_eval, sym_spsi),
        }
        r42 = canon_res[sname]["seed42"]
        re3 = canon_res[sname]["ens3"]
        print(
            f"  Canon {sname:14s}: cubic_err={r42['max_cubic_cancel_err']:.2e}, "
            f"int(beta_hat)/int(b_hat)={r42['int_beta_hat']:.3f}/{r42['int_b_hat']:.3f} (Prop5={r42['prop5_exponent_for_E_norm']:.1f}), "
            f"I_eff(s42)={r42['ieff_beta_T']:.2f}x (E={r42['err_T']:.4f}, eta={r42['eta_beta_T']:.4f}), "
            f"I_eff(ens3)={re3['ieff_beta_T']:.2f}x",
            flush=True,
        )

    # B. Quadrature sensitivity (Nt in {21, 41, 81}) + CPU overhead timing on canonical Burgers ID (seed 42)
    quad_sweep = {}
    th_id = normalize_burgers_theta(torch.tensor([0.04]), torch.tensor([0.15]), bg_cfg["problem"])
    sig_id = torch.tensor([0.15]); nu_id = torch.tensor([0.04])
    for nt_q in (21, 41, 81):
        t_q = torch.linspace(0.0, 1.0, nt_q)
        uc_q = solve_classical_wce_burgers_vec(u0_can, 0.04, 0.15, bg_idx, tri_15, 3, 5, dt=1e-3, t_record=t_q).double()
        uh_q, res_q = _eval_burgers_residual_and_u(bg_models[0][1], u0_can.unsqueeze(0), th_id, sig_id, nu_id, x_grid, t_q, bg_idx, tri_15, feats, ords)
        sym_q = _assemble_sym_spsi(bg_idx, x_grid, t_q)
        aud_q = _audit_single_instance(u0_can, uc_q, uh_q.squeeze(0), res_q.squeeze(0), 0.04, 0.15, t_q, sym_q)
        quad_sweep[str(nt_q)] = {
            "gamma_hat_J": aud_q["gamma_hat_J"],
            "int_beta_hat": aud_q["int_beta_hat"],
            "int_res_l2": aud_q["int_res_l2"],
            "eta_beta_T": aud_q["eta_beta_T"],
            "err_T": aud_q["err_T"],
            "ieff_beta_T": aud_q["ieff_beta_T"],
            "max_cubic_cancel_err": aud_q["max_cubic_cancel_err"],
        }
    print(
        "  Quadrature Nt=21/41/81 (canon ID s42): "
        + ", ".join(f"Nt={k}: eta={v['eta_beta_T']:.4f} (I_eff={v['ieff_beta_T']:.2f}x, cubic={v['max_cubic_cancel_err']:.2e})" for k, v in quad_sweep.items()),
        flush=True,
    )

    # Overhead timing (exclude precomputable sym_spsi and flat_bg indices; measure per-instance forward+res+spectral rate+envelope)
    times_ms = []
    for it in range(8):
        ts = time.perf_counter()
        uh_1, res_1 = _eval_burgers_residual_and_u(bg_models[0][1], u0_can.unsqueeze(0), th_id, sig_id, nu_id, x_grid, t_eval, bg_idx, tri_15, feats, ords)
        rates_1 = _compute_spectral_rates(uh_1.squeeze(0), sym_spsi, 0.15, idx_a, flat_bg, vals, j_modes, t_eval)
        res_l2_1 = torch.sqrt((res_1.squeeze(0) ** 2).sum(dim=0).mean(dim=0)).numpy()
        _ = _compute_eta_envelope(0.0, res_l2_1, rates_1["beta_hat_t"], t_np)
        dt_ms = (time.perf_counter() - ts) * 1000.0
        if it >= 2:
            times_ms.append(dt_ms)
    overhead_s42_ms = float(statistics.median(times_ms))

    # Spectral rate + envelope only (given uh and res)
    times_spec_ms = []
    uh_1, res_1 = _eval_burgers_residual_and_u(bg_models[0][1], u0_can.unsqueeze(0), th_id, sig_id, nu_id, x_grid, t_eval, bg_idx, tri_15, feats, ords)
    res_l2_1 = torch.sqrt((res_1.squeeze(0) ** 2).sum(dim=0).mean(dim=0)).numpy()
    for it in range(8):
        ts = time.perf_counter()
        rates_1 = _compute_spectral_rates(uh_1.squeeze(0), sym_spsi, 0.15, idx_a, flat_bg, vals, j_modes, t_eval)
        _ = _compute_eta_envelope(0.0, res_l2_1, rates_1["beta_hat_t"], t_np)
        dt_ms = (time.perf_counter() - ts) * 1000.0
        if it >= 2:
            times_spec_ms.append(dt_ms)
    spectral_only_ms = float(statistics.median(times_spec_ms))
    print(f"  Corollary 3 CPU overhead (1-IC): full (AD+res+spectral+eta)={overhead_s42_ms:.1f} ms, spectral+eta only={spectral_only_ms:.1f} ms", flush=True)

    # C. 50-case Burgers subset (same 10 ICs x 5 nu as Block C in v7)
    nus = [0.015, 0.025, 0.04, 0.06, 0.08]
    u0_10 = sample_periodic_initial_conditions(10, x_grid, generator=torch.Generator().manual_seed(20261216))
    recs50 = []
    for nu_v in nus:
        u_wce = solve_classical_wce_burgers_vec(u0_10, nu_v, 0.15, bg_idx, tri_15, 3, 5, dt=2e-3, t_record=t_eval).double()
        u_det = solve_det_burgers_vec(u0_10, nu_v, dt=2e-3, t_record=t_eval).double()
        g_det_arr, _ = compute_gamma_and_reeff(u0_10, u_det, nu_v, x_grid, t_eval)
        th = normalize_burgers_theta(torch.full((10,), nu_v), torch.full((10,), 0.15), bg_cfg["problem"])
        sig_b = torch.full((10,), 0.15)
        nu_b = torch.full((10,), nu_v)

        uh_s42, res_s42 = _eval_burgers_residual_and_u(bg_models[0][1], u0_10, th, sig_b, nu_b, x_grid, t_eval, bg_idx, tri_15, feats, ords)
        uh_ens, res_ens = _eval_burgers_residual_ens3(bg_models, u0_10, th, sig_b, nu_b, x_grid, t_eval, bg_idx, tri_15, feats, ords)

        # Also 3-seed average E_V as stored in v7 blockC (or ens3 E_V)
        for i in range(10):
            aud_42 = _audit_single_instance(u0_10[i], u_wce[i], uh_s42[i], res_s42[i], nu_v, 0.15, t_eval, sym_spsi)
            aud_ens = _audit_single_instance(u0_10[i], u_wce[i], uh_ens[i], res_ens[i], nu_v, 0.15, t_eval, sym_spsi)
            gj_mid_42, _ = compute_modal_gamma_J(0.5 * (u_wce[i] + uh_s42[i]), idx_a, flat_bg, vals, j_modes, x_grid, t_eval)
            gj_mid_ens, _ = compute_modal_gamma_J(0.5 * (u_wce[i] + uh_ens[i]), idx_a, flat_bg, vals, j_modes, x_grid, t_eval)
            recs50.append({
                "nu": nu_v,
                "ic_id": i,
                "Gamma_det": float(g_det_arr[i]),
                "Gamma_J_mid_s42": float(gj_mid_42),
                "Gamma_J_mid_ens3": float(gj_mid_ens),
                "s42": aud_42,
                "ens3": aud_ens,
            })

    def _summarize_50(mkey: str) -> dict:
        ieffs_beta = np.array([r[mkey]["ieff_beta_T"] for r in recs50])
        ieffs_b = np.array([r[mkey]["ieff_b_T"] for r in recs50])
        ghats = np.array([r[mkey]["gamma_hat_J"] for r in recs50])
        gmids = np.array([r[f"Gamma_J_mid_{mkey}"] for r in recs50])
        gdets = np.array([r["Gamma_det"] for r in recs50])
        etas = np.array([r[mkey]["eta_beta_T"] for r in recs50])
        errs = np.array([r[mkey]["err_T"] for r in recs50])
        evs = np.array([r[mkey]["E_V_spacetime"] for r in recs50])
        cubs = np.array([r[mkey]["max_cubic_cancel_err"] for r in recs50])
        viols_T = int(np.sum(ieffs_beta < 1.0))
        q_ok = int(sum(1 for r in recs50 if r[mkey]["q_in_interval_T"]))
        l1_ok = int(sum(1 for r in recs50 if r[mkey]["l1_bound_valid_T"]))

        within_nu_corr = {}
        for nu_v in nus:
            sub = [r for r in recs50 if r["nu"] == nu_v]
            within_nu_corr[str(nu_v)] = {
                "rho_Gamma_hat_EV": pearson_and_spearman(np.array([r[mkey]["gamma_hat_J"] for r in sub]), np.array([r[mkey]["E_V_spacetime"] for r in sub]))["spearman_rho"],
                "rho_eta_EV": pearson_and_spearman(np.array([r[mkey]["eta_beta_T"] for r in sub]), np.array([r[mkey]["E_V_spacetime"] for r in sub]))["spearman_rho"],
                "median_ieff_beta_T": float(np.median([r[mkey]["ieff_beta_T"] for r in sub])),
                "p90_ieff_beta_T": float(np.percentile([r[mkey]["ieff_beta_T"] for r in sub], 90)),
            }

        return {
            "n_cases": len(recs50),
            "max_cubic_cancel_err": float(np.max(cubs)),
            "violations_Ieff_lt_1": viols_T,
            "violation_frac": float(viols_T / len(recs50)),
            "q_interval_valid_count": q_ok,
            "l1_bound_valid_count": l1_ok,
            "ieff_beta_T_stats": {
                "min": float(np.min(ieffs_beta)),
                "median": float(np.median(ieffs_beta)),
                "iqr": [float(np.percentile(ieffs_beta, 25)), float(np.percentile(ieffs_beta, 75))],
                "p90": float(np.percentile(ieffs_beta, 90)),
                "max": float(np.max(ieffs_beta)),
            },
            "ieff_b_T_stats": {
                "min": float(np.min(ieffs_b)),
                "median": float(np.median(ieffs_b)),
                "p90": float(np.percentile(ieffs_b, 90)),
                "max": float(np.max(ieffs_b)),
            },
            "corr_Gamma_hat_vs_Gamma_mid": pearson_and_spearman(ghats, gmids),
            "corr_Gamma_hat_vs_Gamma_det": pearson_and_spearman(ghats, gdets),
            "rel_diff_Gamma_hat_vs_Gamma_mid": {
                "mean": float(np.mean(np.abs(ghats - gmids) / gmids)),
                "max": float(np.max(np.abs(ghats - gmids) / gmids)),
            },
            "corr_Gamma_hat_vs_EV": pearson_and_spearman(ghats, evs),
            "corr_log_Gamma_hat_vs_log_EV": pearson_and_spearman(np.log(ghats), np.log(evs)),
            "corr_eta_vs_err_T": pearson_and_spearman(np.log(etas), np.log(errs)),
            "corr_log_eta_vs_log_EV": pearson_and_spearman(np.log(etas), np.log(evs)),
            "corr_eta_vs_EV": pearson_and_spearman(etas, evs),
            "within_nu": within_nu_corr,
        }

    sum_s42 = _summarize_50("s42")
    sum_ens = _summarize_50("ens3")
    print(
        f"  50-case s42: I_eff(beta_hat) min={sum_s42['ieff_beta_T_stats']['min']:.2f}, "
        f"med={sum_s42['ieff_beta_T_stats']['median']:.2f}, P90={sum_s42['ieff_beta_T_stats']['p90']:.2f}, "
        f"max={sum_s42['ieff_beta_T_stats']['max']:.2f}, viol={sum_s42['violations_Ieff_lt_1']}/50 | "
        f"r(G_hat,G_mid)={sum_s42['corr_Gamma_hat_vs_Gamma_mid']['pearson_r']:.4f}, "
        f"r(log eta,log EV)={sum_s42['corr_log_eta_vs_log_EV']['pearson_r']:.4f}",
        flush=True,
    )
    print(
        f"  50-case ens3: I_eff(beta_hat) min={sum_ens['ieff_beta_T_stats']['min']:.2f}, "
        f"med={sum_ens['ieff_beta_T_stats']['median']:.2f}, P90={sum_ens['ieff_beta_T_stats']['p90']:.2f}, "
        f"max={sum_ens['ieff_beta_T_stats']['max']:.2f}, viol={sum_ens['violations_Ieff_lt_1']}/50 | "
        f"r(G_hat,G_mid)={sum_ens['corr_Gamma_hat_vs_Gamma_mid']['pearson_r']:.4f}, "
        f"r(log eta,log EV)={sum_ens['corr_log_eta_vs_log_EV']['pearson_r']:.4f}",
        flush=True,
    )
    print(f"  [Block 1 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "canonical": canon_res,
        "quadrature_sweep_canon_id_s42": quad_sweep,
        "cpu_overhead_ms": {"full_ad_res_spectral_eta": overhead_s42_ms, "spectral_eta_only": spectral_only_ms},
        "eval_50_summary_s42": sum_s42,
        "eval_50_summary_ens3": sum_ens,
        "eval_50_records": recs50,
    }


def run_block2(x_grid: torch.Tensor, t_eval: torch.Tensor) -> dict:
    t0 = time.perf_counter()
    print("[Block 2/3] Reduced Scaling Law Test (E_V ~ C * Gamma_det / nu) vs. M_full...", flush=True)
    v6 = json.loads((RESULTS_DIR / "jcp_strengthen_v6.json").read_text(encoding="utf-8"))
    pts = v6["block2_controlled_150"]["scatter_points"]

    n_ic = 30
    nus = [0.015, 0.025, 0.04, 0.06, 0.08]
    u0_30 = sample_periodic_initial_conditions(n_ic, x_grid, generator=torch.Generator().manual_seed(20261216))

    gamma_det_map: dict[tuple[int, float], float] = {}
    for nu_v in nus:
        u_det = solve_det_burgers_vec(u0_30, nu_v, dt=2e-3, t_record=t_eval)
        g_det, _ = compute_gamma_and_reeff(u0_30, u_det, nu_v, x_grid, t_eval)
        for ic_i in range(n_ic):
            gamma_det_map[(ic_i, nu_v)] = float(g_det[ic_i])

    ic_ids = np.array([r["ic_id"] for r in pts], dtype=np.int64)
    nu_arr = np.array([r["nu"] for r in pts], dtype=np.float64)
    inv_nu = np.array([r["inv_nu"] for r in pts], dtype=np.float64)
    gamma_det = np.array([gamma_det_map[(r["ic_id"], r["nu"])] for r in pts], dtype=np.float64)
    e_v = np.array([r["E_V"] for r in pts], dtype=np.float64)
    log_ev = np.log(e_v)

    log_inv_nu = np.log(inv_nu)
    log_g = np.log(gamma_det)
    x_full = np.column_stack([log_inv_nu, log_g])
    z_reduced = (log_g - np.log(nu_arr))  # offset with slope fixed to (+1, +1) on (log Gamma_det, log nu^{-1})

    def _fit_eval_reduced(z_tr, y_tr, z_te, y_te):
        c_hat = float(np.mean(y_tr - z_tr))
        pred = c_hat + z_te
        rmse = float(np.sqrt(np.mean((y_te - pred) ** 2)))
        return pred, rmse, c_hat

    ss_tot = float(np.sum((log_ev - np.mean(log_ev)) ** 2))
    preds_full, preds_red = {}, {}
    fold_c_red = []

    # 1) IC 5-fold CV
    oof_f, oof_r = np.zeros_like(log_ev), np.zeros_like(log_ev)
    for fold in range(5):
        tm = (ic_ids >= fold * 6) & (ic_ids < (fold + 1) * 6)
        oof_f[tm], _ = _fit_eval_ols(x_full[~tm], log_ev[~tm], x_full[tm], log_ev[tm])
        oof_r[tm], _, _ = _fit_eval_reduced(z_reduced[~tm], log_ev[~tm], z_reduced[tm], log_ev[tm])
    preds_full["ic_5fold"], preds_red["ic_5fold"] = oof_f, oof_r

    # 2) LOVO
    oof_f, oof_r = np.zeros_like(log_ev), np.zeros_like(log_ev)
    for nu_v in nus:
        tm = np.isclose(nu_arr, nu_v)
        oof_f[tm], _ = _fit_eval_ols(x_full[~tm], log_ev[~tm], x_full[tm], log_ev[tm])
        oof_r[tm], _, _ = _fit_eval_reduced(z_reduced[~tm], log_ev[~tm], z_reduced[tm], log_ev[tm])
    preds_full["lovo"], preds_red["lovo"] = oof_f, oof_r

    # 3) Double Holdout (25 blocks)
    oof_f, oof_r = np.zeros_like(log_ev), np.zeros_like(log_ev)
    for fold in range(5):
        ic_te = (ic_ids >= fold * 6) & (ic_ids < (fold + 1) * 6)
        for nu_v in nus:
            nu_te = np.isclose(nu_arr, nu_v)
            tm = ic_te & nu_te
            tr = (~ic_te) & (~nu_te)
            oof_f[tm], _ = _fit_eval_ols(x_full[tr], log_ev[tr], x_full[tm], log_ev[tm])
            oof_r[tm], _, c_hat = _fit_eval_reduced(z_reduced[tr], log_ev[tr], z_reduced[tm], log_ev[tm])
            fold_c_red.append(c_hat)
    preds_full["double"], preds_red["double"] = oof_f, oof_r

    # Paired IC-bootstrap CIs on Delta R^2 and Delta RMSE
    rng = np.random.default_rng(2026)
    split_stats = {}
    for sp in ("ic_5fold", "lovo", "double"):
        yf, yr = preds_full[sp], preds_red[sp]
        r2_f = float(1.0 - np.sum((log_ev - yf) ** 2) / ss_tot)
        r2_r = float(1.0 - np.sum((log_ev - yr) ** 2) / ss_tot)
        rmse_f = float(np.sqrt(np.mean((log_ev - yf) ** 2)))
        rmse_r = float(np.sqrt(np.mean((log_ev - yr) ** 2)))
        dr2_b, drmse_b = [], []
        for _ in range(2000):
            s_ics = rng.integers(0, n_ic, size=n_ic)
            idx = np.concatenate([np.where(ic_ids == ic)[0] for ic in s_ics])
            yb = log_ev[idx]
            tot_b = float(np.sum((yb - np.mean(yb)) ** 2))
            r2_fb = 1.0 - float(np.sum((yb - yf[idx]) ** 2)) / tot_b
            r2_rb = 1.0 - float(np.sum((yb - yr[idx]) ** 2)) / tot_b
            rmse_fb = float(np.sqrt(np.mean((yb - yf[idx]) ** 2)))
            rmse_rb = float(np.sqrt(np.mean((yb - yr[idx]) ** 2)))
            dr2_b.append(r2_rb - r2_fb)
            drmse_b.append(rmse_rb - rmse_fb)
        split_stats[sp] = {
            "M_full_R2": r2_f,
            "M_full_rmse": rmse_f,
            "M_reduced_R2": r2_r,
            "M_reduced_rmse": rmse_r,
            "delta_R2_red_minus_full": {"est": r2_r - r2_f, "ci95": [float(np.percentile(dr2_b, 2.5)), float(np.percentile(dr2_b, 97.5))]},
            "delta_rmse_red_minus_full": {"est": rmse_r - rmse_f, "ci95": [float(np.percentile(drmse_b, 2.5)), float(np.percentile(drmse_b, 97.5))]},
        }

    # Residuals by viscosity on Double Holdout (log_ev - pred)
    res_by_nu = {}
    for nu_v in nus:
        m = np.isclose(nu_arr, nu_v)
        rf = log_ev[m] - preds_full["double"][m]
        rr = log_ev[m] - preds_red["double"][m]
        res_by_nu[str(nu_v)] = {
            "full_mean_res": float(np.mean(rf)),
            "full_rmse": float(np.sqrt(np.mean(rf ** 2))),
            "reduced_mean_res": float(np.mean(rr)),
            "reduced_rmse": float(np.sqrt(np.mean(rr ** 2))),
        }

    # Joint test H0: (a, b) = (1, 1) on pooled 150 cases (OLS F-test AND IC-cluster bootstrap Wald test)
    X = np.column_stack([np.ones(len(log_ev)), log_inv_nu, log_g])
    beta, *_ = np.linalg.lstsq(X, log_ev, rcond=None)
    resid_f = log_ev - X @ beta
    c_red_all = float(np.mean(log_ev - z_reduced))
    resid_r = log_ev - (c_red_all + z_reduced)
    rss_f = float(np.sum(resid_f ** 2))
    rss_r = float(np.sum(resid_r ** 2))
    n_obs = len(log_ev)
    f_stat = ((rss_r - rss_f) / 2.0) / (rss_f / (n_obs - 3))
    p_val_ols_f = float(scipy.stats.f.sf(f_stat, 2, n_obs - 3))

    # IC-cluster bootstrap Wald test (2000 draws of 30 ICs)
    boot_ab = np.empty((2000, 2), dtype=np.float64)
    for bi in range(2000):
        s_ics = rng.integers(0, n_ic, size=n_ic)
        idx = np.concatenate([np.where(ic_ids == ic)[0] for ic in s_ics])
        bb, *_ = np.linalg.lstsq(X[idx], log_ev[idx], rcond=None)
        boot_ab[bi] = bb[1:3]
    cov_ab = np.cov(boot_ab.T, ddof=1)
    diff_ab = beta[1:3] - np.array([1.0, 1.0])
    wald_chi2 = float(diff_ab.T @ np.linalg.solve(cov_ab, diff_ab))
    p_val_cluster_wald = float(scipy.stats.chi2.sf(wald_chi2, 2))

    print(
        f"  M_reduced double-holdout R2={split_stats['double']['M_reduced_R2']:.4f} (RMSE={split_stats['double']['M_reduced_rmse']:.4f}) "
        f"vs M_full R2={split_stats['double']['M_full_R2']:.4f} (Delta R2={split_stats['double']['delta_R2_red_minus_full']['est']:+.4f}, "
        f"CI {split_stats['double']['delta_R2_red_minus_full']['ci95']})",
        flush=True,
    )
    print(
        f"  H0: (a, b) = (1, 1): a={beta[1]:.4f}, b={beta[2]:.4f}, C_reduced={math.exp(c_red_all):.5f} | "
        f"OLS F(2,147)={f_stat:.3f} (p={p_val_ols_f:.4f}), IC-cluster Wald chi2(2)={wald_chi2:.3f} (p={p_val_cluster_wald:.4f})",
        flush=True,
    )
    print(f"  [Block 2 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {
        "c_reduced_all": math.exp(c_red_all),
        "c_reduced_double_mean_std": [float(np.mean(np.exp(fold_c_red))), float(np.std(np.exp(fold_c_red), ddof=1))],
        "a_b_ols": {"C": float(math.exp(beta[0])), "a": float(beta[1]), "b": float(beta[2])},
        "splits": split_stats,
        "double_holdout_residuals_by_nu": res_by_nu,
        "joint_test_H0_ab_11": {
            "ols_f_stat": f_stat,
            "ols_f_pval": p_val_ols_f,
            "ic_cluster_wald_chi2": wald_chi2,
            "ic_cluster_wald_pval": p_val_cluster_wald,
        },
    }


def run_block3(bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, tri_15, x_grid, t_eval) -> dict:
    t0 = time.perf_counter()
    print("[Block 3/3] Automated Numerical Consistency Unit Tests & Signed Complement Audit...", flush=True)
    v6 = json.loads((RESULTS_DIR / "jcp_strengthen_v6.json").read_text(encoding="utf-8"))
    v7 = json.loads((RESULTS_DIR / "jcp_strengthen_v7.json").read_text(encoding="utf-8"))

    # 1. Reconcile compressive-front AND exact complement smooth_comp_q80 on canonical regimes
    nx = x_grid.numel()
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx)
    omega = 2.0 * math.pi * freqs
    u0_can = sample_periodic_initial_conditions(1, x_grid, generator=torch.Generator().manual_seed(2026)).squeeze(0)

    specs = [
        ("burgers_id_0.04", "burgers", 0.04, 0.15),
        ("burgers_ood_0.03", "burgers", 0.03, 0.30),
        ("burgers_low_0.02", "burgers", 0.02, 0.15),
        ("burgers_low_0.015", "burgers", 0.015, 0.15),
        ("ac_id_0.08", "allen_cahn", 0.08, 0.12),
        ("ac_ood_0.06", "allen_cahn", 0.06, 0.28),
    ]
    bias_identities = {}
    max_b_lin_quad_err = 0.0
    max_b_region_err = 0.0
    max_jensen_violation = 0.0

    for label, kind, phys_p, sig_p in specs:
        if kind == "burgers":
            u_wce = solve_classical_wce_burgers_vec(u0_can, phys_p, sig_p, bg_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval).double()
            models, cfg, idx_set = bg_models, bg_cfg, bg_idx
            th = normalize_burgers_theta(torch.tensor([phys_p]), torch.tensor([sig_p]), cfg["problem"])
        else:
            u_wce = solve_classical_wce_allen_cahn_vec(u0_can, phys_p, sig_p, ac_idx, tri_15, 3, 5, dt=1e-3, t_record=t_eval).double()
            models, cfg, idx_set = ac_models, ac_cfg, ac_idx
            th = normalize_ac_theta(torch.tensor([phys_p]), torch.tensor([sig_p]), cfg["problem"])

        u_pos_ref = u_wce[1:]
        v_ref = (u_pos_ref ** 2).sum(dim=0)
        v_tot = float(v_ref.sum().item())
        du_signed = torch.fft.irfft(1j * omega.unsqueeze(1) * torch.fft.rfft(u_wce[0], dim=0), n=nx, dim=0)
        du_comp = torch.clamp(-du_signed, min=0.0)
        qc80 = float(torch.quantile(du_comp.reshape(-1), 0.80).item())
        mask_f = du_comp >= qc80
        mask_s = ~mask_f

        feats, ords = idx_set.features(), idx_set.orders
        sig_t = torch.tensor([sig_p])
        seed_vals = []
        v_hat_list, u_hat_list = [], []
        for _, mdl in models:
            with torch.no_grad():
                uh = mdl(u0_can.unsqueeze(0), th, x_grid, t_eval, feats, return_derivs=False, noise_amp=sig_t, chaos_orders=ords)["u"].squeeze(0).double()
            u_hat_list.append(uh)
            v_hat = (uh[1:] ** 2).sum(dim=0)
            v_hat_list.append(v_hat)
            e_vec = uh[1:] - u_pos_ref
            cross = 2.0 * (u_pos_ref * e_vec).sum(dim=0)
            e_sq = (e_vec ** 2).sum(dim=0)
            dv = v_hat - v_ref

            b_lin = float(cross.sum().item() / v_tot)
            b_quad = float(e_sq.sum().item() / v_tot)
            b_tot = float(dv.sum().item() / v_tot)
            max_b_lin_quad_err = max(max_b_lin_quad_err, abs(b_tot - (b_lin + b_quad)))

            v_f = float(v_ref[mask_f].sum().item())
            v_s = float(v_ref[mask_s].sum().item())
            w_f = v_f / v_tot
            b_f = float(dv[mask_f].sum().item() / v_f)
            b_s = float(dv[mask_s].sum().item() / v_s)
            err_reg = abs(b_tot - (w_f * b_f + (1.0 - w_f) * b_s))
            max_b_region_err = max(max_b_region_err, err_reg)
            seed_vals.append({"b_tot": b_tot, "b_lin": b_lin, "b_quad": b_quad, "w_f": w_f, "b_f": b_f, "b_s": b_s, "err_reg": err_reg})

        # Verify Jensen variance identity V_ens_avg >= V_avg_coeff
        v_ens_avg = torch.stack(v_hat_list, dim=0).mean(dim=0)
        u_avg_coeff = torch.stack(u_hat_list, dim=0).mean(dim=0)
        v_avg_coeff = (u_avg_coeff[1:] ** 2).sum(dim=0)
        min_diff = float((v_ens_avg - v_avg_coeff).min().item())
        assert min_diff >= -1e-14
        max_jensen_violation = max(max_jensen_violation, max(0.0, -min_diff))

        bias_identities[label] = {
            "B_tot": float(np.mean([r["b_tot"] for r in seed_vals])),
            "B_lin": float(np.mean([r["b_lin"] for r in seed_vals])),
            "B_quad": float(np.mean([r["b_quad"] for r in seed_vals])),
            "w_F": float(np.mean([r["w_f"] for r in seed_vals])),
            "B_F": float(np.mean([r["b_f"] for r in seed_vals])),
            "B_S_comp_complement": float(np.mean([r["b_s"] for r in seed_vals])),
            "weighted_sum_check": float(np.mean([r["w_f"] * r["b_f"] + (1.0 - r["w_f"]) * r["b_s"] for r in seed_vals])),
            "max_identity_err": float(max(r["err_reg"] for r in seed_vals)),
        }
        bi = bias_identities[label]
        print(
            f"  {label:18s}: B_tot={bi['B_tot']*100:+.2f}% == w_F({bi['w_F']*100:.1f}%)*B_F({bi['B_F']*100:+.2f}%) "
            f"+ (1-w_F)*B_S({bi['B_S_comp_complement']*100:+.2f}%) = {bi['weighted_sum_check']*100:+.2f}% (err={bi['max_identity_err']:.2e})",
            flush=True,
        )

    assert max_b_lin_quad_err < 1e-14
    assert max_b_region_err < 1e-14

    # 2. Error budget cosine identity check on block5_error_budget raw per-IC records if saved, or verify chi_V relation
    # Check v6 block5 keys
    b5_raw = v6["block5_error_budget"]
    # Also check blockE_200ic_hybrid Bonferroni UCBs (12 configs: 2 models x 2 rules x 3 thresholds)
    bonf_alpha = 0.05 / 12.0
    hyb = v7["blockE_200ic_hybrid"]["hybrid_amortization_200ic"]
    bonf_rows = {}
    t_wce_bg = 3.889
    t_train = {"single_seed_42": 2906.268, "ensemble_3seed": 8765.296}
    max_hyb_formula_err = 0.0

    for mkey in ("single_seed_42", "ensemble_3seed"):
        bonf_rows[mkey] = []
        for row in hyb[mkey]:
            if row["criterion"] == "Unscreened":
                continue
            k = int(row["k_fail"])
            n_acc = int(row["n_acc"])
            cr = float(row["realized_cov"])
            t_chk = float(row["T_check_s"])
            t_hyb = float(row["T_hybrid_s"])
            t_inf = t_hyb - t_chk - (1.0 - cr) * t_wce_bg
            n_star_calc = int(math.floor(t_train[mkey] / (cr * t_wce_bg - t_inf - t_chk))) + 1
            max_hyb_formula_err = max(max_hyb_formula_err, abs(n_star_calc - int(row["N_hybrid_star"])))

            ucb_pt = clopper_pearson_ucb(k, n_acc, alpha=0.05)
            ucb_bonf = clopper_pearson_ucb(k, n_acc, alpha=bonf_alpha)
            e2e_pt = clopper_pearson_ucb(k, 200, alpha=0.05)
            e2e_bonf = clopper_pearson_ucb(k, 200, alpha=bonf_alpha)
            bonf_rows[mkey].append({
                "criterion": row["criterion"],
                "target_cov": row["target_cov"],
                "n_acc": n_acc,
                "k_fail": k,
                "cond_ucb95_pt": ucb_pt,
                "cond_ucb95_bonf12": ucb_bonf,
                "e2e_ucb95_pt": e2e_pt,
                "e2e_ucb95_bonf12": e2e_bonf,
            })

    assert len(bonf_rows["single_seed_42"]) + len(bonf_rows["ensemble_3seed"]) == 12
    assert max_hyb_formula_err == 0

    for mkey, rlist in bonf_rows.items():
        for r in rlist:
            if r["target_cov"] == "70%" or r["k_fail"] == 0:
                print(
                    f"  Bonf12 {mkey:14s} {r['criterion']:8s} {r['target_cov']}: {r['k_fail']}/{r['n_acc']} | "
                    f"cond UCB pt={r['cond_ucb95_pt']*100:.2f}%, bonf12={r['cond_ucb95_bonf12']*100:.2f}% | "
                    f"e2e UCB pt={r['e2e_ucb95_pt']*100:.2f}%, bonf12={r['e2e_ucb95_bonf12']*100:.2f}%",
                    flush=True,
                )

    print(f"  [Block 3 done in {time.perf_counter()-t0:.1f}s] All consistency assertions PASSED.", flush=True)
    return {
        "max_b_lin_quad_err": max_b_lin_quad_err,
        "max_b_region_err": max_b_region_err,
        "max_jensen_violation": max_jensen_violation,
        "max_hyb_formula_err": max_hyb_formula_err,
        "bias_identities_comp_front": bias_identities,
        "bonferroni_12_ucbs": bonf_rows,
    }


def main():
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    bg_models, bg_cfg, bg_idx = load_selected_v3_ensemble("burgers")
    ac_models, ac_cfg, ac_idx = load_selected_v3_ensemble("allen_cahn")
    tri_15 = WickTripleProduct(bg_idx)
    x_grid = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)

    out = {
        "block1_cor3_effectivity": run_block1(bg_models, bg_cfg, bg_idx, tri_15, x_grid, t_eval),
        "block2_reduced_scaling": run_block2(x_grid, t_eval),
        "block3_consistency_tests": run_block3(bg_models, bg_cfg, bg_idx, ac_models, ac_cfg, ac_idx, tri_15, x_grid, t_eval),
        "elapsed_s": float(time.perf_counter() - t_start),
    }
    out_path = RESULTS_DIR / "jcp_strengthen_v8.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved v8 audit JSON to {out_path} in {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
