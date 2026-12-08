"""Comprehensive peer-review evaluation suite (zero retraining, reproducible fixed seeds).

Produces four structured JSON artifacts under results/revision/:
1. table3_classical_floor_and_modal.json  (Major Concern 3 & Minor #2)
2. broad_operator_generalization.json     (Major Concern 2)
3. wce_multiaxis_truncation_and_mc_convergence.json (Major Concerns 1 & 8)
4. diagnostics_gram_val_baselines_hardware.json     (Major Concerns 4, 6, 7, 8 & Minor #6, #8, #9)
"""

from __future__ import annotations

import json
import math
import statistics
import time
import winreg
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr

from experiments.revision_utils import (
    load_selected_v3_ensemble,
    normalize_ac_theta,
    normalize_advdiff_theta,
    normalize_burgers_theta,
    sample_high_freq_ics,
    sample_localized_pulse_ics,
    solve_classical_wce_advdiff_vec,
    solve_classical_wce_allen_cahn_vec,
    solve_classical_wce_burgers_vec,
)
from experiments.run_10baselines_suite import _sample_ic_pair
from experiments.run_kaggle_v3_suite import _val_metrics_from_residual, build_v3_model
from src.models import PIWCEDeepONet
from src.models.baselines import (
    FNO1dSpaceTime,
    GPCDeeponet,
    MeanFieldPIDeepONet,
    SDEONet,
    VanillaMomentDeepONet,
)
from src.models.vanilla_kl_deeponet import VanillaKLPIDeepONet
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_exact_wce_advection_diffusion,
    solve_mc_advection_diffusion,
    solve_mc_allen_cahn_1d,
    solve_mc_burgers_1d,
)
from src.training import (
    compute_advection_diffusion_wce_loss,
    compute_allen_cahn_wce_loss,
    compute_burgers_wce_loss,
    mean_wasserstein_1,
    reconstruct_wce_samples,
    relative_l2_error,
)
from src.utils import load_config, set_seed
from src.wce import MultiIndexSet, WickTripleProduct


def _agg(vals: Sequence[float]) -> Dict[str, object]:
    arr = [float(v) for v in vals]
    return {
        "mean": float(statistics.mean(arr)),
        "std": float(statistics.stdev(arr)) if len(arr) > 1 else 0.0,
        "seeds": arr,
    }


def _batch_rel_l2_per_ic(pred: torch.Tensor, ref: torch.Tensor) -> List[float]:
    """Compute relative L2 error per IC over dimensions (1..)."""
    diff = torch.linalg.norm((pred - ref).reshape(pred.shape[0], -1), dim=-1)
    norm = torch.linalg.norm(ref.reshape(ref.shape[0], -1), dim=-1).clamp_min(1e-12)
    return (diff / norm).detach().cpu().tolist()


def _mc_bootstrap_stats(
    samples_final: np.ndarray, n_boot: int = 200, seed: int = 123
) -> Dict[str, float]:
    """Compute bootstrap relative standard errors of terminal mean and variance across MC paths."""
    rng = np.random.default_rng(seed)
    n_mc = samples_final.shape[0]
    m0 = np.mean(samples_final, axis=0)
    v0 = np.var(samples_final, axis=0, ddof=0)
    m_errs, v_errs = [], []
    norm_m0 = max(float(np.linalg.norm(m0)), 1e-12)
    norm_v0 = max(float(np.linalg.norm(v0)), 1e-12)
    for _ in range(n_boot):
        idx = rng.integers(0, n_mc, size=n_mc)
        sb = samples_final[idx]
        mb = np.mean(sb, axis=0)
        vb = np.var(sb, axis=0, ddof=0)
        m_errs.append(float(np.linalg.norm(mb - m0) / norm_m0))
        v_errs.append(float(np.linalg.norm(vb - v0) / norm_v0))
    return {
        "mean_T_rel_se": float(np.mean(m_errs)),
        "mean_T_ci95_rel": float(np.percentile(m_errs, 95)),
        "var_T_rel_se": float(np.mean(v_errs)),
        "var_T_ci95_rel": float(np.percentile(v_errs, 95)),
    }


# ==============================================================================
# PART 1: Table 3 Classical-WCE Floor & Modal Breakdown (Major Concern 3 & Minor #2)
# ==============================================================================
def run_part1_classical_floor_and_modal(out_dir: Path) -> Dict:
    print("\n=== [Part 1] Classical WCE Floor & Modal Breakdown ===", flush=True)
    device = torch.device("cpu")
    x = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    u0_test = sample_periodic_initial_conditions(1, x, generator=torch.Generator().manual_seed(2026))
    u0_fig4 = sample_periodic_initial_conditions(1, x, generator=torch.Generator().manual_seed(15))

    result: Dict[str, object] = {}

    # 1. Advection-Diffusion: Exact Modal vs 3k-MC vs 20k-MC
    ad_models, ad_cfg, ad_idx = load_selected_v3_ensemble("advdiff", device=device)
    ad_feats = ad_idx.features()
    ad_prob = ad_cfg["problem"]
    ad_res: Dict[str, object] = {}
    for reg_name, v_v, nu_v, sig_v in [("Test0", 0.6, 0.05, 0.20), ("Test1", 0.9, 0.03, 0.28)]:
        th = normalize_advdiff_theta(torch.tensor([v_v]), torch.tensor([nu_v]), torch.tensor([sig_v]), ad_prob)
        sig_t = torch.tensor([sig_v])
        u_ex = solve_exact_wce_advection_diffusion(
            u0_test, t_eval, torch.tensor([v_v]), torch.tensor([nu_v]), sig_t, ad_idx
        ).squeeze(0)
        m_ex, v_ex = compute_wce_statistics(u_ex)
        s_ex = reconstruct_wce_samples(u_ex[:, :, -1], ad_idx, num_samples=10000, seed=777)

        mc3k = solve_mc_advection_diffusion(u0_test.squeeze(0), t_eval, v_v, nu_v, sig_v, num_samples=3000, dt=1e-3, seed=999)
        mc20k = solve_mc_advection_diffusion(u0_test.squeeze(0), t_eval, v_v, nu_v, sig_v, num_samples=20000, dt=5e-4, seed=999)

        seed_metrics = []
        for s, mdl in ad_models:
            with torch.no_grad():
                u_p = mdl(
                    u0_test, th, x, t_eval, ad_feats, return_derivs=False, noise_amp=sig_t, chaos_orders=ad_idx.orders
                )["u"].squeeze(0)
            mp, vp = compute_wce_statistics(u_p)
            sp = reconstruct_wce_samples(u_p[:, :, -1], ad_idx, num_samples=3000, seed=100 + s)
            ord_t = ad_idx.orders
            seed_metrics.append({
                "seed": s,
                "vs_exact_mean": relative_l2_error(mp, m_ex),
                "vs_exact_var": relative_l2_error(vp, v_ex),
                "vs_exact_mean_T": relative_l2_error(mp[:, -1], m_ex[:, -1]),
                "vs_exact_var_T": relative_l2_error(vp[:, -1], v_ex[:, -1]),
                "vs_exact_p0": relative_l2_error(u_p[ord_t == 0], u_ex[ord_t == 0]),
                "vs_exact_p1": relative_l2_error(u_p[ord_t == 1], u_ex[ord_t == 1]),
                "vs_exact_p2": relative_l2_error(u_p[ord_t == 2], u_ex[ord_t == 2]),
                "vs_mc3k_mean": relative_l2_error(mp, mc3k["mean"]),
                "vs_mc3k_var": relative_l2_error(vp, mc3k["var"]),
                "vs_mc3k_w1": mean_wasserstein_1(sp, mc3k["samples_final"]),
                "vs_mc20k_mean": relative_l2_error(mp, mc20k["mean"]),
                "vs_mc20k_var": relative_l2_error(vp, mc20k["var"]),
                "vs_mc20k_w1": mean_wasserstein_1(sp, mc20k["samples_final"]),
            })
        ad_res[reg_name] = {
            "exact_vs_mc3k": {
                "mean": relative_l2_error(m_ex, mc3k["mean"]),
                "var": relative_l2_error(v_ex, mc3k["var"]),
                "w1": mean_wasserstein_1(s_ex, mc3k["samples_final"]),
            },
            "exact_vs_mc20k": {
                "mean": relative_l2_error(m_ex, mc20k["mean"]),
                "var": relative_l2_error(v_ex, mc20k["var"]),
                "w1": mean_wasserstein_1(s_ex, mc20k["samples_final"]),
            },
            "v3_agg": {k: _agg([r[k] for r in seed_metrics]) for k in seed_metrics[0] if k != "seed"},
        }
    # Fig 4 (seed 15, s42)
    th_f4 = normalize_advdiff_theta(torch.tensor([0.6]), torch.tensor([0.05]), torch.tensor([0.20]), ad_prob)
    with torch.no_grad():
        u_p_f4 = ad_models[0][1](u0_fig4, th_f4, x, t_eval, ad_feats, return_derivs=False, noise_amp=torch.tensor([0.20]), chaos_orders=ad_idx.orders)["u"].squeeze(0)
    u_ex_f4 = solve_exact_wce_advection_diffusion(u0_fig4, t_eval, torch.tensor([0.6]), torch.tensor([0.05]), torch.tensor([0.20]), ad_idx).squeeze(0)
    mp_f4, vp_f4 = compute_wce_statistics(u_p_f4)
    me_f4, ve_f4 = compute_wce_statistics(u_ex_f4)
    ad_res["fig4_seed15_s42_vs_exact"] = {
        "mean": relative_l2_error(mp_f4, me_f4),
        "var": relative_l2_error(vp_f4, ve_f4),
    }
    result["advdiff"] = ad_res
    print("  AdvDiff exact vs 3k-MC var floor:", ad_res["Test0"]["exact_vs_mc3k"]["var"], "| v3 vs exact:", ad_res["Test0"]["v3_agg"]["vs_exact_var"]["mean"], flush=True)

    # 2. Burgers & Allen-Cahn: Full space-time Classical WCE floor + modal order breakdown
    for bench, regs in [
        ("burgers", [("In-Dist", 0.04, 0.15), ("OOD", 0.03, 0.30)]),
        ("allen_cahn", [("In-Dist", 0.08, 0.12), ("OOD", 0.06, 0.28)]),
    ]:
        models, cfg, idx = load_selected_v3_ensemble(bench, device=device)
        tri = WickTripleProduct(idx)
        feats = idx.features()
        prob = cfg["problem"]
        kx = cfg["wce"]["num_spatial_modes_Kx"]
        kt = cfg["wce"]["num_temporal_modes_Kt"]
        ord_t = idx.orders
        b_res: Dict[str, object] = {}

        for reg_name, p1_val, sig_val in regs:
            print(f"  Evaluating {bench} {reg_name} ({p1_val}, sigma={sig_val})...", flush=True)
            if bench == "burgers":
                th = normalize_burgers_theta(torch.tensor([p1_val]), torch.tensor([sig_val]), prob)
                u_wce = solve_classical_wce_burgers_vec(
                    u0_test.squeeze(0), p1_val, sig_val, idx, tri, kx, kt, dt=1e-3, t_record=t_eval
                )
                mc3k = solve_mc_burgers_1d(u0_test.squeeze(0), t_eval, nu=p1_val, sigma=sig_val, num_modes_kx=kx, num_samples=3000, dt=1e-3, seed=999)
                mc10k = solve_mc_burgers_1d(u0_test.squeeze(0), t_eval, nu=p1_val, sigma=sig_val, num_modes_kx=kx, num_samples=10000, dt=5e-4, seed=2025)
            else:
                th = normalize_ac_theta(torch.tensor([p1_val]), torch.tensor([sig_val]), prob)
                u_wce = solve_classical_wce_allen_cahn_vec(
                    u0_test.squeeze(0), p1_val, sig_val, idx, tri, kx, kt, dt=1e-3, t_record=t_eval
                )
                mc3k = solve_mc_allen_cahn_1d(u0_test.squeeze(0), t_eval, eps=p1_val, sigma=sig_val, num_modes_kx=kx, num_samples=3000, dt=1e-3, seed=999)
                mc10k = solve_mc_allen_cahn_1d(u0_test.squeeze(0), t_eval, eps=p1_val, sigma=sig_val, num_modes_kx=kx, num_samples=10000, dt=5e-4, seed=2025)

            m_wce, v_wce = compute_wce_statistics(u_wce)
            s_wce = reconstruct_wce_samples(u_wce[:, :, -1], idx, num_samples=3000, seed=555)
            sig_t = torch.tensor([sig_val])

            # Spatial gradient sharpness diagnostic of Classical WCE modes
            dx_val = 1.0 / 64.0
            u_wce_x = (torch.roll(u_wce, -1, dims=1) - torch.roll(u_wce, 1, dims=1)) / (2.0 * dx_val)
            grad_ratio = {
                f"p{p}": float((torch.linalg.norm(u_wce_x[ord_t == p]) / torch.linalg.norm(u_wce[ord_t == p]).clamp_min(1e-12)).item())
                for p in range(3)
            }
            var_share = {
                "p1_full": float((u_wce[ord_t == 1] ** 2).sum() / (u_wce[1:] ** 2).sum().clamp_min(1e-12)),
                "p2_full": float((u_wce[ord_t == 2] ** 2).sum() / (u_wce[1:] ** 2).sum().clamp_min(1e-12)),
                "p1_T": float((u_wce[ord_t == 1, :, -1] ** 2).sum() / (u_wce[1:, :, -1] ** 2).sum().clamp_min(1e-12)),
                "p2_T": float((u_wce[ord_t == 2, :, -1] ** 2).sum() / (u_wce[1:, :, -1] ** 2).sum().clamp_min(1e-12)),
            }

            seed_rows = []
            for s, mdl in models:
                with torch.no_grad():
                    u_nn = mdl(
                        u0_test, th, x, t_eval, feats, return_derivs=False, noise_amp=sig_t, chaos_orders=ord_t
                    )["u"].squeeze(0)
                m_nn, v_nn = compute_wce_statistics(u_nn)
                s_nn = reconstruct_wce_samples(u_nn[:, :, -1], idx, num_samples=3000, seed=100 + s)

                # Early t in (0, 0.25] (indices 1..5) vs late t in [0.5, 1.0] (indices 10..20)
                early_sl = slice(1, 6)
                late_sl = slice(10, 21)
                seed_rows.append({
                    "seed": s,
                    "vs_mc3k_mean": relative_l2_error(m_nn, mc3k["mean"]),
                    "vs_mc3k_var": relative_l2_error(v_nn, mc3k["var"]),
                    "vs_mc3k_mean_T": relative_l2_error(m_nn[:, -1], mc3k["mean"][:, -1]),
                    "vs_mc3k_var_T": relative_l2_error(v_nn[:, -1], mc3k["var"][:, -1]),
                    "vs_mc3k_w1": mean_wasserstein_1(s_nn, mc3k["samples_final"]),
                    "vs_mc10k_mean": relative_l2_error(m_nn, mc10k["mean"]),
                    "vs_mc10k_var": relative_l2_error(v_nn, mc10k["var"]),
                    "vs_mc10k_w1": mean_wasserstein_1(s_nn, mc10k["samples_final"]),
                    "vs_wce_mean_full": relative_l2_error(m_nn, m_wce),
                    "vs_wce_var_full": relative_l2_error(v_nn, v_wce),
                    "vs_wce_mean_T": relative_l2_error(m_nn[:, -1], m_wce[:, -1]),
                    "vs_wce_var_T": relative_l2_error(v_nn[:, -1], v_wce[:, -1]),
                    "vs_wce_var_early": relative_l2_error(v_nn[:, early_sl], v_wce[:, early_sl]),
                    "vs_wce_var_late": relative_l2_error(v_nn[:, late_sl], v_wce[:, late_sl]),
                    "vs_wce_p0_full": relative_l2_error(u_nn[ord_t == 0], u_wce[ord_t == 0]),
                    "vs_wce_p1_full": relative_l2_error(u_nn[ord_t == 1], u_wce[ord_t == 1]),
                    "vs_wce_p2_full": relative_l2_error(u_nn[ord_t == 2], u_wce[ord_t == 2]),
                    "vs_wce_p0_T": relative_l2_error(u_nn[ord_t == 0, :, -1], u_wce[ord_t == 0, :, -1]),
                    "vs_wce_p1_T": relative_l2_error(u_nn[ord_t == 1, :, -1], u_wce[ord_t == 1, :, -1]),
                    "vs_wce_p2_T": relative_l2_error(u_nn[ord_t == 2, :, -1], u_wce[ord_t == 2, :, -1]),
                })

            b_res[reg_name] = {
                "classical_wce_vs_mc3k": {
                    "mean": relative_l2_error(m_wce, mc3k["mean"]),
                    "var": relative_l2_error(v_wce, mc3k["var"]),
                    "mean_T": relative_l2_error(m_wce[:, -1], mc3k["mean"][:, -1]),
                    "var_T": relative_l2_error(v_wce[:, -1], mc3k["var"][:, -1]),
                    "w1": mean_wasserstein_1(s_wce, mc3k["samples_final"]),
                },
                "classical_wce_vs_mc10k": {
                    "mean": relative_l2_error(m_wce, mc10k["mean"]),
                    "var": relative_l2_error(v_wce, mc10k["var"]),
                    "mean_T": relative_l2_error(m_wce[:, -1], mc10k["mean"][:, -1]),
                    "var_T": relative_l2_error(v_wce[:, -1], mc10k["var"][:, -1]),
                    "w1": mean_wasserstein_1(s_wce, mc10k["samples_final"]),
                },
                "wce_grad_ratio": grad_ratio,
                "wce_var_share": var_share,
                "v3_agg": {k: _agg([r[k] for r in seed_rows]) for k in seed_rows[0] if k != "seed"},
            }
        result[bench] = b_res

    out_path = out_dir / "table3_classical_floor_and_modal.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)
    return result


# ==============================================================================
# PART 2: Broad Operator Generalization (Major Concern 2)
# ==============================================================================
def run_part2_broad_generalization(out_dir: Path) -> Dict:
    print("\n=== [Part 2] Broad Operator Generalization Suite ===", flush=True)
    device = torch.device("cpu")
    x = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)

    gen_std = torch.Generator().manual_seed(4000)
    u0_std20 = sample_periodic_initial_conditions(20, x, generator=gen_std)
    gen_oof = torch.Generator().manual_seed(5000)
    u0_hf8 = sample_high_freq_ics(8, x, generator=gen_oof, k_max=6, decay_power=0.5)
    u0_gp8 = sample_localized_pulse_ics(8, x, generator=gen_oof)
    u0_ood_single = sample_periodic_initial_conditions(1, x, generator=torch.Generator().manual_seed(2026))

    ad_models, ad_cfg, ad_idx = load_selected_v3_ensemble("advdiff", device=device)
    bur_models, bur_cfg, bur_idx = load_selected_v3_ensemble("burgers", device=device)
    ac_models, ac_cfg, ac_idx = load_selected_v3_ensemble("allen_cahn", device=device)
    bur_tri = WickTripleProduct(bur_idx)
    ac_tri = WickTripleProduct(ac_idx)

    def _eval_multi_ic(
        models: List[Tuple[int, PIWCEDeepONet]],
        idx: MultiIndexSet,
        u0_batch: torch.Tensor,
        th_1: torch.Tensor,
        sig_val: float,
        u_wce_ref: torch.Tensor,
    ) -> Dict:
        m_ref, v_ref = compute_wce_statistics(u_wce_ref)
        b_ic = u0_batch.shape[0]
        th_b = th_1.expand(b_ic, -1)
        sig_b = torch.full((b_ic,), sig_val)
        feats = idx.features()
        per_seed_mean_means, per_seed_var_means = [], []
        all_ic_mean_errs = []
        all_ic_var_errs = []
        for _, mdl in models:
            with torch.no_grad():
                u_p = mdl(u0_batch, th_b, x, t_eval, feats, return_derivs=False, noise_amp=sig_b, chaos_orders=idx.orders)["u"]
            mp, vp = compute_wce_statistics(u_p)
            m_ic = _batch_rel_l2_per_ic(mp, m_ref)
            v_ic = _batch_rel_l2_per_ic(vp, v_ref)
            per_seed_mean_means.append(float(np.mean(m_ic)))
            per_seed_var_means.append(float(np.mean(v_ic)))
            all_ic_mean_errs.append(m_ic)
            all_ic_var_errs.append(v_ic)
        mean_across_seeds_per_ic = np.mean(np.array(all_ic_mean_errs), axis=0)
        var_across_seeds_per_ic = np.mean(np.array(all_ic_var_errs), axis=0)
        return {
            "num_ics": b_ic,
            "mean_rel_l2_vs_wce": _agg(per_seed_mean_means),
            "var_rel_l2_vs_wce": _agg(per_seed_var_means),
            "mean_ic_median_iqr": [
                float(np.percentile(mean_across_seeds_per_ic, 50)),
                float(np.percentile(mean_across_seeds_per_ic, 25)),
                float(np.percentile(mean_across_seeds_per_ic, 75)),
            ],
            "var_ic_median_iqr": [
                float(np.percentile(var_across_seeds_per_ic, 50)),
                float(np.percentile(var_across_seeds_per_ic, 25)),
                float(np.percentile(var_across_seeds_per_ic, 75)),
            ],
        }

    out: Dict[str, object] = {}

    # (a) 20-IC Standard Ensemble across all 3 benchmarks
    print("  [2a] 20-IC ensemble evaluations...", flush=True)
    th_ad0 = normalize_advdiff_theta(torch.tensor([0.6]), torch.tensor([0.05]), torch.tensor([0.20]), ad_cfg["problem"])
    u_ad_wce20 = solve_exact_wce_advection_diffusion(
        u0_std20, t_eval, torch.full((20,), 0.6), torch.full((20,), 0.05), torch.full((20,), 0.20), ad_idx
    )
    th_b_id = normalize_burgers_theta(torch.tensor([0.04]), torch.tensor([0.15]), bur_cfg["problem"])
    th_b_ood = normalize_burgers_theta(torch.tensor([0.03]), torch.tensor([0.30]), bur_cfg["problem"])
    u_b_id20 = solve_classical_wce_burgers_vec(u0_std20, 0.04, 0.15, bur_idx, bur_tri, 3, 5, dt=1e-3, t_record=t_eval)
    u_b_ood20 = solve_classical_wce_burgers_vec(u0_std20, 0.03, 0.30, bur_idx, bur_tri, 3, 5, dt=1e-3, t_record=t_eval)

    th_ac_id = normalize_ac_theta(torch.tensor([0.08]), torch.tensor([0.12]), ac_cfg["problem"])
    th_ac_ood = normalize_ac_theta(torch.tensor([0.06]), torch.tensor([0.28]), ac_cfg["problem"])
    u_ac_id20 = solve_classical_wce_allen_cahn_vec(u0_std20, 0.08, 0.12, ac_idx, ac_tri, 3, 5, dt=1e-3, t_record=t_eval)
    u_ac_ood20 = solve_classical_wce_allen_cahn_vec(u0_std20, 0.06, 0.28, ac_idx, ac_tri, 3, 5, dt=1e-3, t_record=t_eval)

    out["multi_ic_20"] = {
        "advdiff_test0": _eval_multi_ic(ad_models, ad_idx, u0_std20, th_ad0, 0.20, u_ad_wce20),
        "burgers_indist": _eval_multi_ic(bur_models, bur_idx, u0_std20, th_b_id, 0.15, u_b_id20),
        "burgers_ood": _eval_multi_ic(bur_models, bur_idx, u0_std20, th_b_ood, 0.30, u_b_ood20),
        "allen_cahn_indist": _eval_multi_ic(ac_models, ac_idx, u0_std20, th_ac_id, 0.12, u_ac_id20),
        "allen_cahn_ood": _eval_multi_ic(ac_models, ac_idx, u0_std20, th_ac_ood, 0.28, u_ac_ood20),
    }

    # (b) Out-of-family IC classes (High-harmonic K_IC=6 & Localized Gaussian Pulse)
    print("  [2b] Out-of-family ICs (High-harmonic K_IC=6 & Gaussian pulses)...", flush=True)
    out["out_of_family_ics"] = {
        "burgers_hf6_indist": _eval_multi_ic(
            bur_models, bur_idx, u0_hf8, th_b_id, 0.15,
            solve_classical_wce_burgers_vec(u0_hf8, 0.04, 0.15, bur_idx, bur_tri, 3, 5, dt=1e-3, t_record=t_eval),
        ),
        "burgers_pulse_indist": _eval_multi_ic(
            bur_models, bur_idx, u0_gp8, th_b_id, 0.15,
            solve_classical_wce_burgers_vec(u0_gp8, 0.04, 0.15, bur_idx, bur_tri, 3, 5, dt=1e-3, t_record=t_eval),
        ),
        "allen_cahn_hf6_indist": _eval_multi_ic(
            ac_models, ac_idx, u0_hf8, th_ac_id, 0.12,
            solve_classical_wce_allen_cahn_vec(u0_hf8, 0.08, 0.12, ac_idx, ac_tri, 3, 5, dt=1e-3, t_record=t_eval),
        ),
        "allen_cahn_pulse_indist": _eval_multi_ic(
            ac_models, ac_idx, u0_gp8, th_ac_id, 0.12,
            solve_classical_wce_allen_cahn_vec(u0_gp8, 0.08, 0.12, ac_idx, ac_tri, 3, 5, dt=1e-3, t_record=t_eval),
        ),
    }

    # (c) Continuous sigma-OOD sweep & (d) Physical-parameter (nu, eps)-OOD sweep (vs Classical WCE & 5k-MC)
    print("  [2c-2d] Continuous sigma-OOD and physical-parameter (nu, eps)-OOD sweeps...", flush=True)
    sigma_sweep: Dict[str, List[Dict]] = {"burgers": [], "allen_cahn": []}
    sig_pts = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    for sv in sig_pts:
        # Burgers at nu=0.03
        th_b = normalize_burgers_theta(torch.tensor([0.03]), torch.tensor([sv]), bur_cfg["problem"])
        mc_b = solve_mc_burgers_1d(u0_ood_single.squeeze(0), t_eval, nu=0.03, sigma=sv, num_modes_kx=3, num_samples=5000, dt=1e-3, seed=888)
        wce_b = solve_classical_wce_burgers_vec(u0_ood_single.squeeze(0), 0.03, sv, bur_idx, bur_tri, 3, 5, dt=1e-3, t_record=t_eval)
        mw_b, vw_b = compute_wce_statistics(wce_b)
        b_feats = bur_idx.features()
        b_vs_mc_m, b_vs_mc_v, b_vs_wce_m, b_vs_wce_v, b_vs_mc_vT = [], [], [], [], []
        for _, mdl in bur_models:
            with torch.no_grad():
                u_p = mdl(u0_ood_single, th_b, x, t_eval, b_feats, return_derivs=False, noise_amp=torch.tensor([sv]), chaos_orders=bur_idx.orders)["u"].squeeze(0)
            mp, vp = compute_wce_statistics(u_p)
            b_vs_mc_m.append(relative_l2_error(mp, mc_b["mean"]))
            b_vs_mc_v.append(relative_l2_error(vp, mc_b["var"]))
            b_vs_mc_vT.append(relative_l2_error(vp[:, -1], mc_b["var"][:, -1]))
            b_vs_wce_m.append(relative_l2_error(mp, mw_b))
            b_vs_wce_v.append(relative_l2_error(vp, vw_b))
        sigma_sweep["burgers"].append({
            "nu": 0.03, "sigma": sv,
            "wce_vs_mc_mean": relative_l2_error(mw_b, mc_b["mean"]),
            "wce_vs_mc_var": relative_l2_error(vw_b, mc_b["var"]),
            "wce_vs_mc_var_T": relative_l2_error(vw_b[:, -1], mc_b["var"][:, -1]),
            "v3_vs_mc_mean": _agg(b_vs_mc_m),
            "v3_vs_mc_var": _agg(b_vs_mc_v),
            "v3_vs_mc_var_T": _agg(b_vs_mc_vT),
            "v3_vs_wce_mean": _agg(b_vs_wce_m),
            "v3_vs_wce_var": _agg(b_vs_wce_v),
        })

        # Allen-Cahn at eps=0.06
        th_a = normalize_ac_theta(torch.tensor([0.06]), torch.tensor([sv]), ac_cfg["problem"])
        mc_a = solve_mc_allen_cahn_1d(u0_ood_single.squeeze(0), t_eval, eps=0.06, sigma=sv, num_modes_kx=3, num_samples=5000, dt=1e-3, seed=888)
        wce_a = solve_classical_wce_allen_cahn_vec(u0_ood_single.squeeze(0), 0.06, sv, ac_idx, ac_tri, 3, 5, dt=1e-3, t_record=t_eval)
        mw_a, vw_a = compute_wce_statistics(wce_a)
        a_feats = ac_idx.features()
        a_vs_mc_m, a_vs_mc_v, a_vs_wce_m, a_vs_wce_v = [], [], [], []
        for _, mdl in ac_models:
            with torch.no_grad():
                u_p = mdl(u0_ood_single, th_a, x, t_eval, a_feats, return_derivs=False, noise_amp=torch.tensor([sv]), chaos_orders=ac_idx.orders)["u"].squeeze(0)
            mp, vp = compute_wce_statistics(u_p)
            a_vs_mc_m.append(relative_l2_error(mp, mc_a["mean"]))
            a_vs_mc_v.append(relative_l2_error(vp, mc_a["var"]))
            a_vs_wce_m.append(relative_l2_error(mp, mw_a))
            a_vs_wce_v.append(relative_l2_error(vp, vw_a))
        sigma_sweep["allen_cahn"].append({
            "eps": 0.06, "sigma": sv,
            "wce_vs_mc_mean": relative_l2_error(mw_a, mc_a["mean"]),
            "wce_vs_mc_var": relative_l2_error(vw_a, mc_a["var"]),
            "v3_vs_mc_mean": _agg(a_vs_mc_m),
            "v3_vs_mc_var": _agg(a_vs_mc_v),
            "v3_vs_wce_mean": _agg(a_vs_wce_m),
            "v3_vs_wce_var": _agg(a_vs_wce_v),
        })
    out["sigma_sweep"] = sigma_sweep

    # Physical parameter OOD (nu outside [0.02, 0.08], eps outside [0.04, 0.12])
    param_ood: Dict[str, List[Dict]] = {"burgers": [], "allen_cahn": []}
    for label, nu_v, sv in [
        ("nu_low_ood", 0.015, 0.15),
        ("nu_high_ood", 0.10, 0.15),
        ("joint_nu_sig_ood", 0.015, 0.25),
    ]:
        th_b = normalize_burgers_theta(torch.tensor([nu_v]), torch.tensor([sv]), bur_cfg["problem"])
        mc_b = solve_mc_burgers_1d(u0_ood_single.squeeze(0), t_eval, nu=nu_v, sigma=sv, num_modes_kx=3, num_samples=5000, dt=1e-3, seed=777)
        wce_b = solve_classical_wce_burgers_vec(u0_ood_single.squeeze(0), nu_v, sv, bur_idx, bur_tri, 3, 5, dt=1e-3, t_record=t_eval)
        mw_b, vw_b = compute_wce_statistics(wce_b)
        b_feats = bur_idx.features()
        vm_mc, vv_mc, vm_wce, vv_wce, vw1 = [], [], [], [], []
        for s, mdl in bur_models:
            with torch.no_grad():
                u_p = mdl(u0_ood_single, th_b, x, t_eval, b_feats, return_derivs=False, noise_amp=torch.tensor([sv]), chaos_orders=bur_idx.orders)["u"].squeeze(0)
            mp, vp = compute_wce_statistics(u_p)
            sp = reconstruct_wce_samples(u_p[:, :, -1], bur_idx, num_samples=3000, seed=100 + s)
            vm_mc.append(relative_l2_error(mp, mc_b["mean"]))
            vv_mc.append(relative_l2_error(vp, mc_b["var"]))
            vm_wce.append(relative_l2_error(mp, mw_b))
            vv_wce.append(relative_l2_error(vp, vw_b))
            vw1.append(mean_wasserstein_1(sp, mc_b["samples_final"]))
        param_ood["burgers"].append({
            "regime": label, "nu": nu_v, "sigma": sv,
            "wce_vs_mc_var": relative_l2_error(vw_b, mc_b["var"]),
            "v3_vs_mc_mean": _agg(vm_mc), "v3_vs_mc_var": _agg(vv_mc),
            "v3_vs_wce_mean": _agg(vm_wce), "v3_vs_wce_var": _agg(vv_wce), "v3_w1": _agg(vw1),
        })

    for label, eps_v, sv in [
        ("eps_low_ood", 0.03, 0.12),
        ("eps_high_ood", 0.15, 0.12),
        ("joint_eps_sig_ood", 0.03, 0.25),
    ]:
        th_a = normalize_ac_theta(torch.tensor([eps_v]), torch.tensor([sv]), ac_cfg["problem"])
        mc_a = solve_mc_allen_cahn_1d(u0_ood_single.squeeze(0), t_eval, eps=eps_v, sigma=sv, num_modes_kx=3, num_samples=5000, dt=1e-3, seed=777)
        wce_a = solve_classical_wce_allen_cahn_vec(u0_ood_single.squeeze(0), eps_v, sv, ac_idx, ac_tri, 3, 5, dt=1e-3, t_record=t_eval)
        mw_a, vw_a = compute_wce_statistics(wce_a)
        a_feats = ac_idx.features()
        vm_mc, vv_mc, vm_wce, vv_wce, vw1 = [], [], [], [], []
        for s, mdl in ac_models:
            with torch.no_grad():
                u_p = mdl(u0_ood_single, th_a, x, t_eval, a_feats, return_derivs=False, noise_amp=torch.tensor([sv]), chaos_orders=ac_idx.orders)["u"].squeeze(0)
            mp, vp = compute_wce_statistics(u_p)
            sp = reconstruct_wce_samples(u_p[:, :, -1], ac_idx, num_samples=3000, seed=100 + s)
            vm_mc.append(relative_l2_error(mp, mc_a["mean"]))
            vv_mc.append(relative_l2_error(vp, mc_a["var"]))
            vm_wce.append(relative_l2_error(mp, mw_a))
            vv_wce.append(relative_l2_error(vp, vw_a))
            vw1.append(mean_wasserstein_1(sp, mc_a["samples_final"]))
        param_ood["allen_cahn"].append({
            "regime": label, "eps": eps_v, "sigma": sv,
            "wce_vs_mc_var": relative_l2_error(vw_a, mc_a["var"]),
            "v3_vs_mc_mean": _agg(vm_mc), "v3_vs_mc_var": _agg(vv_mc),
            "v3_vs_wce_mean": _agg(vm_wce), "v3_vs_wce_var": _agg(vv_wce), "v3_w1": _agg(vw1),
        })
    out["physical_param_ood"] = param_ood

    out_path = out_dir / "broad_operator_generalization.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)
    return out


# ==============================================================================
# PART 3: Multi-Axis WCE Truncation & MC Convergence Audit (Major Concerns 1 & 8)
# ==============================================================================
def run_part3_truncation_and_mc_convergence(out_dir: Path) -> Dict:
    print("\n=== [Part 3] Multi-Axis WCE Truncation & MC Convergence ===", flush=True)
    x = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    u0_test = sample_periodic_initial_conditions(1, x, generator=torch.Generator().manual_seed(2026)).squeeze(0)

    # A. MC Convergence & Bootstrap Uncertainty (AdvDiff vs Exact, Burgers & AC vs 20k dt=5e-4)
    mc_conv: Dict[str, List[Dict]] = {"advdiff": [], "burgers": [], "allen_cahn": []}
    ad_idx = MultiIndexSet(4, 2)
    u_ad_ex = solve_exact_wce_advection_diffusion(
        u0_test.unsqueeze(0), t_eval, torch.tensor([0.6]), torch.tensor([0.05]), torch.tensor([0.20]), ad_idx
    ).squeeze(0)
    mad_ex, vad_ex = compute_wce_statistics(u_ad_ex)
    for n_mc, dt in [(1000, 1e-3), (3000, 1e-3), (10000, 1e-3), (20000, 5e-4)]:
        mc = solve_mc_advection_diffusion(u0_test, t_eval, 0.6, 0.05, 0.20, num_samples=n_mc, dt=dt, seed=999)
        boot = _mc_bootstrap_stats(mc["samples_final"].numpy(), n_boot=200, seed=n_mc)
        mc_conv["advdiff"].append({
            "n_mc": n_mc, "dt": dt,
            "mean_rel_l2_vs_exact": relative_l2_error(mc["mean"], mad_ex),
            "var_rel_l2_vs_exact": relative_l2_error(mc["var"], vad_ex),
            "var_T_rel_l2_vs_exact": relative_l2_error(mc["var"][:, -1], vad_ex[:, -1]),
            **boot,
        })

    # Reference 20k dt=5e-4 at Kx=7 (resolved space-time white noise proxy for Burgers & AC)
    print("  Computing 20k-path fine-step (dt=5e-4) MC references for Burgers & Allen-Cahn...", flush=True)
    mc20k_bur = solve_mc_burgers_1d(u0_test, t_eval, nu=0.03, sigma=0.30, num_modes_kx=3, num_samples=20000, dt=5e-4, seed=2025)
    mc20k_ac = solve_mc_allen_cahn_1d(u0_test, t_eval, eps=0.08, sigma=0.12, num_modes_kx=3, num_samples=20000, dt=5e-4, seed=2025)
    for name, fn, ref, kw in [
        ("burgers", solve_mc_burgers_1d, mc20k_bur, {"nu": 0.03, "sigma": 0.30, "num_modes_kx": 3}),
        ("allen_cahn", solve_mc_allen_cahn_1d, mc20k_ac, {"eps": 0.08, "sigma": 0.12, "num_modes_kx": 3}),
    ]:
        for n_mc, dt in [(1000, 1e-3), (3000, 1e-3), (10000, 1e-3), (10000, 5e-4), (20000, 5e-4)]:
            mc = fn(u0_test, t_eval, num_samples=n_mc, dt=dt, seed=999, **kw)
            boot = _mc_bootstrap_stats(mc["samples_final"].numpy(), n_boot=200, seed=n_mc)
            mc_conv[name].append({
                "n_mc": n_mc, "dt": dt,
                "mean_rel_l2_vs_20k": relative_l2_error(mc["mean"], ref["mean"]),
                "var_rel_l2_vs_20k": relative_l2_error(mc["var"], ref["var"]),
                "var_T_rel_l2_vs_20k": relative_l2_error(mc["var"][:, -1], ref["var"][:, -1]),
                **boot,
            })

    # B. Multi-Axis Classical WCE Convergence (Kx, Kt, P) against Kx=9 10k-MC reference
    print("  Computing multi-axis Classical WCE truncation convergence (Kx, Kt, P)...", flush=True)
    # 1. Fixed Kx=3, varying Kt & P on Burgers (nu=0.03, sigma=0.30) and Allen-Cahn (eps=0.08, sigma=0.12)
    kt_p_study = {"burgers_ood": [], "allen_cahn_id": []}
    for kx, kt, p_ord in [(3, 2, 2), (3, 3, 2), (3, 5, 1), (3, 5, 2), (3, 7, 2), (5, 5, 2), (3, 4, 3)]:
        m_tot = kx * kt
        idx = MultiIndexSet(m_tot, p_ord)
        t0 = time.perf_counter()
        tri = WickTripleProduct(idx)
        tri_sec = time.perf_counter() - t0
        # Use dt=2e-3 for P=3 or Kx=5 when J is very large to keep CPU crisp (<25s), else dt=1e-3
        dt_use = 2e-3 if idx.num_indices > 300 else 1e-3

        uw_b = solve_classical_wce_burgers_vec(u0_test, 0.03, 0.30, idx, tri, kx, kt, dt=dt_use, t_record=t_eval)
        mw_b, vw_b = compute_wce_statistics(uw_b)
        kt_p_study["burgers_ood"].append({
            "Kx": kx, "Kt": kt, "P": p_ord, "M": m_tot, "J": idx.num_indices, "N_nnz": int(tri.values.numel()),
            "tri_build_s": tri_sec,
            "rel_l2_mean_vs_kx3_mc20k": relative_l2_error(mw_b, mc20k_bur["mean"]),
            "rel_l2_var_vs_kx3_mc20k": relative_l2_error(vw_b, mc20k_bur["var"]),
            "rel_l2_var_T_vs_kx3_mc20k": relative_l2_error(vw_b[:, -1], mc20k_bur["var"][:, -1]),
        })

        uw_a = solve_classical_wce_allen_cahn_vec(u0_test, 0.08, 0.12, idx, tri, kx, kt, dt=dt_use, t_record=t_eval)
        mw_a, vw_a = compute_wce_statistics(uw_a)
        kt_p_study["allen_cahn_id"].append({
            "Kx": kx, "Kt": kt, "P": p_ord, "M": m_tot, "J": idx.num_indices, "N_nnz": int(tri.values.numel()),
            "rel_l2_mean_vs_kx3_mc20k": relative_l2_error(mw_a, mc20k_ac["mean"]),
            "rel_l2_var_vs_kx3_mc20k": relative_l2_error(vw_a, mc20k_ac["var"]),
            "rel_l2_var_T_vs_kx3_mc20k": relative_l2_error(vw_a[:, -1], mc20k_ac["var"][:, -1]),
        })

    # 2. Spatial noise convergence Kx in {1, 3, 5, 7} against Kx=9 cylindrical white-noise 10k-MC reference
    mc_kx9_bur = solve_mc_burgers_1d(u0_test, t_eval, nu=0.04, sigma=0.20, num_modes_kx=9, num_samples=10000, dt=1e-3, seed=314)
    spatial_conv = []
    for kx in [1, 3, 5]:
        idx = MultiIndexSet(kx * 5, 2)
        tri = WickTripleProduct(idx)
        dt_use = 2e-3 if idx.num_indices > 300 else 1e-3
        uw = solve_classical_wce_burgers_vec(u0_test, 0.04, 0.20, idx, tri, kx, 5, dt=dt_use, t_record=t_eval)
        mw, vw = compute_wce_statistics(uw)
        spatial_conv.append({
            "Kx": kx, "Kt": 5, "P": 2, "M": kx * 5, "J": idx.num_indices,
            "rel_l2_mean_vs_kx9_mc10k": relative_l2_error(mw, mc_kx9_bur["mean"]),
            "rel_l2_var_vs_kx9_mc10k": relative_l2_error(vw, mc_kx9_bur["var"]),
        })
    # Also report Kx=7 Monte Carlo vs Kx=9 MC to quantify pure spatial-tail energy above Kx=5 without combinatorial P=2 WCE blowup
    for kx in [5, 7]:
        mck = solve_mc_burgers_1d(u0_test, t_eval, nu=0.04, sigma=0.20, num_modes_kx=kx, num_samples=10000, dt=1e-3, seed=314)
        spatial_conv.append({
            "Kx": kx, "Kt": "MC", "P": "MC", "M": kx, "J": 0,
            "rel_l2_mean_vs_kx9_mc10k": relative_l2_error(mck["mean"], mc_kx9_bur["mean"]),
            "rel_l2_var_vs_kx9_mc10k": relative_l2_error(mck["var"], mc_kx9_bur["var"]),
        })

    out = {
        "mc_convergence": mc_conv,
        "wce_multiaxis_kt_p": kt_p_study,
        "spatial_kx_convergence_vs_kx9": spatial_conv,
    }
    out_path = out_dir / "wce_multiaxis_truncation_and_mc_convergence.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)
    return out


# ==============================================================================
# PART 4: Gram Coherence, Gradient Norms, Multi-IC Dev Corr, Param Counts, Scaling & CPU Timings
# ==============================================================================
def run_part4_diagnostics_and_hardware(out_dir: Path) -> Dict:
    print("\n=== [Part 4] Diagnostics, Gram Coherence, Val-Corr, Scaling & CPU Timings ===", flush=True)
    device = torch.device("cpu")
    x = torch.linspace(0.0, 1.0, 65)[:-1]

    # A. Post-training Chaos-Head Gram Coherence (Major Concern 6)
    def _gram_stats(weights_mat: torch.Tensor) -> Dict[str, float]:
        norms = weights_mat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        wn = weights_mat / norms
        gram = torch.abs(wn @ wn.T)
        j_len = gram.shape[0]
        off = torch.triu(torch.ones((j_len, j_len), dtype=torch.bool), diagonal=1)
        vals = gram[off]
        return {"mean_off_cos": float(vals.mean().item()), "max_off_cos": float(vals.max().item())}

    gram_results: Dict[str, object] = {}
    for bench in ["advdiff", "burgers", "allen_cahn"]:
        models, bench_cfg, idx = load_selected_v3_ensemble(bench, device=device)
        feats = idx.features()
        j_tot = idx.num_indices
        ord1_mask = idx.orders == 1
        ord2_mask = idx.orders >= 2
        with torch.no_grad():
            # Random init reference MLP-only vs Orth-Init on identical dims
            torch.manual_seed(42)
            m_init = build_v3_model(
                bench_cfg, 3 if bench == "advdiff" else 2, feats.shape[-1], j_tot, device, advdiff_override=(bench == "advdiff")
            )
            c_mlp_init = m_init.chaos_head(feats)
            c_full_init = c_mlp_init + m_init.mode_embed[:j_tot]
            seed_o1, seed_full = [], []
            for _, mdl in models:
                c_hi = mdl.chaos_head(feats[ord2_mask]) + mdl.mode_embed[:j_tot][ord2_mask]
                seed_full.append(_gram_stats(c_hi)["mean_off_cos"])
                if mdl.decoupled_order1_net:
                    c1 = mdl.order1_chaos_head(feats[ord1_mask]) + mdl.order1_mode_embed[:j_tot][ord1_mask]
                    seed_o1.append(_gram_stats(c1)["mean_off_cos"])
        gram_results[bench] = {
            "init_mlp_only_off_cos": _gram_stats(c_mlp_init[ord2_mask])["mean_off_cos"],
            "init_orth_off_cos": _gram_stats(c_full_init[ord2_mask])["mean_off_cos"],
            "trained_order2_off_cos": _agg(seed_full),
            "trained_order1_off_cos": _agg(seed_o1) if seed_o1 else None,
        }

    # B. Empirical Per-Order Gradient Norms across Soft-IC, Mean-Pool, Lifted Parseval (Major Concern 4)
    bur_cfg = load_config("configs/burgers_v3.yaml")
    bur_idx = MultiIndexSet(15, 2)
    bur_tri = WickTripleProduct(bur_idx)
    bur_feats = bur_idx.features()
    t_col = torch.linspace(0.0, 1.0, 20)
    u0_g = sample_periodic_initial_conditions(8, x, generator=torch.Generator().manual_seed(101))
    nu_g = torch.full((8,), 0.04)
    sig_g = torch.full((8,), 0.10)
    th_g = normalize_burgers_theta(nu_g, sig_g, bur_cfg["problem"])

    grad_cond: Dict[str, Dict] = {}
    for variant_name, hard_ic, parseval_flag, sg_flag in [
        ("soft_ic_unscaled", False, False, False),
        ("lifted_mean_pool", True, False, False),
        ("lifted_parseval_nosg", True, True, False),
        ("lifted_parseval_sg", True, True, True),
    ]:
        torch.manual_seed(42)
        mdl = PIWCEDeepONet(
            64, 2, bur_feats.shape[-1], [128, 128, 128], [128, 128, 128], [64, 64],
            latent_dim_r=256, num_fourier_x=6, num_fourier_t=5,
            hard_ic_higher_modes=hard_ic, hard_ic_mode0=hard_ic, max_wce_modes=bur_idx.num_indices,
            use_modified_mlp=True, decoupled_mean_net=False,
        )
        sig_arg = sig_g if hard_ic else None
        out_p = mdl(u0_g, th_g, x, t_col, bur_feats, return_derivs=True, noise_amp=sig_arg, chaos_orders=bur_idx.orders)
        loss_dict = compute_burgers_wce_loss(
            out_p, u0_g, nu_g, sig_g, x, t_col, bur_idx, bur_tri, 3, 5, 2,
            lambda_ic=10.0, parseval_loss=parseval_flag, causal_eps=0.0,
            order0_weight=10.0 if parseval_flag else 1.0,
            order1_weight=2.0 if parseval_flag else 1.0,
            order2_weight=0.5 if parseval_flag else 1.0,
            return_residual=True,
            use_triangular_stopgrad=sg_flag,
        )
        # Measure separate order-p loss gradient norms w.r.t. shared representation parameters
        res_raw = out_p  # reuse same forward graph to probe per-order loss gradients
        p_norms: Dict[str, float] = {}
        for p_ord in [0, 1, 2]:
            mask_p = (bur_idx.orders == p_ord).tolist()
            # Re-run light loss on just order-p slice using same physics residual scaling rule
            mdl.zero_grad()
            # Recompute forward so graph is fresh & exact per-order
            op = mdl(u0_g, th_g, x, t_col, bur_feats, return_derivs=True, noise_amp=sig_arg, chaos_orders=bur_idx.orders)
            w0, w1, w2 = ((10.0, 2.0, 0.5) if p_ord == 0 else (10.0, 2.0, 0.5)) if parseval_flag else (1.0, 1.0, 1.0)
            ld = compute_burgers_wce_loss(
                op, u0_g, nu_g, sig_g, x, t_col, bur_idx, bur_tri, 3, 5, 2,
                lambda_ic=10.0, parseval_loss=parseval_flag, causal_eps=0.0,
                order0_weight=w0 if p_ord == 0 else 0.0,
                order1_weight=w1 if p_ord == 1 else 0.0,
                order2_weight=w2 if p_ord == 2 else 0.0,
                use_triangular_stopgrad=sg_flag,
            )
            term = ld["pde"] + (10.0 * ld["ic"] if (p_ord == 0 and not hard_ic) else 0.0)
            term.backward()
            gn2 = sum(float((p.grad ** 2).sum().item()) for p in mdl.parameters() if p.grad is not None)
            p_norms[f"p{p_ord}"] = math.sqrt(gn2)
        vals_pn = [p_norms["p0"], p_norms["p1"], p_norms["p2"]]
        p_norms["grad_ratio_max_min"] = max(vals_pn) / max(min(vals_pn), 1e-12)
        grad_cond[variant_name] = p_norms

    # C. Multi-IC Validation Correlation across 10 unseen dev ICs (seeds 3030..3039)
    print("  [4c] Multi-IC development validation correlation across 10 unseen dev ICs...", flush=True)
    existing_val_study = json.loads(Path("results/diagnostics/val_metric_study.json").read_text(encoding="utf-8"))
    val_rows = existing_val_study["rows"]
    dev_gen = torch.Generator().manual_seed(3030)
    u0_dev10 = sample_periodic_initial_conditions(10, x, generator=dev_gen)
    wce_dev_in = solve_classical_wce_burgers_vec(u0_dev10, 0.04, 0.15, bur_idx, bur_tri, 3, 5, dt=1e-3)
    wce_dev_edge = solve_classical_wce_burgers_vec(u0_dev10, 0.03, 0.20, bur_idx, bur_tri, 3, 5, dt=1e-3)
    m_in_ref, v_in_ref = wce_dev_in[:, 0], (wce_dev_in[:, 1:] ** 2).sum(dim=1)
    m_ed_ref, v_ed_ref = wce_dev_edge[:, 0], (wce_dev_edge[:, 1:] ** 2).sum(dim=1)
    th_d_in = normalize_burgers_theta(torch.full((10,), 0.04), torch.full((10,), 0.15), bur_cfg["problem"])
    th_d_ed = normalize_burgers_theta(torch.full((10,), 0.03), torch.full((10,), 0.20), bur_cfg["problem"])
    t_T = torch.tensor([1.0])

    dev10_mean_errs, dev10_var_errs = [], []
    m0_vals, m1_vals, m2_vals = [], [], []
    s42_mask = []
    for row in val_rows:
        cp = Path(row["ckpt_path"])
        sd = torch.load(cp, map_location="cpu", weights_only=True)
        mdl = build_v3_model(bur_cfg, 2, bur_feats.shape[-1], bur_idx.num_indices, device)
        mdl.load_state_dict(sd)
        mdl.eval()
        with torch.no_grad():
            u_p_in = mdl(u0_dev10, th_d_in, x, t_T, bur_feats, return_derivs=False, noise_amp=torch.full((10,), 0.15), chaos_orders=bur_idx.orders)["u"][..., 0]
            u_p_ed = mdl(u0_dev10, th_d_ed, x, t_T, bur_feats, return_derivs=False, noise_amp=torch.full((10,), 0.20), chaos_orders=bur_idx.orders)["u"][..., 0]
        m_err = 0.5 * (float(np.mean(_batch_rel_l2_per_ic(u_p_in[:, 0], m_in_ref))) + float(np.mean(_batch_rel_l2_per_ic(u_p_ed[:, 0], m_ed_ref))))
        v_err = 0.5 * (float(np.mean(_batch_rel_l2_per_ic((u_p_in[:, 1:] ** 2).sum(dim=1), v_in_ref))) + float(np.mean(_batch_rel_l2_per_ic((u_p_ed[:, 1:] ** 2).sum(dim=1), v_ed_ref))))
        dev10_mean_errs.append(m_err)
        dev10_var_errs.append(v_err)
        m0_vals.append(row["M0_sigma_norm"])
        m1_vals.append(row["M1_weighted"])
        m2_vals.append(row["M2_physical"])
        s42_mask.append(bool(row["in_seed42_subset"]))

    val_corr_10ic = {}
    for m_name, m_arr in [("M0_sigma_norm", m0_vals), ("M1_weighted", m1_vals), ("M2_physical", m2_vals)]:
        val_corr_10ic[m_name] = {
            "all17_var_T": float(spearmanr(m_arr, dev10_var_errs).statistic),
            "all17_mean_T": float(spearmanr(m_arr, dev10_mean_errs).statistic),
            "s42_11_var_T": float(spearmanr(np.array(m_arr)[s42_mask], np.array(dev10_var_errs)[s42_mask]).statistic),
            "s42_11_mean_T": float(spearmanr(np.array(m_arr)[s42_mask], np.array(dev10_mean_errs)[s42_mask]).statistic),
        }

    # D. Exact Parameter Counts for All 11 Models in 10-Baseline Suite
    from experiments.run_10baselines_suite import _build_pi_wce_model

    param_counts = {}
    for bench, pdim, m_tot, n_x in [("advdiff", 3, 4, 64), ("burgers", 2, 15, 64)]:
        b_cfg = load_config("configs/advdiff_v3.yaml" if bench == "advdiff" else "configs/burgers_v3.yaml")
        base_cfg = load_config("configs/default.yaml" if bench == "advdiff" else "configs/burgers.yaml")
        idx_b = MultiIndexSet(m_tot, 2)
        idx_p1 = MultiIndexSet(m_tot, 1)
        f_dim = idx_b.features().shape[-1]
        v3_m = build_v3_model(b_cfg, pdim, f_dim, idx_b.num_indices, device, advdiff_override=(bench == "advdiff"))
        v1_m = _build_pi_wce_model(base_cfg, pdim, f_dim, idx_b.num_indices, torch.device("cpu"), True, True)
        p1_m = _build_pi_wce_model(base_cfg, pdim, idx_p1.features().shape[-1], idx_p1.num_indices, torch.device("cpu"), True, True)
        models_tmp = {
            "pi_wce_ours": v3_m,
            "wce_no": v1_m,
            "kl_pi_deeponet": VanillaKLPIDeepONet(n_x, pdim, m_tot, [128, 128, 128], 64),
            "pi_wce_meanpool": v1_m,
            "pi_wce_softic": v1_m,
            "wce_p1": p1_m,
            "fno_2d": FNO1dSpaceTime(pdim),
            "vanilla_deeponet": VanillaMomentDeepONet(n_x, pdim),
            "sdeonet": SDEONet(n_x, pdim, m_tot),
            "gpc_deeponet": GPCDeeponet(n_x, pdim, idx_b.num_indices),
            "meanfield_pi": MeanFieldPIDeepONet(n_x, pdim),
        }
        param_counts[bench] = {k: int(sum(p.numel() for p in mod.parameters())) for k, mod in models_tmp.items()}

    # E. Steady-State Post-Warmup AD Scaling up to J=560 (r >= J) & CPU Inference Hardware Spec
    print("  [4e] Post-warmup AD scaling (J in {15, 55, 136, 351, 560}, r >= J) & CPU timing...", flush=True)
    key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
    cpu_name, _ = winreg.QueryValueEx(key, "ProcessorNameString")

    from experiments.benchmark_scaling import MonolithicWCEDeepONet

    scaling_rows = []
    bs_sc, nx_sc, nt_sc = 8, 32, 16
    x_sc = torch.linspace(0.0, 1.0, nx_sc + 1)[:-1]
    t_sc = torch.linspace(0.0, 1.0, nt_sc)
    xx_sc, tt_sc = torch.meshgrid(x_sc, t_sc, indexing="ij")
    xt_sc = torch.stack([xx_sc.reshape(-1), tt_sc.reshape(-1)], dim=-1).requires_grad_(True)
    u0_sc = torch.randn(bs_sc, 64)
    th_sc = torch.randn(bs_sc, 2)

    for m_modes, p_ord in [(4, 2), (9, 2), (15, 2), (25, 2), (13, 3)]:
        idx_s = MultiIndexSet(m_modes, p_ord)
        j_s = idx_s.num_indices
        r_s = max(128, j_s)  # Guarantee r >= J (removes rank bottleneck at J=351, 560)
        cf_s = idx_s.features()

        sep_m = PIWCEDeepONet(64, 2, cf_s.shape[-1], [128, 128, 128], [128, 128, 128], [64, 64], latent_dim_r=r_s, max_wce_modes=j_s)
        # First call (JIT/setup) + warmup
        t_first0 = time.perf_counter()
        sep_m.zero_grad()
        o0 = sep_m(u0_sc, th_sc, x_sc, t_sc, cf_s, return_derivs=True)
        ((o0["u_t"] - 0.05 * o0["u_xx"]) ** 2).mean().backward()
        sep_first_ms = (time.perf_counter() - t_first0) * 1000.0
        for _ in range(3):
            sep_m.zero_grad()
            o0 = sep_m(u0_sc, th_sc, x_sc, t_sc, cf_s, return_derivs=True)
            ((o0["u_t"] - 0.05 * o0["u_xx"]) ** 2).mean().backward()

        # Steady-state separable total vs trunk-only JVP time
        n_rep = 8
        t_s0 = time.perf_counter()
        for _ in range(n_rep):
            sep_m.zero_grad()
            o0 = sep_m(u0_sc, th_sc, x_sc, t_sc, cf_s, return_derivs=True)
            ((o0["u_t"] - 0.05 * o0["u_xx"]) ** 2).mean().backward()
        sep_steady_ms = (time.perf_counter() - t_s0) * 1000.0 / n_rep

        # Measure trunk JVP alone (without einsum over J modes or backward)
        t_j0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_rep):
                _ = sep_m.forward_trunk_with_derivs(x_sc, t_sc)
        trunk_jvp_ms = (time.perf_counter() - t_j0) * 1000.0 / n_rep

        # Monolithic reverse-mode AD (warmup + timed; cap reps to keep CPU brisk)
        mono_m = MonolithicWCEDeepONet(64, 2, cf_s.shape[-1], r=r_s)
        mono_m.zero_grad()
        mono_m.forward_pde_step(u0_sc, th_sc, xt_sc, cf_s).backward()
        mono_reps = 3 if j_s <= 136 else 2
        t_m0 = time.perf_counter()
        for _ in range(mono_reps):
            mono_m.zero_grad()
            mono_m.forward_pde_step(u0_sc, th_sc, xt_sc, cf_s).backward()
        mono_steady_ms = (time.perf_counter() - t_m0) * 1000.0 / mono_reps

        scaling_rows.append({
            "M": m_modes, "P": p_ord, "J": j_s, "r": r_s,
            "sep_first_call_ms": sep_first_ms,
            "sep_steady_ms": sep_steady_ms,
            "trunk_jvp_only_ms": trunk_jvp_ms,
            "mono_steady_ms": mono_steady_ms,
            "speedup": mono_steady_ms / max(sep_steady_ms, 1e-6),
        })
        print(f"    J={j_s} (r={r_s}): sep={sep_steady_ms:.1f}ms (trunk_jvp={trunk_jvp_ms:.1f}ms) vs mono={mono_steady_ms:.1f}ms ({mono_steady_ms/sep_steady_ms:.1f}x)", flush=True)

    # Hardware-matched CPU inference timing on AMD Ryzen 5 5500U
    u0_1 = sample_periodic_initial_conditions(1, x, generator=torch.Generator().manual_seed(2026))
    t_eval21 = torch.linspace(0.0, 1.0, 21)
    th_b = normalize_burgers_theta(torch.tensor([0.04]), torch.tensor([0.15]), bur_cfg["problem"])
    sig_b = torch.tensor([0.15])

    t0 = time.perf_counter()
    _ = solve_classical_wce_burgers_vec(u0_1.squeeze(0), 0.04, 0.15, bur_idx, bur_tri, 3, 5, dt=1e-3, t_record=t_eval21)
    wce_cpu_sec = time.perf_counter() - t0

    bur_models_s42, _, _ = load_selected_v3_ensemble("burgers", seeds=(42,), device=device)
    _, bur_s42 = bur_models_s42[0]
    with torch.no_grad():
        for _ in range(5):
            _ = bur_s42(u0_1, th_b, x, t_eval21, bur_feats, return_derivs=False, noise_amp=sig_b, chaos_orders=bur_idx.orders)
        t0 = time.perf_counter()
        for _ in range(20):
            _ = bur_s42(u0_1, th_b, x, t_eval21, bur_feats, return_derivs=False, noise_amp=sig_b, chaos_orders=bur_idx.orders)
        v3_cpu_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    v1_cpu = PIWCEDeepONet(64, 2, bur_feats.shape[-1], [128, 128, 128], [128, 128, 128], [64, 64], latent_dim_r=64, max_wce_modes=bur_idx.num_indices)
    v1_cpu.eval()
    with torch.no_grad():
        for _ in range(5):
            _ = v1_cpu(u0_1, th_b, x, t_eval21, bur_feats, return_derivs=False, noise_amp=sig_b, chaos_orders=bur_idx.orders)
        t0 = time.perf_counter()
        for _ in range(20):
            _ = v1_cpu(u0_1, th_b, x, t_eval21, bur_feats, return_derivs=False, noise_amp=sig_b, chaos_orders=bur_idx.orders)
        v1_cpu_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    out = {
        "hardware": {
            "cpu": cpu_name.strip(),
            "torch_threads": int(torch.get_num_threads()),
            "torch_version": torch.__version__,
            "dtype": "float32",
        },
        "gram_coherence": gram_results,
        "gradient_conditioning_burgers": grad_cond,
        "val_corr_10_dev_ics": val_corr_10ic,
        "baseline_param_counts": param_counts,
        "cpu_steady_state_scaling_r_ge_J": scaling_rows,
        "cpu_matched_inference_burgers_j136": {
            "classical_wce_vec_sec": wce_cpu_sec,
            "pi_wce_v3_ms": v3_cpu_ms,
            "pi_wce_v1_ms": v1_cpu_ms,
            "speedup_v3_vs_wce_vec": wce_cpu_sec / (v3_cpu_ms / 1000.0),
            "speedup_v1_vs_wce_vec": wce_cpu_sec / (v1_cpu_ms / 1000.0),
        },
    }
    out_path = out_dir / "diagnostics_gram_val_baselines_hardware.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)
    return out


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=int, choices=[0, 1, 2, 3, 4], default=0)
    args = parser.parse_args()
    set_seed(42)
    out_dir = Path("results/revision")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    if args.part in (0, 1):
        run_part1_classical_floor_and_modal(out_dir)
    if args.part in (0, 2):
        run_part2_broad_generalization(out_dir)
    if args.part in (0, 3):
        run_part3_truncation_and_mc_convergence(out_dir)
    if args.part in (0, 4):
        run_part4_diagnostics_and_hardware(out_dir)
    print(f"\nALL REVISION EVALUATIONS COMPLETED IN {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
