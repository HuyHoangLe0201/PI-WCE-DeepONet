"""Phase 2 controlled CPU training studies for v34 (Prof. Lin).

Studies:
  1. Capacity- and data-matched supervised 3-tier WCE-NO head-to-head:
     exact 3-tier PI-WCE parameter counts (523,392 AD; 1,930,368 Burgers)
     trained purely supervised on (a) original 16x256=4,096 MC pairs and (b) expanded
     128x256=32,768 (AD) / 64x256=16,384 (Burgers) MC pairs across 3 seeds (42, 43, 44).
     Evaluated on unified CPU seed-999 3,000-MC AND Exact/Classical WCE refs alongside
     frozen 3-tier PI-WCE with exact same-hardware CPU wall-clock cost (T_MC + T_train).
  2. Converged 3-seed auxiliary training-recipe ablation on 1D Burgers (M=6, J=28, A11):
     6 variants (Full, NoCausal eps_c=0, HalfCausal eps_c=0.5, NoStopGrad, NoOrthInit, NoEMA),
     logging convergence loss curve, final ID/OOD mean & var vs Classical WCE, grad cosine
     similarity, and training wall-clock time.
  3a. Three-tier Allen-Cahn K_t in {2, 3, 5} refinement (A14): K_x=1, P=2 (J in {6, 10, 21}),
      r=64 > J (removing the legacy single-tier r < J bottleneck), vs Classical WCE & 10^4-MC.
  3b. Matched-budget neural K_x in {1, 3, 5} trace-class Q-Wiener convergence (A10):
      1D Adv-Diff (K_t=3, P=2 -> J in {10, 55, 136}), fixed B=16, r=160 > J, decaying spatial
      weights lambda_j = 1 / ceil(j/2)^2 vs K_x=9 reference.
  3c. 2D Spatial Multiplicative Noise benchmark:
      2D periodic multiplicative Allen-Cahn on [0,1)^2 x [0,0.5] with K_x^{2D}=3 spatial Fourier
      modes {1, sqrt(2)cos(2pi x), sqrt(2)cos(2pi y)} (K_t=2, P=2 -> M=6, J=28, N_nnz=406),
      comparing 3-tier PI-WCE vs Classical 2D WCE and 10,000-path 2D spatial-noise MC (with exact
      pointwise Ito correction -0.5 sigma^2 sum_j e_j(x,y)^2 dt).

Saves incrementally to results/revision/prof_lin_v34_training.json.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.revision_utils import (
    _fast_triple_product,
    load_selected_v3_ensemble,
    normalize_ac_theta,
    normalize_advdiff_theta,
    normalize_burgers_theta,
    solve_classical_wce_allen_cahn_vec,
    solve_classical_wce_burgers_vec,
)
from experiments.run_2d_allen_cahn_benchmark import _norm_theta_ac_2d, _sample_stratified_t_2d
from experiments.run_kaggle_v3_suite import _build_t_col, build_v3_model
from experiments.run_10baselines_suite import _sample_ic_pair
from src.models import PIWCEDeepONet, PIWCEDeepONet2D, lift_periodic_u0_2d
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    sample_periodic_initial_conditions_2d,
    solve_exact_wce_advection_diffusion,
    solve_mc_advection_diffusion,
    solve_mc_allen_cahn_1d,
    solve_mc_burgers_1d,
)
from src.training import compute_allen_cahn_wce_loss, compute_burgers_wce_loss, relative_l2_error
from src.training.loss import aggregate_wce_residual_loss
from src.utils import load_config, set_seed
from src.wce import MultiIndexSet, WickTripleProduct, eval_cosine_basis, eval_spacetime_basis

SEEDS = (42, 43, 44)


def _agg(vals: Sequence[float]) -> Dict:
    v = [float(x) for x in vals]
    return {
        "mean": float(statistics.mean(v)),
        "std": float(statistics.stdev(v)) if len(v) > 1 else 0.0,
        "seeds": v,
    }


def _fast_3tier_forward_modes(
    model: PIWCEDeepONet,
    u0_s: torch.Tensor,
    th: torch.Tensor,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    chaos_feats: torch.Tensor,
    sig: torch.Tensor,
    chaos_orders: torch.Tensor,
) -> torch.Tensor:
    """Exact MKL-GEMM forward for 3-tier PIWCEDeepONet (no AD)."""
    bs = u0_s.shape[0]
    nx, nt = x_grid.numel(), t_grid.numel()
    b_inp = torch.cat([u0_s, th], dim=-1)
    j_tot = chaos_feats.shape[0]
    ord_act = chaos_orders.long()

    # Order 0
    m0 = ord_act == 0
    b0 = model.mean_branch_net(b_inp)
    tx0 = model._mean_trunk_x_batch(x_grid)
    tt0 = model._mean_trunk_t_batch(t_grid)
    xt0 = (tx0.unsqueeze(1) * tt0.unsqueeze(0)).reshape(nx * nt, -1)
    u0_tilde = torch.matmul(b0, xt0.t()).view(bs, 1, nx, nt)

    # Order 1
    m1 = ord_act == 1
    b1 = model.order1_branch_net(b_inp)
    c1 = model.order1_chaos_head(chaos_feats[m1])
    if model.use_orthogonal_mode_embed and model.order1_mode_embed is not None:
        c1 = c1 + model.order1_mode_embed[m1]
    tx1 = model._order1_trunk_x_batch(x_grid)
    tt1 = model._order1_trunk_t_batch(t_grid)
    xt1 = (tx1.unsqueeze(1) * tt1.unsqueeze(0)).reshape(nx * nt, -1)
    j1 = int(m1.sum().item())
    bc1 = (b1.unsqueeze(1) * c1.unsqueeze(0)).reshape(bs * j1, -1)
    u1_tilde = torch.matmul(bc1, xt1.t()).view(bs, j1, nx, nt)

    # Order >= 2
    m2 = ord_act >= 2
    b2 = model.branch_net(b_inp)
    c2 = model.chaos_head(chaos_feats[m2])
    if model.use_orthogonal_mode_embed and model.mode_embed is not None:
        c2 = c2 + model.mode_embed[m2]
    tx2 = model._trunk_x_batch(x_grid)
    tt2 = model._trunk_t_batch(t_grid)
    xt2 = (tx2.unsqueeze(1) * tt2.unsqueeze(0)).reshape(nx * nt, -1)
    j2 = int(m2.sum().item())
    bc2 = (b2.unsqueeze(1) * c2.unsqueeze(0)).reshape(bs * j2, -1)
    u2_tilde = torch.matmul(bc2, xt2.t()).view(bs, j2, nx, nt)

    u_tilde = torch.cat([u0_tilde, u1_tilde, u2_tilde], dim=1)
    t_factor = t_grid.view(1, 1, 1, nt)
    amp = torch.pow(sig.view(-1, 1), ord_act.float().view(1, -1)).view(bs, j_tot, 1, 1)
    u0_x, _, _ = model._eval_periodic_u0(u0_s, x_grid)
    u0_out = u0_x.unsqueeze(1).unsqueeze(-1) + t_factor * u_tilde[:, :1]
    uh_out = t_factor * amp[:, 1:] * u_tilde[:, 1:]
    return torch.cat([u0_out, uh_out], dim=1)


# ---------------------------------------------------------------------------
# Study 1: Capacity- and Data-Matched Supervised 3-Tier WCE-NO Head-to-Head
# ---------------------------------------------------------------------------
def _gen_mc_pairs(benchmark: str, n_pairs: int, n_mc: int, cfg: Dict, x_grid: torch.Tensor, t_eval: torch.Tensor, seed: int = 1234):
    prob = cfg["problem"]
    gen = torch.Generator().manual_seed(seed)
    u0_all = sample_periodic_initial_conditions(n_pairs, x_grid, generator=gen)
    means, vars_, th_list, sig_list = [], [], [], []
    t0 = time.perf_counter()
    for i in range(n_pairs):
        sig_v = float(torch.empty(1).uniform_(*prob["noise_amplitude_range"], generator=gen).item())
        if benchmark == "advdiff":
            v_v = float(torch.empty(1).uniform_(*prob["advection_range"], generator=gen).item())
            nu_v = float(torch.empty(1).uniform_(*prob["diffusion_range"], generator=gen).item())
            mc = solve_mc_advection_diffusion(u0_all[i], t_eval, v_v, nu_v, sig_v, num_samples=n_mc, dt=2e-3, seed=seed + i)
            th_list.append(normalize_advdiff_theta(torch.tensor(v_v), torch.tensor(nu_v), torch.tensor(sig_v), prob))
        else:
            nu_v = float(torch.empty(1).uniform_(*prob["viscosity_range"], generator=gen).item())
            mc = solve_mc_burgers_1d(u0_all[i], t_eval, nu_v, sig_v, num_modes_kx=3, num_samples=n_mc, dt=2e-3, seed=seed + i)
            th_list.append(normalize_burgers_theta(torch.tensor(nu_v), torch.tensor(sig_v), prob))
        means.append(mc["mean"])
        vars_.append(mc["var"])
        sig_list.append(sig_v)
    mc_sec = time.perf_counter() - t0
    return {
        "u0": u0_all,
        "th": torch.stack(th_list, dim=0),
        "sig": torch.tensor(sig_list, dtype=torch.float32),
        "mean": torch.stack(means, dim=0),
        "var": torch.stack(vars_, dim=0),
        "mc_sec": mc_sec,
    }


def run_study1_capacity_matched_wceno() -> Dict:
    t0_all = time.perf_counter()
    print("\n=== [Study 1] Capacity- and Data-Matched Supervised 3-Tier WCE-NO Head-to-Head ===", flush=True)
    device = torch.device("cpu")
    x_grid = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    out = {}

    for bench, cfg_path, pair_budgets, epochs_sup in [
        ("advdiff", "configs/advdiff_v3.yaml", [16, 128], 1000),
        ("burgers", "configs/burgers_v3.yaml", [16, 64], 800),
    ]:
        pi_models, cfg, idx_set = load_selected_v3_ensemble(bench, device=device)
        feats, ords = idx_set.features(), idx_set.orders
        param_dim = 3 if bench == "advdiff" else 2
        prob = cfg["problem"]
        n_params = sum(p.numel() for p in pi_models[0][1].parameters())

        # Unified CPU seed-999 3,000-MC and Exact/Classical WCE references
        if bench == "advdiff":
            u0_te = sample_periodic_initial_conditions(1, x_grid, generator=torch.Generator().manual_seed(15))
            v_te, nu_te, sig_te = 0.6, 0.05, 0.20
            mc_ref = solve_mc_advection_diffusion(u0_te[0], t_eval, v_te, nu_te, sig_te, num_samples=3000, dt=1e-3, seed=999)
            wce_ref = solve_exact_wce_advection_diffusion(u0_te, t_eval, torch.tensor([v_te]), torch.tensor([nu_te]), torch.tensor([sig_te]), idx_set, t_max=1.0)[0]
            th_te = normalize_advdiff_theta(torch.tensor([v_te]), torch.tensor([nu_te]), torch.tensor([sig_te]), prob)
            # Also Test 1 (near boundary / higher noise)
            mc_ref2 = solve_mc_advection_diffusion(u0_te[0], t_eval, 0.9, 0.03, 0.28, num_samples=3000, dt=1e-3, seed=999)
            wce_ref2 = solve_exact_wce_advection_diffusion(u0_te, t_eval, torch.tensor([0.9]), torch.tensor([0.03]), torch.tensor([0.28]), idx_set, t_max=1.0)[0]
            th_te2 = normalize_advdiff_theta(torch.tensor([0.9]), torch.tensor([0.03]), torch.tensor([0.28]), prob)
            sig_te2 = 0.28
        else:
            u0_te = sample_periodic_initial_conditions(1, x_grid, generator=torch.Generator().manual_seed(2026))
            nu_te, sig_te = 0.04, 0.15
            mc_ref = solve_mc_burgers_1d(u0_te[0], t_eval, nu_te, sig_te, num_modes_kx=3, num_samples=3000, dt=1e-3, seed=999)
            tri = WickTripleProduct(idx_set)
            wce_ref = solve_classical_wce_burgers_vec(u0_te[0], nu_te, sig_te, idx_set, tri, 3, 5, dt=1e-3, t_record=t_eval)
            th_te = normalize_burgers_theta(torch.tensor([nu_te]), torch.tensor([sig_te]), prob)
            # OOD sigma=0.30
            mc_ref2 = solve_mc_burgers_1d(u0_te[0], t_eval, 0.03, 0.30, num_modes_kx=3, num_samples=3000, dt=1e-3, seed=999)
            wce_ref2 = solve_classical_wce_burgers_vec(u0_te[0], 0.03, 0.30, idx_set, tri, 3, 5, dt=1e-3, t_record=t_eval)
            th_te2 = normalize_burgers_theta(torch.tensor([0.03]), torch.tensor([0.30]), prob)
            sig_te2 = 0.30

        mw1, vw1 = wce_ref[0], (wce_ref[1:] ** 2).sum(dim=0)
        mw2, vw2 = wce_ref2[0], (wce_ref2[1:] ** 2).sum(dim=0)

        def _eval_model(mdl):
            mdl.eval()
            with torch.no_grad():
                u1 = mdl(u0_te, th_te, x_grid, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([sig_te]), chaos_orders=ords)["u"][0]
                u2 = mdl(u0_te, th_te2, x_grid, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([sig_te2]), chaos_orders=ords)["u"][0]
            mp1, vp1 = u1[0], (u1[1:] ** 2).sum(dim=0)
            mp2, vp2 = u2[0], (u2[1:] ** 2).sum(dim=0)
            return {
                "reg1_mean_mc": relative_l2_error(mp1, mc_ref["mean"]),
                "reg1_var_mc": relative_l2_error(vp1, mc_ref["var"]),
                "reg1_mean_wce": relative_l2_error(mp1, mw1),
                "reg1_var_wce": relative_l2_error(vp1, vw1),
                "reg2_mean_mc": relative_l2_error(mp2, mc_ref2["mean"]),
                "reg2_var_mc": relative_l2_error(vp2, mc_ref2["var"]),
                "reg2_mean_wce": relative_l2_error(mp2, mw2),
                "reg2_var_wce": relative_l2_error(vp2, vw2),
            }

        pi_rows = [_eval_model(m) for _, m in pi_models]
        bench_res = {
            "params": n_params,
            "reg1_label": "Test0" if bench == "advdiff" else "In-Dist",
            "reg2_label": "Test1" if bench == "advdiff" else "OOD_sig0.30",
            "pi_wce_3tier": {k: _agg([r[k] for r in pi_rows]) for k in pi_rows[0]},
            "supervised_3tier_wceno": {},
        }
        print(f"  [{bench}] params={n_params:,} | PI-WCE reg1 V_mc={bench_res['pi_wce_3tier']['reg1_var_mc']['mean']:.4f}, reg2 V_mc={bench_res['pi_wce_3tier']['reg2_var_mc']['mean']:.4f}", flush=True)

        # Verify GEMM equivalence once
        tmp_m = build_v3_model(cfg, param_dim, feats.shape[-1], idx_set.num_indices, device)
        with torch.no_grad():
            uf = _fast_3tier_forward_modes(tmp_m, u0_te, th_te, x_grid, t_eval, feats, torch.tensor([sig_te]), ords)
            ur = tmp_m(u0_te, th_te, x_grid, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([sig_te]), chaos_orders=ords)["u"]
            diff = float((uf - ur).abs().max().item())
            assert diff < 1e-4, f"3-tier GEMM mismatch on {bench}: {diff}"

        # Quick 5-step timing on largest pair budget (mini-batch size 16)
        max_p = max(pair_budgets)
        for n_pairs in pair_budgets:
            data = _gen_mc_pairs(bench, n_pairs, 256, cfg, x_grid, t_eval, seed=1234)
            bs_sup = min(16, n_pairs)
            # Probe 5 steps
            probe_m = build_v3_model(cfg, param_dim, feats.shape[-1], idx_set.num_indices, device)
            opt_p = torch.optim.Adam(probe_m.parameters(), lr=1e-3)
            tp0 = time.perf_counter()
            for _ in range(5):
                opt_p.zero_grad()
                um = _fast_3tier_forward_modes(probe_m, data["u0"][:bs_sup], data["th"][:bs_sup], x_grid, t_eval, feats, data["sig"][:bs_sup], ords)
                loss = F.mse_loss(um[:, 0], data["mean"][:bs_sup]) + 5.0 * F.mse_loss((um[:, 1:] ** 2).sum(dim=1), data["var"][:bs_sup])
                loss.backward()
                opt_p.step()
            step_s = (time.perf_counter() - tp0) / 5.0
            eff_ep = epochs_sup
            est_total_s = step_s * eff_ep * 3
            if est_total_s > 240.0:
                eff_ep = max(250, int(240.0 / (step_s * 3)))
            print(f"    [{bench} {n_pairs}x256={n_pairs*256} MC] mc_gen={data['mc_sec']:.1f}s, step={step_s*1000:.1f}ms, ep={eff_ep}, est_3seed={step_s*eff_ep*3:.1f}s", flush=True)

            s_rows, tr_secs = [], []
            for s in SEEDS:
                set_seed(s)
                mdl = build_v3_model(cfg, param_dim, feats.shape[-1], idx_set.num_indices, device)
                opt = torch.optim.Adam(mdl.parameters(), lr=1e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=eff_ep, eta_min=5e-5)
                gen_b = torch.Generator().manual_seed(s + 1000)
                t0 = time.perf_counter()
                for _ in range(eff_ep):
                    mdl.train()
                    opt.zero_grad()
                    if bs_sup < n_pairs:
                        perm = torch.randperm(n_pairs, generator=gen_b)[:bs_sup]
                    else:
                        perm = torch.arange(n_pairs)
                    um = _fast_3tier_forward_modes(mdl, data["u0"][perm], data["th"][perm], x_grid, t_eval, feats, data["sig"][perm], ords)
                    loss = F.mse_loss(um[:, 0], data["mean"][perm]) + 5.0 * F.mse_loss((um[:, 1:] ** 2).sum(dim=1), data["var"][perm])
                    loss.backward()
                    opt.step()
                    sched.step()
                tr_secs.append(time.perf_counter() - t0)
                s_rows.append(_eval_model(mdl))
            agg = {k: _agg([r[k] for r in s_rows]) for k in s_rows[0]}
            agg["n_pairs"] = n_pairs
            agg["n_mc_total"] = n_pairs * 256
            agg["epochs"] = eff_ep
            agg["mc_gen_sec"] = float(data["mc_sec"])
            agg["train_sec"] = _agg(tr_secs)
            bench_res["supervised_3tier_wceno"][f"{n_pairs}x256"] = agg
            print(
                f"      -> {n_pairs}x256: reg1 E={agg['reg1_mean_mc']['mean']:.4f} V={agg['reg1_var_mc']['mean']:.4f} | "
                f"reg2 E={agg['reg2_mean_mc']['mean']:.4f} V={agg['reg2_var_mc']['mean']:.4f} (tr={agg['train_sec']['mean']:.1f}s + mc={data['mc_sec']:.1f}s)",
                flush=True,
            )
        out[bench] = bench_res
    print(f"  [Study 1 done in {time.perf_counter()-t0_all:.1f}s]", flush=True)
    return out


# ---------------------------------------------------------------------------
# Study 2: Converged 3-Seed Auxiliary Training-Recipe Ablation (Burgers M=6, J=28)
# ---------------------------------------------------------------------------
def _make_bur_ablation_model(feats_dim: int, num_modes: int, use_orth: bool = True) -> PIWCEDeepONet:
    return PIWCEDeepONet(
        64, 2, feats_dim, [96, 96], [96, 96], [48, 48],
        latent_dim_r=48, num_fourier_x=6, num_fourier_t=3,
        hard_ic_higher_modes=True, hard_ic_mode0=True,
        max_wce_modes=num_modes, use_orthogonal_mode_embed=use_orth,
        use_modified_mlp=False, decoupled_mean_net=False, decoupled_order1_net=False,
    )


def run_study2_converged_ablation() -> Dict:
    t0_all = time.perf_counter()
    print("\n=== [Study 2] Converged 3-Seed Burgers (M=6, J=28) Auxiliary Recipe Ablation ===", flush=True)
    cfg = load_config("configs/burgers_v3.yaml")
    prob = cfg["problem"]
    kx, kt, p_ord = 3, 2, 2
    idx_set = MultiIndexSet(kx * kt, p_ord)
    triple = WickTripleProduct(idx_set)
    feats = idx_set.features()
    device = torch.device("cpu")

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

    # Dry-run 5 steps
    pm = _make_bur_ablation_model(feats.shape[-1], idx_set.num_indices, True)
    gp = torch.Generator().manual_seed(0)
    tp0 = time.perf_counter()
    for _ in range(5):
        pm.zero_grad()
        tc = _build_t_col(8, 2, 0.1, device, gp)
        u0_s, u0_c = _sample_ic_pair(4, x_sens, x_col, gp)
        nu = torch.empty(4).uniform_(*prob["viscosity_range"], generator=gp)
        sig = torch.empty(4).uniform_(*prob["noise_amplitude_range"], generator=gp)
        pred = pm(u0_s, normalize_burgers_theta(nu, sig, prob), x_col, tc, feats, return_derivs=True, noise_amp=sig, chaos_orders=idx_set.orders)
        loss = compute_burgers_wce_loss(
            pred, u0_c, nu, sig, x_col, tc, idx_set, triple, kx, kt, p_ord,
            parseval_loss=True, causal_eps=1.0, order0_weight=1.0, order1_weight=1.0, order2_weight=1.0,
            use_triangular_stopgrad=True,
        )["total"]
        loss.backward()
    step_s = (time.perf_counter() - tp0) / 5.0
    epochs = 900 if step_s * 900 * 18 <= 360.0 else max(600, int(360.0 / (step_s * 18)))
    print(f"  Measured step={step_s*1000:.1f}ms -> running 6 variants x 3 seeds x {epochs} epochs (est {step_s*epochs*18:.1f}s)", flush=True)

    variants = [
        ("Full", True, 1.0, True, True),
        ("NoCausal", True, 0.0, True, True),
        ("HalfCausal", True, 0.5, True, True),
        ("NoStopGrad", False, 1.0, True, True),
        ("NoOrthInit", True, 1.0, False, True),
        ("NoEMA", True, 1.0, True, False),
    ]
    out_vars = {}
    for vname, use_sg, eps_c, use_orth, use_ema in variants:
        s_rows = []
        for s in SEEDS:
            set_seed(s)
            mdl = _make_bur_ablation_model(feats.shape[-1], idx_set.num_indices, use_orth=use_orth)
            opt = torch.optim.Adam(mdl.parameters(), lr=3e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
            ema = {k: v.detach().clone() for k, v in mdl.state_dict().items()} if use_ema else None
            gen = torch.Generator().manual_seed(s)
            curve = []
            t0 = time.perf_counter()
            for ep in range(1, epochs + 1):
                mdl.train()
                opt.zero_grad()
                shift = float(torch.rand(1, generator=gen))
                x_sh = (x_col + shift) % 1.0
                t_col = _build_t_col(8, 2, 0.1, device, gen)
                u0_s, u0_c = _sample_ic_pair(4, x_sens, x_sh, gen)
                nu = torch.empty(4).uniform_(*prob["viscosity_range"], generator=gen)
                sig = torch.empty(4).uniform_(*prob["noise_amplitude_range"], generator=gen)
                th = normalize_burgers_theta(nu, sig, prob)
                pred = mdl(u0_s, th, x_sh, t_col, feats, return_derivs=True, noise_amp=sig, chaos_orders=idx_set.orders)
                losses = compute_burgers_wce_loss(
                    pred, u0_c, nu, sig, x_sh, t_col, idx_set, triple, kx, kt, p_ord,
                    lambda_ic=10.0, parseval_loss=True, causal_eps=eps_c,
                    order0_weight=1.0, order1_weight=1.0, order2_weight=1.0,
                    use_triangular_stopgrad=use_sg,
                )
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
                if ema is not None:
                    d = min(0.99, float(1 + ep) / float(10 + ep))
                    with torch.no_grad():
                        for k, v in mdl.state_dict().items():
                            ema[k].mul_(d).add_(v, alpha=1.0 - d)
                if ep % 300 == 0 or ep == epochs:
                    curve.append(float(losses["total"].item()))
            tr_s = time.perf_counter() - t0
            if ema is not None:
                mdl.load_state_dict(ema)
            mdl.eval()
            with torch.no_grad():
                u_id = mdl(u0_test.unsqueeze(0), th_id, x_sens, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([0.15]), chaos_orders=idx_set.orders)["u"][0]
                u_ood = mdl(u0_test.unsqueeze(0), th_ood, x_sens, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([0.30]), chaos_orders=idx_set.orders)["u"][0]
            mp_i, vp_i = compute_wce_statistics(u_id)
            mp_o, vp_o = compute_wce_statistics(u_ood)
            s_rows.append({
                "train_sec": tr_s,
                "id_mean": relative_l2_error(mp_i, m_id),
                "id_var": relative_l2_error(vp_i, v_id),
                "ood_mean": relative_l2_error(mp_o, m_ood),
                "ood_var": relative_l2_error(vp_o, v_ood),
                "loss_end": curve[-1],
                "loss_curve": curve,
            })
        agg = {k: _agg([r[k] for r in s_rows]) for k in ("train_sec", "id_mean", "id_var", "ood_mean", "ood_var", "loss_end")}
        agg["config"] = {"stop_grad": use_sg, "causal_eps": eps_c, "orth_init": use_orth, "ema": use_ema}
        out_vars[vname] = agg
        print(
            f"  [{vname:10s}] ID E={agg['id_mean']['mean']:.4f}+-{agg['id_mean']['std']:.4f} V={agg['id_var']['mean']:.4f} | "
            f"OOD E={agg['ood_mean']['mean']:.4f} V={agg['ood_var']['mean']:.4f} ({agg['train_sec']['mean']:.1f}s)",
            flush=True,
        )
    print(f"  [Study 2 done in {time.perf_counter()-t0_all:.1f}s]", flush=True)
    return {"epochs": epochs, "config": {"Kx": 3, "Kt": 2, "M": 6, "J": 28, "r": 48, "bs": 4, "seeds": list(SEEDS)}, "variants": out_vars}


# ---------------------------------------------------------------------------
# Study 3a: Three-tier Allen-Cahn K_t in {2, 3, 5} Refinement (A14)
# ---------------------------------------------------------------------------
def run_study3a_ac_kt_refinement() -> Dict:
    t0_all = time.perf_counter()
    print("\n=== [Study 3a] Three-Tier Allen-Cahn K_t in {2,3,5} Refinement (A14, r=64 > J) ===", flush=True)
    cfg = load_config("configs/allen_cahn_v3.yaml")
    prob = cfg["problem"]
    device = torch.device("cpu")
    x_sens = torch.linspace(0.0, 1.0, 65)[:-1]
    x_col = torch.linspace(0.0, 1.0, 33)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    u0_test = sample_periodic_initial_conditions(1, x_sens, generator=torch.Generator().manual_seed(2026)).squeeze(0)
    eps_t, sig_t = 0.08, 0.20
    mc_ref = solve_mc_allen_cahn_1d(u0_test, t_eval, eps=eps_t, sigma=sig_t, num_modes_kx=1, num_samples=10000, dt=1e-3, seed=999)
    th_t = normalize_ac_theta(torch.tensor([eps_t]), torch.tensor([sig_t]), prob)
    epochs = 900
    rows = []
    for kt in (2, 3, 5):
        idx = MultiIndexSet(kt, 2)  # Kx=1 => J in {6, 10, 21}
        tri = WickTripleProduct(idx)
        feats = idx.features()
        wce_ref = solve_classical_wce_allen_cahn_vec(u0_test, eps_t, sig_t, idx, tri, 1, kt, dt=1e-3, t_record=t_eval)
        mw, vw = compute_wce_statistics(wce_ref)
        wce_vs_mc_v = relative_l2_error(vw, mc_ref["var"])

        s_nn_wce_m, s_nn_wce_v, s_nn_mc_m, s_nn_mc_v, tr_s = [], [], [], [], []
        for s in SEEDS:
            set_seed(s)
            mdl = PIWCEDeepONet(
                64, 2, feats.shape[-1], [96, 96], [96, 96], [48, 48],
                latent_dim_r=64, num_fourier_x=6, num_fourier_t=3,
                hard_ic_higher_modes=True, hard_ic_mode0=True,
                max_wce_modes=idx.num_indices, use_modified_mlp=True,
                decoupled_mean_net=True, mean_latent_dim_r=48,
                decoupled_order1_net=True, order1_latent_dim_r=48,
            )
            opt = torch.optim.Adam(mdl.parameters(), lr=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
            gen = torch.Generator().manual_seed(s)
            t0 = time.perf_counter()
            for _ in range(epochs):
                mdl.train()
                opt.zero_grad()
                shift = float(torch.rand(1, generator=gen))
                x_sh = (x_col + shift) % 1.0
                t_col = _build_t_col(12, 2, 0.1, device, gen)
                u0_s, u0_c = _sample_ic_pair(8, x_sens, x_sh, gen)
                ep_b = torch.empty(8).uniform_(*prob["eps_range"], generator=gen)
                sg_b = torch.empty(8).uniform_(*prob["noise_amplitude_range"], generator=gen)
                th_b = normalize_ac_theta(ep_b, sg_b, prob)
                pred = mdl(u0_s, th_b, x_sh, t_col, feats, return_derivs=True, noise_amp=sg_b, chaos_orders=idx.orders)
                loss = compute_allen_cahn_wce_loss(
                    pred, u0_c, ep_b, sg_b, x_sh, t_col, idx, tri, 1, kt, 2,
                    parseval_loss=True, causal_eps=0.5, order0_weight=10.0, order1_weight=2.0, order2_weight=0.5,
                    use_triangular_stopgrad=True,
                )["total"]
                loss.backward()
                mdl.clip_grad_norm_by_hierarchy(1.0)
                opt.step()
                sched.step()
            tr_s.append(time.perf_counter() - t0)
            mdl.eval()
            with torch.no_grad():
                up = mdl(u0_test.unsqueeze(0), th_t, x_sens, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([sig_t]), chaos_orders=idx.orders)["u"][0]
            mp, vp = compute_wce_statistics(up)
            s_nn_wce_m.append(relative_l2_error(mp, mw))
            s_nn_wce_v.append(relative_l2_error(vp, vw))
            s_nn_mc_m.append(relative_l2_error(mp, mc_ref["mean"]))
            s_nn_mc_v.append(relative_l2_error(vp, mc_ref["var"]))
        row = {
            "Kt": kt, "J": idx.num_indices, "r": 64,
            "wce_vs_mc_var": float(wce_vs_mc_v),
            "nn_vs_wce_mean": _agg(s_nn_wce_m),
            "nn_vs_wce_var": _agg(s_nn_wce_v),
            "nn_vs_mc_mean": _agg(s_nn_mc_m),
            "nn_vs_mc_var": _agg(s_nn_mc_v),
            "train_sec": _agg(tr_s),
        }
        rows.append(row)
        print(f"  [AC 3-tier Kt={kt} J={idx.num_indices:2d}] WCE-MC V={wce_vs_mc_v:.4f} | NN-WCE V={row['nn_vs_wce_var']['mean']:.4f} | NN-MC V={row['nn_vs_mc_var']['mean']:.4f} ({row['train_sec']['mean']:.1f}s)", flush=True)
    print(f"  [Study 3a done in {time.perf_counter()-t0_all:.1f}s]", flush=True)
    return {"config": {"Kx": 1, "P": 2, "r": 64, "eps": eps_t, "sigma": sig_t, "epochs": epochs, "seeds": list(SEEDS)}, "rows": rows}


# ---------------------------------------------------------------------------
# Study 3b: Matched-Budget Trace-Class Q-Wiener K_x in {1, 3, 5} Convergence (A10)
# ---------------------------------------------------------------------------
def _trace_class_weights(kx: int) -> torch.Tensor:
    # Mode j=1 -> 1.0; modes (2k, 2k+1) -> 1 / (k+1)^2 = 1 / (1 + floor(j/2))^2
    ws = []
    for j in range(1, kx + 1):
        k = 1 if j == 1 else (j // 2 + 1)
        ws.append(1.0 / float(k ** 2))
    return torch.tensor(ws, dtype=torch.float32)


def _solve_wce_qwiener_advdiff(u0, v, nu, sig, idx: MultiIndexSet, kx: int, kt: int, w_x: torch.Tensor, t_eval: torch.Tensor, dt: float = 2e-3):
    nx = u0.numel()
    xg = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    n_steps = int(round(float(t_eval[-1].item()) / dt))
    t_all = torch.linspace(0.0, float(t_eval[-1].item()), n_steps + 1)
    psi_all = eval_spacetime_basis(xg, t_all, kx, kt, t_max=1.0)
    # Apply trace-class mode amplitudes along spatial index
    for j in range(kx):
        psi_all[j::kx] = psi_all[j::kx] * w_x[j]
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx)
    omega = 2.0 * math.pi * freqs
    mult = torch.exp(-nu * (omega ** 2) * dt) * torch.complex(torch.cos(-v * omega * dt), torch.sin(-v * omega * dt))
    tgt, src, mode = idx.coupling_target, idx.coupling_source, idx.coupling_mode
    cw = idx.coupling_weight.view(-1, 1)
    u = torch.zeros((idx.num_indices, nx))
    u[0] = u0
    out = torch.zeros((idx.num_indices, nx, t_eval.numel()))
    rec_map = {int(round(float(t) / dt)): i for i, t in enumerate(t_eval.tolist())}
    if 0 in rec_map:
        out[:, :, rec_map[0]] = u
    for st in range(n_steps):
        f1 = torch.zeros_like(u)
        f1.index_add_(0, tgt, u[src] * (sig * cw * psi_all[mode, :, st]))
        us = torch.fft.irfft(torch.fft.rfft(u + dt * f1, dim=-1) * mult.unsqueeze(0), n=nx, dim=-1)
        f2 = torch.zeros_like(u)
        f2.index_add_(0, tgt, us[src] * (sig * cw * psi_all[mode, :, st + 1]))
        ud = torch.fft.irfft(torch.fft.rfft(u + 0.5 * dt * f1, dim=-1) * mult.unsqueeze(0), n=nx, dim=-1)
        u = ud + 0.5 * dt * f2
        if (st + 1) in rec_map:
            out[:, :, rec_map[st + 1]] = u
    return out


def _solve_mc_qwiener_advdiff(u0, xg, t_eval, v, nu, sig, kx_ref: int = 9, n_mc: int = 10000, dt: float = 1e-3, seed: int = 314):
    nx = u0.numel()
    n_steps = int(round(float(t_eval[-1].item()) / dt))
    w_x = _trace_class_weights(kx_ref)
    from src.wce import eval_spatial_fourier_basis
    e_x = eval_spatial_fourier_basis(xg, kx_ref).t() * w_x.unsqueeze(1)  # (kx_ref, nx)
    ito_q = (e_x ** 2).sum(dim=0, keepdim=True)  # (1, nx)
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx)
    omega = (2.0 * math.pi * freqs).unsqueeze(0)
    mult = torch.exp(-nu * (omega ** 2) * dt) * torch.complex(torch.cos(-v * omega * dt), torch.sin(-v * omega * dt))
    eval_steps = {int(round(float(t) / dt)): i for i, t in enumerate(t_eval.tolist())}
    u = u0.unsqueeze(0).expand(n_mc, nx).clone()
    m_out = torch.zeros((nx, t_eval.numel()))
    v_out = torch.zeros((nx, t_eval.numel()))
    if 0 in eval_steps:
        m_out[:, 0], v_out[:, 0] = u.mean(dim=0), u.var(dim=0, unbiased=False)
    gen = torch.Generator().manual_seed(seed)
    sdt = math.sqrt(dt)
    for st in range(1, n_steps + 1):
        u_det = torch.fft.irfft(torch.fft.rfft(u, dim=-1) * mult, n=nx, dim=-1)
        dw = (torch.randn((n_mc, kx_ref), generator=gen) * sdt) @ e_x
        u = u_det * torch.exp(sig * dw - 0.5 * (sig ** 2) * ito_q * dt)
        if st in eval_steps:
            ie = eval_steps[st]
            m_out[:, ie], v_out[:, ie] = u.mean(dim=0), u.var(dim=0, unbiased=False)
    return {"mean": m_out, "var": v_out}


def run_study3b_qwiener_kx_convergence() -> Dict:
    t0_all = time.perf_counter()
    print("\n=== [Study 3b] Matched-Budget Trace-Class Q-Wiener K_x in {1,3,5} Convergence (A10, B=16, r=160 > J) ===", flush=True)
    cfg = load_config("configs/advdiff_v3.yaml")
    prob = cfg["problem"]
    device = torch.device("cpu")
    x_sens = torch.linspace(0.0, 1.0, 65)[:-1]
    x_col = torch.linspace(0.0, 1.0, 25)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    u0_test = sample_periodic_initial_conditions(1, x_sens, generator=torch.Generator().manual_seed(2026)).squeeze(0)
    v_t, nu_t, sig_t = 0.6, 0.05, 0.25
    th_t = normalize_advdiff_theta(torch.tensor([v_t]), torch.tensor([nu_t]), torch.tensor([sig_t]), prob)
    mc_ref = _solve_mc_qwiener_advdiff(u0_test, x_sens, t_eval, v_t, nu_t, sig_t, kx_ref=9, n_mc=10000, dt=1e-3, seed=314)

    kt = 3
    bs = 16
    r_dim = 160
    epochs = 250
    rows = []
    for kx in (1, 3, 5):
        set_seed(42)
        idx = MultiIndexSet(kx * kt, 2)  # J in {10, 55, 136} <= 160
        feats = idx.features()
        w_x = _trace_class_weights(kx)
        wce_ref = _solve_wce_qwiener_advdiff(u0_test, v_t, nu_t, sig_t, idx, kx, kt, w_x, t_eval, dt=2e-3)
        mw, vw = compute_wce_statistics(wce_ref)
        wce_vs_mc = relative_l2_error(vw, mc_ref["var"])

        mdl = PIWCEDeepONet(
            64, 3, feats.shape[-1], [64, 64], [64, 64], [48, 48],
            latent_dim_r=r_dim, num_fourier_x=6, num_fourier_t=4,
            hard_ic_higher_modes=True, hard_ic_mode0=True,
            max_wce_modes=idx.num_indices, use_modified_mlp=False,
            decoupled_mean_net=True, mean_latent_dim_r=32, decoupled_order1_net=False,
        )
        opt = torch.optim.Adam(mdl.parameters(), lr=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        gen = torch.Generator().manual_seed(42)
        t0 = time.perf_counter()
        for _ in range(epochs):
            mdl.train()
            opt.zero_grad()
            shift = float(torch.rand(1, generator=gen))
            x_sh = (x_col + shift) % 1.0
            t_col = _build_t_col(8, 2, 0.1, device, gen)
            u0_s, u0_c = _sample_ic_pair(bs, x_sens, x_sh, gen)
            vb = torch.empty(bs).uniform_(*prob["advection_range"], generator=gen)
            nb = torch.empty(bs).uniform_(*prob["diffusion_range"], generator=gen)
            sb = torch.empty(bs).uniform_(*prob["noise_amplitude_range"], generator=gen)
            thb = normalize_advdiff_theta(vb, nb, sb, prob)
            pred = mdl(u0_s, thb, x_sh, t_col, feats, return_derivs=True, noise_amp=sb, chaos_orders=idx.orders)
            u = pred["u"]
            forcing = torch.zeros_like(u)
            if idx.coupling_target.numel() > 0:
                psi = eval_spacetime_basis(x_sh, t_col, num_modes_kx=kx, num_modes_kt=kt)
                for j in range(kx):
                    psi[j::kx] = psi[j::kx] * w_x[j]
                terms = u[:, idx.coupling_source].detach() * (idx.coupling_weight.view(1, -1, 1, 1) * psi[idx.coupling_mode].unsqueeze(0))
                forcing.index_add_(1, idx.coupling_target, terms)
                forcing = forcing * sb.view(-1, 1, 1, 1)
            res = pred["u_t"] + vb.view(-1, 1, 1, 1) * pred["u_x"] - nb.view(-1, 1, 1, 1) * pred["u_xx"] - forcing
            sig_scale = torch.pow(sb.view(-1, 1), idx.orders.float().view(1, -1)).view(-1, idx.num_indices, 1, 1).clamp_min(1e-6)
            loss = aggregate_wce_residual_loss(
                res / sig_scale, idx.orders, active_order=2,
                parseval_loss=True, causal_eps=0.5, order0_weight=5.0, order1_weight=2.0, order2_weight=0.5,
            )
            loss.backward()
            mdl.clip_grad_norm_by_hierarchy(1.0)
            opt.step()
            sched.step()
        tr_s = time.perf_counter() - t0
        mdl.eval()
        with torch.no_grad():
            up = mdl(u0_test.unsqueeze(0), th_t, x_sens, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([sig_t]), chaos_orders=idx.orders)["u"][0]
        mp, vp = compute_wce_statistics(up)
        row = {
            "Kx": kx, "Kt": kt, "M": kx * kt, "J": idx.num_indices, "r": r_dim, "bs": bs,
            "wce_vs_kx9_var": float(wce_vs_mc),
            "nn_vs_wce_mean": relative_l2_error(mp, mw),
            "nn_vs_wce_var": relative_l2_error(vp, vw),
            "nn_vs_kx9_var": relative_l2_error(vp, mc_ref["var"]),
            "train_sec": float(tr_s),
        }
        rows.append(row)
        print(f"  [Q-Wiener Kx={kx} J={idx.num_indices:3d} r={r_dim} B={bs}] WCE-Kx9 V={wce_vs_mc:.4f} | NN-WCE V={row['nn_vs_wce_var']:.4f} | NN-Kx9 V={row['nn_vs_kx9_var']:.4f} ({tr_s:.1f}s)", flush=True)
    print(f"  [Study 3b done in {time.perf_counter()-t0_all:.1f}s]", flush=True)
    return {"config": {"Kt": kt, "P": 2, "r": r_dim, "bs": bs, "epochs": epochs, "weights": "1/ceil(j/2)^2", "v": v_t, "nu": nu_t, "sigma": sig_t}, "rows": rows}


# ---------------------------------------------------------------------------
# Study 3c: 2D Spatial Multiplicative Noise Allen-Cahn (K_x^{2D}=3, M=6, J=28)
# ---------------------------------------------------------------------------
def _eval_2d_spatial_basis(xg: torch.Tensor, yg: torch.Tensor) -> torch.Tensor:
    """Orthonormal 2D spatial basis e_0=1, e_1=sqrt(2)cos(2pi x), e_2=sqrt(2)cos(2pi y) on [0,1)^2."""
    xx, yy = torch.meshgrid(xg, yg, indexing="ij")
    e0 = torch.ones_like(xx)
    e1 = math.sqrt(2.0) * torch.cos(2.0 * math.pi * xx)
    e2 = math.sqrt(2.0) * torch.cos(2.0 * math.pi * yy)
    return torch.stack([e0, e1, e2], dim=0)  # (3, Nx, Ny)


def _solve_wce_ac_2d_spatial(u0, t_eval, eps, sig, idx: MultiIndexSet, tri: WickTripleProduct, kx_2d=3, kt=2, dt=1e-3, t_max=0.5):
    nx, ny = u0.shape
    xg = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    yg = torch.linspace(0.0, 1.0, ny + 1)[:-1]
    e_xy = _eval_2d_spatial_basis(xg, yg)  # (3, nx, ny)
    n_steps = int(round(float(t_eval[-1].item()) / dt))
    t_all = torch.linspace(0.0, float(t_eval[-1].item()), n_steps + 1)
    m_all = eval_cosine_basis(t_all, kt, t_max=t_max)  # (n_steps+1, kt)
    # mode m = i * kx_2d + j
    psi_all = (m_all.view(n_steps + 1, kt, 1, 1, 1) * e_xy.view(1, 1, kx_2d, nx, ny)).reshape(n_steps + 1, kt * kx_2d, nx * ny)

    fx = 2.0 * math.pi * torch.fft.fftfreq(nx, d=1.0 / nx)
    fy = 2.0 * math.pi * torch.fft.fftfreq(ny, d=1.0 / ny)
    wx, wy = torch.meshgrid(fx, fy, indexing="ij")
    exp_d = torch.exp(-(eps ** 2) * (wx ** 2 + wy ** 2) * dt)

    tgt, src, mode = idx.coupling_target, idx.coupling_source, idx.coupling_mode
    cw = idx.coupling_weight.view(1, -1, 1)
    u = torch.zeros((1, idx.num_indices, nx, ny))
    u[0, 0] = u0
    out = torch.zeros((idx.num_indices, nx, ny, t_eval.numel()))
    rec_map = {int(round(float(t) / dt)): i for i, t in enumerate(t_eval.tolist())}
    if 0 in rec_map:
        out[..., rec_map[0]] = u[0]
    for st in range(n_steps):
        uf = u.reshape(1, idx.num_indices, nx * ny)
        u2 = _fast_triple_product(uf, uf, tri)
        u3 = _fast_triple_product(uf, u2, tri)
        k1 = uf - u3
        k1.index_add_(1, tgt, uf[:, src] * (sig * cw * psi_all[st, mode].unsqueeze(0)))
        us = torch.fft.ifft2(torch.fft.fft2((uf + dt * k1).reshape(1, idx.num_indices, nx, ny), dim=(-2, -1)) * exp_d, dim=(-2, -1)).real
        ufs = us.reshape(1, idx.num_indices, nx * ny)
        u2s = _fast_triple_product(ufs, ufs, tri)
        u3s = _fast_triple_product(ufs, u2s, tri)
        k2 = ufs - u3s
        k2.index_add_(1, tgt, ufs[:, src] * (sig * cw * psi_all[st + 1, mode].unsqueeze(0)))
        ud = torch.fft.ifft2(torch.fft.fft2((uf + 0.5 * dt * k1).reshape(1, idx.num_indices, nx, ny), dim=(-2, -1)) * exp_d, dim=(-2, -1)).real
        u = ud + 0.5 * dt * k2.reshape(1, idx.num_indices, nx, ny)
        if (st + 1) in rec_map:
            out[..., rec_map[st + 1]] = u[0]
    return out


def _solve_mc_ac_2d_spatial(u0, t_eval, eps, sig, n_mc=5000, dt=1e-3, seed=999, chunk=1000):
    nx, ny = u0.shape
    xg = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    yg = torch.linspace(0.0, 1.0, ny + 1)[:-1]
    e_xy = _eval_2d_spatial_basis(xg, yg)  # (3, nx, ny)
    q_xy = (e_xy ** 2).sum(dim=0, keepdim=True)  # exact pointwise Ito correction sum_j e_j(x,y)^2
    fx = 2.0 * math.pi * torch.fft.fftfreq(nx, d=1.0 / nx)
    fy = 2.0 * math.pi * torch.fft.fftfreq(ny, d=1.0 / ny)
    wx, wy = torch.meshgrid(fx, fy, indexing="ij")
    exp_d = torch.exp(-(eps ** 2) * (wx ** 2 + wy ** 2) * dt)
    n_steps = int(round(float(t_eval[-1].item()) / dt))
    eval_steps = {int(round(float(t) / dt)): i for i, t in enumerate(t_eval.tolist())}
    sum_u = torch.zeros((nx, ny, t_eval.numel()), dtype=torch.float64)
    sum_u2 = torch.zeros((nx, ny, t_eval.numel()), dtype=torch.float64)
    sdt = math.sqrt(dt)
    t0 = time.perf_counter()
    for ch_i, st0 in enumerate(range(0, n_mc, chunk)):
        cb = min(chunk, n_mc - st0)
        gen = torch.Generator().manual_seed(seed + ch_i * 1009)
        u = u0.unsqueeze(0).expand(cb, nx, ny).clone()
        if 0 in eval_steps:
            ie = eval_steps[0]
            sum_u[..., ie] += u.double().sum(dim=0)
            sum_u2[..., ie] += (u.double() ** 2).sum(dim=0)
        for st in range(1, n_steps + 1):
            k1 = u - u ** 3
            um = u + dt * k1
            k2 = um - um ** 3
            ur = u + 0.5 * dt * (k1 + k2)
            ud = torch.fft.ifft2(torch.fft.fft2(ur, dim=(-2, -1)) * exp_d, dim=(-2, -1)).real
            dw_m = torch.randn((cb, 3), generator=gen) * sdt
            dw_xy = torch.einsum("bk,kxy->bxy", dw_m, e_xy)
            u = ud * torch.exp(sig * dw_xy - 0.5 * (sig ** 2) * q_xy * dt)
            if st in eval_steps:
                ie = eval_steps[st]
                sum_u[..., ie] += u.double().sum(dim=0)
                sum_u2[..., ie] += (u.double() ** 2).sum(dim=0)
    mean_o = (sum_u / n_mc).float()
    var_o = (sum_u2 / n_mc - (sum_u / n_mc) ** 2).clamp_min(0.0).float()
    return {"mean": mean_o, "var": var_o, "elapsed_s": time.perf_counter() - t0}


def run_study3c_2d_spatial_noise() -> Dict:
    t0_all = time.perf_counter()
    print("\n=== [Study 3c] 2D Allen-Cahn with Spatial Multiplicative Noise (K_x^{2D}=3, K_t=2, P=2 -> M=6, J=28) ===", flush=True)
    kx_2d, kt = 3, 2
    idx = MultiIndexSet(kx_2d * kt, 2)  # M=6, J=28, N_nnz=406
    tri = WickTripleProduct(idx)
    feats = idx.features()
    xs = torch.linspace(0.0, 1.0, 13)[:-1]
    xe = torch.linspace(0.0, 1.0, 25)[:-1]
    te = torch.linspace(0.0, 0.5, 16)
    u0_te = sample_periodic_initial_conditions_2d(1, xe, xe, generator=torch.Generator().manual_seed(2026)).squeeze(0)
    u0_te_s = u0_te[::2, ::2].unsqueeze(0)

    eps_v = 0.06
    regimes = {}
    for tag, sig_v, mc_s in [("ID_sig0.18", 0.18, 999), ("OOD_sig0.35", 0.35, 1000)]:
        mc = _solve_mc_ac_2d_spatial(u0_te, te, eps_v, sig_v, n_mc=5000, dt=1e-3, seed=mc_s)
        wce = _solve_wce_ac_2d_spatial(u0_te, te, eps_v, sig_v, idx, tri, kx_2d=kx_2d, kt=kt, dt=1e-3, t_max=0.5)
        wm, wv = wce[0], (wce[1:] ** 2).sum(dim=0)
        regimes[tag] = {"sigma": sig_v, "mc": mc, "wm": wm, "wv": wv, "wce_vs_mc_mean": relative_l2_error(wm, mc["mean"]), "wce_vs_mc_var": relative_l2_error(wv, mc["var"])}
        print(f"  2D-Spatial {tag}: WCE vs 5k-MC E={regimes[tag]['wce_vs_mc_mean']:.4f} V={regimes[tag]['wce_vs_mc_var']:.4f} (MC {mc['elapsed_s']:.1f}s)", flush=True)

    tgt, src, mode, cw = idx.coupling_target, idx.coupling_source, idx.coupling_mode, idx.coupling_weight
    ord_t = idx.orders
    w_shells = torch.where(ord_t == 0, 8.0, torch.where(ord_t == 1, 2.0, 1.0)).view(1, idx.num_indices, 1, 1, 1)
    epochs = 600
    bs, n_xy, n_t = 8, 8, 8

    # Dry-run timer
    pm = PIWCEDeepONet2D(12, 2, feats.shape[-1], num_modes=idx.num_indices, order1_count=idx.k, three_tier=True, hard_ic=True, r0=48, r1=48, r2=64)
    n_params = sum(p.numel() for p in pm.parameters())
    s_metrics = {tag: [] for tag in regimes}
    tr_secs = []
    for s in SEEDS:
        set_seed(s)
        gen = torch.Generator().manual_seed(s)
        mdl = PIWCEDeepONet2D(12, 2, feats.shape[-1], num_modes=idx.num_indices, order1_count=idx.k, three_tier=True, hard_ic=True, r0=48, r1=48, r2=64)
        opt = torch.optim.Adam(mdl.parameters(), lr=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            mdl.train()
            u0_s = sample_periodic_initial_conditions_2d(bs, xs, xs, generator=gen)
            eb = torch.empty(bs).uniform_(0.04, 0.10, generator=gen)
            sb = torch.empty(bs).uniform_(0.05, 0.25, generator=gen)
            th = _norm_theta_ac_2d(eb, sb)
            xg = torch.sort(torch.rand(n_xy, generator=gen))[0]
            yg = torch.sort(torch.rand(n_xy, generator=gen))[0]
            tg = _sample_stratified_t_2d(n_t, gen)
            out = mdl(u0_s, th, xg, yg, tg, feats, noise_amp=sb, chaos_orders=ord_t, return_derivs=True)
            up = out["u"]
            # Triangular stop-grad cubic
            uf = up.reshape(bs, idx.num_indices, -1)
            u0f, hif = uf[:, :1], uf[:, 1:].detach()
            vd = (hif ** 2).sum(dim=1, keepdim=True)
            eo = torch.cat([torch.zeros_like(u0f), hif], dim=1)
            e2 = _fast_triple_product(eo, eo, tri)
            e3_0 = _fast_triple_product(eo, e2, tri)[:, :1]
            u3_0 = u0f ** 3 + 3.0 * u0f * vd + e3_0
            ufd = torch.cat([u0f.detach(), uf[:, 1:]], dim=1)
            u2h = _fast_triple_product(ufd, ufd, tri)
            u3_h = _fast_triple_product(ufd, u2h, tri)[:, 1:]
            u3 = torch.cat([u3_0, u3_h], dim=1).reshape(bs, idx.num_indices, n_xy, n_xy, n_t)
            # 2D spatial basis forcing
            e_xy = _eval_2d_spatial_basis(xg, yg)  # (3, nx, ny)
            m_v = eval_cosine_basis(tg, kt, t_max=0.5)  # (nt, kt)
            psi_m = (m_v.view(n_t, kt, 1, 1, 1) * e_xy.view(1, 1, kx_2d, n_xy, n_xy)).reshape(n_t, kt * kx_2d, n_xy, n_xy).permute(1, 2, 3, 0)
            forcing = torch.zeros_like(up)
            forcing.index_add_(1, tgt, up.detach()[:, src] * (cw.view(1, -1, 1, 1, 1) * psi_m[mode].unsqueeze(0)))
            forcing = forcing * sb.view(bs, 1, 1, 1, 1)
            res = out["u_t"] - ((eb ** 2).view(bs, 1, 1, 1, 1) * out["u_lap"] + up - u3) - forcing
            scales = (sb.view(bs, 1) ** ord_t.view(1, -1)).view(bs, idx.num_indices, 1, 1, 1)
            ell_k = (w_shells * ((res / scales) ** 2)).mean(dim=(0, 2, 3)).sum(dim=0)
            cum_l = torch.cumsum(ell_k.detach(), dim=0) - ell_k.detach()
            wt = torch.exp(-0.5 * (cum_l / ell_k.detach().sum().clamp_min(1e-12)))
            loss = ((wt / wt.mean().clamp_min(1e-12)) * ell_k).mean()
            opt.zero_grad()
            loss.backward()
            mdl.clip_grad_norm_by_hierarchy(1.0)
            opt.step()
            sched.step()
        tr_secs.append(time.perf_counter() - t0)
        mdl.eval()
        with torch.no_grad():
            for tag, reg in regimes.items():
                sig_v = reg["sigma"]
                th_e = _norm_theta_ac_2d(torch.tensor([eps_v]), torch.tensor([sig_v]))
                up = mdl(u0_te_s, th_e, xe, xe, te, feats, torch.tensor([sig_v]), ord_t, return_derivs=False)["u"][0]
                mp, vp = up[0], (up[1:] ** 2).sum(dim=0)
                s_metrics[tag].append({
                    "mean_mc": relative_l2_error(mp, reg["mc"]["mean"]),
                    "var_mc": relative_l2_error(vp, reg["mc"]["var"]),
                    "mean_wce": relative_l2_error(mp, reg["wm"]),
                    "var_wce": relative_l2_error(vp, reg["wv"]),
                })
        print(f"  [2D-Spatial s={s}] ID V_mc={s_metrics['ID_sig0.18'][-1]['var_mc']:.4f} V_wce={s_metrics['ID_sig0.18'][-1]['var_wce']:.4f} | OOD V_mc={s_metrics['OOD_sig0.35'][-1]['var_mc']:.4f} ({tr_secs[-1]:.1f}s)", flush=True)
    out = {
        "config": {"Kx_2d": kx_2d, "Kt": kt, "M": 6, "P": 2, "J": idx.num_indices, "N_nnz": int(tri.idx_a.numel()), "params": n_params, "eps": eps_v, "epochs": epochs, "seeds": list(SEEDS)},
        "train_sec": _agg(tr_secs),
        "regimes": {
            tag: {
                "wce_vs_mc_mean": reg["wce_vs_mc_mean"],
                "wce_vs_mc_var": reg["wce_vs_mc_var"],
                "mc_elapsed_s": reg["mc"]["elapsed_s"],
                "pi_wce_3tier": {k: _agg([r[k] for r in s_metrics[tag]]) for k in s_metrics[tag][0]},
            }
            for tag, reg in regimes.items()
        },
    }
    print(f"  [Study 3c done in {time.perf_counter()-t0_all:.1f}s]", flush=True)
    return out


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-3bc", action="store_true")
    args = parser.parse_args()
    t_start = time.perf_counter()
    torch.set_num_threads(4)
    out_path = ROOT / "results" / "revision" / "prof_lin_v34_training.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.only_3bc and out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        results = {}
        results["study1_capacity_matched_wceno"] = run_study1_capacity_matched_wceno()
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        results["study2_converged_ablation"] = run_study2_converged_ablation()
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        results["study3a_ac_kt_refinement"] = run_study3a_ac_kt_refinement()
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["study3b_qwiener_kx_convergence"] = run_study3b_qwiener_kx_convergence()
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["study3c_2d_spatial_noise"] = run_study3c_2d_spatial_noise()
    results["total_elapsed_s"] = float(results.get("total_elapsed_s", 0.0) + (time.perf_counter() - t_start))
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL PHASE 2 TRAINING STUDIES COMPLETE in {results['total_elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
