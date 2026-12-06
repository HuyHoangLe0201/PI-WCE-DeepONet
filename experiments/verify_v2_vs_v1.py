"""Controlled head-to-head verification: PI-WCE-DeepONet v1 vs v2 on CPU."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import torch

from experiments.run_10baselines_suite import (
    _normalize_advdiff_theta,
    _normalize_burgers_theta,
    _sample_ic_pair,
)
from experiments.train_allen_cahn import normalize_ac_theta
from src.models import PIWCEDeepONet
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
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


def run_benchmark(bench: str, variant: str, epochs: int, seed: int = 42) -> Dict[str, float]:
    set_seed(seed)
    device = torch.device("cpu")
    cfg_path = (
        "configs/default.yaml"
        if bench == "advdiff"
        else ("configs/burgers.yaml" if bench == "burgers" else "configs/allen_cahn.yaml")
    )
    cfg = load_config(cfg_path)
    prob, wce_cfg, m_cfg = cfg["problem"], cfg["wce"], cfg["model"]

    x_grid = torch.linspace(0.0, 1.0, 65, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, 21, device=device)
    x_col = torch.linspace(0.0, 1.0, 33, device=device)[:-1]
    t_col = torch.linspace(0.0, 1.0, 17, device=device)

    if bench == "advdiff":
        m_tot, param_dim = wce_cfg["num_noise_modes_K"], 3
        triple = None
        kx, kt = 1, m_tot
    else:
        kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
        m_tot, param_dim = kx * kt, 2
        triple = None

    index_set = MultiIndexSet(num_modes_k=m_tot, max_order_p=wce_cfg["chaos_order_P"])
    if bench != "advdiff":
        triple = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)

    is_v4 = variant == "v4"
    is_duh = variant in ("v3", "v4")
    is_v2 = variant in ("v2", "v3", "v4")
    r_dim = (128 if bench == "advdiff" else 256) if is_v2 else m_cfg["latent_dim_r"]
    model = PIWCEDeepONet(
        branch_sensors=m_cfg["branch_sensors"],
        param_dim=param_dim,
        chaos_feat_dim=chaos_feats.shape[-1],
        branch_hidden_dims=m_cfg["branch_hidden_dims"],
        trunk_hidden_dims=m_cfg["trunk_hidden_dims"],
        chaos_embed_dims=m_cfg["chaos_embed_dims"],
        latent_dim_r=r_dim,
        activation=m_cfg["activation"],
        num_fourier_x=6 if is_v2 else 4,
        hard_ic_higher_modes=True,
        hard_ic_mode0=True,
        max_wce_modes=index_set.num_indices,
        use_orthogonal_mode_embed=True,
        use_modified_mlp=False,
        num_fourier_t=3 if is_v2 else 0,
        decoupled_mean_net=is_v2,
        mean_latent_dim_r=128 if is_v2 else None,
        order_matched_t_lift=False,
        use_duhamel_lifting=is_duh,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    gen = torch.Generator(device=device).manual_seed(seed)
    bs = 8
    causal_eps = 1.0 if is_v2 else 0.0
    order2_w = (1.0 if bench == "advdiff" else 0.5) if is_v2 else 1.0
    parseval = True if (bench != "advdiff" or is_v2) else False

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        u0_s, u0_c = _sample_ic_pair(bs, x_grid, x_col, gen)
        if bench == "advdiff":
            v = torch.empty(bs, device=device).uniform_(*prob["advection_range"], generator=gen)
            nu = torch.empty(bs, device=device).uniform_(*prob["diffusion_range"], generator=gen)
            sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
            th = _normalize_advdiff_theta(v, nu, sig, prob)
        elif bench == "burgers":
            nu = torch.empty(bs, device=device).uniform_(*prob["viscosity_range"], generator=gen)
            sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
            th = _normalize_burgers_theta(nu, sig, prob)
        else:
            eps_v = torch.empty(bs, device=device).uniform_(*prob["eps_range"], generator=gen)
            sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
            th = normalize_ac_theta(eps_v, sig, prob)

        diff_train = (nu if bench in ("advdiff", "burgers") else eps_v ** 2) if is_v4 else None
        act_ord = min(index_set.p, 1 + (ep * index_set.p) // max(1, epochs // 2))
        n_act = index_set.order_end[act_ord]
        pred = model(
            u0_s, th, x_col, t_col, chaos_feats,
            return_derivs=True, active_modes_end=n_act,
            noise_amp=sig, chaos_orders=index_set.orders,
            alpha_tensor=index_set.alpha_tensor, num_modes_kx=kx, num_modes_kt=kt,
            diff_coeff=diff_train,
        )
        if bench == "advdiff":
            losses = compute_advection_diffusion_wce_loss(
                pred, u0_c, v, nu, sig, t_col, index_set, act_ord,
                lambda_ic=10.0, parseval_loss=parseval, causal_eps=causal_eps, order2_weight=order2_w,
            )
        elif bench == "burgers":
            losses = compute_burgers_wce_loss(
                pred, u0_c, nu, sig, x_col, t_col, index_set, triple, kx, kt, act_ord,
                lambda_ic=10.0, parseval_loss=parseval, causal_eps=causal_eps, order2_weight=order2_w,
            )
        else:
            losses = compute_allen_cahn_wce_loss(
                pred, u0_c, eps_v, sig, x_col, t_col, index_set, triple, kx, kt, act_ord,
                lambda_ic=10.0, parseval_loss=parseval, causal_eps=causal_eps, order2_weight=order2_w,
            )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    train_sec = time.perf_counter() - t0

    # Evaluate on held-out test instance
    gen_test = torch.Generator(device=device).manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(1, x_grid, generator=gen_test)
    if bench == "advdiff":
        sig_t = torch.tensor([0.20], device=device)
        th_test = _normalize_advdiff_theta(torch.tensor([0.6]), torch.tensor([0.05]), sig_t, prob)
        mc_ref = solve_mc_advection_diffusion(u0_test.squeeze(0), t_grid, 0.6, 0.05, 0.20, num_samples=2000, dt=1e-3, seed=999)
    elif bench == "burgers":
        sig_t = torch.tensor([0.30], device=device)  # OOD
        th_test = _normalize_burgers_theta(torch.tensor([0.03]), sig_t, prob)
        mc_ref = solve_mc_burgers_1d(u0_test.squeeze(0), t_grid, nu=0.03, sigma=0.30, num_modes_kx=kx, num_samples=2000, dt=1e-3, seed=999)
    else:
        sig_t = torch.tensor([0.28], device=device)  # OOD
        th_test = normalize_ac_theta(torch.tensor([0.06]), sig_t, prob)
        mc_ref = solve_mc_allen_cahn_1d(u0_test.squeeze(0), t_grid, eps=0.06, sigma=0.28, num_modes_kx=kx, num_samples=2000, dt=1e-3, seed=999)

    diff_eval = (
        torch.tensor([0.05], device=device)
        if bench == "advdiff"
        else (torch.tensor([0.03], device=device) if bench == "burgers" else torch.tensor([0.06 ** 2], device=device))
    ) if is_v4 else None

    model.eval()
    with torch.no_grad():
        u_modes = model(
            u0_test, th_test, x_grid, t_grid, chaos_feats,
            return_derivs=False, noise_amp=sig_t, chaos_orders=index_set.orders,
            alpha_tensor=index_set.alpha_tensor, num_modes_kx=kx, num_modes_kt=kt,
            diff_coeff=diff_eval,
        )["u"].squeeze(0)
        mean_p, var_p = compute_wce_statistics(u_modes)
        samples_p = reconstruct_wce_samples(u_modes[:, :, -1], index_set, num_samples=1000)

    rel_m = relative_l2_error(mean_p, mc_ref["mean"])
    rel_v = relative_l2_error(var_p, mc_ref["var"])
    w1_t = mean_wasserstein_1(samples_p, mc_ref["samples_final"][:1000])
    res = {
        "rel_l2_mean": float(rel_m),
        "rel_l2_var": float(rel_v),
        "w1_T": float(w1_t),
        "train_sec": float(train_sec),
    }
    print(f"[{bench:10s} | {variant}] RelL2(E)={rel_m:.4f} | RelL2(Var)={rel_v:.4f} | W1={w1_t:.4f} | {train_sec:.1f}s")
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=["v1", "v2", "v3", "v4"])
    args = parser.parse_args()

    out_dir = Path("results/v2_verification")
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_path = out_dir / "v1_vs_v2_vs_v3_cpu.json"
    summary = json.loads(prev_path.read_text(encoding="utf-8")) if prev_path.exists() else {
        "advdiff_400ep": {}, "burgers_ood_300ep": {}, "allen_cahn_ood_300ep": {}
    }

    for key, bench, ep in [
        ("advdiff_400ep", "advdiff", 400),
        ("burgers_ood_300ep", "burgers", 300),
        ("allen_cahn_ood_300ep", "allen_cahn", 300),
    ]:
        for var in args.variants:
            summary[key][var] = run_benchmark(bench, var, epochs=ep)

    with open(out_dir / "v1_vs_v2_vs_v3_vs_v4_cpu.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_dir / 'v1_vs_v2_vs_v3_vs_v4_cpu.json'}")


if __name__ == "__main__":
    main()
