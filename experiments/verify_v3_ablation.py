"""Local CPU A/B verification comparing PI-WCE-DeepONet v2 vs v3 on 1D Stochastic Burgers."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from experiments.benchmark_classical_wce_breakeven import solve_classical_wce_burgers
from experiments.run_10baselines_suite import _normalize_burgers_theta, _sample_ic_pair
from src.models import PIWCEDeepONet
from src.solvers import compute_wce_statistics, solve_mc_burgers_1d
from src.training import compute_burgers_wce_loss, relative_l2_error
from src.utils import load_config, set_seed
from src.wce import MultiIndexSet, WickTripleProduct


def run_variant(
    name: str,
    use_v3: bool,
    epochs: int,
    bs: int,
    cfg: dict,
    idx: MultiIndexSet,
    triple: WickTripleProduct,
    x_s: torch.Tensor,
    x_c: torch.Tensor,
    t_c: torch.Tensor,
    u0_test: torch.Tensor,
    t_eval: torch.Tensor,
    u_wce_T: torch.Tensor,
    m_mc_T: torch.Tensor,
    v_mc_T: torch.Tensor,
) -> dict:
    set_seed(42)
    prob = cfg["problem"]
    cf = idx.features()
    mdl = PIWCEDeepONet(
        branch_sensors=64,
        param_dim=2,
        chaos_feat_dim=cf.shape[1],
        branch_hidden_dims=[128, 128, 128] if epochs <= 300 else [256, 256, 256],
        trunk_hidden_dims=[128, 128, 128] if epochs <= 300 else [256, 256, 256],
        chaos_embed_dims=[64, 64] if epochs <= 300 else [128, 128],
        latent_dim_r=160 if epochs <= 300 else 256,
        num_fourier_x=6,
        num_fourier_t=3,
        use_modified_mlp=use_v3,
        use_orthogonal_mode_embed=True,
        max_wce_modes=idx.num_indices,
        decoupled_mean_net=True,
        mean_latent_dim_r=64 if epochs <= 300 else 128,
        decoupled_order1_net=use_v3,
        order1_latent_dim_r=(64 if epochs <= 300 else 128) if use_v3 else None,
    )
    opt = torch.optim.Adam(mdl.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    gen = torch.Generator().manual_seed(42)

    t0 = time.perf_counter()
    for _ in range(epochs):
        mdl.train()
        opt.zero_grad()
        shift = float(torch.rand(1, generator=gen))
        x_u = (x_c + shift) % 1.0
        u0_s, u0_c = _sample_ic_pair(bs, x_s, x_u, gen)
        nu = torch.empty(bs).uniform_(*prob["viscosity_range"], generator=gen)
        sig = torch.empty(bs).uniform_(*prob["noise_amplitude_range"], generator=gen)
        th = _normalize_burgers_theta(nu, sig, prob)
        pred = mdl(u0_s, th, x_u, t_c, cf, return_derivs=True, noise_amp=sig, chaos_orders=idx.orders)
        losses = compute_burgers_wce_loss(
            pred,
            u0_c,
            nu,
            sig,
            x_u,
            t_c,
            idx,
            triple,
            3,
            5,
            2,
            lambda_ic=10.0,
            parseval_loss=True,
            causal_eps=1.0,
            order2_weight=0.5,
            order0_weight=10.0 if use_v3 else 1.0,
            order1_weight=2.0 if use_v3 else 1.0,
        )
        losses["total"].backward()
        if use_v3:
            mdl.clip_grad_norm_by_hierarchy(1.0)
        else:
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        sched.step()
    dt_s = time.perf_counter() - t0

    mdl.eval()
    th_ood = _normalize_burgers_theta(torch.tensor([0.03]), torch.tensor([0.30]), prob)
    with torch.no_grad():
        u_nn = mdl(u0_test, th_ood, x_s, t_eval, cf, return_derivs=False, noise_amp=torch.tensor([0.30]), chaos_orders=idx.orders)["u"].squeeze(0)
    u_T = u_nn[:, :, -1]
    m_T, v_T = u_T[0], (u_T[1:] ** 2).sum(dim=0)

    p_errs = {p: float(relative_l2_error(u_T[idx.orders == p], u_wce_T[idx.orders == p])) for p in (0, 1, 2)}
    res = {
        "name": name,
        "time_s": dt_s,
        "rel_mean_mc": float(relative_l2_error(m_T, m_mc_T)),
        "rel_var_mc": float(relative_l2_error(v_T, v_mc_T)),
        "p_errs": p_errs,
    }
    print(
        f"[{name}] {dt_s:.1f}s | MC RelL2(E)={res['rel_mean_mc']:.4f}, RelL2(Var)={res['rel_var_mc']:.4f} | "
        f"vs WCE: p0={p_errs[0]:.4f}, p1={p_errs[1]:.4f}, p2={p_errs[2]:.4f}"
    )
    return res


def main() -> None:
    cfg = load_config("configs/burgers_v2.yaml")
    bur = np.load("results/baseline_suite_gpu/responses_burgers.npz")
    x_s = torch.tensor(bur["x_eval"], dtype=torch.float32)
    x_c = torch.linspace(0.0, 1.0, 49)[:-1]
    t_c = torch.linspace(0.0, 1.0, 24)
    t_eval = torch.linspace(0.0, 1.0, 21)
    u0_test = torch.tensor(bur["u0_test"], dtype=torch.float32).unsqueeze(0)
    m_mc_T = torch.tensor(bur["mean_ref_T"], dtype=torch.float32)
    v_mc_T = torch.tensor(bur["var_ref_T"], dtype=torch.float32)

    idx = MultiIndexSet(15, 2)
    triple = WickTripleProduct(idx)
    u_wce_T = solve_classical_wce_burgers(u0_test.squeeze(0), nu=0.03, sigma=0.30, index_set=idx, triple_product=triple, kx=3, kt=5, dt=0.001)

    r_v2 = run_variant("v2_baseline", False, 250, 8, cfg, idx, triple, x_s, x_c, t_c, u0_test, t_eval, u_wce_T, m_mc_T, v_mc_T)
    r_v3 = run_variant("v3_hierarch", True, 250, 8, cfg, idx, triple, x_s, x_c, t_c, u0_test, t_eval, u_wce_T, m_mc_T, v_mc_T)
    print(
        f"Delta (v3 - v2): p0={r_v3['p_errs'][0] - r_v2['p_errs'][0]:+.4f}, "
        f"p1={r_v3['p_errs'][1] - r_v2['p_errs'][1]:+.4f}, "
        f"mean={r_v3['rel_mean_mc'] - r_v2['rel_mean_mc']:+.4f}, "
        f"var={r_v3['rel_var_mc'] - r_v2['rel_var_mc']:+.4f}"
    )


if __name__ == "__main__":
    main()
