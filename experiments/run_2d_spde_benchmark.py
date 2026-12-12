"""3-Seed Benchmark & 3D AD Scaling Audit for 2D Periodic Multiplicative-Noise SPDE.

Evaluates three-factor coordinate-separable PI-WCE-DeepONet2D (0 MC training paths)
against Exact 2D Analytical WCE, 10,000-path 2D Milstein-FFT Monte Carlo,
supervised WCE-NO 2D (2,048 MC paths), and Soft-IC PI-WCE 2D across seeds 42, 43, 44.

Saves results incrementally to ``results/revision/spde_2d_benchmark.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import wasserstein_distance
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import PIWCEDeepONet2D, lift_periodic_u0_2d
from src.models.pi_wce_deeponet import build_mlp
from src.solvers import (
    sample_periodic_initial_conditions_2d,
    solve_exact_wce_advection_diffusion_2d,
    solve_mc_advection_diffusion_2d,
)
from src.training import relative_l2_error
from src.utils import set_seed
from src.wce import (
    MultiIndexSet,
    eval_cosine_basis,
    eval_wick_hermite_basis,
)

T_MAX = 0.5
SENSOR_SIDE = 12
EVAL_SIDE = 24
EVAL_NT = 26
VX_RANGE = (0.2, 0.8)
VY_RANGE = (0.2, 0.8)
NU_RANGE = (0.02, 0.08)
SIGMA_RANGE = (0.05, 0.25)
SEEDS = (42, 43, 44)
EPOCHS = 1200


def _norm_theta_2d(
    vx: torch.Tensor, vy: torch.Tensor, nu: torch.Tensor, sig: torch.Tensor
) -> torch.Tensor:
    def _n(val: torch.Tensor, bounds: Tuple[float, float]) -> torch.Tensor:
        return 2.0 * (val - bounds[0]) / (bounds[1] - bounds[0]) - 1.0

    return torch.stack(
        [
            _n(vx, VX_RANGE),
            _n(vy, VY_RANGE),
            _n(nu, NU_RANGE),
            _n(sig, SIGMA_RANGE),
        ],
        dim=-1,
    )


def _sample_stratified_t_2d(n_t: int, gen: torch.Generator) -> torch.Tensor:
    n_int = n_t - 2
    edges = torch.linspace(0.0, 1.0, n_int + 1)[:-1]
    interior = (edges + torch.rand(n_int, generator=gen) / float(n_int)) * T_MAX
    return torch.sort(torch.cat([torch.tensor([1e-3]), interior, torch.tensor([T_MAX])]))[0]


def _agg(vals: Sequence[float]) -> Dict:
    v_list = [float(v) for v in vals]
    return {
        "mean": float(statistics.mean(v_list)),
        "std": float(statistics.stdev(v_list)) if len(v_list) > 1 else 0.0,
        "seeds": v_list,
    }


def _compute_w1_2d(
    u_modes_T: torch.Tensor,
    mc_samples_T: torch.Tensor,
    index_set: MultiIndexSet,
    n_draws: int = 2000,
) -> float:
    """Estimate spatially averaged terminal Wasserstein-1 over 12x12 probe points."""
    gen = torch.Generator(device=u_modes_T.device).manual_seed(123)
    xi = torch.randn((n_draws, index_set.k), device=u_modes_T.device, generator=gen)
    h_vals = eval_wick_hermite_basis(xi, index_set)  # (N_draws, J)
    # Subsample 24x24 -> 12x12 probes for crisp W1 averaging
    modes_sub = u_modes_T[:, ::2, ::2].reshape(index_set.num_indices, -1)  # (J, 144)
    samp_pred = (h_vals @ modes_sub).detach().cpu().numpy()
    samp_ref = mc_samples_T[:n_draws, ::2, ::2].reshape(min(n_draws, mc_samples_T.shape[0]), -1).detach().cpu().numpy()
    return float(np.mean([wasserstein_distance(samp_pred[:, i], samp_ref[:, i]) for i in range(samp_pred.shape[1])]))


def _build_val_set(gen_seed: int = 777) -> Dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(gen_seed)
    xs = torch.linspace(0.0, 1.0, SENSOR_SIDE + 1)[:-1]
    xg = torch.linspace(0.0, 1.0, 13)[:-1]
    yg = torch.linspace(0.0, 1.0, 13)[:-1]
    tg = torch.linspace(1e-3, T_MAX, 10)
    bs = 8
    u0_s = sample_periodic_initial_conditions_2d(bs, xs, xs, generator=gen)
    vx = torch.empty(bs).uniform_(*VX_RANGE, generator=gen)
    vy = torch.empty(bs).uniform_(*VY_RANGE, generator=gen)
    nu = torch.empty(bs).uniform_(*NU_RANGE, generator=gen)
    sig = torch.empty(bs).uniform_(*SIGMA_RANGE, generator=gen)
    th = _norm_theta_2d(vx, vy, nu, sig)
    return {"u0_s": u0_s, "vx": vx, "vy": vy, "nu": nu, "sig": sig, "th": th, "xg": xg, "yg": yg, "tg": tg}


def _eval_physical_val_loss(
    model: PIWCEDeepONet2D,
    val_set: Dict[str, torch.Tensor],
    idx_set: MultiIndexSet,
    chaos_feats: torch.Tensor,
) -> float:
    model.eval()
    with torch.no_grad():
        out = model(
            val_set["u0_s"],
            val_set["th"],
            val_set["xg"],
            val_set["yg"],
            val_set["tg"],
            chaos_feats,
            noise_amp=val_set["sig"],
            chaos_orders=idx_set.orders,
            return_derivs=True,
        )
        u_phys = out["u"]
        m_vals = eval_cosine_basis(val_set["tg"], idx_set.k, t_max=T_MAX)
        forcing = torch.zeros_like(u_phys)
        terms = u_phys[:, idx_set.coupling_source] * (
            idx_set.coupling_weight.view(1, -1, 1, 1, 1)
            * m_vals[:, idx_set.coupling_mode].t().view(1, -1, 1, 1, val_set["tg"].numel())
        )
        forcing.index_add_(1, idx_set.coupling_target, terms)
        forcing = forcing * val_set["sig"].view(-1, 1, 1, 1, 1)
        res = (
            out["u_t"]
            + val_set["vx"].view(-1, 1, 1, 1, 1) * out["u_x"]
            + val_set["vy"].view(-1, 1, 1, 1, 1) * out["u_y"]
            - val_set["nu"].view(-1, 1, 1, 1, 1) * out["u_lap"]
            - forcing
        )
        return float((res ** 2).mean(dim=(0, 2, 3, 4)).sum().item())


def _eval_model_2d(
    model: PIWCEDeepONet2D,
    u0_sens: torch.Tensor,
    chaos_feats: torch.Tensor,
    idx_set: MultiIndexSet,
    eval_grids: Dict[str, torch.Tensor],
    regimes: Dict[str, Dict],
) -> Dict[str, Dict[str, float]]:
    model.eval()
    xg, yg, tg = eval_grids["xg"], eval_grids["yg"], eval_grids["tg"]
    out_metrics: Dict[str, Dict[str, float]] = {}
    infer_times: List[float] = []
    with torch.no_grad():
        for r_name, reg in regimes.items():
            vx_t = torch.tensor([reg["vx"]])
            vy_t = torch.tensor([reg["vy"]])
            nu_t = torch.tensor([reg["nu"]])
            sig_t = torch.tensor([reg["sigma"]])
            th_t = _norm_theta_2d(vx_t, vy_t, nu_t, sig_t)

            # Warm-up 1 pass then average 5 steady-state CPU inference passes
            _ = model(u0_sens, th_t, xg, yg, tg, chaos_feats, sig_t, idx_set.orders, return_derivs=False)
            t0 = time.perf_counter()
            for _ in range(5):
                pred_u = model(
                    u0_sens, th_t, xg, yg, tg, chaos_feats, sig_t, idx_set.orders, return_derivs=False
                )["u"].squeeze(0)
            infer_times.append((time.perf_counter() - t0) * 1000.0 / 5.0)

            mean_p = pred_u[0]
            var_p = (pred_u[1:] ** 2).sum(dim=0)
            wce_ref = reg["exact_wce"]
            wce_mean = wce_ref[0]
            wce_var = (wce_ref[1:] ** 2).sum(dim=0)
            mc_ref = reg["mc"]
            w1_val = _compute_w1_2d(pred_u[..., -1], mc_ref["samples_final"], idx_set)
            out_metrics[r_name] = {
                "rel_l2_mean_vs_mc": relative_l2_error(mean_p, mc_ref["mean"]),
                "rel_l2_var_vs_mc": relative_l2_error(var_p, mc_ref["var"]),
                "rel_l2_mean_vs_wce": relative_l2_error(mean_p, wce_mean),
                "rel_l2_var_vs_wce": relative_l2_error(var_p, wce_var),
                "w1_T": w1_val,
            }
    out_metrics["infer_ms"] = float(statistics.mean(infer_times))
    return out_metrics


def _train_pi_wce_2d(
    idx_set: MultiIndexSet,
    chaos_feats: torch.Tensor,
    val_set: Dict[str, torch.Tensor],
    seed: int,
    hard_ic: bool = True,
    three_tier: bool = True,
) -> Tuple[PIWCEDeepONet2D, float, int]:
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    xs = torch.linspace(0.0, 1.0, SENSOR_SIDE + 1)[:-1]
    model = PIWCEDeepONet2D(
        sensor_side=SENSOR_SIDE,
        param_dim=4,
        chaos_feat_dim=chaos_feats.shape[-1],
        num_modes=idx_set.num_indices,
        order1_count=idx_set.k,
        three_tier=three_tier,
        hard_ic=hard_ic,
        r0=64,
        r1=64,
        r2=80,
    )
    opt = torch.optim.Adam(model.parameters(), lr=1.8e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=5e-5)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if three_tier else None
    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    bs, n_xy, n_t = 12, 10, 10
    tgt = idx_set.coupling_target
    src = idx_set.coupling_source
    mode_i = idx_set.coupling_mode
    w_c = idx_set.coupling_weight
    t_zero = torch.zeros(1)

    t0_wall = time.perf_counter()
    for ep in range(1, EPOCHS + 1):
        model.train()
        u0_s = sample_periodic_initial_conditions_2d(bs, xs, xs, generator=gen)
        vx = torch.empty(bs).uniform_(*VX_RANGE, generator=gen)
        vy = torch.empty(bs).uniform_(*VY_RANGE, generator=gen)
        nu = torch.empty(bs).uniform_(*NU_RANGE, generator=gen)
        sig = torch.empty(bs).uniform_(*SIGMA_RANGE, generator=gen)
        th = _norm_theta_2d(vx, vy, nu, sig)

        xg = torch.sort(torch.rand(n_xy, generator=gen))[0]
        yg = torch.sort(torch.rand(n_xy, generator=gen))[0]
        tg = _sample_stratified_t_2d(n_t, gen)

        out = model(
            u0_s, th, xg, yg, tg, chaos_feats, noise_amp=sig, chaos_orders=idx_set.orders, return_derivs=True
        )
        m_vals = eval_cosine_basis(tg, idx_set.k, t_max=T_MAX)

        if hard_ic:
            u_sc = out["u_scaled"]
            u_src = u_sc[:, src].detach()
            terms = u_src * (w_c.view(1, -1, 1, 1, 1) * m_vals[:, mode_i].t().view(1, -1, 1, 1, n_t))
            forcing = torch.zeros_like(u_sc)
            forcing.index_add_(1, tgt, terms)
            res = (
                out["u_t_scaled"]
                + vx.view(bs, 1, 1, 1, 1) * out["u_x_scaled"]
                + vy.view(bs, 1, 1, 1, 1) * out["u_y_scaled"]
                - nu.view(bs, 1, 1, 1, 1) * out["u_lap_scaled"]
                - forcing
            )
            loss = (
                5.0 * (res[:, 0] ** 2).mean()
                + 2.0 * (res[:, 1:5] ** 2).mean(dim=(0, 2, 3, 4)).sum()
                + 1.5 * (res[:, 5:] ** 2).mean(dim=(0, 2, 3, 4)).sum()
            )
        else:
            u_phys = out["u"]
            terms = u_phys[:, src] * (w_c.view(1, -1, 1, 1, 1) * m_vals[:, mode_i].t().view(1, -1, 1, 1, n_t))
            forcing = torch.zeros_like(u_phys)
            forcing.index_add_(1, tgt, terms)
            forcing = forcing * sig.view(bs, 1, 1, 1, 1)
            res = (
                out["u_t"]
                + vx.view(bs, 1, 1, 1, 1) * out["u_x"]
                + vy.view(bs, 1, 1, 1, 1) * out["u_y"]
                - nu.view(bs, 1, 1, 1, 1) * out["u_lap"]
                - forcing
            )
            u0_c, _, _, _ = lift_periodic_u0_2d(u0_s, xg, yg, domain_length=1.0)
            out_ic = model(
                u0_s, th, xg, yg, t_zero, chaos_feats, noise_amp=sig, chaos_orders=idx_set.orders, return_derivs=False
            )["u"]
            ic_loss = F.mse_loss(out_ic[:, 0, :, :, 0], u0_c) + (out_ic[:, 1:, :, :, 0] ** 2).sum(dim=1).mean()
            pde_loss = (
                5.0 * (res[:, 0] ** 2).mean()
                + 2.0 * (res[:, 1:5] ** 2).mean(dim=(0, 2, 3, 4)).sum()
                + 1.5 * (res[:, 5:] ** 2).mean(dim=(0, 2, 3, 4)).sum()
            )
            loss = pde_loss + 20.0 * ic_loss

        opt.zero_grad()
        loss.backward()
        model.clip_grad_norm_by_hierarchy(1.0)
        opt.step()
        sched.step()

        if ema is not None:
            decay = min(0.992, float(1 + ep) / float(10 + ep))
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema[k].mul_(decay).add_(v, alpha=1.0 - decay)

        if three_tier and (ep % 100 == 0 or ep == EPOCHS):
            assert ema is not None
            raw_v = _eval_physical_val_loss(model, val_set, idx_set, chaos_feats)
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema)
            ema_v = _eval_physical_val_loss(model, val_set, idx_set, chaos_feats)
            if min(raw_v, ema_v) < best_val:
                best_val = min(raw_v, ema_v)
                best_state = {k: v.detach().clone() for k, v in (model.state_dict() if ema_v <= raw_v else backup).items()}
            model.load_state_dict(backup)

        if ep % 300 == 0 or ep == EPOCHS:
            tag = "PI-WCE-2D" if (three_tier and hard_ic) else "Soft-IC-2D"
            print(f"  [{tag} s={seed}] ep={ep}/{EPOCHS} loss={loss.item():.5f} ({time.perf_counter()-t0_wall:.1f}s)", flush=True)

    train_sec = time.perf_counter() - t0_wall
    if three_tier:
        model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    return model, train_sec, n_params


def _generate_2d_mc_dataset(
    idx_set: MultiIndexSet,
    xg: torch.Tensor,
    tg: torch.Tensor,
    n_inst: int = 16,
    n_mc: int = 128,
    dt: float = 0.002,
    seed: int = 42,
) -> Tuple[Dict[str, torch.Tensor], float]:
    """Generate 16 x 128 = 2,048 paired 2D MC trajectories and project onto Wick-Hermite modes."""
    t0 = time.perf_counter()
    gen = torch.Generator().manual_seed(seed + 2000)
    n_xy = xg.numel()
    n_steps = int(round(T_MAX / dt))
    sqrt_dt = math.sqrt(dt)
    t_mid_steps = (torch.arange(1, n_steps + 1, dtype=xg.dtype) - 0.5) * dt
    m_steps = eval_cosine_basis(t_mid_steps, idx_set.k, t_max=T_MAX)  # (n_steps, K)
    eval_steps = {int(round(float(t.item()) / dt)): i for i, t in enumerate(tg)}
    n_eval = tg.numel()

    fx = 2.0 * math.pi * torch.fft.fftfreq(n_xy, d=1.0 / n_xy)
    wx, wy = torch.meshgrid(fx, fx, indexing="ij")

    u0_sens_list, th_list, targets_list, mean_list, var_list = [], [], [], [], []
    for inst in range(n_inst):
        u0_eval = sample_periodic_initial_conditions_2d(1, xg, xg, generator=gen).squeeze(0)  # (24, 24)
        u0_s = u0_eval[::2, ::2]  # (12, 12)
        vx = float(torch.empty(1).uniform_(*VX_RANGE, generator=gen).item())
        vy = float(torch.empty(1).uniform_(*VY_RANGE, generator=gen).item())
        nu = float(torch.empty(1).uniform_(*NU_RANGE, generator=gen).item())
        sig = float(torch.empty(1).uniform_(*SIGMA_RANGE, generator=gen).item())
        th = _norm_theta_2d(torch.tensor([vx]), torch.tensor([vy]), torch.tensor([nu]), torch.tensor([sig])).squeeze(0)

        phase = -(vx * wx + vy * wy) * dt
        step_mult = torch.exp(-nu * (wx ** 2 + wy ** 2) * dt) * torch.complex(torch.cos(phase), torch.sin(phase))

        u = u0_eval.unsqueeze(0).expand(n_mc, n_xy, n_xy).clone()
        paths = torch.zeros((n_mc, n_xy, n_xy, n_eval), dtype=u.dtype)
        if 0 in eval_steps:
            paths[..., eval_steps[0]] = u
        dw_all = torch.randn((n_mc, n_steps), generator=torch.Generator().manual_seed(seed + inst)) * sqrt_dt
        for step in range(1, n_steps + 1):
            u = torch.fft.ifft2(torch.fft.fft2(u, dim=(1, 2)) * step_mult.unsqueeze(0), dim=(1, 2)).real
            dw = dw_all[:, step - 1].view(n_mc, 1, 1)
            u = u * (1.0 + sig * dw + 0.5 * (sig ** 2) * (dw ** 2 - dt))
            if step in eval_steps:
                paths[..., eval_steps[step]] = u

        xi = dw_all @ m_steps  # (n_mc, K)
        h_vals = eval_wick_hermite_basis(xi, idx_set)  # (n_mc, J)
        u_modes_emp = torch.einsum("pxyt,pj->jxyt", paths, h_vals) / float(n_mc)

        u0_sens_list.append(u0_s)
        th_list.append(th)
        targets_list.append(u_modes_emp)
        mean_list.append(paths.mean(dim=0))
        var_list.append(paths.var(dim=0, unbiased=False))

    mc_gen_sec = time.perf_counter() - t0
    return {
        "u0_s": torch.stack(u0_sens_list),
        "theta": torch.stack(th_list),
        "u_modes": torch.stack(targets_list),
        "mean": torch.stack(mean_list),
        "var": torch.stack(var_list),
    }, mc_gen_sec


def _train_wce_no_moment_2d(
    idx_set: MultiIndexSet,
    chaos_feats: torch.Tensor,
    mc_data: Dict[str, torch.Tensor],
    xg: torch.Tensor,
    tg: torch.Tensor,
    seed: int,
) -> Tuple[PIWCEDeepONet2D, float, int]:
    """Train unscaled WCE-NO 2D via empirical Parseval mean+variance matching on 2,048 MC paths."""
    set_seed(seed)
    model = PIWCEDeepONet2D(
        sensor_side=SENSOR_SIDE,
        param_dim=4,
        chaos_feat_dim=chaos_feats.shape[-1],
        num_modes=idx_set.num_indices,
        order1_count=idx_set.k,
        three_tier=False,
        hard_ic=False,
        r2=80,
    )
    opt = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=5e-5)

    t0 = time.perf_counter()
    for ep in range(1, EPOCHS + 1):
        model.train()
        pred = model(mc_data["u0_s"], mc_data["theta"], xg, xg, tg, chaos_feats, return_derivs=False)["u"]
        mean_p = pred[:, 0]
        var_p = (pred[:, 1:] ** 2).sum(dim=1)
        loss = F.mse_loss(mean_p, mc_data["mean"]) + 5.0 * F.mse_loss(var_p, mc_data["var"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if ep % 400 == 0 or ep == EPOCHS:
            print(f"  [WCE-NO-Moment-2D s={seed}] ep={ep}/{EPOCHS} loss={loss.item():.6f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return model, time.perf_counter() - t0, sum(p.numel() for p in model.parameters())


def _train_wce_no_2d(
    idx_set: MultiIndexSet,
    chaos_feats: torch.Tensor,
    mc_data: Dict[str, torch.Tensor],
    xg: torch.Tensor,
    tg: torch.Tensor,
    seed: int,
) -> Tuple[PIWCEDeepONet2D, float, int]:
    set_seed(seed)
    model = PIWCEDeepONet2D(
        sensor_side=SENSOR_SIDE,
        param_dim=4,
        chaos_feat_dim=chaos_feats.shape[-1],
        num_modes=idx_set.num_indices,
        order1_count=idx_set.k,
        three_tier=False,
        hard_ic=False,
        r2=80,
    )
    opt = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=5e-5)

    t0 = time.perf_counter()
    for ep in range(1, EPOCHS + 1):
        model.train()
        pred = model(mc_data["u0_s"], mc_data["theta"], xg, xg, tg, chaos_feats, return_derivs=False)["u"]
        loss = F.mse_loss(pred, mc_data["u_modes"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if ep % 400 == 0 or ep == EPOCHS:
            print(f"  [WCE-NO-2D s={seed}] ep={ep}/{EPOCHS} mse={loss.item():.6f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return model, time.perf_counter() - t0, sum(p.numel() for p in model.parameters())


class _Monolithic3DTrunk(nn.Module):
    """Non-separable monolithic (x, y, t) trunk for 2D+time reverse-mode AD comparison."""

    def __init__(self, in_b: int, chaos_dim: int, r: int) -> None:
        super().__init__()
        self.branch = build_mlp(in_b, [128, 128], r, "tanh")
        self.trunk = build_mlp(3, [64, 64], r, "tanh")
        self.chaos = build_mlp(chaos_dim, [64, 64], r, "tanh")

    def forward_pde_step(
        self, u0_s: torch.Tensor, th: torch.Tensor, xyt: torch.Tensor, cf: torch.Tensor
    ) -> torch.Tensor:
        b = self.branch(torch.cat([u0_s.reshape(u0_s.shape[0], -1), th], dim=-1))
        c = self.chaos(cf)
        tau = self.trunk(xyt)
        u = torch.einsum("br,jr,pr->bjp", b, c, tau)
        loss = torch.zeros((), device=u.device, dtype=u.dtype)
        for m_idx in range(u.shape[1]):
            um = u[:, m_idx, :]
            g1 = torch.autograd.grad(um.sum(), xyt, create_graph=True)[0]
            ux, uy, ut = g1[:, 0], g1[:, 1], g1[:, 2]
            uxx = torch.autograd.grad(ux.sum(), xyt, create_graph=True)[0][:, 0]
            uyy = torch.autograd.grad(uy.sum(), xyt, create_graph=True)[0][:, 1]
            loss = loss + ((ut + 0.5 * ux + 0.4 * uy - 0.04 * (uxx + uyy)) ** 2).mean()
        return loss / float(u.shape[1])


def _run_2d_ad_scaling_audit() -> List[Dict]:
    """Post-warmup CPU latency comparing 2D+time separable jvp vs monolithic 3D reverse-mode AD."""
    bs, n_x, n_y, n_t = 6, 14, 14, 10
    xg = torch.linspace(0.0, 1.0, n_x + 1)[:-1]
    yg = torch.linspace(0.0, 1.0, n_y + 1)[:-1]
    tg = torch.linspace(0.01, T_MAX, n_t)
    xx, yy, tt = torch.meshgrid(xg, yg, tg, indexing="ij")
    u0_s = torch.randn(bs, SENSOR_SIDE, SENSOR_SIDE)
    th = torch.randn(bs, 4)

    # Global MKL / PyTorch thread-pool & jvp/autograd warm-up before timed sweeps
    warm_idx = MultiIndexSet(num_modes_k=4, max_order_p=2)
    warm_cf = warm_idx.features()
    warm_sep = PIWCEDeepONet2D(
        sensor_side=SENSOR_SIDE,
        param_dim=4,
        chaos_feat_dim=warm_cf.shape[-1],
        num_modes=warm_idx.num_indices,
        order1_count=warm_idx.k,
        three_tier=False,
        hard_ic=True,
        r2=80,
        use_modified_mlp=False,
    )
    warm_mono = _Monolithic3DTrunk(SENSOR_SIDE * SENSOR_SIDE + 4, warm_cf.shape[-1], 80)
    warm_xyt = torch.stack([xx.reshape(-1), yy.reshape(-1), tt.reshape(-1)], dim=-1).requires_grad_(True)
    for _ in range(6):
        assert warm_sep.single_tier is not None
        out_w = warm_sep.single_tier.forward_tier(
            torch.cat([u0_s.reshape(bs, -1), th], dim=-1), warm_cf, xg, yg, tg, return_derivs=True
        )
        warm_sep.zero_grad()
        ((out_w[1] + 0.5 * out_w[2] + 0.4 * out_w[3] - 0.04 * out_w[4]) ** 2).mean().backward()
        warm_mono.zero_grad()
        warm_mono.forward_pde_step(u0_s, th, warm_xyt, warm_cf).backward()

    rows = []
    for k_t, p_ord in [(4, 2), (9, 2), (15, 2)]:
        idx_s = MultiIndexSet(num_modes_k=k_t, max_order_p=p_ord)
        j_tot = idx_s.num_indices
        rank_r = max(80, j_tot)
        cf = idx_s.features()

        sep_model = PIWCEDeepONet2D(
            sensor_side=SENSOR_SIDE,
            param_dim=4,
            chaos_feat_dim=cf.shape[-1],
            num_modes=j_tot,
            order1_count=idx_s.k,
            three_tier=False,
            hard_ic=True,
            r2=rank_r,
            use_modified_mlp=False,
        )
        assert sep_model.single_tier is not None

        def _sep_step() -> float:
            t_j0 = time.perf_counter()
            tier = sep_model.single_tier
            b_inp = torch.cat([u0_s.reshape(bs, -1), th], dim=-1)
            out = tier.forward_tier(b_inp, cf, xg, yg, tg, return_derivs=True)
            jvp_ms = (time.perf_counter() - t_j0) * 1000.0
            loss = ((out[1] + 0.5 * out[2] + 0.4 * out[3] - 0.04 * out[4]) ** 2).mean()
            sep_model.zero_grad()
            loss.backward()
            return jvp_ms

        for _ in range(3):
            _sep_step()
        t_s0 = time.perf_counter()
        jvp_list = [_sep_step() for _ in range(8)]
        sep_total_ms = (time.perf_counter() - t_s0) * 1000.0 / 8.0
        sep_jvp_ms = float(statistics.mean(jvp_list))

        mono_model = _Monolithic3DTrunk(SENSOR_SIDE * SENSOR_SIDE + 4, cf.shape[-1], rank_r)
        xyt = torch.stack([xx.reshape(-1), yy.reshape(-1), tt.reshape(-1)], dim=-1).requires_grad_(True)
        for _ in range(2):
            mono_model.zero_grad()
            mono_model.forward_pde_step(u0_s, th, xyt, cf).backward()
        t_m0 = time.perf_counter()
        for _ in range(6):
            mono_model.zero_grad()
            mono_model.forward_pde_step(u0_s, th, xyt, cf).backward()
        mono_ms = (time.perf_counter() - t_m0) * 1000.0 / 6.0

        row = {
            "M": k_t,
            "P": p_ord,
            "J": j_tot,
            "rank": rank_r,
            "sep_total_ms": sep_total_ms,
            "sep_forward_ms": sep_jvp_ms,
            "mono_ms": mono_ms,
            "speedup": mono_ms / max(sep_total_ms, 1e-6),
        }
        rows.append(row)
        print(
            f"  [2D AD J={j_tot}, r={rank_r}] Sep={sep_total_ms:.1f}ms vs Mono3D={mono_ms:.1f}ms "
            f"({row['speedup']:.1f}x)",
            flush=True,
        )
    return rows


def _evaluate_sigma_sweep_2d(
    models_s42: Dict[str, PIWCEDeepONet2D],
    u0_test_eval: torch.Tensor,
    u0_test_sens: torch.Tensor,
    chaos_feats: torch.Tensor,
    idx_set: MultiIndexSet,
    xg: torch.Tensor,
    tg: torch.Tensor,
) -> Dict[str, Dict[str, List[float]]]:
    """Evaluate seed-42 2D operators across continuous in/OOD noise intensities vs. Exact 2D WCE."""
    sigmas = [0.10, 0.18, 0.25, 0.30, 0.35, 0.40]
    vx, vy, nu = 0.55, 0.40, 0.04
    sweep: Dict[str, Dict[str, List[float]]] = {
        "sigmas": sigmas,
        "models": {k: {"rel_l2_mean_vs_wce": [], "rel_l2_var_vs_wce": []} for k in models_s42},
    }
    with torch.no_grad():
        for sig_val in sigmas:
            vx_t = torch.tensor([vx])
            vy_t = torch.tensor([vy])
            nu_t = torch.tensor([nu])
            sig_t = torch.tensor([sig_val])
            th_t = _norm_theta_2d(vx_t, vy_t, nu_t, sig_t)
            wce_ex = solve_exact_wce_advection_diffusion_2d(
                u0_test_eval, tg, vx_t, vy_t, nu_t, sig_t, idx_set, t_max=T_MAX
            ).squeeze(0)
            wce_mean, wce_var = wce_ex[0], (wce_ex[1:] ** 2).sum(dim=0)
            for m_key, model in models_s42.items():
                model.eval()
                pred_u = model(
                    u0_test_sens, th_t, xg, xg, tg, chaos_feats, sig_t, idx_set.orders, return_derivs=False
                )["u"].squeeze(0)
                mean_p = pred_u[0]
                var_p = (pred_u[1:] ** 2).sum(dim=0)
                sweep["models"][m_key]["rel_l2_mean_vs_wce"].append(relative_l2_error(mean_p, wce_mean))
                sweep["models"][m_key]["rel_l2_var_vs_wce"].append(relative_l2_error(var_p, wce_var))
    return sweep


def _save_terminal_ood_fields(
    models_s42: Dict[str, PIWCEDeepONet2D],
    u0_test_sens: torch.Tensor,
    chaos_feats: torch.Tensor,
    idx_set: MultiIndexSet,
    xg: torch.Tensor,
    tg: torch.Tensor,
    reg_ood: Dict,
    out_npz: Path,
) -> None:
    """Save 2D OOD terminal (t=T=0.5, sigma=0.35) reference & predicted spatial fields."""
    vx_t = torch.tensor([reg_ood["vx"]])
    vy_t = torch.tensor([reg_ood["vy"]])
    nu_t = torch.tensor([reg_ood["nu"]])
    sig_t = torch.tensor([reg_ood["sigma"]])
    th_t = _norm_theta_2d(vx_t, vy_t, nu_t, sig_t)

    preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    with torch.no_grad():
        for m_key, model in models_s42.items():
            model.eval()
            pred_u = model(
                u0_test_sens, th_t, xg, xg, tg, chaos_feats, sig_t, idx_set.orders, return_derivs=False
            )["u"].squeeze(0)
            preds[m_key] = (
                pred_u[0, :, :, -1].detach().cpu().numpy(),
                (pred_u[1:, :, :, -1] ** 2).sum(dim=0).detach().cpu().numpy(),
            )

    wce_ex = reg_ood["exact_wce"]
    mc_ref = reg_ood["mc"]
    np.savez(
        out_npz,
        xg=xg.detach().cpu().numpy(),
        yg=xg.detach().cpu().numpy(),
        mc_mean_T=mc_ref["mean"][:, :, -1].detach().cpu().numpy(),
        mc_var_T=mc_ref["var"][:, :, -1].detach().cpu().numpy(),
        wce_mean_T=wce_ex[0, :, :, -1].detach().cpu().numpy(),
        wce_var_T=(wce_ex[1:, :, :, -1] ** 2).sum(dim=0).detach().cpu().numpy(),
        ours_mean_T=preds["pi_wce_2d"][0],
        ours_var_T=preds["pi_wce_2d"][1],
        softic_var_T=preds["soft_ic_2d"][1],
        wceno_mom_var_T=preds["wce_no_moment_2d"][1],
        wceno_mod_var_T=preds["wce_no_2d"][1],
    )
    print(f"Saved 2D OOD terminal fields to {out_npz}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="2D Periodic Multiplicative SPDE Benchmark")
    parser.add_argument("--ad-only", action="store_true", help="Re-run only ad_scaling_2d and update existing JSON")
    parser.add_argument(
        "--augment-2d",
        action="store_true",
        help="Add 3-seed WCE-NO-Moment-2D, continuous sigma sweep, and terminal field snapshot to existing JSON",
    )
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    out_path = Path("results/revision/spde_2d_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.ad_only:
        summary = json.loads(out_path.read_text(encoding="utf-8"))
        summary["ad_scaling_2d"] = _run_2d_ad_scaling_audit()
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Updated ad_scaling_2d in {out_path}", flush=True)
        return

    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    chaos_feats = idx_set.features()

    xs = torch.linspace(0.0, 1.0, SENSOR_SIDE + 1)[:-1]
    xg = torch.linspace(0.0, 1.0, EVAL_SIDE + 1)[:-1]
    tg = torch.linspace(0.0, T_MAX, EVAL_NT)
    eval_grids = {"xg": xg, "yg": xg, "tg": tg}

    gen_test = torch.Generator().manual_seed(999)
    u0_test_eval = sample_periodic_initial_conditions_2d(1, xg, xg, generator=gen_test)  # (1, 24, 24)
    u0_test_sens = u0_test_eval[:, ::2, ::2]  # (1, 12, 12)

    regimes_spec = {
        "in_dist": {"vx": 0.55, "vy": 0.40, "nu": 0.04, "sigma": 0.18},
        "ood_sigma": {"vx": 0.55, "vy": 0.40, "nu": 0.04, "sigma": 0.35},
    }
    regimes: Dict[str, Dict] = {}
    classical_floors: Dict[str, Dict[str, float]] = {}
    for r_name, spec in regimes_spec.items():
        wce_ex = solve_exact_wce_advection_diffusion_2d(
            u0_test_eval,
            tg,
            torch.tensor([spec["vx"]]),
            torch.tensor([spec["vy"]]),
            torch.tensor([spec["nu"]]),
            torch.tensor([spec["sigma"]]),
            idx_set,
            t_max=T_MAX,
        ).squeeze(0)
        mc_ref = solve_mc_advection_diffusion_2d(
            u0_test_eval.squeeze(0),
            tg,
            vx=spec["vx"],
            vy=spec["vy"],
            nu=spec["nu"],
            sigma=spec["sigma"],
            num_samples=10000,
            dt=0.001,
            seed=42 if r_name == "in_dist" else 43,
        )
        wce_mean, wce_var = wce_ex[0], (wce_ex[1:] ** 2).sum(dim=0)
        w1_wce = _compute_w1_2d(wce_ex[..., -1], mc_ref["samples_final"], idx_set)
        classical_floors[r_name] = {
            "rel_l2_mean_vs_mc": relative_l2_error(wce_mean, mc_ref["mean"]),
            "rel_l2_var_vs_mc": relative_l2_error(wce_var, mc_ref["var"]),
            "w1_T": w1_wce,
            "mc_sec": float(mc_ref["elapsed_sec"]),
        }
        regimes[r_name] = {**spec, "exact_wce": wce_ex, "mc": mc_ref}
        print(
            f"[2D Classical WCE floor {r_name}] Mean={classical_floors[r_name]['rel_l2_mean_vs_mc']:.4f}, "
            f"Var={classical_floors[r_name]['rel_l2_var_vs_mc']:.4f}, W1={w1_wce:.4f} (MC 10k={mc_ref['elapsed_sec']:.1f}s)",
            flush=True,
        )

    val_set = _build_val_set()
    mc_train, mc_train_gen_sec = _generate_2d_mc_dataset(idx_set, xg, tg, n_inst=16, n_mc=128, dt=0.002, seed=42)
    print(f"[2D WCE-NO train MC (16x128=2048 paths)] generated in {mc_train_gen_sec:.2f}s", flush=True)

    if args.augment_2d:
        summary = json.loads(out_path.read_text(encoding="utf-8"))
        per_seed = []
        model_mom_s42: PIWCEDeepONet2D | None = None
        for s in SEEDS:
            model, train_sec, n_params = _train_wce_no_moment_2d(idx_set, chaos_feats, mc_train, xg, tg, s)
            if s == 42:
                model_mom_s42 = model
            metrics = _eval_model_2d(model, u0_test_sens, chaos_feats, idx_set, eval_grids, regimes)
            metrics["seed"] = s
            metrics["train_sec"] = train_sec
            metrics["params"] = n_params
            per_seed.append(metrics)
            print(
                f"  -> [wce_no_moment_2d s={s}] InDist(E={metrics['in_dist']['rel_l2_mean_vs_mc']:.4f}, "
                f"V={metrics['in_dist']['rel_l2_var_vs_mc']:.4f}, W1={metrics['in_dist']['w1_T']:.4f}) | "
                f"OOD(E={metrics['ood_sigma']['rel_l2_mean_vs_mc']:.4f}, "
                f"V={metrics['ood_sigma']['rel_l2_var_vs_mc']:.4f}, W1={metrics['ood_sigma']['w1_T']:.4f}) "
                f"train={train_sec:.1f}s infer={metrics['infer_ms']:.2f}ms",
                flush=True,
            )

        agg_entry: Dict = {
            "params": per_seed[0]["params"],
            "train_sec": _agg([x["train_sec"] for x in per_seed]),
            "infer_ms": _agg([x["infer_ms"] for x in per_seed]),
            "per_seed": per_seed,
        }
        for r_name in ("in_dist", "ood_sigma"):
            agg_entry[r_name] = {
                mk: _agg([x[r_name][mk] for x in per_seed])
                for mk in ("rel_l2_mean_vs_mc", "rel_l2_var_vs_mc", "rel_l2_mean_vs_wce", "rel_l2_var_vs_wce", "w1_T")
            }
        summary["models"]["wce_no_moment_2d"] = agg_entry
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        assert model_mom_s42 is not None
        model_pi_s42, _, _ = _train_pi_wce_2d(idx_set, chaos_feats, val_set, 42, hard_ic=True, three_tier=True)
        model_soft_s42, _, _ = _train_pi_wce_2d(idx_set, chaos_feats, val_set, 42, hard_ic=False, three_tier=False)
        model_mod_s42, _, _ = _train_wce_no_2d(idx_set, chaos_feats, mc_train, xg, tg, 42)
        models_s42 = {
            "pi_wce_2d": model_pi_s42,
            "soft_ic_2d": model_soft_s42,
            "wce_no_moment_2d": model_mom_s42,
            "wce_no_2d": model_mod_s42,
        }
        summary["sigma_sweep_2d"] = _evaluate_sigma_sweep_2d(
            models_s42, u0_test_eval, u0_test_sens, chaos_feats, idx_set, xg, tg
        )
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _save_terminal_ood_fields(
            models_s42,
            u0_test_sens,
            chaos_feats,
            idx_set,
            xg,
            tg,
            regimes["ood_sigma"],
            Path("results/revision/spde_2d_fields.npz"),
        )
        print(f"Augmented 2D benchmark JSON in {out_path}", flush=True)
        return

    ad_scaling = _run_2d_ad_scaling_audit()

    summary: Dict = {
        "config": {
            "domain": "[0, 1)^2",
            "t_max": T_MAX,
            "K_t": 4,
            "P": 2,
            "J": idx_set.num_indices,
            "sensor_grid": [SENSOR_SIDE, SENSOR_SIDE],
            "eval_grid": [EVAL_SIDE, EVAL_SIDE, EVAL_NT],
            "epochs": EPOCHS,
            "seeds": list(SEEDS),
            "sigma_train_range": list(SIGMA_RANGE),
            "regimes": regimes_spec,
        },
        "classical_wce_floor": classical_floors,
        "wce_no_mc_gen_sec": mc_train_gen_sec,
        "ad_scaling_2d": ad_scaling,
        "models": {},
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 1. PI-WCE-DeepONet 2D (3-tier, hard IC, 0 MC)
    # 2. PI-WCE 2D (Soft-IC, 0 MC)
    # 3. WCE-NO 2D (Supervised, 2,048 MC)
    runners = [
        ("pi_wce_2d", lambda s: _train_pi_wce_2d(idx_set, chaos_feats, val_set, s, hard_ic=True, three_tier=True)),
        ("soft_ic_2d", lambda s: _train_pi_wce_2d(idx_set, chaos_feats, val_set, s, hard_ic=False, three_tier=False)),
        ("wce_no_2d", lambda s: _train_wce_no_2d(idx_set, chaos_feats, mc_train, xg, tg, s)),
    ]

    for m_key, train_fn in runners:
        per_seed = []
        for s in SEEDS:
            model, train_sec, n_params = train_fn(s)
            metrics = _eval_model_2d(model, u0_test_sens, chaos_feats, idx_set, eval_grids, regimes)
            metrics["seed"] = s
            metrics["train_sec"] = train_sec
            metrics["params"] = n_params
            per_seed.append(metrics)
            print(
                f"  -> [{m_key} s={s}] InDist(E={metrics['in_dist']['rel_l2_mean_vs_mc']:.4f}, "
                f"V={metrics['in_dist']['rel_l2_var_vs_mc']:.4f}, W1={metrics['in_dist']['w1_T']:.4f}) | "
                f"OOD(E={metrics['ood_sigma']['rel_l2_mean_vs_mc']:.4f}, "
                f"V={metrics['ood_sigma']['rel_l2_var_vs_mc']:.4f}, W1={metrics['ood_sigma']['w1_T']:.4f}) "
                f"train={train_sec:.1f}s infer={metrics['infer_ms']:.2f}ms",
                flush=True,
            )

        agg_entry: Dict = {
            "params": per_seed[0]["params"],
            "train_sec": _agg([x["train_sec"] for x in per_seed]),
            "infer_ms": _agg([x["infer_ms"] for x in per_seed]),
            "per_seed": per_seed,
        }
        for r_name in ("in_dist", "ood_sigma"):
            agg_entry[r_name] = {
                mk: _agg([x[r_name][mk] for x in per_seed])
                for mk in ("rel_l2_mean_vs_mc", "rel_l2_var_vs_mc", "rel_l2_mean_vs_wce", "rel_l2_var_vs_wce", "w1_T")
            }
        summary["models"][m_key] = agg_entry
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved complete 2D benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
