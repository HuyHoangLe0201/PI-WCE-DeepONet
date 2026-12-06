"""Run 10-baseline + PI-WCE-DeepONet benchmark suite on Advection-Diffusion and Burgers.

Trains and evaluates 11 models on both benchmarks and saves full spatial
response curves (mean, variance, std) plus scalar metrics for plotting.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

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
    solve_mc_burgers_1d,
)
from src.training import (
    compute_advection_diffusion_wce_loss,
    compute_burgers_wce_loss,
    mean_wasserstein_1,
    relative_l2_error,
)
from src.utils import load_config, resolve_device, set_seed
from src.wce import (
    MultiIndexSet,
    WickTripleProduct,
    eval_cosine_basis,
    eval_spacetime_basis,
    eval_wick_hermite_basis,
)

MODEL_SPECS: List[Tuple[str, str]] = [
    ("pi_wce_ours", "PI-WCE-DeepONet (Ours)"),
    ("wce_no", "WCE-NO (Supervised)"),
    ("kl_pi_deeponet", "KL-PI-DeepONet"),
    ("pi_wce_meanpool", "PI-WCE (Mean-Pool)"),
    ("pi_wce_softic", "PI-WCE (Soft-IC)"),
    ("wce_p1", "Truncated WCE (P=1)"),
    ("fno_2d", "FNO-2D (Supervised)"),
    ("vanilla_deeponet", "Vanilla DeepONet"),
    ("sdeonet", "SDEONet (Pathwise)"),
    ("gpc_deeponet", "gPC-DeepONet"),
    ("meanfield_pi", "Mean-Field PI-DeepONet"),
]


def _normalize_advdiff_theta(
    v: torch.Tensor, nu: torch.Tensor, sigma: torch.Tensor, prob: Dict
) -> torch.Tensor:
    v_lo, v_hi = prob["advection_range"]
    nu_lo, nu_hi = prob["diffusion_range"]
    s_lo, s_hi = prob["noise_amplitude_range"]
    return torch.stack(
        [
            2.0 * (v - v_lo) / (v_hi - v_lo) - 1.0,
            2.0 * (nu - nu_lo) / (nu_hi - nu_lo) - 1.0,
            2.0 * (sigma - s_lo) / (s_hi - s_lo) - 1.0,
        ],
        dim=-1,
    )


def _normalize_burgers_theta(
    nu: torch.Tensor, sigma: torch.Tensor, prob: Dict
) -> torch.Tensor:
    nu_lo, nu_hi = prob["viscosity_range"]
    s_lo, s_hi = prob["noise_amplitude_range"]
    return torch.stack(
        [
            2.0 * (nu - nu_lo) / (nu_hi - nu_lo) - 1.0,
            2.0 * (sigma - s_lo) / (s_hi - s_lo) - 1.0,
        ],
        dim=-1,
    )


def _sample_ic_pair(
    bs: int, x_sens: torch.Tensor, x_col: torch.Tensor, gen: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = x_sens.device
    c0 = torch.empty((bs, 1), device=device).uniform_(0.5, 1.5, generator=gen)
    u0_s = c0.expand(bs, x_sens.numel()).clone()
    u0_c = c0.expand(bs, x_col.numel()).clone()
    for k in range(1, 4):
        ak = torch.empty((bs, 1), device=device).uniform_(-0.5, 0.5, generator=gen) / k
        bk = torch.empty((bs, 1), device=device).uniform_(-0.5, 0.5, generator=gen) / k
        ang_s = 2.0 * math.pi * k * x_sens.unsqueeze(0)
        ang_c = 2.0 * math.pi * k * x_col.unsqueeze(0)
        u0_s = u0_s + ak * torch.cos(ang_s) + bk * torch.sin(ang_s)
        u0_c = u0_c + ak * torch.cos(ang_c) + bk * torch.sin(ang_c)
    return u0_s, u0_c


def _generate_mc_dataset(
    benchmark: str,
    cfg: Dict,
    n_inst: int,
    n_mc: int,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    device: torch.device,
    seed: int,
) -> Dict[str, torch.Tensor]:
    """Generate shared supervised MC dataset (u0, theta, mean, var, paths, xi)."""
    gen = torch.Generator(device=device).manual_seed(seed + 1000)
    prob = cfg["problem"]
    u0_list, th_list, mean_list, var_list, paths_list = [], [], [], [], []
    for i in range(n_inst):
        u0 = sample_periodic_initial_conditions(1, x_grid, generator=gen).squeeze(0)
        if benchmark == "advdiff":
            v = float(torch.empty(1, device=device).uniform_(*prob["advection_range"], generator=gen))
            nu = float(torch.empty(1, device=device).uniform_(*prob["diffusion_range"], generator=gen))
            sig = float(torch.empty(1, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen))
            th = _normalize_advdiff_theta(
                torch.tensor([v], device=device),
                torch.tensor([nu], device=device),
                torch.tensor([sig], device=device),
                prob,
            ).squeeze(0)
            mc = solve_mc_advection_diffusion(
                u0, t_grid, v=v, nu=nu, sigma=sig, num_samples=n_mc, dt=0.002, seed=seed + i
            )
        else:
            nu = float(torch.empty(1, device=device).uniform_(*prob["viscosity_range"], generator=gen))
            sig = float(torch.empty(1, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen))
            th = _normalize_burgers_theta(
                torch.tensor([nu], device=device),
                torch.tensor([sig], device=device),
                prob,
            ).squeeze(0)
            mc = solve_mc_burgers_1d(
                u0,
                t_grid,
                nu=nu,
                sigma=sig,
                num_modes_kx=cfg["wce"]["num_spatial_modes_Kx"],
                num_samples=n_mc,
                dt=0.002,
                seed=seed + i,
            )
        u0_list.append(u0)
        th_list.append(th)
        mean_list.append(mc["mean"])
        var_list.append(mc["var"])
        paths_list.append(mc["samples_final"][: min(64, n_mc)])  # (S_sub, Nx)

    return {
        "u0": torch.stack(u0_list),
        "theta": torch.stack(th_list),
        "mean": torch.stack(mean_list),
        "var": torch.stack(var_list),
        "samples_final": torch.stack(paths_list),
    }


def _build_pi_wce_model(
    cfg: Dict,
    param_dim: int,
    chaos_feat_dim: int,
    max_modes: int,
    device: torch.device,
    use_orth: bool = True,
    hard_ic: bool = True,
    use_v2: bool = False,
) -> PIWCEDeepONet:
    m_cfg = cfg["model"]
    if use_v2:
        latent_r = 128 if param_dim == 3 else 256
        mean_r = 64 if param_dim == 3 else 128
        num_fx, num_ft = 6, 3
    else:
        latent_r = m_cfg["latent_dim_r"]
        mean_r = None
        num_fx, num_ft = 4, 0
    return PIWCEDeepONet(
        branch_sensors=m_cfg["branch_sensors"],
        param_dim=param_dim,
        chaos_feat_dim=chaos_feat_dim,
        branch_hidden_dims=m_cfg["branch_hidden_dims"],
        trunk_hidden_dims=m_cfg["trunk_hidden_dims"],
        chaos_embed_dims=m_cfg["chaos_embed_dims"],
        latent_dim_r=latent_r,
        activation=m_cfg["activation"],
        num_fourier_x=num_fx,
        num_fourier_t=num_ft,
        hard_ic_higher_modes=hard_ic,
        hard_ic_mode0=hard_ic,
        max_wce_modes=max_modes,
        use_orthogonal_mode_embed=use_orth,
        decoupled_mean_net=use_v2,
        mean_latent_dim_r=mean_r,
    ).to(device)


def _train_pi_wce_variant(
    benchmark: str,
    cfg: Dict,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct | None,
    x_sens: torch.Tensor,
    x_col: torch.Tensor,
    t_col: torch.Tensor,
    chaos_feats: torch.Tensor,
    device: torch.device,
    epochs: int,
    bs: int,
    use_orth: bool = True,
    hard_ic: bool = True,
    parseval: bool = True,
    seed: int = 42,
    use_v2: bool = False,
) -> Tuple[PIWCEDeepONet, float]:
    prob = cfg["problem"]
    param_dim = 3 if benchmark == "advdiff" else 2
    model = _build_pi_wce_model(
        cfg,
        param_dim,
        chaos_feats.shape[1],
        index_set.num_indices,
        device,
        use_orth,
        hard_ic,
        use_v2=use_v2,
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)
    gen = torch.Generator(device=device).manual_seed(seed)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        if use_v2:
            shift = float(torch.rand(1, device=device, generator=gen))
            x_use = (x_col + shift) % 1.0
        else:
            x_use = x_col
        u0_s, u0_c = _sample_ic_pair(bs, x_sens, x_use, gen)
        if benchmark == "advdiff":
            v = torch.empty(bs, device=device).uniform_(*prob["advection_range"], generator=gen)
            nu = torch.empty(bs, device=device).uniform_(*prob["diffusion_range"], generator=gen)
            sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
            th = _normalize_advdiff_theta(v, nu, sig, prob)
        else:
            nu = torch.empty(bs, device=device).uniform_(*prob["viscosity_range"], generator=gen)
            sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
            th = _normalize_burgers_theta(nu, sig, prob)

        if use_v2:
            active_order = index_set.p
            n_act = index_set.num_indices
        else:
            active_order = min(index_set.p, 1 + (ep * index_set.p) // max(1, epochs // 2))
            n_act = index_set.order_end[active_order]
        pred = model(
            u0_s,
            th,
            x_use,
            t_col,
            chaos_feats,
            return_derivs=True,
            active_modes_end=n_act,
            noise_amp=sig,
            chaos_orders=index_set.orders.to(device),
        )
        causal_eps = 1.0 if use_v2 else 0.0
        order2_w = 0.5 if use_v2 else 1.0
        if benchmark == "advdiff":
            losses = compute_advection_diffusion_wce_loss(
                pred,
                u0_c,
                v,
                nu,
                sig,
                t_col,
                index_set,
                active_order,
                lambda_ic=10.0,
                parseval_loss=True if use_v2 else parseval,
                causal_eps=causal_eps,
                order2_weight=order2_w,
            )
        else:
            losses = compute_burgers_wce_loss(
                pred,
                u0_c,
                nu,
                sig,
                x_use,
                t_col,
                index_set,
                triple_product,
                cfg["wce"]["num_spatial_modes_Kx"],
                cfg["wce"]["num_temporal_modes_Kt"],
                active_order,
                lambda_ic=10.0,
                parseval_loss=True if use_v2 else parseval,
                causal_eps=causal_eps,
                order2_weight=order2_w,
            )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    return model, time.perf_counter() - t0


def _train_wce_no(
    benchmark: str,
    cfg: Dict,
    index_set: MultiIndexSet,
    chaos_feats: torch.Tensor,
    mc_data: Dict[str, torch.Tensor],
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    device: torch.device,
    epochs: int,
) -> Tuple[PIWCEDeepONet, float]:
    param_dim = 3 if benchmark == "advdiff" else 2
    model = _build_pi_wce_model(
        cfg, param_dim, chaos_feats.shape[1], index_set.num_indices, device, True, True
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)
    sig_lo, sig_hi = cfg["problem"]["noise_amplitude_range"]
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        # Recover unnormalized sigma from last column of theta
        sig = 0.5 * (mc_data["theta"][:, -1] + 1.0) * (sig_hi - sig_lo) + sig_lo
        u_modes = model(
            mc_data["u0"],
            mc_data["theta"],
            x_grid,
            t_grid,
            chaos_feats,
            return_derivs=False,
            noise_amp=sig,
            chaos_orders=index_set.orders.to(device),
        )["u"]
        mean_p = u_modes[:, 0]
        var_p = (u_modes[:, 1:] ** 2).sum(dim=1)
        loss = F.mse_loss(mean_p, mc_data["mean"]) + 5.0 * F.mse_loss(var_p, mc_data["var"])
        loss.backward()
        opt.step()
        sched.step()
    return model, time.perf_counter() - t0


def _train_kl_pi_deeponet(
    benchmark: str,
    cfg: Dict,
    m_total: int,
    x_sens: torch.Tensor,
    device: torch.device,
    epochs: int,
    bs: int,
    seed: int,
) -> Tuple[VanillaKLPIDeepONet, float]:
    prob = cfg["problem"]
    param_dim = 3 if benchmark == "advdiff" else 2
    model = VanillaKLPIDeepONet(
        branch_sensors=x_sens.numel(),
        param_dim=param_dim,
        kl_dim_m=m_total,
        hidden_dims=[128, 128, 128],
        latent_dim_r=64,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)
    gen = torch.Generator(device=device).manual_seed(seed + 77)
    n_pts = 256
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        u0_s, _ = _sample_ic_pair(bs, x_sens, x_sens, gen)
        if benchmark == "advdiff":
            v = torch.empty(bs, device=device).uniform_(*prob["advection_range"], generator=gen)
            nu = torch.empty(bs, device=device).uniform_(*prob["diffusion_range"], generator=gen)
            sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
            th = _normalize_advdiff_theta(v, nu, sig, prob)
            kx = 1
        else:
            nu = torch.empty(bs, device=device).uniform_(*prob["viscosity_range"], generator=gen)
            sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
            th = _normalize_burgers_theta(nu, sig, prob)
            kx = cfg["wce"]["num_spatial_modes_Kx"]

        xi = torch.randn((bs, m_total), device=device, generator=gen)
        x_p = torch.rand((bs, n_pts, 1), device=device, generator=gen, requires_grad=True)
        t_p = torch.rand((bs, n_pts, 1), device=device, generator=gen, requires_grad=True)

        u = model(u0_s, th, xi, x_p, t_p)
        u_t = torch.autograd.grad(u.sum(), t_p, create_graph=True)[0].squeeze(-1)
        u_x = torch.autograd.grad(u.sum(), x_p, create_graph=True)[0].squeeze(-1)
        u_xx = torch.autograd.grad(u_x.sum(), x_p, create_graph=True)[0].squeeze(-1)

        if benchmark == "advdiff":
            m_b = eval_cosine_basis(t_p.reshape(-1), m_total).view(bs, n_pts, m_total)
            dw = (xi.unsqueeze(1) * m_b).sum(dim=-1)
            res = u_t + v.view(-1, 1) * u_x - nu.view(-1, 1) * u_xx - sig.view(-1, 1) * u * dw + 0.5 * (sig.view(-1, 1) ** 2) * u
        else:
            kt = cfg["wce"]["num_temporal_modes_Kt"]
            from src.wce.spacetime_basis import eval_spatial_fourier_basis
            e_x = eval_spatial_fourier_basis(x_p.reshape(-1), kx).view(bs, n_pts, kx)
            m_t = eval_cosine_basis(t_p.reshape(-1), kt).view(bs, n_pts, kt)
            psi = torch.einsum("bpj,bpk->bpjk", e_x, m_t).reshape(bs, n_pts, m_total)
            dw = (xi.unsqueeze(1) * psi).sum(dim=-1)
            res = u_t + u * u_x - nu.view(-1, 1) * u_xx - sig.view(-1, 1) * u * dw + 0.5 * (sig.view(-1, 1) ** 2) * kx * u

        # IC + Periodic BC
        x_ic = x_sens.view(1, -1, 1).expand(bs, -1, 1)
        t_ic = torch.zeros_like(x_ic)
        loss_ic = F.mse_loss(model(u0_s, th, xi, x_ic, t_ic), u0_s)
        t_bc = torch.rand((bs, 32, 1), device=device, generator=gen)
        loss_bc = F.mse_loss(
            model(u0_s, th, xi, torch.zeros_like(t_bc), t_bc),
            model(u0_s, th, xi, torch.ones_like(t_bc), t_bc),
        )
        loss = res.pow(2).mean() + 10.0 * loss_ic + 5.0 * loss_bc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model, time.perf_counter() - t0


def _train_supervised_moment_models(
    benchmark: str,
    cfg: Dict,
    mc_data: Dict[str, torch.Tensor],
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    m_total: int,
    device: torch.device,
    epochs: int,
    seed: int,
) -> Dict[str, Tuple[torch.nn.Module, float]]:
    param_dim = 3 if benchmark == "advdiff" else 2
    n_x, n_t = x_grid.numel(), t_grid.numel()
    xx, tt = torch.meshgrid(x_grid, t_grid, indexing="ij")
    out: Dict[str, Tuple[torch.nn.Module, float]] = {}

    # 1. FNO-2D
    fno = FNO1dSpaceTime(param_dim=param_dim).to(device)
    opt = torch.optim.Adam(fno.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)
    t0 = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        mp, vp = fno(mc_data["u0"], mc_data["theta"], x_grid, t_grid)
        loss = F.mse_loss(mp, mc_data["mean"]) + 5.0 * F.mse_loss(vp, mc_data["var"])
        loss.backward()
        opt.step()
        sched.step()
    out["fno_2d"] = (fno, time.perf_counter() - t0)

    # 2. Vanilla DeepONet
    vdon = VanillaMomentDeepONet(n_x, param_dim).to(device)
    opt = torch.optim.Adam(vdon.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)
    t0 = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        mp, vp = vdon(mc_data["u0"], mc_data["theta"], xx, tt)
        loss = F.mse_loss(mp.view(-1, n_x, n_t), mc_data["mean"]) + 5.0 * F.mse_loss(
            vp.view(-1, n_x, n_t), mc_data["var"]
        )
        loss.backward()
        opt.step()
        sched.step()
    out["vanilla_deeponet"] = (vdon, time.perf_counter() - t0)

    # 3. SDEONet (pathwise supervised)
    sdeo = SDEONet(n_x, param_dim, m_total).to(device)
    opt = torch.optim.Adam(sdeo.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)
    gen = torch.Generator(device=device).manual_seed(seed + 303)
    n_inst, n_s = mc_data["samples_final"].shape[0], mc_data["samples_final"].shape[1]
    t_final = torch.ones_like(x_grid)
    t0 = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        s_idx = torch.randint(0, n_s, (n_inst,), device=device, generator=gen)
        xi = torch.randn((n_inst, m_total), device=device, generator=gen)
        u_pred_st = sdeo(mc_data["u0"], mc_data["theta"], xi, xx, tt).view(n_inst, n_x, n_t)
        u_pred_T = sdeo(mc_data["u0"], mc_data["theta"], xi, x_grid, t_final)
        target_st = mc_data["mean"] + torch.sqrt(mc_data["var"].clamp(min=1e-8)) * xi[:, :1].unsqueeze(-1)
        target_T = mc_data["samples_final"][torch.arange(n_inst, device=device), s_idx]
        loss = F.mse_loss(u_pred_st, target_st) + F.mse_loss(u_pred_T, target_T)
        loss.backward()
        opt.step()
        sched.step()
    out["sdeonet"] = (sdeo, time.perf_counter() - t0)

    # 4. gPC-DeepONet (Hermite order-1/2 supervised surrogate)
    gpc_idx = MultiIndexSet(num_modes_k=m_total, max_order_p=2)
    gpc = GPCDeeponet(n_x, param_dim, gpc_idx.num_indices).to(device)
    opt = torch.optim.Adam(gpc.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)
    t0 = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        coeffs = gpc.forward_modes(mc_data["u0"], mc_data["theta"], xx, tt).view(
            n_inst, gpc_idx.num_indices, n_x, n_t
        )
        mp = coeffs[:, 0]
        vp = (coeffs[:, 1:] ** 2).sum(dim=1)
        loss = F.mse_loss(mp, mc_data["mean"]) + 5.0 * F.mse_loss(vp, mc_data["var"])
        loss.backward()
        opt.step()
        sched.step()
    out["gpc_deeponet"] = (gpc, time.perf_counter() - t0)

    return out


def _train_meanfield_pi(
    benchmark: str,
    cfg: Dict,
    x_sens: torch.Tensor,
    device: torch.device,
    epochs: int,
    bs: int,
    seed: int,
) -> Tuple[MeanFieldPIDeepONet, float]:
    prob = cfg["problem"]
    param_dim = 3 if benchmark == "advdiff" else 2
    model = MeanFieldPIDeepONet(x_sens.numel(), param_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator(device=device).manual_seed(seed + 909)
    n_pts = 256
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        u0_s, _ = _sample_ic_pair(bs, x_sens, x_sens, gen)
        if benchmark == "advdiff":
            v = torch.empty(bs, device=device).uniform_(*prob["advection_range"], generator=gen)
            nu = torch.empty(bs, device=device).uniform_(*prob["diffusion_range"], generator=gen)
            sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
            th = _normalize_advdiff_theta(v, nu, sig, prob)
        else:
            nu = torch.empty(bs, device=device).uniform_(*prob["viscosity_range"], generator=gen)
            sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
            th = _normalize_burgers_theta(nu, sig, prob)

        x_p = torch.rand((bs, n_pts, 1), device=device, generator=gen, requires_grad=True)
        t_p = torch.rand((bs, n_pts, 1), device=device, generator=gen, requires_grad=True)
        u = model.forward_mean(u0_s, th, x_p, t_p)
        u_t = torch.autograd.grad(u.sum(), t_p, create_graph=True)[0].squeeze(-1)
        u_x = torch.autograd.grad(u.sum(), x_p, create_graph=True)[0].squeeze(-1)
        u_xx = torch.autograd.grad(u_x.sum(), x_p, create_graph=True)[0].squeeze(-1)
        if benchmark == "advdiff":
            res = u_t + v.view(-1, 1) * u_x - nu.view(-1, 1) * u_xx
        else:
            res = u_t + u * u_x - nu.view(-1, 1) * u_xx
        x_ic = x_sens.view(1, -1, 1).expand(bs, -1, 1)
        loss_ic = F.mse_loss(model.forward_mean(u0_s, th, x_ic, torch.zeros_like(x_ic)), u0_s)
        loss = res.pow(2).mean() + 10.0 * loss_ic
        loss.backward()
        opt.step()
    return model, time.perf_counter() - t0


def run_benchmark(
    benchmark: str,
    cfg: Dict,
    device: torch.device,
    epochs: int,
    mc_samples: int,
    out_dir: Path,
    ours_ckpt: str | None = None,
) -> Dict[str, Dict[str, float]]:
    print(f"\n=== Running 10-Baseline Suite on {benchmark.upper()} (epochs={epochs}, device={device}) ===")
    set_seed(cfg["seed"])
    prob = cfg["problem"]
    wce_cfg = cfg["wce"]
    n_x = 64
    n_t = 21
    bs = 16 if device.type == "cuda" else 8
    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, n_t, device=device)
    x_col = torch.linspace(0.0, 1.0, 32 if device.type == "cpu" else 64, device=device)[:-1]
    t_col = torch.linspace(0.0, 1.0, 16 if device.type == "cpu" else 32, device=device)

    if benchmark == "advdiff":
        m_total = wce_cfg["num_noise_modes_K"]
        index_set = MultiIndexSet(num_modes_k=m_total, max_order_p=wce_cfg["chaos_order_P"])
        index_set_p1 = MultiIndexSet(num_modes_k=m_total, max_order_p=1)
        triple_product = None
        chaos_feats = index_set.features(device=device)
        chaos_feats_p1 = index_set_p1.features(device=device)
        # Test case: v=0.6, nu=0.05, sigma=0.20
        v_t = torch.tensor([0.6], device=device)
        nu_t = torch.tensor([0.05], device=device)
        sig_t = torch.tensor([0.20], device=device)
        th_test = _normalize_advdiff_theta(v_t, nu_t, sig_t, prob)
    else:
        kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
        m_total = kx * kt
        index_set = MultiIndexSet(num_modes_k=m_total, max_order_p=wce_cfg["chaos_order_P"])
        index_set_p1 = MultiIndexSet(num_modes_k=m_total, max_order_p=1)
        triple_product = WickTripleProduct(index_set).to(device)
        triple_p1 = WickTripleProduct(index_set_p1).to(device)
        chaos_feats = index_set.features(device=device)
        chaos_feats_p1 = index_set_p1.features(device=device)
        # OOD Test case: nu=0.03, sigma=0.30
        nu_t = torch.tensor([0.03], device=device)
        sig_t = torch.tensor([0.30], device=device)
        th_test = _normalize_burgers_theta(nu_t, sig_t, prob)

    gen_test = torch.Generator(device="cpu").manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(1, x_grid.cpu(), generator=gen_test).to(device)

    if benchmark == "advdiff":
        mc_ref = solve_mc_advection_diffusion(
            u0_test.squeeze(0), t_grid, v=0.6, nu=0.05, sigma=0.20, num_samples=mc_samples, dt=0.001, seed=999
        )
    else:
        mc_ref = solve_mc_burgers_1d(
            u0_test.squeeze(0),
            t_grid,
            nu=0.03,
            sigma=0.30,
            num_modes_kx=wce_cfg["num_spatial_modes_Kx"],
            num_samples=mc_samples,
            dt=0.001,
            seed=999,
        )

    mean_ref = mc_ref["mean"]  # (Nx, Nt)
    var_ref = mc_ref["var"]
    samples_ref_T = mc_ref["samples_final"]  # (N_mc, Nx)

    # Shared supervised MC dataset
    mc_data = _generate_mc_dataset(
        benchmark,
        cfg,
        n_inst=16 if device.type == "cuda" else 10,
        n_mc=256 if device.type == "cuda" else 96,
        x_grid=x_grid,
        t_grid=t_grid,
        device=device,
        seed=cfg["seed"],
    )

    # Train all 11 models (or load pre-trained 5000-epoch GPU checkpoint for Ours)
    models: Dict[str, Tuple[object, float]] = {}
    if ours_ckpt:
        param_dim = 3 if benchmark == "advdiff" else 2
        sd = torch.load(ours_ckpt, map_location=device, weights_only=True)
        has_orth = "mode_embed" in sd
        max_m = sd["mode_embed"].shape[0] if has_orth else index_set.num_indices
        ours_mdl = _build_pi_wce_model(
            cfg, param_dim, chaos_feats.shape[1], max_m, device, has_orth, True
        )
        ours_mdl.load_state_dict(sd)
        models["pi_wce_ours"] = (ours_mdl, 0.0)
        print(f"  Loaded pre-trained Ours checkpoint from {ours_ckpt}")
    else:
        models["pi_wce_ours"] = _train_pi_wce_variant(
            benchmark, cfg, index_set, triple_product, x_grid, x_col, t_col, chaos_feats,
            device, epochs, bs, use_orth=True, hard_ic=True, parseval=True, seed=cfg["seed"], use_v2=True
        )
    models["pi_wce_meanpool"] = _train_pi_wce_variant(
        benchmark, cfg, index_set, triple_product, x_grid, x_col, t_col, chaos_feats,
        device, epochs, bs, use_orth=False, hard_ic=True, parseval=False, seed=cfg["seed"] + 1
    )
    models["pi_wce_softic"] = _train_pi_wce_variant(
        benchmark, cfg, index_set, triple_product, x_grid, x_col, t_col, chaos_feats,
        device, epochs, bs, use_orth=True, hard_ic=False, parseval=True, seed=cfg["seed"] + 2
    )
    models["wce_p1"] = _train_pi_wce_variant(
        benchmark,
        cfg,
        index_set_p1,
        triple_p1 if benchmark == "burgers" else None,
        x_grid,
        x_col,
        t_col,
        chaos_feats_p1,
        device,
        epochs,
        bs,
        use_orth=True,
        hard_ic=True,
        parseval=True,
        seed=cfg["seed"] + 3,
    )
    models["wce_no"] = _train_wce_no(
        benchmark, cfg, index_set, chaos_feats, mc_data, x_grid, t_grid, device, epochs
    )
    models["kl_pi_deeponet"] = _train_kl_pi_deeponet(
        benchmark, cfg, m_total, x_grid, device, epochs, bs, cfg["seed"]
    )
    sup_models = _train_supervised_moment_models(
        benchmark, cfg, mc_data, x_grid, t_grid, m_total, device, epochs, cfg["seed"]
    )
    models.update(sup_models)
    models["meanfield_pi"] = _train_meanfield_pi(
        benchmark, cfg, x_grid, device, epochs, bs, cfg["seed"]
    )

    # Evaluate all 11 models on test case
    xx, tt = torch.meshgrid(x_grid, t_grid, indexing="ij")
    metrics_out: Dict[str, Dict[str, float]] = {}
    npz_payload: Dict[str, np.ndarray] = {
        "x_eval": x_grid.detach().cpu().numpy(),
        "u0_test": u0_test.squeeze(0).detach().cpu().numpy(),
        "mean_ref_T": mean_ref[:, -1].detach().cpu().numpy(),
        "var_ref_T": var_ref[:, -1].detach().cpu().numpy(),
    }

    with torch.no_grad():
        for slug, label in MODEL_SPECS:
            mdl, train_s = models[slug]
            mdl.eval()
            t_inf0 = time.perf_counter()
            if slug in ("pi_wce_ours", "pi_wce_meanpool", "pi_wce_softic", "wce_no", "wce_p1"):
                idx_use = index_set_p1 if slug == "wce_p1" else index_set
                cf_use = chaos_feats_p1 if slug == "wce_p1" else chaos_feats
                modes = mdl(
                    u0_test,
                    th_test,
                    x_grid,
                    t_grid,
                    cf_use,
                    return_derivs=False,
                    noise_amp=sig_t,
                    chaos_orders=idx_use.orders.to(device),
                )["u"].squeeze(0)
                m_pred, v_pred = compute_wce_statistics(modes)
            elif slug == "fno_2d":
                m_pred, v_pred = mdl(u0_test, th_test, x_grid, t_grid)
                m_pred, v_pred = m_pred.squeeze(0), v_pred.squeeze(0)
            elif slug == "vanilla_deeponet":
                m_pred, v_pred = mdl(u0_test, th_test, xx, tt)
                m_pred, v_pred = m_pred.view(n_x, n_t), v_pred.view(n_x, n_t)
            elif slug == "gpc_deeponet":
                coeffs = mdl.forward_modes(u0_test, th_test, xx, tt).view(-1, n_x, n_t)
                m_pred = coeffs[0]
                v_pred = (coeffs[1:] ** 2).sum(dim=0)
            elif slug in ("kl_pi_deeponet", "sdeonet"):
                n_eval = 256
                xi_eval = torch.randn((n_eval, m_total), device=device)
                u0_e = u0_test.expand(n_eval, -1)
                th_e = th_test.expand(n_eval, -1)
                if slug == "kl_pi_deeponet":
                    x_e = xx.reshape(1, -1, 1).expand(n_eval, -1, -1)
                    t_e = tt.reshape(1, -1, 1).expand(n_eval, -1, -1)
                    samples = mdl(u0_e, th_e, xi_eval, x_e, t_e).view(n_eval, n_x, n_t)
                else:
                    samples = mdl(u0_e, th_e, xi_eval, xx, tt).view(n_eval, n_x, n_t)
                m_pred = samples.mean(dim=0)
                v_pred = samples.var(dim=0, unbiased=True)
            elif slug == "meanfield_pi":
                m_pred = mdl.forward_mean(u0_test, th_test, xx.reshape(-1, 1), tt.reshape(-1, 1)).view(n_x, n_t)
                v_pred = mdl.forward_var(
                    u0_test, th_test, xx.reshape(-1, 1), tt.reshape(-1, 1), sig_t, m_pred.reshape(1, -1)
                ).view(n_x, n_t)
            else:
                raise ValueError(slug)

            infer_ms = (time.perf_counter() - t_inf0) * 1000.0
            rel_m = relative_l2_error(m_pred, mean_ref)
            rel_v = relative_l2_error(v_pred, var_ref)
            # Gaussian surrogate W1 approximation from predicted mean/std vs MC paths at T
            std_safe = torch.sqrt(v_pred[:, -1].clamp(min=1e-10))
            z = torch.randn((min(500, samples_ref_T.shape[0]), n_x), device=device)
            samp_T = m_pred[:, -1].unsqueeze(0) + std_safe.unsqueeze(0) * z
            w1_t = mean_wasserstein_1(samp_T, samples_ref_T[: samp_T.shape[0]])

            metrics_out[slug] = {
                "label": label,
                "rel_l2_mean": float(rel_m),
                "rel_l2_var": float(rel_v),
                "w1_T": float(w1_t),
                "train_time_s": float(train_s),
                "infer_time_ms": float(infer_ms),
            }
            npz_payload[f"{slug}__mean_T"] = m_pred[:, -1].detach().cpu().numpy()
            npz_payload[f"{slug}__var_T"] = v_pred[:, -1].detach().cpu().numpy()
            print(
                f"  {label:<26s} | RelL2(E)={rel_m:.4f} | RelL2(Var)={rel_v:.4f} | W1={w1_t:.4f} | {train_s:.1f}s"
            )

    np.savez(out_dir / f"responses_{benchmark}.npz", **npz_payload)
    return metrics_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 10-baseline comparison suite.")
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--advdiff-epochs", type=int, default=None)
    parser.add_argument("--burgers-epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--mc-samples", type=int, default=1000)
    parser.add_argument("--output-dir", type=str, default="results/baseline_suite")
    parser.add_argument("--ours-advdiff-ckpt", type=str, default=None)
    parser.add_argument("--ours-burgers-ckpt", type=str, default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_adv = load_config("configs/default.yaml")
    cfg_bur = load_config("configs/burgers.yaml")
    ep_adv = args.advdiff_epochs or args.epochs
    ep_bur = args.burgers_epochs or args.epochs

    summary = {
        "advdiff_epochs": ep_adv,
        "burgers_epochs": ep_bur,
        "device": str(device),
        "mc_samples": args.mc_samples,
        "advdiff": run_benchmark(
            "advdiff", cfg_adv, device, ep_adv, args.mc_samples, out_dir, args.ours_advdiff_ckpt
        ),
        "burgers": run_benchmark(
            "burgers", cfg_bur, device, ep_bur, args.mc_samples, out_dir, args.ours_burgers_ckpt
        ),
    }
    with open(out_dir / "metrics_10baselines.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved 10-baseline suite results to {out_dir}")


if __name__ == "__main__":
    main()
