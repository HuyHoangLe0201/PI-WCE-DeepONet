"""Vectorized solvers, checkpoint loaders, and IC generators for peer-review evaluations."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch

from experiments.run_kaggle_v3_suite import build_v3_model
from src.models import PIWCEDeepONet
from src.utils import load_config
from src.wce import MultiIndexSet, WickTripleProduct, eval_spacetime_basis


def normalize_advdiff_theta(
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


def normalize_burgers_theta(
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


def normalize_ac_theta(
    eps: torch.Tensor, sigma: torch.Tensor, prob: Dict
) -> torch.Tensor:
    e_lo, e_hi = prob["eps_range"]
    s_lo, s_hi = prob["noise_amplitude_range"]
    return torch.stack(
        [
            2.0 * (eps - e_lo) / (e_hi - e_lo) - 1.0,
            2.0 * (sigma - s_lo) / (s_hi - s_lo) - 1.0,
        ],
        dim=-1,
    )


def sample_high_freq_ics(
    n_ic: int,
    x_grid: torch.Tensor,
    generator: torch.Generator | None = None,
    k_max: int = 6,
    decay_power: float = 0.5,
) -> torch.Tensor:
    """Out-of-family smooth periodic ICs with twice the training harmonics and slower decay."""
    device = x_grid.device
    c0 = torch.empty((n_ic, 1), device=device).uniform_(0.5, 1.5, generator=generator)
    u0 = c0.expand(n_ic, x_grid.numel()).clone()
    for k in range(1, k_max + 1):
        scale = float(k) ** (-decay_power)
        ak = torch.empty((n_ic, 1), device=device).uniform_(-0.35, 0.35, generator=generator) * scale
        bk = torch.empty((n_ic, 1), device=device).uniform_(-0.35, 0.35, generator=generator) * scale
        ang = 2.0 * math.pi * k * x_grid.unsqueeze(0)
        u0 = u0 + ak * torch.cos(ang) + bk * torch.sin(ang)
    return u0


def sample_localized_pulse_ics(
    n_ic: int,
    x_grid: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Out-of-family periodic Gaussian pulses (infinite Fourier spectrum)."""
    device = x_grid.device
    c0 = torch.empty((n_ic, 1), device=device).uniform_(0.6, 1.2, generator=generator)
    amp = torch.empty((n_ic, 1), device=device).uniform_(0.4, 0.9, generator=generator)
    x0 = torch.empty((n_ic, 1), device=device).uniform_(0.0, 1.0, generator=generator)
    width = torch.empty((n_ic, 1), device=device).uniform_(0.09, 0.16, generator=generator)
    dist = torch.sin(math.pi * (x_grid.unsqueeze(0) - x0)) / math.pi
    return c0 + amp * torch.exp(-0.5 * (dist / width) ** 2)


def _fast_triple_product(
    u_state: torch.Tensor,
    v_state: torch.Tensor,
    triple_product: WickTripleProduct,
    max_elems: int = 8_000_000,
) -> torch.Tensor:
    """Vectorized sparse Wick triple contraction without redundant 512-item Python loops."""
    idx_a = triple_product.idx_a
    idx_b = triple_product.idx_b
    idx_c = triple_product.idx_c
    vals = triple_product.values
    n_nnz = int(idx_a.numel())
    if n_nnz == 0:
        return torch.zeros_like(u_state)
    bs, _, nx = u_state.shape
    chunk = max(1, min(n_nnz, max_elems // max(1, bs * nx)))
    if chunk >= n_nnz:
        terms = u_state[:, idx_a] * v_state[:, idx_b] * vals.view(1, -1, 1)
        out = torch.zeros_like(u_state)
        out.index_add_(1, idx_c, terms)
        return out
    return triple_product.product(u_state, v_state, chunk_size=chunk)


def solve_classical_wce_burgers_vec(
    u0_batch: torch.Tensor,
    nu: float,
    sigma: float,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    kx: int,
    kt: int,
    dt: float = 1e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast vectorized batched Classical WCE Burgers solver matching benchmark_classical_wce_breakeven.

    Precomputes space-time basis at all time nodes outside the time loop and supports
    both (N_x,) and (B, N_x) initial conditions.
    """
    squeeze_out = u0_batch.ndim == 1
    if squeeze_out:
        u0_batch = u0_batch.unsqueeze(0)
    bs, n_x = u0_batch.shape
    device = u0_batch.device
    j_modes = index_set.num_indices
    n_steps = int(round(t_max / dt))

    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt, t_max=t_max)  # (M, Nx, n_steps+1)

    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device)
    omega = 2.0 * math.pi * freqs
    dealias_mask = (freqs.abs() <= (n_x // 3)).to(torch.complex64)
    exp_full = torch.exp(-nu * (omega ** 2) * dt)

    tgt = index_set.coupling_target.to(device)
    src = index_set.coupling_source.to(device)
    mode = index_set.coupling_mode.to(device)
    weight = index_set.coupling_weight.to(device).view(1, -1, 1, 1)

    # Precompute weighted spatial basis slice (1, Nc, Nx, n_steps+1)
    psi_weighted = sigma * weight * psi_all[mode].unsqueeze(0)

    u = torch.zeros((bs, j_modes, n_x), device=device, dtype=u0_batch.dtype)
    u[:, 0, :] = u0_batch

    rec_map: dict[int, list[int]] = {}
    u_rec: torch.Tensor | None = None
    if t_record is not None:
        u_rec = torch.zeros((bs, j_modes, n_x, int(t_record.numel())), device=device, dtype=u.dtype)
        for out_idx, tv in enumerate(t_record.detach().cpu().tolist()):
            st = int(round(float(tv) / dt))
            rec_map.setdefault(st, []).append(out_idx)
        for out_idx in rec_map.get(0, []):
            u_rec[:, :, :, out_idx] = u

    for step in range(n_steps):
        # Stage 1
        u_hat1 = torch.fft.rfft(u, dim=-1) * dealias_mask
        ux1 = torch.fft.irfft(1j * omega * u_hat1, n=n_x, dim=-1)
        k1 = -_fast_triple_product(u, ux1, triple_product)
        if tgt.numel() > 0:
            f1 = u[:, src] * psi_weighted[:, :, :, step]
            k1.index_add_(1, tgt, f1)

        u_stage = torch.fft.irfft(
            torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        # Stage 2
        u_hat2 = torch.fft.rfft(u_stage, dim=-1) * dealias_mask
        ux2 = torch.fft.irfft(1j * omega * u_hat2, n=n_x, dim=-1)
        k2 = -_fast_triple_product(u_stage, ux2, triple_product)
        if tgt.numel() > 0:
            f2 = u_stage[:, src] * psi_weighted[:, :, :, step + 1]
            k2.index_add_(1, tgt, f2)

        u_det_diff = torch.fft.irfft(
            torch.fft.rfft(u + 0.5 * dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        u = u_det_diff + 0.5 * dt * k2

        if u_rec is not None:
            for out_idx in rec_map.get(step + 1, []):
                u_rec[:, :, :, out_idx] = u

    out = u_rec if u_rec is not None else u
    return out.squeeze(0) if squeeze_out else out


def solve_classical_wce_allen_cahn_vec(
    u0_batch: torch.Tensor,
    eps: float,
    sigma: float,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    kx: int,
    kt: int,
    dt: float = 1e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast vectorized Heun + spectral diffusion Classical WCE solver for 1D Allen-Cahn."""
    squeeze_out = u0_batch.ndim == 1
    if squeeze_out:
        u0_batch = u0_batch.unsqueeze(0)
    bs, n_x = u0_batch.shape
    device = u0_batch.device
    j_modes = index_set.num_indices
    n_steps = int(round(t_max / dt))

    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt, t_max=t_max)

    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device)
    omega = 2.0 * math.pi * freqs
    exp_full = torch.exp(-(eps ** 2) * (omega ** 2) * dt)

    tgt = index_set.coupling_target.to(device)
    src = index_set.coupling_source.to(device)
    mode = index_set.coupling_mode.to(device)
    weight = index_set.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_weighted = sigma * weight * psi_all[mode].unsqueeze(0)

    u = torch.zeros((bs, j_modes, n_x), device=device, dtype=u0_batch.dtype)
    u[:, 0, :] = u0_batch

    rec_map: dict[int, list[int]] = {}
    u_rec: torch.Tensor | None = None
    if t_record is not None:
        u_rec = torch.zeros((bs, j_modes, n_x, int(t_record.numel())), device=device, dtype=u.dtype)
        for out_idx, tv in enumerate(t_record.detach().cpu().tolist()):
            st = int(round(float(tv) / dt))
            rec_map.setdefault(st, []).append(out_idx)
        for out_idx in rec_map.get(0, []):
            u_rec[:, :, :, out_idx] = u

    for step in range(n_steps):
        u2_1 = _fast_triple_product(u, u, triple_product)
        u3_1 = _fast_triple_product(u, u2_1, triple_product)
        k1 = u - u3_1
        if tgt.numel() > 0:
            k1.index_add_(1, tgt, u[:, src] * psi_weighted[:, :, :, step])

        u_stage = torch.fft.irfft(
            torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        u2_2 = _fast_triple_product(u_stage, u_stage, triple_product)
        u3_2 = _fast_triple_product(u_stage, u2_2, triple_product)
        k2 = u_stage - u3_2
        if tgt.numel() > 0:
            k2.index_add_(1, tgt, u_stage[:, src] * psi_weighted[:, :, :, step + 1])

        u_det_diff = torch.fft.irfft(
            torch.fft.rfft(u + 0.5 * dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        u = u_det_diff + 0.5 * dt * k2

        if u_rec is not None:
            for out_idx in rec_map.get(step + 1, []):
                u_rec[:, :, :, out_idx] = u

    out = u_rec if u_rec is not None else u
    return out.squeeze(0) if squeeze_out else out


def solve_classical_wce_advdiff_vec(
    u0_batch: torch.Tensor,
    v: float,
    nu: float,
    sigma: float,
    index_set: MultiIndexSet,
    kx: int,
    kt: int,
    dt: float = 1e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized Heun + integrating-factor Classical WCE solver for space-time Advection-Diffusion."""
    squeeze_out = u0_batch.ndim == 1
    if squeeze_out:
        u0_batch = u0_batch.unsqueeze(0)
    bs, n_x = u0_batch.shape
    device = u0_batch.device
    j_modes = index_set.num_indices
    n_steps = int(round(t_max / dt))

    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt, t_max=t_max)

    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device)
    omega = 2.0 * math.pi * freqs
    # Exact integrating factor for (-i * v * omega - nu * omega^2) * dt
    decay = torch.exp(-nu * (omega ** 2) * dt)
    phase = -v * omega * dt
    exp_full = decay * torch.complex(torch.cos(phase), torch.sin(phase))

    tgt = index_set.coupling_target.to(device)
    src = index_set.coupling_source.to(device)
    mode = index_set.coupling_mode.to(device)
    weight = index_set.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_weighted = sigma * weight * psi_all[mode].unsqueeze(0)

    u = torch.zeros((bs, j_modes, n_x), device=device, dtype=u0_batch.dtype)
    u[:, 0, :] = u0_batch

    rec_map: dict[int, list[int]] = {}
    u_rec: torch.Tensor | None = None
    if t_record is not None:
        u_rec = torch.zeros((bs, j_modes, n_x, int(t_record.numel())), device=device, dtype=u.dtype)
        for out_idx, tv in enumerate(t_record.detach().cpu().tolist()):
            st = int(round(float(tv) / dt))
            rec_map.setdefault(st, []).append(out_idx)
        for out_idx in rec_map.get(0, []):
            u_rec[:, :, :, out_idx] = u

    for step in range(n_steps):
        k1 = torch.zeros_like(u)
        if tgt.numel() > 0:
            k1.index_add_(1, tgt, u[:, src] * psi_weighted[:, :, :, step])
        u_stage = torch.fft.irfft(
            torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        k2 = torch.zeros_like(u)
        if tgt.numel() > 0:
            k2.index_add_(1, tgt, u_stage[:, src] * psi_weighted[:, :, :, step + 1])
        u_det = torch.fft.irfft(
            torch.fft.rfft(u + 0.5 * dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        u = u_det + 0.5 * dt * k2
        if u_rec is not None:
            for out_idx in rec_map.get(step + 1, []):
                u_rec[:, :, :, out_idx] = u

    out = u_rec if u_rec is not None else u
    return out.squeeze(0) if squeeze_out else out


def load_selected_v3_ensemble(
    benchmark: str,
    seeds: Tuple[int, ...] = (42, 43, 44),
    device: torch.device | None = None,
) -> Tuple[List[Tuple[int, PIWCEDeepONet]], Dict, MultiIndexSet]:
    """Load exact Table-3 selected 3-seed PI-WCE-DeepONet v3 models."""
    if device is None:
        device = torch.device("cpu")
    models: List[Tuple[int, PIWCEDeepONet]] = []

    if benchmark == "advdiff":
        cfg = load_config("configs/advdiff_v3.yaml")
        idx_set = MultiIndexSet(num_modes_k=cfg["wce"]["num_noise_modes_K"], max_order_p=cfg["wce"]["chaos_order_P"])
        feats = idx_set.features(device=device)
        for s in seeds:
            ckpt = f"results/kaggle_v3_final/advdiff_v3_s{s}/checkpoint.pt"
            model = build_v3_model(
                cfg, 3, feats.shape[-1], idx_set.num_indices, device, advdiff_override=True
            )
            sd = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(sd)
            model.eval()
            models.append((s, model))
    elif benchmark == "burgers":
        cfg = load_config("configs/burgers_v3.yaml")
        m_tot = cfg["wce"]["num_spatial_modes_Kx"] * cfg["wce"]["num_temporal_modes_Kt"]
        idx_set = MultiIndexSet(num_modes_k=m_tot, max_order_p=cfg["wce"]["chaos_order_P"])
        feats = idx_set.features(device=device)
        for s in seeds:
            ckpt = f"results/kaggle_v3_final/burgers_v3_s{s}/checkpoint_last.pt"
            sd = torch.load(ckpt, map_location=device, weights_only=True)
            model = build_v3_model(cfg, 2, feats.shape[-1], idx_set.num_indices, device)
            model.load_state_dict(sd)
            model.eval()
            models.append((s, model))
    elif benchmark == "allen_cahn":
        cfg = load_config("configs/allen_cahn_v3.yaml")
        m_tot = cfg["wce"]["num_spatial_modes_Kx"] * cfg["wce"]["num_temporal_modes_Kt"]
        idx_set = MultiIndexSet(num_modes_k=m_tot, max_order_p=cfg["wce"]["chaos_order_P"])
        feats = idx_set.features(device=device)
        for s in seeds:
            ckpt = f"results/kaggle_v4/allen_cahn/allen_cahn_v3_s{s}/checkpoint.pt"
            sd = torch.load(ckpt, map_location=device, weights_only=True)
            model = build_v3_model(cfg, 2, feats.shape[-1], idx_set.num_indices, device)
            model.load_state_dict(sd)
            model.eval()
            models.append((s, model))
    else:
        raise ValueError(f"Unsupported benchmark: {benchmark}")

    return models, cfg, idx_set
