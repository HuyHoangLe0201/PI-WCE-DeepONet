"""Classical WCE and Monte Carlo solvers for 2D Periodic Stochastic Allen-Cahn."""

from __future__ import annotations

import math
import time
from typing import Dict

import torch

from src.wce.basis import eval_cosine_basis
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def _sparse_product_2d(
    u_state: torch.Tensor,
    v_state: torch.Tensor,
    triple_product: WickTripleProduct,
    max_elems: int = 8_000_000,
) -> torch.Tensor:
    """Vectorized sparse Wick triple contraction over flattened 2D spatial grids."""
    idx_a = triple_product.idx_a.to(u_state.device)
    idx_b = triple_product.idx_b.to(u_state.device)
    idx_c = triple_product.idx_c.to(u_state.device)
    vals = triple_product.values.to(device=u_state.device, dtype=u_state.dtype)
    n_nnz = int(idx_a.numel())
    if n_nnz == 0:
        return torch.zeros_like(u_state)

    bs, _, n_pts = u_state.shape
    chunk = max(1, min(n_nnz, max_elems // max(1, bs * n_pts)))
    if chunk >= n_nnz:
        terms = u_state[:, idx_a] * v_state[:, idx_b] * vals.view(1, -1, 1)
        out = torch.zeros_like(u_state)
        out.index_add_(1, idx_c, terms)
        return out
    return triple_product.product(u_state, v_state, chunk_size=chunk)


def solve_wce_allen_cahn_2d(
    u0: torch.Tensor,
    t_eval: torch.Tensor,
    eps: float,
    sigma: float,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    dt: float = 0.001,
    domain_length: float = 1.0,
    t_max: float = 0.5,
) -> torch.Tensor:
    """Vectorized 2D Heun + FFT diffusion Classical WCE solver for cubic Allen-Cahn.

    Solves the truncated WCE propagator for:
        du = (eps^2 * Delta u + u - u^3) dt + sigma * u * dW(t), (x, y) in [0, L)^2.

    Args:
        u0: Initial field of shape (N_x, N_y) or (B, N_x, N_y).
        t_eval: Sorted evaluation times in [0, T_max], shape (N_t,).

    Returns:
        WCE chaos modes of shape (J, N_x, N_y, N_t) or (B, J, N_x, N_y, N_t).
    """
    squeeze_out = u0.ndim == 2
    if squeeze_out:
        u0 = u0.unsqueeze(0)

    bs, n_x, n_y = u0.shape
    device = u0.device
    dtype = u0.dtype
    j_modes = index_set.num_indices
    horizon = float(t_eval[-1].item())
    n_steps = int(round(horizon / dt))

    t_all = torch.linspace(0.0, horizon, n_steps + 1, device=device, dtype=dtype)
    m_all = eval_cosine_basis(t_all, index_set.k, t_max=t_max)  # (n_steps + 1, K)

    fx = 2.0 * math.pi * torch.fft.fftfreq(n_x, d=domain_length / n_x, device=device, dtype=dtype)
    fy = 2.0 * math.pi * torch.fft.fftfreq(n_y, d=domain_length / n_y, device=device, dtype=dtype)
    wx, wy = torch.meshgrid(fx, fy, indexing="ij")
    exp_diff = torch.exp(-(eps ** 2) * (wx ** 2 + wy ** 2) * dt)

    tgt = index_set.coupling_target.to(device)
    src = index_set.coupling_source.to(device)
    mode = index_set.coupling_mode.to(device)
    weight = index_set.coupling_weight.to(device=device, dtype=dtype).view(1, -1, 1)

    u = torch.zeros((bs, j_modes, n_x, n_y), device=device, dtype=dtype)
    u[:, 0] = u0

    rec_map: dict[int, list[int]] = {}
    out = torch.zeros((bs, j_modes, n_x, n_y, int(t_eval.numel())), device=device, dtype=dtype)
    for out_idx, tv in enumerate(t_eval.detach().cpu().tolist()):
        st = int(round(float(tv) / dt))
        rec_map.setdefault(st, []).append(out_idx)
    for out_idx in rec_map.get(0, []):
        out[..., out_idx] = u

    for step in range(n_steps):
        uf = u.reshape(bs, j_modes, n_x * n_y)
        u2_1 = _sparse_product_2d(uf, uf, triple_product)
        u3_1 = _sparse_product_2d(uf, u2_1, triple_product)
        k1 = uf - u3_1
        if tgt.numel() > 0:
            f1 = uf[:, src] * (sigma * weight * m_all[step, mode].view(1, -1, 1))
            k1.index_add_(1, tgt, f1)

        u_stage_pre = (uf + dt * k1).reshape(bs, j_modes, n_x, n_y)
        u_stage = torch.fft.ifft2(
            torch.fft.fft2(u_stage_pre, dim=(-2, -1)) * exp_diff, dim=(-2, -1)
        ).real

        ufs = u_stage.reshape(bs, j_modes, n_x * n_y)
        u2_2 = _sparse_product_2d(ufs, ufs, triple_product)
        u3_2 = _sparse_product_2d(ufs, u2_2, triple_product)
        k2 = ufs - u3_2
        if tgt.numel() > 0:
            f2 = ufs[:, src] * (sigma * weight * m_all[step + 1, mode].view(1, -1, 1))
            k2.index_add_(1, tgt, f2)

        u_det_pre = (uf + 0.5 * dt * k1).reshape(bs, j_modes, n_x, n_y)
        u_det = torch.fft.ifft2(
            torch.fft.fft2(u_det_pre, dim=(-2, -1)) * exp_diff, dim=(-2, -1)
        ).real
        u = u_det + (0.5 * dt * k2).reshape(bs, j_modes, n_x, n_y)

        for out_idx in rec_map.get(step + 1, []):
            out[..., out_idx] = u

    return out.squeeze(0) if squeeze_out else out


def solve_mc_allen_cahn_2d(
    u0: torch.Tensor,
    t_eval: torch.Tensor,
    eps: float,
    sigma: float,
    num_samples: int = 10000,
    dt: float = 0.001,
    domain_length: float = 1.0,
    seed: int = 42,
    chunk_size: int = 1000,
) -> Dict[str, torch.Tensor | float]:
    """Chunked 2D pseudo-spectral RK2 + geometric-Ito Monte Carlo solver for Allen-Cahn.

    Solves du = (eps^2 * Delta u + u - u^3) dt + sigma * u * dW(t) on [0, L)^2.

    Args:
        u0: Initial field of shape (N_x, N_y).
        t_eval: Sorted evaluation times in [0, T], shape (N_t,).

    Returns:
        Dict with 'mean' (N_x, N_y, N_t), 'var' (N_x, N_y, N_t),
        'samples_final' (num_samples, N_x, N_y), and 'elapsed_sec'.
    """
    t0_wall = time.perf_counter()
    device = u0.device
    n_x, n_y = u0.shape
    t_max = float(t_eval[-1].item())
    n_steps = int(round(t_max / dt))

    fx = 2.0 * math.pi * torch.fft.fftfreq(n_x, d=domain_length / n_x, device=device, dtype=u0.dtype)
    fy = 2.0 * math.pi * torch.fft.fftfreq(n_y, d=domain_length / n_y, device=device, dtype=u0.dtype)
    wx, wy = torch.meshgrid(fx, fy, indexing="ij")
    exp_diff = torch.exp(-(eps ** 2) * (wx ** 2 + wy ** 2) * dt)

    eval_steps = [int(round(float(t.item()) / dt)) for t in t_eval]
    eval_step_set = {s: idx for idx, s in enumerate(eval_steps)}
    n_eval = len(eval_steps)

    sum_out = torch.zeros((n_x, n_y, n_eval), device=device, dtype=torch.float64)
    sq_out = torch.zeros((n_x, n_y, n_eval), device=device, dtype=torch.float64)
    final_chunks = []

    gen = torch.Generator(device=device).manual_seed(seed)
    sqrt_dt = math.sqrt(dt)
    remaining = num_samples
    while remaining > 0:
        cur_b = min(chunk_size, remaining)
        u = u0.unsqueeze(0).expand(cur_b, n_x, n_y).clone()
        if 0 in eval_step_set:
            e0 = eval_step_set[0]
            sum_out[..., e0] += u.double().sum(dim=0)
            sq_out[..., e0] += (u.double() ** 2).sum(dim=0)

        for step in range(1, n_steps + 1):
            k1 = u - u ** 3
            u_mid = u + dt * k1
            k2 = u_mid - u_mid ** 3
            u_react = u + 0.5 * dt * (k1 + k2)
            u_det = torch.fft.ifft2(
                torch.fft.fft2(u_react, dim=(-2, -1)) * exp_diff.unsqueeze(0), dim=(-2, -1)
            ).real

            dw = torch.randn((cur_b, 1, 1), device=device, dtype=u0.dtype, generator=gen) * sqrt_dt
            u = u_det * torch.exp(sigma * dw - 0.5 * (sigma ** 2) * dt)
            if step in eval_step_set:
                e_idx = eval_step_set[step]
                sum_out[..., e_idx] += u.double().sum(dim=0)
                sq_out[..., e_idx] += (u.double() ** 2).sum(dim=0)

        final_chunks.append(u)
        remaining -= cur_b

    mean_out = (sum_out / float(num_samples)).to(u0.dtype)
    var_out = (sq_out / float(num_samples) - mean_out.double() ** 2).clamp_min(0.0).to(u0.dtype)
    elapsed = time.perf_counter() - t0_wall
    return {
        "mean": mean_out,
        "var": var_out,
        "samples_final": torch.cat(final_chunks, dim=0),
        "elapsed_sec": elapsed,
    }
