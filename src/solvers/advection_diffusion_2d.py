"""Exact WCE and Monte Carlo solvers for 2D Periodic Stochastic Advection-Diffusion."""

from __future__ import annotations

import math
import time
from typing import Dict, Sequence, Tuple

import torch

from src.wce.basis import eval_cosine_antiderivative
from src.wce.multi_index import MultiIndexSet


DEFAULT_2D_HARMONICS: Tuple[Tuple[int, int], ...] = (
    (1, 0),
    (0, 1),
    (1, 1),
    (2, 0),
    (0, 2),
)


def sample_periodic_initial_conditions_2d(
    batch_size: int,
    x_grid: torch.Tensor,
    y_grid: torch.Tensor,
    harmonics: Sequence[Tuple[int, int]] = DEFAULT_2D_HARMONICS,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample smooth periodic 2D initial fields u_0(x, y) on [0, 1)^2."""
    device = x_grid.device
    n_x, n_y = x_grid.numel(), y_grid.numel()
    grid_x, grid_y = torch.meshgrid(x_grid, y_grid, indexing="ij")
    c0 = torch.empty((batch_size, 1, 1), device=device, dtype=x_grid.dtype).uniform_(
        0.7, 1.3, generator=generator
    )
    u0 = c0.expand(batch_size, n_x, n_y).clone()
    for kx, ky in harmonics:
        amp = 0.22 / float(abs(kx) + abs(ky))
        a_k = torch.empty((batch_size, 1, 1), device=device, dtype=x_grid.dtype).uniform_(
            -amp, amp, generator=generator
        )
        b_k = torch.empty((batch_size, 1, 1), device=device, dtype=x_grid.dtype).uniform_(
            -amp, amp, generator=generator
        )
        angle = 2.0 * math.pi * (kx * grid_x + ky * grid_y).unsqueeze(0)
        u0 = u0 + a_k * torch.cos(angle) + b_k * torch.sin(angle)
    return u0


def solve_deterministic_advection_diffusion_2d(
    u0: torch.Tensor,
    t_grid: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    nu: torch.Tensor,
    domain_length: float = 1.0,
) -> torch.Tensor:
    """Exact 2D Fourier spectral solution for du/dt = -vx u_x - vy u_y + nu (u_xx + u_yy).

    Args:
        u0: Periodic initial condition, shape (B, N_x, N_y).
        t_grid: Evaluation times, shape (N_t,).
        vx, vy, nu: Parameter tensors, shape (B,).

    Returns:
        u_det: Exact deterministic solution of shape (B, N_x, N_y, N_t).
    """
    n_x, n_y = u0.shape[1], u0.shape[2]
    u0_hat = torch.fft.fft2(u0, dim=(1, 2))
    fx = 2.0 * math.pi * torch.fft.fftfreq(n_x, d=domain_length / n_x, device=u0.device, dtype=u0.dtype)
    fy = 2.0 * math.pi * torch.fft.fftfreq(n_y, d=domain_length / n_y, device=u0.device, dtype=u0.dtype)
    wx, wy = torch.meshgrid(fx, fy, indexing="ij")
    lap_eig = -(wx ** 2 + wy ** 2)

    decay = torch.exp(nu.view(-1, 1, 1, 1) * lap_eig.view(1, n_x, n_y, 1) * t_grid.view(1, 1, 1, -1))
    phase = -(
        vx.view(-1, 1, 1, 1) * wx.view(1, n_x, n_y, 1)
        + vy.view(-1, 1, 1, 1) * wy.view(1, n_x, n_y, 1)
    ) * t_grid.view(1, 1, 1, -1)
    multiplier = decay * torch.complex(torch.cos(phase), torch.sin(phase))
    u_hat = u0_hat.unsqueeze(-1) * multiplier
    return torch.fft.ifft2(u_hat, dim=(1, 2)).real


def solve_exact_wce_advection_diffusion_2d(
    u0: torch.Tensor,
    t_grid: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    nu: torch.Tensor,
    sigma: torch.Tensor,
    index_set: MultiIndexSet,
    domain_length: float = 1.0,
    t_max: float = 0.5,
) -> torch.Tensor:
    """Closed-form WCE modes u_alpha(x, y, t) for 2D periodic Ito multiplicative SPDE.

    Returns:
        u_modes: Shape (B, J, N_x, N_y, N_t).
    """
    u_det = solve_deterministic_advection_diffusion_2d(u0, t_grid, vx, vy, nu, domain_length)
    m_int = eval_cosine_antiderivative(t_grid, index_set.k, t_max=t_max)  # (N_t, K)
    sigma_m = sigma.view(-1, 1, 1) * m_int.t().unsqueeze(0)  # (B, K, N_t)

    alpha = index_set.alpha_tensor
    alpha_list = alpha.tolist()
    inv_sqrt_fact = torch.tensor(
        [1.0 / math.sqrt(math.prod(math.factorial(int(a)) for a in row)) for row in alpha_list],
        dtype=u0.dtype,
        device=u0.device,
    )

    p_max = int(alpha.max().item()) if alpha.numel() > 0 else 0
    pows_by_deg = [torch.ones_like(sigma_m)]
    for _ in range(p_max):
        pows_by_deg.append(pows_by_deg[-1] * sigma_m)
    pow_stack = torch.stack(pows_by_deg, dim=-1)  # (B, K, N_t, p_max + 1)

    bsz, n_t = u0.shape[0], t_grid.numel()
    chaos_factor = torch.ones((bsz, index_set.num_indices, n_t), dtype=u0.dtype, device=u0.device)
    for k_idx in range(index_set.k):
        exps = alpha[:, k_idx].long().to(u0.device)
        chaos_factor = chaos_factor * pow_stack[:, k_idx, :, exps].transpose(1, 2)
    chaos_factor = chaos_factor * inv_sqrt_fact.view(1, -1, 1)
    return u_det.unsqueeze(1) * chaos_factor[:, :, None, None, :]


def solve_mc_advection_diffusion_2d(
    u0: torch.Tensor,
    t_eval: torch.Tensor,
    vx: float,
    vy: float,
    nu: float,
    sigma: float,
    num_samples: int = 10000,
    dt: float = 0.001,
    domain_length: float = 1.0,
    seed: int = 42,
    chunk_size: int = 1000,
) -> Dict[str, torch.Tensor | float]:
    """Chunked pseudo-spectral Milstein + 2D FFT Monte Carlo solver.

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
    phase = -(vx * wx + vy * wy) * dt
    step_mult = torch.exp(-nu * (wx ** 2 + wy ** 2) * dt) * torch.complex(
        torch.cos(phase), torch.sin(phase)
    )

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
            u_hat = torch.fft.fft2(u, dim=(1, 2)) * step_mult.unsqueeze(0)
            u = torch.fft.ifft2(u_hat, dim=(1, 2)).real
            dw = torch.randn((cur_b, 1, 1), device=device, dtype=u0.dtype, generator=gen) * sqrt_dt
            u = u * (1.0 + sigma * dw + 0.5 * (sigma ** 2) * (dw ** 2 - dt))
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
