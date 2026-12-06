"""Monte Carlo pseudo-spectral solver for 1D Stochastic Burgers with space-time noise."""

from __future__ import annotations

import math
import time
from typing import Dict

import torch

from src.wce.spacetime_basis import eval_spatial_fourier_basis


def _dealiased_convection_rhs(
    u_hat: torch.Tensor,
    omega: torch.Tensor,
    dealias_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute RHS of inviscid Burgers convection: -0.5 * d_x(u^2) in Fourier space."""
    n_x = (u_hat.shape[-1] - 1) * 2
    u = torch.fft.irfft(u_hat, n=n_x, dim=-1)
    u2_hat = torch.fft.rfft(u * u, dim=-1) * dealias_mask
    return -0.5 * 1j * omega * u2_hat


def solve_mc_burgers_1d(
    u0: torch.Tensor,
    t_eval: torch.Tensor,
    nu: float,
    sigma: float,
    num_modes_kx: int = 3,
    noise_type: str = "multiplicative",
    num_samples: int = 2000,
    dt: float = 0.001,
    domain_length: float = 1.0,
    seed: int = 42,
) -> Dict[str, torch.Tensor | float]:
    """Monte Carlo RK2 + Ito Euler-Maruyama/Milstein solver for 1D Stochastic Burgers.

    du = (-u * u_x + nu * u_xx) dt + sigma * g(u) * dW_{K_x}(x, t)
    where dW_{K_x}(x, t) = sum_{j=1}^{K_x} e_j(x) dW_j(t).
    """
    t0_wall = time.perf_counter()
    device = u0.device
    n_x = u0.numel()
    t_max = float(t_eval[-1].item())
    n_steps = int(round(t_max / dt))

    x_grid = torch.linspace(0.0, domain_length, n_x + 1, device=device)[:-1]
    e_x = eval_spatial_fourier_basis(x_grid, num_modes_kx, domain_length=domain_length)  # (N_x, K_x)

    freqs = torch.fft.rfftfreq(n_x, d=domain_length / n_x, device=device)
    omega = (2.0 * math.pi * freqs).unsqueeze(0)  # (1, N_f)
    # 2/3 dealiasing mask
    n_f = freqs.numel()
    cutoff = int((2.0 / 3.0) * (n_x // 2))
    dealias_mask = torch.zeros((1, n_f), device=device, dtype=u0.dtype)
    dealias_mask[:, : cutoff + 1] = 1.0

    gen = torch.Generator(device=device).manual_seed(seed)
    sqrt_dt = math.sqrt(dt)

    eval_steps = [int(round(float(t.item()) / dt)) for t in t_eval]
    eval_step_set = {s: idx for idx, s in enumerate(eval_steps)}

    u = u0.unsqueeze(0).expand(num_samples, n_x).clone()
    n_eval = len(eval_steps)
    mean_out = torch.zeros((n_x, n_eval), device=device, dtype=u0.dtype)
    var_out = torch.zeros((n_x, n_eval), device=device, dtype=u0.dtype)

    if 0 in eval_step_set:
        idx0 = eval_step_set[0]
        mean_out[:, idx0] = u.mean(dim=0)
        var_out[:, idx0] = u.var(dim=0, unbiased=False)

    diff_decay = torch.exp(-nu * (omega ** 2) * dt)

    for step in range(1, n_steps + 1):
        # Strang/exponential splitting: RK2 for convection + exact integrating factor for diffusion
        u_hat = torch.fft.rfft(u, dim=-1)
        k1 = _dealiased_convection_rhs(u_hat, omega, dealias_mask)
        u_mid_hat = (u_hat + dt * k1) * diff_decay
        k2 = _dealiased_convection_rhs(u_mid_hat, omega, dealias_mask)
        u_det_hat = u_hat * diff_decay + 0.5 * dt * (k1 * diff_decay + k2)
        u_det = torch.fft.irfft(u_det_hat, n=n_x, dim=-1)

        # Ito space-time stochastic increment: dW(x, t) = sum_j e_j(x) dW_j(t)
        dW_modes = torch.randn((num_samples, num_modes_kx), device=device, generator=gen) * sqrt_dt
        dW_x = dW_modes @ e_x.t()  # (N_mc, N_x)

        if noise_type == "multiplicative":
            # Exact Ito geometric step: exp(sigma * dW_x - 0.5 * sigma^2 * K_x * dt)
            u = u_det * torch.exp(
                sigma * dW_x - 0.5 * (sigma ** 2) * num_modes_kx * dt
            )
        elif noise_type == "additive":
            u = u_det + sigma * dW_x
        else:
            raise ValueError(f"Unsupported noise_type: {noise_type}")

        if step in eval_step_set:
            e_idx = eval_step_set[step]
            mean_out[:, e_idx] = u.mean(dim=0)
            var_out[:, e_idx] = u.var(dim=0, unbiased=False)

    elapsed = time.perf_counter() - t0_wall
    return {
        "mean": mean_out,
        "var": var_out,
        "samples_final": u,
        "elapsed_sec": elapsed,
    }
