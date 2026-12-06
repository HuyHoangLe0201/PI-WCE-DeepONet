"""Monte Carlo pseudo-spectral solver for 1D Stochastic Allen-Cahn with space-time noise."""

from __future__ import annotations

import math
import time
from typing import Dict

import torch

from src.wce.spacetime_basis import eval_spatial_fourier_basis


def solve_mc_allen_cahn_1d(
    u0: torch.Tensor,
    t_eval: torch.Tensor,
    eps: float,
    sigma: float,
    num_modes_kx: int = 3,
    noise_type: str = "multiplicative",
    num_samples: int = 2000,
    dt: float = 0.001,
    domain_length: float = 1.0,
    seed: int = 42,
) -> Dict[str, torch.Tensor | float]:
    """Monte Carlo exponential-splitting + Ito solver for 1D Stochastic Allen-Cahn.

    du = (eps^2 * u_xx + u - u^3) dt + sigma * g(u) * dW_{K_x}(x, t)
    """
    t0_wall = time.perf_counter()
    device = u0.device
    n_x = u0.numel()
    t_max = float(t_eval[-1].item())
    n_steps = int(round(t_max / dt))

    x_grid = torch.linspace(0.0, domain_length, n_x + 1, device=device)[:-1]
    e_x = eval_spatial_fourier_basis(x_grid, num_modes_kx, domain_length=domain_length)

    freqs = torch.fft.rfftfreq(n_x, d=domain_length / n_x, device=device)
    omega = (2.0 * math.pi * freqs).unsqueeze(0)
    diff_decay = torch.exp(-(eps ** 2) * (omega ** 2) * dt)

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

    for step in range(1, n_steps + 1):
        # RK2 for reaction (u - u^3) + exact diffusion integrating factor
        k1 = u - u ** 3
        u_mid = u + dt * k1
        k2 = u_mid - u_mid ** 3
        u_react = u + 0.5 * dt * (k1 + k2)
        u_det = torch.fft.irfft(
            torch.fft.rfft(u_react, dim=-1) * diff_decay, n=n_x, dim=-1
        )

        dW_modes = torch.randn((num_samples, num_modes_kx), device=device, generator=gen) * sqrt_dt
        dW_x = dW_modes @ e_x.t()

        if noise_type == "multiplicative":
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
