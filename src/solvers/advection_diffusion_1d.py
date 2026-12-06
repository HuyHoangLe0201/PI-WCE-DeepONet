"""Exact WCE and Monte Carlo solvers for 1D Stochastic Advection-Diffusion."""

from __future__ import annotations

import math
import time
from typing import Dict, Tuple

import torch

from src.wce.basis import eval_cosine_antiderivative
from src.wce.multi_index import MultiIndexSet


def sample_periodic_initial_conditions(
    batch_size: int,
    x_grid: torch.Tensor,
    num_harmonics: int = 3,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample smooth periodic initial conditions u_0(x) on [0, 1).

    u_0(x) = c_0 + sum_{k=1}^{num_harmonics} (a_k cos(2 pi k x) + b_k sin(2 pi k x)) / k
    """
    device = x_grid.device
    c0 = torch.empty((batch_size, 1), device=device).uniform_(0.5, 1.5, generator=generator)
    u0 = c0.expand(batch_size, x_grid.numel()).clone()
    for k in range(1, num_harmonics + 1):
        a_k = torch.empty((batch_size, 1), device=device).uniform_(-0.5, 0.5, generator=generator) / k
        b_k = torch.empty((batch_size, 1), device=device).uniform_(-0.5, 0.5, generator=generator) / k
        angle = 2.0 * math.pi * k * x_grid.unsqueeze(0)
        u0 = u0 + a_k * torch.cos(angle) + b_k * torch.sin(angle)
    return u0


def solve_deterministic_advection_diffusion(
    u0: torch.Tensor,
    t_grid: torch.Tensor,
    v: torch.Tensor,
    nu: torch.Tensor,
    domain_length: float = 1.0,
) -> torch.Tensor:
    """Exact Fourier spectral solution for periodic 1D advection-diffusion.

    du/dt = -v u_x + nu u_xx on [0, L) with periodic BCs.

    Args:
        u0: Initial condition on uniform periodic grid [0, L), shape (B, N_x).
        t_grid: Time points, shape (N_t,).
        v: Advection velocity, shape (B,).
        nu: Diffusion coefficient, shape (B,).
        domain_length: Spatial period L.

    Returns:
        u_det: Shape (B, N_x, N_t).
    """
    n_x = u0.shape[-1]
    u0_hat = torch.fft.rfft(u0, dim=-1)  # (B, N_x // 2 + 1)
    freqs = torch.fft.rfftfreq(n_x, d=domain_length / n_x, device=u0.device)  # cycles/L
    omega = 2.0 * math.pi * freqs  # (N_f,)

    # Exponent: (-i * v * omega - nu * omega^2) * t
    v_exp = v.view(-1, 1, 1)
    nu_exp = nu.view(-1, 1, 1)
    om_exp = omega.view(1, -1, 1)
    t_exp = t_grid.view(1, 1, -1)

    decay = torch.exp(-(nu_exp * (om_exp ** 2)) * t_exp)
    phase = -v_exp * om_exp * t_exp
    multiplier = decay * torch.complex(torch.cos(phase), torch.sin(phase))

    u_hat = u0_hat.unsqueeze(-1) * multiplier  # (B, N_f, N_t)
    u_det = torch.fft.irfft(u_hat, n=n_x, dim=1)  # (B, N_x, N_t)
    return u_det


def solve_exact_wce_advection_diffusion(
    u0: torch.Tensor,
    t_grid: torch.Tensor,
    v: torch.Tensor,
    nu: torch.Tensor,
    sigma: torch.Tensor,
    index_set: MultiIndexSet,
    domain_length: float = 1.0,
    t_max: float = 1.0,
) -> torch.Tensor:
    """Exact analytical WCE coefficients for periodic 1D advection-diffusion
    with Ito multiplicative noise sigma * u * dW(t).

    u_alpha(x, t) = u_det(x, t) * prod_{m=1}^K (sigma * M_m(t))^{alpha_m} / sqrt(alpha_m!).

    Returns:
        u_modes: Shape (B, J, N_x, N_t).
    """
    u_det = solve_deterministic_advection_diffusion(u0, t_grid, v, nu, domain_length)
    # M_t: (N_t, K)
    m_int = eval_cosine_antiderivative(t_grid, index_set.k, t_max=t_max)
    # sigma_M: (B, K, N_t)
    sigma_m = sigma.view(-1, 1, 1) * m_int.t().unsqueeze(0)

    alpha = index_set.alpha_tensor.to(u0.device)  # (J, K)
    # Precompute 1 / sqrt(prod alpha_m!)
    inv_sqrt_fact = torch.tensor(
        [
            1.0 / math.sqrt(math.prod(math.factorial(int(a)) for a in row))
            for row in alpha.tolist()
        ],
        dtype=u0.dtype,
        device=u0.device,
    )  # (J,)

    # Compute prod_m (sigma * M_m(t))^{alpha_m} for each (B, J, N_t)
    # Avoid 0^0 issues by using torch.pow(sigma_m.unsqueeze(1), alpha[None, :, :, None])
    powers = torch.pow(
        sigma_m.unsqueeze(1), alpha.unsqueeze(0).unsqueeze(-1).float()
    )  # (B, J, K, N_t)
    chaos_factor = powers.prod(dim=2) * inv_sqrt_fact.view(1, -1, 1)  # (B, J, N_t)

    # Combine with u_det (B, N_x, N_t) -> (B, J, N_x, N_t)
    return u_det.unsqueeze(1) * chaos_factor.unsqueeze(2)


def solve_mc_advection_diffusion(
    u0: torch.Tensor,
    t_eval: torch.Tensor,
    v: float,
    nu: float,
    sigma: float,
    num_samples: int = 10000,
    dt: float = 0.001,
    domain_length: float = 1.0,
    seed: int = 42,
) -> Dict[str, torch.Tensor | float]:
    """Monte Carlo Milstein + Fourier spectral solver for a single (u0, v, nu, sigma).

    Args:
        u0: Initial condition on uniform periodic grid [0, L), shape (N_x,).
        t_eval: Sorted evaluation times in [0, T], shape (N_t,).
        v, nu, sigma: Scalar physical parameters.
        num_samples: Number of Monte Carlo trajectories.
        dt: Time step size.

    Returns:
        Dict with 'mean' (N_x, N_t), 'var' (N_x, N_t), 'samples_final' (N_mc, N_x),
        and 'elapsed_sec'.
    """
    t0_wall = time.perf_counter()
    device = u0.device
    n_x = u0.numel()
    t_max = float(t_eval[-1].item())
    n_steps = int(round(t_max / dt))

    freqs = torch.fft.rfftfreq(n_x, d=domain_length / n_x, device=device)
    omega = 2.0 * math.pi * freqs
    phase = -v * omega * dt
    step_mult = torch.exp(-(nu * (omega ** 2)) * dt) * torch.complex(
        torch.cos(phase), torch.sin(phase)
    )  # (N_f,)

    gen = torch.Generator(device=device).manual_seed(seed)
    sqrt_dt = math.sqrt(dt)

    # Map evaluation times to integer step indices
    eval_steps = [int(round(float(t.item()) / dt)) for t in t_eval]
    eval_step_set = {s: idx for idx, s in enumerate(eval_steps)}

    u = u0.unsqueeze(0).expand(num_samples, n_x).clone()  # (N_mc, N_x)
    n_eval = len(eval_steps)
    mean_out = torch.zeros((n_x, n_eval), device=device, dtype=u0.dtype)
    var_out = torch.zeros((n_x, n_eval), device=device, dtype=u0.dtype)

    if 0 in eval_step_set:
        idx0 = eval_step_set[0]
        mean_out[:, idx0] = u.mean(dim=0)
        var_out[:, idx0] = u.var(dim=0, unbiased=False)

    for step in range(1, n_steps + 1):
        # Exact deterministic Fourier step
        u_hat = torch.fft.rfft(u, dim=-1) * step_mult.unsqueeze(0)
        u = torch.fft.irfft(u_hat, n=n_x, dim=-1)
        # Milstein stochastic step for dZ = sigma * Z * dW(t)
        dW = torch.randn((num_samples, 1), device=device, generator=gen) * sqrt_dt
        u = u * (1.0 + sigma * dW + 0.5 * (sigma ** 2) * (dW ** 2 - dt))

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


def compute_wce_statistics(u_modes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute analytical mean E[u] and variance Var[u] from WCE modes.

    Args:
        u_modes: Shape (..., J, N_x, N_t) where mode 0 is alpha = 0.

    Returns:
        mean: Shape (..., N_x, N_t)
        var: Shape (..., N_x, N_t)
    """
    mean = u_modes.select(-3, 0)
    higher = u_modes.narrow(-3, 1, u_modes.shape[-3] - 1)
    var = (higher ** 2).sum(dim=-3)
    return mean, var
