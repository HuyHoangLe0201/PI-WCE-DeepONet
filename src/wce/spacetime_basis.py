"""Orthonormal space-time basis {m_i(t) * e_j(x)} for space-time white noise dW(x, t)."""

from __future__ import annotations

import math

import torch

from src.wce.basis import eval_cosine_basis


def eval_spatial_fourier_basis(
    x: torch.Tensor, num_modes_kx: int, domain_length: float = 1.0
) -> torch.Tensor:
    """Evaluate orthonormal periodic spatial Fourier basis {e_j(x)}_{j=1}^{K_x} on [0, L).

    e_1(x) = 1 / sqrt(L)
    e_{2k}(x) = sqrt(2 / L) * cos(2 * pi * k * x / L)
    e_{2k+1}(x) = sqrt(2 / L) * sin(2 * pi * k * x / L)

    Args:
        x: Tensor of shape (N_x,).
        num_modes_kx: Number of spatial modes K_x (ideally odd: 1, 3, 5, ...).
        domain_length: Spatial period L.

    Returns:
        Tensor of shape (N_x, K_x).
    """
    modes = [torch.full_like(x, 1.0 / math.sqrt(domain_length))]
    scale = math.sqrt(2.0 / domain_length)
    k = 1
    while len(modes) < num_modes_kx:
        ang = (2.0 * math.pi * k / domain_length) * x
        modes.append(scale * torch.cos(ang))
        if len(modes) < num_modes_kx:
            modes.append(scale * torch.sin(ang))
        k += 1
    return torch.stack(modes, dim=-1)


def eval_spacetime_basis(
    x: torch.Tensor,
    t: torch.Tensor,
    num_modes_kx: int,
    num_modes_kt: int,
    domain_length: float = 1.0,
    t_max: float = 1.0,
) -> torch.Tensor:
    """Evaluate space-time basis psi_{m}(x, t) = m_i(t) * e_j(x) for m = i * K_x + j.

    Returns:
        Tensor of shape (K_t * K_x, N_x, N_t).
    """
    e_x = eval_spatial_fourier_basis(x, num_modes_kx, domain_length=domain_length)  # (N_x, K_x)
    m_t = eval_cosine_basis(t, num_modes_kt, t_max=t_max)  # (N_t, K_t)
    # psi[i, j, x, t] = m_t[t, i] * e_x[x, j]
    psi = torch.einsum("ti,xj->ijxt", m_t, e_x)
    return psi.reshape(num_modes_kt * num_modes_kx, x.numel(), t.numel())
