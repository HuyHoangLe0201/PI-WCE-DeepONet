"""Orthonormal temporal basis m_k(t) and normalized Wick-Hermite polynomials."""

from __future__ import annotations

import math

import torch

from src.wce.multi_index import MultiIndexSet


def eval_cosine_basis(
    t: torch.Tensor, num_modes_k: int, t_max: float = 1.0
) -> torch.Tensor:
    """Evaluate orthonormal cosine basis {m_k(t)}_{k=1}^K on [0, t_max].

    m_1(t) = 1 / sqrt(T)
    m_k(t) = sqrt(2 / T) * cos((k - 1) * pi * t / T)  for k >= 2.

    Args:
        t: Tensor of shape (N_t,) or (...,).
        num_modes_k: Number of temporal basis modes K.
        t_max: Upper bound T of time domain [0, T].

    Returns:
        Tensor of shape (*t.shape, K).
    """
    modes = [torch.full_like(t, 1.0 / math.sqrt(t_max))]
    scale = math.sqrt(2.0 / t_max)
    for k in range(2, num_modes_k + 1):
        modes.append(scale * torch.cos((k - 1) * math.pi * t / t_max))
    return torch.stack(modes, dim=-1)


def eval_cosine_antiderivative(
    t: torch.Tensor, num_modes_k: int, t_max: float = 1.0
) -> torch.Tensor:
    """Evaluate M_k(t) = int_0^t m_k(s) ds for the orthonormal cosine basis.

    M_1(t) = t / sqrt(T)
    M_k(t) = sqrt(2 * T) / ((k - 1) * pi) * sin((k - 1) * pi * t / T)  for k >= 2.
    """
    modes = [t / math.sqrt(t_max)]
    for k in range(2, num_modes_k + 1):
        freq = (k - 1) * math.pi
        modes.append(
            (math.sqrt(2.0 * t_max) / freq) * torch.sin(freq * t / t_max)
        )
    return torch.stack(modes, dim=-1)


def eval_normalized_hermite_1d(xi: torch.Tensor, max_order: int) -> torch.Tensor:
    """Evaluate normalized probabilists' Hermite polynomials H_n(xi) for n=0..max_order.

    Satisfies E[H_n(xi) H_m(xi)] = delta_{nm} for xi ~ N(0, 1).

    Args:
        xi: Tensor of shape (...).
        max_order: Maximum polynomial degree P.

    Returns:
        Tensor of shape (*xi.shape, P + 1).
    """
    polys = [torch.ones_like(xi)]
    if max_order >= 1:
        polys.append(xi)
    for n in range(1, max_order):
        # Unnormalized recurrence: h_{n+1} = xi * h_n - n * h_{n-1}
        # Normalized: sqrt(n+1) * H_{n+1} = xi * H_n - sqrt(n) * H_{n-1}
        h_next = (xi * polys[n] - math.sqrt(n) * polys[n - 1]) / math.sqrt(n + 1)
        polys.append(h_next)
    return torch.stack(polys, dim=-1)


def eval_wick_hermite_basis(
    xi: torch.Tensor, index_set: MultiIndexSet
) -> torch.Tensor:
    """Evaluate multi-dimensional Wick-Hermite polynomials H_alpha(xi).

    Args:
        xi: Standard normal samples of shape (N_mc, K).
        index_set: MultiIndexSet with K modes and max order P.

    Returns:
        Tensor of shape (N_mc, J) where J = |J_{K, P}|.
    """
    # h_1d: (N_mc, K, P + 1)
    h_1d = eval_normalized_hermite_1d(xi, index_set.p)
    alpha = index_set.alpha_tensor.to(xi.device)  # (J, K)
    # Gather H_{alpha_m}(xi_m) for each (sample, mode, dim)
    k_idx = torch.arange(index_set.k, device=xi.device).unsqueeze(0)  # (1, K)
    # h_selected: (N_mc, J, K)
    h_selected = h_1d[:, k_idx, alpha]
    return h_selected.prod(dim=-1)
