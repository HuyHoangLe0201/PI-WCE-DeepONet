"""Quantitative evaluation metrics for SPDE statistical and distributional accuracy."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import wasserstein_distance
import torch

from src.wce.basis import eval_wick_hermite_basis
from src.wce.multi_index import MultiIndexSet


def relative_l2_error(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute relative L2 error ||pred - target||_2 / (||target||_2 + eps)."""
    num = torch.linalg.norm((pred - target).reshape(-1))
    den = torch.linalg.norm(target.reshape(-1)).clamp_min(eps)
    return float((num / den).item())


def compute_spatial_covariance(u_modes: torch.Tensor) -> torch.Tensor:
    """Compute spatial covariance Cov(u(x, t), u(x', t)) at each time t from WCE modes.

    Args:
        u_modes: Shape (J, N_x, N_t).

    Returns:
        cov: Shape (N_t, N_x, N_x).
    """
    higher = u_modes[1:]  # (J - 1, N_x, N_t)
    return torch.einsum("mxt,myt->txy", higher, higher)


def reconstruct_wce_samples(
    u_modes: torch.Tensor,
    index_set: MultiIndexSet,
    num_samples: int = 10000,
    seed: int = 123,
) -> torch.Tensor:
    """Reconstruct pathwise samples u(x, t_final, omega) from WCE modes.

    Args:
        u_modes: Shape (J, N_x) at a single time slice (e.g., t = T).

    Returns:
        samples: Shape (num_samples, N_x).
    """
    gen = torch.Generator(device=u_modes.device).manual_seed(seed)
    xi = torch.randn((num_samples, index_set.k), device=u_modes.device, generator=gen)
    h_vals = eval_wick_hermite_basis(xi, index_set)  # (N_mc, J)
    return h_vals @ u_modes  # (N_mc, N_x)


def mean_wasserstein_1(
    samples_pred: np.ndarray | torch.Tensor,
    samples_ref: np.ndarray | torch.Tensor,
) -> float:
    """Average 1D Wasserstein-1 distance across spatial probe points."""
    if isinstance(samples_pred, torch.Tensor):
        samples_pred = samples_pred.detach().cpu().numpy()
    if isinstance(samples_ref, torch.Tensor):
        samples_ref = samples_ref.detach().cpu().numpy()
    n_x = samples_pred.shape[1]
    dists = [
        wasserstein_distance(samples_pred[:, i], samples_ref[:, i])
        for i in range(n_x)
    ]
    return float(np.mean(dists))


def evaluate_prediction_vs_reference(
    u_modes_pred: torch.Tensor,
    u_modes_exact: torch.Tensor,
    mc_ref: Dict[str, torch.Tensor | float],
    index_set: MultiIndexSet,
) -> Dict[str, float]:
    """Evaluate a single test case (J, N_x, N_t) against Exact WCE and MC ground truth."""
    mean_pred = u_modes_pred[0]
    var_pred = (u_modes_pred[1:] ** 2).sum(dim=0)
    cov_pred = compute_spatial_covariance(u_modes_pred)

    mean_exact = u_modes_exact[0]
    var_exact = (u_modes_exact[1:] ** 2).sum(dim=0)
    cov_exact = compute_spatial_covariance(u_modes_exact)

    mc_mean = mc_ref["mean"]
    mc_var = mc_ref["var"]
    mc_samples_final = mc_ref["samples_final"]

    wce_samples_final = reconstruct_wce_samples(
        u_modes_pred[:, :, -1], index_set, num_samples=mc_samples_final.shape[0]
    )
    w1_dist = mean_wasserstein_1(
        wce_samples_final.detach().cpu().numpy(),
        mc_samples_final.detach().cpu().numpy(),
    )

    return {
        "rel_l2_modes_vs_exact": relative_l2_error(u_modes_pred, u_modes_exact),
        "rel_l2_mean_vs_exact": relative_l2_error(mean_pred, mean_exact),
        "rel_l2_var_vs_exact": relative_l2_error(var_pred, var_exact),
        "rel_l2_cov_vs_exact": relative_l2_error(cov_pred, cov_exact),
        "rel_l2_mean_vs_mc": relative_l2_error(mean_pred, mc_mean),
        "rel_l2_var_vs_mc": relative_l2_error(var_pred, mc_var),
        "wasserstein_1_final": w1_dist,
    }
