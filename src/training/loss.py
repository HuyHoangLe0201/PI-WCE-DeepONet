"""Physics-informed WCE propagator loss with curriculum and scale-invariant weighting."""

from __future__ import annotations

from typing import Dict

import torch

from src.wce.basis import eval_cosine_basis
from src.wce.multi_index import MultiIndexSet


def _causal_time_weights(per_t: torch.Tensor, causal_eps: float) -> torch.Tensor:
    """Compute scale-invariant causal temporal weights strictly bounded in [exp(-eps), 1]."""
    with torch.no_grad():
        per_t_norm = per_t / per_t.sum().clamp_min(1e-8)
        cum_prev = torch.cat(
            [torch.zeros(1, device=per_t.device, dtype=per_t.dtype), torch.cumsum(per_t_norm[:-1], dim=0)]
        )
        w_t = torch.exp(-causal_eps * cum_prev)
        return w_t / w_t.mean().clamp_min(1e-8)


def aggregate_wce_residual_loss(
    norm_residual: torch.Tensor,
    orders_act: torch.Tensor,
    active_order: int,
    parseval_loss: bool = True,
    causal_eps: float = 0.0,
    order2_weight: float = 1.0,
    order0_weight: float = 1.0,
    order1_weight: float = 1.0,
) -> torch.Tensor:
    """Aggregate rescaled WCE residuals with optional Parseval, per-order balance, and causal weighting."""
    r2 = norm_residual ** 2  # (B, J_act, N_x, N_t)
    j_act = norm_residual.shape[1]

    if parseval_loss and j_act > 1:
        mode_weights = torch.ones(j_act, device=norm_residual.device, dtype=norm_residual.dtype)
        if order0_weight != 1.0:
            mode_weights[orders_act == 0] = order0_weight
        if order1_weight != 1.0:
            mode_weights[orders_act == 1] = order1_weight
        if order2_weight != 1.0:
            mode_weights[orders_act >= 2] = order2_weight
        per_mode_t = r2.mean(dim=(0, 2)) * mode_weights.view(j_act, 1)  # (J_act, N_t)
        per_t = per_mode_t.sum(dim=0)  # (N_t,)
        if causal_eps > 0.0 and per_t.numel() > 1:
            return (per_t * _causal_time_weights(per_t, causal_eps)).mean()
        return per_t.mean()

    if causal_eps > 0.0 and norm_residual.shape[-1] > 1:
        per_t_det = r2.mean(dim=(0, 1, 2))
        r2 = r2 * _causal_time_weights(per_t_det, causal_eps).view(1, 1, 1, -1)

    p_weights = {0: order0_weight, 1: order1_weight}
    loss_pde_per_order = []
    for p in range(active_order + 1):
        p_mask = orders_act == p
        if p_mask.any():
            pw = p_weights.get(p, order2_weight)
            loss_pde_per_order.append(pw * r2[:, p_mask].mean())
    return sum(loss_pde_per_order) / len(loss_pde_per_order)


def compute_advection_diffusion_wce_loss(
    pred: Dict[str, torch.Tensor],
    u0_col: torch.Tensor,
    v: torch.Tensor,
    nu: torch.Tensor,
    sigma: torch.Tensor,
    t_grid: torch.Tensor,
    index_set: MultiIndexSet,
    active_order: int,
    lambda_ic: float = 10.0,
    t_max: float = 1.0,
    parseval_loss: bool = False,
    causal_eps: float = 0.0,
    order2_weight: float = 1.0,
    order0_weight: float = 1.0,
    order1_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Compute label-free physics-informed loss for 1D Stochastic Advection-Diffusion.

    Uses scale-invariant residual normalization R_alpha / sigma^{|alpha|} so all
    chaos orders contribute balanced gradients regardless of noise amplitude.
    """
    u = pred["u"]
    u_t = pred["u_t"]
    u_x = pred["u_x"]
    u_xx = pred["u_xx"]

    device = u.device
    j_act = u.shape[1]
    n_t = t_grid.numel()

    # 1. Ito noise forcing: sigma * sum_{m: alpha_m >= 1} sqrt(alpha_m) m_m(t) u_{alpha - e_m}
    forcing = torch.zeros_like(u)
    if index_set.coupling_target.numel() > 0:
        mask = index_set.coupling_target < j_act
        if mask.any():
            tgt = index_set.coupling_target[mask].to(device)
            src = index_set.coupling_source[mask].to(device)
            mode = index_set.coupling_mode[mask].to(device)
            weight = index_set.coupling_weight[mask].to(device)

            m_basis = eval_cosine_basis(t_grid, index_set.k, t_max=t_max)  # (N_t, K)
            m_selected = m_basis[:, mode].t()  # (N_c, N_t)
            u_src = u[:, src, :, :]  # (B, N_c, N_x, N_t)
            terms = u_src * (
                weight.view(1, -1, 1, 1) * m_selected.view(1, -1, 1, n_t)
            )
            forcing.index_add_(1, tgt, terms)
            forcing = forcing * sigma.view(-1, 1, 1, 1)

    # 2. Propagator PDE residual: u_t + v u_x - nu u_xx - forcing = 0
    v_exp = v.view(-1, 1, 1, 1)
    nu_exp = nu.view(-1, 1, 1, 1)
    residual = u_t + v_exp * u_x - nu_exp * u_xx - forcing

    # Exact scale-invariant normalization by sigma^{|alpha|}
    # Now safe because PIWCEDeepONet factors sigma^{|alpha|} into higher modes.
    orders_act = index_set.orders[:j_act].to(device).float()  # (J_act,)
    sigma_scale = torch.pow(
        sigma.view(-1, 1), orders_act.view(1, -1)
    ).view(-1, j_act, 1, 1)
    norm_residual = residual / sigma_scale.clamp_min(1e-6)

    loss_pde = aggregate_wce_residual_loss(
        norm_residual,
        index_set.orders[:j_act].to(device),
        active_order=active_order,
        parseval_loss=parseval_loss,
        causal_eps=causal_eps,
        order2_weight=order2_weight,
        order0_weight=order0_weight,
        order1_weight=order1_weight,
    )

    # 3. Initial condition loss: u_0(x, 0) = u0(x).
    # (Higher modes |alpha| >= 1 are already zero at t=0 via hard IC ansatz.)
    u0_pred_t0 = u[:, 0, :, 0]  # (B, N_x)
    loss_ic = ((u0_pred_t0 - u0_col) ** 2).mean()

    total_loss = loss_pde + lambda_ic * loss_ic
    return {
        "total": total_loss,
        "pde": loss_pde,
        "ic": loss_ic,
    }
