"""Physics-informed WCE propagator loss for 1D Stochastic Burgers with space-time noise."""

from __future__ import annotations

from typing import Dict

import torch

from src.training.loss import aggregate_wce_residual_loss
from src.wce.multi_index import MultiIndexSet
from src.wce.spacetime_basis import eval_spacetime_basis
from src.wce.wick_hermite import WickTripleProduct


def compute_burgers_wce_loss(
    pred: Dict[str, torch.Tensor],
    u0_col: torch.Tensor,
    nu: torch.Tensor,
    sigma: torch.Tensor,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    num_modes_kx: int,
    num_modes_kt: int,
    active_order: int,
    noise_type: str = "multiplicative",
    lambda_ic: float = 10.0,
    domain_length: float = 1.0,
    t_max: float = 1.0,
    parseval_loss: bool = True,
    causal_eps: float = 0.0,
    order2_weight: float = 1.0,
    order0_weight: float = 1.0,
    order1_weight: float = 1.0,
    return_residual: bool = False,
    use_triangular_stopgrad: bool | None = None,
) -> Dict[str, torch.Tensor]:
    """Compute label-free physics-informed loss for 1D Stochastic Burgers SPDE.

    When use_triangular_stopgrad (defaults to parseval_loss) is True, applies triangular
    stop-gradient on lower-order couplings into higher modes without perturbing mean-mode
    closure gradients.
    """
    u = pred["u"]
    u_t = pred["u_t"]
    u_x = pred["u_x"]
    u_xx = pred["u_xx"]

    device = u.device
    j_act = u.shape[1]
    use_sg = parseval_loss if use_triangular_stopgrad is None else use_triangular_stopgrad

    # 1. Nonlinear convection: (u * u_x)_gamma = sum_{a,b} C_{a,b,gamma} u_a * u_{x,b}
    if use_sg and j_act > 1:
        # Mode 0 by Parseval orthogonality: E[u * u_x] = u_0 * u_{x,0} + sum_{m>=1} u_m * u_{x,m}
        conv_0 = u[:, :1] * u_x[:, :1] + (
            u[:, 1:].detach() * u_x[:, 1:].detach()
        ).sum(dim=1, keepdim=True)
        u_det0 = torch.cat([u[:, :1].detach(), u[:, 1:]], dim=1)
        ux_det0 = torch.cat([u_x[:, :1].detach(), u_x[:, 1:]], dim=1)
        conv_hi = triple_product.product(u_det0, ux_det0, active_modes_end=j_act)[:, 1:]
        conv = torch.cat([conv_0, conv_hi], dim=1)
    else:
        conv = triple_product.product(u, u_x, active_modes_end=j_act)

    # 2. Space-time Ito noise forcing
    forcing = torch.zeros_like(u)
    if index_set.coupling_target.numel() > 0:
        mask = index_set.coupling_target < j_act
        if mask.any():
            psi = eval_spacetime_basis(
                x_grid,
                t_grid,
                num_modes_kx=num_modes_kx,
                num_modes_kt=num_modes_kt,
                domain_length=domain_length,
                t_max=t_max,
            )  # (M, N_x, N_t)

            if noise_type == "multiplicative":
                tgt = index_set.coupling_target[mask].to(device)
                src = index_set.coupling_source[mask].to(device)
                mode = index_set.coupling_mode[mask].to(device)
                weight = index_set.coupling_weight[mask].to(device)

                u_src = u[:, src, :, :].detach() if use_sg else u[:, src, :, :]
                psi_sel = psi[mode].unsqueeze(0)  # (1, N_c, N_x, N_t)
                terms = u_src * (weight.view(1, -1, 1, 1) * psi_sel)
                forcing.index_add_(1, tgt, terms)
            elif noise_type == "additive":
                add_mask = mask & (index_set.coupling_source == 0)
                if add_mask.any():
                    tgt = index_set.coupling_target[add_mask].to(device)
                    mode = index_set.coupling_mode[add_mask].to(device)
                    weight = index_set.coupling_weight[add_mask].to(device)
                    terms = (weight.view(1, -1, 1, 1) * psi[mode].unsqueeze(0)).expand(
                        u.shape[0], -1, -1, -1
                    )
                    forcing.index_add_(1, tgt, terms)
            else:
                raise ValueError(f"Unsupported noise_type: {noise_type}")

            forcing = forcing * sigma.view(-1, 1, 1, 1)

    # 3. Propagator PDE residual: u_t + (u * u_x) - nu * u_xx - forcing = 0
    nu_exp = nu.view(-1, 1, 1, 1)
    residual = u_t + conv - nu_exp * u_xx - forcing

    orders_act = index_set.orders[:j_act].to(device).float()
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

    u0_pred_t0 = u[:, 0, :, 0]
    loss_ic = ((u0_pred_t0 - u0_col) ** 2).mean()

    total_loss = loss_pde + lambda_ic * loss_ic
    out = {
        "total": total_loss,
        "pde": loss_pde,
        "ic": loss_ic,
    }
    if return_residual:
        out["residual"] = residual.detach()
    return out
