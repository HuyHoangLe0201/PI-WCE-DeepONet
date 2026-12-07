"""Physics-informed WCE propagator loss for 1D Stochastic Allen-Cahn."""

from __future__ import annotations

from typing import Dict

import torch

from src.training.loss import aggregate_wce_residual_loss
from src.wce.multi_index import MultiIndexSet
from src.wce.spacetime_basis import eval_spacetime_basis
from src.wce.wick_hermite import WickTripleProduct


def compute_allen_cahn_wce_loss(
    pred: Dict[str, torch.Tensor],
    u0_col: torch.Tensor,
    eps: torch.Tensor,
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
    """Compute label-free physics-informed loss for 1D Stochastic Allen-Cahn.

    du = (eps^2 * u_xx + u - u^3) dt + sigma * g(u) * dW(x, t)
    """
    u = pred["u"]
    u_t = pred["u_t"]
    u_xx = pred["u_xx"]

    device = u.device
    j_act = u.shape[1]
    use_sg = parseval_loss if use_triangular_stopgrad is None else use_triangular_stopgrad

    # Cubic nonlinearity (u^3)_gamma via two chunked sparse Wick triple products
    if use_sg and j_act > 1:
        u0 = u[:, :1]
        u0_d = u0.detach()
        u_det0 = torch.cat([u0_d, u[:, 1:]], dim=1)
        u2_det0 = triple_product.product(u_det0, u_det0, active_modes_end=j_act)
        u3_det0 = triple_product.product(u_det0, u2_det0, active_modes_end=j_act)
        # Restore exact gradient w.r.t. u_0 in mode-0 expectation E[(u_0 + eta)^3]
        var_hi = (u[:, 1:].detach() ** 2).sum(dim=1, keepdim=True)
        u3_0 = u3_det0[:, :1].detach() + (u0 ** 3 - u0_d ** 3) + 3.0 * (u0 - u0_d) * var_hi
        u3 = torch.cat([u3_0, u3_det0[:, 1:]], dim=1)
    else:
        u2 = triple_product.product(u, u, active_modes_end=j_act)
        u3 = triple_product.product(u, u2, active_modes_end=j_act)

    # Space-time Ito noise forcing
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
            )
            if noise_type == "multiplicative":
                tgt = index_set.coupling_target[mask].to(device)
                src = index_set.coupling_source[mask].to(device)
                mode = index_set.coupling_mode[mask].to(device)
                weight = index_set.coupling_weight[mask].to(device)

                u_src = u[:, src, :, :].detach() if use_sg else u[:, src, :, :]
                terms = u_src * (weight.view(1, -1, 1, 1) * psi[mode].unsqueeze(0))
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

    eps2_exp = (eps ** 2).view(-1, 1, 1, 1)
    residual = u_t - eps2_exp * u_xx - u + u3 - forcing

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
    out = {"total": total_loss, "pde": loss_pde, "ic": loss_ic}
    if return_residual:
        out["residual"] = residual.detach()
    return out
