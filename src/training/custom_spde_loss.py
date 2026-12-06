"""General WCE propagator loss and single-pass moment predictor for custom 1D semilinear Ito SPDEs."""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import torch

from src.solvers.advection_diffusion_1d import compute_wce_statistics
from src.training.loss import aggregate_wce_residual_loss
from src.training.metrics import compute_spatial_covariance, reconstruct_wce_samples
from src.wce.multi_index import MultiIndexSet
from src.wce.spacetime_basis import eval_spacetime_basis
from src.wce.wick_hermite import WickTripleProduct

DriftModesFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, WickTripleProduct | None],
    torch.Tensor,
]


def compute_semilinear_spde_wce_loss(
    pred: Dict[str, torch.Tensor],
    drift_modes_fn: DriftModesFn,
    sigma: torch.Tensor,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    index_set: MultiIndexSet,
    num_modes_kx: int = 1,
    num_modes_kt: int = 4,
    active_order: int | None = None,
    triple_product: WickTripleProduct | None = None,
    noise_type: str = "multiplicative",
    u0_col: torch.Tensor | None = None,
    lambda_ic: float = 10.0,
    domain_length: float = 1.0,
    t_max: float = 1.0,
    parseval_loss: bool = True,
    triangular_stop_grad: bool = True,
    causal_eps: float = 1.0,
    order_weights: Tuple[float, float, float] = (10.0, 2.0, 0.5),
    return_residual: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute label-free WCE propagator loss for a user-defined 1D semilinear Ito SPDE.

    Targets SPDEs of the form:
        du = D(u, u_x, u_xx; theta) dt + sigma * g(u) * dW(x, t),
    where `drift_modes_fn(u, u_x, u_xx, triple_product)` returns the chaos-projected
    deterministic operator D_gamma(x, t) of shape (B, J_act, N_x, N_t).
    """
    u = pred["u"]
    u_t = pred["u_t"]
    u_x = pred["u_x"]
    u_xx = pred["u_xx"]

    device = u.device
    j_act = u.shape[1]
    eff_order = index_set.p if active_order is None else active_order

    if parseval_loss and triangular_stop_grad and j_act > 1:
        u_mean_grad = torch.cat([u[:, :1], u[:, 1:].detach()], dim=1)
        ux_mean_grad = torch.cat([u_x[:, :1], u_x[:, 1:].detach()], dim=1)
        uxx_mean_grad = torch.cat([u_xx[:, :1], u_xx[:, 1:].detach()], dim=1)
        drift_0 = drift_modes_fn(u_mean_grad, ux_mean_grad, uxx_mean_grad, triple_product)[:, :1]

        u_det0 = torch.cat([u[:, :1].detach(), u[:, 1:]], dim=1)
        ux_det0 = torch.cat([u_x[:, :1].detach(), u_x[:, 1:]], dim=1)
        uxx_det0 = torch.cat([u_xx[:, :1].detach(), u_xx[:, 1:]], dim=1)
        drift_hi = drift_modes_fn(u_det0, ux_det0, uxx_det0, triple_product)[:, 1:]
        drift = torch.cat([drift_0, drift_hi], dim=1)
    else:
        drift = drift_modes_fn(u, u_x, u_xx, triple_product)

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

                u_src = (
                    u[:, src, :, :].detach()
                    if (parseval_loss and triangular_stop_grad)
                    else u[:, src, :, :]
                )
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

    residual = u_t - drift - forcing

    orders_act = index_set.orders[:j_act].to(device).float()
    sigma_scale = torch.pow(
        sigma.view(-1, 1), orders_act.view(1, -1)
    ).view(-1, j_act, 1, 1)
    norm_residual = residual / sigma_scale.clamp_min(1e-6)

    loss_pde = aggregate_wce_residual_loss(
        norm_residual,
        index_set.orders[:j_act].to(device),
        active_order=eff_order,
        parseval_loss=parseval_loss,
        causal_eps=causal_eps,
        order0_weight=order_weights[0],
        order1_weight=order_weights[1],
        order2_weight=order_weights[2],
    )

    if u0_col is not None:
        loss_ic = ((u[:, 0, :, 0] - u0_col) ** 2).mean()
    else:
        loss_ic = torch.zeros((), device=device, dtype=u.dtype)

    total_loss = loss_pde + lambda_ic * loss_ic
    out: Dict[str, torch.Tensor] = {"total": total_loss, "pde": loss_pde, "ic": loss_ic}
    if return_residual:
        out["residual"] = residual.detach()
    return out


@torch.no_grad()
def predict_moments(
    model: torch.nn.Module,
    u0_sensors: torch.Tensor,
    theta_norm: torch.Tensor,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    index_set: MultiIndexSet,
    noise_amp: torch.Tensor,
    compute_cov: bool = False,
    num_samples: int = 0,
    sample_seed: int = 123,
) -> Dict[str, torch.Tensor]:
    """Run single-pass WCE inference (no AD) to return mean, variance, and optional covariance/paths."""
    was_training = model.training
    model.eval()
    try:
        device = u0_sensors.device
        chaos_feats = index_set.features(device=device)
        orders = index_set.orders.to(device)
        modes = model(
            u0_sensors,
            theta_norm,
            x_grid,
            t_grid,
            chaos_feats,
            return_derivs=False,
            noise_amp=noise_amp,
            chaos_orders=orders,
        )["u"]  # (B, J, N_x, N_t)
    finally:
        if was_training:
            model.train()

    mean, var = compute_wce_statistics(modes)
    out: Dict[str, torch.Tensor] = {"modes": modes, "mean": mean, "var": var}
    if compute_cov:
        out["cov"] = torch.stack([compute_spatial_covariance(modes[b]) for b in range(modes.shape[0])], dim=0)
    if num_samples > 0:
        out["samples"] = torch.stack(
            [
                reconstruct_wce_samples(modes[b, :, :, -1], index_set, num_samples=num_samples, seed=sample_seed + b)
                for b in range(modes.shape[0])
            ],
            dim=0,
        )
    return out
