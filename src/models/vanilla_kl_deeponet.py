"""Vanilla (Non-Separable) PI-DeepONet + Karhunen-Loeve pathwise baseline."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

from src.models.pi_wce_deeponet import build_mlp


class VanillaKLPIDeepONet(nn.Module):
    """Standard non-separable PI-DeepONet with Karhunen-Loeve noise parameterization.

    Maps (u0_sensors, theta, xi) -> u(x, t; omega) via a monolithic (x, t) trunk MLP.
    """

    def __init__(
        self,
        branch_sensors: int,
        param_dim: int,
        kl_dim_m: int,
        hidden_dims: Sequence[int] = (128, 128, 128),
        latent_dim_r: int = 64,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.branch_net = build_mlp(
            in_dim=branch_sensors + param_dim + kl_dim_m,
            hidden_dims=hidden_dims,
            out_dim=latent_dim_r,
            activation=activation,
        )
        self.trunk_net = build_mlp(
            in_dim=2,
            hidden_dims=hidden_dims,
            out_dim=latent_dim_r,
            activation=activation,
        )

    def forward(
        self,
        u0_sensors: torch.Tensor,
        theta_norm: torch.Tensor,
        xi: torch.Tensor,
        x_pts: torch.Tensor,
        t_pts: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate u(x, t) for each sample in batch at collocation points (x_pts, t_pts).

        Args:
            u0_sensors: (B, N_s)
            theta_norm: (B, D_theta)
            xi: (B, M)
            x_pts: (B, N_p, 1) with requires_grad=True if computing PDE derivatives
            t_pts: (B, N_p, 1) with requires_grad=True if computing PDE derivatives
        Returns:
            u: (B, N_p)
        """
        b = self.branch_net(torch.cat([u0_sensors, theta_norm, xi], dim=-1))  # (B, r)
        xt = torch.cat([x_pts, t_pts], dim=-1)  # (B, N_p, 2)
        tau = self.trunk_net(xt)  # (B, N_p, r)
        return torch.einsum("br,bpr->bp", b, tau)
