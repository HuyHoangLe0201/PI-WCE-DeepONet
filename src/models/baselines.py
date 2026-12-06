"""Baseline neural operator architectures for SPDE benchmarking.

Implements five additional baseline families to complement PIWCEDeepONet variants
and VanillaKLPIDeepONet:
1. FNO1dSpaceTime: 2D Fourier Neural Operator mapping (u0, theta, x, t) -> (mean, std).
2. VanillaMomentDeepONet: Standard supervised Branch-Trunk DeepONet for moments.
3. SDEONet: Pathwise supervised Stochastic DeepONet with Gaussian latent noise xi.
4. GPCDeeponet: Generalized Polynomial Chaos DeepONet predicting Hermite coefficients.
5. MeanFieldPIDeepONet: Deterministic physics-informed DeepONet without chaos closure.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.pi_wce_deeponet import build_mlp


class SpectralConv2d(nn.Module):
    """2D Fourier spectral convolution layer (periodic in x, padded in t)."""

    def __init__(self, in_ch: int, out_ch: int, modes_x: int, modes_t: int) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes_x = modes_x
        self.modes_t = modes_t
        scale = 1.0 / (in_ch * out_ch)
        self.weights1 = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, modes_x, modes_t, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, modes_x, modes_t, dtype=torch.cfloat)
        )

    @staticmethod
    def _compl_mul2d(inp: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", inp, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs, _, nx, nt = x.shape
        x_ft = torch.fft.rfft2(x, dim=(-2, -1))
        out_ft = torch.zeros(
            bs, self.out_ch, nx, nt // 2 + 1, dtype=torch.cfloat, device=x.device
        )
        mx = min(self.modes_x, nx // 2)
        mt = min(self.modes_t, nt // 2 + 1)
        out_ft[:, :, :mx, :mt] = self._compl_mul2d(
            x_ft[:, :, :mx, :mt], self.weights1[:, :, :mx, :mt]
        )
        out_ft[:, :, -mx:, :mt] = self._compl_mul2d(
            x_ft[:, :, -mx:, :mt], self.weights2[:, :, :mx, :mt]
        )
        return torch.fft.irfft2(out_ft, s=(nx, nt), dim=(-2, -1))


class FNO1dSpaceTime(nn.Module):
    """2D Space-Time Fourier Neural Operator predicting (E[u], Std[u]) on a grid."""

    def __init__(
        self,
        param_dim: int,
        width: int = 32,
        modes_x: int = 12,
        modes_t: int = 8,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.fc0 = nn.Linear(3 + param_dim, width)
        self.convs = nn.ModuleList(
            [SpectralConv2d(width, width, modes_x, modes_t) for _ in range(num_layers)]
        )
        self.ws = nn.ModuleList(
            [nn.Conv2d(width, width, kernel_size=1) for _ in range(num_layers)]
        )
        self.fc1 = nn.Linear(width, 64)
        self.fc2 = nn.Linear(64, 2)  # (mean, log_std)

    def forward(
        self,
        u0_grid: torch.Tensor,
        theta_norm: torch.Tensor,
        x_grid: torch.Tensor,
        t_grid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict (mean, var) of shape (B, Nx, Nt)."""
        bs, nx = u0_grid.shape
        nt = t_grid.numel()
        u0_exp = u0_grid.unsqueeze(-1).expand(bs, nx, nt)
        x_exp = x_grid.view(1, nx, 1).expand(bs, nx, nt)
        t_exp = t_grid.view(1, 1, nt).expand(bs, nx, nt)
        th_exp = theta_norm.view(bs, 1, 1, -1).expand(bs, nx, nt, -1)

        inp = torch.cat(
            [u0_exp.unsqueeze(-1), x_exp.unsqueeze(-1), t_exp.unsqueeze(-1), th_exp],
            dim=-1,
        )
        h = self.fc0(inp).permute(0, 3, 1, 2)  # (B, C, Nx, Nt)
        # Pad t slightly for non-periodic time axis
        pad_t = 4
        h = F.pad(h, (0, pad_t))
        for conv, w in zip(self.convs, self.ws):
            h = F.gelu(conv(h) + w(h))
        h = h[..., :nt].permute(0, 2, 3, 1)  # (B, Nx, Nt, C)
        out = self.fc2(F.gelu(self.fc1(h)))
        mean = out[..., 0]
        var = F.softplus(out[..., 1]).pow(2)
        return mean, var


class VanillaMomentDeepONet(nn.Module):
    """Standard supervised Branch-Trunk DeepONet predicting (E[u], Var[u])."""

    def __init__(
        self,
        branch_sensors: int,
        param_dim: int,
        hidden_dims: Sequence[int] = (128, 128, 128),
        latent_dim_r: int = 64,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.branch_mean = build_mlp(
            branch_sensors + param_dim, hidden_dims, latent_dim_r, activation
        )
        self.branch_std = build_mlp(
            branch_sensors + param_dim, hidden_dims, latent_dim_r, activation
        )
        self.trunk = build_mlp(2, hidden_dims, latent_dim_r, activation)
        self.bias_mean = nn.Parameter(torch.zeros(1))
        self.bias_std = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        u0_sensors: torch.Tensor,
        theta_norm: torch.Tensor,
        x_pts: torch.Tensor,
        t_pts: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict (mean, var) at query points (x_pts, t_pts) of shape (Nx, Nt) or (N_p,)."""
        inp_b = torch.cat([u0_sensors, theta_norm], dim=-1)
        bm = self.branch_mean(inp_b)
        bs_net = self.branch_std(inp_b)
        xt = torch.stack([x_pts.reshape(-1), t_pts.reshape(-1)], dim=-1)
        tau = self.trunk(xt)  # (N_p, r)
        mean = torch.einsum("br,pr->bp", bm, tau) + self.bias_mean
        std_raw = torch.einsum("br,pr->bp", bs_net, tau) + self.bias_std
        var = F.softplus(std_raw).pow(2)
        return mean, var


class SDEONet(nn.Module):
    """Pathwise supervised Stochastic DeepONet with latent Gaussian noise xi."""

    def __init__(
        self,
        branch_sensors: int,
        param_dim: int,
        noise_dim_m: int,
        hidden_dims: Sequence[int] = (128, 128, 128),
        latent_dim_r: int = 64,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.branch = build_mlp(
            branch_sensors + param_dim + noise_dim_m,
            hidden_dims,
            latent_dim_r,
            activation,
        )
        self.trunk = build_mlp(2, hidden_dims, latent_dim_r, activation)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        u0_sensors: torch.Tensor,
        theta_norm: torch.Tensor,
        xi: torch.Tensor,
        x_pts: torch.Tensor,
        t_pts: torch.Tensor,
    ) -> torch.Tensor:
        inp_b = torch.cat([u0_sensors, theta_norm, xi], dim=-1)
        b = self.branch(inp_b)
        xt = torch.stack([x_pts.reshape(-1), t_pts.reshape(-1)], dim=-1)
        tau = self.trunk(xt)
        return torch.einsum("br,pr->bp", b, tau) + self.bias


class GPCDeeponet(nn.Module):
    """Generalized Polynomial Chaos (gPC) DeepONet predicting Hermite coefficients.

    Uses supervised regression on MC trajectories u(x, t; xi) projected onto
    normalized Hermite chaos modes H_alpha(xi), then computes analytical moments.
    """

    def __init__(
        self,
        branch_sensors: int,
        param_dim: int,
        num_modes: int,
        hidden_dims: Sequence[int] = (128, 128, 128),
        latent_dim_r: int = 64,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.num_modes = num_modes
        self.latent_dim_r = latent_dim_r
        self.branch = build_mlp(
            branch_sensors + param_dim, hidden_dims, latent_dim_r, activation
        )
        self.trunk = build_mlp(2, hidden_dims, latent_dim_r, activation)
        self.mode_head = nn.Linear(latent_dim_r, num_modes)

    def forward_modes(
        self,
        u0_sensors: torch.Tensor,
        theta_norm: torch.Tensor,
        x_pts: torch.Tensor,
        t_pts: torch.Tensor,
    ) -> torch.Tensor:
        """Return gPC coefficients of shape (B, J, N_p)."""
        b = self.branch(torch.cat([u0_sensors, theta_norm], dim=-1))  # (B, r)
        xt = torch.stack([x_pts.reshape(-1), t_pts.reshape(-1)], dim=-1)
        tau = self.trunk(xt)  # (N_p, r)
        # Mode projection weights: (J, r)
        w = self.mode_head.weight  # (J, r)
        coeffs = torch.einsum("br,pr,jr->bjp", b, tau, w)
        return coeffs + self.mode_head.bias.view(1, -1, 1)


class MeanFieldPIDeepONet(nn.Module):
    """Deterministic Mean-Field PI-DeepONet (solves unclosed mean PDE + naive variance).

    Ignores higher-order Wick-Hermite / Reynolds-stress couplings in the mean PDE
    and estimates variance solely via a linearized first-order perturbation term.
    """

    def __init__(
        self,
        branch_sensors: int,
        param_dim: int,
        hidden_dims: Sequence[int] = (128, 128, 128),
        latent_dim_r: int = 64,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.branch = build_mlp(
            branch_sensors + param_dim, hidden_dims, latent_dim_r, activation
        )
        self.trunk = build_mlp(4, hidden_dims, latent_dim_r, activation)
        self.var_head = build_mlp(
            branch_sensors + param_dim, (64, 64), latent_dim_r, activation
        )

    def forward_mean(
        self,
        u0_sensors: torch.Tensor,
        theta_norm: torch.Tensor,
        x_pts: torch.Tensor,
        t_pts: torch.Tensor,
    ) -> torch.Tensor:
        """Predict mean u_0(x, t) with periodic x encoding and hard IC."""
        b = self.branch(torch.cat([u0_sensors, theta_norm], dim=-1))  # (B, r)
        ang = 2.0 * math.pi * x_pts
        feat = torch.cat([torch.cos(ang), torch.sin(ang), x_pts, t_pts], dim=-1)
        tau = self.trunk(feat)  # (..., r)
        if tau.dim() == 2:
            raw = torch.einsum("br,pr->bp", b, tau)
        else:
            raw = torch.einsum("br,bpr->bp", b, tau)
        return raw

    def forward_var(
        self,
        u0_sensors: torch.Tensor,
        theta_norm: torch.Tensor,
        x_pts: torch.Tensor,
        t_pts: torch.Tensor,
        sigma: torch.Tensor,
        mean_pred: torch.Tensor,
    ) -> torch.Tensor:
        """Naive linearized variance proxy: (sigma * sqrt(t) * mean_pred)^2 * gate."""
        bv = self.var_head(torch.cat([u0_sensors, theta_norm], dim=-1))
        ang = 2.0 * math.pi * x_pts
        feat = torch.cat([torch.cos(ang), torch.sin(ang), x_pts, t_pts], dim=-1)
        tau = self.trunk(feat)
        if tau.dim() == 2:
            gate = torch.sigmoid(torch.einsum("br,pr->bp", bv, tau))
        else:
            gate = torch.sigmoid(torch.einsum("br,bpr->bp", bv, tau))
        t_flat = t_pts.reshape(1, -1) if t_pts.dim() == 2 else t_pts.squeeze(-1)
        return (sigma.view(-1, 1) ** 2) * t_flat * (mean_pred ** 2) * gate
