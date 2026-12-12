"""Three-factor coordinate-separable 2D PI-WCE-DeepONet with 2D spectral IC lifting."""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
from torch.func import jvp

from src.models.pi_wce_deeponet import ModifiedMLP, build_mlp


def lift_periodic_u0_2d(
    u0_sensors: torch.Tensor,
    x_grid: torch.Tensor,
    y_grid: torch.Tensor,
    domain_length: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate exact 2D periodic trigonometric interpolant of u0_sensors and derivatives.

    Args:
        u0_sensors: Sensor values on uniform N_x x N_y grid, shape (B, N_sx, N_sy).
        x_grid: 1D x-coordinates, shape (N_x,).
        y_grid: 1D y-coordinates, shape (N_y,).

    Returns:
        u0_xy, u0_x, u0_y, u0_lap each of shape (B, N_x, N_y).
    """
    n_sx, n_sy = u0_sensors.shape[1], u0_sensors.shape[2]
    u_hat = torch.fft.fft2(u0_sensors, dim=(1, 2)) / float(n_sx * n_sy)

    fx = 2.0 * math.pi * torch.fft.fftfreq(n_sx, d=domain_length / n_sx, device=u0_sensors.device, dtype=u0_sensors.dtype)
    fy = 2.0 * math.pi * torch.fft.fftfreq(n_sy, d=domain_length / n_sy, device=u0_sensors.device, dtype=u0_sensors.dtype)

    px = fx.unsqueeze(1) * x_grid.unsqueeze(0)  # (N_sx, N_x)
    py = fy.unsqueeze(1) * y_grid.unsqueeze(0)  # (N_sy, N_y)
    ex = torch.complex(torch.cos(px), torch.sin(px))
    ey = torch.complex(torch.cos(py), torch.sin(py))

    ex_d1 = (1j * fx.unsqueeze(1)) * ex
    ex_d2 = (-(fx.unsqueeze(1) ** 2)) * ex
    ey_d1 = (1j * fy.unsqueeze(1)) * ey
    ey_d2 = (-(fy.unsqueeze(1) ** 2)) * ey

    # Separable 2D FFT synthesis: (B, N_sx, N_sy) -> (B, N_x, N_y)
    tmp_0 = torch.matmul(u_hat.transpose(1, 2), ex).transpose(1, 2)
    u0_xy = torch.matmul(tmp_0, ey).real
    u0_y = torch.matmul(tmp_0, ey_d1).real
    u0_yy = torch.matmul(tmp_0, ey_d2).real

    tmp_x = torch.matmul(u_hat.transpose(1, 2), ex_d1).transpose(1, 2)
    u0_x = torch.matmul(tmp_x, ey).real

    tmp_xx = torch.matmul(u_hat.transpose(1, 2), ex_d2).transpose(1, 2)
    u0_xx = torch.matmul(tmp_xx, ey).real
    return u0_xy, u0_x, u0_y, u0_xx + u0_yy


class _Separable2DTier(nn.Module):
    """Single hierarchy tier with ModifiedMLP branch, orthogonal chaos head, and 1D (x, y, t) trunks."""

    def __init__(
        self,
        branch_in_dim: int,
        chaos_feat_dim: int,
        num_modes: int,
        latent_dim_r: int,
        branch_hidden_dims: Sequence[int],
        trunk_hidden_dims: Sequence[int],
        chaos_embed_dims: Sequence[int],
        num_fourier_xy: int = 3,
        num_fourier_t: int = 3,
        domain_length: float = 1.0,
        t_max: float = 0.5,
        activation: str = "tanh",
        use_modified_mlp: bool = True,
    ) -> None:
        super().__init__()
        self.num_modes = num_modes
        self.latent_dim_r = latent_dim_r
        self.num_fourier_xy = num_fourier_xy
        self.num_fourier_t = num_fourier_t
        self.domain_length = domain_length
        self.t_max = t_max

        cls_branch = ModifiedMLP if use_modified_mlp else build_mlp
        self.branch_net = cls_branch(branch_in_dim, branch_hidden_dims, latent_dim_r, activation)
        self.trunk_x_net = build_mlp(2 * num_fourier_xy, trunk_hidden_dims, latent_dim_r, activation)
        self.trunk_y_net = build_mlp(2 * num_fourier_xy, trunk_hidden_dims, latent_dim_r, activation)
        self.trunk_t_net = build_mlp(1 + 2 * num_fourier_t, trunk_hidden_dims, latent_dim_r, activation)

        if num_modes > 1:
            self.chaos_head = build_mlp(chaos_feat_dim, chaos_embed_dims, latent_dim_r, activation)
            emb_table = torch.empty(num_modes, latent_dim_r)
            nn.init.orthogonal_(emb_table, gain=0.8)
            self.mode_embed = nn.Parameter(emb_table)
        else:
            self.chaos_head = None
            self.register_parameter("mode_embed", None)

    def _feat_xy(self, z: torch.Tensor) -> torch.Tensor:
        ks = torch.arange(1, self.num_fourier_xy + 1, device=z.device, dtype=z.dtype)
        ang = (2.0 * math.pi / self.domain_length) * z.unsqueeze(-1) * ks
        return torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)

    def _feat_t(self, t: torch.Tensor) -> torch.Tensor:
        if self.num_fourier_t <= 0:
            return (t / self.t_max).unsqueeze(-1)
        ks = torch.arange(1, self.num_fourier_t + 1, device=t.device, dtype=t.dtype)
        ang = (math.pi / self.t_max) * t.unsqueeze(-1) * ks
        return torch.cat([(t / self.t_max).unsqueeze(-1), torch.cos(ang), torch.sin(ang)], dim=-1)

    def forward_tier(
        self,
        branch_inp: torch.Tensor,
        chaos_feats_sub: torch.Tensor | None,
        x_grid: torch.Tensor,
        y_grid: torch.Tensor,
        t_grid: torch.Tensor,
        return_derivs: bool = True,
    ) -> Tuple[torch.Tensor, ...]:
        """Compute separable latent tensor fields (B, J_tier, N_x, N_y, N_t) and exact 1D jvp derivatives."""
        bsz = branch_inp.shape[0]
        n_x, n_y, n_t = x_grid.numel(), y_grid.numel(), t_grid.numel()
        b_vec = self.branch_net(branch_inp)
        if self.num_modes > 1:
            assert chaos_feats_sub is not None and self.chaos_head is not None and self.mode_embed is not None
            c_vec = self.chaos_head(chaos_feats_sub[: self.num_modes]) + self.mode_embed[: self.num_modes]
            bc = (b_vec.unsqueeze(1) * c_vec.unsqueeze(0)).reshape(bsz * self.num_modes, self.latent_dim_r)
        else:
            bc = b_vec

        if not return_derivs:
            fx = self.trunk_x_net(self._feat_xy(x_grid))
            fy = self.trunk_y_net(self._feat_xy(y_grid))
            ft = self.trunk_t_net(self._feat_t(t_grid))
            xyt = (fx[:, None, None, :] * fy[None, :, None, :] * ft[None, None, :, :]).reshape(
                n_x * n_y * n_t, self.latent_dim_r
            )
            val = (bc @ xyt.t()).view(bsz, self.num_modes, n_x, n_y, n_t)
            return (val,)

        ones_x = torch.ones_like(x_grid)
        ones_y = torch.ones_like(y_grid)
        ones_t = torch.ones_like(t_grid)
        fx_fn = lambda inp: self.trunk_x_net(self._feat_xy(inp))
        fy_fn = lambda inp: self.trunk_y_net(self._feat_xy(inp))
        ft_fn = lambda inp: self.trunk_t_net(self._feat_t(inp))

        fx, fx_x = jvp(fx_fn, (x_grid,), (ones_x,))
        _, fx_xx = jvp(lambda inp: jvp(fx_fn, (inp,), (ones_x,))[1], (x_grid,), (ones_x,))
        fy, fy_y = jvp(fy_fn, (y_grid,), (ones_y,))
        _, fy_yy = jvp(lambda inp: jvp(fy_fn, (inp,), (ones_y,))[1], (y_grid,), (ones_y,))
        ft, ft_t = jvp(ft_fn, (t_grid,), (ones_t,))

        def _gemm(ax: torch.Tensor, ay: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
            xyt = (ax[:, None, None, :] * ay[None, :, None, :] * at[None, None, :, :]).reshape(
                n_x * n_y * n_t, self.latent_dim_r
            )
            return (bc @ xyt.t()).view(bsz, self.num_modes, n_x, n_y, n_t)

        u_raw = _gemm(fx, fy, ft)
        ut_raw = _gemm(fx, fy, ft_t)
        ux_raw = _gemm(fx_x, fy, ft)
        uy_raw = _gemm(fx, fy_y, ft)
        ulap_raw = _gemm(fx_xx, fy, ft) + _gemm(fx, fy_yy, ft)
        return u_raw, ut_raw, ux_raw, uy_raw, ulap_raw


class PIWCEDeepONet2D(nn.Module):
    """Coordinate-separable 2D+time PI-WCE-DeepONet with three-factor trunk AD and 2D IC lifting."""

    def __init__(
        self,
        sensor_side: int,
        param_dim: int,
        chaos_feat_dim: int,
        num_modes: int = 15,
        order1_count: int = 4,
        three_tier: bool = True,
        hard_ic: bool = True,
        r0: int = 64,
        r1: int = 64,
        r2: int = 80,
        branch_hidden_dims: Sequence[int] = (128, 128),
        trunk_hidden_dims: Sequence[int] = (64, 64),
        chaos_embed_dims: Sequence[int] = (64, 64),
        num_fourier_xy: int = 3,
        num_fourier_t: int = 3,
        domain_length: float = 1.0,
        t_max: float = 0.5,
        activation: str = "tanh",
        use_modified_mlp: bool = True,
    ) -> None:
        super().__init__()
        self.sensor_side = sensor_side
        self.num_modes = num_modes
        self.order1_count = order1_count
        self.three_tier = three_tier
        self.hard_ic = hard_ic
        self.domain_length = domain_length
        self.t_max = t_max

        in_b = sensor_side * sensor_side + param_dim
        if three_tier:
            self.tier0 = _Separable2DTier(
                in_b, chaos_feat_dim, 1, r0, branch_hidden_dims, trunk_hidden_dims,
                chaos_embed_dims, num_fourier_xy, num_fourier_t, domain_length, t_max,
                activation, use_modified_mlp,
            )
            self.tier1 = _Separable2DTier(
                in_b, chaos_feat_dim, order1_count, r1, branch_hidden_dims, trunk_hidden_dims,
                chaos_embed_dims, num_fourier_xy, num_fourier_t, domain_length, t_max,
                activation, use_modified_mlp,
            )
            self.tier2 = _Separable2DTier(
                in_b, chaos_feat_dim, num_modes - 1 - order1_count, r2, branch_hidden_dims,
                trunk_hidden_dims, chaos_embed_dims, num_fourier_xy, num_fourier_t,
                domain_length, t_max, activation, use_modified_mlp,
            )
            self.single_tier = None
        else:
            self.tier0 = None
            self.tier1 = None
            self.tier2 = None
            self.single_tier = _Separable2DTier(
                in_b, chaos_feat_dim, num_modes, r2, branch_hidden_dims, trunk_hidden_dims,
                chaos_embed_dims, num_fourier_xy, num_fourier_t, domain_length, t_max,
                activation, use_modified_mlp,
            )

    def clip_grad_norm_by_hierarchy(self, max_norm: float = 1.0) -> None:
        if self.three_tier:
            for tier in (self.tier0, self.tier1, self.tier2):
                if tier is not None:
                    torch.nn.utils.clip_grad_norm_(tier.parameters(), max_norm)
        elif self.single_tier is not None:
            torch.nn.utils.clip_grad_norm_(self.single_tier.parameters(), max_norm)

    def forward(
        self,
        u0_sensors: torch.Tensor,
        theta_norm: torch.Tensor,
        x_grid: torch.Tensor,
        y_grid: torch.Tensor,
        t_grid: torch.Tensor,
        chaos_feats: torch.Tensor,
        noise_amp: torch.Tensor | None = None,
        chaos_orders: torch.Tensor | None = None,
        return_derivs: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate 2D chaos modes (B, J, N_x, N_y, N_t) and derivatives."""
        bsz = u0_sensors.shape[0]
        n_x, n_y, n_t = x_grid.numel(), y_grid.numel(), t_grid.numel()
        b_inp = torch.cat([u0_sensors.reshape(bsz, -1), theta_norm], dim=-1)

        if self.three_tier:
            assert self.tier0 is not None and self.tier1 is not None and self.tier2 is not None
            o0 = self.tier0.forward_tier(b_inp, None, x_grid, y_grid, t_grid, return_derivs)
            o1 = self.tier1.forward_tier(
                b_inp, chaos_feats[1 : 1 + self.order1_count], x_grid, y_grid, t_grid, return_derivs
            )
            o2 = self.tier2.forward_tier(
                b_inp, chaos_feats[1 + self.order1_count :], x_grid, y_grid, t_grid, return_derivs
            )
            parts = [torch.cat([a, b, c], dim=1) for a, b, c in zip(o0, o1, o2)]
        else:
            assert self.single_tier is not None
            parts = list(self.single_tier.forward_tier(b_inp, chaos_feats, x_grid, y_grid, t_grid, return_derivs))

        u_tilde = parts[0]
        if not self.hard_ic:
            if not return_derivs:
                return {"u": u_tilde}
            return {
                "u": u_tilde,
                "u_t": parts[1],
                "u_x": parts[2],
                "u_y": parts[3],
                "u_lap": parts[4],
                "u_scaled": u_tilde,
                "u_t_scaled": parts[1],
                "u_x_scaled": parts[2],
                "u_y_scaled": parts[3],
                "u_lap_scaled": parts[4],
            }

        u0_xy, u0_x, u0_y, u0_lap = lift_periodic_u0_2d(
            u0_sensors, x_grid, y_grid, domain_length=self.domain_length
        )
        t_factor = t_grid.view(1, 1, 1, 1, n_t)
        if noise_amp is None:
            amp_hi = torch.ones((bsz, self.num_modes - 1, 1, 1, 1), device=u_tilde.device, dtype=u_tilde.dtype)
        else:
            assert chaos_orders is not None
            ord_hi = chaos_orders[1:].to(u_tilde.device).to(u_tilde.dtype)
            amp_hi = torch.pow(noise_amp.view(-1, 1), ord_hi.view(1, -1)).view(bsz, self.num_modes - 1, 1, 1, 1)

        u_0 = u0_xy.view(bsz, 1, n_x, n_y, 1) + t_factor * u_tilde[:, :1]
        u_hi_sc = t_factor * u_tilde[:, 1:]
        u_sc = torch.cat([u_0, u_hi_sc], dim=1)
        u_phys = torch.cat([u_0, amp_hi * u_hi_sc], dim=1)
        if not return_derivs:
            return {"u": u_phys, "u_scaled": u_sc}

        ut_tilde, ux_tilde, uy_tilde, ulap_tilde = parts[1], parts[2], parts[3], parts[4]
        ut_0 = u_tilde[:, :1] + t_factor * ut_tilde[:, :1]
        ut_hi_sc = u_tilde[:, 1:] + t_factor * ut_tilde[:, 1:]
        ut_sc = torch.cat([ut_0, ut_hi_sc], dim=1)
        ut_phys = torch.cat([ut_0, amp_hi * ut_hi_sc], dim=1)

        ux_0 = u0_x.view(bsz, 1, n_x, n_y, 1) + t_factor * ux_tilde[:, :1]
        ux_hi_sc = t_factor * ux_tilde[:, 1:]
        ux_sc = torch.cat([ux_0, ux_hi_sc], dim=1)
        ux_phys = torch.cat([ux_0, amp_hi * ux_hi_sc], dim=1)

        uy_0 = u0_y.view(bsz, 1, n_x, n_y, 1) + t_factor * uy_tilde[:, :1]
        uy_hi_sc = t_factor * uy_tilde[:, 1:]
        uy_sc = torch.cat([uy_0, uy_hi_sc], dim=1)
        uy_phys = torch.cat([uy_0, amp_hi * uy_hi_sc], dim=1)

        ulap_0 = u0_lap.view(bsz, 1, n_x, n_y, 1) + t_factor * ulap_tilde[:, :1]
        ulap_hi_sc = t_factor * ulap_tilde[:, 1:]
        ulap_sc = torch.cat([ulap_0, ulap_hi_sc], dim=1)
        ulap_phys = torch.cat([ulap_0, amp_hi * ulap_hi_sc], dim=1)

        return {
            "u": u_phys,
            "u_t": ut_phys,
            "u_x": ux_phys,
            "u_y": uy_phys,
            "u_lap": ulap_phys,
            "u_scaled": u_sc,
            "u_t_scaled": ut_sc,
            "u_x_scaled": ux_sc,
            "u_y_scaled": uy_sc,
            "u_lap_scaled": ulap_sc,
        }
