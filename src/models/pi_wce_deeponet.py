"""Separable Physics-Informed Wiener-Chaos DeepONet (PI-WCE-DeepONet)."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.func import jvp

from src.wce.basis import eval_cosine_antiderivative
from src.wce.spacetime_basis import eval_spatial_fourier_basis


def _get_activation(name: str) -> nn.Module:
    name_l = name.lower()
    if name_l == "tanh":
        return nn.Tanh()
    if name_l == "silu":
        return nn.SiLU()
    if name_l == "gelu":
        return nn.GELU()
    if name_l == "relu":
        return nn.ReLU()
    raise ValueError(f"Unsupported activation: {name}")


def build_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    activation: str = "tanh",
) -> nn.Sequential:
    layers: List[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(_get_activation(activation))
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class ModifiedMLP(nn.Module):
    """Wang et al. (2021) input-gated Modified MLP for gradient-pathology mitigation."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int],
        out_dim: int,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.act = _get_activation(activation)
        if not hidden_dims:
            self.u_proj = None
            self.v_proj = None
            self.hidden = nn.ModuleList()
            self.out_layer = nn.Linear(in_dim, out_dim)
            return
        w0 = hidden_dims[0]
        self.u_proj = nn.Linear(in_dim, w0)
        self.v_proj = nn.Linear(in_dim, w0)
        self.hidden = nn.ModuleList()
        prev = in_dim
        for h in hidden_dims:
            self.hidden.append(nn.Linear(prev, h))
            prev = h
        self.out_layer = nn.Linear(prev, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.u_proj is None or self.v_proj is None:
            return self.out_layer(x)
        u = self.act(self.u_proj(x))
        v = self.act(self.v_proj(x))
        h = x
        for layer in self.hidden:
            g = self.act(layer(h))
            h = (1.0 - g) * u + g * v if g.shape[-1] == u.shape[-1] else g
        return self.out_layer(h)


def _make_net(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    activation: str = "tanh",
    use_modified_mlp: bool = False,
) -> nn.Module:
    if use_modified_mlp:
        return ModifiedMLP(in_dim, hidden_dims, out_dim, activation=activation)
    return build_mlp(in_dim, hidden_dims, out_dim, activation=activation)


class PIWCEDeepONet(nn.Module):
    """Physics-Informed Wiener-Chaos DeepONet with Separable Trunk and Chaos Conditioning.

    Computes u_alpha(x, t; u_0, theta) = sum_{j=1}^r b_j(u_0, theta) * tau_j(x, t) * c_j(alpha)
    with hard initial-condition enforcement u_alpha(x, 0) = 0 for all |alpha| >= 1.
    """

    def __init__(
        self,
        branch_sensors: int,
        param_dim: int,
        chaos_feat_dim: int,
        branch_hidden_dims: Sequence[int],
        trunk_hidden_dims: Sequence[int],
        chaos_embed_dims: Sequence[int],
        latent_dim_r: int = 64,
        activation: str = "tanh",
        periodic_x: bool = True,
        num_fourier_x: int = 4,
        domain_length: float = 1.0,
        hard_ic_higher_modes: bool = True,
        hard_ic_mode0: bool = True,
        max_wce_modes: int = 512,
        use_orthogonal_mode_embed: bool = True,
        use_modified_mlp: bool = False,
        num_fourier_t: int = 0,
        decoupled_mean_net: bool = False,
        mean_latent_dim_r: int | None = None,
        decoupled_order1_net: bool = False,
        order1_latent_dim_r: int | None = None,
        order_matched_t_lift: bool = False,
        use_duhamel_lifting: bool = False,
    ) -> None:
        super().__init__()
        if decoupled_order1_net and not decoupled_mean_net:
            raise ValueError("decoupled_order1_net=True requires decoupled_mean_net=True.")
        self.latent_dim_r = latent_dim_r
        self.periodic_x = periodic_x
        self.num_fourier_x = num_fourier_x
        self.domain_length = domain_length
        self.hard_ic_higher_modes = hard_ic_higher_modes
        self.hard_ic_mode0 = hard_ic_mode0
        self.use_orthogonal_mode_embed = use_orthogonal_mode_embed
        self.use_modified_mlp = use_modified_mlp
        self.num_fourier_t = num_fourier_t
        self.decoupled_mean_net = decoupled_mean_net
        self.decoupled_order1_net = decoupled_order1_net
        self.order_matched_t_lift = order_matched_t_lift
        self.use_duhamel_lifting = use_duhamel_lifting

        self.branch_net = _make_net(
            in_dim=branch_sensors + param_dim,
            hidden_dims=branch_hidden_dims,
            out_dim=latent_dim_r,
            activation=activation,
            use_modified_mlp=use_modified_mlp,
        )
        if use_duhamel_lifting:
            last_lin = self.branch_net.out_layer if isinstance(self.branch_net, ModifiedMLP) else self.branch_net[-1]
            with torch.no_grad():
                last_lin.weight.mul_(0.2)
                if last_lin.bias is not None:
                    last_lin.bias.mul_(0.2)

        x_in_dim = 2 * num_fourier_x if periodic_x else 1
        t_in_dim = 1 + 2 * num_fourier_t if num_fourier_t > 0 else 1
        self.trunk_x_net = _make_net(
            in_dim=x_in_dim,
            hidden_dims=trunk_hidden_dims,
            out_dim=latent_dim_r,
            activation=activation,
            use_modified_mlp=use_modified_mlp,
        )
        self.trunk_t_net = _make_net(
            in_dim=t_in_dim,
            hidden_dims=trunk_hidden_dims,
            out_dim=latent_dim_r,
            activation=activation,
            use_modified_mlp=use_modified_mlp,
        )

        if decoupled_mean_net:
            r_mean = mean_latent_dim_r if mean_latent_dim_r is not None else min(latent_dim_r, 128)
            self.mean_branch_net = _make_net(
                in_dim=branch_sensors + param_dim,
                hidden_dims=branch_hidden_dims,
                out_dim=r_mean,
                activation=activation,
                use_modified_mlp=use_modified_mlp,
            )
            self.mean_trunk_x_net = _make_net(
                in_dim=x_in_dim,
                hidden_dims=trunk_hidden_dims,
                out_dim=r_mean,
                activation=activation,
                use_modified_mlp=use_modified_mlp,
            )
            self.mean_trunk_t_net = _make_net(
                in_dim=t_in_dim,
                hidden_dims=trunk_hidden_dims,
                out_dim=r_mean,
                activation=activation,
                use_modified_mlp=use_modified_mlp,
            )
        else:
            self.mean_branch_net = None
            self.mean_trunk_x_net = None
            self.mean_trunk_t_net = None

        if decoupled_order1_net:
            r_o1 = order1_latent_dim_r if order1_latent_dim_r is not None else min(latent_dim_r, 128)
            self.order1_branch_net = _make_net(
                in_dim=branch_sensors + param_dim,
                hidden_dims=branch_hidden_dims,
                out_dim=r_o1,
                activation=activation,
                use_modified_mlp=use_modified_mlp,
            )
            self.order1_trunk_x_net = _make_net(
                in_dim=x_in_dim,
                hidden_dims=trunk_hidden_dims,
                out_dim=r_o1,
                activation=activation,
                use_modified_mlp=use_modified_mlp,
            )
            self.order1_trunk_t_net = _make_net(
                in_dim=t_in_dim,
                hidden_dims=trunk_hidden_dims,
                out_dim=r_o1,
                activation=activation,
                use_modified_mlp=use_modified_mlp,
            )
            self.order1_chaos_head = build_mlp(
                in_dim=chaos_feat_dim,
                hidden_dims=chaos_embed_dims,
                out_dim=r_o1,
                activation=activation,
            )
            if use_orthogonal_mode_embed:
                mode1_table = torch.empty(max_wce_modes, r_o1)
                nn.init.orthogonal_(mode1_table, gain=0.8)
                self.order1_mode_embed = nn.Parameter(mode1_table)
            else:
                self.register_parameter("order1_mode_embed", None)
        else:
            self.order1_branch_net = None
            self.order1_trunk_x_net = None
            self.order1_trunk_t_net = None
            self.order1_chaos_head = None
            self.register_parameter("order1_mode_embed", None)

        self.chaos_head = build_mlp(
            in_dim=chaos_feat_dim,
            hidden_dims=chaos_embed_dims,
            out_dim=latent_dim_r,
            activation=activation,
        )
        if use_orthogonal_mode_embed:
            mode_table = torch.empty(max_wce_modes, latent_dim_r)
            nn.init.orthogonal_(mode_table, gain=0.8)
            self.mode_embed = nn.Parameter(mode_table)
        else:
            self.register_parameter("mode_embed", None)

    def _embed_x_batch(self, x_grid: torch.Tensor) -> torch.Tensor:
        """Embed 1D tensor x_grid (N_x,) into periodic Fourier features or (N_x, 1)."""
        if not self.periodic_x:
            return x_grid.unsqueeze(-1)
        feats = []
        base = 2.0 * math.pi / self.domain_length
        for k in range(1, self.num_fourier_x + 1):
            ang = base * k * x_grid
            feats.append(torch.cos(ang))
            feats.append(torch.sin(ang))
        return torch.stack(feats, dim=-1)

    def _embed_t_batch(self, t_grid: torch.Tensor) -> torch.Tensor:
        """Embed 1D tensor t_grid (N_t,) into [t] or [t, cos(k*pi*t), sin(k*pi*t)]."""
        if self.num_fourier_t <= 0:
            return t_grid.unsqueeze(-1)
        feats = [t_grid]
        for k in range(1, self.num_fourier_t + 1):
            ang = math.pi * k * t_grid
            feats.append(torch.cos(ang))
            feats.append(torch.sin(ang))
        return torch.stack(feats, dim=-1)

    def _trunk_x_batch(self, x_grid: torch.Tensor) -> torch.Tensor:
        return self.trunk_x_net(self._embed_x_batch(x_grid))

    def _trunk_t_batch(self, t_grid: torch.Tensor) -> torch.Tensor:
        return self.trunk_t_net(self._embed_t_batch(t_grid))

    def _mean_trunk_x_batch(self, x_grid: torch.Tensor) -> torch.Tensor:
        return self.mean_trunk_x_net(self._embed_x_batch(x_grid))

    def _mean_trunk_t_batch(self, t_grid: torch.Tensor) -> torch.Tensor:
        return self.mean_trunk_t_net(self._embed_t_batch(t_grid))

    def _order1_trunk_x_batch(self, x_grid: torch.Tensor) -> torch.Tensor:
        return self.order1_trunk_x_net(self._embed_x_batch(x_grid))

    def _order1_trunk_t_batch(self, t_grid: torch.Tensor) -> torch.Tensor:
        return self.order1_trunk_t_net(self._embed_t_batch(t_grid))

    @staticmethod
    def _jvp_trunk_pair(
        x_fn, t_fn, x_grid: torch.Tensor, t_grid: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ones_x = torch.ones_like(x_grid)
        ones_t = torch.ones_like(t_grid)

        def _dx_fn(x: torch.Tensor) -> torch.Tensor:
            return jvp(x_fn, (x,), (ones_x,))[1]

        tx, tx_x = jvp(x_fn, (x_grid,), (ones_x,))
        _, tx_xx = jvp(_dx_fn, (x_grid,), (ones_x,))
        tt, tt_t = jvp(t_fn, (t_grid,), (ones_t,))
        return tx, tx_x, tx_xx, tt, tt_t

    def _forward_mean_trunk_with_derivs(
        self, x_grid: torch.Tensor, t_grid: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._jvp_trunk_pair(self._mean_trunk_x_batch, self._mean_trunk_t_batch, x_grid, t_grid)

    def _forward_order1_trunk_with_derivs(
        self, x_grid: torch.Tensor, t_grid: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._jvp_trunk_pair(self._order1_trunk_x_batch, self._order1_trunk_t_batch, x_grid, t_grid)

    def clip_grad_norm_by_hierarchy(self, max_norm: float = 1.0) -> None:
        """Clip mean (p=0), order-1 (p=1), and higher-order (p>=2) parameter groups independently."""
        groups: list[list[torch.nn.Parameter]] = [[], [], []]
        for name, param in self.named_parameters():
            if param.grad is None:
                continue
            if name.startswith("mean_"):
                groups[0].append(param)
            elif name.startswith("order1_"):
                groups[1].append(param)
            else:
                groups[2].append(param)
        for grp in groups:
            if grp:
                torch.nn.utils.clip_grad_norm_(grp, max_norm)

    def forward_trunk_with_derivs(
        self, x_grid: torch.Tensor, t_grid: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute separable trunk features and 1D derivatives via forward-mode AD (jvp).

        Args:
            x_grid: Shape (N_x,).
            t_grid: Shape (N_t,).

        Returns:
            tx: (N_x, r), tx_x: (N_x, r), tx_xx: (N_x, r),
            tt: (N_t, r), tt_t: (N_t, r).
        """
        ones_x = torch.ones_like(x_grid)
        ones_t = torch.ones_like(t_grid)

        def _dx_fn(x: torch.Tensor) -> torch.Tensor:
            return jvp(self._trunk_x_batch, (x,), (ones_x,))[1]

        tx, tx_x = jvp(self._trunk_x_batch, (x_grid,), (ones_x,))
        _, tx_xx = jvp(_dx_fn, (x_grid,), (ones_x,))
        tt, tt_t = jvp(self._trunk_t_batch, (t_grid,), (ones_t,))
        return tx, tx_x, tx_xx, tt, tt_t

    def _eval_periodic_u0(
        self, u0_sensors: torch.Tensor, x_grid: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate periodic Fourier interpolant of u0_sensors and its 1st/2nd derivatives."""
        n_s = u0_sensors.shape[-1]
        u0_hat = torch.fft.rfft(u0_sensors, dim=-1)
        n_f = u0_hat.shape[-1]
        weights = torch.full((n_f,), 2.0 / n_s, device=u0_sensors.device, dtype=u0_sensors.dtype)
        weights[0] = 1.0 / n_s
        if n_s % 2 == 0:
            weights[-1] = 1.0 / n_s
        coeffs = u0_hat * weights.unsqueeze(0)

        freqs = torch.fft.rfftfreq(n_s, d=self.domain_length / n_s, device=u0_sensors.device)
        omega = (2.0 * math.pi * freqs).unsqueeze(1)  # (N_f, 1)
        phase = omega * x_grid.unsqueeze(0)  # (N_f, N_x)
        exp_ix = torch.complex(torch.cos(phase), torch.sin(phase))

        u0_x = (coeffs @ exp_ix).real
        u0_dx = (coeffs @ (1j * omega * exp_ix)).real
        u0_dxx = (coeffs @ (-(omega ** 2) * exp_ix)).real
        return u0_x, u0_dx, u0_dxx

    @staticmethod
    def _poly_prod_with_exps(basis_bnk: torch.Tensor, exp_jk: torch.Tensor) -> torch.Tensor:
        """Compute prod_k basis(..., n, k)^{exp_{j, k}} smoothly without pow(0, 0)."""
        p_max = int(exp_jk.max().item()) if exp_jk.numel() > 0 else 0
        pows = [torch.ones_like(basis_bnk)]
        for _ in range(p_max):
            pows.append(pows[-1] * basis_bnk)
        pow_stack = torch.stack(pows, dim=-1)  # (B, N, K, p_max + 1)
        out = torch.ones(
            (basis_bnk.shape[0], basis_bnk.shape[1], exp_jk.shape[0]),
            device=basis_bnk.device,
            dtype=basis_bnk.dtype,
        )
        for k in range(basis_bnk.shape[2]):
            out = out * pow_stack[:, :, k, exp_jk[:, k]]
        return out.transpose(1, 2)  # (B, J_hi, N)

    def _eval_viscous_mu(
        self,
        t: torch.Tensor,
        kt: int,
        kx: int,
        gamma_bj: torch.Tensor,
        t_max: float = 1.0,
    ) -> torch.Tensor:
        """Evaluate exact viscous Duhamel kernel mu_{i,j}(t; gamma) of shape (B, N_t, M)."""
        t_exp = t.view(1, -1, 1)  # (1, N_t, 1)
        g_exp = gamma_bj.unsqueeze(1)  # (B, 1, kx)
        g_safe = torch.where(g_exp > 1e-6, g_exp, torch.ones_like(g_exp))
        gt = g_exp * t_exp
        mu0_exact = (1.0 - torch.exp(-g_safe * t_exp)) / g_safe
        mu0_taylor = t_exp * (1.0 - 0.5 * gt + (gt ** 2) / 6.0)
        mu_list = [(1.0 / math.sqrt(t_max)) * torch.where(g_exp > 1e-6, mu0_exact, mu0_taylor)]
        scale = math.sqrt(2.0 / t_max)
        for i in range(1, kt):
            omega_i = i * math.pi / t_max
            num = g_exp * (torch.cos(omega_i * t_exp) - torch.exp(-gt)) + omega_i * torch.sin(omega_i * t_exp)
            mu_list.append(scale * num / (g_exp ** 2 + omega_i ** 2))
        # (B, N_t, kt, kx) -> (B, N_t, kt * kx) matching m = i * kx + j
        return torch.stack(mu_list, dim=2).reshape(gamma_bj.shape[0], t.numel(), kt * kx)

    def _compute_duhamel_factors(
        self,
        x_grid: torch.Tensor,
        t_grid: torch.Tensor,
        alpha_hi: torch.Tensor,
        kx: int,
        kt: int,
        t_max: float = 1.0,
        return_derivs: bool = False,
        diff_coeff: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Compute separable (viscous) Ito-Duhamel spatial & temporal factors and jvp derivatives."""
        dev = x_grid.device
        alpha_dev = alpha_hi.to(dev)
        exp_x = alpha_dev.view(alpha_hi.shape[0], kt, kx).sum(dim=1).long()
        exp_m = alpha_dev.long()
        denom = torch.exp(0.5 * torch.lgamma(alpha_dev.float() + 1.0).sum(dim=-1)).view(1, -1, 1)

        if diff_coeff is not None:
            k_spatial = torch.tensor([(j + 1) // 2 for j in range(kx)], device=dev, dtype=x_grid.dtype)
            gamma_bj = diff_coeff.to(dev).view(-1, 1) * ((2.0 * math.pi * k_spatial / self.domain_length) ** 2).view(1, kx)
        else:
            gamma_bj = torch.zeros((1, kx), device=dev, dtype=x_grid.dtype)

        def phi_x_fn(x: torch.Tensor) -> torch.Tensor:
            e_x = eval_spatial_fourier_basis(x, kx, domain_length=self.domain_length).unsqueeze(0)
            return self._poly_prod_with_exps(e_x, exp_x).squeeze(0)  # (J_hi, N_x)

        def phi_t_fn(t: torch.Tensor) -> torch.Tensor:
            mu_m = self._eval_viscous_mu(t, kt, kx, gamma_bj, t_max=t_max)  # (B, N_t, M)
            return self._poly_prod_with_exps(mu_m, exp_m) / denom  # (B, J_hi, N_t)

        if not return_derivs:
            return phi_x_fn(x_grid), phi_t_fn(t_grid), None, None, None

        ones_x = torch.ones_like(x_grid)
        ones_t = torch.ones_like(t_grid)
        phi_x, phi_x_1 = jvp(phi_x_fn, (x_grid,), (ones_x,))
        _, phi_x_2 = jvp(lambda x: jvp(phi_x_fn, (x,), (ones_x,))[1], (x_grid,), (ones_x,))
        phi_t, phi_t_1 = jvp(phi_t_fn, (t_grid,), (ones_t,))
        return phi_x, phi_t, phi_x_1, phi_x_2, phi_t_1

    def forward(
        self,
        u0_sensors: torch.Tensor,
        theta_norm: torch.Tensor,
        x_grid: torch.Tensor,
        t_grid: torch.Tensor,
        chaos_feats: torch.Tensor,
        return_derivs: bool = False,
        active_modes_end: int | None = None,
        noise_amp: torch.Tensor | None = None,
        chaos_orders: torch.Tensor | None = None,
        alpha_tensor: torch.Tensor | None = None,
        num_modes_kx: int = 1,
        num_modes_kt: int = 1,
        t_max: float = 1.0,
        diff_coeff: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate predicted WCE modes (and optionally spatial/time derivatives).

        Args:
            u0_sensors: (B, N_sensors)
            theta_norm: (B, D_theta)
            x_grid: (N_x,)
            t_grid: (N_t,)
            chaos_feats: (J, D_chaos)
            return_derivs: If True, also return 'u_t', 'u_x', 'u_xx'.
            active_modes_end: Optional prefix length J_active <= J for curriculum training.

        Returns:
            Dict containing 'u' of shape (B, J_active, N_x, N_t), and derivatives if requested.
        """
        b_inp = torch.cat([u0_sensors, theta_norm], dim=-1)
        b_vec = self.branch_net(b_inp)  # (B, r)
        feats = chaos_feats[:active_modes_end] if active_modes_end is not None else chaos_feats
        c_vec = self.chaos_head(feats)  # (J_act, r)
        if self.use_orthogonal_mode_embed and self.mode_embed is not None:
            c_vec = c_vec + self.mode_embed[: feats.shape[0]]

        if return_derivs:
            tx, tx_x, tx_xx, tt, tt_t = self.forward_trunk_with_derivs(x_grid, t_grid)
        else:
            tx = self._trunk_x_batch(x_grid)
            tt = self._trunk_t_batch(t_grid)

        use_o1 = (
            self.decoupled_order1_net
            and self.order1_branch_net is not None
            and chaos_orders is not None
            and feats.shape[0] > 1
        )
        o1_idx = None
        o2_idx = None
        o1_contiguous = False
        if self.decoupled_mean_net and self.mean_branch_net is not None:
            mb = self.mean_branch_net(b_inp)
            if return_derivs:
                mtx, mtx_x, mtx_xx, mtt, mtt_t = self._forward_mean_trunk_with_derivs(x_grid, t_grid)
            else:
                mtx = self._mean_trunk_x_batch(x_grid)
                mtt = self._mean_trunk_t_batch(t_grid)
            u_tilde_0 = torch.einsum("br,xr,tr->bxt", mb, mtx, mtt).unsqueeze(1)
            if use_o1:
                ord_sub = chaos_orders[: feats.shape[0]].to(feats.device).long()
                o1_mask = ord_sub == 1
                o2_mask = ord_sub >= 2
                o1_idx = torch.nonzero(o1_mask, as_tuple=False).squeeze(-1)
                o2_idx = torch.nonzero(o2_mask, as_tuple=False).squeeze(-1)
                o1_b = self.order1_branch_net(b_inp)
                o1_c = self.order1_chaos_head(feats[o1_idx]) if o1_idx.numel() > 0 else None
                if o1_c is not None and self.use_orthogonal_mode_embed and self.order1_mode_embed is not None:
                    o1_c = o1_c + self.order1_mode_embed[o1_idx]
                if return_derivs:
                    o1_tx, o1_tx_x, o1_tx_xx, o1_tt, o1_tt_t = self._forward_order1_trunk_with_derivs(x_grid, t_grid)
                else:
                    o1_tx = self._order1_trunk_x_batch(x_grid)
                    o1_tt = self._order1_trunk_t_batch(t_grid)

                n1, n2 = o1_idx.numel(), o2_idx.numel()
                o1_contiguous = bool(
                    ord_sub[0] == 0
                    and (n1 == 0 or torch.equal(o1_idx, torch.arange(1, 1 + n1, device=o1_idx.device)))
                    and (n2 == 0 or torch.equal(o2_idx, torch.arange(1 + n1, 1 + n1 + n2, device=o2_idx.device)))
                )
                parts = [u_tilde_0]
                if n1 > 0:
                    u_tilde_1 = torch.einsum("br,mr,xr,tr->bmxt", o1_b, o1_c, o1_tx, o1_tt)
                    parts.append(u_tilde_1)
                if n2 > 0:
                    u_tilde_2 = torch.einsum("br,mr,xr,tr->bmxt", b_vec, c_vec[o2_idx], tx, tt)
                    parts.append(u_tilde_2)
                if o1_contiguous:
                    u_tilde = torch.cat(parts, dim=1)
                else:
                    u_tilde = torch.zeros(
                        (u_tilde_0.shape[0], feats.shape[0], u_tilde_0.shape[2], u_tilde_0.shape[3]),
                        device=u_tilde_0.device,
                        dtype=u_tilde_0.dtype,
                    )
                    u_tilde[:, :1] = u_tilde_0
                    if n1 > 0:
                        u_tilde.index_copy_(1, o1_idx, u_tilde_1)
                    if n2 > 0:
                        u_tilde.index_copy_(1, o2_idx, u_tilde_2)
            elif feats.shape[0] > 1:
                u_tilde_hi = torch.einsum("br,mr,xr,tr->bmxt", b_vec, c_vec[1:], tx, tt)
                u_tilde = torch.cat([u_tilde_0, u_tilde_hi], dim=1)
            else:
                u_tilde = u_tilde_0
        else:
            u_tilde = torch.einsum("br,mr,xr,tr->bmxt", b_vec, c_vec, tx, tt)

        t_factor = t_grid.view(1, 1, 1, -1)
        j_act = u_tilde.shape[1]

        if noise_amp is not None and chaos_orders is not None:
            ord_act = chaos_orders[:j_act].to(u_tilde.device).float()
            amp_scale = torch.pow(
                noise_amp.view(-1, 1), ord_act.view(1, -1)
            ).view(-1, j_act, 1, 1)
        else:
            amp_scale = torch.ones(
                (u_tilde.shape[0], j_act, 1, 1),
                device=u_tilde.device,
                dtype=u_tilde.dtype,
            )

        if self.hard_ic_mode0 and self.periodic_x:
            u0_x, u0_dx, u0_dxx = self._eval_periodic_u0(u0_sensors, x_grid)
            u_0 = u0_x.unsqueeze(1).unsqueeze(-1) + t_factor * u_tilde[:, :1]
        else:
            u_0 = u_tilde[:, :1]

        if self.hard_ic_higher_modes and j_act > 1:
            if self.order_matched_t_lift and chaos_orders is not None:
                p_hi = chaos_orders[1:j_act].to(u_tilde.device).float().clamp(min=1.0, max=2.0).view(1, -1, 1, 1)
                t_hi = torch.pow(t_factor, p_hi)
                dt_hi = p_hi * torch.pow(t_factor, p_hi - 1.0)
            else:
                t_hi = t_factor
                dt_hi = torch.ones_like(t_factor)
            u_hi = t_hi * amp_scale[:, 1:] * u_tilde[:, 1:]
        elif j_act > 1:
            u_hi = amp_scale[:, 1:] * u_tilde[:, 1:]
        else:
            u_hi = None

        use_duh = self.use_duhamel_lifting and alpha_tensor is not None and j_act > 1
        if use_duh:
            phi_x, phi_t, phi_x1, phi_x2, phi_t1 = self._compute_duhamel_factors(
                x_grid, t_grid, alpha_tensor[1:j_act], num_modes_kx, num_modes_kt,
                t_max=t_max, return_derivs=return_derivs, diff_coeff=diff_coeff,
            )
            n_x, n_t = x_grid.numel(), t_grid.numel()
            px = phi_x.view(1, -1, n_x, 1)
            pt = phi_t.unsqueeze(2)  # (B or 1, J_hi, 1, N_t)
            u0_d = u_0.detach()
            u_hi = u_hi + amp_scale[:, 1:] * (u0_d * px * pt)

        u = torch.cat([u_0, u_hi], dim=1) if u_hi is not None else u_0
        out: Dict[str, torch.Tensor] = {"u": u}

        if return_derivs:
            if self.decoupled_mean_net and self.mean_branch_net is not None:
                u_t_0_tilde = torch.einsum("br,xr,tr->bxt", mb, mtx, mtt_t).unsqueeze(1)
                u_x_0_tilde = torch.einsum("br,xr,tr->bxt", mb, mtx_x, mtt).unsqueeze(1)
                u_xx_0_tilde = torch.einsum("br,xr,tr->bxt", mb, mtx_xx, mtt).unsqueeze(1)
                if use_o1:
                    n1, n2 = o1_idx.numel(), o2_idx.numel()
                    parts_t, parts_x, parts_xx = [u_t_0_tilde], [u_x_0_tilde], [u_xx_0_tilde]
                    if n1 > 0:
                        ut1 = torch.einsum("br,mr,xr,tr->bmxt", o1_b, o1_c, o1_tx, o1_tt_t)
                        ux1 = torch.einsum("br,mr,xr,tr->bmxt", o1_b, o1_c, o1_tx_x, o1_tt)
                        uxx1 = torch.einsum("br,mr,xr,tr->bmxt", o1_b, o1_c, o1_tx_xx, o1_tt)
                        parts_t.append(ut1)
                        parts_x.append(ux1)
                        parts_xx.append(uxx1)
                    if n2 > 0:
                        ut2 = torch.einsum("br,mr,xr,tr->bmxt", b_vec, c_vec[o2_idx], tx, tt_t)
                        ux2 = torch.einsum("br,mr,xr,tr->bmxt", b_vec, c_vec[o2_idx], tx_x, tt)
                        uxx2 = torch.einsum("br,mr,xr,tr->bmxt", b_vec, c_vec[o2_idx], tx_xx, tt)
                        parts_t.append(ut2)
                        parts_x.append(ux2)
                        parts_xx.append(uxx2)
                    if o1_contiguous:
                        u_t_tilde = torch.cat(parts_t, dim=1)
                        u_x_tilde = torch.cat(parts_x, dim=1)
                        u_xx_tilde = torch.cat(parts_xx, dim=1)
                    else:
                        u_t_tilde = torch.zeros_like(u_tilde)
                        u_x_tilde = torch.zeros_like(u_tilde)
                        u_xx_tilde = torch.zeros_like(u_tilde)
                        u_t_tilde[:, :1], u_x_tilde[:, :1], u_xx_tilde[:, :1] = u_t_0_tilde, u_x_0_tilde, u_xx_0_tilde
                        if n1 > 0:
                            u_t_tilde.index_copy_(1, o1_idx, ut1)
                            u_x_tilde.index_copy_(1, o1_idx, ux1)
                            u_xx_tilde.index_copy_(1, o1_idx, uxx1)
                        if n2 > 0:
                            u_t_tilde.index_copy_(1, o2_idx, ut2)
                            u_x_tilde.index_copy_(1, o2_idx, ux2)
                            u_xx_tilde.index_copy_(1, o2_idx, uxx2)
                elif j_act > 1:
                    u_t_tilde = torch.cat(
                        [u_t_0_tilde, torch.einsum("br,mr,xr,tr->bmxt", b_vec, c_vec[1:], tx, tt_t)], dim=1
                    )
                    u_x_tilde = torch.cat(
                        [u_x_0_tilde, torch.einsum("br,mr,xr,tr->bmxt", b_vec, c_vec[1:], tx_x, tt)], dim=1
                    )
                    u_xx_tilde = torch.cat(
                        [u_xx_0_tilde, torch.einsum("br,mr,xr,tr->bmxt", b_vec, c_vec[1:], tx_xx, tt)], dim=1
                    )
                else:
                    u_t_tilde, u_x_tilde, u_xx_tilde = u_t_0_tilde, u_x_0_tilde, u_xx_0_tilde
            else:
                u_t_tilde = torch.einsum("br,mr,xr,tr->bmxt", b_vec, c_vec, tx, tt_t)
                u_x_tilde = torch.einsum("br,mr,xr,tr->bmxt", b_vec, c_vec, tx_x, tt)
                u_xx_tilde = torch.einsum("br,mr,xr,tr->bmxt", b_vec, c_vec, tx_xx, tt)

            if self.hard_ic_mode0 and self.periodic_x:
                u_t_0 = u_tilde[:, :1] + t_factor * u_t_tilde[:, :1]
                u_x_0 = u0_dx.unsqueeze(1).unsqueeze(-1) + t_factor * u_x_tilde[:, :1]
                u_xx_0 = u0_dxx.unsqueeze(1).unsqueeze(-1) + t_factor * u_xx_tilde[:, :1]
            else:
                u_t_0, u_x_0, u_xx_0 = u_t_tilde[:, :1], u_x_tilde[:, :1], u_xx_tilde[:, :1]

            if j_act > 1:
                hi_s = amp_scale[:, 1:]
                if self.hard_ic_higher_modes:
                    ut_hi = hi_s * (dt_hi * u_tilde[:, 1:] + t_hi * u_t_tilde[:, 1:])
                    ux_hi = hi_s * t_hi * u_x_tilde[:, 1:]
                    uxx_hi = hi_s * t_hi * u_xx_tilde[:, 1:]
                else:
                    ut_hi = hi_s * u_t_tilde[:, 1:]
                    ux_hi = hi_s * u_x_tilde[:, 1:]
                    uxx_hi = hi_s * u_xx_tilde[:, 1:]

                if use_duh:
                    px1 = phi_x1.view(1, -1, n_x, 1)
                    px2 = phi_x2.view(1, -1, n_x, 1)
                    pt1 = phi_t1.unsqueeze(2)  # (B or 1, J_hi, 1, N_t)
                    u0_td, u0_xd, u0_xxd = u_t_0.detach(), u_x_0.detach(), u_xx_0.detach()
                    ut_hi = ut_hi + hi_s * (px * (pt1 * u0_d + pt * u0_td))
                    ux_hi = ux_hi + hi_s * (pt * (px1 * u0_d + px * u0_xd))
                    uxx_hi = uxx_hi + hi_s * (pt * (px2 * u0_d + 2.0 * px1 * u0_xd + px * u0_xxd))

                u_t = torch.cat([u_t_0, ut_hi], dim=1)
                u_x = torch.cat([u_x_0, ux_hi], dim=1)
                u_xx = torch.cat([u_xx_0, uxx_hi], dim=1)
            else:
                u_t, u_x, u_xx = u_t_0, u_x_0, u_xx_0

            out["u_t"] = u_t
            out["u_x"] = u_x
            out["u_xx"] = u_xx

        return out
