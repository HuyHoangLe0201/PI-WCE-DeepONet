"""Generate compact, high-density numbered 5-stage Architecture plate (Fig. 2) at 1:1 width."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import torch
import torch.nn as nn

from experiments.generate_positioning_mechanism_figures import (
    AMBER,
    CELL_EDGE,
    GRID,
    HERO_HALO,
    INK,
    LIGHT_SLATE,
    MID_SLATE,
    NAVY,
    ORANGE,
    SHADOW,
    SLATE,
    SOFT_NAVY,
    SOFT_ORANGE,
    SOFT_ORANGE_PILL,
    SOFT_PILL,
    SOFT_SLATE,
    TEAL,
    _arrow,
    _assert_clean_layout,
    _clean_sub_box,
)
from src.models.pi_wce_deeponet import ModifiedMLP, build_mlp
from src.solvers.advection_diffusion_1d import (
    sample_periodic_initial_conditions,
    solve_exact_wce_advection_diffusion,
)
from src.wce.multi_index import MultiIndexSet

# Explicit Type-42 font & Times New Roman configuration (verified by fig_table_lint.py)
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 7.4,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.68,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
    }
)

SOFT_TEAL = "#EDF9F5"
TEAL_HALO = "#D6F5EC"
ORANGE_HALO = "#FFEDD5"


def _draw_arch_card(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    left_title: str,
    right_formula: str,
    header_bg: str,
    edgecolor: str,
    accent_color: str,
    lw: float = 0.95,
    hdr_h: float = 0.255,
    title_fs: float = 6.1,
    tag_fs: float = 5.45,
) -> tuple[float, float, float, float]:
    """Draw a flush-framed architectural card with shadow, twin header, and tight body bounds."""
    shadow = FancyBboxPatch(
        (x0 + 0.032, y0 - 0.032),
        w,
        h,
        boxstyle="square,pad=0.0",
        facecolor=SHADOW,
        edgecolor="none",
        alpha=0.85,
        zorder=1,
    )
    ax.add_patch(shadow)

    outer = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle="square,pad=0.0",
        facecolor="white",
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(outer)

    hdr = FancyBboxPatch(
        (x0, y0 + h - hdr_h),
        w,
        hdr_h,
        boxstyle="square,pad=0.0",
        facecolor=header_bg,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(hdr)

    accent = Rectangle(
        (x0, y0 + h - hdr_h),
        0.056,
        hdr_h,
        facecolor=accent_color,
        edgecolor="none",
        zorder=3.5,
    )
    ax.add_patch(accent)

    ax.text(
        x0 + 0.095,
        y0 + h - 0.50 * hdr_h,
        left_title,
        ha="left",
        va="center",
        fontsize=title_fs,
        fontweight="bold",
        color=INK,
        zorder=7,
    )
    if right_formula:
        ax.text(
            x0 + w - 0.060,
            y0 + h - 0.50 * hdr_h,
            right_formula,
            ha="right",
            va="center",
            fontsize=tag_fs,
            color=INK,
            zorder=7,
        )

    pad_x = 0.060
    pad_b = 0.052
    pad_t = 0.045
    return (
        x0 + pad_x,
        y0 + pad_b,
        w - 2 * pad_x,
        h - hdr_h - pad_b - pad_t,
    )


def _port(ax: plt.Axes, x: float, y: float, color: str, radius: float = 0.032, zorder: int = 8) -> None:
    ax.add_patch(
        Circle((x, y), radius=radius, facecolor=color, edgecolor="white", linewidth=0.52, zorder=zorder)
    )


def _polyline(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str,
    lw: float = 1.20,
    ls: str = "-",
    zorder: int = 5,
    halo_color: str | None = None,
) -> None:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if halo_color is not None:
        ax.plot(xs, ys, color=halo_color, lw=lw * 3.0, ls="-", solid_capstyle="round", solid_joinstyle="round", zorder=zorder - 0.5)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)


def generate_architecture_figure(out_stem: Path) -> None:
    """Build Figure 2: Tight Rectangular 5-Stage PI-WCE-DeepONet Architecture (6.55 x 3.90 in)."""
    # Exact 1:1 cas-sc \textwidth = 6.55 in; isotropic coordinate aspect (0.655 in/unit)
    fig = plt.figure(figsize=(6.55, 3.90))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 5.95)
    ax.axis("off")

    # Flush rectangular grid bounds: y_bot = 0.16, y_top = 5.24 across BOTH halves
    x1, w1 = 0.10, 1.90         # Col 1: [0.10, 2.00]
    x2, w2 = 2.26, 2.32         # Col 2: [2.26, 4.58] (bus_x=4.78 -> x3=5.06)
    card_h = 1.15
    row_ys = [4.09, 2.78, 1.47, 0.16]  # 4*1.15 + 3*0.16 = 5.08 -> top = 5.24!

    # Subtle group frame around Column 2 (2. Separable Nets)
    grp_x0, grp_y0, grp_w, grp_h = x2 - 0.06, 0.09, w2 + 0.12, 5.33
    ax.add_patch(
        FancyBboxPatch(
            (grp_x0, grp_y0), grp_w, grp_h, boxstyle="square,pad=0.0",
            facecolor=SOFT_PILL, edgecolor=MID_SLATE, linestyle="--", linewidth=0.75, zorder=0.5,
        )
    )
    ax.text(
        grp_x0 + 0.5 * grp_w, grp_y0 + grp_h - 0.015,
        r"2. Separable Nets ($\mathcal{O}(N_x\!+\!N_t)$)",
        ha="center", va="top", fontsize=6.0, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.10", facecolor=SOFT_PILL, edgecolor="none"), zorder=7,
    )

    # ==================== COLUMN 1: NUMBERED OPERATOR INPUTS (FULL-BLEED) ====================
    xg = torch.linspace(0.0, 1.0, 97)
    u0s = sample_periodic_initial_conditions(2, xg, generator=torch.Generator().manual_seed(2026)).numpy()
    x_np = xg.numpy()

    # 1a. IC & Params
    bx, by, bw, bh = _draw_arch_card(
        ax, x1, row_ys[0], w1, card_h,
        "1a. IC & Params", r"$(\mathbf{u}_0,\tilde{\mathbf{\theta}})$",
        SOFT_SLATE, SLATE, SLATE,
    )
    in_1a = ax.inset_axes([bx, by, bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_1a)
    in_1a.axhline(0.0, color=GRID, lw=0.45)
    in_1a.fill_between(x_np, 0.0, u0s[0], color=NAVY, alpha=0.12)
    in_1a.plot(x_np, u0s[0], color=NAVY, lw=1.15)
    in_1a.plot(x_np, u0s[1], color=TEAL, ls="--", lw=0.80)
    s_idx = np.linspace(5, len(x_np) - 6, 7, dtype=int)
    in_1a.vlines(x_np[s_idx], 0.0, u0s[0, s_idx], color=NAVY, lw=0.45, alpha=0.55)
    in_1a.scatter(x_np[s_idx], u0s[0, s_idx], s=6.5, color=NAVY, edgecolors="white", lw=0.25, zorder=4)
    in_1a.set_xlim(0.0, 1.0)
    in_1a.set_ylim(-0.20, 2.40)
    in_1a.text(0.04, 2.22, r"$u_0,\{x_s\}$", fontsize=4.9, va="top", color=INK)
    in_1a.text(0.96, 2.22, r"$\tilde{\mathbf{\theta}}\!=\!(\tilde{\nu},\tilde{\sigma})$", fontsize=4.75, ha="right", va="top", color=INK,
               bbox=dict(boxstyle="square,pad=0.05", facecolor=SOFT_NAVY, edgecolor=NAVY, lw=0.45))

    # 1b. Spatial Grid
    bx, by, bw, bh = _draw_arch_card(
        ax, x1, row_ys[1], w1, card_h,
        "1b. Spatial", r"$\mathbf{\zeta}_{F_x}^{(x)}(x)$",
        SOFT_SLATE, SLATE, SLATE,
    )
    in_1b = ax.inset_axes([bx, by, bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_1b)
    in_1b.axhline(0.0, color=GRID, lw=0.45)
    in_1b.axvline(0.04, color=GRID, ls=":", lw=0.60)
    in_1b.axvline(0.96, color=GRID, ls=":", lw=0.60)
    x_per = np.linspace(0.04, 0.96, 97)
    u_per = np.linspace(0.0, 1.0, 97)
    in_1b.plot(x_per, np.sin(2.0 * math.pi * u_per) + 0.25 * np.cos(2.0 * math.pi * u_per), color=NAVY, lw=1.10, zorder=3)
    in_1b.plot(x_per, 0.65 * np.cos(4.0 * math.pi * u_per), color=TEAL, ls="--", lw=0.85, zorder=3)
    in_1b.plot(x_per, 0.38 * np.sin(6.0 * math.pi * u_per), color=ORANGE, ls=":", lw=0.80, zorder=3)
    in_1b.scatter([0.04, 0.96], [0.25, 0.25], s=8.5, color=NAVY, edgecolors="white", lw=0.3, zorder=5)
    in_1b.set_xlim(0.0, 1.0)
    in_1b.set_ylim(-1.32, 1.54)
    in_1b.text(0.07, -1.24, r"$0$", fontsize=4.7, ha="left", va="bottom", color=INK)
    in_1b.text(0.93, -1.24, r"$L$", fontsize=4.7, ha="right", va="bottom", color=INK)
    in_1b.text(0.50, 1.46, r"$\cos,\sin(2\pi kx/L)$", fontsize=4.75, ha="center", va="top", color=INK)

    # 1c. Temporal Grid
    bx, by, bw, bh = _draw_arch_card(
        ax, x1, row_ys[2], w1, card_h,
        "1c. Temporal", r"$\mathbf{\zeta}_{F_t}^{(t)}(t)$",
        SOFT_SLATE, SLATE, SLATE,
    )
    in_1c = ax.inset_axes([bx, by, bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_1c)
    in_1c.axvspan(0.0, 0.16, color=HERO_HALO, alpha=0.85, zorder=1)
    in_1c.plot(x_np, x_np, color=NAVY, lw=1.10, zorder=3)
    in_1c.plot(x_np, 0.50 - 0.45 * np.cos(math.pi * x_np), color=TEAL, ls="--", lw=0.85, zorder=3)
    in_1c.plot(x_np, 0.54 + 0.34 * np.sin(math.pi * x_np), color=SLATE, ls=":", lw=0.75, zorder=3)
    t_ticks = np.concatenate([np.linspace(0.02, 0.14, 4), np.linspace(0.22, 0.95, 7)])
    in_1c.vlines(t_ticks, -0.10, 0.08, color=ORANGE, lw=0.85, zorder=4)
    in_1c.set_xlim(0.0, 1.0)
    in_1c.set_ylim(-0.14, 1.18)
    in_1c.text(0.04, 1.10, r"$[0,0.1]$", fontsize=4.75, va="top", color=INK)
    in_1c.text(0.96, 0.12, r"stratified $\{t_k\}$", fontsize=4.75, ha="right", va="bottom", color=INK)

    # 1d. Chaos Index Lattice
    bx, by, bw, bh = _draw_arch_card(
        ax, x1, row_ys[3], w1, card_h,
        "1d. Chaos Index", r"$\mathbf{\alpha}\in\mathcal{J}_{M,P}$",
        SOFT_SLATE, SLATE, SLATE,
    )
    in_1d = ax.inset_axes([bx, by, bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_1d)
    idx_set = MultiIndexSet(4, 2)
    alpha_mat = idx_set.alpha_tensor.numpy()  # (15, 4)
    orders = alpha_mat.sum(axis=1)
    grid_rgb = np.ones((len(alpha_mat), 5, 3))
    cmap_shell = {0: mpl.colors.to_rgb(NAVY), 1: mpl.colors.to_rgb(TEAL), 2: mpl.colors.to_rgb(ORANGE)}
    for r_i in range(len(alpha_mat)):
        col_rgb = cmap_shell[int(orders[r_i])]
        grid_rgb[r_i, 0] = col_rgb
        for c_i in range(4):
            val = alpha_mat[r_i, c_i]
            if val == 0:
                grid_rgb[r_i, c_i + 1] = (0.96, 0.97, 0.98)
            elif val == 1:
                grid_rgb[r_i, c_i + 1] = tuple(0.35 + 0.65 * v for v in col_rgb)
            else:
                grid_rgb[r_i, c_i + 1] = col_rgb
    in_1d.imshow(grid_rgb, aspect="auto", interpolation="nearest")
    in_1d.axvline(0.5, color=INK, lw=0.55)
    in_1d.axhline(0.5, color=INK, lw=0.55)
    in_1d.axhline(4.5, color=INK, lw=0.55)
    in_1d.text(4.30, 2.3, r"$p\!=\!1$", fontsize=4.65, fontweight="bold", ha="right", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.84))
    in_1d.text(4.30, 9.5, r"$p\!=\!2$", fontsize=4.65, fontweight="bold", ha="right", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.84))
    in_1d.text(1.65, 13.5, r"$\mathbf{\phi}(\mathbf{\alpha})$", fontsize=4.75, fontweight="bold", ha="center", va="bottom", color=INK,
               bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor=SLATE, lw=0.45, alpha=0.92))

    # ==================== COLUMN 2: SEPARABLE MODIFIED-MLP ENCODERS (FULL-BLEED) ====================
    # 2a. Gated Branch Net
    bx, by, bw, bh = _draw_arch_card(
        ax, x2, row_ys[0], w2, card_h,
        "2a. Branch", r"$\mathbf{b}\in\mathbb{R}^{B\times r}$",
        SOFT_NAVY, NAVY, NAVY,
    )
    in_2a = ax.inset_axes([bx, by, bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_2a)
    torch.manual_seed(7)
    mod_branch = ModifiedMLP(in_dim=66, hidden_dims=[64, 64], out_dim=12, activation="tanh")
    branch_in = torch.cat([torch.tensor(u0s[0, :64], dtype=torch.float32), torch.tensor([-0.3, 0.4])]).unsqueeze(0)
    with torch.no_grad():
        raw_b = torch.abs(mod_branch(branch_in)[0]).numpy()
    raw_b = 0.25 + 0.60 * (raw_b / (np.max(raw_b) + 1e-8))
    q_x = np.arange(12)
    in_2a.axvspan(-0.7, 3.5, color=SOFT_NAVY, alpha=0.75, zorder=1)
    in_2a.axvspan(3.5, 7.5, color=SOFT_TEAL, alpha=0.75, zorder=1)
    in_2a.axvspan(7.5, 11.7, color=SOFT_ORANGE_PILL, alpha=0.75, zorder=1)
    in_2a.bar(q_x[:4], raw_b[:4], width=0.66, color=NAVY, edgecolor=INK, lw=0.35, zorder=3)
    in_2a.bar(q_x[4:8], raw_b[4:8], width=0.66, color=TEAL, edgecolor=INK, lw=0.35, zorder=3)
    in_2a.bar(q_x[8:], raw_b[8:], width=0.66, color=ORANGE, edgecolor=INK, lw=0.35, zorder=3)
    in_2a.axvline(3.5, color=GRID, ls=":", lw=0.6, zorder=2)
    in_2a.axvline(7.5, color=GRID, ls=":", lw=0.6, zorder=2)
    in_2a.set_xlim(-0.7, 11.7)
    in_2a.set_ylim(0.0, 1.18)
    in_2a.text(1.4, 1.09, r"$r_0$", fontsize=5.1, ha="center", va="top", fontweight="bold", color=INK)
    in_2a.text(5.5, 1.09, r"$r_1$", fontsize=5.1, ha="center", va="top", fontweight="bold", color=INK)
    in_2a.text(9.6, 1.09, r"$r$", fontsize=5.1, ha="center", va="top", fontweight="bold", color=INK)
    in_2a.text(11.3, 0.90, r"$(u,v)\!\odot$", fontsize=4.65, ha="right", va="top", color=INK,
               bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor=NAVY, lw=0.40, alpha=0.90))

    # 2b. 1D Spatial Trunk + jvp
    bx, by, bw, bh = _draw_arch_card(
        ax, x2, row_ys[1], w2, card_h,
        "2b. x-Trunk", r"$\mathtt{jvp}\!\rightarrow\!\mathbb{R}^{N_x\times r}$",
        SOFT_NAVY, NAVY, NAVY,
    )
    in_2b = ax.inset_axes([bx, by, bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_2b)
    x_torch = torch.linspace(0.0, 1.0, 100)
    def _spatial_neuron(xv: torch.Tensor) -> torch.Tensor:
        a = 2.0 * math.pi * xv
        return torch.tanh(0.85 * torch.sin(a) + 0.35 * torch.cos(2.0 * a))
    def _spatial_d1(xv: torch.Tensor) -> torch.Tensor:
        _, dy = torch.autograd.functional.jvp(_spatial_neuron, (xv,), (torch.ones_like(xv),), create_graph=True)
        return dy
    tau_x = _spatial_neuron(x_torch).detach().numpy()
    dtau_x = _spatial_d1(x_torch).detach().numpy()
    _, d2tau_x_t = torch.autograd.functional.jvp(_spatial_d1, (x_torch,), (torch.ones_like(x_torch),))
    d2tau_x = d2tau_x_t.detach().numpy()
    x_jvp = x_torch.numpy()
    in_2b.axhline(0.0, color=GRID, lw=0.45)
    in_2b.plot(x_jvp, tau_x / (np.max(np.abs(tau_x)) + 1e-8), color=NAVY, lw=1.15)
    in_2b.plot(x_jvp, 0.85 * dtau_x / (np.max(np.abs(dtau_x)) + 1e-8), color=TEAL, ls="--", lw=0.90)
    in_2b.plot(x_jvp, 0.72 * d2tau_x / (np.max(np.abs(d2tau_x)) + 1e-8), color=ORANGE, ls="-.", lw=0.80)
    in_2b.set_xlim(0.0, 1.0)
    in_2b.set_ylim(-1.18, 1.32)
    in_2b.text(0.04, 1.22, r"$\mathbf{1}_{N_x}\!\rightarrow\!\tau,\partial_x,\partial_{xx}$", fontsize=4.85, va="top", color=INK)

    # 2c. 1D Temporal Trunk + jvp
    bx, by, bw, bh = _draw_arch_card(
        ax, x2, row_ys[2], w2, card_h,
        "2c. t-Trunk", r"$\mathtt{jvp}\!\rightarrow\!\mathbb{R}^{N_t\times r}$",
        SOFT_NAVY, NAVY, NAVY,
    )
    in_2c = ax.inset_axes([bx, by, bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_2c)
    t_torch = torch.linspace(0.0, 1.0, 90)
    def _time_neuron(tv: torch.Tensor) -> torch.Tensor:
        return torch.tanh(1.8 * tv - 0.55 * torch.sin(math.pi * tv))
    tau_t_tr, dtau_t_tr = torch.autograd.functional.jvp(_time_neuron, (t_torch,), (torch.ones_like(t_torch),))
    t_jvp = t_torch.numpy()
    tau_t = tau_t_tr.detach().numpy()
    dtau_t = dtau_t_tr.detach().numpy()
    in_2c.axhline(0.0, color=GRID, lw=0.45)
    in_2c.plot(t_jvp, tau_t / (np.max(np.abs(tau_t)) + 1e-8), color=NAVY, lw=1.15)
    in_2c.plot(t_jvp, 0.80 * dtau_t / (np.max(np.abs(dtau_t)) + 1e-8), color=TEAL, ls="--", lw=0.92)
    in_2c.set_xlim(0.0, 1.0)
    in_2c.set_ylim(-0.22, 1.28)
    in_2c.text(0.04, 1.18, r"$\mathbf{1}_{N_t}\!\rightarrow\!\tau^{(t)},\partial_t\tau^{(t)}$", fontsize=4.85, va="top", color=INK)

    # 2d. Hybrid Stiefel Head [Gram matrix | Stiefel orthogonal vs. MLP collinear vectors]
    bx, by, bw, bh = _draw_arch_card(
        ax, x2, row_ys[3], w2, card_h,
        "2d. Stiefel", r"$\mathbf{c}_{\mathrm{MLP}}\!+\!\mathbf{E}_{\mathbf{\alpha}}^{\mathrm{orth}}$",
        SOFT_TEAL, TEAL, TEAL,
    )
    in_2d_g = ax.inset_axes([bx, by, 0.53 * bw, bh], transform=ax.transData, zorder=4)
    in_2d_v = ax.inset_axes([bx + 0.56 * bw, by, 0.44 * bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_2d_g)
    _clean_sub_box(in_2d_v)

    torch.manual_seed(11)
    phi_feat = torch.cat(
        [
            idx_set.alpha_tensor.float() / 2.0,
            idx_set.alpha_tensor.sum(dim=1, keepdim=True).float() / 2.0,
            (idx_set.alpha_tensor.float() ** 2).sum(dim=1, keepdim=True) / 4.0,
        ],
        dim=1,
    )
    c_mlp = build_mlp(6, [48], 48, activation="tanh")
    e_orth = torch.empty((15, 48))
    nn.init.orthogonal_(e_orth, gain=2.2)
    with torch.no_grad():
        c_vec = 0.35 * c_mlp(phi_feat) + e_orth
        c_norm = c_vec / (c_vec.norm(dim=1, keepdim=True) + 1e-12)
        gram = (c_norm @ c_norm.t()).abs().numpy()
    in_2d_g.imshow(gram, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    in_2d_g.text(14.0, 1.3, r"$|\cos|\!\approx\! \mathbf{I}_J$", fontsize=4.65, ha="right", va="top", color=INK,
                 bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.84))

    in_2d_v.set_facecolor(SOFT_PILL)
    in_2d_v.set_xlim(-0.15, 1.15)
    in_2d_v.set_ylim(-0.15, 1.18)
    in_2d_v.add_patch(Arc((0.0, 0.0), 1.8, 1.8, theta1=0, theta2=90, color=GRID, lw=0.65, ls=":", zorder=1))
    # Orthogonal Stiefel pair (90 deg TEAL) vs Collinear MLP pair (ORANGE dashed)
    for (vx, vy), col_v, ls_v in [
        ((0.86, 0.08), TEAL, "-"),
        ((0.08, 0.86), TEAL, "-"),
        ((0.68, 0.56), ORANGE, "--"),
        ((0.56, 0.68), ORANGE, "--"),
    ]:
        in_2d_v.annotate("", xy=(vx, vy), xytext=(0.0, 0.0),
                         arrowprops=dict(arrowstyle="-|>", color=col_v, lw=0.95, ls=ls_v, shrinkA=0, shrinkB=0), zorder=4)
    in_2d_v.plot([0.16, 0.16, 0.02], [0.02, 0.16, 0.16], color=TEAL, lw=0.65, zorder=3)
    in_2d_v.text(0.50, 1.12, r"$\mathbf{E}^{\mathrm{orth}}\!\perp$", fontsize=4.65, fontweight="bold", ha="center", va="top", color=INK)

    # ==================== RIGHT HALF TOP ROW: STAGE 3 -> STAGE 4 ====================
    y_top_r, h_top_r = 2.84, 2.40  # [2.84, 5.24] -> top matches Col 1 & Col 2 exact!
    x3, w3 = 5.06, 2.28            # Stage 3: [5.06, 7.34]
    x4, w4 = 7.64, 2.26            # Stage 4: [7.64, 9.90]

    # Stage 3: 3-Tier Contraction (Hero Frame)
    bx_3, by_3, bw_3, bh_3 = _draw_arch_card(
        ax, x3, y_top_r, w3, h_top_r,
        "3. 3-Tier Contraction", r"Eq. (14)",
        SOFT_NAVY, NAVY, NAVY, lw=1.25,
    )
    in_3_tr = ax.inset_axes([bx_3, by_3, 0.51 * bw_3, bh_3], transform=ax.transData, zorder=4)
    in_3_tr.set_xlim(0.0, 1.0)
    in_3_tr.set_ylim(0.0, 1.0)
    in_3_tr.axis("off")

    tier_tracks = [
        (0.815, NAVY, HERO_HALO, [r"$\mathbf{b}_0$", r"$\mathbf{\tau}_0$"]),
        (0.570, TEAL, SOFT_TEAL, [r"$\mathbf{b}_1$", r"$\mathbf{c}_1$", r"$\mathbf{\tau}_1$"]),
        (0.285, ORANGE, SOFT_ORANGE_PILL, [r"$\mathbf{b}$", r"$\mathbf{c}$", r"$\mathbf{\tau}$"]),
    ]
    tier_ys_abs: list[float] = []
    for ry, col_t, fill_t, factors in tier_tracks:
        tier_ys_abs.append(by_3 + ry * bh_3)
        in_3_tr.add_patch(FancyBboxPatch((0.01, ry - 0.10), 0.97, 0.20, boxstyle="square,pad=0.0",
                                         facecolor=fill_t, edgecolor=col_t, lw=0.55, alpha=0.55, zorder=1))
        xs_fac = [0.28, 0.72] if len(factors) == 2 else [0.18, 0.50, 0.82]
        for fi, (fx, flbl) in enumerate(zip(xs_fac, factors)):
            in_3_tr.text(fx, ry, flbl, fontsize=4.65, ha="center", va="center", color=INK,
                         bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor=col_t, lw=0.58), zorder=4)
            if fi < len(factors) - 1:
                xm_op = 0.5 * (xs_fac[fi] + xs_fac[fi + 1])
                in_3_tr.text(xm_op, ry, r"$\otimes$", fontsize=4.8, ha="center", va="center", color=INK, zorder=4)
    in_3_tr.text(0.49, 0.08, r"$\tilde{\mathbf{U}},\,\partial_t,\,\partial_x,\,\partial_{xx}$",
                 fontsize=4.75, ha="center", va="center", color=INK,
                 bbox=dict(boxstyle="square,pad=0.06", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.50), zorder=4)

    in_3_vol = ax.inset_axes([bx_3 + 0.54 * bw_3, by_3, 0.46 * bw_3, bh_3], transform=ax.transData, zorder=4)
    in_3_vol.set_xlim(0.0, 1.0)
    in_3_vol.set_ylim(0.0, 1.0)
    _clean_sub_box(in_3_vol)
    in_3_vol.set_facecolor(SOFT_PILL)
    slabs = [
        (0.75, 0.13, NAVY, HERO_HALO, r"$p=0$", r"$r_0$", []),
        (0.48, 0.18, TEAL, SOFT_TEAL, r"$p=1$", r"$r_1$", [0.22]),
        (0.15, 0.25, ORANGE, SOFT_ORANGE_PILL, r"$p\geq 2$", r"$r$", [0.22, 0.78]),
    ]
    for sy0, sh, ec_s, fc_s, plbl, rlbl, div_fracs in slabs:
        poly = Polygon(
            [(0.10, sy0 + sh), (0.22, sy0 + sh + 0.050), (0.90, sy0 + sh + 0.050), (0.78, sy0 + sh)],
            facecolor=fc_s, edgecolor=ec_s, lw=0.60, zorder=2,
        )
        in_3_vol.add_patch(poly)
        side = Polygon(
            [(0.78, sy0), (0.90, sy0 + 0.050), (0.90, sy0 + sh + 0.050), (0.78, sy0 + sh)],
            facecolor=fc_s, edgecolor=ec_s, lw=0.60, zorder=2,
        )
        in_3_vol.add_patch(side)
        front = Rectangle((0.10, sy0), 0.68, sh, facecolor="white", edgecolor=ec_s, lw=0.95, zorder=3)
        in_3_vol.add_patch(front)
        for df in div_fracs:
            y_sub = sy0 + sh * df
            in_3_vol.plot([0.20, 0.78], [y_sub, y_sub], color=ec_s, lw=0.45, alpha=0.45, zorder=3.2)
            in_3_vol.plot([0.78, 0.90], [y_sub, y_sub + 0.050], color=ec_s, lw=0.45, alpha=0.45, zorder=2.5)
        in_3_vol.add_patch(Rectangle((0.10, sy0), 0.10, sh, facecolor=ec_s, edgecolor="none", alpha=0.85, zorder=3.5))
        in_3_vol.text(0.49, sy0 + 0.50 * sh, f"{plbl} ({rlbl})", fontsize=4.65, fontweight="bold", ha="center", va="center", color=INK, zorder=4)
    in_3_vol.text(0.50, 0.055, r"$\mathbb{R}^{B\times J\times N_x\times N_t}$", fontsize=4.55, ha="center", va="center", color=INK, zorder=5)

    # Stage 4: Spectral Lifting (top compact formula banner + full-width exact WCE mode fan)
    bx_4, by_4, bw_4, bh_4 = _draw_arch_card(
        ax, x4, y_top_r, w4, h_top_r,
        "4. Spectral Lifting", "Eq. (15)",
        SOFT_TEAL, TEAL, TEAL, lw=1.10,
    )
    ax.text(
        bx_4 + 0.50 * bw_4, by_4 + 0.87 * bh_4,
        r"$\hat{u}_{\mathbf{0}} = \mathcal{I}_{N_s}[u_0] + t\tilde{u}_{\mathbf{0}},\quad \hat{u}_{\mathbf{\alpha}} = t\sigma^{|\mathbf{\alpha}|}\tilde{u}_{\mathbf{\alpha}}$",
        fontsize=4.85, ha="center", va="center", color=INK,
        bbox=dict(boxstyle="square,pad=0.12", facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.58), zorder=7,
    )
    in_4 = ax.inset_axes([bx_4, by_4, bw_4, 0.72 * bh_4], transform=ax.transData, zorder=4)
    _clean_sub_box(in_4)

    x_ad = torch.linspace(0.0, 1.0, 64, dtype=torch.float64)[:-1]
    t_ad = torch.linspace(0.0, 1.0, 41, dtype=torch.float64)
    u0_ad = (0.98 + 0.36 * torch.cos(2.0 * math.pi * x_ad) + 0.14 * torch.sin(4.0 * math.pi * x_ad)).unsqueeze(0)
    idx_ad = MultiIndexSet(3, 2)
    with torch.no_grad():
        u_modes = solve_exact_wce_advection_diffusion(
            u0_ad, t_ad,
            v=torch.tensor([0.45], dtype=torch.float64),
            nu=torch.tensor([0.015], dtype=torch.float64),
            sigma=torch.tensor([0.32], dtype=torch.float64),
            index_set=idx_ad,
        )[0].numpy()
    t_np = t_ad.numpy()
    ix0 = 8
    in_4.axhline(0.0, color=GRID, lw=0.45)
    in_4.plot(t_np, 0.26 * np.exp(-1.5 * t_np) + 0.42 * u_modes[1, ix0], color=ORANGE, ls=":", lw=0.80, alpha=0.70, zorder=2)
    in_4.plot([0.0], [0.26], marker="x", ms=4.2, mew=1.0, color=ORANGE, zorder=5)
    in_4.plot(t_np, u_modes[0, ix0], color=NAVY, lw=1.25, zorder=3)
    in_4.plot(t_np, 1.40 * u_modes[1, ix0], color=TEAL, ls="--", lw=1.00, zorder=3)
    in_4.plot(t_np, 2.80 * u_modes[4, ix0], color=ORANGE, ls="-.", lw=0.90, zorder=3)
    in_4.scatter([0.0], [u_modes[0, ix0, 0]], s=11.0, color=NAVY, edgecolors="white", lw=0.35, zorder=5)
    in_4.scatter([0.0], [0.0], s=14.0, color=TEAL, edgecolors=INK, lw=0.45, zorder=6)
    in_4.set_xlim(-0.07, 1.04)
    in_4.set_ylim(-0.14, 1.54)
    in_4.annotate(
        r"$t=0$ pinch",
        xy=(0.01, 0.02),
        xytext=(0.18, 0.60),
        fontsize=4.75,
        color=INK,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.70, shrinkA=1, shrinkB=2),
        zorder=6,
    )
    in_4.text(0.95, 1.38, r"$\mathrm{Var}(0)\!\equiv\!0$", fontsize=4.75, fontweight="bold", ha="right", va="top", color=INK)
    in_4.text(0.95, 0.56, r"$p\geq 1$", fontsize=4.75, ha="right", color=INK)

    # ==================== WIRES & BUSES IN COMPACT PIPELINE ====================
    # Col 1 -> Col 2 straight arrows
    for ry in row_ys:
        ym = ry + 0.50 * card_h
        _port(ax, x1 + w1, ym, SLATE)
        _arrow(ax, (x1 + w1 + 0.025, ym), (x2 - 0.015, ym), color=SLATE, lw=1.05, scale=8.0, zorder=6)

    # Collector Bus (x = 4.78) -> 3 aligned Tier entry arrows into Stage 3
    bus_x = 4.78
    y_top_stub = row_ys[0] + 0.50 * card_h
    y_bot_stub = row_ys[3] + 0.50 * card_h
    stub_cols = [NAVY, NAVY, NAVY, TEAL]
    _polyline(ax, [(bus_x, y_bot_stub), (bus_x, y_top_stub)], color=NAVY, lw=1.30, zorder=5, halo_color=HERO_HALO)
    for ry, scol in zip(row_ys, stub_cols):
        ym = ry + 0.50 * card_h
        _port(ax, x2 + w2, ym, scol)
        _polyline(ax, [(x2 + w2 + 0.025, ym), (bus_x, ym)], color=scol, lw=1.00, zorder=5.2)
        ax.add_patch(Circle((bus_x, ym), radius=0.022, facecolor=scol, edgecolor="white", lw=0.32, zorder=7.5))

    for y_tier, col_tier in zip(tier_ys_abs, (NAVY, TEAL, ORANGE)):
        ax.add_patch(Circle((bus_x, y_tier), radius=0.022, facecolor=col_tier, edgecolor="white", lw=0.32, zorder=7.5))
        _arrow(ax, (bus_x + 0.018, y_tier), (x3 - 0.015, y_tier), color=col_tier, lw=1.10, scale=7.4, zorder=6)

    # Stage 3 -> Stage 4 direct horizontal hero arrow
    y_3to4 = y_top_r + 0.45 * h_top_r
    _port(ax, x3 + w3, y_3to4, NAVY)
    _arrow(ax, (x3 + w3 + 0.025, y_3to4), (x4 - 0.015, y_3to4), color=NAVY, lw=1.40, scale=9.0, zorder=6)

    # Compact Overhead Skip-Lift: 1a top -> y=5.68 -> top port of Stage 4 (no wrap-around!)
    x_1a_top = x1 + 0.50 * w1
    x_4_top = x4 + 0.50 * w4
    y_top_line = y_top_r + h_top_r  # 5.24
    y_skip = 5.68
    _port(ax, x_1a_top, y_top_line, TEAL)
    _port(ax, x_4_top, y_top_line, TEAL)
    _polyline(
        ax,
        [(x_1a_top, y_top_line + 0.025), (x_1a_top, y_skip), (x_4_top, y_skip)],
        color=TEAL, lw=1.15, ls="--", zorder=5, halo_color=TEAL_HALO,
    )
    _arrow(ax, (x_4_top, y_skip), (x_4_top, y_top_line + 0.025), color=TEAL, lw=1.15, ls="-", scale=8.8, zorder=6)
    ax.text(
        5.55,
        y_skip,
        r"FFT Skip-Lift: $\mathcal{I}_{N_s}[u_0](x)$ & $t\,\sigma^{|\mathbf{\alpha}|}$",
        ha="center",
        va="center",
        fontsize=5.9,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="square,pad=0.16", facecolor="white", edgecolor=TEAL, linewidth=0.80),
        zorder=8,
    )

    # ==================== RIGHT HALF BOTTOM ROW: STAGE 5a & 5b (FLUSH BOTTOM y=0.16) ====================
    yb_r, hb_r = 0.16, 2.16       # [0.16, 2.32] -> 0.52 gap to y_top_r = 2.84
    x5a, w5a = 5.06, 2.32         # [5.06, 7.38]
    x5b, w5b = 7.56, 2.34         # [7.56, 9.90]

    # 5a. Physics Loss (0 MC): Twin full-bleed plots
    bx, by, bw, bh = _draw_arch_card(
        ax, x5a, yb_r, w5a, hb_r,
        "5a. Physics Loss (0 MC)", r"$\widetilde{\mathcal{R}}_{\mathbf{\gamma}}\!=\!\mathcal{O}(1)$",
        SOFT_ORANGE_PILL, ORANGE, ORANGE, lw=1.05,
    )
    in_5a_s = ax.inset_axes([bx, by, 0.46 * bw, bh], transform=ax.transData, zorder=4)
    in_5a_w = ax.inset_axes([bx + 0.49 * bw, by, 0.51 * bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_5a_s)
    _clean_sub_box(in_5a_w)

    in_5a_s.set_facecolor(SOFT_PILL)
    p_idx = np.array([0.0, 1.0, 2.0])
    in_5a_s.axhline(0.0, color=GRID, lw=0.55, zorder=2)
    in_5a_s.bar(p_idx - 0.16, [0.74, 0.40, 0.12], width=0.28, color=SOFT_ORANGE, edgecolor=ORANGE, lw=0.60, zorder=3)
    in_5a_s.bar(p_idx + 0.16, [0.74, 0.74, 0.74], width=0.28, color=TEAL, edgecolor=INK, lw=0.45, zorder=3)
    in_5a_s.set_xlim(-0.55, 2.55)
    in_5a_s.set_ylim(-0.20, 1.06)
    for pv in (0, 1, 2):
        in_5a_s.text(pv, -0.04, f"$p\\!=\\!{pv}$", fontsize=4.3, ha="center", va="top", fontweight="bold", color=INK)
    in_5a_s.text(0.50, 0.96, r"$\mathcal{O}(1)$ Scale", transform=in_5a_s.transAxes, fontsize=4.6, fontweight="bold", ha="center", va="top", color=INK)

    tc = np.linspace(0.0, 1.0, 60)
    w_stages = [
        (np.exp(-4.2 * tc), ORANGE, "-", 1.15),
        (np.exp(-2.2 * tc), AMBER, "--", 0.95),
        (np.exp(-0.9 * tc), TEAL, "-.", 0.90),
        (np.ones_like(tc), NAVY, ":", 1.05),
    ]
    for raw_w, col_w, ls_w, lw_w in w_stages:
        wk = raw_w / np.mean(raw_w)
        if col_w == ORANGE:
            in_5a_w.fill_between(tc, 0.0, wk, color=ORANGE, alpha=0.10, zorder=1)
        in_5a_w.plot(tc, wk, color=col_w, ls=ls_w, lw=lw_w, zorder=3)
    in_5a_w.set_xlim(0.0, 1.0)
    in_5a_w.set_ylim(0.0, 4.90)
    in_5a_w.annotate("", xy=(0.86, 2.35), xytext=(0.34, 2.35),
                     arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.70, shrinkA=0, shrinkB=0))
    in_5a_w.text(0.60, 2.52, r"$t\!:\!0\!\rightarrow\!T$", fontsize=4.45, ha="center", va="bottom", fontweight="bold", color=INK)
    in_5a_w.text(0.50, 4.70, r"Causal $w_k$, $\mathcal{P}_{\mathrm{sg}}$", fontsize=4.55, fontweight="bold", ha="center", va="top", color=INK)
    in_5a_w.text(0.95, 1.15, r"$\bar{w}\!=\!1$", fontsize=4.5, ha="right", va="bottom", color=INK)

    # 5b. 1-Pass Exact UQ (Hero Frame): Twin full-bleed plots
    bx, by, bw, bh = _draw_arch_card(
        ax, x5b, yb_r, w5b, hb_r,
        r"5b. 1-Pass UQ", "Eqs. (10)–(12)",
        SOFT_NAVY, NAVY, NAVY, lw=1.30,
    )
    in_5b_m = ax.inset_axes([bx, by, 0.60 * bw, bh], transform=ax.transData, zorder=4)
    in_5b_c = ax.inset_axes([bx + 0.63 * bw, by, 0.37 * bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_5b_m)
    _clean_sub_box(in_5b_c)

    u_t_snap = u_modes[:, :, 22]
    x_grid_ad = x_ad.numpy()
    xm_br = 0.72 * (x_grid_ad / x_grid_ad[-1])
    mean_end = u_t_snap[0]
    sd_end = np.sqrt(np.sum(u_t_snap[1:] ** 2, axis=0))
    in_5b_m.fill_between(xm_br, mean_end - 2.0 * sd_end, mean_end + 2.0 * sd_end, color=NAVY, alpha=0.13, zorder=2)
    in_5b_m.fill_between(xm_br, mean_end - sd_end, mean_end + sd_end, color=NAVY, alpha=0.26, zorder=3)
    in_5b_m.plot(xm_br, mean_end + 2.0 * sd_end, color=NAVY, lw=0.45, alpha=0.60, zorder=3.5)
    in_5b_m.plot(xm_br, mean_end - 2.0 * sd_end, color=NAVY, lw=0.45, alpha=0.60, zorder=3.5)
    in_5b_m.plot(xm_br, mean_end, color=NAVY, lw=1.35, zorder=4)

    in_5b_m.axvline(0.74, color=SLATE, ls=":", lw=0.65, zorder=2)
    mu_p = float(mean_end[-1])
    sd_p = max(float(sd_end[-1]), 0.16)
    s2_p = math.log(1.0 + (sd_p / mu_p) ** 2)
    mu_ln_p = math.log(mu_p) - 0.5 * s2_p
    u_supp_p = np.linspace(max(0.05, mu_p - 2.4 * sd_p), mu_p + 2.6 * sd_p, 100)
    pdf_ln_p = np.exp(-0.5 * (np.log(u_supp_p) - mu_ln_p) ** 2 / s2_p) / (u_supp_p * math.sqrt(2.0 * math.pi * s2_p))
    pdf_x = 0.76 + 0.20 * (pdf_ln_p / (np.max(pdf_ln_p) + 1e-12))
    in_5b_m.fill_betweenx(u_supp_p, 0.76, pdf_x, color=NAVY, alpha=0.22, zorder=3)
    in_5b_m.plot(pdf_x, u_supp_p, color=NAVY, lw=0.90, zorder=4)
    in_5b_m.plot([0.76, 0.96], [mu_p, mu_p], color=NAVY, lw=0.65, zorder=4)
    in_5b_m.scatter([0.72], [mu_p], s=8.0, color=NAVY, zorder=5)

    ymin_br = float(np.min(mean_end - 2.3 * sd_end))
    ymax_br = float(np.max(mean_end + 2.3 * sd_end))
    span_br = ymax_br - ymin_br
    in_5b_m.set_xlim(0.0, 1.0)
    in_5b_m.set_ylim(ymin_br - 0.12 * span_br, ymax_br + 0.36 * span_br)
    in_5b_m.text(0.04, ymax_br + 0.29 * span_br, r"$\mathbb{E}[\hat{u}]\!\pm\!2\mathrm{SD}$", fontsize=4.65, fontweight="bold", va="top", ha="left", color=INK, zorder=5)
    in_5b_m.text(0.86, ymax_br + 0.29 * span_br, r"$p(u)$", fontsize=4.65, fontweight="bold", va="top", ha="center", color=INK, zorder=5)

    in_5b_c.set_facecolor(SOFT_PILL)
    sub_x = np.linspace(0.0, 1.0, 32, endpoint=False)
    basis_modes = np.stack(
        [
            0.70 * u_t_snap[1, ::2] / (np.max(np.abs(u_t_snap[1])) + 1e-8),
            0.55 * np.cos(2.0 * math.pi * sub_x),
            0.55 * np.sin(2.0 * math.pi * sub_x),
            0.38 * np.cos(4.0 * math.pi * sub_x),
            0.38 * np.sin(4.0 * math.pi * sub_x),
            0.22 * np.cos(6.0 * math.pi * sub_x),
            0.22 * np.sin(6.0 * math.pi * sub_x),
        ],
        axis=0,
    )
    cov_mat = basis_modes.T @ basis_modes
    in_5b_c.imshow(cov_mat, cmap="Blues", origin="upper", aspect="auto", extent=[0.08, 0.92, 0.34, 0.80], zorder=2)
    in_5b_c.plot([0.08, 0.92], [0.80, 0.34], color="white", ls=":", lw=0.55, alpha=0.85, zorder=3)
    in_5b_c.add_patch(Rectangle((0.08, 0.34), 0.84, 0.46, facecolor="none", edgecolor=SLATE, lw=0.45, zorder=4))
    cov_slice = cov_mat[:, cov_mat.shape[1] // 2]
    cov_norm = 0.06 + 0.20 * ((cov_slice - np.min(cov_slice)) / (np.max(cov_slice) - np.min(cov_slice) + 1e-12))
    xc_br = np.linspace(0.08, 0.92, len(cov_norm))
    in_5b_c.fill_between(xc_br, 0.06, cov_norm, color=NAVY, alpha=0.18, zorder=2)
    in_5b_c.plot(xc_br, cov_norm, color=NAVY, lw=0.85, zorder=3)
    in_5b_c.set_xlim(0.0, 1.0)
    in_5b_c.set_ylim(0.0, 1.04)
    in_5b_c.text(0.50, 0.97, r"$\mathrm{Cov}(x,x')$", fontsize=4.55, fontweight="bold", ha="center", va="top", color=INK, zorder=5)

    # ==================== COMPACT DUAL-PORT BIFURCATION (y in [2.32, 2.84]) ====================
    y_split = 2.58
    x_port_tr = 7.98
    x_port_inf = 9.08
    x_5a_in = x5a + 0.50 * w5a  # 6.22

    _port(ax, x_port_tr, y_top_r, ORANGE)
    _polyline(
        ax,
        [(x_port_tr, y_top_r - 0.025), (x_port_tr, y_split), (x_5a_in, y_split)],
        color=ORANGE, lw=1.15, ls="--", zorder=5, halo_color=ORANGE_HALO,
    )
    _arrow(ax, (x_5a_in, y_split), (x_5a_in, yb_r + hb_r + 0.018), color=ORANGE, lw=1.15, ls="--", scale=8.5, zorder=6)
    ax.text(
        6.92,
        y_split,
        r"Train ($\mathtt{jvp}$)",
        ha="center",
        va="center",
        fontsize=5.55,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="square,pad=0.14", facecolor=SOFT_ORANGE_PILL, edgecolor=ORANGE, linewidth=0.80),
        zorder=8,
    )

    _port(ax, x_port_inf, y_top_r, NAVY)
    _polyline(ax, [(x_port_inf, y_top_r - 0.025), (x_port_inf, yb_r + hb_r + 0.04)], color=NAVY, lw=1.30, zorder=5, halo_color=HERO_HALO)
    _arrow(ax, (x_port_inf, y_split), (x_port_inf, yb_r + hb_r + 0.018), color=NAVY, lw=1.30, scale=8.8, zorder=6)
    ax.text(
        x_port_inf,
        y_split,
        r"1-Pass (No $\mathtt{jvp}$)",
        ha="center",
        va="center",
        fontsize=5.55,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="square,pad=0.14", facecolor=SOFT_NAVY, edgecolor=NAVY, linewidth=0.80),
        zorder=8,
    )

    _assert_clean_layout(fig, out_stem.name)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out_stem}.pdf and {out_stem}.png")


def main() -> None:
    generate_architecture_figure(Path("paper/figures/fig1_architecture"))


if __name__ == "__main__":
    main()
