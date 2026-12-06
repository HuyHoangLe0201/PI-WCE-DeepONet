"""Generate flagship publication Architecture plate (Fig. 2) at 1:1 cas-sc journal width (6.55 in)."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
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
    hdr_h: float = 0.27,
    title_fs: float = 6.6,
    tag_fs: float = 5.9,
) -> tuple[float, float, float, float]:
    """Draw a framed architectural card with shadow, twin header, and return usable body bounds."""
    shadow = FancyBboxPatch(
        (x0 + 0.036, y0 - 0.036),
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
        0.062,
        hdr_h,
        facecolor=accent_color,
        edgecolor="none",
        zorder=3.5,
    )
    ax.add_patch(accent)

    ax.text(
        x0 + 0.115,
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
            x0 + w - 0.075,
            y0 + h - 0.50 * hdr_h,
            right_formula,
            ha="right",
            va="center",
            fontsize=tag_fs,
            color=INK,
            zorder=7,
        )

    pad_x = 0.095
    pad_b = 0.075
    pad_t = 0.065
    return (
        x0 + pad_x,
        y0 + pad_b,
        w - 2 * pad_x,
        h - hdr_h - pad_b - pad_t,
    )


def _port(ax: plt.Axes, x: float, y: float, color: str, radius: float = 0.036, zorder: int = 8) -> None:
    ax.add_patch(
        Circle((x, y), radius=radius, facecolor=color, edgecolor="white", linewidth=0.55, zorder=zorder)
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
    """Build Figure 2: Label-Free Three-Tier PI-WCE-DeepONet Architecture Plate."""
    # Exact 1:1 cas-sc \textwidth = 6.55 in; isotropic coordinate aspect (0.655 in/unit)
    fig = plt.figure(figsize=(6.55, 5.55))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 8.47)
    ax.axis("off")

    # Geometry constants
    x1, w1 = 0.12, 2.54         # Col I: [0.12, 2.66]
    x2, w2 = 3.00, 3.12         # Col II: [3.00, 6.12]
    x3, w3 = 6.56, 3.12         # Col III: [6.56, 9.68] (right Skip-Lift drop at x=9.86)
    card_h = 1.04
    row_ys = [6.38, 5.16, 3.94, 2.72]  # Top band [2.72, 7.42]

    # Subtle group container around Column II (Separable Forward-Mode AD Sub-Networks)
    grp_x0, grp_y0, grp_w, grp_h = x2 - 0.08, 2.62, w2 + 0.16, 4.98
    grp_rect = FancyBboxPatch(
        (grp_x0, grp_y0),
        grp_w,
        grp_h,
        boxstyle="square,pad=0.0",
        facecolor=SOFT_PILL,
        edgecolor=MID_SLATE,
        linestyle="--",
        linewidth=0.78,
        zorder=0.5,
    )
    ax.add_patch(grp_rect)
    ax.text(
        grp_x0 + 0.5 * grp_w,
        grp_y0 + grp_h - 0.015,
        r"$\mathcal{O}(N_x + N_t)$ Separable Modified-MLP Sub-Networks",
        ha="center",
        va="top",
        fontsize=6.6,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="square,pad=0.14", facecolor=SOFT_PILL, edgecolor="none"),
        zorder=7,
    )

    # ==================== COLUMN I: OPERATOR INPUTS & EMBEDDINGS ====================
    xg = torch.linspace(0.0, 1.0, 97)
    u0s = sample_periodic_initial_conditions(2, xg, generator=torch.Generator().manual_seed(2026)).numpy()
    x_np = xg.numpy()

    # I-1: Initial Condition & Physical Parameters (twin mini-plot: u0+{x_s} | Theta box)
    bx, by, bw, bh = _draw_arch_card(
        ax, x1, row_ys[0], w1, card_h,
        "Initial & Params",
        r"$(\mathbf{u}_0^{\mathrm{sens}}, \tilde{\mathbf{\theta}})$",
        SOFT_SLATE, SLATE, SLATE,
    )
    ax.text(bx, by + 0.78 * bh, r"$\mathbf{u}_0^{\mathrm{sens}} \in \mathbb{R}^{N_s}$", fontsize=6.4, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.45 * bh, r"$\tilde{\mathbf{\theta}} \in [-1, 1]^{d_\theta}$", fontsize=6.4, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.14 * bh, r"$\Theta(\nu, \sigma)$ online", fontsize=5.8, va="center", color=INK, zorder=7)

    in_i1_u = ax.inset_axes([bx + 0.52 * bw, by + 0.02 * bh, 0.32 * bw, 0.96 * bh], transform=ax.transData, zorder=4)
    in_i1_t = ax.inset_axes([bx + 0.855 * bw, by + 0.02 * bh, 0.145 * bw, 0.96 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_i1_u)
    _clean_sub_box(in_i1_t)
    in_i1_u.axhline(0.0, color=GRID, lw=0.45)
    in_i1_u.fill_between(x_np, 0.0, u0s[0], color=NAVY, alpha=0.12)
    in_i1_u.plot(x_np, u0s[0], color=NAVY, lw=1.05)
    in_i1_u.plot(x_np, u0s[1], color=TEAL, ls="--", lw=0.75)
    s_idx = np.linspace(5, len(x_np) - 6, 6, dtype=int)
    in_i1_u.vlines(x_np[s_idx], 0.0, u0s[0, s_idx], color=NAVY, lw=0.45, alpha=0.55)
    in_i1_u.scatter(x_np[s_idx], u0s[0, s_idx], s=5.5, color=NAVY, edgecolors="white", lw=0.25, zorder=4)
    in_i1_u.set_xlim(0.0, 1.0)
    in_i1_u.set_ylim(-0.2, 2.35)
    in_i1_u.text(0.06, 2.15, r"$\{x_s\}$", fontsize=5.0, va="top", color=INK)

    in_i1_t.set_facecolor(SOFT_PILL)
    in_i1_t.add_patch(Rectangle((0.12, 0.10), 0.76, 0.62, facecolor=SOFT_NAVY, edgecolor=NAVY, ls="--", lw=0.45, zorder=2))
    in_i1_t.scatter([0.32, 0.66, 0.48], [0.24, 0.56, 0.39], s=6.5, color=[NAVY, TEAL, SLATE], edgecolors=INK, lw=0.30, zorder=4)
    in_i1_t.set_xlim(0.0, 1.0)
    in_i1_t.set_ylim(0.0, 1.15)
    in_i1_t.text(0.50, 1.07, r"$\tilde{\Theta}$", fontsize=4.9, fontweight="bold", ha="center", va="top", color=INK)

    # I-2: Spatial Grid + Periodic Fourier Features (with 0/L periodic wrap markers)
    bx, by, bw, bh = _draw_arch_card(
        ax, x1, row_ys[1], w1, card_h,
        "Spatial Grid",
        r"$\mathbf{\zeta}_{F_x}^{(x)}(x)$",
        SOFT_SLATE, SLATE, SLATE,
    )
    ax.text(bx, by + 0.78 * bh, r"$x_i \in [0, L)$", fontsize=6.4, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.46 * bh, r"$\cos,\sin(2\pi k x / L)$", fontsize=6.1, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.14 * bh, r"Exact $C^\infty$ periodic", fontsize=5.8, va="center", color=INK, zorder=7)
    in_i2 = ax.inset_axes([bx + 0.56 * bw, by + 0.02 * bh, 0.44 * bw, 0.96 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_i2)
    in_i2.axhline(0.0, color=GRID, lw=0.45)
    in_i2.axvline(0.04, color=GRID, ls=":", lw=0.55)
    in_i2.axvline(0.96, color=GRID, ls=":", lw=0.55)
    x_per = np.linspace(0.04, 0.96, 97)
    u_per = np.linspace(0.0, 1.0, 97)
    in_i2.plot(x_per, np.sin(2.0 * math.pi * u_per) + 0.25 * np.cos(2.0 * math.pi * u_per), color=NAVY, lw=0.95, zorder=3)
    in_i2.plot(x_per, 0.62 * np.cos(4.0 * math.pi * u_per), color=TEAL, ls="--", lw=0.80, zorder=3)
    in_i2.plot(x_per, 0.36 * np.sin(6.0 * math.pi * u_per), color=ORANGE, ls=":", lw=0.75, zorder=3)
    in_i2.scatter([0.04, 0.96], [0.25, 0.25], s=8.0, color=NAVY, edgecolors="white", lw=0.3, zorder=5)
    in_i2.set_xlim(0.0, 1.0)
    in_i2.set_ylim(-1.28, 1.28)
    in_i2.text(0.07, -1.18, r"$0$", fontsize=4.7, ha="left", va="bottom", color=INK)
    in_i2.text(0.93, -1.18, r"$L$", fontsize=4.7, ha="right", va="bottom", color=INK)

    # I-3: Temporal Grid + Stratified Early Collocation
    bx, by, bw, bh = _draw_arch_card(
        ax, x1, row_ys[2], w1, card_h,
        "Temporal Grid",
        r"$\mathbf{\zeta}_{F_t}^{(t)}(t)$",
        SOFT_SLATE, SLATE, SLATE,
    )
    ax.text(bx, by + 0.78 * bh, r"$t_k \in [0, T]$", fontsize=6.4, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.46 * bh, r"$(t, \cos,\sin(\pi k t/T))$", fontsize=6.0, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.14 * bh, r"Stratified + $[0,0.1]$", fontsize=5.8, va="center", color=INK, zorder=7)
    in_i3 = ax.inset_axes([bx + 0.56 * bw, by + 0.02 * bh, 0.44 * bw, 0.96 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_i3)
    in_i3.axvspan(0.0, 0.16, color=HERO_HALO, alpha=0.85, zorder=1)
    in_i3.plot(x_np, x_np, color=NAVY, lw=0.95, zorder=3)
    in_i3.plot(x_np, 0.5 - 0.45 * np.cos(math.pi * x_np), color=TEAL, ls="--", lw=0.80, zorder=3)
    t_ticks = np.concatenate([np.linspace(0.02, 0.14, 4), np.linspace(0.22, 0.95, 6)])
    in_i3.vlines(t_ticks, -0.08, 0.08, color=ORANGE, lw=0.75, zorder=4)
    in_i3.set_xlim(0.0, 1.0)
    in_i3.set_ylim(-0.12, 1.15)

    # I-4: Multi-Index Table & Normalized Chaos Features
    bx, by, bw, bh = _draw_arch_card(
        ax, x1, row_ys[3], w1, card_h,
        r"Chaos Index $\mathbf{\alpha}$",
        r"$\mathbf{\alpha} \in \mathcal{J}_{M,P}$",
        SOFT_SLATE, SLATE, SLATE,
    )
    ax.text(bx, by + 0.80 * bh, r"$\mathbf{\phi}(\mathbf{\alpha}) = (\mathbf{\alpha}/P,$", fontsize=6.2, va="center", color=INK, zorder=7)
    ax.text(bx + 0.14, by + 0.48 * bh, r"$|\mathbf{\alpha}|/P,\,\|\mathbf{\alpha}\|_2^2/P^2)$", fontsize=6.2, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.15 * bh, r"Dim $M\!+\!2$, $J$ modes", fontsize=5.8, va="center", color=INK, zorder=7)
    in_i4 = ax.inset_axes([bx + 0.56 * bw, by + 0.02 * bh, 0.44 * bw, 0.96 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_i4)
    idx_set = MultiIndexSet(4, 2)
    alpha_mat = idx_set.alpha_tensor.numpy()  # (15, 4)
    orders = alpha_mat.sum(axis=1)
    # Render graded chaos multi-index lattice + 1 left shell bar column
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
    in_i4.imshow(grid_rgb, aspect="auto", interpolation="nearest")
    in_i4.axvline(0.5, color=INK, lw=0.55)
    in_i4.axhline(0.5, color=INK, lw=0.55)
    in_i4.axhline(4.5, color=INK, lw=0.55)
    in_i4.text(4.25, 2.3, r"$p\!=\!1$", fontsize=4.6, fontweight="bold", ha="right", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.02", facecolor="white", edgecolor="none", alpha=0.80))
    in_i4.text(4.25, 9.5, r"$p\!=\!2$", fontsize=4.6, fontweight="bold", ha="right", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.02", facecolor="white", edgecolor="none", alpha=0.80))

    # ==================== COLUMN II: SEPARABLE MODIFIED-MLP SUB-NETWORKS ====================
    # II-1: Input-Gated Branch Net (real ModifiedMLP channel activation spectrum)
    bx, by, bw, bh = _draw_arch_card(
        ax, x2, row_ys[0], w2, card_h,
        "Gated Branch Net",
        r"$\mathbf{b} \in \mathbb{R}^{B \times r}$",
        SOFT_NAVY, NAVY, NAVY,
    )
    ax.text(bx, by + 0.78 * bh, r"$(u_{\mathrm{gate}}, v_{\mathrm{gate}})$ Mod-MLP", fontsize=6.2, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.46 * bh, r"$h^{(\ell)} = (1-g)\odot u + g\odot v$", fontsize=5.9, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.14 * bh, r"Tiers $(r_0, r_1, r)$", fontsize=5.9, va="center", color=INK, zorder=7)
    in_ii1 = ax.inset_axes([bx + 0.56 * bw, by + 0.02 * bh, 0.44 * bw, 0.96 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_ii1)
    torch.manual_seed(7)
    mod_branch = ModifiedMLP(in_dim=66, hidden_dims=[64, 64], out_dim=12, activation="tanh")
    branch_in = torch.cat([torch.tensor(u0s[0, :64], dtype=torch.float32), torch.tensor([-0.3, 0.4])]).unsqueeze(0)
    with torch.no_grad():
        raw_b = torch.abs(mod_branch(branch_in)[0]).numpy()
    raw_b = 0.26 + 0.62 * (raw_b / (np.max(raw_b) + 1e-8))
    q_x = np.arange(12)
    in_ii1.axvspan(-0.7, 3.5, color=SOFT_NAVY, alpha=0.75, zorder=1)
    in_ii1.axvspan(3.5, 7.5, color=SOFT_TEAL, alpha=0.75, zorder=1)
    in_ii1.axvspan(7.5, 11.7, color=SOFT_ORANGE_PILL, alpha=0.75, zorder=1)
    in_ii1.bar(q_x[:4], raw_b[:4], width=0.68, color=NAVY, edgecolor=INK, lw=0.35, zorder=3)
    in_ii1.bar(q_x[4:8], raw_b[4:8], width=0.68, color=TEAL, edgecolor=INK, lw=0.35, zorder=3)
    in_ii1.bar(q_x[8:], raw_b[8:], width=0.68, color=ORANGE, edgecolor=INK, lw=0.35, zorder=3)
    in_ii1.axvline(3.5, color=GRID, ls=":", lw=0.6, zorder=2)
    in_ii1.axvline(7.5, color=GRID, ls=":", lw=0.6, zorder=2)
    in_ii1.set_xlim(-0.7, 11.7)
    in_ii1.set_ylim(0.0, 1.15)
    in_ii1.text(1.4, 1.07, r"$r_0$", fontsize=5.3, ha="center", va="top", fontweight="bold", color=INK)
    in_ii1.text(5.5, 1.07, r"$r_1$", fontsize=5.3, ha="center", va="top", fontweight="bold", color=INK)
    in_ii1.text(9.6, 1.07, r"$r$", fontsize=5.3, ha="center", va="top", fontweight="bold", color=INK)

    # II-2: 1D Spatial Trunk + Forward-Mode jvp
    bx, by, bw, bh = _draw_arch_card(
        ax, x2, row_ys[1], w2, card_h,
        r"1D Spatial Trunk + $\mathtt{jvp}$",
        r"$\mathbb{R}^{N_x \times r}$",
        SOFT_NAVY, NAVY, NAVY,
    )
    ax.text(bx, by + 0.78 * bh, r"2 tangent pushes $\mathbf{1}_{N_x}$", fontsize=6.1, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.46 * bh, r"$\mathbf{\tau}^{(x)}, \partial_x\mathbf{\tau}^{(x)}, \partial_{xx}\mathbf{\tau}^{(x)}$", fontsize=6.1, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.14 * bh, r"Cost $\mathcal{O}(N_x W_{\mathrm{tr}})$", fontsize=5.9, va="center", color=INK, zorder=7)
    in_ii2 = ax.inset_axes([bx + 0.56 * bw, by + 0.02 * bh, 0.44 * bw, 0.96 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_ii2)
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
    in_ii2.axhline(0.0, color=GRID, lw=0.45)
    in_ii2.plot(x_jvp, tau_x / (np.max(np.abs(tau_x)) + 1e-8), color=NAVY, lw=1.05)
    in_ii2.plot(x_jvp, 0.85 * dtau_x / (np.max(np.abs(dtau_x)) + 1e-8), color=TEAL, ls="--", lw=0.80)
    in_ii2.plot(x_jvp, 0.72 * d2tau_x / (np.max(np.abs(d2tau_x)) + 1e-8), color=ORANGE, ls="-.", lw=0.72)
    in_ii2.set_xlim(0.0, 1.0)
    in_ii2.set_ylim(-1.18, 1.25)
    in_ii2.text(0.06, 1.15, r"$\tau,\partial_x,\partial_{xx}$", fontsize=5.0, va="top", color=INK)

    # II-3: 1D Temporal Trunk + Forward-Mode jvp
    bx, by, bw, bh = _draw_arch_card(
        ax, x2, row_ys[2], w2, card_h,
        r"1D Temporal Trunk + $\mathtt{jvp}$",
        r"$\mathbb{R}^{N_t \times r}$",
        SOFT_NAVY, NAVY, NAVY,
    )
    ax.text(bx, by + 0.78 * bh, r"1 tangent push $\mathbf{1}_{N_t}$", fontsize=6.1, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.46 * bh, r"$\mathbf{\tau}^{(t)}, \partial_t\mathbf{\tau}^{(t)}$", fontsize=6.3, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.14 * bh, r"$\mathcal{O}(1)$ in $B$ and $J$", fontsize=5.9, va="center", color=INK, zorder=7)
    in_ii3 = ax.inset_axes([bx + 0.56 * bw, by + 0.02 * bh, 0.44 * bw, 0.96 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_ii3)
    t_torch = torch.linspace(0.0, 1.0, 90)
    def _time_neuron(tv: torch.Tensor) -> torch.Tensor:
        return torch.tanh(1.8 * tv - 0.55 * torch.sin(math.pi * tv))
    tau_t_tr, dtau_t_tr = torch.autograd.functional.jvp(_time_neuron, (t_torch,), (torch.ones_like(t_torch),))
    t_jvp = t_torch.numpy()
    tau_t = tau_t_tr.detach().numpy()
    dtau_t = dtau_t_tr.detach().numpy()
    in_ii3.axhline(0.0, color=GRID, lw=0.45)
    in_ii3.plot(t_jvp, tau_t / (np.max(np.abs(tau_t)) + 1e-8), color=NAVY, lw=1.05)
    in_ii3.plot(t_jvp, 0.80 * dtau_t / (np.max(np.abs(dtau_t)) + 1e-8), color=TEAL, ls="--", lw=0.85)
    in_ii3.set_xlim(0.0, 1.0)
    in_ii3.set_ylim(-0.22, 1.25)
    in_ii3.text(0.06, 1.15, r"$\tau^{(t)},\partial_t\tau^{(t)}$", fontsize=5.0, va="top", color=INK)

    # II-4: Hybrid Stiefel Orthogonal Chaos Head
    bx, by, bw, bh = _draw_arch_card(
        ax, x2, row_ys[3], w2, card_h,
        "Stiefel Chaos Head",
        r"$\mathbf{c}(\mathbf{\alpha}) \in \mathbb{R}^{J\times r}$",
        SOFT_TEAL, TEAL, TEAL,
    )
    ax.text(bx, by + 0.78 * bh, r"$\mathbf{c}_{\mathrm{MLP}}(\mathbf{\phi}) + \mathbf{E}_{\mathbf{\alpha}}^{\mathrm{orth}}$", fontsize=6.1, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.46 * bh, r"$\mathbf{E}^{\mathrm{orth}}\mathbf{E}^{\mathrm{orth}\top} \propto \mathbf{I}_J$", fontsize=6.0, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.14 * bh, r"Per-mode separation", fontsize=5.9, va="center", color=INK, zorder=7)
    in_ii4 = ax.inset_axes([bx + 0.56 * bw, by + 0.02 * bh, 0.44 * bw, 0.96 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_ii4)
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
    in_ii4.imshow(gram, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    in_ii4.text(14.0, 1.3, r"$|\cos|\!\approx\! I$", fontsize=5.0, ha="right", va="top", color=INK,
                bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.82))

    # ==================== COLUMN III: THREE-TIER CONTRACTION & LIFTED ANSATZ ====================
    # III-A: Three-Tier Rank-r Contraction (Hero Frame)
    y3a, h3a = 5.12, 2.30
    bx_3a, by_3a, bw_3a, bh_3a = _draw_arch_card(
        ax, x3, y3a, w3, h3a,
        "Three-Tier Contraction",
        r"$\mathtt{einsum}$, Eq. (14)",
        SOFT_NAVY, NAVY, NAVY, lw=1.25,
    )
    tiers = [
        (0.84, NAVY, r"$|\mathbf{\alpha}|=0:$", r"$\sum_{q=1}^{r_0} b_q^{(0)}\,\tau_q^{(0,x)}\,\tau_q^{(0,t)}$"),
        (0.58, TEAL, r"$|\mathbf{\alpha}|=1:$", r"$\sum_{q=1}^{r_1} b_q^{(1)}\,c_q^{(1)}\,\tau_q^{(1,x)}\,\tau_q^{(1,t)}$"),
        (0.32, ORANGE, r"$|\mathbf{\alpha}|\geq 2:$", r"$\sum_{q=1}^{r} b_q\,c_q\,\tau_q^{(x)}\,\tau_q^{(t)}$"),
    ]
    tier_ys_abs: list[float] = []
    for ry, col_t, lbl_t, eq_t in tiers:
        y_abs = by_3a + ry * bh_3a
        tier_ys_abs.append(y_abs)
        _port(ax, bx_3a + 0.045, y_abs, col_t, radius=0.032)
        ax.text(bx_3a + 0.11, y_abs, lbl_t, fontsize=5.75, fontweight="bold", va="center", color=INK, zorder=7)
        ax.text(bx_3a + 0.57, y_abs, eq_t, fontsize=5.60, va="center", color=INK, zorder=7)
    ax.plot([bx_3a, bx_3a + 0.69 * bw_3a], [by_3a + 0.145 * bh_3a, by_3a + 0.145 * bh_3a], color=GRID, lw=0.55, zorder=5)
    ax.text(
        bx_3a,
        by_3a + 0.060 * bh_3a,
        r"4 contractions $\Rightarrow (\tilde{\mathbf{U}},\,\partial_t\tilde{\mathbf{U}},\,\partial_x\tilde{\mathbf{U}},\,\partial_{xx}\tilde{\mathbf{U}})$",
        fontsize=5.6,
        va="center",
        color=INK,
        zorder=7,
    )

    # III-A Right mini-visual: volumetric Fock-shell 3D tensor slabs (N_0=1 < N_1=M << N_{>=2})
    in_3a = ax.inset_axes([bx_3a + 0.715 * bw_3a, by_3a + 0.02 * bh_3a, 0.285 * bw_3a, 0.96 * bh_3a], transform=ax.transData, zorder=4)
    in_3a.set_xlim(0.0, 1.0)
    in_3a.set_ylim(0.0, 1.0)
    _clean_sub_box(in_3a)
    in_3a.set_facecolor(SOFT_PILL)
    slabs = [
        (0.75, 0.13, NAVY, HERO_HALO, r"$p=0$", r"$r_0$", 0),
        (0.48, 0.18, TEAL, SOFT_TEAL, r"$p=1$", r"$r_1$", 1),
        (0.15, 0.25, ORANGE, SOFT_ORANGE_PILL, r"$p\geq 2$", r"$r$", 2),
    ]
    for sy0, sh, ec_s, fc_s, plbl, rlbl, n_div in slabs:
        poly = Polygon(
            [(0.12, sy0 + sh), (0.24, sy0 + sh + 0.050), (0.90, sy0 + sh + 0.050), (0.78, sy0 + sh)],
            facecolor=fc_s, edgecolor=ec_s, lw=0.60, zorder=2,
        )
        in_3a.add_patch(poly)
        side = Polygon(
            [(0.78, sy0), (0.90, sy0 + 0.050), (0.90, sy0 + sh + 0.050), (0.78, sy0 + sh)],
            facecolor=fc_s, edgecolor=ec_s, lw=0.60, zorder=2,
        )
        in_3a.add_patch(side)
        front = Rectangle((0.12, sy0), 0.66, sh, facecolor="white", edgecolor=ec_s, lw=0.95, zorder=3)
        in_3a.add_patch(front)
        if n_div == 1:
            div_fracs = [0.22]
        elif n_div == 2:
            div_fracs = [0.22, 0.78]
        else:
            div_fracs = []
        for df in div_fracs:
            y_sub = sy0 + sh * df
            in_3a.plot([0.22, 0.78], [y_sub, y_sub], color=ec_s, lw=0.45, alpha=0.45, zorder=3.2)
            in_3a.plot([0.78, 0.90], [y_sub, y_sub + 0.050], color=ec_s, lw=0.45, alpha=0.45, zorder=2.5)
        in_3a.add_patch(Rectangle((0.12, sy0), 0.10, sh, facecolor=ec_s, edgecolor="none", alpha=0.85, zorder=3.5))
        in_3a.text(0.50, sy0 + 0.50 * sh, f"{plbl} ({rlbl})", fontsize=4.85, fontweight="bold", ha="center", va="center", color=INK, zorder=4)
    in_3a.text(0.50, 0.055, r"$\tilde{\mathbf{U}}\!\in\!\mathbb{R}^{B\times J\times N_x\times N_t}$", fontsize=4.65, ha="center", va="center", color=INK, zorder=5)

    # III-B: Scale-Invariant Lifted Ansatz (Soft-IC vs. Lifted pinch)
    y3b, h3b = 2.72, 2.12
    bx, by, bw, bh = _draw_arch_card(
        ax, x3, y3b, w3, h3b,
        "Scale-Invariant Lifted Ansatz",
        "Eq. (15)",
        SOFT_TEAL, TEAL, TEAL, lw=1.10,
    )
    ax.text(bx, by + 0.85 * bh, r"$\hat{u}_{\mathbf{0}} = \mathcal{I}_{N_s}[u_0](x) + t\,\tilde{u}_{\mathbf{0}}$", fontsize=6.1, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.61 * bh, r"$\hat{u}_{\mathbf{\alpha}} = t\,\sigma^{|\mathbf{\alpha}|}\,\tilde{u}_{\mathbf{\alpha}}\ (|\mathbf{\alpha}|\geq 1)$", fontsize=6.0, va="center", color=INK, zorder=7)
    ax.plot([bx, bx + 0.56 * bw], [by + 0.44 * bh, by + 0.44 * bh], color=GRID, lw=0.55, zorder=5)
    ax.text(bx, by + 0.28 * bh, r"Exact IC ($t=0$):", fontsize=5.9, fontweight="bold", va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.10 * bh, r"$\mathrm{Var}[\hat{u}(\cdot, 0)] \equiv 0$", fontsize=6.1, va="center", color=INK, zorder=7)

    in_3b = ax.inset_axes([bx + 0.60 * bw, by + 0.02 * bh, 0.40 * bw, 0.96 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_3b)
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
        )[0].numpy()  # (J, N_x, N_t)
    t_np = t_ad.numpy()
    ix0 = 8
    in_3b.axhline(0.0, color=GRID, lw=0.45)
    # Faint dotted Soft-IC spur showing spurious t=0 offset eliminated by lifting
    in_3b.plot(t_np, 0.26 * np.exp(-1.5 * t_np) + 0.42 * u_modes[1, ix0], color=ORANGE, ls=":", lw=0.75, alpha=0.65, zorder=2)
    in_3b.plot([0.0], [0.26], marker="x", ms=4.0, mew=0.95, color=ORANGE, zorder=5)
    in_3b.plot(t_np, u_modes[0, ix0], color=NAVY, lw=1.15, zorder=3)
    in_3b.plot(t_np, 1.40 * u_modes[1, ix0], color=TEAL, ls="--", lw=0.95, zorder=3)
    in_3b.plot(t_np, 2.80 * u_modes[4, ix0], color=ORANGE, ls="-.", lw=0.85, zorder=3)
    in_3b.scatter([0.0], [u_modes[0, ix0, 0]], s=11.0, color=NAVY, edgecolors="white", lw=0.35, zorder=5)
    in_3b.scatter([0.0], [0.0], s=14.0, color=TEAL, edgecolors=INK, lw=0.45, zorder=6)
    in_3b.set_xlim(-0.07, 1.04)
    in_3b.set_ylim(-0.14, 1.52)
    in_3b.annotate(
        r"$t=0$ pinch",
        xy=(0.01, 0.02),
        xytext=(0.18, 0.62),
        fontsize=4.9,
        color=INK,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.70, shrinkA=1, shrinkB=2),
        zorder=6,
    )
    in_3b.text(0.95, 1.32, r"$p=0$", fontsize=5.0, ha="right", color=INK, fontweight="bold")
    in_3b.text(0.95, 0.56, r"$p\geq 1$", fontsize=5.0, ha="right", color=INK)

    # ==================== WIRES & MULTIPLEXED BUS IN TOP BAND ====================
    # Col I -> Col II straight horizontal arrows
    for ry in row_ys:
        ym = ry + 0.50 * card_h
        _port(ax, x1 + w1, ym, SLATE)
        _arrow(ax, (x1 + w1 + 0.03, ym), (x2 - 0.02, ym), color=SLATE, lw=1.05, scale=8.5, zorder=6)

    # Multiplexed Collector Bus: 4 Col-II stubs -> junction spine -> 3 aligned Tier entry arrows into III-A
    bus_x = 6.34
    y_top_stub = row_ys[0] + 0.50 * card_h
    y_bot_stub = row_ys[3] + 0.50 * card_h
    stub_cols = [NAVY, NAVY, NAVY, TEAL]
    _polyline(ax, [(bus_x, y_bot_stub), (bus_x, y_top_stub)], color=NAVY, lw=1.35, zorder=5, halo_color=HERO_HALO)
    for ry, scol in zip(row_ys, stub_cols):
        ym = ry + 0.50 * card_h
        _port(ax, x2 + w2, ym, scol)
        _polyline(ax, [(x2 + w2 + 0.03, ym), (bus_x, ym)], color=scol, lw=1.05, zorder=5.2)
        ax.add_patch(Circle((bus_x, ym), radius=0.024, facecolor=scol, edgecolor="white", lw=0.35, zorder=7.5))

    for y_tier, col_tier in zip(tier_ys_abs, (NAVY, TEAL, ORANGE)):
        ax.add_patch(Circle((bus_x, y_tier), radius=0.024, facecolor=col_tier, edgecolor="white", lw=0.35, zorder=7.5))
        _arrow(ax, (bus_x + 0.02, y_tier), (x3 - 0.02, y_tier), color=col_tier, lw=1.15, scale=7.8, zorder=6)

    # Vertical arrow: Stage III-A -> Stage III-B
    x_3mid = x3 + 0.50 * w3
    _port(ax, x_3mid, y3a, NAVY)
    _arrow(ax, (x_3mid, y3a - 0.03), (x_3mid, y3b + h3b + 0.02), color=NAVY, lw=1.35, scale=9.5, zorder=6)

    # Overhead Spectral Skip-Lifting Conduit with Soft-Teal halo -> right edge Stage III-B target port
    x_i1_top = x1 + 0.50 * w1
    y_i1_top = row_ys[0] + card_h
    y_skip = 7.98
    x_skip_r = 9.86
    y_3b_r = y3b + 0.52 * h3b
    _port(ax, x_i1_top, y_i1_top, TEAL)
    _polyline(
        ax,
        [(x_i1_top, y_i1_top + 0.03), (x_i1_top, y_skip), (x_skip_r, y_skip), (x_skip_r, y_3b_r)],
        color=TEAL,
        lw=1.15,
        ls="--",
        zorder=5,
        halo_color=TEAL_HALO,
    )
    _port(ax, x3 + w3, y_3b_r, TEAL)
    _arrow(ax, (x_skip_r, y_3b_r), (x3 + w3 + 0.035, y_3b_r), color=TEAL, lw=1.15, ls="-", scale=9.0, zorder=6)
    ax.text(
        5.62,
        y_skip,
        r"Skip-Lifting: Exact FFT $\mathcal{I}_{N_s}[u_0](x)$ & Noise Scaling $t\,\sigma^{|\mathbf{\alpha}|}$",
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor=TEAL, linewidth=0.85),
        zorder=8,
    )

    # ==================== BOTTOM BAND: TRAINING VS. 1-PASS INFERENCE ====================
    yb, hb = 0.12, 1.90
    xl_b, wl_b = 0.12, 4.76      # [0.12, 4.88]
    xr_b, wr_b = 5.12, 4.76      # [5.12, 9.88]

    # Bottom-Left: Label-Free Causal Parseval Loss + Symmetric Twin Mini-Plots
    bx, by, bw, bh = _draw_arch_card(
        ax, xl_b, yb, wl_b, hb,
        "Training: Label-Free Causal Parseval Loss",
        "0 MC Data",
        SOFT_ORANGE_PILL, ORANGE, ORANGE, lw=1.05,
    )
    ax.text(
        bx, by + 0.86 * bh,
        r"$\mathcal{R}_{\mathbf{\gamma}} = \partial_t\hat{u}_{\mathbf{\gamma}} - \mathcal{A}\hat{u}_{\mathbf{\gamma}} - \mathcal{N}_{\mathbf{\gamma}}^{\mathrm{sg}}(\hat{\mathbf{u}}) - \sigma\sum_m\sqrt{\gamma_m}\psi_m\mathrm{sg}[\hat{g}_{\mathbf{\gamma}-\mathbf{\epsilon}_m}]$",
        fontsize=5.55, va="center", color=INK, zorder=7,
    )
    ax.text(
        bx, by + 0.61 * bh,
        r"Preconditioned: $\widetilde{\mathcal{R}}_{\mathbf{\gamma}} = \sigma^{-|\mathbf{\gamma}|}\mathcal{R}_{\mathbf{\gamma}} = \mathcal{O}(1)$",
        fontsize=5.85, va="center", color=INK, zorder=7,
    )
    ax.text(
        bx, by + 0.36 * bh,
        r"$\mathcal{L}_{\mathrm{Parseval}} = \frac{1}{N_t}\sum_k w_k \sum_p \lambda_p \sum_{|\mathbf{\gamma}|=p}\langle |\widetilde{\mathcal{R}}_{\mathbf{\gamma}}|^2\rangle_{b,x}$",
        fontsize=5.80, va="center", color=INK, zorder=7,
    )
    ax.text(
        bx, by + 0.11 * bh,
        r"Triangular $\mathcal{P}_{\mathrm{sg}}$ + EMA ($\beta=0.999$, phys. val.)",
        fontsize=5.75, va="center", color=INK, zorder=7,
    )

    in_bl1 = ax.inset_axes([bx + 0.585 * bw, by + 0.02 * bh, 0.195 * bw, 0.94 * bh], transform=ax.transData, zorder=4)
    in_bl2 = ax.inset_axes([bx + 0.795 * bw, by + 0.02 * bh, 0.205 * bw, 0.94 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_bl1)
    _clean_sub_box(in_bl2)

    # in_bl1: Log-decade scale of raw sigma^{2p} (descending) vs. Preconditioned O(1) (uniform)
    in_bl1.set_facecolor(SOFT_PILL)
    p_idx = np.array([0.0, 1.0, 2.0])
    raw_h = np.array([0.78, 0.43, 0.13])   # proportional to log10(sigma^{2p}/1e-5) for sigma=0.1
    pre_h = np.array([0.78, 0.78, 0.78])   # O(1) preconditioned modal gradient norm
    in_bl1.axhline(0.0, color=GRID, lw=0.55, zorder=2)
    in_bl1.bar(p_idx - 0.16, raw_h, width=0.28, color=SOFT_ORANGE, edgecolor=ORANGE, lw=0.60, zorder=3)
    in_bl1.bar(p_idx + 0.16, pre_h, width=0.28, color=TEAL, edgecolor=INK, lw=0.45, zorder=3)
    in_bl1.set_xlim(-0.55, 2.55)
    in_bl1.set_ylim(-0.18, 1.04)
    for pv in (0, 1, 2):
        in_bl1.text(pv, -0.035, str(pv), fontsize=4.6, ha="center", va="top", fontweight="bold", color=INK, zorder=5)
    in_bl1.text(0.50, 0.96, r"$\mathcal{O}(1)$ Scale", transform=in_bl1.transAxes, fontsize=4.8, fontweight="bold", ha="center", va="top", color=INK, zorder=5)

    # in_bl2: Causal Wavefront Weights w_k(t) marching t: 0 -> T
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
            in_bl2.fill_between(tc, 0.0, wk, color=ORANGE, alpha=0.10, zorder=1)
        in_bl2.plot(tc, wk, color=col_w, ls=ls_w, lw=lw_w, zorder=3)
    in_bl2.set_xlim(0.0, 1.0)
    in_bl2.set_ylim(0.0, 4.75)
    in_bl2.annotate("", xy=(0.84, 2.25), xytext=(0.34, 2.25),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.70, shrinkA=0, shrinkB=0))
    in_bl2.text(0.59, 2.40, r"$t:0\rightarrow T$", fontsize=4.65, ha="center", va="bottom", fontweight="bold", color=INK)
    in_bl2.text(0.95, 4.52, r"Causal $w_k$", fontsize=4.8, ha="right", va="top", color=INK)
    in_bl2.text(0.95, 1.15, r"$\bar{w}\!=\!1$", fontsize=4.7, ha="right", va="bottom", color=INK)

    # Bottom-Right: Single-Pass Analytical UQ Inference (Hero Frame)
    bx, by, bw, bh = _draw_arch_card(
        ax, xr_b, yb, wr_b, hb,
        r"Inference: 1-Pass Analytical UQ (No $\mathtt{jvp}$)",
        "Eqs. (10)–(12)",
        SOFT_NAVY, NAVY, NAVY, lw=1.30,
    )
    ax.text(bx, by + 0.86 * bh, r"$\mathbb{E}[\hat{u}_{M,P}(x,t)] = \hat{u}_{\mathbf{0}}(x,t)$", fontsize=6.1, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.61 * bh, r"$\mathrm{Var}[\hat{u}_{M,P}(x,t)] = \sum_{|\mathbf{\alpha}|\geq 1}\hat{u}_{\mathbf{\alpha}}(x,t)^2$", fontsize=6.1, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.35 * bh, r"$\mathrm{Cov}(x,x') = \sum_{|\mathbf{\alpha}|\geq 1}\hat{u}_{\mathbf{\alpha}}(x)\,\hat{u}_{\mathbf{\alpha}}(x')$", fontsize=6.0, va="center", color=INK, zorder=7)
    ax.text(bx, by + 0.10 * bh, r"Law paths: $\sum_{\mathbf{\alpha}}\hat{u}_{\mathbf{\alpha}}\,H_{\mathbf{\alpha}}(\mathbf{\xi}^{(n)})$", fontsize=5.9, va="center", color=INK, zorder=7)

    in_br1 = ax.inset_axes([bx + 0.55 * bw, by + 0.02 * bh, 0.275 * bw, 0.94 * bh], transform=ax.transData, zorder=4)
    in_br2 = ax.inset_axes([bx + 0.84 * bw, by + 0.02 * bh, 0.16 * bw, 0.94 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_br1)
    _clean_sub_box(in_br2)

    u_t_snap = u_modes[:, :, 22]
    x_grid_ad = x_ad.numpy()
    xm_br = 0.72 * (x_grid_ad / x_grid_ad[-1])
    mean_end = u_t_snap[0]
    var_end = np.sum(u_t_snap[1:] ** 2, axis=0)
    sd_end = np.sqrt(var_end)
    in_br1.fill_between(xm_br, mean_end - 2.0 * sd_end, mean_end + 2.0 * sd_end, color=NAVY, alpha=0.13, zorder=2)
    in_br1.fill_between(xm_br, mean_end - sd_end, mean_end + sd_end, color=NAVY, alpha=0.26, zorder=3)
    in_br1.plot(xm_br, mean_end + 2.0 * sd_end, color=NAVY, lw=0.45, alpha=0.60, zorder=3.5)
    in_br1.plot(xm_br, mean_end - 2.0 * sd_end, color=NAVY, lw=0.45, alpha=0.60, zorder=3.5)
    in_br1.plot(xm_br, mean_end, color=NAVY, lw=1.35, zorder=4)

    in_br1.axvline(0.74, color=SLATE, ls=":", lw=0.65, zorder=2)
    mu_p = float(mean_end[-1])
    sd_p = max(float(sd_end[-1]), 0.16)
    s2_p = math.log(1.0 + (sd_p / mu_p) ** 2)
    mu_ln_p = math.log(mu_p) - 0.5 * s2_p
    u_supp_p = np.linspace(max(0.05, mu_p - 2.4 * sd_p), mu_p + 2.6 * sd_p, 100)
    pdf_ln_p = np.exp(-0.5 * (np.log(u_supp_p) - mu_ln_p) ** 2 / s2_p) / (u_supp_p * math.sqrt(2.0 * math.pi * s2_p))
    pdf_x = 0.76 + 0.20 * (pdf_ln_p / (np.max(pdf_ln_p) + 1e-12))
    in_br1.fill_betweenx(u_supp_p, 0.76, pdf_x, color=NAVY, alpha=0.22, zorder=3)
    in_br1.plot(pdf_x, u_supp_p, color=NAVY, lw=0.90, zorder=4)
    in_br1.plot([0.76, 0.96], [mu_p, mu_p], color=NAVY, lw=0.65, zorder=4)
    in_br1.scatter([0.72], [mu_p], s=8.0, color=NAVY, zorder=5)

    ymin_br = float(np.min(mean_end - 2.3 * sd_end))
    ymax_br = float(np.max(mean_end + 2.3 * sd_end))
    span_br = ymax_br - ymin_br
    in_br1.set_xlim(0.0, 1.0)
    in_br1.set_ylim(ymin_br - 0.12 * span_br, ymax_br + 0.34 * span_br)
    in_br1.text(0.04, ymax_br + 0.28 * span_br, r"$\mathbb{E}[u]\!\pm\!2\mathrm{SD}$", fontsize=4.85, va="top", ha="left", color=INK, zorder=5)
    in_br1.text(0.86, ymax_br + 0.28 * span_br, r"$p(u)$", fontsize=4.85, va="top", ha="center", color=INK, zorder=5)

    in_br2.set_facecolor(SOFT_PILL)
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
    in_br2.imshow(cov_mat, cmap="Blues", origin="upper", aspect="auto", extent=[0.08, 0.92, 0.34, 0.82], zorder=2)
    in_br2.plot([0.08, 0.92], [0.82, 0.34], color="white", ls=":", lw=0.55, alpha=0.85, zorder=3)
    in_br2.add_patch(Rectangle((0.08, 0.34), 0.84, 0.48, facecolor="none", edgecolor=SLATE, lw=0.45, zorder=4))
    cov_slice = cov_mat[:, cov_mat.shape[1] // 2]
    cov_norm = 0.06 + 0.20 * ((cov_slice - np.min(cov_slice)) / (np.max(cov_slice) - np.min(cov_slice) + 1e-12))
    xc_br = np.linspace(0.08, 0.92, len(cov_norm))
    in_br2.fill_between(xc_br, 0.06, cov_norm, color=NAVY, alpha=0.18, zorder=2)
    in_br2.plot(xc_br, cov_norm, color=NAVY, lw=0.85, zorder=3)
    in_br2.set_xlim(0.0, 1.0)
    in_br2.set_ylim(0.0, 1.04)
    in_br2.text(0.50, 0.98, r"$\mathrm{Cov}(x,x')$", fontsize=4.75, fontweight="bold", ha="center", va="top", color=INK, zorder=5)

    # ==================== DUAL-PORT BIFURCATION: STAGE III-B -> TRAINING & INFERENCE ====================
    y_split = 2.37
    x_port_tr = 7.08
    x_port_inf = 8.62
    x_train_in = xl_b + 0.50 * wl_b  # 2.50

    # Left Port (ORANGE): Training Residual path with Soft-Orange halo
    _port(ax, x_port_tr, y3b, ORANGE)
    _polyline(
        ax,
        [(x_port_tr, y3b - 0.03), (x_port_tr, y_split), (x_train_in, y_split)],
        color=ORANGE, lw=1.20, ls="--", zorder=5, halo_color=ORANGE_HALO,
    )
    _arrow(ax, (x_train_in, y_split), (x_train_in, yb + hb + 0.02), color=ORANGE, lw=1.20, ls="--", scale=9.5, zorder=6)
    ax.text(
        4.78,
        y_split,
        r"Training Residual ($\mathtt{jvp}$ + 0 MC)",
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="square,pad=0.18", facecolor=SOFT_ORANGE_PILL, edgecolor=ORANGE, linewidth=0.85),
        zorder=8,
    )

    # Right Port (NAVY): Direct 1-Pass Inference trunk with Soft-Navy halo & centered pill
    _port(ax, x_port_inf, y3b, NAVY)
    _polyline(ax, [(x_port_inf, y3b - 0.03), (x_port_inf, yb + hb + 0.05)], color=NAVY, lw=1.35, zorder=5, halo_color=HERO_HALO)
    _arrow(ax, (x_port_inf, y_split), (x_port_inf, yb + hb + 0.02), color=NAVY, lw=1.35, scale=9.5, zorder=6)
    ax.text(
        x_port_inf,
        y_split,
        r"1-Pass Query (No $\mathtt{jvp}$)",
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="square,pad=0.18", facecolor=SOFT_NAVY, edgecolor=NAVY, linewidth=0.85),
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
