"""Generate visual-first, minimal-text flagship Architecture plate (Fig. 2) at 1:1 journal width."""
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
    hdr_h: float = 0.255,
    title_fs: float = 6.35,
    tag_fs: float = 5.65,
) -> tuple[float, float, float, float]:
    """Draw a framed architectural card with shadow, twin header, and return usable body bounds."""
    shadow = FancyBboxPatch(
        (x0 + 0.034, y0 - 0.034),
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
        0.058,
        hdr_h,
        facecolor=accent_color,
        edgecolor="none",
        zorder=3.5,
    )
    ax.add_patch(accent)

    ax.text(
        x0 + 0.105,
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
            x0 + w - 0.070,
            y0 + h - 0.50 * hdr_h,
            right_formula,
            ha="right",
            va="center",
            fontsize=tag_fs,
            color=INK,
            zorder=7,
        )

    pad_x = 0.085
    pad_b = 0.068
    pad_t = 0.058
    return (
        x0 + pad_x,
        y0 + pad_b,
        w - 2 * pad_x,
        h - hdr_h - pad_b - pad_t,
    )


def _port(ax: plt.Axes, x: float, y: float, color: str, radius: float = 0.034, zorder: int = 8) -> None:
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


def _draw_modmlp_icon(in_ax: plt.Axes) -> None:
    """Compact Modified-MLP (u, v) input-gate neural schematic inside [0..1]^2."""
    _clean_sub_box(in_ax)
    in_ax.set_facecolor(SOFT_PILL)
    in_ax.set_xlim(0.0, 1.0)
    in_ax.set_ylim(0.0, 1.0)
    # Wires
    for p0, p1, col in [
        ((0.16, 0.50), (0.35, 0.77), NAVY),
        ((0.16, 0.50), (0.35, 0.23), TEAL),
        ((0.16, 0.50), (0.58, 0.50), SLATE),
        ((0.39, 0.77), (0.64, 0.56), NAVY),
        ((0.39, 0.23), (0.64, 0.44), TEAL),
        ((0.68, 0.50), (0.87, 0.50), NAVY),
    ]:
        in_ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=col, lw=0.75, zorder=2)
    # Nodes
    in_ax.text(0.11, 0.50, r"$\mathbf{z}$", fontsize=5.3, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="circle,pad=0.06", facecolor="white", edgecolor=SLATE, lw=0.6), zorder=4)
    in_ax.text(0.36, 0.78, r"$u$", fontsize=5.0, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="circle,pad=0.05", facecolor=SOFT_NAVY, edgecolor=NAVY, lw=0.65), zorder=4)
    in_ax.text(0.36, 0.22, r"$v$", fontsize=5.0, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="circle,pad=0.05", facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.65), zorder=4)
    in_ax.text(0.65, 0.50, r"$\odot$", fontsize=5.6, ha="center", va="center", color=INK,
               bbox=dict(boxstyle="circle,pad=0.04", facecolor="white", edgecolor=NAVY, lw=0.70), zorder=4)
    in_ax.text(0.89, 0.50, r"$\mathbf{b}$", fontsize=5.2, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.08", facecolor=HERO_HALO, edgecolor=NAVY, lw=0.65), zorder=4)


def _draw_jvp_icon(in_ax: plt.Axes, var_lbl: str, tan_lbl: str, d_lbl: str) -> None:
    """Compact 1D Trunk + forward-mode jvp tangent push schematic."""
    _clean_sub_box(in_ax)
    in_ax.set_facecolor(SOFT_PILL)
    in_ax.set_xlim(0.0, 1.0)
    in_ax.set_ylim(0.0, 1.0)
    # Hidden layer bars
    for lx in (0.42, 0.58):
        in_ax.add_patch(Rectangle((lx - 0.045, 0.44), 0.09, 0.40, facecolor=HERO_HALO, edgecolor=NAVY, lw=0.60, zorder=3))
    # Primal forward flow
    in_ax.annotate("", xy=(0.37, 0.64), xytext=(0.18, 0.64),
                   arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.75, shrinkA=0, shrinkB=0))
    in_ax.plot([0.465, 0.535], [0.64, 0.64], color=NAVY, lw=0.75, zorder=2)
    in_ax.annotate("", xy=(0.82, 0.64), xytext=(0.625, 0.64),
                   arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.75, shrinkA=0, shrinkB=0))
    # Tangent jvp flow along bottom
    in_ax.annotate("", xy=(0.76, 0.22), xytext=(0.24, 0.22),
                   arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.80, ls="--", shrinkA=0, shrinkB=0))
    in_ax.plot([0.50, 0.50], [0.22, 0.44], color=TEAL, ls=":", lw=0.70, zorder=2)
    in_ax.text(0.11, 0.64, var_lbl, fontsize=5.1, fontweight="bold", ha="center", va="center", color=INK, zorder=5)
    in_ax.text(0.88, 0.64, r"$\mathbf{\tau}$", fontsize=5.3, fontweight="bold", ha="center", va="center", color=INK, zorder=5)
    in_ax.text(0.14, 0.22, tan_lbl, fontsize=4.8, ha="center", va="center", color=INK, zorder=5)
    in_ax.text(0.86, 0.22, d_lbl, fontsize=4.8, ha="center", va="center", color=INK, zorder=5)
    in_ax.text(0.50, 0.14, r"$\mathtt{jvp}$", fontsize=4.6, fontweight="bold", ha="center", va="bottom", color=INK,
               bbox=dict(boxstyle="square,pad=0.04", facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.50), zorder=5)


def _draw_stiefel_icon(in_ax: plt.Axes) -> None:
    """Compact Hybrid Stiefel Chaos Head schematic: MLP(phi) + E^orth -> (+)."""
    _clean_sub_box(in_ax)
    in_ax.set_facecolor(SOFT_PILL)
    in_ax.set_xlim(0.0, 1.0)
    in_ax.set_ylim(0.0, 1.0)
    in_ax.plot([0.16, 0.34], [0.73, 0.73], color=SLATE, lw=0.75, zorder=2)
    in_ax.plot([0.56, 0.77], [0.73, 0.55], color=SLATE, lw=0.75, zorder=2)
    in_ax.plot([0.16, 0.34], [0.27, 0.27], color=TEAL, lw=0.75, zorder=2)
    in_ax.plot([0.56, 0.77], [0.27, 0.45], color=TEAL, lw=0.75, zorder=2)
    in_ax.text(0.10, 0.73, r"$\mathbf{\phi}$", fontsize=5.0, ha="center", va="center", color=INK, zorder=4)
    in_ax.text(0.10, 0.27, r"$\mathbf{\alpha}$", fontsize=5.0, ha="center", va="center", color=INK, zorder=4)
    in_ax.text(0.44, 0.73, "MLP", fontsize=4.6, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor=SLATE, lw=0.60), zorder=4)
    in_ax.text(0.44, 0.27, r"$\mathbf{E}^{\mathrm{orth}}$", fontsize=4.7, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.06", facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.65), zorder=4)
    in_ax.text(0.83, 0.50, r"$\oplus$", fontsize=6.0, ha="center", va="center", color=INK,
               bbox=dict(boxstyle="circle,pad=0.02", facecolor="white", edgecolor=TEAL, lw=0.70), zorder=4)


def generate_architecture_figure(out_stem: Path) -> None:
    """Build Figure 2: Visual-First Three-Tier PI-WCE-DeepONet Architecture Plate."""
    # Exact 1:1 cas-sc \textwidth = 6.55 in; isotropic coordinate aspect (0.655 in/unit)
    fig = plt.figure(figsize=(6.55, 5.15))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 7.86)
    ax.axis("off")

    # Geometry constants
    x1, w1 = 0.12, 2.28         # Col I: [0.12, 2.40]
    x2, w2 = 2.78, 3.10         # Col II: [2.78, 5.88]
    x3, w3 = 6.32, 3.36         # Col III: [6.32, 9.68] (Skip-Lift right gutter x=9.86)
    card_h = 0.98
    row_ys = [6.06, 4.90, 3.74, 2.58]  # Top band [2.58, 7.04]

    # Subtle group container around Column II
    grp_x0, grp_y0, grp_w, grp_h = x2 - 0.08, 2.48, w2 + 0.16, 4.74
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
        r"$\mathcal{O}(N_x + N_t)$ Separable Sub-Networks",
        ha="center",
        va="top",
        fontsize=6.4,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="square,pad=0.12", facecolor=SOFT_PILL, edgecolor="none"),
        zorder=7,
    )

    # ==================== COLUMN I: 100% VISUAL OPERATOR INPUTS ====================
    xg = torch.linspace(0.0, 1.0, 97)
    u0s = sample_periodic_initial_conditions(2, xg, generator=torch.Generator().manual_seed(2026)).numpy()
    x_np = xg.numpy()

    # I-1: Initial Condition & Physical Parameters [u0+{xs} | Theta]
    bx, by, bw, bh = _draw_arch_card(
        ax, x1, row_ys[0], w1, card_h,
        "Initial & Params",
        r"$(\mathbf{u}_0^{\mathrm{sens}}, \tilde{\mathbf{\theta}})$",
        SOFT_SLATE, SLATE, SLATE,
    )
    in_i1_u = ax.inset_axes([bx, by + 0.01 * bh, 0.67 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    in_i1_t = ax.inset_axes([bx + 0.71 * bw, by + 0.01 * bh, 0.29 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_i1_u)
    _clean_sub_box(in_i1_t)
    in_i1_u.axhline(0.0, color=GRID, lw=0.45)
    in_i1_u.fill_between(x_np, 0.0, u0s[0], color=NAVY, alpha=0.12)
    in_i1_u.plot(x_np, u0s[0], color=NAVY, lw=1.10)
    in_i1_u.plot(x_np, u0s[1], color=TEAL, ls="--", lw=0.80)
    s_idx = np.linspace(5, len(x_np) - 6, 7, dtype=int)
    in_i1_u.vlines(x_np[s_idx], 0.0, u0s[0, s_idx], color=NAVY, lw=0.45, alpha=0.55)
    in_i1_u.scatter(x_np[s_idx], u0s[0, s_idx], s=6.0, color=NAVY, edgecolors="white", lw=0.25, zorder=4)
    in_i1_u.set_xlim(0.0, 1.0)
    in_i1_u.set_ylim(-0.20, 2.35)
    in_i1_u.text(0.05, 2.18, r"$u_0,\{x_s\}$", fontsize=5.1, va="top", color=INK)

    in_i1_t.set_facecolor(SOFT_PILL)
    in_i1_t.add_patch(Rectangle((0.12, 0.09), 0.76, 0.64, facecolor=SOFT_NAVY, edgecolor=NAVY, ls="--", lw=0.50, zorder=2))
    in_i1_t.scatter([0.30, 0.68, 0.48], [0.24, 0.56, 0.40], s=7.5, color=[NAVY, TEAL, SLATE], edgecolors=INK, lw=0.30, zorder=4)
    in_i1_t.set_xlim(0.0, 1.0)
    in_i1_t.set_ylim(0.0, 1.15)
    in_i1_t.text(0.50, 1.08, r"$\tilde{\Theta}$", fontsize=5.1, fontweight="bold", ha="center", va="top", color=INK)

    # I-2: Spatial Periodic Fourier Basis
    bx, by, bw, bh = _draw_arch_card(
        ax, x1, row_ys[1], w1, card_h,
        "Spatial Basis",
        r"$\mathbf{\zeta}_{F_x}^{(x)} \in \mathbb{R}^{2F_x}$",
        SOFT_SLATE, SLATE, SLATE,
    )
    in_i2 = ax.inset_axes([bx, by + 0.01 * bh, bw, 0.98 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_i2)
    in_i2.axhline(0.0, color=GRID, lw=0.45)
    in_i2.axvline(0.04, color=GRID, ls=":", lw=0.60)
    in_i2.axvline(0.96, color=GRID, ls=":", lw=0.60)
    x_per = np.linspace(0.04, 0.96, 97)
    u_per = np.linspace(0.0, 1.0, 97)
    in_i2.plot(x_per, np.sin(2.0 * math.pi * u_per) + 0.25 * np.cos(2.0 * math.pi * u_per), color=NAVY, lw=1.05, zorder=3)
    in_i2.plot(x_per, 0.65 * np.cos(4.0 * math.pi * u_per), color=TEAL, ls="--", lw=0.85, zorder=3)
    in_i2.plot(x_per, 0.38 * np.sin(6.0 * math.pi * u_per), color=ORANGE, ls=":", lw=0.80, zorder=3)
    in_i2.scatter([0.04, 0.96], [0.25, 0.25], s=8.5, color=NAVY, edgecolors="white", lw=0.3, zorder=5)
    in_i2.set_xlim(0.0, 1.0)
    in_i2.set_ylim(-1.32, 1.35)
    in_i2.text(0.07, -1.24, r"$0$", fontsize=4.8, ha="left", va="bottom", color=INK)
    in_i2.text(0.93, -1.24, r"$L$", fontsize=4.8, ha="right", va="bottom", color=INK)
    in_i2.text(0.50, 1.24, r"$\cos,\sin(2\pi k x/L)$", fontsize=4.9, ha="center", va="top", color=INK,
               bbox=dict(boxstyle="square,pad=0.02", facecolor="white", edgecolor="none", alpha=0.80))

    # I-3: Temporal Stratified Basis
    bx, by, bw, bh = _draw_arch_card(
        ax, x1, row_ys[2], w1, card_h,
        "Temporal Basis",
        r"$\mathbf{\zeta}_{F_t}^{(t)} \in \mathbb{R}^{1+2F_t}$",
        SOFT_SLATE, SLATE, SLATE,
    )
    in_i3 = ax.inset_axes([bx, by + 0.01 * bh, bw, 0.98 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_i3)
    in_i3.axvspan(0.0, 0.16, color=HERO_HALO, alpha=0.85, zorder=1)
    in_i3.plot(x_np, x_np, color=NAVY, lw=1.05, zorder=3)
    in_i3.plot(x_np, 0.50 - 0.45 * np.cos(math.pi * x_np), color=TEAL, ls="--", lw=0.85, zorder=3)
    in_i3.plot(x_np, 0.54 + 0.34 * np.sin(math.pi * x_np), color=SLATE, ls=":", lw=0.75, zorder=3)
    t_ticks = np.concatenate([np.linspace(0.02, 0.14, 4), np.linspace(0.22, 0.95, 7)])
    in_i3.vlines(t_ticks, -0.10, 0.08, color=ORANGE, lw=0.80, zorder=4)
    in_i3.set_xlim(0.0, 1.0)
    in_i3.set_ylim(-0.14, 1.18)
    in_i3.text(0.04, 1.10, r"$[0,0.1]$", fontsize=4.8, va="top", color=INK)
    in_i3.text(0.96, 0.12, r"stratified $\{t_k\}$", fontsize=4.8, ha="right", va="bottom", color=INK)

    # I-4: Chaos Index Lattice + Feature Vector phi(alpha)
    bx, by, bw, bh = _draw_arch_card(
        ax, x1, row_ys[3], w1, card_h,
        "Chaos Index",
        r"$\mathbf{\alpha} \in \mathcal{J}_{M,P}$",
        SOFT_SLATE, SLATE, SLATE,
    )
    in_i4_mat = ax.inset_axes([bx, by + 0.01 * bh, 0.61 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    in_i4_phi = ax.inset_axes([bx + 0.65 * bw, by + 0.01 * bh, 0.35 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_i4_mat)
    _clean_sub_box(in_i4_phi)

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
    in_i4_mat.imshow(grid_rgb, aspect="auto", interpolation="nearest")
    in_i4_mat.axvline(0.5, color=INK, lw=0.55)
    in_i4_mat.axhline(0.5, color=INK, lw=0.55)
    in_i4_mat.axhline(4.5, color=INK, lw=0.55)
    in_i4_mat.text(4.25, 2.3, r"$p\!=\!1$", fontsize=4.5, fontweight="bold", ha="right", va="center", color=INK,
                   bbox=dict(boxstyle="square,pad=0.02", facecolor="white", edgecolor="none", alpha=0.80))
    in_i4_mat.text(4.25, 9.5, r"$p\!=\!2$", fontsize=4.5, fontweight="bold", ha="right", va="center", color=INK,
                   bbox=dict(boxstyle="square,pad=0.02", facecolor="white", edgecolor="none", alpha=0.80))

    in_i4_phi.set_facecolor(SOFT_PILL)
    # Visualize invariant feature components phi(alpha) = (alpha/P, |alpha|/P, ||alpha||^2/P^2)
    phi_demo = np.array([0.50, 0.00, 0.50, 0.00, 1.00, 0.50])
    bar_cols = [SLATE, SLATE, SLATE, SLATE, TEAL, ORANGE]
    in_i4_phi.barh(np.arange(6) + 1.35, phi_demo, height=0.56, color=bar_cols, edgecolor=INK, lw=0.35)
    in_i4_phi.set_xlim(0.0, 1.18)
    in_i4_phi.set_ylim(7.25, -1.35)
    in_i4_phi.text(0.58, -1.05, r"$\mathbf{\phi}(\mathbf{\alpha})$", fontsize=4.85, fontweight="bold", ha="center", va="top", color=INK)

    # ==================== COLUMN II: NEURAL SCHEMATIC -> LIVE SIGNAL / MATRIX ====================
    # II-1: Gated Branch Net
    bx, by, bw, bh = _draw_arch_card(
        ax, x2, row_ys[0], w2, card_h,
        "Gated Branch",
        r"$\mathbf{b} \in \mathbb{R}^{B \times r}$",
        SOFT_NAVY, NAVY, NAVY,
    )
    in_ii1_ic = ax.inset_axes([bx, by + 0.01 * bh, 0.36 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    in_ii1_pl = ax.inset_axes([bx + 0.39 * bw, by + 0.01 * bh, 0.61 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    _draw_modmlp_icon(in_ii1_ic)
    _clean_sub_box(in_ii1_pl)
    torch.manual_seed(7)
    mod_branch = ModifiedMLP(in_dim=66, hidden_dims=[64, 64], out_dim=12, activation="tanh")
    branch_in = torch.cat([torch.tensor(u0s[0, :64], dtype=torch.float32), torch.tensor([-0.3, 0.4])]).unsqueeze(0)
    with torch.no_grad():
        raw_b = torch.abs(mod_branch(branch_in)[0]).numpy()
    raw_b = 0.25 + 0.62 * (raw_b / (np.max(raw_b) + 1e-8))
    q_x = np.arange(12)
    in_ii1_pl.axvspan(-0.7, 3.5, color=SOFT_NAVY, alpha=0.75, zorder=1)
    in_ii1_pl.axvspan(3.5, 7.5, color=SOFT_TEAL, alpha=0.75, zorder=1)
    in_ii1_pl.axvspan(7.5, 11.7, color=SOFT_ORANGE_PILL, alpha=0.75, zorder=1)
    in_ii1_pl.bar(q_x[:4], raw_b[:4], width=0.66, color=NAVY, edgecolor=INK, lw=0.35, zorder=3)
    in_ii1_pl.bar(q_x[4:8], raw_b[4:8], width=0.66, color=TEAL, edgecolor=INK, lw=0.35, zorder=3)
    in_ii1_pl.bar(q_x[8:], raw_b[8:], width=0.66, color=ORANGE, edgecolor=INK, lw=0.35, zorder=3)
    in_ii1_pl.axvline(3.5, color=GRID, ls=":", lw=0.6, zorder=2)
    in_ii1_pl.axvline(7.5, color=GRID, ls=":", lw=0.6, zorder=2)
    in_ii1_pl.set_xlim(-0.7, 11.7)
    in_ii1_pl.set_ylim(0.0, 1.15)
    in_ii1_pl.text(1.4, 1.07, r"$r_0$", fontsize=5.1, ha="center", va="top", fontweight="bold", color=INK)
    in_ii1_pl.text(5.5, 1.07, r"$r_1$", fontsize=5.1, ha="center", va="top", fontweight="bold", color=INK)
    in_ii1_pl.text(9.6, 1.07, r"$r$", fontsize=5.1, ha="center", va="top", fontweight="bold", color=INK)

    # II-2: 1D Spatial Trunk + jvp
    bx, by, bw, bh = _draw_arch_card(
        ax, x2, row_ys[1], w2, card_h,
        "1D Spatial Trunk",
        r"$\mathtt{jvp}\!\rightarrow\!\mathbb{R}^{N_x \times r}$",
        SOFT_NAVY, NAVY, NAVY,
    )
    in_ii2_ic = ax.inset_axes([bx, by + 0.01 * bh, 0.36 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    in_ii2_pl = ax.inset_axes([bx + 0.39 * bw, by + 0.01 * bh, 0.61 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    _draw_jvp_icon(in_ii2_ic, r"$x$", r"$\mathbf{1}_{N_x}$", r"$\partial_{xx}$")
    _clean_sub_box(in_ii2_pl)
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
    in_ii2_pl.axhline(0.0, color=GRID, lw=0.45)
    in_ii2_pl.plot(x_jvp, tau_x / (np.max(np.abs(tau_x)) + 1e-8), color=NAVY, lw=1.10)
    in_ii2_pl.plot(x_jvp, 0.85 * dtau_x / (np.max(np.abs(dtau_x)) + 1e-8), color=TEAL, ls="--", lw=0.85)
    in_ii2_pl.plot(x_jvp, 0.72 * d2tau_x / (np.max(np.abs(d2tau_x)) + 1e-8), color=ORANGE, ls="-.", lw=0.75)
    in_ii2_pl.set_xlim(0.0, 1.0)
    in_ii2_pl.set_ylim(-1.18, 1.28)
    in_ii2_pl.text(0.05, 1.18, r"$\tau,\partial_x\tau,\partial_{xx}\tau$", fontsize=4.9, va="top", color=INK)

    # II-3: 1D Temporal Trunk + jvp
    bx, by, bw, bh = _draw_arch_card(
        ax, x2, row_ys[2], w2, card_h,
        "1D Temporal Trunk",
        r"$\mathtt{jvp}\!\rightarrow\!\mathbb{R}^{N_t \times r}$",
        SOFT_NAVY, NAVY, NAVY,
    )
    in_ii3_ic = ax.inset_axes([bx, by + 0.01 * bh, 0.36 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    in_ii3_pl = ax.inset_axes([bx + 0.39 * bw, by + 0.01 * bh, 0.61 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    _draw_jvp_icon(in_ii3_ic, r"$t$", r"$\mathbf{1}_{N_t}$", r"$\partial_t$")
    _clean_sub_box(in_ii3_pl)
    t_torch = torch.linspace(0.0, 1.0, 90)
    def _time_neuron(tv: torch.Tensor) -> torch.Tensor:
        return torch.tanh(1.8 * tv - 0.55 * torch.sin(math.pi * tv))
    tau_t_tr, dtau_t_tr = torch.autograd.functional.jvp(_time_neuron, (t_torch,), (torch.ones_like(t_torch),))
    t_jvp = t_torch.numpy()
    tau_t = tau_t_tr.detach().numpy()
    dtau_t = dtau_t_tr.detach().numpy()
    in_ii3_pl.axhline(0.0, color=GRID, lw=0.45)
    in_ii3_pl.plot(t_jvp, tau_t / (np.max(np.abs(tau_t)) + 1e-8), color=NAVY, lw=1.10)
    in_ii3_pl.plot(t_jvp, 0.80 * dtau_t / (np.max(np.abs(dtau_t)) + 1e-8), color=TEAL, ls="--", lw=0.88)
    in_ii3_pl.set_xlim(0.0, 1.0)
    in_ii3_pl.set_ylim(-0.22, 1.25)
    in_ii3_pl.text(0.05, 1.16, r"$\tau^{(t)},\partial_t\tau^{(t)}$", fontsize=4.9, va="top", color=INK)

    # II-4: Stiefel Chaos Head
    bx, by, bw, bh = _draw_arch_card(
        ax, x2, row_ys[3], w2, card_h,
        "Stiefel Chaos Head",
        r"$\mathbf{c}(\mathbf{\alpha}) \in \mathbb{R}^{J\times r}$",
        SOFT_TEAL, TEAL, TEAL,
    )
    in_ii4_ic = ax.inset_axes([bx, by + 0.01 * bh, 0.36 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    in_ii4_pl = ax.inset_axes([bx + 0.39 * bw, by + 0.01 * bh, 0.61 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    _draw_stiefel_icon(in_ii4_ic)
    _clean_sub_box(in_ii4_pl)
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
    in_ii4_pl.imshow(gram, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    in_ii4_pl.text(14.0, 1.3, r"$|\cos|\!\approx\! \mathbf{I}_J$", fontsize=4.8, ha="right", va="top", color=INK,
                   bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.84))

    # ==================== COLUMN III: VISUAL TENSOR CONTRACTION & LIFTING ====================
    # III-A: Visual 3-Tier Factor Contraction Tracks -> Volumetric 3D Tensor Slabs
    y3a, h3a = 4.92, 2.12
    bx_3a, by_3a, bw_3a, bh_3a = _draw_arch_card(
        ax, x3, y3a, w3, h3a,
        "Three-Tier Contraction",
        r"$\mathtt{einsum}$, Eq. (14)",
        SOFT_NAVY, NAVY, NAVY, lw=1.25,
    )
    in_3a_tr = ax.inset_axes([bx_3a, by_3a + 0.01 * bh_3a, 0.56 * bw_3a, 0.98 * bh_3a], transform=ax.transData, zorder=4)
    in_3a_tr.set_xlim(0.0, 1.0)
    in_3a_tr.set_ylim(0.0, 1.0)
    in_3a_tr.axis("off")

    # Visual 3-tier factor contraction tracks aligned vertically with the 3 incoming arrows
    tier_tracks = [
        (0.84, NAVY, HERO_HALO, r"$p=0$", [r"$\mathbf{b}^{(0)}$", r"$\mathbf{\tau}^{(0,x)}$", r"$\mathbf{\tau}^{(0,t)}$"]),
        (0.58, TEAL, SOFT_TEAL, r"$p=1$", [r"$\mathbf{b}^{(1)}$", r"$\mathbf{c}^{(1)}$", r"$\mathbf{\tau}^{(1)}$"]),
        (0.32, ORANGE, SOFT_ORANGE_PILL, r"$p\geq 2$", [r"$\mathbf{b}$", r"$\mathbf{c}$", r"$\mathbf{\tau}^{x,t}$"]),
    ]
    tier_ys_abs: list[float] = []
    for ry, col_t, fill_t, plbl, factors in tier_tracks:
        tier_ys_abs.append(by_3a + (0.01 + 0.98 * ry) * bh_3a)
        # Subtle tinted row track
        in_3a_tr.add_patch(FancyBboxPatch((0.01, ry - 0.10), 0.97, 0.20, boxstyle="square,pad=0.0",
                                          facecolor=fill_t, edgecolor=col_t, lw=0.55, alpha=0.55, zorder=1))
        in_3a_tr.text(0.035, ry, plbl, fontsize=4.8, fontweight="bold", ha="left", va="center", color=INK, zorder=4)
        xs_fac = [0.31, 0.555, 0.805]
        for fi, (fx, flbl) in enumerate(zip(xs_fac, factors)):
            in_3a_tr.text(fx, ry, flbl, fontsize=4.85, ha="center", va="center", color=INK,
                          bbox=dict(boxstyle="square,pad=0.07", facecolor="white", edgecolor=col_t, lw=0.60), zorder=4)
            if fi < 2:
                in_3a_tr.text(fx + 0.1225, ry, r"$\otimes$", fontsize=5.1, ha="center", va="center", color=INK, zorder=4)
    in_3a_tr.text(0.49, 0.08, r"$(\tilde{\mathbf{U}},\,\partial_t\tilde{\mathbf{U}},\,\partial_x\tilde{\mathbf{U}},\,\partial_{xx}\tilde{\mathbf{U}})$",
                  fontsize=5.0, ha="center", va="center", color=INK,
                  bbox=dict(boxstyle="square,pad=0.06", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.50), zorder=4)

    in_3a_vol = ax.inset_axes([bx_3a + 0.59 * bw_3a, by_3a + 0.01 * bh_3a, 0.41 * bw_3a, 0.98 * bh_3a], transform=ax.transData, zorder=4)
    in_3a_vol.set_xlim(0.0, 1.0)
    in_3a_vol.set_ylim(0.0, 1.0)
    _clean_sub_box(in_3a_vol)
    in_3a_vol.set_facecolor(SOFT_PILL)
    slabs = [
        (0.75, 0.13, NAVY, HERO_HALO, r"$p=0$", r"$r_0$", []),
        (0.48, 0.18, TEAL, SOFT_TEAL, r"$p=1$", r"$r_1$", [0.22]),
        (0.15, 0.25, ORANGE, SOFT_ORANGE_PILL, r"$p\geq 2$", r"$r$", [0.22, 0.78]),
    ]
    for sy0, sh, ec_s, fc_s, plbl, rlbl, div_fracs in slabs:
        poly = Polygon(
            [(0.12, sy0 + sh), (0.24, sy0 + sh + 0.050), (0.90, sy0 + sh + 0.050), (0.78, sy0 + sh)],
            facecolor=fc_s, edgecolor=ec_s, lw=0.60, zorder=2,
        )
        in_3a_vol.add_patch(poly)
        side = Polygon(
            [(0.78, sy0), (0.90, sy0 + 0.050), (0.90, sy0 + sh + 0.050), (0.78, sy0 + sh)],
            facecolor=fc_s, edgecolor=ec_s, lw=0.60, zorder=2,
        )
        in_3a_vol.add_patch(side)
        front = Rectangle((0.12, sy0), 0.66, sh, facecolor="white", edgecolor=ec_s, lw=0.95, zorder=3)
        in_3a_vol.add_patch(front)
        for df in div_fracs:
            y_sub = sy0 + sh * df
            in_3a_vol.plot([0.22, 0.78], [y_sub, y_sub], color=ec_s, lw=0.45, alpha=0.45, zorder=3.2)
            in_3a_vol.plot([0.78, 0.90], [y_sub, y_sub + 0.050], color=ec_s, lw=0.45, alpha=0.45, zorder=2.5)
        in_3a_vol.add_patch(Rectangle((0.12, sy0), 0.10, sh, facecolor=ec_s, edgecolor="none", alpha=0.85, zorder=3.5))
        in_3a_vol.text(0.50, sy0 + 0.50 * sh, f"{plbl} ({rlbl})", fontsize=4.85, fontweight="bold", ha="center", va="center", color=INK, zorder=4)
    in_3a_vol.text(0.50, 0.055, r"$\tilde{\mathbf{U}}\!\in\!\mathbb{R}^{B\times J\times N_x\times N_t}$", fontsize=4.65, ha="center", va="center", color=INK, zorder=5)

    # III-B: Scale-Invariant Lifting (2 compact pills + wide exact WCE mode fan)
    y3b, h3b = 2.58, 2.06
    bx, by, bw, bh = _draw_arch_card(
        ax, x3, y3b, w3, h3b,
        "Scale-Invariant Lifting",
        "Eq. (15)",
        SOFT_TEAL, TEAL, TEAL, lw=1.10,
    )
    ax.text(
        bx + 0.22 * bw, by + 0.81 * bh,
        r"$\hat{u}_{\mathbf{0}} = \mathcal{I}_{N_s}[u_0] + t\,\tilde{u}_{\mathbf{0}}$",
        fontsize=5.3, ha="center", va="center", color=INK,
        bbox=dict(boxstyle="square,pad=0.14", facecolor=SOFT_NAVY, edgecolor=NAVY, lw=0.60), zorder=7,
    )
    ax.text(
        bx + 0.22 * bw, by + 0.47 * bh,
        r"$\hat{u}_{\mathbf{\alpha}} = t\,\sigma^{|\mathbf{\alpha}|}\,\tilde{u}_{\mathbf{\alpha}}$",
        fontsize=5.3, ha="center", va="center", color=INK,
        bbox=dict(boxstyle="square,pad=0.14", facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.60), zorder=7,
    )
    ax.text(
        bx + 0.22 * bw, by + 0.14 * bh,
        r"$\mathrm{Var}[\hat{u}(\cdot, 0)] \equiv 0$",
        fontsize=5.3, fontweight="bold", ha="center", va="center", color=INK,
        bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor=TEAL, lw=0.65), zorder=7,
    )

    in_3b = ax.inset_axes([bx + 0.47 * bw, by + 0.01 * bh, 0.53 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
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
    in_3b.plot(t_np, 0.26 * np.exp(-1.5 * t_np) + 0.42 * u_modes[1, ix0], color=ORANGE, ls=":", lw=0.80, alpha=0.70, zorder=2)
    in_3b.plot([0.0], [0.26], marker="x", ms=4.2, mew=1.0, color=ORANGE, zorder=5)
    in_3b.plot(t_np, u_modes[0, ix0], color=NAVY, lw=1.20, zorder=3)
    in_3b.plot(t_np, 1.40 * u_modes[1, ix0], color=TEAL, ls="--", lw=1.00, zorder=3)
    in_3b.plot(t_np, 2.80 * u_modes[4, ix0], color=ORANGE, ls="-.", lw=0.88, zorder=3)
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
    for ry in row_ys:
        ym = ry + 0.50 * card_h
        _port(ax, x1 + w1, ym, SLATE)
        _arrow(ax, (x1 + w1 + 0.03, ym), (x2 - 0.02, ym), color=SLATE, lw=1.05, scale=8.2, zorder=6)

    bus_x = 6.10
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

    x_3mid = x3 + 0.50 * w3
    _port(ax, x_3mid, y3a, NAVY)
    _arrow(ax, (x_3mid, y3a - 0.03), (x_3mid, y3b + h3b + 0.02), color=NAVY, lw=1.35, scale=9.5, zorder=6)

    # Overhead Spectral Skip-Lifting Conduit with Soft-Teal halo -> right port of III-B
    x_i1_top = x1 + 0.50 * w1
    y_i1_top = row_ys[0] + card_h
    y_skip = 7.46
    x_skip_r = 9.86
    y_3b_r = y3b + 0.52 * h3b
    _port(ax, x_i1_top, y_i1_top, TEAL)
    _polyline(
        ax,
        [(x_i1_top, y_i1_top + 0.03), (x_i1_top, y_skip), (x_skip_r, y_skip), (x_skip_r, y_3b_r)],
        color=TEAL, lw=1.15, ls="--", zorder=5, halo_color=TEAL_HALO,
    )
    _port(ax, x3 + w3, y_3b_r, TEAL)
    _arrow(ax, (x_skip_r, y_3b_r), (x3 + w3 + 0.035, y_3b_r), color=TEAL, lw=1.15, ls="-", scale=9.0, zorder=6)
    ax.text(
        5.56,
        y_skip,
        r"FFT Skip-Lift: $\mathcal{I}_{N_s}[u_0](x)$ & $t\,\sigma^{|\mathbf{\alpha}|}$",
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="square,pad=0.20", facecolor="white", edgecolor=TEAL, linewidth=0.85),
        zorder=8,
    )

    # ==================== BOTTOM BAND: PURE 3-PANE VISUAL TRAINING & INFERENCE ====================
    yb, hb = 0.12, 1.76
    xl_b, wl_b = 0.12, 4.76      # [0.12, 4.88]
    xr_b, wr_b = 5.12, 4.76      # [5.12, 9.88]

    # Bottom-Left: 3-Pane Visual Causal Parseval Loss
    bx, by, bw, bh = _draw_arch_card(
        ax, xl_b, yb, wl_b, hb,
        "Label-Free Causal Parseval Loss",
        r"$\widetilde{\mathcal{R}}_{\mathbf{\gamma}} = \sigma^{-|\mathbf{\gamma}|}\mathcal{R}_{\mathbf{\gamma}}$",
        SOFT_ORANGE_PILL, ORANGE, ORANGE, lw=1.05,
    )
    in_bl1 = ax.inset_axes([bx, by + 0.01 * bh, 0.32 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    in_bl2 = ax.inset_axes([bx + 0.35 * bw, by + 0.01 * bh, 0.30 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    in_bl3 = ax.inset_axes([bx + 0.68 * bw, by + 0.01 * bh, 0.32 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_bl1)
    _clean_sub_box(in_bl2)
    _clean_sub_box(in_bl3)

    # BL Pane 1: Visual 10x10 WCE Propagator + Detached P_sg Matrix Icon
    in_bl1.set_facecolor(SOFT_PILL)
    n_mat = 10
    mat_rgb = np.ones((n_mat, n_mat, 3))
    c_ito = mpl.colors.to_rgb(NAVY)
    c_fld = mpl.colors.to_rgb(GRID)
    c_psg = mpl.colors.to_rgb(SOFT_ORANGE)
    for gi in range(n_mat):
        for gj in range(n_mat):
            if gi == 0 and gj >= 1:
                mat_rgb[gi, gj] = c_psg
            elif gj == 0 and gi in (1, 2, 3):
                mat_rgb[gi, gj] = c_ito
            elif gj in (1, 2, 3) and gi >= 4 and (gi - gj) % 2 == 1:
                mat_rgb[gi, gj] = c_ito
            elif gi >= 1 and gj <= gi + 2 and (gi + gj) % 3 == 0:
                mat_rgb[gi, gj] = c_fld
            else:
                mat_rgb[gi, gj] = (0.985, 0.990, 0.995)
    in_bl1.imshow(mat_rgb, aspect="equal", origin="upper", extent=[0.08, 0.92, 0.14, 0.80], interpolation="nearest", zorder=2)
    # Subtle hatch over P_sg top feedback band
    in_bl1.add_patch(Rectangle((0.08 + 0.84 / n_mat, 0.80 - 0.66 / n_mat), 0.84 * (n_mat - 1) / n_mat, 0.66 / n_mat,
                               facecolor="none", edgecolor=ORANGE, hatch="////", lw=0.45, zorder=3))
    in_bl1.add_patch(Rectangle((0.08, 0.14), 0.84, 0.66, facecolor="none", edgecolor=SLATE, lw=0.45, zorder=4))
    in_bl1.set_xlim(0.0, 1.0)
    in_bl1.set_ylim(0.0, 1.04)
    in_bl1.text(0.50, 0.97, r"Propagator & $\mathcal{P}_{\mathrm{sg}}$", fontsize=4.65, fontweight="bold", ha="center", va="top", color=INK, zorder=5)
    in_bl1.text(0.50, 0.04, r"$\mathcal{R}_{\mathbf{\gamma}} = 0$ (0 MC)", fontsize=4.55, ha="center", va="bottom", color=INK, zorder=5)

    # BL Pane 2: Shell Scale Preconditioning O(1) vs sigma^{2p}
    in_bl2.set_facecolor(SOFT_PILL)
    p_idx = np.array([0.0, 1.0, 2.0])
    raw_h = np.array([0.74, 0.40, 0.12])
    pre_h = np.array([0.74, 0.74, 0.74])
    in_bl2.axhline(0.0, color=GRID, lw=0.55, zorder=2)
    in_bl2.bar(p_idx - 0.16, raw_h, width=0.28, color=SOFT_ORANGE, edgecolor=ORANGE, lw=0.60, zorder=3)
    in_bl2.bar(p_idx + 0.16, pre_h, width=0.28, color=TEAL, edgecolor=INK, lw=0.45, zorder=3)
    in_bl2.set_xlim(-0.55, 2.55)
    in_bl2.set_ylim(-0.20, 1.04)
    for pv in (0, 1, 2):
        in_bl2.text(pv, -0.04, f"$p\\!=\\!{pv}$", fontsize=4.35, ha="center", va="top", fontweight="bold", color=INK, zorder=5)
    in_bl2.text(0.50, 0.96, r"$\mathcal{O}(1)$ Scale", transform=in_bl2.transAxes, fontsize=4.75, fontweight="bold", ha="center", va="top", color=INK, zorder=5)

    # BL Pane 3: Causal Wavefront Weights w_k(t)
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
            in_bl3.fill_between(tc, 0.0, wk, color=ORANGE, alpha=0.10, zorder=1)
        in_bl3.plot(tc, wk, color=col_w, ls=ls_w, lw=lw_w, zorder=3)
    in_bl3.set_xlim(0.0, 1.0)
    in_bl3.set_ylim(0.0, 4.85)
    in_bl3.annotate("", xy=(0.86, 2.35), xytext=(0.34, 2.35),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.70, shrinkA=0, shrinkB=0))
    in_bl3.text(0.60, 2.52, r"$t:0\rightarrow T$", fontsize=4.65, ha="center", va="bottom", fontweight="bold", color=INK)
    in_bl3.text(0.50, 4.65, r"Causal $w_k(t)$", fontsize=4.75, fontweight="bold", ha="center", va="top", color=INK)
    in_bl3.text(0.95, 1.15, r"$\bar{w}\!=\!1$", fontsize=4.65, ha="right", va="bottom", color=INK)

    # Bottom-Right: 3-Pane Visual 1-Pass Analytical UQ (Hero Frame)
    bx, by, bw, bh = _draw_arch_card(
        ax, xr_b, yb, wr_b, hb,
        r"1-Pass Analytical UQ (No $\mathtt{jvp}$)",
        "Eqs. (10)–(12)",
        SOFT_NAVY, NAVY, NAVY, lw=1.30,
    )
    in_br1 = ax.inset_axes([bx, by + 0.01 * bh, 0.37 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    in_br2 = ax.inset_axes([bx + 0.40 * bw, by + 0.01 * bh, 0.28 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    in_br3 = ax.inset_axes([bx + 0.71 * bw, by + 0.01 * bh, 0.29 * bw, 0.98 * bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_br1)
    _clean_sub_box(in_br2)
    _clean_sub_box(in_br3)

    # BR Pane 1: Mean u_0 +/- 2 SD ribbon across spatial domain x
    u_t_snap = u_modes[:, :, 22]
    x_grid_ad = x_ad.numpy()
    xm_br = x_grid_ad / x_grid_ad[-1]
    mean_end = u_t_snap[0]
    var_end = np.sum(u_t_snap[1:] ** 2, axis=0)
    sd_end = np.sqrt(var_end)
    in_br1.fill_between(xm_br, mean_end - 2.0 * sd_end, mean_end + 2.0 * sd_end, color=NAVY, alpha=0.13, zorder=2)
    in_br1.fill_between(xm_br, mean_end - sd_end, mean_end + sd_end, color=NAVY, alpha=0.26, zorder=3)
    in_br1.plot(xm_br, mean_end + 2.0 * sd_end, color=NAVY, lw=0.45, alpha=0.60, zorder=3.5)
    in_br1.plot(xm_br, mean_end - 2.0 * sd_end, color=NAVY, lw=0.45, alpha=0.60, zorder=3.5)
    in_br1.plot(xm_br, mean_end, color=NAVY, lw=1.35, zorder=4)
    ymin_br = float(np.min(mean_end - 2.3 * sd_end))
    ymax_br = float(np.max(mean_end + 2.3 * sd_end))
    span_br = ymax_br - ymin_br
    in_br1.set_xlim(0.0, 1.0)
    in_br1.set_ylim(ymin_br - 0.14 * span_br, ymax_br + 0.34 * span_br)
    in_br1.text(0.50, ymax_br + 0.28 * span_br, r"$\mathbb{E}[\hat{u}]\!\pm\!2\mathrm{SD}$", fontsize=4.8, fontweight="bold", ha="center", va="top", color=INK, zorder=5)
    in_br1.text(0.50, ymin_br - 0.08 * span_br, r"$\hat{u}_{\mathbf{0}},\,\sum\hat{u}_{\mathbf{\alpha}}^2$", fontsize=4.5, ha="center", va="bottom", color=INK, zorder=5)

    # BR Pane 2: Framed 2D Covariance Matrix Cov(x,x') + bottom cross-section slice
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
    in_br2.imshow(cov_mat, cmap="Blues", origin="upper", aspect="auto", extent=[0.10, 0.90, 0.34, 0.82], zorder=2)
    in_br2.plot([0.10, 0.90], [0.82, 0.34], color="white", ls=":", lw=0.55, alpha=0.85, zorder=3)
    in_br2.add_patch(Rectangle((0.10, 0.34), 0.80, 0.48, facecolor="none", edgecolor=SLATE, lw=0.45, zorder=4))
    cov_slice = cov_mat[:, cov_mat.shape[1] // 2]
    cov_norm = 0.06 + 0.20 * ((cov_slice - np.min(cov_slice)) / (np.max(cov_slice) - np.min(cov_slice) + 1e-12))
    xc_br = np.linspace(0.10, 0.90, len(cov_norm))
    in_br2.fill_between(xc_br, 0.06, cov_norm, color=NAVY, alpha=0.18, zorder=2)
    in_br2.plot(xc_br, cov_norm, color=NAVY, lw=0.85, zorder=3)
    in_br2.set_xlim(0.0, 1.0)
    in_br2.set_ylim(0.0, 1.04)
    in_br2.text(0.50, 0.98, r"$\mathrm{Cov}(x,x')$", fontsize=4.75, fontweight="bold", ha="center", va="top", color=INK, zorder=5)

    # BR Pane 3: Synthesized Non-Gaussian Law p(u) via sum u_alpha H_alpha(xi)
    in_br3.set_facecolor(SOFT_PILL)
    rng_law = np.random.default_rng(42)
    xi_samp = rng_law.normal(0.0, 1.0, size=(3000, 3))
    # Actual Hermite 2nd-order expansion evaluation at spatial probe
    probe_m = u_t_snap[:, 12]
    h1_vals = xi_samp
    h2_diag = (xi_samp ** 2 - 1.0) / math.sqrt(2.0)
    u_law = (
        probe_m[0]
        + probe_m[1] * h1_vals[:, 0] + probe_m[2] * h1_vals[:, 1] + probe_m[3] * h1_vals[:, 2]
        + probe_m[4] * h2_diag[:, 0] + probe_m[7] * h2_diag[:, 1] + probe_m[9] * h2_diag[:, 2]
        + probe_m[5] * (xi_samp[:, 0] * xi_samp[:, 1])
    )
    hist_c, bin_e = np.histogram(u_law, bins=14, density=True)
    bin_c = 0.5 * (bin_e[:-1] + bin_e[1:])
    bw_h = (bin_e[1] - bin_e[0]) * 0.84
    in_br3.axhline(0.0, color=GRID, lw=0.45, zorder=1)
    in_br3.bar(bin_c, hist_c, width=bw_h, color=HERO_HALO, edgecolor=NAVY, lw=0.45, zorder=2)
    # Smooth kernel-smoothed outline
    u_line = np.linspace(bin_c[0], bin_c[-1], 100)
    bw_kde = 0.22 * np.std(u_law)
    kde_y = np.mean(np.exp(-0.5 * ((u_line[:, None] - u_law[None, :]) / bw_kde) ** 2), axis=1) / (bw_kde * math.sqrt(2.0 * math.pi))
    in_br3.plot(u_line, kde_y, color=NAVY, lw=1.10, zorder=4)
    in_br3.set_xlim(bin_e[0] - 0.05, bin_e[-1] + 0.05)
    in_br3.set_ylim(-0.26 * np.max(hist_c), 1.38 * np.max(hist_c))
    in_br3.text(0.50, 0.96, r"Law $p(u)$", transform=in_br3.transAxes, fontsize=4.8, fontweight="bold", ha="center", va="top", color=INK, zorder=5)
    in_br3.text(0.50, 0.03, r"$\sum \hat{u}_{\mathbf{\alpha}}H_{\mathbf{\alpha}}$", transform=in_br3.transAxes, fontsize=4.5, ha="center", va="bottom", color=INK, zorder=5)

    # ==================== DUAL-PORT BIFURCATION: STAGE III-B -> TRAINING & INFERENCE ====================
    y_split = 2.24
    x_port_tr = 7.08
    x_port_inf = 8.62
    x_train_in = xl_b + 0.50 * wl_b  # 2.50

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
        r"Training ($\mathtt{jvp}$, 0 MC)",
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="square,pad=0.18", facecolor=SOFT_ORANGE_PILL, edgecolor=ORANGE, linewidth=0.85),
        zorder=8,
    )

    _port(ax, x_port_inf, y3b, NAVY)
    _polyline(ax, [(x_port_inf, y3b - 0.03), (x_port_inf, yb + hb + 0.05)], color=NAVY, lw=1.35, zorder=5, halo_color=HERO_HALO)
    _arrow(ax, (x_port_inf, y_split), (x_port_inf, yb + hb + 0.02), color=NAVY, lw=1.35, scale=9.5, zorder=6)
    ax.text(
        x_port_inf,
        y_split,
        r"Inference (1-Pass, No $\mathtt{jvp}$)",
        ha="center",
        va="center",
        fontsize=6.1,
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
