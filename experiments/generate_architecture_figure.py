"""Generate intuitive computational-graph Architecture schematic (Fig. 2) at 1:1 width."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import torch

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
    title_fs: float = 6.0,
    tag_fs: float = 5.35,
) -> tuple[float, float, float, float]:
    """Draw a clean architectural module card with shadow, twin header, and interior bounds."""
    shadow = FancyBboxPatch(
        (x0 + 0.030, y0 - 0.030),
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
        0.055,
        hdr_h,
        facecolor=accent_color,
        edgecolor="none",
        zorder=3.5,
    )
    ax.add_patch(accent)

    ax.text(
        x0 + 0.090,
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
            x0 + w - 0.055,
            y0 + h - 0.50 * hdr_h,
            right_formula,
            ha="right",
            va="center",
            fontsize=tag_fs,
            color=INK,
            zorder=7,
        )

    pad_x = 0.065
    pad_b = 0.055
    pad_t = 0.048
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
    lw: float = 1.15,
    ls: str = "-",
    zorder: int = 5,
    halo_color: str | None = None,
) -> None:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if halo_color is not None:
        ax.plot(xs, ys, color=halo_color, lw=lw * 3.0, ls="-", solid_capstyle="round", solid_joinstyle="round", zorder=zorder - 0.5)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)


def _draw_mlp_stack(
    in_ax: plt.Axes,
    x_centers: tuple[float, ...],
    y_bot: float,
    y_top: float,
    fill_col: str,
    edge_col: str,
) -> None:
    """Draw connected 3-layer MLP neural capsules inside normalized [0..1]^2 axes."""
    h_lay = y_top - y_bot
    lay_w = 0.105
    # Subtle neuron dots & dense connections
    ys_dots = np.linspace(y_bot + 0.14 * h_lay, y_top - 0.14 * h_lay, 3)
    for li in range(len(x_centers) - 1):
        xl = x_centers[li] + 0.5 * lay_w
        xr = x_centers[li + 1] - 0.5 * lay_w
        for y1 in ys_dots:
            for y2 in ys_dots:
                in_ax.plot([xl, xr], [y1, y2], color=GRID, lw=0.45, zorder=2)
    for xc in x_centers:
        in_ax.add_patch(
            FancyBboxPatch(
                (xc - 0.5 * lay_w, y_bot), lay_w, h_lay,
                boxstyle="round,pad=0.015,rounding_size=0.035",
                facecolor=fill_col, edgecolor=edge_col, lw=0.70, zorder=3,
            )
        )
        for yd in ys_dots:
            in_ax.scatter([xc], [yd], s=4.5, color=edge_col, zorder=4)


def _draw_trunk_circuit(
    in_ax: plt.Axes,
    in_sym: str,
    tan_sym: str,
    out_sym: str,
    shape_str: str,
) -> None:
    """Draw 1D Trunk MLP + forward-mode jvp tangent push + output tensor pill."""
    in_ax.set_xlim(0.0, 1.0)
    in_ax.set_ylim(0.0, 1.0)
    in_ax.axis("off")

    # Left circuit [0.00..0.54]
    in_ax.add_patch(FancyBboxPatch((0.01, 0.04), 0.53, 0.92, boxstyle="square,pad=0.0",
                                   facecolor=SOFT_PILL, edgecolor=CELL_EDGE, lw=0.60, zorder=1))
    _draw_mlp_stack(in_ax, (0.20, 0.34, 0.48), y_bot=0.38, y_top=0.88, fill_col=HERO_HALO, edge_col=NAVY)
    # Input arrow into MLP
    in_ax.annotate("", xy=(0.14, 0.63), xytext=(0.06, 0.63),
                   arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.80, shrinkA=0, shrinkB=0))
    in_ax.text(0.04, 0.63, in_sym, fontsize=5.2, fontweight="bold", ha="center", va="center", color=INK, zorder=5)

    # Bottom +jvp tangent arrow across MLP
    in_ax.annotate("", xy=(0.51, 0.19), xytext=(0.16, 0.19),
                   arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.90, ls="--", shrinkA=0, shrinkB=0))
    for xc in (0.20, 0.34, 0.48):
        in_ax.plot([xc, xc], [0.19, 0.38], color=TEAL, ls=":", lw=0.65, zorder=2)
    in_ax.text(0.09, 0.19, tan_sym, fontsize=4.8, fontweight="bold", ha="center", va="center", color=INK, zorder=5)
    in_ax.text(0.34, 0.21, r"$+\mathtt{jvp}$", fontsize=4.65, fontweight="bold", ha="center", va="bottom", color=INK,
               bbox=dict(boxstyle="square,pad=0.04", facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.50), zorder=6)

    # Connector -> Right Output Pill [0.58..0.99]
    in_ax.annotate("", xy=(0.60, 0.50), xytext=(0.54, 0.50),
                   arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.90, shrinkA=0, shrinkB=0))
    in_ax.add_patch(FancyBboxPatch((0.60, 0.14), 0.39, 0.72, boxstyle="square,pad=0.0",
                                   facecolor=SOFT_NAVY, edgecolor=NAVY, lw=0.75, zorder=2))
    in_ax.text(0.795, 0.60, out_sym, fontsize=5.1, fontweight="bold", ha="center", va="center", color=INK, zorder=5)
    in_ax.text(0.795, 0.29, shape_str, fontsize=4.8, ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor=NAVY, lw=0.40), zorder=5)


def generate_architecture_figure(out_stem: Path) -> None:
    """Build Figure 2: Intuitive 4-Stage Neural Computational Graph (6.55 x 4.25 in)."""
    # Exact 1:1 cas-sc \textwidth = 6.55 in; isotropic coordinate aspect (0.655 in/unit)
    fig = plt.figure(figsize=(6.55, 4.25))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 6.49)
    ax.axis("off")

    # Column bounds: all flush at y_bot=0.40, y_top=5.30
    x1, w1 = 0.08, 1.58         # Col 1: [0.08, 1.66]
    x2, w2 = 1.94, 2.28         # Col 2: [1.94, 4.22]
    x3, w3 = 4.54, 2.62         # Col 3: [4.54, 7.16]
    x4, w4 = 7.48, 2.44         # Col 4: [7.48, 9.92]

    # ==================== TOP STAGE BANNER RIBBON (y in [6.04, 6.38]) ====================
    banners = [
        (x1, w1, "1. Operator Inputs", SLATE, SOFT_SLATE),
        (x2, w2, "2. Separable Encoders", NAVY, SOFT_NAVY),
        (x3, w3, "3. Contraction & Hard-IC Gate", TEAL, SOFT_TEAL),
        (x4, w4, "4. Training vs. Inference", ORANGE, SOFT_ORANGE_PILL),
    ]
    y_ban, h_ban = 6.06, 0.30
    for bx_s, bw_s, btitle, bc_e, bc_f in banners:
        ax.add_patch(FancyBboxPatch((bx_s, y_ban), bw_s, h_ban, boxstyle="square,pad=0.0",
                                    facecolor=bc_f, edgecolor=bc_e, lw=0.85, zorder=3))
        ax.text(bx_s + 0.5 * bw_s, y_ban + 0.5 * h_ban, btitle,
                fontsize=6.0, fontweight="bold", ha="center", va="center", color=INK, zorder=5)
    for xl_b, xr_b in [(x1 + w1, x2), (x2 + w2, x3), (x3 + w3, x4)]:
        _arrow(ax, (xl_b + 0.02, y_ban + 0.5 * h_ban), (xr_b - 0.02, y_ban + 0.5 * h_ban),
               color=SLATE, lw=1.0, scale=7.8, zorder=6)

    # ==================== COLUMN 1: 1. OPERATOR INPUTS ====================
    card_h = 1.10
    row_ys = [4.20, 2.933, 1.667, 0.40]  # 4*1.10 + 3*0.167 = 4.90 -> [0.40, 5.30]

    # 1.1 Space x
    bx, by, bw, bh = _draw_arch_card(ax, x1, row_ys[0], w1, card_h, r"Space $x$", r"$[0,L)$", SOFT_SLATE, SLATE, SLATE)
    in_1a = ax.inset_axes([bx, by, 0.40 * bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_1a)
    xp = np.linspace(0.0, 1.0, 60)
    in_1a.axhline(0.0, color=GRID, lw=0.45)
    in_1a.plot(xp, np.sin(2.0 * math.pi * xp), color=NAVY, lw=1.05)
    in_1a.plot(xp, 0.65 * np.cos(4.0 * math.pi * xp), color=TEAL, ls="--", lw=0.80)
    in_1a.set_xlim(0.0, 1.0)
    in_1a.set_ylim(-1.25, 1.25)
    ax.text(bx + 0.71 * bw, by + 0.62 * bh, "Periodic\nFourier", fontsize=5.1, fontweight="bold", ha="center", va="center", color=INK, zorder=7)
    ax.text(bx + 0.71 * bw, by + 0.18 * bh, r"$\mathbf{\zeta}_{F_x}^{(x)} \in \mathbb{R}^{2F_x}$", fontsize=4.8, ha="center", va="center", color=INK,
            bbox=dict(boxstyle="square,pad=0.05", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.45), zorder=7)

    # 1.2 Time t
    bx, by, bw, bh = _draw_arch_card(ax, x1, row_ys[1], w1, card_h, r"Time $t$", r"$[0,T]$", SOFT_SLATE, SLATE, SLATE)
    in_1b = ax.inset_axes([bx, by, 0.40 * bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_1b)
    in_1b.axvspan(0.0, 0.18, color=HERO_HALO, alpha=0.85, zorder=1)
    in_1b.plot(xp, xp, color=NAVY, lw=1.05, zorder=3)
    in_1b.vlines([0.05, 0.12, 0.28, 0.50, 0.72, 0.92], -0.10, 0.12, color=ORANGE, lw=0.85, zorder=4)
    in_1b.set_xlim(0.0, 1.0)
    in_1b.set_ylim(-0.14, 1.15)
    ax.text(bx + 0.71 * bw, by + 0.62 * bh, "Stratified\nFourier", fontsize=5.1, fontweight="bold", ha="center", va="center", color=INK, zorder=7)
    ax.text(bx + 0.71 * bw, by + 0.18 * bh, r"$\mathbf{\zeta}_{F_t}^{(t)} \in \mathbb{R}^{1+2F_t}$", fontsize=4.65, ha="center", va="center", color=INK,
            bbox=dict(boxstyle="square,pad=0.05", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.45), zorder=7)

    # 1.3 Chaos Index alpha
    bx, by, bw, bh = _draw_arch_card(ax, x1, row_ys[2], w1, card_h, r"Chaos $\mathbf{\alpha}$", r"$\mathcal{J}_{M,P}$", SOFT_SLATE, SLATE, SLATE)
    in_1c = ax.inset_axes([bx, by, 0.40 * bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_1c)
    idx_set = MultiIndexSet(4, 2)
    alpha_mat = idx_set.alpha_tensor.numpy()
    orders = alpha_mat.sum(axis=1)
    grid_rgb = np.ones((len(alpha_mat), 5, 3))
    cmap_shell = {0: mpl.colors.to_rgb(NAVY), 1: mpl.colors.to_rgb(TEAL), 2: mpl.colors.to_rgb(ORANGE)}
    for r_i in range(len(alpha_mat)):
        col_rgb = cmap_shell[int(orders[r_i])]
        grid_rgb[r_i, 0] = col_rgb
        for c_i in range(4):
            val = alpha_mat[r_i, c_i]
            grid_rgb[r_i, c_i + 1] = (0.96, 0.97, 0.98) if val == 0 else (tuple(0.35 + 0.65 * v for v in col_rgb) if val == 1 else col_rgb)
    in_1c.imshow(grid_rgb, aspect="auto", interpolation="nearest")
    in_1c.axvline(0.5, color=INK, lw=0.50)
    ax.text(bx + 0.71 * bw, by + 0.62 * bh, "Index\nFeatures", fontsize=5.1, fontweight="bold", ha="center", va="center", color=INK, zorder=7)
    ax.text(bx + 0.71 * bw, by + 0.18 * bh, r"$\mathbf{\phi}(\mathbf{\alpha})\in[0,1]^{M+2}$", fontsize=4.6, ha="center", va="center", color=INK,
            bbox=dict(boxstyle="square,pad=0.05", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.45), zorder=7)

    # 1.4 IC & Params (bottom row -> directly feeds bottom FFT Skip wire!)
    bx, by, bw, bh = _draw_arch_card(ax, x1, row_ys[3], w1, card_h, r"IC & Params", r"$(u_0,\mathbf{\theta})$", SOFT_SLATE, SLATE, SLATE)
    in_1d = ax.inset_axes([bx, by, 0.40 * bw, bh], transform=ax.transData, zorder=4)
    _clean_sub_box(in_1d)
    xg = torch.linspace(0.0, 1.0, 65)
    u0s = sample_periodic_initial_conditions(1, xg, generator=torch.Generator().manual_seed(2026)).numpy()[0]
    x_u0 = xg.numpy()
    in_1d.fill_between(x_u0, 0.0, u0s, color=NAVY, alpha=0.14)
    in_1d.plot(x_u0, u0s, color=NAVY, lw=1.05)
    s_i = np.linspace(4, len(x_u0) - 5, 5, dtype=int)
    in_1d.scatter(x_u0[s_i], u0s[s_i], s=5.5, color=NAVY, edgecolors="white", lw=0.25, zorder=4)
    in_1d.set_xlim(0.0, 1.0)
    in_1d.set_ylim(-0.1, 2.3)
    ax.text(bx + 0.71 * bw, by + 0.64 * bh, r"$\mathbf{u}_0^{\mathrm{sens}}$ & $\tilde{\mathbf{\theta}}$", fontsize=5.1, fontweight="bold", ha="center", va="center", color=INK, zorder=7)
    ax.text(bx + 0.71 * bw, by + 0.20 * bh, r"$\mathbb{R}^{N_s + d_\theta}$", fontsize=4.9, ha="center", va="center", color=INK,
            bbox=dict(boxstyle="square,pad=0.05", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.45), zorder=7)

    # ==================== COLUMN 2: 2. SEPARABLE ENCODERS (MLP CIRCUITS) ====================
    grp_x0, grp_y0, grp_w, grp_h = x2 - 0.06, 0.33, w2 + 0.12, 5.04
    ax.add_patch(
        FancyBboxPatch((grp_x0, grp_y0), grp_w, grp_h, boxstyle="square,pad=0.0",
                       facecolor=SOFT_PILL, edgecolor=MID_SLATE, linestyle="--", linewidth=0.75, zorder=0.5)
    )

    # 2.1 1D Spatial Trunk + jvp
    bx, by, bw, bh = _draw_arch_card(ax, x2, row_ys[0], w2, card_h, "1D Spatial Trunk", r"$\mathcal{O}(N_x)$ AD", SOFT_NAVY, NAVY, NAVY)
    in_2a = ax.inset_axes([bx, by, bw, bh], transform=ax.transData, zorder=4)
    _draw_trunk_circuit(in_2a, r"$x$", r"$\mathbf{1}$", r"$\mathbf{\tau}^{(x)}, \partial_x, \partial_{xx}$", r"$[N_x \times r]$")

    # 2.2 1D Temporal Trunk + jvp
    bx, by, bw, bh = _draw_arch_card(ax, x2, row_ys[1], w2, card_h, "1D Temporal Trunk", r"$\mathcal{O}(N_t)$ AD", SOFT_NAVY, NAVY, NAVY)
    in_2b = ax.inset_axes([bx, by, bw, bh], transform=ax.transData, zorder=4)
    _draw_trunk_circuit(in_2b, r"$t$", r"$\mathbf{1}$", r"$\mathbf{\tau}^{(t)}, \partial_t$", r"$[N_t \times r]$")

    # 2.3 Stiefel Chaos Head (MLP + E^orth -> (+))
    bx, by, bw, bh = _draw_arch_card(ax, x2, row_ys[2], w2, card_h, "Stiefel Chaos Head", "Orthogonal", SOFT_TEAL, TEAL, TEAL)
    in_2c = ax.inset_axes([bx, by, bw, bh], transform=ax.transData, zorder=4)
    in_2c.set_xlim(0.0, 1.0)
    in_2c.set_ylim(0.0, 1.0)
    in_2c.axis("off")
    in_2c.add_patch(FancyBboxPatch((0.01, 0.04), 0.53, 0.92, boxstyle="square,pad=0.0",
                                   facecolor=SOFT_PILL, edgecolor=CELL_EDGE, lw=0.60, zorder=1))
    # Top MLP path & bottom E^orth path -> (+)
    in_2c.plot([0.11, 0.18], [0.73, 0.73], color=SLATE, lw=0.80, zorder=2)
    in_2c.plot([0.11, 0.18], [0.27, 0.27], color=TEAL, lw=0.80, zorder=2)
    in_2c.plot([0.36, 0.45], [0.73, 0.55], color=SLATE, lw=0.80, zorder=2)
    in_2c.plot([0.36, 0.45], [0.27, 0.45], color=TEAL, lw=0.80, zorder=2)
    in_2c.text(0.06, 0.73, r"$\mathbf{\phi}$", fontsize=5.0, ha="center", va="center", color=INK, zorder=4)
    in_2c.text(0.06, 0.27, r"$\mathbf{\alpha}$", fontsize=5.0, ha="center", va="center", color=INK, zorder=4)
    in_2c.text(0.27, 0.73, "MLP", fontsize=4.8, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor=SLATE, lw=0.65), zorder=4)
    in_2c.text(0.27, 0.27, r"$\mathbf{E}^{\mathrm{orth}}$", fontsize=4.8, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.06", facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.70), zorder=4)
    in_2c.text(0.47, 0.50, r"$+$", fontsize=5.8, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="circle,pad=0.05", facecolor="white", edgecolor=TEAL, lw=0.75), zorder=5)
    in_2c.annotate("", xy=(0.60, 0.50), xytext=(0.54, 0.50),
                   arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.90, shrinkA=0, shrinkB=0))
    in_2c.add_patch(FancyBboxPatch((0.60, 0.14), 0.39, 0.72, boxstyle="square,pad=0.0",
                                   facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.75, zorder=2))
    in_2c.text(0.795, 0.60, r"$\mathbf{c}(\mathbf{\alpha})$", fontsize=5.3, fontweight="bold", ha="center", va="center", color=INK, zorder=5)
    in_2c.text(0.795, 0.29, r"$[J \times r]$", fontsize=4.9, ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor=TEAL, lw=0.40), zorder=5)

    # 2.4 Gated Branch Net (Modified-MLP with u, v gates -> otimes)
    bx, by, bw, bh = _draw_arch_card(ax, x2, row_ys[3], w2, card_h, "Gated Branch Net", "Mod-MLP", SOFT_NAVY, NAVY, NAVY)
    in_2d = ax.inset_axes([bx, by, bw, bh], transform=ax.transData, zorder=4)
    in_2d.set_xlim(0.0, 1.0)
    in_2d.set_ylim(0.0, 1.0)
    in_2d.axis("off")
    in_2d.add_patch(FancyBboxPatch((0.01, 0.04), 0.53, 0.92, boxstyle="square,pad=0.0",
                                   facecolor=SOFT_PILL, edgecolor=CELL_EDGE, lw=0.60, zorder=1))
    _draw_mlp_stack(in_2d, (0.20, 0.33), y_bot=0.34, y_top=0.68, fill_col=HERO_HALO, edge_col=NAVY)
    in_2d.plot([0.11, 0.24], [0.51, 0.82], color=NAVY, lw=0.70, zorder=2)
    in_2d.plot([0.11, 0.24], [0.51, 0.19], color=TEAL, lw=0.70, zorder=2)
    in_2d.plot([0.29, 0.46], [0.82, 0.56], color=NAVY, lw=0.70, zorder=2)
    in_2d.plot([0.29, 0.46], [0.19, 0.46], color=TEAL, lw=0.70, zorder=2)
    in_2d.plot([0.38, 0.43], [0.51, 0.51], color=SLATE, lw=0.70, zorder=2)
    in_2d.text(0.07, 0.51, r"$\mathbf{z}$", fontsize=5.1, fontweight="bold", ha="center", va="center", color=INK, zorder=5)
    in_2d.text(0.265, 0.82, r"$u$", fontsize=4.8, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="circle,pad=0.04", facecolor=SOFT_NAVY, edgecolor=NAVY, lw=0.55), zorder=5)
    in_2d.text(0.265, 0.19, r"$v$", fontsize=4.8, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="circle,pad=0.04", facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.55), zorder=5)
    in_2d.text(0.47, 0.51, r"$\odot$", fontsize=5.6, ha="center", va="center", color=INK,
               bbox=dict(boxstyle="circle,pad=0.04", facecolor="white", edgecolor=NAVY, lw=0.70), zorder=5)
    in_2d.annotate("", xy=(0.60, 0.50), xytext=(0.54, 0.50),
                   arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.90, shrinkA=0, shrinkB=0))
    in_2d.add_patch(FancyBboxPatch((0.60, 0.14), 0.39, 0.72, boxstyle="square,pad=0.0",
                                   facecolor=SOFT_NAVY, edgecolor=NAVY, lw=0.75, zorder=2))
    in_2d.text(0.795, 0.60, r"$\mathbf{b}$", fontsize=5.4, fontweight="bold", ha="center", va="center", color=INK, zorder=5)
    in_2d.text(0.795, 0.29, r"$[B \times r]$", fontsize=4.9, ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor=NAVY, lw=0.40), zorder=5)

    # ==================== COLUMN 3: 3A CONTRACTION & 3B HARD-IC ARITHMETIC GATE ====================
    # 3A: 3-Tier Tensor Contraction (einsum) [2.98, 5.30]
    y3a, h3a = 2.98, 2.32
    bx3, by3, bw3, bh3 = _draw_arch_card(ax, x3, y3a, w3, h3a, r"3A. 3-Tier Contraction ($\mathtt{einsum}$)", "Eq. (14)", SOFT_NAVY, NAVY, NAVY, lw=1.20)
    in_3a = ax.inset_axes([bx3, by3, bw3, bh3], transform=ax.transData, zorder=4)
    in_3a.set_xlim(0.0, 1.0)
    in_3a.set_ylim(0.0, 1.0)
    in_3a.axis("off")

    # Left contraction hub (x) branching into 3 color-coded Chaos Tiers -> 3D stacked blocks
    in_3a.text(0.09, 0.58, r"$\otimes$", fontsize=8.2, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="circle,pad=0.08", facecolor=HERO_HALO, edgecolor=NAVY, lw=0.90), zorder=5)
    tier_spec = [
        (0.83, NAVY, HERO_HALO, r"$p\!=\!0:\ \mathbf{b}_0\!\cdot\!\mathbf{\tau}_0^x\!\cdot\!\mathbf{\tau}_0^t$", r"$\tilde{u}_{\mathbf{0}}$", 0.14),
        (0.58, TEAL, SOFT_TEAL, r"$p\!=\!1:\ \mathbf{b}_1\!\cdot\!\mathbf{c}_1\!\cdot\!\mathbf{\tau}_1^{x,t}$", r"$\tilde{u}_{1}$", 0.17),
        (0.32, ORANGE, SOFT_ORANGE_PILL, r"$p\!\geq\!2:\ \mathbf{b}\!\cdot\!\mathbf{c}\!\cdot\!\mathbf{\tau}^{x,t}$", r"$\tilde{u}_{\geq 2}$", 0.21),
    ]
    for ry, tc, tf, formula_t, blk_lbl, sh_b in tier_spec:
        in_3a.plot([0.14, 0.20], [0.58, ry], color=tc, lw=0.85, zorder=2)
        in_3a.text(0.455, ry, formula_t, fontsize=4.85, ha="center", va="center", color=INK,
                   bbox=dict(boxstyle="square,pad=0.09", facecolor=tf, edgecolor=tc, lw=0.62), zorder=4)
        in_3a.annotate("", xy=(0.76, ry), xytext=(0.68, ry),
                       arrowprops=dict(arrowstyle="-|>", color=tc, lw=0.85, shrinkA=0, shrinkB=0))
        # Compact 3D slab
        sy0 = ry - 0.5 * sh_b
        in_3a.add_patch(Polygon([(0.77, sy0 + sh_b), (0.82, sy0 + sh_b + 0.03), (0.98, sy0 + sh_b + 0.03), (0.93, sy0 + sh_b)],
                                facecolor=tf, edgecolor=tc, lw=0.55, zorder=2))
        in_3a.add_patch(Polygon([(0.93, sy0), (0.98, sy0 + 0.03), (0.98, sy0 + sh_b + 0.03), (0.93, sy0 + sh_b)],
                                facecolor=tf, edgecolor=tc, lw=0.55, zorder=2))
        in_3a.add_patch(Rectangle((0.77, sy0), 0.16, sh_b, facecolor="white", edgecolor=tc, lw=0.85, zorder=3))
        in_3a.text(0.85, ry, blk_lbl, fontsize=4.9, fontweight="bold", ha="center", va="center", color=INK, zorder=4)
    in_3a.text(0.50, 0.07, r"Raw Modes $\tilde{\mathbf{U}} \in \mathbb{R}^{B \times J \times N_x \times N_t}$  (+ $\mathtt{jvp}$ $\partial_t,\partial_x,\partial_{xx}$)",
               fontsize=4.75, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.07", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.55), zorder=5)

    # 3B: Hard-IC & Noise-Scale Gate [0.40, 2.68] (2 clear arithmetic channels!)
    y3b, h3b = 0.40, 2.28
    bx3b, by3b, bw3b, bh3b = _draw_arch_card(ax, x3, y3b, w3, h3b, "3B. Hard-IC & Scale Gate", "Eq. (15)", SOFT_TEAL, TEAL, TEAL, lw=1.10)
    in_3b = ax.inset_axes([bx3b, by3b, bw3b, bh3b], transform=ax.transData, zorder=4)
    in_3b.set_xlim(0.0, 1.0)
    in_3b.set_ylim(0.0, 1.0)
    in_3b.axis("off")

    # Left channel [0.01..0.48]: Mean p=0: u~_0 -> (x t) -> (+) <- I_Ns[u0] -> u^_0
    in_3b.add_patch(FancyBboxPatch((0.01, 0.03), 0.47, 0.94, boxstyle="square,pad=0.0",
                                   facecolor=SOFT_NAVY, edgecolor=NAVY, lw=0.70, alpha=0.55, zorder=1))
    in_3b.text(0.245, 0.91, r"Mean Channel ($p\!=\!0$)", fontsize=4.8, fontweight="bold", ha="center", va="top", color=INK, zorder=5)
    in_3b.annotate("", xy=(0.17, 0.72), xytext=(0.17, 0.82), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.85, shrinkA=0, shrinkB=0))
    in_3b.text(0.17, 0.65, r"$\times\,t$", fontsize=5.0, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="circle,pad=0.06", facecolor="white", edgecolor=NAVY, lw=0.70), zorder=5)
    in_3b.annotate("", xy=(0.17, 0.46), xytext=(0.17, 0.56), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.85, shrinkA=0, shrinkB=0))
    in_3b.text(0.17, 0.39, r"$+$", fontsize=6.0, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="circle,pad=0.05", facecolor="white", edgecolor=TEAL, lw=0.80), zorder=5)
    # Right branch u^_0 from (+)
    in_3b.annotate("", xy=(0.31, 0.39), xytext=(0.22, 0.39), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.85, shrinkA=0, shrinkB=0))
    in_3b.text(0.38, 0.39, r"$\hat{u}_{\mathbf{0}}$", fontsize=5.3, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.07", facecolor="white", edgecolor=NAVY, lw=0.70), zorder=5)
    # Bottom FFT skip feeding (+)
    in_3b.annotate("", xy=(0.17, 0.31), xytext=(0.17, 0.16), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.90, shrinkA=0, shrinkB=0))
    in_3b.text(0.17, 0.12, r"$\mathcal{I}_{N_s}[u_0]$", fontsize=4.7, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.04", facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.50), zorder=5)
    in_3b.text(0.37, 0.12, r"$t\!=\!0:\ u_0$", fontsize=4.55, ha="center", va="center", color=INK, zorder=5)

    # Right channel [0.52..0.99]: Chaos p>=1: u~_alpha -> (x t sigma^|alpha|) -> u^_alpha (all downward!)
    in_3b.add_patch(FancyBboxPatch((0.52, 0.03), 0.47, 0.94, boxstyle="square,pad=0.0",
                                   facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.70, alpha=0.55, zorder=1))
    in_3b.text(0.755, 0.91, r"Chaos Modes ($p\!\geq\!1$)", fontsize=4.8, fontweight="bold", ha="center", va="top", color=INK, zorder=5)
    in_3b.annotate("", xy=(0.755, 0.65), xytext=(0.755, 0.82), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.85, shrinkA=0, shrinkB=0))
    in_3b.text(0.755, 0.56, r"$\times\,t\,\sigma^{|\mathbf{\alpha}|}$", fontsize=5.1, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor=TEAL, lw=0.75), zorder=5)
    in_3b.annotate("", xy=(0.755, 0.36), xytext=(0.755, 0.47), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.85, shrinkA=0, shrinkB=0))
    in_3b.text(0.755, 0.28, r"$\hat{u}_{\mathbf{\alpha}}$", fontsize=5.3, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.07", facecolor="white", edgecolor=TEAL, lw=0.70), zorder=5)
    in_3b.text(0.755, 0.12, r"$t\!=\!0:\ \mathrm{Var}(0)\!\equiv\!0$", fontsize=4.6, fontweight="bold", ha="center", va="center", color=INK, zorder=5)

    # Two clear downward mode wires: 3A -> 3B
    x_m0 = x3 + 0.28 * w3
    x_mp = x3 + 0.72 * w3
    _port(ax, x_m0, y3a, NAVY)
    _port(ax, x_mp, y3a, TEAL)
    _arrow(ax, (x_m0, y3a - 0.02), (x_m0, y3b + h3b + 0.02), color=NAVY, lw=1.25, scale=8.2, zorder=6)
    _arrow(ax, (x_mp, y3a - 0.02), (x_mp, y3b + h3b + 0.02), color=TEAL, lw=1.25, scale=8.2, zorder=6)
    ax.text(x_m0 - 0.08, 2.83, r"$\tilde{u}_{\mathbf{0}}$", fontsize=5.2, fontweight="bold", ha="right", va="center", color=INK)
    ax.text(x_mp + 0.08, 2.83, r"$\tilde{u}_{|\mathbf{\alpha}|\geq 1}$", fontsize=5.2, fontweight="bold", ha="left", va="center", color=INK)

    # ==================== COLUMN 4: 4A TRAINING (0 MC) & 4B INFERENCE (1-PASS) ====================
    # 4A: Label-Free Training Loop [2.98, 5.30]
    bx4a, by4a, bw4a, bh4a = _draw_arch_card(ax, x4, y3a, w4, h3a, "4A. Training (0 MC Data)", r"$\mathtt{jvp}$ ON", SOFT_ORANGE_PILL, ORANGE, ORANGE, lw=1.05)
    in_4a = ax.inset_axes([bx4a, by4a, bw4a, bh4a], transform=ax.transData, zorder=4)
    in_4a.set_xlim(0.0, 1.0)
    in_4a.set_ylim(0.0, 1.0)
    in_4a.axis("off")

    steps_4a = [
        (0.84, r"1. WCE PDE Residual ($\mathcal{P}_{\mathrm{sg}}$)", r"$\mathcal{R}_{\mathbf{\gamma}}=\partial_t\hat{u}_{\mathbf{\gamma}}-\mathcal{A}\hat{u}_{\mathbf{\gamma}}-\mathcal{N}_{\mathbf{\gamma}}^{\mathrm{sg}}-\sigma\sum\sqrt{\gamma_m}\psi_m\hat{g}^{\mathrm{sg}}$"),
        (0.50, r"2. Noise Preconditioning", r"$\widetilde{\mathcal{R}}_{\mathbf{\gamma}} = \sigma^{-|\mathbf{\gamma}|}\,\mathcal{R}_{\mathbf{\gamma}} = \mathcal{O}(1)$"),
        (0.16, r"3. Causal Parseval Loss", r"$\mathcal{L}=(1/N_t)\sum_k w_k(t)\sum_p \lambda_p \|\widetilde{\mathcal{R}}_{\mathbf{\gamma}}\|_2^2$"),
    ]
    for si, (sy, stitle, seq) in enumerate(steps_4a):
        in_4a.add_patch(FancyBboxPatch((0.02, sy - 0.115), 0.96, 0.23, boxstyle="square,pad=0.0",
                                       facecolor=SOFT_ORANGE_PILL if si == 2 else "white",
                                       edgecolor=ORANGE, lw=0.70, zorder=2))
        in_4a.text(0.50, sy + 0.055, stitle, fontsize=4.75, fontweight="bold", ha="center", va="center", color=INK, zorder=5)
        in_4a.text(0.50, sy - 0.055, seq, fontsize=4.35 if si == 0 else 4.65, ha="center", va="center", color=INK, zorder=5)
        if si < 2:
            in_4a.annotate("", xy=(0.50, steps_4a[si + 1][0] + 0.125), xytext=(0.50, sy - 0.12),
                           arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.90, shrinkA=0, shrinkB=0), zorder=5)

    # 4B: 1-Pass Analytical UQ Inference [0.40, 2.68]
    bx4b, by4b, bw4b, bh4b = _draw_arch_card(ax, x4, y3b, w4, h3b, "4B. Inference (1 Pass)", r"No $\mathtt{jvp}$", SOFT_NAVY, NAVY, NAVY, lw=1.25)
    in_4b = ax.inset_axes([bx4b, by4b, bw4b, bh4b], transform=ax.transData, zorder=4)
    in_4b.set_xlim(0.0, 1.0)
    in_4b.set_ylim(0.0, 1.0)
    in_4b.axis("off")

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
    u_t_snap = u_modes[:, :, 22]
    x_grid_ad = x_ad.numpy()
    mean_end = u_t_snap[0]
    sd_end = np.sqrt(np.sum(u_t_snap[1:] ** 2, axis=0))

    # Row 1: Mean
    in_4b.text(0.28, 0.83, r"$\mathbb{E}[\hat{u}] = \hat{u}_{\mathbf{0}}$", fontsize=5.1, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.10", facecolor=SOFT_NAVY, edgecolor=NAVY, lw=0.65), zorder=4)
    ax_m1 = in_4b.inset_axes([0.58, 0.70, 0.40, 0.26])
    _clean_sub_box(ax_m1)
    ax_m1.plot(x_grid_ad, mean_end, color=NAVY, lw=1.2)
    ax_m1.set_xlim(0.0, x_grid_ad[-1])
    ax_m1.set_ylim(0.45, 1.55)

    # Row 2: Variance
    in_4b.text(0.28, 0.50, r"$\mathrm{Var}[\hat{u}] = \sum\hat{u}_{\mathbf{\alpha}}^2$", fontsize=4.95, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.10", facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.65), zorder=4)
    ax_m2 = in_4b.inset_axes([0.58, 0.37, 0.40, 0.26])
    _clean_sub_box(ax_m2)
    ax_m2.fill_between(x_grid_ad, mean_end - 2.0 * sd_end, mean_end + 2.0 * sd_end, color=NAVY, alpha=0.18)
    ax_m2.plot(x_grid_ad, mean_end, color=NAVY, lw=1.0)
    ax_m2.set_xlim(0.0, x_grid_ad[-1])
    ax_m2.set_ylim(0.10, 1.90)

    # Row 3: Cov & Law
    in_4b.text(0.28, 0.17, r"$\mathrm{Cov},\ \sum\hat{u}_{\mathbf{\alpha}}H_{\mathbf{\alpha}}$", fontsize=4.9, fontweight="bold", ha="center", va="center", color=INK,
               bbox=dict(boxstyle="square,pad=0.10", facecolor=SOFT_PILL, edgecolor=NAVY, lw=0.65), zorder=4)
    ax_m3a = in_4b.inset_axes([0.58, 0.04, 0.19, 0.26])
    ax_m3b = in_4b.inset_axes([0.79, 0.04, 0.19, 0.26])
    _clean_sub_box(ax_m3a)
    _clean_sub_box(ax_m3b)
    sub_x = np.linspace(0.0, 1.0, 24, endpoint=False)
    basis_modes = np.stack([0.6 * np.cos(2.0 * math.pi * sub_x), 0.6 * np.sin(2.0 * math.pi * sub_x), 0.35 * np.cos(4.0 * math.pi * sub_x)], axis=0)
    ax_m3a.imshow(basis_modes.T @ basis_modes, cmap="Blues", origin="upper", aspect="auto")
    ax_m3a.plot([0, 23], [0, 23], color="white", ls=":", lw=0.5)
    u_g = np.linspace(-3.0, 3.0, 80)
    p_g = np.exp(-0.5 * (u_g - 0.25) ** 2) * (1.0 + 0.25 * np.tanh(u_g))
    ax_m3b.fill_between(u_g, 0.0, p_g, color=HERO_HALO)
    ax_m3b.plot(u_g, p_g, color=NAVY, lw=1.0)
    ax_m3b.set_xlim(-3.0, 3.0)
    ax_m3b.set_ylim(0.0, 1.45)

    for yr_arr in (0.83, 0.50, 0.17):
        in_4b.annotate("", xy=(0.57, yr_arr), xytext=(0.51, yr_arr),
                       arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.80, shrinkA=0, shrinkB=0))

    # ==================== CLEAN INTER-STAGE WIRES (ZERO CROSSINGS) ====================
    # Col 1 -> Col 2 horizontal arrows
    for ry in row_ys:
        ym = ry + 0.50 * card_h
        _port(ax, x1 + w1, ym, SLATE)
        _arrow(ax, (x1 + w1 + 0.02, ym), (x2 - 0.015, ym), color=SLATE, lw=1.05, scale=7.8, zorder=6)

    # Col 2 -> Collector Bus (x=4.38) -> Stage 3A Contraction Hub
    bus_x = 4.38
    y_t = row_ys[0] + 0.50 * card_h
    y_b = row_ys[3] + 0.50 * card_h
    stub_cols = [NAVY, NAVY, TEAL, NAVY]
    _polyline(ax, [(bus_x, y_b), (bus_x, y_t)], color=NAVY, lw=1.30, zorder=5, halo_color=HERO_HALO)
    for ry, scol in zip(row_ys, stub_cols):
        ym = ry + 0.50 * card_h
        _port(ax, x2 + w2, ym, scol)
        _polyline(ax, [(x2 + w2 + 0.02, ym), (bus_x, ym)], color=scol, lw=1.00, zorder=5.2)
        ax.add_patch(Circle((bus_x, ym), radius=0.022, facecolor=scol, edgecolor="white", lw=0.32, zorder=7.5))
    y_3a_in = y3a + 0.52 * h3a
    _arrow(ax, (bus_x, y_3a_in), (x3 - 0.015, y_3a_in), color=NAVY, lw=1.40, scale=9.0, zorder=6)

    # Bottom FFT Skip-Lift wire: 1.4 IC & Params bottom -> y=0.14 -> 3B bottom
    x_1d_bot = x1 + 0.50 * w1
    x_3b_bot = x3 + 0.50 * w3
    y_skip = 0.14
    _port(ax, x_1d_bot, row_ys[3], TEAL)
    _port(ax, x_3b_bot, y3b, TEAL)
    _polyline(
        ax,
        [(x_1d_bot, row_ys[3] - 0.02), (x_1d_bot, y_skip), (x_3b_bot, y_skip)],
        color=TEAL, lw=1.15, ls="--", zorder=5, halo_color=TEAL_HALO,
    )
    _arrow(ax, (x_3b_bot, y_skip), (x_3b_bot, y3b - 0.02), color=TEAL, lw=1.15, ls="-", scale=8.5, zorder=6)
    ax.text(
        3.35, y_skip,
        r"Exact FFT Skip-Lift: $\mathcal{I}_{N_s}[u_0](x)$ & Noise $\sigma$",
        ha="center", va="center", fontsize=5.6, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.13", facecolor="white", edgecolor=TEAL, linewidth=0.75), zorder=8,
    )

    # 3B right port (U^) -> Bifurcation hub x=7.32 -> 4A (Training) & 4B (Inference)
    x_bif = 7.32
    y_3b_out = y3b + 0.45 * h3b
    y_4a_in = y3a + 0.45 * h3a
    _port(ax, x3 + w3, y_3b_out, NAVY)
    _polyline(ax, [(x3 + w3 + 0.02, y_3b_out), (x4 - 0.015, y_3b_out)], color=NAVY, lw=1.35, zorder=5, halo_color=HERO_HALO)
    _arrow(ax, (x_bif, y_3b_out), (x4 - 0.015, y_3b_out), color=NAVY, lw=1.35, scale=9.0, zorder=6)
    _port(ax, x_bif, y_3b_out, ORANGE, radius=0.028, zorder=8.5)
    _polyline(ax, [(x_bif, y_3b_out), (x_bif, y_4a_in)], color=ORANGE, lw=1.20, ls="--", zorder=5.2, halo_color=ORANGE_HALO)
    _arrow(ax, (x_bif, y_4a_in), (x4 - 0.015, y_4a_in), color=ORANGE, lw=1.20, ls="--", scale=8.8, zorder=6)
    ax.text(x_bif, y_3b_out - 0.24, r"$\hat{\mathbf{U}}$", fontsize=5.6, fontweight="bold", ha="center", va="top", color=INK,
            bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor=NAVY, lw=0.50), zorder=8)

    # Top Backprop feedback loop: 4A top -> y=5.68 -> 2. Separable Encoders top
    x_bp_start = x4 + 0.50 * w4
    x_bp_end = x2 + 0.50 * w2
    y_bp = 5.68
    y_top_card = y3a + h3a  # 5.30
    _port(ax, x_bp_start, y_top_card, ORANGE)
    _port(ax, x_bp_end, grp_y0 + grp_h, ORANGE)
    _polyline(
        ax,
        [(x_bp_start, y_top_card + 0.02), (x_bp_start, y_bp), (x_bp_end, y_bp)],
        color=ORANGE, lw=1.20, ls="--", zorder=5, halo_color=ORANGE_HALO,
    )
    _arrow(ax, (x_bp_end, y_bp), (x_bp_end, grp_y0 + grp_h + 0.02), color=ORANGE, lw=1.20, ls="--", scale=8.8, zorder=6)
    ax.text(
        5.90, y_bp,
        r"Backprop: Update Weights $\Phi$ (0 MC Labels)",
        ha="center", va="center", fontsize=5.75, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.14", facecolor=SOFT_ORANGE_PILL, edgecolor=ORANGE, linewidth=0.80), zorder=8,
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
