"""Generate flagship left-to-right DeepONet Architecture figure (Fig. 2) at 1:1 journal width."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge
import numpy as np
import torch

from experiments.generate_positioning_mechanism_figures import (
    CELL_EDGE,
    GRID,
    HERO_HALO,
    INK,
    MID_SLATE,
    NAVY,
    ORANGE,
    SHADOW,
    SLATE,
    SOFT_NAVY,
    SOFT_ORANGE_PILL,
    SOFT_PILL,
    SOFT_SLATE,
    TEAL,
    _arrow,
    _assert_clean_layout,
    _clean_sub_box,
)
from src.solvers.advection_diffusion_1d import solve_exact_wce_advection_diffusion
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


def _draw_card(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    left_title: str,
    right_tag: str,
    header_bg: str,
    edgecolor: str,
    accent_color: str,
    lw: float = 1.0,
    hdr_h: float = 0.28,
    title_fs: float = 6.1,
    tag_fs: float = 5.5,
    pad_x: float = 0.085,
    pad_b: float = 0.06,
    pad_t: float = 0.055,
    left_bar_w: float = 0.056,
) -> tuple[float, float, float, float]:
    """Draw a clean card with soft shadow, semantic left accent bar, and twin header."""
    ax.add_patch(
        FancyBboxPatch(
            (x0 + 0.030, y0 - 0.030), w, h, boxstyle="square,pad=0.0",
            facecolor=SHADOW, edgecolor="none", alpha=0.85, zorder=1,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0), w, h, boxstyle="square,pad=0.0",
            facecolor="white", edgecolor=edgecolor, linewidth=lw, zorder=2,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0 + h - hdr_h), w, hdr_h, boxstyle="square,pad=0.0",
            facecolor=header_bg, edgecolor=edgecolor, linewidth=lw, zorder=3,
        )
    )
    ax.add_patch(
        Rectangle(
            (x0, y0 + h - hdr_h), left_bar_w, hdr_h,
            facecolor=accent_color, edgecolor="none", zorder=3.5,
        )
    )
    ax.text(
        x0 + left_bar_w + 0.048, y0 + h - 0.50 * hdr_h, left_title,
        ha="left", va="center", fontsize=title_fs, fontweight="bold", color=INK, zorder=7,
    )
    if right_tag:
        ax.text(
            x0 + w - 0.065, y0 + h - 0.50 * hdr_h, right_tag,
            ha="right", va="center", fontsize=tag_fs, color=INK, zorder=7,
        )
    return (x0 + pad_x, y0 + pad_b, w - 2 * pad_x, h - hdr_h - pad_b - pad_t)


def _port(ax: plt.Axes, x: float, y: float, color: str, radius: float = 0.032, zorder: int = 8) -> None:
    ax.add_patch(Circle((x, y), radius=radius, facecolor=color, edgecolor="white", linewidth=0.55, zorder=zorder))


def _polyline(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str,
    lw: float = 1.25,
    ls: str = "-",
    zorder: int = 5,
    halo_color: str | None = None,
) -> None:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if halo_color is not None:
        ax.plot(xs, ys, color=halo_color, lw=lw * 3.0, ls="-", solid_capstyle="round", solid_joinstyle="round", zorder=zorder - 0.5)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)


def _draw_input_glyph(ax: plt.Axes, kind: str, gx: float, gy: float, gw: float, gh: float) -> None:
    """Render a crisp zero-text miniature vector glyph inside each input card."""
    ax.add_patch(
        Rectangle((gx, gy), gw, gh, facecolor=SOFT_PILL, edgecolor=GRID, linewidth=0.50, zorder=3)
    )
    xs = np.linspace(0.0, 1.0, 48)
    if kind == "ic":
        ys = gy + gh * (0.46 + 0.22 * np.sin(2.0 * math.pi * xs) + 0.09 * np.cos(4.0 * math.pi * xs))
        ybase = gy + 0.08 * gh
        ax.fill_between(gx + gw * (0.06 + 0.88 * xs), ybase, ys, color=NAVY, alpha=0.16, zorder=3.2)
        ax.plot(gx + gw * (0.06 + 0.88 * xs), ys, color=NAVY, lw=0.95, zorder=3.6)
        s_idx = [5, 17, 29, 41]
        ax.scatter(
            gx + gw * (0.06 + 0.88 * xs[s_idx]), ys[s_idx],
            s=6.5, color=NAVY, edgecolors="white", linewidths=0.35, zorder=4.2,
        )
        # Compact parameter badges in upper right of glyph
        ax.scatter([gx + 0.74 * gw], [gy + 0.83 * gh], s=7.0, color=TEAL, edgecolors=INK, linewidths=0.35, zorder=4.5)
        ax.scatter([gx + 0.88 * gw], [gy + 0.83 * gh], s=7.5, marker="^", color=ORANGE, edgecolors=INK, linewidths=0.35, zorder=4.5)
    elif kind == "space":
        ym = gy + 0.50 * gh
        ax.plot([gx + 0.06 * gw, gx + 0.94 * gw], [ym, ym], color=GRID, lw=0.45, zorder=3.2)
        x_plot = gx + gw * (0.06 + 0.88 * xs)
        ax.plot(x_plot, ym + 0.30 * gh * np.cos(2.0 * math.pi * xs), color=NAVY, lw=1.0, zorder=3.8)
        ax.plot(x_plot, ym + 0.30 * gh * np.sin(2.0 * math.pi * xs), color=SLATE, ls="--", lw=0.75, zorder=3.6)
    elif kind == "time":
        # Subtle causal weighting background strips (darker near early time, lighter later)
        for k, alph in enumerate((0.20, 0.12, 0.06)):
            ax.add_patch(
                Rectangle(
                    (gx + (0.03 + k * 0.313) * gw, gy + 0.04 * gh),
                    0.313 * gw, 0.92 * gh,
                    facecolor=NAVY, edgecolor="none", alpha=alph, zorder=3.1,
                )
            )
        x_plot = gx + gw * (0.06 + 0.88 * xs)
        ax.plot(x_plot, gy + gh * (0.18 + 0.64 * xs), color=SLATE, ls=":", lw=0.80, zorder=3.6)
        ax.plot(x_plot, gy + gh * (0.48 + 0.30 * np.sin(1.5 * math.pi * xs)), color=NAVY, lw=0.95, zorder=3.9)
    else:  # chaos shells p = 0, 1, 2
        bar_w = 0.20 * gw
        specs = [(0.14, 0.82, NAVY), (0.40, 0.56, TEAL), (0.66, 0.32, ORANGE)]
        for bx_f, bh_f, col in specs:
            ax.add_patch(
                Rectangle(
                    (gx + bx_f * gw, gy + 0.08 * gh), bar_w, bh_f * 0.86 * gh,
                    facecolor=col, edgecolor=INK, linewidth=0.42, zorder=3.8,
                )
            )


def _draw_neural_icon(ax: plt.Axes, kind: str, ix0: float, iy0: float, iw: float, ih: float) -> None:
    """Render distinct precision vector icons for Branch Mod-MLP, jvp Trunks, and Stiefel Head."""
    ym = iy0 + 0.50 * ih
    if kind == "stiefel":
        # Dual parallel path: top MLP capsule + bottom 4x4 orthogonal matrix grid -> vector sum (+)
        top_y = ym + 0.045
        bot_y = ym - 0.165
        ax.add_patch(
            FancyBboxPatch(
                (ix0, top_y), 0.24, 0.115, boxstyle="round,pad=0.008,rounding_size=0.020",
                facecolor=SOFT_SLATE, edgecolor=SLATE, linewidth=0.60, zorder=4,
            )
        )
        for kx in (0.06, 0.12, 0.18):
            ax.add_patch(Circle((ix0 + kx, top_y + 0.058), radius=0.011, facecolor="white", edgecolor=SLATE, lw=0.45, zorder=4.4))
        # Bottom 4x4 orthogonal matrix block with shaded diagonal
        m_size = 0.145
        cell = m_size / 4.0
        mx0 = ix0 + 0.045
        ax.add_patch(Rectangle((mx0, bot_y), m_size, m_size, facecolor="white", edgecolor=TEAL, lw=0.65, zorder=4))
        for ri in range(4):
            for ci in range(4):
                fill = TEAL if ri == ci else SOFT_TEAL
                ax.add_patch(
                    Rectangle(
                        (mx0 + ci * cell, bot_y + (3 - ri) * cell), cell, cell,
                        facecolor=fill, edgecolor=TEAL, lw=0.30, zorder=4.2,
                    )
                )
        # Merge into tiny vector (+) node
        px, py = ix0 + 0.34, ym - 0.005
        ax.plot([ix0 + 0.24, px - 0.032], [top_y + 0.055, py + 0.012], color=SLATE, lw=0.65, zorder=3.8)
        ax.plot([mx0 + m_size, px - 0.032], [bot_y + 0.5 * m_size, py - 0.012], color=TEAL, lw=0.65, zorder=3.8)
        ax.add_patch(Circle((px, py), radius=0.034, facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.65, zorder=4.5))
        ax.plot([px - 0.017, px + 0.017], [py, py], color=INK, lw=0.65, zorder=4.8)
        ax.plot([px, px], [py - 0.017, py + 0.017], color=INK, lw=0.65, zorder=4.8)
        return

    # 3 connected MLP layer capsules with internal neuron dots
    lxs = [ix0 + 0.04, ix0 + 0.165, ix0 + 0.29]
    node_dy = (-0.078, 0.0, 0.078)
    yc = ym - (0.025 if kind == "jvp" else 0.0)
    for li in range(2):
        for y1 in node_dy:
            for y2 in node_dy:
                ax.plot([lxs[li] + 0.026, lxs[li + 1] - 0.026], [yc + y1, yc + y2], color=GRID, lw=0.45, zorder=3.2)
    for lx in lxs:
        ax.add_patch(
            FancyBboxPatch(
                (lx - 0.028, yc - 0.125), 0.056, 0.25,
                boxstyle="round,pad=0.008,rounding_size=0.022",
                facecolor=HERO_HALO, edgecolor=NAVY, linewidth=0.62, zorder=4,
            )
        )
        for dy in node_dy:
            ax.add_patch(Circle((lx, yc + dy), radius=0.011, facecolor="white", edgecolor=NAVY, lw=0.45, zorder=4.5))

    if kind == "gated":
        # Top (u) and bottom (v) multiplicative gate bypass arcs around hidden layers
        ax.add_patch(
            FancyArrowPatch(
                (lxs[0], yc + 0.140), (lxs[1] + 0.015, yc + 0.135),
                connectionstyle="arc3,rad=-0.34", arrowstyle="-|>", mutation_scale=5.5,
                color=TEAL, linewidth=0.80, zorder=5,
            )
        )
        ax.add_patch(
            FancyArrowPatch(
                (lxs[0], yc - 0.140), (lxs[2] - 0.015, yc - 0.135),
                connectionstyle="arc3,rad=0.30", arrowstyle="-|>", mutation_scale=5.5,
                color=ORANGE, linewidth=0.80, zorder=5,
            )
        )
    elif kind == "jvp":
        # Forward-mode jvp tangent pushforward arc along the top
        ax.add_patch(
            FancyArrowPatch(
                (lxs[0] - 0.015, yc + 0.145), (lxs[2] + 0.055, yc + 0.145),
                connectionstyle="arc3,rad=-0.26", arrowstyle="-|>", mutation_scale=6.2,
                color=TEAL, linewidth=0.95, zorder=5.2,
            )
        )
        ax.scatter([lxs[0] - 0.015, lxs[2] + 0.055], [yc + 0.145, yc + 0.145], s=6.0, color=TEAL, zorder=5.5)


def generate_architecture_figure(out_stem: Path) -> None:
    """Build Figure 2: Flagship Left-to-Right DeepONet Spine Architecture (6.55 x 3.88 in)."""
    # Exact 1:1 cas-sc \textwidth = 6.55 in; isotropic coordinate aspect (0.655 in/unit)
    fig = plt.figure(figsize=(6.55, 3.88))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 5.92)
    ax.axis("off")

    # ==================== 1. LEFT ZONE: INPUTS & 4 SEPARABLE SUB-NETWORKS ====================
    x_in, w_in = 0.08, 1.24       # Inputs: [0.08, 1.32]
    x_net, w_net = 1.56, 1.90     # Sub-Networks: [1.56, 3.46]
    row_h = 0.88
    row_ys = [4.14, 2.98, 1.82, 0.66]  # Flush [0.66, 5.02]

    # Dashed group box around 4 Separable Sub-Networks
    grp_x0, grp_y0, grp_w, grp_h = x_net - 0.08, 0.56, w_net + 0.16, 4.56
    ax.add_patch(
        FancyBboxPatch(
            (grp_x0, grp_y0), grp_w, grp_h, boxstyle="square,pad=0.0",
            facecolor=SOFT_PILL, edgecolor=MID_SLATE, linestyle="--", linewidth=0.80, zorder=0.5,
        )
    )
    ax.text(
        grp_x0 + 0.5 * grp_w, grp_y0 + grp_h + 0.035,
        r"4 Separable Sub-Networks  ($\mathcal{O}(N_x\!+\!N_t)$ AD)",
        ha="center", va="bottom", fontsize=5.50, fontweight="bold", color=INK, zorder=7,
    )

    inputs_spec = [
        ("IC & Params", r"$(\mathbf{u}_0^{\mathrm{sens}},\,\tilde{\mathbf{\theta}})$", "ic"),
        (r"Space $x\!\in\![0,L)$", r"$\mathbf{\zeta}_{F_x}^{(x)}(x)$", "space"),
        (r"Time $t\!\in\![0,T]$", r"$\mathbf{\zeta}_{F_t}^{(t)}(t)$", "time"),
        (r"Chaos $\mathbf{\alpha}\!\in\!\mathcal{J}_{M,P}$", r"$\mathbf{\phi}(\mathbf{\alpha})$", "chaos"),
    ]
    nets_spec = [
        ("Gated Branch MLP", r"$B\!\times\!r$", r"$\mathbf{b}(\mathbf{u}_0^{\mathrm{sens}},\,\tilde{\mathbf{\theta}})$", SOFT_NAVY, NAVY, "gated"),
        (r"1D Spatial Trunk ($\mathtt{jvp}$)", r"$N_x\!\times\!r$", r"$\mathbf{\tau}^{(x)},\,\partial_x\mathbf{\tau}^{(x)},\,\partial_{xx}\mathbf{\tau}^{(x)}$", SOFT_NAVY, NAVY, "jvp"),
        (r"1D Temporal Trunk ($\mathtt{jvp}$)", r"$N_t\!\times\!r$", r"$\mathbf{\tau}^{(t)},\,\partial_t\mathbf{\tau}^{(t)}$", SOFT_NAVY, NAVY, "jvp"),
        ("Stiefel Chaos Head", r"$J\!\times\!r$", r"$\mathbf{c}_{\mathrm{MLP}}(\mathbf{\phi}) + \mathbf{E}_{\mathbf{\alpha}}^{\mathrm{orth}}$", SOFT_TEAL, TEAL, "stiefel"),
    ]

    for ry, (in_t, in_s, gkind), (net_t, net_dim, net_s, nhdr, ncol, nkind) in zip(row_ys, inputs_spec, nets_spec):
        # Input Card with left bar, twin header, mini vector glyph & crisp symbol
        bx_i0, by_i0, bw_i0, bh_i0 = _draw_card(
            ax, x_in, ry, w_in, row_h,
            in_t, "", SOFT_SLATE, SLATE, SLATE,
            lw=0.95, hdr_h=0.26, title_fs=5.45, pad_x=0.065, pad_b=0.055, pad_t=0.050, left_bar_w=0.044,
        )
        _draw_input_glyph(ax, gkind, bx_i0, by_i0 + 0.02, 0.39 * bw_i0, bh_i0 - 0.04)
        ax.text(
            bx_i0 + 0.71 * bw_i0, by_i0 + 0.50 * bh_i0, in_s,
            fontsize=5.65, ha="center", va="center", color=INK, zorder=7,
        )

        # Sub-Network Card with shape tag, distinct neural vector diagram, and output formula
        bx_n, by_n, bw_n, bh_n = _draw_card(
            ax, x_net, ry, w_net, row_h,
            net_t, net_dim, nhdr, ncol, ncol,
            lw=1.05, hdr_h=0.28, title_fs=5.90, tag_fs=5.40, pad_x=0.075, pad_b=0.055, pad_t=0.050, left_bar_w=0.052,
        )
        _draw_neural_icon(ax, nkind, bx_n, by_n, 0.25 * bw_n, bh_n)
        ax.text(
            bx_n + 0.65 * bw_n, by_n + 0.49 * bh_n, net_s,
            fontsize=5.75, ha="center", va="center", color=INK, zorder=7,
        )

        # Input -> Sub-Network arrow
        ym = ry + 0.5 * row_h
        _port(ax, x_in + w_in, ym, SLATE)
        _arrow(ax, (x_in + w_in + 0.02, ym), (x_net - 0.015, ym), color=SLATE, lw=1.10, scale=8.2, zorder=6)

    # ==================== 2. CENTER ZONE: 3-TIER (x) CONTRACTION HUB -> LIFTED MODES ====================
    cx_hub, cy_hub = 4.10, 2.84
    bus_x = 3.62
    net_cols = [NAVY, NAVY, NAVY, TEAL]
    _polyline(
        ax, [(bus_x, row_ys[-1] + 0.5 * row_h), (bus_x, row_ys[0] + 0.5 * row_h)],
        color=NAVY, lw=1.25, zorder=4.5, halo_color=HERO_HALO,
    )
    for ry, ncol in zip(row_ys, net_cols):
        ym = ry + 0.5 * row_h
        _port(ax, x_net + w_net, ym, ncol)
        _polyline(ax, [(x_net + w_net + 0.02, ym), (bus_x, ym)], color=ncol, lw=1.10, zorder=4.8)
        ax.add_patch(Circle((bus_x, ym), radius=0.024, facecolor=ncol, edgecolor="white", lw=0.35, zorder=6.5))

    # Collector bus -> (x) hub arrow
    _arrow(ax, (bus_x, cy_hub), (cx_hub - 0.24, cy_hub), color=NAVY, lw=1.35, scale=8.6, zorder=6)

    # 3-Tier (x) Contraction Hub with segmented Navy/Teal/Orange ring
    ax.add_patch(Circle((cx_hub, cy_hub), radius=0.265, facecolor=HERO_HALO, edgecolor="none", zorder=5.4))
    for theta1, theta2, col in ((60, 180, NAVY), (180, 300, TEAL), (300, 420, ORANGE)):
        ax.add_patch(
            Wedge(
                (cx_hub, cy_hub), r=0.228, theta1=theta1, theta2=theta2, width=0.048,
                facecolor=col, edgecolor="white", linewidth=0.70, zorder=6.0,
            )
        )
    ax.add_patch(Circle((cx_hub, cy_hub), radius=0.175, facecolor="white", edgecolor=INK, lw=0.80, zorder=6.4))
    ax.text(cx_hub, cy_hub, r"$\otimes$", fontsize=10.6, fontweight="bold", ha="center", va="center", color=INK, zorder=7)

    # Framed 3-tier contraction badge cleanly sitting in wire-free zone beneath hub
    ax.add_patch(
        FancyBboxPatch(
            (cx_hub - 0.40, 1.72), 0.80, 0.74, boxstyle="square,pad=0.0",
            facecolor=SOFT_PILL, edgecolor=MID_SLATE, linewidth=0.68, zorder=4,
        )
    )
    ax.text(cx_hub, 2.32, r"3-Tier $\mathtt{einsum}$", fontsize=5.65, fontweight="bold", ha="center", va="center", color=INK, zorder=7)
    for dx, col in ((-0.28, NAVY), (-0.21, TEAL), (-0.14, ORANGE)):
        ax.add_patch(Circle((cx_hub + dx, 2.09), radius=0.025, facecolor=col, edgecolor=INK, lw=0.35, zorder=7))
    ax.text(cx_hub + 0.11, 2.09, r"$(r_0,r_1,r)$", fontsize=5.45, ha="center", va="center", color=INK, zorder=7)
    ax.text(cx_hub, 1.86, "Eq. (14)", fontsize=5.40, ha="center", va="center", color=INK, zorder=7)

    # Central Hero Card: Lifted WCE Modes [4.58, 6.78] x [0.66, 5.02] (flush top & bottom!)
    x_mid, w_mid = 4.58, 2.20
    y_mid, h_mid = 0.66, 4.36
    _arrow(ax, (cx_hub + 0.24, cy_hub), (x_mid - 0.015, cy_hub), color=NAVY, lw=1.40, scale=9.2, zorder=6)
    ax.text(0.5 * (cx_hub + 0.24 + x_mid), cy_hub + 0.13, r"$\tilde{u}_{\mathbf{\alpha}}$", fontsize=6.1, fontweight="bold", ha="center", va="bottom", color=INK, zorder=7)

    bx_m, by_m, bw_m, bh_m = _draw_card(
        ax, x_mid, y_mid, w_mid, h_mid,
        "Lifted WCE Modes", "Eq. (15)",
        SOFT_TEAL, TEAL, TEAL, lw=1.25, hdr_h=0.30, title_fs=6.25, tag_fs=5.65,
    )

    # Top 55%: Exact deterministic WCE mode family
    in_modes = ax.inset_axes([bx_m, by_m + 0.44 * bh_m, bw_m, 0.55 * bh_m], transform=ax.transData, zorder=4)
    _clean_sub_box(in_modes)
    xg_m = torch.linspace(0.0, 1.0, 64, dtype=torch.float64)[:-1]
    t_m = torch.linspace(0.0, 1.0, 41, dtype=torch.float64)
    u0_m = (0.98 + 0.36 * torch.cos(2.0 * math.pi * xg_m) + 0.14 * torch.sin(4.0 * math.pi * xg_m)).unsqueeze(0)
    idx_m = MultiIndexSet(3, 2)
    with torch.no_grad():
        u_modes = solve_exact_wce_advection_diffusion(
            u0_m, t_m,
            v=torch.tensor([0.45], dtype=torch.float64),
            nu=torch.tensor([0.015], dtype=torch.float64),
            sigma=torch.tensor([0.32], dtype=torch.float64),
            index_set=idx_m,
        )[0].numpy()
    t_np = t_m.numpy()
    ix0 = 8
    in_modes.axvspan(-0.06, 0.085, color=SOFT_TEAL, alpha=0.80, zorder=1)
    for tx in (0.0, 0.5, 1.0):
        in_modes.axvline(tx, color=GRID, ls=":", lw=0.45, zorder=1.5)
    in_modes.axhline(0.0, color=SLATE, lw=0.60, alpha=0.65, zorder=2)

    in_modes.fill_between(t_np, u_modes[0, ix0] - 0.045, u_modes[0, ix0] + 0.045, color=NAVY, alpha=0.11, zorder=2.5)
    in_modes.plot(t_np, u_modes[0, ix0], color=NAVY, lw=1.55, zorder=3.5)
    in_modes.plot(t_np, 1.45 * u_modes[1, ix0], color=TEAL, ls="--", lw=1.25, zorder=3.4)
    in_modes.plot(t_np, 0.85 * u_modes[2, ix0], color=TEAL, ls="--", lw=0.82, alpha=0.45, zorder=3.1)
    in_modes.plot(t_np, 2.85 * u_modes[4, ix0], color=ORANGE, ls="-.", lw=1.15, zorder=3.4)
    in_modes.plot(t_np, 1.75 * u_modes[5, ix0], color=ORANGE, ls=":", lw=0.82, alpha=0.50, zorder=3.1)

    in_modes.scatter([0.0], [u_modes[0, ix0, 0]], s=14.0, color=NAVY, edgecolors="white", lw=0.45, zorder=5)
    in_modes.scatter([0.0], [0.0], s=32.0, color=TEAL_HALO, edgecolors=TEAL, lw=0.55, zorder=5.2)
    in_modes.scatter([0.0], [0.0], s=13.0, color=TEAL, edgecolors=INK, lw=0.50, zorder=6)
    in_modes.set_xlim(-0.06, 1.04)
    in_modes.set_ylim(-0.24, 1.56)
    in_modes.text(0.045, u_modes[0, ix0, 0] + 0.06, r"$\hat{u}_{\mathbf{0}}(x,0)\!=\!u_0(x)$", fontsize=5.35, ha="left", va="bottom", fontweight="bold", color=INK)
    in_modes.text(0.97, 1.04, r"$p=0$", fontsize=5.45, ha="right", va="bottom", fontweight="bold", color=INK)
    in_modes.text(0.97, 0.56, r"$p=1$", fontsize=5.40, ha="right", va="bottom", fontweight="bold", color=INK)
    in_modes.text(0.97, 0.22, r"$p=2$", fontsize=5.40, ha="right", va="bottom", fontweight="bold", color=INK)
    in_modes.text(0.03, -0.08, r"$t\!=\!0$", fontsize=5.15, ha="left", va="top", color=INK)
    in_modes.text(0.99, -0.08, r"$t\!=\!T$", fontsize=5.15, ha="right", va="top", color=INK)

    # Bottom 41%: 3 crisp lifting strips + Hard IC guarantee
    strip_specs = [
        (0.278, SOFT_PILL, CELL_EDGE, (NAVY, NAVY), r"Mean ($p\!=\!0$): $\hat{u}_{\mathbf{0}} = \mathcal{I}_{N_s}[u_0](x) + t\,\tilde{u}_{\mathbf{0}}$", False, 5.55),
        (0.140, SOFT_PILL, CELL_EDGE, (TEAL, ORANGE), r"Chaos ($p\!\geq\!1$): $\hat{u}_{\mathbf{\alpha}} = t\,\sigma^{|\mathbf{\alpha}|}\,\tilde{u}_{\mathbf{\alpha}}$", False, 5.60),
        (0.002, SOFT_TEAL, TEAL, (TEAL, TEAL), r"Hard IC Guarantee: $\mathrm{Var}[\hat{u}(\cdot, 0)] \equiv 0$", True, 5.50),
    ]
    sh = 0.122 * bh_m
    for sy_f, bg_c, bd_c, (bar_top, bar_bot), txt_s, is_bold, fs_s in strip_specs:
        sy = by_m + sy_f * bh_m
        ax.add_patch(
            FancyBboxPatch((bx_m, sy), bw_m, sh, boxstyle="square,pad=0.0", facecolor=bg_c, edgecolor=bd_c, lw=0.72 if is_bold else 0.55, zorder=3)
        )
        ax.add_patch(Rectangle((bx_m, sy + 0.5 * sh), 0.044, 0.5 * sh, facecolor=bar_top, edgecolor="none", zorder=3.6))
        ax.add_patch(Rectangle((bx_m, sy), 0.044, 0.5 * sh, facecolor=bar_bot, edgecolor="none", zorder=3.6))
        ax.text(
            bx_m + 0.068 + 0.5 * (bw_m - 0.068), sy + 0.50 * sh, txt_s,
            fontsize=fs_s, fontweight="bold" if is_bold else "normal", ha="center", va="center", color=INK, zorder=7,
        )

    # ==================== 3. RIGHT ZONE: TWO-WAY OPERATIONAL FORK ====================
    x_r, w_r = 7.16, 2.76         # Right cards: [7.16, 9.92]
    h_r = 2.04
    y_inf, y_trn = 2.98, 0.66     # Flush [0.66, 5.02]

    x_fork = 6.97
    y_fork = 2.84
    y_inf_in = y_inf + 0.50 * h_r
    y_trn_in = y_trn + 0.50 * h_r
    _port(ax, x_mid + w_mid, y_fork, NAVY)
    _polyline(ax, [(x_mid + w_mid + 0.02, y_fork), (x_fork, y_fork), (x_fork, y_inf_in)],
              color=NAVY, lw=1.35, zorder=5, halo_color=HERO_HALO)
    _arrow(ax, (x_fork, y_inf_in), (x_r - 0.015, y_inf_in), color=NAVY, lw=1.35, scale=9.0, zorder=6)
    _port(ax, x_fork, y_fork, ORANGE, radius=0.028, zorder=8.5)
    _polyline(ax, [(x_fork, y_fork), (x_fork, y_trn_in)],
              color=ORANGE, lw=1.20, ls="--", zorder=5.2, halo_color=ORANGE_HALO)
    _arrow(ax, (x_fork, y_trn_in), (x_r - 0.015, y_trn_in), color=ORANGE, lw=1.20, ls="--", scale=8.8, zorder=6)
    ax.text(x_mid + w_mid + 0.11, y_fork - 0.15, r"$\hat{u}_{\mathbf{\alpha}}$", fontsize=6.0, fontweight="bold", ha="center", va="top", color=INK, zorder=7)

    # Top-Right: Inference: 1-Pass UQ
    bx_i, by_i, bw_i, bh_i = _draw_card(
        ax, x_r, y_inf, w_r, h_r,
        "Inference: 1-Pass UQ", r"No $\mathtt{jvp}$ (Eqs. 10–12)",
        SOFT_NAVY, NAVY, NAVY, lw=1.25, hdr_h=0.30, title_fs=6.1, tag_fs=5.35,
    )
    inf_rows = [
        (0.680, r"$\mathbb{E}[\hat{u}] = \hat{u}_{\mathbf{0}}(x,t)$", 0.50),
        (0.345, r"$\mathrm{Var}[\hat{u}] = \sum_{|\mathbf{\alpha}|\geq 1} \hat{u}_{\mathbf{\alpha}}^2$", 0.55),
        (0.010, r"$\mathrm{Cov} = \hat{\mathbf{U}}_t\hat{\mathbf{U}}_t^\top,\; H_{\mathbf{\alpha}}(\mathbf{\xi})$", 0.50),
    ]
    row_w_i = 0.505 * bw_i
    row_h_i = 0.305 * bh_i
    for ry_f, r_txt, vy_f in inf_rows:
        ry_p = by_i + ry_f * bh_i
        ax.add_patch(FancyBboxPatch((bx_i, ry_p), row_w_i, row_h_i, boxstyle="square,pad=0.0", facecolor=SOFT_PILL, edgecolor=CELL_EDGE, lw=0.55, zorder=3))
        ax.add_patch(Rectangle((bx_i, ry_p), 0.042, row_h_i, facecolor=NAVY, edgecolor="none", zorder=3.6))
        ax.text(bx_i + 0.070, ry_p + vy_f * row_h_i, r_txt, fontsize=5.48, ha="left", va="center", color=INK, zorder=7)

    in_inf = ax.inset_axes([bx_i + 0.535 * bw_i, by_i + 0.02 * bh_i, 0.465 * bw_i, 0.96 * bh_i], transform=ax.transData, zorder=4)
    _clean_sub_box(in_inf)
    u_t_snap = u_modes[:, :, 22]
    x_grid_ad = xg_m.numpy()
    xm_i = 0.71 * (x_grid_ad / x_grid_ad[-1])
    mean_end = u_t_snap[0]
    sd_end = np.sqrt(np.sum(u_t_snap[1:] ** 2, axis=0))
    for gy_line in (0.6, 0.9, 1.2):
        in_inf.axhline(gy_line, color=GRID, lw=0.40, alpha=0.45, zorder=1)
    in_inf.fill_between(xm_i, mean_end - 2.0 * sd_end, mean_end + 2.0 * sd_end, color=NAVY, alpha=0.14, zorder=2)
    in_inf.plot(xm_i, mean_end - 2.0 * sd_end, color=NAVY, lw=0.50, alpha=0.38, zorder=2.5)
    in_inf.plot(xm_i, mean_end + 2.0 * sd_end, color=NAVY, lw=0.50, alpha=0.38, zorder=2.5)
    in_inf.fill_between(xm_i, mean_end - sd_end, mean_end + sd_end, color=NAVY, alpha=0.28, zorder=3)
    in_inf.plot(xm_i, mean_end, color=NAVY, lw=1.35, zorder=4)
    in_inf.axvline(0.735, color=SLATE, ls=":", lw=0.65, zorder=2)

    mu_p = float(mean_end[-1])
    sd_p = max(float(sd_end[-1]), 0.16)
    s2_p = math.log(1.0 + (sd_p / mu_p) ** 2)
    mu_ln_p = math.log(mu_p) - 0.5 * s2_p
    u_supp_p = np.linspace(max(0.05, mu_p - 2.4 * sd_p), mu_p + 2.6 * sd_p, 90)
    pdf_ln_p = np.exp(-0.5 * (np.log(u_supp_p) - mu_ln_p) ** 2 / s2_p) / (u_supp_p * math.sqrt(2.0 * math.pi * s2_p))
    pdf_x = 0.755 + 0.205 * (pdf_ln_p / (np.max(pdf_ln_p) + 1e-12))
    in_inf.fill_betweenx(u_supp_p, 0.755, pdf_x, color=NAVY, alpha=0.22, zorder=3)
    in_inf.plot(pdf_x, u_supp_p, color=NAVY, lw=0.95, zorder=4)
    # 10% and 90% quantile ticks matching Fig. 1 Moment Space
    q10 = math.exp(mu_ln_p - 1.2816 * math.sqrt(s2_p))
    q90 = math.exp(mu_ln_p + 1.2816 * math.sqrt(s2_p))
    in_inf.plot([0.755, 0.87], [q10, q10], color=SLATE, lw=0.65, ls="--", zorder=4.2)
    in_inf.plot([0.755, 0.87], [q90, q90], color=SLATE, lw=0.65, ls="--", zorder=4.2)
    in_inf.scatter([0.71], [mu_p], s=8.5, color=NAVY, edgecolors="white", lw=0.35, zorder=5)

    ymin_i = float(np.min(mean_end - 2.3 * sd_end))
    ymax_i = float(np.max(mean_end + 2.3 * sd_end))
    span_i = ymax_i - ymin_i
    in_inf.set_xlim(0.0, 1.0)
    in_inf.set_ylim(ymin_i - 0.10 * span_i, ymax_i + 0.36 * span_i)
    in_inf.text(0.04, ymax_i + 0.29 * span_i, r"$\mathbb{E}[u]\!\pm\!2\mathrm{SD}$", fontsize=5.0, fontweight="bold", va="top", color=INK)
    in_inf.text(0.86, ymax_i + 0.29 * span_i, r"$p(u)$", fontsize=5.0, fontweight="bold", va="top", ha="center", color=INK)

    # Bottom-Right: Training: Label-Free Physics Loss (2 framed step panels)
    bx_t, by_t, bw_t, bh_t = _draw_card(
        ax, x_r, y_trn, w_r, h_r,
        "Training: Physics Loss", "0 MC Data",
        SOFT_ORANGE_PILL, ORANGE, ORANGE, lw=1.05, hdr_h=0.30, title_fs=6.1, tag_fs=5.5,
    )
    # Top Step 1 Panel: WCE PDE Residual
    p1_y, p1_h = by_t + 0.555 * bh_t, 0.435 * bh_t
    ax.add_patch(FancyBboxPatch((bx_t, p1_y), bw_t, p1_h, boxstyle="square,pad=0.0", facecolor=SOFT_PILL, edgecolor=MID_SLATE, lw=0.68, zorder=3))
    ax.add_patch(Rectangle((bx_t, p1_y), 0.044, p1_h, facecolor=ORANGE, edgecolor="none", zorder=3.6))
    ax.text(bx_t + 0.075, p1_y + 0.77 * p1_h, r"1. Rescaled WCE Residual ($\mathtt{jvp}$ ON)", fontsize=5.55, fontweight="bold", ha="left", va="center", color=INK, zorder=7)
    ax.text(bx_t + bw_t - 0.045, p1_y + 0.77 * p1_h, "Eq. (16)", fontsize=5.25, ha="right", va="center", color=INK, zorder=7)
    ax.text(
        bx_t + 0.055 + 0.5 * (bw_t - 0.065), p1_y + 0.32 * p1_h,
        r"$\widetilde{\mathcal{R}}_{\mathbf{\gamma}} = \sigma^{-|\mathbf{\gamma}|}[\partial_t\hat{u}_{\mathbf{\gamma}} - \mathcal{A}\hat{u}_{\mathbf{\gamma}} - \mathcal{N}_{\mathbf{\gamma}}^{\mathrm{sg}} - \sigma\sum_m\sqrt{\gamma_m}\psi_m\hat{g}_{\mathbf{\gamma}-\mathbf{\epsilon}_m}^{\mathrm{sg}}]$",
        fontsize=5.25, ha="center", va="center", color=INK, zorder=7,
    )

    # Downward flow arrow between Step 1 and Step 2
    cx_t = bx_t + 0.50 * bw_t
    _arrow(ax, (cx_t, by_t + 0.548 * bh_t), (cx_t, by_t + 0.440 * bh_t), color=ORANGE, lw=1.15, scale=7.6, zorder=6)

    # Bottom Step 2 Panel: Causal Parseval Loss
    p2_y, p2_h = by_t + 0.005 * bh_t, 0.430 * bh_t
    ax.add_patch(FancyBboxPatch((bx_t, p2_y), bw_t, p2_h, boxstyle="square,pad=0.0", facecolor=SOFT_ORANGE_PILL, edgecolor=ORANGE, lw=0.78, zorder=3))
    ax.add_patch(Rectangle((bx_t, p2_y), 0.044, p2_h, facecolor=ORANGE, edgecolor="none", zorder=3.6))
    ax.text(bx_t + 0.075, p2_y + 0.77 * p2_h, "2. Causal Parseval Loss", fontsize=5.55, fontweight="bold", ha="left", va="center", color=INK, zorder=7)
    ax.text(bx_t + bw_t - 0.045, p2_y + 0.77 * p2_h, "Eq. (19)", fontsize=5.25, ha="right", va="center", color=INK, zorder=7)
    ax.text(
        bx_t + 0.055 + 0.5 * (bw_t - 0.065), p2_y + 0.30 * p2_h,
        r"$\mathcal{L}_{\mathrm{Parseval}}(\Phi) = \frac{1}{N_t}\sum_k w_k \sum_p \lambda_p \sum_{|\mathbf{\gamma}|=p} \|\widetilde{\mathcal{R}}_{\mathbf{\gamma}}(\cdot, t_k)\|_2^2$",
        fontsize=5.30, ha="center", va="center", color=INK, zorder=7,
    )

    # ==================== 4. TOP SKIP WIRE & BOTTOM BACKPROP LOOP (ZERO CROSSINGS) ====================
    x_skip_l = x_in + 0.50 * w_in
    x_skip_r = x_mid + 0.50 * w_mid
    y_skip = 5.58
    _port(ax, x_skip_l, row_ys[0] + row_h, TEAL)
    _port(ax, x_skip_r, y_mid + h_mid, TEAL)
    _polyline(ax, [(x_skip_l, row_ys[0] + row_h + 0.02), (x_skip_l, y_skip), (x_skip_r, y_skip)],
              color=TEAL, lw=1.20, ls="--", zorder=5, halo_color=TEAL_HALO)
    _arrow(ax, (x_skip_r, y_skip), (x_skip_r, y_mid + h_mid + 0.02), color=TEAL, lw=1.20, ls="-", scale=8.8, zorder=6)
    ax.text(
        0.5 * (x_skip_l + x_skip_r), y_skip,
        r"Exact FFT Skip: $\mathcal{I}_{N_s}[u_0](x)$ & Noise Scale $\sigma$",
        ha="center", va="center", fontsize=5.90, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.16", facecolor="white", edgecolor=TEAL, linewidth=0.80), zorder=8,
    )

    x_bp_r = x_r + 0.50 * w_r
    x_bp_l = grp_x0 + 0.50 * grp_w
    y_bp = 0.21
    _port(ax, x_bp_r, y_trn, ORANGE)
    _port(ax, x_bp_l, grp_y0, ORANGE)
    _polyline(ax, [(x_bp_r, y_trn - 0.02), (x_bp_r, y_bp), (x_bp_l, y_bp)],
              color=ORANGE, lw=1.20, ls="--", zorder=5, halo_color=ORANGE_HALO)
    _arrow(ax, (x_bp_l, y_bp), (x_bp_l, grp_y0 - 0.02), color=ORANGE, lw=1.20, ls="--", scale=8.8, zorder=6)
    ax.text(
        0.5 * (x_bp_l + x_bp_r), y_bp,
        r"Backprop: Update Weights $\Phi$ (0 MC Trajectories)",
        ha="center", va="center", fontsize=5.90, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.16", facecolor=SOFT_ORANGE_PILL, edgecolor=ORANGE, linewidth=0.80), zorder=8,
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
