"""Generate authentic TikZ/pgfplots-style DeepONet Architecture figure (Fig. 2) with uniform 13 pt text."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import numpy as np
import torch

from experiments.generate_positioning_mechanism_figures import (
    INK,
    NAVY,
    ORANGE,
    SLATE,
    TEAL,
    _arrow,
    _assert_clean_layout,
)
from src.solvers.advection_diffusion_1d import solve_exact_wce_advection_diffusion
from src.wce.multi_index import MultiIndexSet

FONT_PT = 13.0

# Strict Times New Roman + STIX, pure #000000 text, uniform 13 pt size, Type-42 PDF
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": FONT_PT,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.85,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
    }
)

# Subtle hairline TikZ strokes & neutral muted fills
EDGE_DARK = "#1E293B"
EDGE_LIGHT = "#94A3B8"
RULE_GRAY = "#CBD5E1"
RULE_FAINT = "#E2E8F0"
SUBTLE_BG = "#FAFBFD"
TEAL_DEEP = "#0F766E"
ORANGE_DEEP = "#9A3412"
STIEFEL_FILL = "#CCFBF1"


def _tikz_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = EDGE_DARK,
    lw: float = 0.95,
    ls: str = "-",
    scale: float = 8.5,
    zorder: int = 5,
) -> None:
    _arrow(ax, p0, p1, color=color, lw=lw, ls=ls, scale=scale, zorder=zorder)


def _polyline(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str = EDGE_DARK,
    lw: float = 0.95,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    ax.plot(
        [p[0] for p in pts],
        [p[1] for p in pts],
        color=color,
        lw=lw,
        ls=ls,
        solid_capstyle="butt",
        solid_joinstyle="miter",
        zorder=zorder,
    )


def _draw_panel(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    title: str,
    lw: float = 0.95,
    hdr_h: float = 0.38,
) -> float:
    """Draw a flat hairline TikZ frame with a thin horizontal header rule on pure white."""
    ax.add_patch(
        Rectangle(
            (x0, y0), w, h,
            facecolor="white", edgecolor=EDGE_DARK, linewidth=lw, zorder=2,
        )
    )
    y_rule = y0 + h - hdr_h
    ax.plot([x0, x0 + w], [y_rule, y_rule], color=RULE_GRAY, lw=0.65, zorder=3)
    ax.text(
        x0 + 0.50 * w, y0 + h - 0.50 * hdr_h, title,
        ha="center", va="center", fontsize=FONT_PT, fontweight="bold", color=INK, zorder=6,
    )
    return y_rule


def _draw_tikz_mlp(
    ax: plt.Axes,
    x_left: float,
    yc: float,
    stiefel: bool = False,
) -> None:
    """Draw an authentic TikZ circular-neuron feedforward graph (or MLP + E^orth matrix)."""
    if not stiefel:
        layer_xs = [x_left + 0.02, x_left + 0.145, x_left + 0.270, x_left + 0.395]
        counts = [3, 4, 4, 3]
        dy = 0.145
        coords: list[list[tuple[float, float]]] = []
        for lx, n_nodes in zip(layer_xs, counts):
            ys = [yc + (k - 0.5 * (n_nodes - 1)) * dy for k in range(n_nodes)]
            coords.append([(lx, y) for y in ys])
        for li in range(len(coords) - 1):
            for x1, y1 in coords[li]:
                for x2, y2 in coords[li + 1]:
                    ax.plot([x1, x2], [y1, y2], color=EDGE_LIGHT, lw=0.35, zorder=3.2)
        for layer in coords:
            for nx, ny in layer:
                ax.add_patch(
                    Circle((nx, ny), radius=0.025, facecolor="white", edgecolor=EDGE_DARK, linewidth=0.65, zorder=4)
                )
        return

    # Orth-Init Chaos Head: compact 2->3->2 neuron graph above + 3x4 E^orth matrix below -> (+)
    top_yc = yc + 0.185
    layer_xs = [x_left + 0.015, x_left + 0.130, x_left + 0.245]
    counts = [2, 3, 2]
    dy = 0.115
    coords = []
    for lx, n_nodes in zip(layer_xs, counts):
        ys = [top_yc + (k - 0.5 * (n_nodes - 1)) * dy for k in range(n_nodes)]
        coords.append([(lx, y) for y in ys])
    for li in range(len(coords) - 1):
        for x1, y1 in coords[li]:
            for x2, y2 in coords[li + 1]:
                ax.plot([x1, x2], [y1, y2], color=EDGE_LIGHT, lw=0.35, zorder=3.2)
    for layer in coords:
        for nx, ny in layer:
            ax.add_patch(
                Circle((nx, ny), radius=0.022, facecolor="white", edgecolor=EDGE_DARK, linewidth=0.62, zorder=4)
            )

    mx0, my0 = x_left + 0.035, yc - 0.305
    cw, ch = 0.056, 0.056
    for ri in range(3):
        for ci in range(4):
            fill = STIEFEL_FILL if ri == ci else "white"
            ax.add_patch(
                Rectangle(
                    (mx0 + ci * cw, my0 + (2 - ri) * ch), cw, ch,
                    facecolor=fill, edgecolor=TEAL_DEEP, linewidth=0.52, zorder=4,
                )
            )

    px, py = x_left + 0.400, yc
    ax.plot([layer_xs[-1] + 0.024, px - 0.035], [top_yc, py + 0.014], color=EDGE_DARK, lw=0.65, zorder=3.5)
    ax.plot([mx0 + 4 * cw, px - 0.035], [my0 + 1.5 * ch, py - 0.014], color=TEAL_DEEP, lw=0.65, zorder=3.5)
    ax.add_patch(Circle((px, py), radius=0.035, facecolor="white", edgecolor=EDGE_DARK, linewidth=0.68, zorder=4.5))
    ax.plot([px - 0.018, px + 0.018], [py, py], color=INK, lw=0.68, zorder=4.8)
    ax.plot([px, px], [py - 0.018, py + 0.018], color=INK, lw=0.68, zorder=4.8)


def _assert_uniform_font_and_layout(fig: plt.Figure, name: str, expected_pt: float) -> None:
    """Assert 0 overlaps, 0 clipping, and exact uniform expected_pt font size on all visible labels."""
    _assert_clean_layout(fig, name)
    mismatched = [
        f"'{t.get_text().strip()}' ({t.get_fontsize()} pt)"
        for t in fig.findobj(mpl.text.Text)
        if t.get_text().strip() and t.get_visible() and abs(float(t.get_fontsize()) - expected_pt) > 1e-6
    ]
    if mismatched:
        raise RuntimeError(f"Non-{expected_pt}pt text found in {name}: " + ", ".join(mismatched))
    print(f"[font_check] {name}: all visible text elements verified at exact {expected_pt:.1f} pt")


def generate_architecture_figure(out_stem: Path) -> None:
    """Build Figure 2: Clean academic TikZ/pgfplots DeepONet schematic with uniform 13 pt labels."""
    # Canvas 8.50 x 5.62 in (1 unit = 1 inch); scales cleanly to 6.55 in (\textwidth) at ~10.0 pt effective print text
    fig = plt.figure(figsize=(8.50, 5.62))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 8.50)
    ax.set_ylim(-0.12, 5.50)
    ax.axis("off")

    row_ycs = [4.16, 3.04, 1.92, 0.80]

    # ==================== 1. OPERATOR INPUTS (LEFT COLUMN) ====================
    # Row 1: Classic Lu et al. (2021) DeepONet branch sensor curve
    x_plot0, x_plot1 = 0.14, 0.94
    y_ax0 = 3.78
    _tikz_arrow(ax, (x_plot0 - 0.04, y_ax0), (x_plot1 + 0.08, y_ax0), color=INK, lw=0.75, scale=6.5, zorder=4)
    _tikz_arrow(ax, (x_plot0, y_ax0 - 0.04), (x_plot0, 4.30), color=INK, lw=0.75, scale=6.5, zorder=4)
    xs_u0 = np.linspace(0.0, 1.0, 60)
    x_draw = x_plot0 + 0.04 + (x_plot1 - x_plot0 - 0.04) * xs_u0
    y_draw = y_ax0 + 0.24 + 0.12 * np.sin(2.0 * math.pi * xs_u0) + 0.045 * np.cos(4.0 * math.pi * xs_u0)
    ax.plot(x_draw, y_draw, color=NAVY, lw=1.35, zorder=3.5)
    sens_idx = [4, 14, 24, 34, 44, 54]
    for si in sens_idx:
        ax.plot([x_draw[si], x_draw[si]], [y_ax0, y_draw[si]], color=SLATE, ls=":", lw=0.65, zorder=3.2)
    ax.scatter(
        x_draw[sens_idx], y_draw[sens_idx],
        s=18.0, facecolor="white", edgecolor=NAVY, linewidths=0.95, zorder=5,
    )
    ax.text(0.54, 4.36, r"$u_0(x_s),\,\tilde{\mathbf{\theta}}$", fontsize=FONT_PT, ha="center", va="bottom", color=INK, zorder=6)

    # Rows 2-4: Flat hairline TikZ coordinate/chaos input boxes
    x_in, w_in, h_in = 0.05, 0.98, 0.84
    flat_inputs = [
        (r"$x \in [0, L)$", r"$\mathbf{\zeta}_{F_x}^{(x)}(x)$"),
        (r"$t \in [0, T]$", r"$\mathbf{\zeta}_{F_t}^{(t)}(t)$"),
        (r"$\mathbf{\alpha} \in \mathcal{J}_{M,P}$", r"$\mathbf{\phi}(\mathbf{\alpha})$"),
    ]
    for yc, (top_l, bot_l) in zip(row_ycs[1:], flat_inputs):
        ax.add_patch(
            Rectangle((x_in, yc - 0.5 * h_in), w_in, h_in, facecolor="white", edgecolor=EDGE_DARK, lw=0.88, zorder=2)
        )
        ax.text(x_in + 0.5 * w_in, yc + 0.18, top_l, fontsize=FONT_PT, fontweight="bold", ha="center", va="center", color=INK, zorder=6)
        ax.text(x_in + 0.5 * w_in, yc - 0.18, bot_l, fontsize=FONT_PT, ha="center", va="center", color=INK, zorder=6)

    # ==================== 2. FOUR SEPARABLE SUB-NETWORKS ====================
    x_net, w_net, h_net = 1.26, 2.00, 0.90
    grp_x0, grp_y0, grp_w, grp_h = 1.19, 0.28, 2.14, 4.40
    ax.add_patch(
        Rectangle(
            (grp_x0, grp_y0), grp_w, grp_h,
            facecolor="none", edgecolor=EDGE_LIGHT, linestyle="--", linewidth=0.78, zorder=1,
        )
    )
    ax.text(
        grp_x0 + 0.5 * grp_w, grp_y0 + grp_h + 0.05,
        r"4 Separable Sub-Networks",
        fontsize=FONT_PT, fontweight="bold", ha="center", va="bottom", color=INK, zorder=6,
    )

    net_specs = [
        ("Branch MLP", r"$\mathbf{b}(u_0,\tilde{\mathbf{\theta}})\in\mathbb{R}^r$", False),
        ("Spatial Trunk", r"$\mathbf{\tau}^{(x)},\partial_x\mathbf{\tau}^{(x)},\partial_{xx}\mathbf{\tau}^{(x)}$", False),
        ("Temporal Trunk", r"$\mathbf{\tau}^{(t)},\partial_t\mathbf{\tau}^{(t)}$", False),
        ("Orth-Init Head", r"$\mathbf{c}_{\mathrm{MLP}}+\mathbf{E}_{\mathbf{\alpha}}^{\mathrm{orth}}$", True),
    ]
    for ri, (yc, (ntitle, nmath, is_stiefel)) in enumerate(zip(row_ycs, net_specs)):
        ax.add_patch(
            Rectangle((x_net, yc - 0.5 * h_net), w_net, h_net, facecolor=SUBTLE_BG, edgecolor=EDGE_DARK, lw=0.92, zorder=2)
        )
        _draw_tikz_mlp(ax, x_net + 0.08, yc, stiefel=is_stiefel)
        ax.text(x_net + 0.59, yc + 0.19, ntitle, fontsize=FONT_PT, fontweight="bold", ha="left", va="center", color=INK, zorder=6)
        ax.text(x_net + 0.59, yc - 0.19, nmath, fontsize=FONT_PT, ha="left", va="center", color=INK, zorder=6)

        x_arr_start = 1.03 if ri == 0 else x_in + w_in
        _tikz_arrow(ax, (x_arr_start, yc), (x_net - 0.005, yc), color=EDGE_DARK, lw=0.95, scale=8.2, zorder=5)

    # ==================== 3. CONTRACTION (x) -> IC LIFTING ====================
    x_bus = 3.40
    cx_hub, cy_hub = 3.78, 2.48
    _polyline(ax, [(x_bus, row_ycs[-1]), (x_bus, row_ycs[0])], color=EDGE_DARK, lw=0.98, zorder=4)
    for yc in row_ycs:
        _polyline(ax, [(x_net + w_net, yc), (x_bus, yc)], color=EDGE_DARK, lw=0.98, zorder=4)
    _tikz_arrow(ax, (x_bus, cy_hub), (cx_hub - 0.17, cy_hub), color=EDGE_DARK, lw=1.00, scale=8.5, zorder=5)

    ax.add_patch(Circle((cx_hub, cy_hub), radius=0.165, facecolor="white", edgecolor=INK, lw=1.00, zorder=5))
    ax.text(cx_hub, cy_hub, r"$\otimes$", fontsize=FONT_PT, fontweight="bold", ha="center", va="center", color=INK, zorder=6)
    ax.text(cx_hub, cy_hub - 0.25, r"$\mathtt{einsum}$", fontsize=FONT_PT, fontweight="bold", ha="center", va="top", color=INK, zorder=6)
    ax.text(cx_hub, cy_hub - 0.52, "Eq. (13)", fontsize=FONT_PT, ha="center", va="top", color=INK, zorder=6)

    # Central Hairline Frame: IC Lifting (Eq. 14) [4.16, 5.84] x [0.35, 4.61]
    x_mid, w_mid = 4.16, 1.68
    y_mid, h_mid = 0.35, 4.26
    _tikz_arrow(ax, (cx_hub + 0.17, cy_hub), (x_mid - 0.005, cy_hub), color=EDGE_DARK, lw=1.00, scale=8.5, zorder=5)
    ax.text(0.5 * (cx_hub + 0.17 + x_mid), cy_hub + 0.10, r"$\tilde{u}_{\mathbf{\alpha}}$", fontsize=FONT_PT, fontweight="bold", ha="center", va="bottom", color=INK, zorder=6)

    y_rule_m = _draw_panel(ax, x_mid, y_mid, w_mid, h_mid, "IC Lifting (Eq. 14)", lw=0.95, hdr_h=0.38)

    # Top pgfplots-style despined mode trajectories
    in_modes = ax.inset_axes([x_mid + 0.09, 1.92, w_mid - 0.18, y_rule_m - 1.98], transform=ax.transData, zorder=4)
    for sp in ("top", "right", "bottom", "left"):
        in_modes.spines[sp].set_visible(False)
    in_modes.set_xticks([])
    in_modes.set_yticks([])
    in_modes.set_facecolor("none")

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

    for tx in (0.5, 1.0):
        in_modes.plot([tx, tx], [0.0, 1.38], color=RULE_GRAY, ls=":", lw=0.55, zorder=1)
    for ty in (0.5, 1.0):
        in_modes.plot([0.0, 1.0], [ty, ty], color=RULE_GRAY, ls=":", lw=0.55, zorder=1)

    in_modes.add_patch(
        FancyArrowPatch((-0.03, 0.0), (1.07, 0.0), arrowstyle="-|>", mutation_scale=6.5, color=INK, linewidth=0.78, zorder=2.5)
    )
    in_modes.add_patch(
        FancyArrowPatch((0.0, -0.10), (0.0, 1.48), arrowstyle="-|>", mutation_scale=6.5, color=INK, linewidth=0.78, zorder=2.5)
    )

    in_modes.plot(t_np, u_modes[0, ix0], color=INK, lw=1.60, zorder=3.5)
    in_modes.plot(t_np, 1.45 * u_modes[1, ix0], color=TEAL, ls="--", lw=1.40, zorder=3.4)
    in_modes.plot(t_np, 2.85 * u_modes[4, ix0], color=ORANGE, ls="-.", lw=1.35, zorder=3.4)

    in_modes.scatter([0.0], [u_modes[0, ix0, 0]], s=24.0, facecolor="white", edgecolor=NAVY, lw=1.05, zorder=5)
    in_modes.scatter([0.0], [0.0], s=24.0, facecolor="white", edgecolor=TEAL_DEEP, lw=1.05, zorder=5)

    in_modes.set_xlim(-0.10, 1.12)
    in_modes.set_ylim(-0.32, 1.62)
    in_modes.text(0.08, u_modes[0, ix0, 0] + 0.08, r"$u_0$", fontsize=FONT_PT, ha="left", va="bottom", fontweight="bold", color=INK)
    in_modes.text(0.98, 1.03, r"$p\!=\!0$", fontsize=FONT_PT, ha="right", va="bottom", fontweight="bold", color=INK)
    in_modes.text(0.98, 0.56, r"$p\!=\!1$", fontsize=FONT_PT, ha="right", va="bottom", fontweight="bold", color=INK)
    in_modes.text(0.98, 0.21, r"$p\!=\!2$", fontsize=FONT_PT, ha="right", va="bottom", fontweight="bold", color=INK)
    in_modes.text(0.05, -0.10, r"$0$", fontsize=FONT_PT, ha="left", va="top", color=INK)
    in_modes.text(1.01, -0.10, r"$T$", fontsize=FONT_PT, ha="right", va="top", color=INK)

    ax.plot([x_mid + 0.08, x_mid + w_mid - 0.08], [1.80, 1.80], color=RULE_GRAY, lw=0.65, zorder=3)

    xc_m = x_mid + 0.50 * w_mid
    ax.text(xc_m, 1.50, r"$\hat{u}_{\mathbf{0}} = \mathcal{I}_{N_s}[u_0] + t\,\tilde{u}_{\mathbf{0}}$", fontsize=FONT_PT, ha="center", va="center", color=INK, zorder=6)
    ax.text(xc_m, 1.05, r"$\hat{u}_{\mathbf{\alpha}} = t\,\sigma^{|\mathbf{\alpha}|}\,\tilde{u}_{\mathbf{\alpha}}$", fontsize=FONT_PT, ha="center", va="center", color=INK, zorder=6)
    ax.text(xc_m, 0.60, r"$\mathrm{Var}[\hat{u}(\cdot, 0)] \equiv 0$", fontsize=FONT_PT, fontweight="bold", ha="center", va="center", color=INK, zorder=6)

    # ==================== 4. RIGHT ZONE: INFERENCE & TRAINING FORK ====================
    x_r, w_r = 6.18, 2.27
    h_r = 2.03
    y_inf, y_trn = 2.58, 0.35
    y_inf_c = y_inf + 0.50 * h_r
    y_trn_c = y_trn + 0.50 * h_r

    x_fork, y_fork = 6.05, 2.48
    _polyline(ax, [(x_mid + w_mid, y_fork), (x_fork, y_fork), (x_fork, y_inf_c)], color=EDGE_DARK, lw=0.98, zorder=4)
    _tikz_arrow(ax, (x_fork, y_inf_c), (x_r - 0.005, y_inf_c), color=EDGE_DARK, lw=0.98, scale=8.5, zorder=5)
    _polyline(ax, [(x_fork, y_fork), (x_fork, y_trn_c)], color=ORANGE_DEEP, lw=0.98, ls="--", zorder=4.2)
    _tikz_arrow(ax, (x_fork, y_trn_c), (x_r - 0.005, y_trn_c), color=ORANGE_DEEP, lw=0.98, ls="--", scale=8.5, zorder=5)
    ax.text(0.5 * (x_mid + w_mid + x_fork), y_fork + 0.10, r"$\hat{u}_{\mathbf{\alpha}}$", fontsize=FONT_PT, fontweight="bold", ha="center", va="bottom", color=INK, zorder=6)

    # Top-Right Frame: 1-Pass UQ (Eqs. 9-11)
    y_rule_i = _draw_panel(ax, x_r, y_inf, w_r, h_r, "1-Pass UQ (Eqs. 9–11)", lw=0.95, hdr_h=0.38)
    ax.text(x_r + 0.08, 3.92, r"$\mathbb{E}[\hat{u}] = \hat{u}_{\mathbf{0}}(x,t)$", fontsize=FONT_PT, ha="left", va="center", color=INK, zorder=6)
    ax.text(x_r + 0.08, 3.37, r"$\mathrm{Var}[\hat{u}] = \sum_{\mathbf{\alpha}\neq\mathbf{0}} \hat{u}_{\mathbf{\alpha}}^2$", fontsize=FONT_PT, ha="left", va="center", color=INK, zorder=6)
    ax.text(x_r + 0.08, 2.82, r"$\mathrm{Cov} = \hat{\mathbf{U}}_{\neq\mathbf{0}}\hat{\mathbf{U}}_{\neq\mathbf{0}}^\top$", fontsize=FONT_PT, ha="left", va="center", color=INK, zorder=6)

    in_inf = ax.inset_axes([x_r + 1.32, y_inf + 0.08, w_r - 1.38, y_rule_i - (y_inf + 0.14)], transform=ax.transData, zorder=4)
    for sp in ("top", "right"):
        in_inf.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        in_inf.spines[sp].set_linewidth(0.75)
        in_inf.spines[sp].set_color(INK)
    in_inf.set_xticks([])
    in_inf.set_yticks([])
    in_inf.set_facecolor("none")

    u_t_snap = u_modes[:, :, 22]
    x_grid_ad = xg_m.numpy()
    xm_i = 0.68 * (x_grid_ad / x_grid_ad[-1])
    mean_end = u_t_snap[0]
    sd_end = np.sqrt(np.sum(u_t_snap[1:] ** 2, axis=0))

    in_inf.fill_between(xm_i, mean_end - 2.0 * sd_end, mean_end + 2.0 * sd_end, color="#E2E8F0", alpha=0.80, zorder=2)
    in_inf.fill_between(xm_i, mean_end - sd_end, mean_end + sd_end, color="#CBD5E1", alpha=0.85, zorder=2.5)
    in_inf.plot(xm_i, mean_end - 2.0 * sd_end, color=ORANGE, ls=":", lw=1.05, zorder=3)
    in_inf.plot(xm_i, mean_end + 2.0 * sd_end, color=ORANGE, ls=":", lw=1.05, zorder=3)
    in_inf.plot(xm_i, mean_end, color=INK, lw=1.45, zorder=4)
    in_inf.axvline(0.72, color=SLATE, ls=":", lw=0.72, zorder=2)

    mu_p = float(mean_end[-1])
    sd_p = max(float(sd_end[-1]), 0.16)
    s2_p = math.log(1.0 + (sd_p / mu_p) ** 2)
    mu_ln_p = math.log(mu_p) - 0.5 * s2_p
    u_supp_p = np.linspace(max(0.05, mu_p - 2.4 * sd_p), mu_p + 2.6 * sd_p, 90)
    pdf_ln_p = np.exp(-0.5 * (np.log(u_supp_p) - mu_ln_p) ** 2 / s2_p) / (u_supp_p * math.sqrt(2.0 * math.pi * s2_p))
    pdf_x = 0.74 + 0.22 * (pdf_ln_p / (np.max(pdf_ln_p) + 1e-12))
    in_inf.fill_betweenx(u_supp_p, 0.74, pdf_x, color=NAVY, alpha=0.16, zorder=3)
    in_inf.plot(pdf_x, u_supp_p, color=NAVY, lw=1.10, zorder=4)
    in_inf.scatter([0.68], [mu_p], s=14.0, facecolor="white", edgecolor=NAVY, lw=0.95, zorder=5)

    ymin_i = float(np.min(mean_end - 2.3 * sd_end))
    ymax_i = float(np.max(mean_end + 2.3 * sd_end))
    span_i = ymax_i - ymin_i
    in_inf.set_xlim(0.0, 1.0)
    in_inf.set_ylim(ymin_i - 0.10 * span_i, ymax_i + 0.42 * span_i)
    in_inf.text(0.32, ymax_i + 0.36 * span_i, r"$\hat{u}$", fontsize=FONT_PT, fontweight="bold", va="top", ha="center", color=INK)
    in_inf.text(0.84, ymax_i + 0.36 * span_i, r"$p$", fontsize=FONT_PT, fontweight="bold", va="top", ha="center", color=INK)

    # Bottom-Right Frame: Physics Loss (0 MC)
    _draw_panel(ax, x_r, y_trn, w_r, h_r, "Physics Loss (0 MC)", lw=0.95, hdr_h=0.38)
    xc_t = x_r + 0.50 * w_r
    ax.text(
        xc_t, 1.65,
        r"$\widetilde{\mathcal{R}}_{\mathbf{\gamma}} = \sigma^{-|\mathbf{\gamma}|}\mathcal{R}_{\mathbf{\gamma}}(\hat{u}) = \mathcal{O}(1)$",
        fontsize=FONT_PT, ha="center", va="center", color=INK, zorder=6,
    )
    ax.plot([x_r + 0.09, x_r + w_r - 0.09], [1.32, 1.32], color=RULE_FAINT, lw=0.65, zorder=3)
    ax.text(
        xc_t, 0.85,
        r"$\mathcal{L}_{\mathrm{Parseval}} = \frac{1}{N_t}\sum_{k,p} w_k\lambda_p\|\widetilde{\mathcal{R}}_{\mathbf{\gamma}}\|_2^2$",
        fontsize=FONT_PT, ha="center", va="center", color=INK, zorder=6,
    )

    # ==================== 5. TOP FFT SKIP & BOTTOM GRADIENT WIRES ====================
    x_skip_l = 0.54
    x_skip_r = x_mid + 0.50 * w_mid
    y_skip = 5.24
    _polyline(ax, [(x_skip_l, 4.66), (x_skip_l, y_skip), (x_skip_r, y_skip)], color=TEAL_DEEP, lw=1.00, ls="--", zorder=4)
    _tikz_arrow(ax, (x_skip_r, y_skip), (x_skip_r, y_mid + h_mid + 0.005), color=TEAL_DEEP, lw=1.00, ls="--", scale=8.5, zorder=5)
    ax.text(
        0.5 * (x_skip_l + x_skip_r), y_skip,
        r"Exact FFT skip: $\mathcal{I}_{N_s}[u_0](x),\;\sigma$",
        ha="center", va="center", fontsize=FONT_PT, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none"), zorder=7,
    )

    x_bp_r = x_r + 0.50 * w_r
    x_bp_l = grp_x0 + 0.50 * grp_w
    y_bp = 0.04
    _polyline(ax, [(x_bp_r, y_trn), (x_bp_r, y_bp), (x_bp_l, y_bp)], color=ORANGE_DEEP, lw=1.00, ls="--", zorder=4)
    _tikz_arrow(ax, (x_bp_l, y_bp), (x_bp_l, grp_y0 - 0.005), color=ORANGE_DEEP, lw=1.00, ls="--", scale=8.5, zorder=5)
    ax.text(
        0.5 * (x_bp_l + x_bp_r), y_bp,
        r"Update $\Phi$ via $g_\Phi^{\mathrm{sg}} = \mathrm{AD}_{\mathrm{sg}}[\mathcal{L}_{\mathrm{Parseval}}]$ ($0$ MC)",
        ha="center", va="center", fontsize=FONT_PT, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none"), zorder=7,
    )

    _assert_uniform_font_and_layout(fig, out_stem.name, FONT_PT)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out_stem}.pdf and {out_stem}.png")


def main() -> None:
    generate_architecture_figure(Path("paper/figures/fig1_architecture"))


if __name__ == "__main__":
    main()
