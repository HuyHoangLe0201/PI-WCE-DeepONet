"""Generate iconic, uncluttered left-to-right DeepONet Architecture figure (Fig. 2) at 1:1 width."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np
import torch

from experiments.generate_positioning_mechanism_figures import (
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
    title_fs: float = 6.3,
    tag_fs: float = 5.7,
) -> tuple[float, float, float, float]:
    """Draw a clean card with soft shadow, semantic left bar, twin header, and interior bounds."""
    ax.add_patch(
        FancyBboxPatch(
            (x0 + 0.032, y0 - 0.032), w, h, boxstyle="square,pad=0.0",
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
            (x0, y0 + h - hdr_h), 0.058, hdr_h,
            facecolor=accent_color, edgecolor="none", zorder=3.5,
        )
    )
    ax.text(
        x0 + 0.105, y0 + h - 0.50 * hdr_h, left_title,
        ha="left", va="center", fontsize=title_fs, fontweight="bold", color=INK, zorder=7,
    )
    if right_tag:
        ax.text(
            x0 + w - 0.070, y0 + h - 0.50 * hdr_h, right_tag,
            ha="right", va="center", fontsize=tag_fs, color=INK, zorder=7,
        )
    pad_x, pad_b, pad_t = 0.09, 0.07, 0.06
    return (x0 + pad_x, y0 + pad_b, w - 2 * pad_x, h - hdr_h - pad_b - pad_t)


def _port(ax: plt.Axes, x: float, y: float, color: str, radius: float = 0.034, zorder: int = 8) -> None:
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


def generate_architecture_figure(out_stem: Path) -> None:
    """Build Figure 2: Clean Left-to-Right DeepONet Spine Architecture (6.55 x 3.80 in)."""
    # Exact 1:1 cas-sc \textwidth = 6.55 in; isotropic coordinate aspect (0.655 in/unit)
    fig = plt.figure(figsize=(6.55, 3.80))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 5.80)
    ax.axis("off")

    # ==================== 1. LEFT ZONE: CLASSIC DEEPONET INPUTS & 4 SUB-NETWORKS ====================
    x_in, w_in = 0.08, 1.22       # Inputs: [0.08, 1.30]
    x_net, w_net = 1.56, 1.88     # 4 Sub-Networks: [1.56, 3.44]
    row_h = 0.88
    row_ys = [4.14, 2.98, 1.82, 0.66]  # Evenly spaced [0.66, 5.02]

    # Subtle group box around 4 Sub-Networks
    grp_x0, grp_y0, grp_w, grp_h = x_net - 0.08, 0.56, w_net + 0.16, 4.56
    ax.add_patch(
        FancyBboxPatch(
            (grp_x0, grp_y0), grp_w, grp_h, boxstyle="square,pad=0.0",
            facecolor=SOFT_PILL, edgecolor=MID_SLATE, linestyle="--", linewidth=0.78, zorder=0.5,
        )
    )
    ax.text(
        grp_x0 + 0.5 * grp_w, grp_y0 + grp_h + 0.02,
        r"4 Sub-Networks  ($\mathcal{O}(N_x\!+\!N_t)$ AD)",
        ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=INK, zorder=7,
    )

    inputs_spec = [
        ("IC & Params", r"$(\mathbf{u}_0^{\mathrm{sens}}, \tilde{\mathbf{\theta}})$"),
        (r"Space $x\!\in\![0,L)$", r"Periodic $\mathbf{\zeta}_{F_x}^{(x)}$"),
        (r"Time $t\!\in\![0,T]$", r"Fourier $\mathbf{\zeta}_{F_t}^{(t)}$"),
        (r"Chaos $\mathbf{\alpha}\!\in\!\mathcal{J}_{M,P}$", r"Features $\mathbf{\phi}(\mathbf{\alpha})$"),
    ]
    nets_spec = [
        ("Gated Branch MLP", r"$\mathbf{b} \in \mathbb{R}^r$ (Mod-MLP)", SOFT_NAVY, NAVY),
        (r"1D Spatial Trunk + $\mathtt{jvp}$", r"$\mathbf{\tau}^{(x)}, \partial_x\mathbf{\tau}^{(x)}, \partial_{xx}\mathbf{\tau}^{(x)}$", SOFT_NAVY, NAVY),
        (r"1D Temporal Trunk + $\mathtt{jvp}$", r"$\mathbf{\tau}^{(t)}, \partial_t\mathbf{\tau}^{(t)}$", SOFT_NAVY, NAVY),
        ("Stiefel Chaos Head", r"$\mathbf{c}_{\mathrm{MLP}}(\mathbf{\phi}) + \mathbf{E}_{\mathbf{\alpha}}^{\mathrm{orth}}$", SOFT_TEAL, TEAL),
    ]

    for ry, (in_t, in_s), (net_t, net_s, nhdr, ncol), is_stiefel in zip(
        row_ys, inputs_spec, nets_spec, [False, False, False, True]
    ):
        # Clean input card
        ax.add_patch(FancyBboxPatch((x_in + 0.028, ry - 0.028), w_in, row_h, boxstyle="square,pad=0.0",
                                    facecolor=SHADOW, edgecolor="none", alpha=0.80, zorder=1))
        ax.add_patch(FancyBboxPatch((x_in, ry), w_in, row_h, boxstyle="square,pad=0.0",
                                    facecolor=SOFT_SLATE, edgecolor=SLATE, lw=0.90, zorder=2))
        ax.text(x_in + 0.5 * w_in, ry + 0.64 * row_h, in_t, fontsize=6.0, fontweight="bold", ha="center", va="center", color=INK, zorder=5)
        ax.text(x_in + 0.5 * w_in, ry + 0.28 * row_h, in_s, fontsize=5.8, ha="center", va="center", color=INK, zorder=5)

        # Clean Sub-Network card with crisp left neural layer icon + large formula
        bx_n, by_n, bw_n, bh_n = _draw_card(
            ax, x_net, ry, w_net, row_h, net_t, "", nhdr, ncol, ncol, lw=1.05, hdr_h=0.29, title_fs=6.1,
        )
        # Subtle 3-capsule MLP or Stiefel block icon on left 22% (zero extra text boxes!)
        icon_x0 = bx_n + 0.02
        ym_b = by_n + 0.50 * bh_n
        if not is_stiefel:
            layer_xs = [icon_x0 + 0.03, icon_x0 + 0.14, icon_x0 + 0.25]
            for li in range(2):
                for y1 in (-0.09, 0.0, 0.09):
                    for y2 in (-0.09, 0.0, 0.09):
                        ax.plot([layer_xs[li] + 0.03, layer_xs[li + 1] - 0.03], [ym_b + y1, ym_b + y2], color=GRID, lw=0.45, zorder=3)
            for lx in layer_xs:
                ax.add_patch(FancyBboxPatch((lx - 0.032, ym_b - 0.14), 0.064, 0.28,
                                            boxstyle="round,pad=0.01,rounding_size=0.025",
                                            facecolor=HERO_HALO, edgecolor=NAVY, lw=0.60, zorder=4))
        else:
            # Dual path icon: top MLP + bottom E^orth bars
            ax.add_patch(Rectangle((icon_x0 + 0.01, ym_b + 0.03), 0.24, 0.11, facecolor=SOFT_SLATE, edgecolor=SLATE, lw=0.60, zorder=4))
            ax.add_patch(Rectangle((icon_x0 + 0.01, ym_b - 0.14), 0.24, 0.11, facecolor=SOFT_TEAL, edgecolor=TEAL, lw=0.65, zorder=4))
            for kd in range(4):
                ax.plot([icon_x0 + 0.05 + kd * 0.05, icon_x0 + 0.05 + kd * 0.05], [ym_b - 0.14, ym_b - 0.03], color=TEAL, lw=0.50, zorder=4.5)
        ax.text(bx_n + 0.62 * bw_n, by_n + 0.48 * bh_n, net_s, fontsize=5.85, ha="center", va="center", color=INK, zorder=7)

        # Input -> Net arrow
        ym = ry + 0.5 * row_h
        _port(ax, x_in + w_in, ym, SLATE)
        _arrow(ax, (x_in + w_in + 0.02, ym), (x_net - 0.015, ym), color=SLATE, lw=1.10, scale=8.2, zorder=6)

    # ==================== 2. CENTER ZONE: (x) CONTRACTION HUB -> LIFTED WCE MODES ====================
    cx_hub, cy_hub = 4.02, 2.84
    bus_x = 3.60
    net_cols = [NAVY, NAVY, NAVY, TEAL]
    _polyline(ax, [(bus_x, row_ys[-1] + 0.5 * row_h), (bus_x, row_ys[0] + 0.5 * row_h)],
              color=NAVY, lw=1.25, zorder=4.5, halo_color=HERO_HALO)
    for ry, ncol in zip(row_ys, net_cols):
        ym = ry + 0.5 * row_h
        _port(ax, x_net + w_net, ym, ncol)
        _polyline(ax, [(x_net + w_net + 0.02, ym), (bus_x, ym)], color=ncol, lw=1.10, zorder=4.8)
        ax.add_patch(Circle((bus_x, ym), radius=0.024, facecolor=ncol, edgecolor="white", lw=0.35, zorder=6.5))
    _polyline(ax, [(bus_x, cy_hub), (cx_hub - 0.21, cy_hub)], color=NAVY, lw=1.35, zorder=5, halo_color=HERO_HALO)

    # (x) 3-Tier Contraction Hub (label cleanly sits in wire-free whitespace beneath!)
    ax.add_patch(Circle((cx_hub, cy_hub), radius=0.255, facecolor=HERO_HALO, edgecolor="none", zorder=5.5))
    ax.add_patch(Circle((cx_hub, cy_hub), radius=0.20, facecolor="white", edgecolor=NAVY, lw=1.40, zorder=6))
    ax.text(cx_hub, cy_hub, r"$\otimes$", fontsize=11.0, fontweight="bold", ha="center", va="center", color=INK, zorder=7)
    ax.text(cx_hub, cy_hub - 0.34, r"3-Tier $\mathtt{einsum}$", fontsize=5.85, fontweight="bold", ha="center", va="top", color=INK, zorder=7)
    ax.text(cx_hub, cy_hub - 0.56, r"$|\mathbf{\alpha}|=0,1,\geq 2$", fontsize=5.55, ha="center", va="top", color=INK, zorder=7)
    ax.text(cx_hub, cy_hub - 0.77, "Eq. (14)", fontsize=5.45, ha="center", va="top", color=INK, zorder=7)

    # Central Hero Card: Lifted WCE Modes [4.54, 6.76] x [0.84, 4.84]
    x_mid, w_mid = 4.54, 2.22
    y_mid, h_mid = 0.84, 4.00
    _arrow(ax, (cx_hub + 0.21, cy_hub), (x_mid - 0.015, cy_hub), color=NAVY, lw=1.45, scale=9.5, zorder=6)
    ax.text(0.5 * (cx_hub + 0.21 + x_mid), cy_hub + 0.14, r"$\tilde{u}_{\mathbf{\alpha}}$", fontsize=6.2, fontweight="bold", ha="center", va="bottom", color=INK, zorder=7)

    bx_m, by_m, bw_m, bh_m = _draw_card(
        ax, x_mid, y_mid, w_mid, h_mid,
        "Lifted WCE Modes", "Eq. (15)",
        SOFT_TEAL, TEAL, TEAL, lw=1.25, hdr_h=0.32, title_fs=6.4, tag_fs=5.8,
    )

    # Top 55%: Large, clear deterministic WCE modes plot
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
    in_modes.axhline(0.0, color=GRID, lw=0.50)
    in_modes.plot(t_np, u_modes[0, ix0], color=NAVY, lw=1.45, zorder=3)
    in_modes.plot(t_np, 1.45 * u_modes[1, ix0], color=TEAL, ls="--", lw=1.15, zorder=3)
    in_modes.plot(t_np, 2.85 * u_modes[4, ix0], color=ORANGE, ls="-.", lw=1.05, zorder=3)
    in_modes.scatter([0.0], [u_modes[0, ix0, 0]], s=14.0, color=NAVY, edgecolors="white", lw=0.40, zorder=5)
    in_modes.scatter([0.0], [0.0], s=16.0, color=TEAL, edgecolors=INK, lw=0.50, zorder=6)
    in_modes.set_xlim(-0.06, 1.04)
    in_modes.set_ylim(-0.14, 1.56)
    in_modes.text(0.05, u_modes[0, ix0, 0] + 0.05, r"$\hat{u}_{\mathbf{0}}(x,0)\!=\!u_0(x)$", fontsize=5.5, ha="left", va="bottom", fontweight="bold", color=INK)
    in_modes.text(0.95, 1.05, r"$p=0$", fontsize=5.6, ha="right", va="bottom", fontweight="bold", color=INK)
    in_modes.text(0.95, 0.56, r"$p=1$", fontsize=5.5, ha="right", va="bottom", fontweight="bold", color=INK)
    in_modes.text(0.95, 0.22, r"$p=2$", fontsize=5.5, ha="right", va="bottom", fontweight="bold", color=INK)
    in_modes.text(0.04, 0.08, r"$t=0$", fontsize=5.3, ha="left", va="bottom", color=INK)

    # Bottom 41%: Two big, crystal-clear Lifting Equations + Exact IC note
    ax.add_patch(FancyBboxPatch((bx_m, by_m + 0.01 * bh_m), bw_m, 0.39 * bh_m, boxstyle="square,pad=0.0",
                                facecolor=SOFT_PILL, edgecolor=GRID, lw=0.60, zorder=3))
    ax.text(bx_m + 0.5 * bw_m, by_m + 0.325 * bh_m,
            r"Mean: $\hat{u}_{\mathbf{0}} = \mathcal{I}_{N_s}[u_0](x) + t\,\tilde{u}_{\mathbf{0}}$",
            fontsize=5.95, ha="center", va="center", color=INK, zorder=7)
    ax.text(bx_m + 0.5 * bw_m, by_m + 0.190 * bh_m,
            r"Chaos ($p\!\geq\!1$): $\hat{u}_{\mathbf{\alpha}} = t\,\sigma^{|\mathbf{\alpha}|}\,\tilde{u}_{\mathbf{\alpha}}$",
            fontsize=5.95, ha="center", va="center", color=INK, zorder=7)
    ax.text(bx_m + 0.5 * bw_m, by_m + 0.065 * bh_m,
            r"Hard IC: $\mathrm{Var}[\hat{u}(\cdot, 0)] \equiv 0$",
            fontsize=5.85, fontweight="bold", ha="center", va="center", color=INK, zorder=7)

    # ==================== 3. RIGHT ZONE: TWO-WAY OPERATIONAL FORK ====================
    x_r, w_r = 7.16, 2.76         # Right cards: [7.16, 9.92]
    h_r = 2.04
    y_inf, y_trn = 2.98, 0.66     # Inference top [2.98, 5.02], Training bottom [0.66, 2.70]

    # Fork from Lifted WCE Modes -> Inference & Training
    x_fork = 6.96
    y_fork = 2.84
    y_inf_in = y_inf + 0.50 * h_r
    y_trn_in = y_trn + 0.50 * h_r
    _port(ax, x_mid + w_mid, y_fork, NAVY)
    _polyline(ax, [(x_mid + w_mid + 0.02, y_fork), (x_fork, y_fork), (x_fork, y_inf_in)],
              color=NAVY, lw=1.35, zorder=5, halo_color=HERO_HALO)
    _arrow(ax, (x_fork, y_inf_in), (x_r - 0.015, y_inf_in), color=NAVY, lw=1.35, scale=9.2, zorder=6)
    _port(ax, x_fork, y_fork, ORANGE, radius=0.028, zorder=8.5)
    _polyline(ax, [(x_fork, y_fork), (x_fork, y_trn_in)],
              color=ORANGE, lw=1.20, ls="--", zorder=5.2, halo_color=ORANGE_HALO)
    _arrow(ax, (x_fork, y_trn_in), (x_r - 0.015, y_trn_in), color=ORANGE, lw=1.20, ls="--", scale=9.0, zorder=6)
    ax.text(x_mid + w_mid + 0.12, y_fork - 0.16, r"$\hat{u}_{\mathbf{\alpha}}$", fontsize=6.1, fontweight="bold", ha="center", va="top", color=INK, zorder=7)

    # Top-Right: Inference: 1-Pass Exact UQ (Hero Frame)
    bx_i, by_i, bw_i, bh_i = _draw_card(
        ax, x_r, y_inf, w_r, h_r,
        "Inference: 1-Pass UQ", r"No $\mathtt{jvp}$ (Eqs. 10–12)",
        SOFT_NAVY, NAVY, NAVY, lw=1.25, hdr_h=0.30, title_fs=6.2, tag_fs=5.5,
    )
    ax.text(bx_i, by_i + 0.80 * bh_i, r"Mean: $\mathbb{E}[\hat{u}] = \hat{u}_{\mathbf{0}}(x,t)$", fontsize=5.85, va="center", color=INK, zorder=7)
    ax.text(bx_i, by_i + 0.50 * bh_i, r"Var: $\sum_{|\mathbf{\alpha}|\geq 1} \hat{u}_{\mathbf{\alpha}}(x,t)^2$", fontsize=5.85, va="center", color=INK, zorder=7)
    ax.text(bx_i, by_i + 0.20 * bh_i, r"Cov & Law: $\hat{\mathbf{U}}\hat{\mathbf{U}}^\top,\ H_{\mathbf{\alpha}}$", fontsize=5.80, va="center", color=INK, zorder=7)

    in_inf = ax.inset_axes([bx_i + 0.55 * bw_i, by_i + 0.02 * bh_i, 0.45 * bw_i, 0.96 * bh_i], transform=ax.transData, zorder=4)
    _clean_sub_box(in_inf)
    u_t_snap = u_modes[:, :, 22]
    x_grid_ad = xg_m.numpy()
    xm_i = 0.72 * (x_grid_ad / x_grid_ad[-1])
    mean_end = u_t_snap[0]
    sd_end = np.sqrt(np.sum(u_t_snap[1:] ** 2, axis=0))
    in_inf.fill_between(xm_i, mean_end - 2.0 * sd_end, mean_end + 2.0 * sd_end, color=NAVY, alpha=0.14, zorder=2)
    in_inf.fill_between(xm_i, mean_end - sd_end, mean_end + sd_end, color=NAVY, alpha=0.26, zorder=3)
    in_inf.plot(xm_i, mean_end, color=NAVY, lw=1.35, zorder=4)
    in_inf.axvline(0.74, color=SLATE, ls=":", lw=0.65, zorder=2)
    mu_p = float(mean_end[-1])
    sd_p = max(float(sd_end[-1]), 0.16)
    s2_p = math.log(1.0 + (sd_p / mu_p) ** 2)
    mu_ln_p = math.log(mu_p) - 0.5 * s2_p
    u_supp_p = np.linspace(max(0.05, mu_p - 2.4 * sd_p), mu_p + 2.6 * sd_p, 90)
    pdf_ln_p = np.exp(-0.5 * (np.log(u_supp_p) - mu_ln_p) ** 2 / s2_p) / (u_supp_p * math.sqrt(2.0 * math.pi * s2_p))
    pdf_x = 0.76 + 0.20 * (pdf_ln_p / (np.max(pdf_ln_p) + 1e-12))
    in_inf.fill_betweenx(u_supp_p, 0.76, pdf_x, color=NAVY, alpha=0.22, zorder=3)
    in_inf.plot(pdf_x, u_supp_p, color=NAVY, lw=0.95, zorder=4)
    in_inf.scatter([0.72], [mu_p], s=8.0, color=NAVY, zorder=5)
    ymin_i = float(np.min(mean_end - 2.3 * sd_end))
    ymax_i = float(np.max(mean_end + 2.3 * sd_end))
    span_i = ymax_i - ymin_i
    in_inf.set_xlim(0.0, 1.0)
    in_inf.set_ylim(ymin_i - 0.12 * span_i, ymax_i + 0.36 * span_i)
    in_inf.text(0.04, ymax_i + 0.29 * span_i, r"$\mathbb{E}[u]\!\pm\!2\mathrm{SD}$", fontsize=5.1, fontweight="bold", va="top", color=INK)
    in_inf.text(0.86, ymax_i + 0.29 * span_i, r"$p(u)$", fontsize=5.1, fontweight="bold", va="top", ha="center", color=INK)

    # Bottom-Right: Training: Label-Free Physics Loss
    bx_t, by_t, bw_t, bh_t = _draw_card(
        ax, x_r, y_trn, w_r, h_r,
        "Training: Physics Loss", "0 MC Data",
        SOFT_ORANGE_PILL, ORANGE, ORANGE, lw=1.05, hdr_h=0.30, title_fs=6.2, tag_fs=5.7,
    )
    ax.text(bx_t, by_t + 0.85 * bh_t, r"1. WCE PDE Residual ($\mathtt{jvp}$ active):", fontsize=5.9, fontweight="bold", va="center", color=INK, zorder=7)
    ax.text(bx_t + 0.04, by_t + 0.64 * bh_t,
            r"$\mathcal{R}_{\mathbf{\gamma}} = \partial_t\hat{u}_{\mathbf{\gamma}} - \mathcal{A}\hat{u}_{\mathbf{\gamma}} - \mathcal{N}_{\mathbf{\gamma}}^{\mathrm{sg}} - \sigma\sum_m\sqrt{\gamma_m}\psi_m\hat{g}^{\mathrm{sg}}$",
            fontsize=5.55, va="center", color=INK, zorder=7)
    ax.plot([bx_t, bx_t + bw_t], [by_t + 0.49 * bh_t, by_t + 0.49 * bh_t], color=GRID, lw=0.55, zorder=5)
    ax.text(bx_t, by_t + 0.36 * bh_t, "2. Preconditioned Causal Parseval Loss:", fontsize=5.9, fontweight="bold", va="center", color=INK, zorder=7)
    ax.text(bx_t + 0.04, by_t + 0.14 * bh_t,
            r"$\mathcal{L}_{\mathrm{Parseval}}(\Phi) = \frac{1}{N_t}\sum_k w_k(t)\sum_p \lambda_p \|\sigma^{-|\mathbf{\gamma}|}\mathcal{R}_{\mathbf{\gamma}}\|_2^2$",
            fontsize=5.65, va="center", color=INK, zorder=7)

    # ==================== 4. TOP SKIP WIRE & BOTTOM BACKPROP LOOP (ZERO CROSSINGS) ====================
    # Top Skip: Row 1 IC & Params -> y=5.48 -> top of Lifted WCE Modes
    x_skip_l = x_in + 0.50 * w_in
    x_skip_r = x_mid + 0.50 * w_mid
    y_skip = 5.48
    _port(ax, x_skip_l, row_ys[0] + row_h, TEAL)
    _port(ax, x_skip_r, y_mid + h_mid, TEAL)
    _polyline(ax, [(x_skip_l, row_ys[0] + row_h + 0.02), (x_skip_l, y_skip), (x_skip_r, y_skip)],
              color=TEAL, lw=1.20, ls="--", zorder=5, halo_color=TEAL_HALO)
    _arrow(ax, (x_skip_r, y_skip), (x_skip_r, y_mid + h_mid + 0.02), color=TEAL, lw=1.20, ls="-", scale=8.8, zorder=6)
    ax.text(
        0.5 * (x_skip_l + x_skip_r), y_skip,
        r"Exact FFT Skip: $\mathcal{I}_{N_s}[u_0](x)$ & Noise $\sigma$",
        ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.16", facecolor="white", edgecolor=TEAL, linewidth=0.80), zorder=8,
    )

    # Bottom Backprop: Training bottom -> y=0.22 -> bottom of 4 Sub-Networks
    x_bp_r = x_r + 0.50 * w_r
    x_bp_l = grp_x0 + 0.50 * grp_w
    y_bp = 0.22
    _port(ax, x_bp_r, y_trn, ORANGE)
    _port(ax, x_bp_l, grp_y0, ORANGE)
    _polyline(ax, [(x_bp_r, y_trn - 0.02), (x_bp_r, y_bp), (x_bp_l, y_bp)],
              color=ORANGE, lw=1.20, ls="--", zorder=5, halo_color=ORANGE_HALO)
    _arrow(ax, (x_bp_l, y_bp), (x_bp_l, grp_y0 - 0.02), color=ORANGE, lw=1.20, ls="--", scale=8.8, zorder=6)
    ax.text(
        0.5 * (x_bp_l + x_bp_r), y_bp,
        r"Backprop: Update Weights $\Phi$ (0 MC Trajectories)",
        ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK,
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
