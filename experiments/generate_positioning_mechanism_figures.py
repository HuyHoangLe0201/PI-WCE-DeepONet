"""Generate publication-grade Positioning (Fig. 1) & Mechanism (Fig. 3) with automated overlap QA."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
import numpy as np
import torch
import torch.nn as nn

from src.models.pi_wce_deeponet import build_mlp
from src.solvers.advection_diffusion_1d import (
    sample_periodic_initial_conditions,
    solve_exact_wce_advection_diffusion,
)
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct

# Strict publication typography: Times New Roman + STIX math, pure #000000 black text, Type 42 PDF
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.titlecolor": "#000000",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.75,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "legend.frameon": False,
    }
)

# Okabe-Ito colorblind-safe focal palette (color strictly on geometry, never on text)
NAVY = "#0072B2"
TEAL = "#009E73"
ORANGE = "#D55E00"
SLATE = "#475569"
MID_SLATE = "#64748B"
LIGHT_SLATE = "#94A3B8"
GRID = "#CBD5E1"
CELL_EDGE = "#E2E8F0"
INK = "#000000"
SOFT_NAVY = "#EBF3FA"
SOFT_SLATE = "#F1F5F9"
SOFT_PILL = "#F8FAFC"
SOFT_ORANGE = "#FED7AA"
SHADOW = "#E2E8F0"


def _assert_clean_layout(fig: plt.Figure, name: str) -> None:
    """Force draw and verify zero pairwise overlaps and zero canvas clipping for visible text."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w_px = fig.bbox.width
    fig_h_px = fig.bbox.height
    boxes: list[tuple[str, mpl.transforms.Bbox]] = []
    out_of_bounds: list[str] = []

    for txt in fig.findobj(mpl.text.Text):
        content = txt.get_text().strip()
        if not content or not txt.get_visible():
            continue
        bb = txt.get_window_extent(renderer)
        if bb.width <= 1.0 or bb.height <= 1.0:
            continue
        if bb.x0 < -4.0 or bb.y0 < -4.0 or bb.x1 > fig_w_px + 4.0 or bb.y1 > fig_h_px + 4.0:
            out_of_bounds.append(f"'{content.replace(chr(10), ' ')}' ({bb.x0:.1f},{bb.y0:.1f},{bb.x1:.1f},{bb.y1:.1f})")
        # Tight 0.8 px inset prevents false positives on touching tight margins while catching real overlaps
        shrunk = mpl.transforms.Bbox.from_extents(bb.x0 + 0.8, bb.y0 + 0.8, bb.x1 - 0.8, bb.y1 - 0.8)
        if shrunk.width <= 0.0 or shrunk.height <= 0.0:
            continue
        boxes.append((content.replace("\n", " "), shrunk))

    if out_of_bounds:
        raise RuntimeError(f"Text outside canvas in {name}:\n  " + "\n  ".join(out_of_bounds[:6]))

    collisions: list[str] = []
    for i in range(len(boxes)):
        t1, b1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, b2 = boxes[j]
            if b1.overlaps(b2):
                collisions.append(f"'{t1}' <-> '{t2}'")
    if collisions:
        raise RuntimeError(
            f"Text overlap detected in {name} ({len(collisions)}):\n  " + "\n  ".join(collisions[:8])
        )
    print(f"[layout_check] {name}: {len(boxes)} visible text boxes, 0 overlaps, 0 out-of-bounds")


def _save_fig(fig: plt.Figure, out_stem: Path) -> None:
    _assert_clean_layout(fig, out_stem.name)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out_stem}.pdf and {out_stem}.png")


def _arrow(
    ax: plt.Axes | plt.Figure,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = INK,
    lw: float = 1.4,
    ls: str = "-",
    scale: float = 11.0,
    arrowstyle: str = "-|>",
    zorder: int = 6,
    transform: mpl.transforms.Transform | None = None,
) -> None:
    kw = {"transform": transform} if transform is not None else {}
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=arrowstyle,
        mutation_scale=scale,
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        **kw,
    )
    if hasattr(ax, "add_patch"):
        ax.add_patch(arr)
    else:
        ax.add_artist(arr)


def _draw_space_frame(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    title: str,
    header_bg: str,
    edgecolor: str,
    accent_color: str,
    lw: float = 1.1,
) -> plt.Axes:
    """Draw a crisp architectural space card with subtle depth shadow, left accent ribbon, and inset plot."""
    # Subtle depth shadow
    shadow = FancyBboxPatch(
        (x0 + 0.045, y0 - 0.045),
        w,
        h,
        boxstyle="square,pad=0.0",
        facecolor=SHADOW,
        edgecolor="none",
        alpha=0.85,
        zorder=1,
    )
    ax.add_patch(shadow)

    # Outer card body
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

    # Top header strip
    hdr_h = 0.40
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

    # Crisp vertical left semantic accent bar across header height
    accent = Rectangle(
        (x0, y0 + h - hdr_h),
        0.07,
        hdr_h,
        facecolor=accent_color,
        edgecolor="none",
        zorder=3.5,
    )
    ax.add_patch(accent)

    ax.text(
        x0 + 0.52 * w,
        y0 + h - 0.5 * hdr_h,
        title,
        ha="center",
        va="center",
        fontsize=6.25,
        fontweight="bold",
        color=INK,
        zorder=4,
    )

    # Clean inset axes inside lower region
    pad_x = 0.16
    pad_b = 0.13
    pad_t = 0.11
    inset = ax.inset_axes(
        [x0 + pad_x, y0 + pad_b, w - 2 * pad_x, h - hdr_h - pad_b - pad_t],
        transform=ax.transData,
        zorder=5,
    )
    inset.set_xticks([])
    inset.set_yticks([])
    for sp in inset.spines.values():
        sp.set_color(GRID)
        sp.set_linewidth(0.65)
    inset.set_facecolor("white")
    return inset


def generate_positioning_figure(out_stem: Path) -> None:
    """Figure 1: Symmetric 2x2 Orthogonal Commutative Operator Diagram (Exact Column Width 7.2 in)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.18))
    ax.set_xlim(0.0, 10.2)
    ax.set_ylim(0.0, 5.92)
    ax.axis("off")

    # Approved symmetric 2x2 layout geometry (wide 4.00 center horizontal corridor, 1.68 vertical corridor)
    W, H = 2.90, 1.88
    X_L, X_R = 0.20, 7.10
    Y_T, Y_B = 3.80, 0.24

    # ==================== 1. FOUR SYMMETRIC SPACE FRAMES ====================
    # --- Top-Left: Input Manifold K = U_0 x Theta ---
    in_k = _draw_space_frame(
        ax,
        X_L,
        Y_T,
        W,
        H,
        r"Input Space $\mathcal{K} = \mathcal{U}_0 \times \Theta$",
        header_bg=SOFT_SLATE,
        edgecolor=SLATE,
        accent_color=SLATE,
        lw=1.05,
    )
    xg = torch.linspace(0.0, 1.0, 97)
    u0s = sample_periodic_initial_conditions(3, xg, generator=torch.Generator().manual_seed(2026)).numpy()
    x_np = xg.numpy()
    in_k.axhline(0.0, color=GRID, lw=0.6, zorder=1)
    in_k.fill_between(x_np, 0.0, u0s[0], color=NAVY, alpha=0.09, zorder=1)
    for arr_u, col, ls_u, lw_u in zip(u0s, (NAVY, TEAL, SLATE), ("-", "--", ":"), (1.30, 1.15, 1.05)):
        in_k.plot(x_np, arr_u, color=col, ls=ls_u, lw=lw_u, zorder=3)
    # Discrete sensor discretization {x_s} on u_0^{(1)}
    sens_idx = np.linspace(4, len(x_np) - 5, 10, dtype=int)
    in_k.vlines(x_np[sens_idx], 0.0, u0s[0, sens_idx], color=NAVY, lw=0.55, alpha=0.45, zorder=2)
    in_k.scatter(x_np[sens_idx], u0s[0, sens_idx], s=9.0, color=NAVY, edgecolors="white", linewidths=0.35, zorder=4)
    in_k.set_xlim(0.0, 1.0)
    in_k.set_ylim(-0.18, 2.72)
    in_k.text(
        0.04,
        2.56,
        r"$u_0^{(b)}\in C_{\mathrm{per}}^2,\ \theta=(\nu,\sigma)\in\Theta$",
        fontsize=6.3,
        color=INK,
        va="top",
        ha="left",
        bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=5,
    )

    # --- Top-Right: Bochner Space H = L^2(W, P; L^2_{x,t}) ---
    in_h = _draw_space_frame(
        ax,
        X_R,
        Y_T,
        W,
        H,
        r"Bochner Space $\mathcal{H}=L^2(\mathcal{W},\mathbb{P};L^2_{x,t})$",
        header_bg=SOFT_SLATE,
        edgecolor=SLATE,
        accent_color=SLATE,
        lw=1.05,
    )
    rng = np.random.default_rng(19)
    n_t = 160
    tb = np.linspace(0.0, 1.0, n_t)
    dt_b = 1.0 / (n_t - 1)
    # Deterministic drift u_det(x_*, t) and multiplicative geometric Brownian trajectories
    u_drift = 0.88 * np.exp(-0.18 * tb)
    in_h.plot(tb, u_drift, color=SLATE, ls="--", lw=0.85, alpha=0.85, zorder=3)
    for k_mc in range(20):
        dW = rng.normal(0.0, math.sqrt(dt_b), size=n_t - 1)
        W_path = np.concatenate([[0.0], np.cumsum(dW)])
        sigma_b = 0.34
        u_path = 0.88 * np.exp((-0.18 - 0.5 * sigma_b**2) * tb + sigma_b * W_path)
        if k_mc == 0:
            in_h.plot(tb, u_path, color=NAVY, lw=0.95, zorder=4)
        elif k_mc == 1:
            in_h.plot(tb, u_path, color=TEAL, lw=0.95, zorder=4)
        elif k_mc == 2:
            in_h.plot(tb, u_path, color=ORANGE, lw=0.95, zorder=4)
        else:
            in_h.plot(tb, u_path, color=LIGHT_SLATE, lw=0.45, alpha=0.30, zorder=2)

    # Bottom white-noise singular impulse strip dW/dt \in S'
    in_h.axhline(0.24, color=GRID, lw=0.55, zorder=2)
    imp_t = np.linspace(0.03, 0.97, 36)
    imp_h = 0.13 + 0.08 * np.sin(13.0 * np.arange(len(imp_t))) * np.cos(7.0 * np.arange(len(imp_t)))
    in_h.vlines(imp_t, 0.13, imp_h, color=MID_SLATE, lw=0.55, alpha=0.75, zorder=3)
    in_h.set_xlim(0.0, 1.0)
    in_h.set_ylim(0.01, 1.72)
    in_h.text(
        0.04,
        1.62,
        r"Singular $dW$: pathwise $\partial_t u$ undefined",
        fontsize=6.3,
        color=INK,
        va="top",
        ha="left",
        bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=5,
    )

    # --- Compute REAL exact analytical WCE solution for Bottom-Left & Bottom-Right ---
    idx_e = MultiIndexSet(4, 2)
    t_e = torch.linspace(0.0, 1.0, 96)
    u0_e = torch.tensor(u0s[0:1], dtype=torch.float32)  # (1, 97)
    u_modes = solve_exact_wce_advection_diffusion(
        u0_e,
        t_e,
        v=torch.tensor([0.20]),
        nu=torch.tensor([0.04]),
        sigma=torch.tensor([0.42]),
        index_set=idx_e,
    )[0].numpy()  # (15, 97, 96)

    # --- Bottom-Left: Truncated Deterministic Chaos Space H_{M,P} ---
    in_wce = _draw_space_frame(
        ax,
        X_L,
        Y_B,
        W,
        H,
        r"Chaos Space $\mathcal{H}_{M,P} = \mathcal{H}_0 \oplus \cdots \oplus \mathcal{H}_P$",
        header_bg=SOFT_NAVY,
        edgecolor=NAVY,
        accent_color=NAVY,
        lw=1.45,
    )
    t_np = t_e.numpy()
    ix_probe = 36
    u_p0 = u_modes[0, ix_probe, :]         # p=0 exact mean trajectory (~1.29 -> 0.67)
    u_p1 = 1.35 * u_modes[1, ix_probe, :]  # p=1 exact mode (1,0,0,0): M_1(t)=t growth
    u_p2 = 5.5 * u_modes[7, ix_probe, :]   # p=2 exact mixed mode (1,0,1,0): M_1(t)*M_3(t)
    in_wce.axhline(0.0, color=GRID, ls=":", lw=0.75, zorder=1)
    in_wce.plot(t_np, u_p0, color=NAVY, lw=1.45, zorder=4)
    in_wce.plot(t_np, u_p1, color=TEAL, ls="--", lw=1.25, zorder=4)
    in_wce.plot(t_np, u_p2, color=ORANGE, ls="-.", lw=1.20, zorder=4)
    ymax_w = max(float(np.max(u_p0)), 1.25)
    ymin_w = min(float(np.min(u_p2)) - 0.30, -0.45)
    in_wce.set_xlim(0.0, 1.0)
    in_wce.set_ylim(ymin_w, ymax_w * 1.32)
    in_wce.text(
        0.04,
        ymax_w * 1.24,
        r"Smooth $C^{2,1}$ modes; $\mathcal{H}_0\perp\mathcal{H}_1\perp\mathcal{H}_2$",
        fontsize=6.1,
        color=INK,
        va="top",
        ha="left",
        zorder=5,
    )
    in_wce.text(0.95, float(u_p0[-1]) + 0.06, r"$p=0$", fontsize=6.3, color=INK, fontweight="bold", ha="right", va="bottom")
    in_wce.text(0.46, float(u_p1[44]) + 0.05, r"$p=1$", fontsize=6.3, color=INK, fontweight="bold", ha="center", va="bottom")
    idx_min_p2 = int(np.argmin(u_p2))
    in_wce.text(float(t_np[idx_min_p2]), float(u_p2[idx_min_p2]) - 0.05, r"$p=2$", fontsize=6.3, color=INK, fontweight="bold", ha="center", va="top")

    # --- Bottom-Right: Moment & Law Space M(u) ---
    in_m = _draw_space_frame(
        ax,
        X_R,
        Y_B,
        W,
        H,
        r"Moment Space $\mathcal{M}(u)=(\mathbb{E}[u],\mathrm{Var},\mathrm{Cov})$",
        header_bg=SOFT_NAVY,
        edgecolor=NAVY,
        accent_color=NAVY,
        lw=1.45,
    )
    # Exact terminal mean & std across space at t = T on [0, 0.78]
    u_modes_m = solve_exact_wce_advection_diffusion(
        u0_e,
        t_e,
        v=torch.tensor([1.0]),
        nu=torch.tensor([0.04]),
        sigma=torch.tensor([0.34]),
        index_set=idx_e,
    )[0].numpy()
    mu_T = u_modes_m[0, :, -1]
    sd_T = np.sqrt(np.sum(u_modes_m[1:, :, -1] ** 2, axis=0))
    xm = 0.78 * x_np
    in_m.fill_between(xm, mu_T - 2.0 * sd_T, mu_T + 2.0 * sd_T, color=NAVY, alpha=0.12, zorder=2)
    in_m.fill_between(xm, mu_T - sd_T, mu_T + sd_T, color=NAVY, alpha=0.26, zorder=3)
    in_m.plot(xm, mu_T + 2.0 * sd_T, color=NAVY, lw=0.45, alpha=0.55, zorder=3)
    in_m.plot(xm, mu_T - 2.0 * sd_T, color=NAVY, lw=0.45, alpha=0.55, zorder=3)
    in_m.plot(xm, mu_T, color=NAVY, lw=1.45, zorder=4)

    # Probe slice x_* at x=0.78 -> rotated skewed marginal law p(u(x_*, T)) on [0.80, 0.98]
    in_m.axvline(0.79, color=SLATE, ls=":", lw=0.75, zorder=2)
    mu_probe = float(mu_T[-1])
    sd_probe = max(float(sd_T[-1]), 0.18)
    s2 = math.log(1.0 + (sd_probe / mu_probe) ** 2)
    mu_ln = math.log(mu_probe) - 0.5 * s2
    u_supp = np.linspace(max(0.05, mu_probe - 2.6 * sd_probe), mu_probe + 2.8 * sd_probe, 120)
    pdf_ln = np.exp(-0.5 * (np.log(u_supp) - mu_ln) ** 2 / s2) / (u_supp * math.sqrt(2.0 * math.pi * s2))
    pdf_scaled = 0.805 + 0.165 * (pdf_ln / (np.max(pdf_ln) + 1e-12))
    in_m.fill_betweenx(u_supp, 0.805, pdf_scaled, color=NAVY, alpha=0.22, zorder=3)
    in_m.plot(pdf_scaled, u_supp, color=NAVY, lw=0.95, zorder=4)
    in_m.scatter([0.78], [mu_probe], s=10.0, color=NAVY, zorder=5)

    ymin_m = float(np.min(mu_T - 2.35 * sd_T))
    ymax_m = float(np.max(mu_T + 2.4 * sd_T))
    span_m = ymax_m - ymin_m
    in_m.set_xlim(0.0, 1.0)
    in_m.set_ylim(ymin_m - 0.14 * span_m, ymax_m + 0.38 * span_m)
    in_m.text(
        0.04,
        ymax_m + 0.31 * span_m,
        r"1-pass $\mathbb{E}[u]\pm 2\,\mathrm{SD}$",
        fontsize=6.1,
        color=INK,
        va="top",
        ha="left",
        zorder=5,
    )
    in_m.text(
        0.895,
        ymax_m + 0.31 * span_m,
        r"$p(u)$",
        fontsize=6.1,
        color=INK,
        va="top",
        ha="center",
        zorder=5,
    )

    # ==================== 2. STRICTLY ORTHOGONAL MORPHISMS ====================
    x_mid = 0.5 * ((X_L + W) + X_R)  # 5.10

    # --- Top Corridor (0-deg horizontal morphisms between K and H) ---
    # Upper: Pathwise KL + PI-DeepONet (dashed orange + crisp deflection X)
    y_kl = Y_T + 1.44
    _arrow(ax, (X_L + W + 0.10, y_kl), (X_R - 0.10, y_kl), color=ORANGE, lw=1.25, ls="--", scale=10.5)
    ax.plot([x_mid], [y_kl], marker="x", ms=5.5, mew=1.3, color=ORANGE, zorder=7)
    ax.text(
        x_mid,
        y_kl + 0.07,
        r"Pathwise KL + PI-DeepONet (WZ drift; $\mathcal{O}(M)$ var.)",
        ha="center",
        va="bottom",
        fontsize=6.3,
        fontweight="bold",
        color=INK,
    )

    # Middle: Exact Rough Ito Operator G^dagger
    y_exact = Y_T + 0.88
    _arrow(ax, (X_L + W + 0.10, y_exact), (X_R - 0.10, y_exact), color=INK, lw=1.55, scale=11.5)
    ax.text(
        x_mid,
        y_exact + 0.07,
        r"Exact Rough It$\hat{\mathrm{o}}$ Operator $\mathcal{G}^\dagger$",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=INK,
    )

    # Lower: Supervised NO / WCE-NO (dotted orange reverse arrow)
    y_sup = Y_T + 0.34
    _arrow(ax, (X_R - 0.10, y_sup), (X_L + W + 0.10, y_sup), color=ORANGE, lw=1.25, ls=":", scale=10.5)
    ax.text(
        x_mid,
        y_sup - 0.07,
        "Supervised NO / WCE-NO\n" + r"(offline MC data; OOD $\sigma$ shift)",
        ha="center",
        va="top",
        fontsize=6.7,
        fontweight="bold",
        color=INK,
    )

    # --- Left Vertical Corridor (K -> H_{M,P}) ---
    y_vert_mid = 0.5 * (Y_T + Y_B + H)  # 2.96
    x_cwce = X_L + 1.24
    _arrow(ax, (x_cwce, Y_T - 0.06), (x_cwce, Y_B + H + 0.06), color=TEAL, lw=1.35, ls="--", scale=10.5)
    ax.text(
        x_cwce - 0.14,
        y_vert_mid,
        "Classical WCE\n/ Modal PINNs\n" + r"(1 fixed $u_0, \theta$)",
        ha="right",
        va="center",
        fontsize=6.7,
        fontweight="bold",
        color=INK,
    )

    # Hero Morphism: PI-WCE-DeepONet G_Phi
    x_ours = X_L + W - 0.30
    _arrow(ax, (x_ours, Y_T - 0.06), (x_ours, Y_B + H + 0.06), color=NAVY, lw=2.15, scale=13.0)
    ax.text(
        x_ours + 0.14,
        y_vert_mid,
        r"PI-WCE-DeepONet $\mathcal{G}_\Phi$ (Ours)"
        + "\n"
        + r"Full $\mathcal{K}$ via $\widetilde{\mathcal{R}}_\gamma = 0$ ($0$ MC)",
        ha="left",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=SOFT_NAVY, edgecolor=NAVY, lw=1.0),
        zorder=7,
    )

    # --- Center Commutativity Emblem (circular CW diagram symbol + invariant pill) ---
    x_comm = 6.18
    arc = Arc((x_comm, y_vert_mid), width=1.18, height=0.86, angle=0.0, theta1=38.0, theta2=322.0, color=MID_SLATE, lw=0.9, zorder=4)
    ax.add_patch(arc)
    # Small arrowhead at arc end (theta2 = 322 deg)
    th_end = math.radians(322.0)
    _arrow(
        ax,
        (x_comm + 0.59 * math.cos(th_end - 0.18), y_vert_mid + 0.43 * math.sin(th_end - 0.18)),
        (x_comm + 0.59 * math.cos(th_end), y_vert_mid + 0.43 * math.sin(th_end)),
        color=MID_SLATE,
        lw=0.9,
        scale=7.5,
        zorder=5,
    )
    ax.text(
        x_comm,
        y_vert_mid,
        r"$\mathcal{M}\circ\mathcal{G}^\dagger \approx \mathcal{S}\circ\mathcal{G}_\Phi$",
        ha="center",
        va="center",
        fontsize=7.1,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.14", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.75),
        zorder=6,
    )

    # --- Right Vertical Corridor (H -> M(u) via MC) ---
    x_mc = X_R + 0.52
    _arrow(ax, (x_mc, Y_T - 0.06), (x_mc, Y_B + H + 0.06), color=SLATE, lw=1.35, ls="--", scale=10.5)
    ax.text(
        x_mc + 0.14,
        y_vert_mid,
        "Classical MC & Rollouts\n" + r"$\mathcal{O}(N_{\mathrm{MC}}^{-1/2})$ sampling",
        ha="left",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color=INK,
    )

    # --- Bottom Corridor (H_{M,P} -> M(u) via 1-Pass Parseval Isometry) ---
    y_bot = Y_B + 0.5 * H
    _arrow(ax, (X_L + W + 0.10, y_bot), (X_R - 0.10, y_bot), color=NAVY, lw=2.15, scale=13.0)
    ax.text(
        x_mid,
        y_bot + 0.09,
        r"1-Pass Parseval Isometry $\mathcal{S}$",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        x_mid,
        y_bot - 0.11,
        r"$\langle H_\alpha, H_\beta\rangle_{\mathbb{P}} = \delta_{\alpha\beta} \Rightarrow (\hat{u}_{\mathbf{0}},\, \|\hat{\mathbf{u}}_{\geq 1}\|_2^2)$",
        ha="center",
        va="top",
        fontsize=7.0,
        color=INK,
    )

    _save_fig(fig, out_stem)


def generate_mechanism_figure(out_stem: Path) -> None:
    """Figure 3: Publication-Grade 2x2 GridSpec Mechanism Geometry (Exact Column Width 7.2 in)."""
    fig = plt.figure(figsize=(7.2, 5.75))
    outer = GridSpec(2, 2, figure=fig, hspace=0.58, wspace=0.31, left=0.075, right=0.975, top=0.885, bottom=0.085)

    # ==================== (a) TRIANGULAR PROPAGATOR & FELDHEIM SPARSITY ====================
    sub_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], width_ratios=[1.22, 0.90], wspace=0.38)
    ax_a1 = fig.add_subplot(sub_a[0, 0])
    ax_a2 = fig.add_subplot(sub_a[0, 1])

    idx4 = MultiIndexSet(4, 2)
    wtp4 = WickTripleProduct(idx4)
    J = idx4.num_indices  # 15

    # 0=empty (white), 1=Feldheim triad (slate tint), 2=Ito raising (navy), 3=P_sg shield strip (soft orange)
    grid_cat = np.zeros((J, J), dtype=int)
    triad_pairs = set(zip(wtp4.idx_b.tolist(), wtp4.idx_c.tolist())) | set(zip(wtp4.idx_a.tolist(), wtp4.idx_c.tolist()))
    for col, row in triad_pairs:
        grid_cat[row, col] = 1
    for col in range(1, J):
        if grid_cat[0, col] == 1:
            grid_cat[0, col] = 3
    for col, row in zip(idx4.coupling_source.tolist(), idx4.coupling_target.tolist()):
        grid_cat[row, col] = 2

    cmap_a = mpl.colors.ListedColormap(["#FFFFFF", GRID, NAVY, SOFT_ORANGE])
    ax_a1.imshow(grid_cat, cmap=cmap_a, vmin=0, vmax=3, aspect="equal", origin="upper", interpolation="none", zorder=1)
    # Crisp vector cell border grid + diagonal hatch over P_sg detached strip for grayscale clarity
    for k_g in np.arange(-0.5, J + 0.5, 1.0):
        ax_a1.axhline(k_g, color=CELL_EDGE, lw=0.30, zorder=2)
        ax_a1.axvline(k_g, color=CELL_EDGE, lw=0.30, zorder=2)
    ax_a1.add_patch(
        Rectangle((0.5, -0.5), J - 1.0, 1.0, facecolor="none", edgecolor=ORANGE, hatch="////", lw=0.45, zorder=3)
    )
    ax_a1.plot([-0.5, J - 0.5], [-0.5, J - 0.5], color=LIGHT_SLATE, ls=":", lw=0.75, zorder=3)
    for b in (0.5, 4.5):
        ax_a1.axvline(b, color=INK, ls="--", lw=0.75, zorder=4)
        ax_a1.axhline(b, color=INK, ls="--", lw=0.75, zorder=4)

    ax_a1.set_xticks([0, 2.5, 9.5])
    ax_a1.set_xticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=7.0)
    ax_a1.set_yticks([0, 2.5, 9.5])
    ax_a1.set_yticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=7.0)
    ax_a1.set_xlabel(r"Source shell $\beta$", fontsize=7.3)
    ax_a1.set_ylabel(r"Target eq. $\gamma$", fontsize=7.3)
    ax_a1.tick_params(direction="out", length=2.6, width=0.65)
    ax_a1.set_title(r"Operator Matrix ($J=15$)", fontsize=7.3, fontweight="bold", pad=17)

    leg_a = [
        Patch(facecolor=NAVY, edgecolor=INK, lw=0.45, label=r"It$\hat{\mathrm{o}}$ $\mathcal{I}_\sigma$"),
        Patch(facecolor=GRID, edgecolor=SLATE, lw=0.45, label=r"$\mathcal{C}$"),
        Patch(facecolor=SOFT_ORANGE, edgecolor=ORANGE, hatch="////", lw=0.45, label=r"$\mathcal{P}_{\mathrm{sg}}$"),
    ]
    ax_a1.legend(
        handles=leg_a,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        fontsize=6.1,
        columnspacing=0.65,
        handlelength=1.0,
        handletextpad=0.35,
    )
    ax_a1.text(
        9.6,
        2.5,
        "Upper Itô = 0\n(Zero WZ drift)",
        ha="center",
        va="center",
        fontsize=6.1,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=GRID, lw=0.65),
        zorder=5,
    )

    # Right half of (a): Exact combinatorial Feldheim triad sparsity N_nnz vs dense J^3
    m_list = [2, 4, 8, 12, 15]
    j_comb = []
    nnz_comb = []
    for m_k in m_list:
        iset = MultiIndexSet(m_k, 2)
        wtp_m = WickTripleProduct(iset)
        j_comb.append(iset.num_indices)
        nnz_comb.append(int(wtp_m.values.numel()))
    j_comb_arr = np.array(j_comb, dtype=float)
    nnz_arr = np.array(nnz_comb, dtype=float)
    dense_arr = j_comb_arr**3

    ax_a2.loglog(j_comb_arr, dense_arr, color=SLATE, ls="--", marker="o", ms=3.4, mfc="white", lw=1.35, label=r"Dense $J^3$")
    ax_a2.loglog(j_comb_arr, nnz_arr, color=NAVY, ls="-", marker="s", ms=3.5, lw=1.55, label=r"Feldheim $N_{\mathrm{nnz}}$")
    ax_a2.fill_between(j_comb_arr, nnz_arr, dense_arr, color=NAVY, alpha=0.10)
    ax_a2.axhline(512.0, color=TEAL, ls=":", lw=1.1, label=r"Chunk $N_{\mathrm{blk}}$")
    ax_a2.set_xlim(4.0, 220.0)
    ax_a2.set_ylim(25.0, 1.2e7)
    ax_a2.set_xticks([6, 15, 45, 136])
    ax_a2.set_xticklabels(["6", "15", "45", "136"], fontsize=6.6)
    ax_a2.set_yticks([1e2, 1e4, 1e6])
    ax_a2.minorticks_off()
    ax_a2.set_xlabel(r"Chaos modes $J$ ($P=2$)", fontsize=7.3)
    ax_a2.set_ylabel("Triad ops (log)", fontsize=7.3)
    ax_a2.tick_params(direction="in", which="major", top=True, right=True, labelsize=6.6)
    ax_a2.grid(True, which="major", ls="--", alpha=0.35, color=GRID, lw=0.45)
    ax_a2.legend(loc="upper left", fontsize=6.0, handlelength=1.2, borderpad=0.25)
    sparsity_pct = 100.0 * (1.0 - nnz_arr[-1] / dense_arr[-1])
    ax_a2.annotate(
        f"{sparsity_pct:.1f}% sparse",
        xy=(136.0, nnz_arr[-1] * 0.85),
        xytext=(58.0, 115.0),
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        color=INK,
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.80, shrinkA=2, shrinkB=2),
    )
    ax_a2.set_title("Feldheim Sparsity", fontsize=7.3, fontweight="bold", pad=5)

    # ==================== (b) STIEFEL GRAM MATRIX & SEPARABLE JVP SCALING ====================
    sub_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], width_ratios=[1.14, 0.90], wspace=0.62)
    ax_b1 = fig.add_subplot(sub_b[0, 0])
    ax_b2 = fig.add_subplot(sub_b[0, 1])

    # Real HybridChaosHead comparison using src.models.pi_wce_deeponet.build_mlp + orthogonal table
    torch.manual_seed(42)
    feats = idx4.features()  # (15, 6)
    mlp_c = build_mlp(feats.shape[-1], [64, 64], 128, activation="tanh")
    with torch.no_grad():
        z_mlp = mlp_c(feats)
        e_orth = torch.empty(J, 128)
        nn.init.orthogonal_(e_orth, gain=2.2)
        z_st = 0.35 * z_mlp + e_orth
        z_mlp_n = z_mlp / (z_mlp.norm(dim=-1, keepdim=True) + 1e-12)
        z_st_n = z_st / (z_st.norm(dim=-1, keepdim=True) + 1e-12)
        gram_mlp = torch.abs(z_mlp_n @ z_mlp_n.T).numpy()
        gram_st = torch.abs(z_st_n @ z_st_n.T).numpy()

    split_gram = np.where(np.triu(np.ones((J, J), dtype=bool), k=0), gram_st, gram_mlp)
    im_b1 = ax_b1.imshow(split_gram, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal", origin="upper", interpolation="none", zorder=1)
    for k_g in np.arange(-0.5, J + 0.5, 1.0):
        ax_b1.axhline(k_g, color=CELL_EDGE, lw=0.22, zorder=2)
        ax_b1.axvline(k_g, color=CELL_EDGE, lw=0.22, zorder=2)
    for b in (0.5, 4.5):
        ax_b1.axvline(b, color=INK, ls=":", lw=0.65, zorder=3)
        ax_b1.axhline(b, color=INK, ls=":", lw=0.65, zorder=3)
    ax_b1.plot([-0.5, J - 0.5], [-0.5, J - 0.5], color=ORANGE, ls="--", lw=0.95, zorder=4)
    ax_b1.set_xticks([0, 2.5, 9.5])
    ax_b1.set_xticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=7.0)
    ax_b1.set_yticks([0, 2.5, 9.5])
    ax_b1.set_yticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=7.0)
    ax_b1.set_xlabel(r"Chaos shell $\beta$", fontsize=7.3)
    ax_b1.set_ylabel(r"Chaos shell $\alpha$", fontsize=7.3)
    ax_b1.tick_params(direction="out", length=2.6, width=0.65)
    ax_b1.set_title(r"Gram: Stiefel (up) vs. MLP (lo)", fontsize=7.2, fontweight="bold", pad=5)

    # Compact colorbar mounted inside corridor right of ax_b1
    cax_b1 = ax_b1.inset_axes([1.05, 0.0, 0.06, 1.0])
    cb = fig.colorbar(im_b1, cax=cax_b1, ticks=[0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=6.1, length=2.2, width=0.6, pad=1.5)
    cb.outline.set_linewidth(0.65)

    # Right half of (b): 1D jvp Cost Decoupling (Prop. 2)
    j_vals = np.logspace(1.0, 3.0, 60)
    cost_mono = j_vals * 1.0
    cost_sep = np.ones_like(j_vals) * 3.5
    j_pts = np.array([15.0, 55.0, 136.0, 680.0])
    ax_b2.loglog(j_vals, cost_mono, color=ORANGE, ls="--", lw=1.45, label=r"Monolithic $\mathcal{O}(J N_g)$")
    ax_b2.loglog(j_vals, cost_sep, color=NAVY, lw=1.65, label=r"Separable $\mathcal{O}(N_x\!+\!N_t)$")
    ax_b2.fill_between(j_vals, cost_sep, cost_mono, color=NAVY, alpha=0.10)
    ax_b2.scatter(j_pts, np.ones_like(j_pts) * 3.5, s=11.0, color=NAVY, zorder=4)
    ax_b2.scatter(j_pts, j_pts, s=11.0, facecolors="white", edgecolors=ORANGE, linewidths=0.9, zorder=4)
    _arrow(ax_b2, (136.0, 4.4), (136.0, 110.0), color=INK, lw=0.85, scale=7.5, arrowstyle="<|-|>", zorder=5)
    ax_b2.text(112.0, 22.0, r"$\mathcal{O}(J)$" + "\ngap", ha="right", va="center", fontsize=6.2, fontweight="bold", color=INK)
    ax_b2.set_xlim(7.0, 1400.0)
    ax_b2.set_ylim(0.55, 3600.0)
    ax_b2.set_xticks([10, 100, 1000])
    ax_b2.set_yticks([1e0, 1e1, 1e2, 1e3])
    ax_b2.minorticks_off()
    ax_b2.set_xlabel(r"Chaos cardinality $J$", fontsize=7.3)
    ax_b2.set_ylabel(r"AD cost (rel.)", fontsize=7.3)
    ax_b2.tick_params(direction="in", which="major", top=True, right=True, labelsize=6.6)
    ax_b2.grid(True, which="major", ls="--", alpha=0.35, color=GRID, lw=0.45)
    ax_b2.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.0), fontsize=5.5, handlelength=1.1, borderpad=0.2)
    ax_b2.set_title(r"1D $\mathsf{jvp}$ Cost Decoupling", fontsize=7.2, fontweight="bold", pad=5)

    # ==================== (c) QUOTIENT LIFTING & HESSIAN CONDITIONING ====================
    sub_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.52)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c2 = fig.add_subplot(sub_c[0, 1])

    gx = np.linspace(-1.0, 1.0, 100)
    gy = np.linspace(-1.0, 1.0, 100)
    GX, GY = np.meshgrid(gx, gy)
    ang = 0.52
    ca, sa = math.cos(ang), math.sin(ang)
    # Soft-IC biased minimum (0.14, -0.10) reflecting Var(0) > 0 residual floor + anisotropic eigenvalues
    xb, yb = 0.14, -0.10
    DX, DY = GX - xb, GY - yb
    U_l = DX * ca + DY * sa
    V_l = -DX * sa + DY * ca
    lam1, lam2 = 0.22, 5.20
    Z_soft = 0.5 * (lam1 * U_l**2 + lam2 * V_l**2)
    Z_lift = 0.5 * (GX**2 + GY**2)

    # Simulate exact GD trajectory on Soft-IC quadratic
    px, py = -0.74, 0.66
    traj_x, traj_y = [px], [py]
    eta_s = 0.315
    for _ in range(8):
        u_c = (px - xb) * ca + (py - yb) * sa
        v_c = -(px - xb) * sa + (py - yb) * ca
        gx_grad = lam1 * u_c * ca - lam2 * v_c * sa
        gy_grad = lam1 * u_c * sa + lam2 * v_c * ca
        px -= eta_s * gx_grad
        py -= eta_s * gy_grad
        traj_x.append(px)
        traj_y.append(py)

    levels_s = np.linspace(0.0, 2.2, 10)
    ax_c1.contourf(GX, GY, Z_soft, levels=levels_s, cmap="Oranges", extend="max", alpha=0.58)
    ax_c1.contour(GX, GY, Z_soft, levels=levels_s[1:7], colors=ORANGE, linewidths=0.70)
    ax_c1.plot(traj_x, traj_y, color=INK, lw=1.05, marker="o", ms=2.5, mfc=ORANGE, zorder=5)
    ax_c1.scatter([0.0], [0.0], marker="+", s=34.0, color=INK, linewidths=1.0, zorder=6)
    ax_c1.scatter([xb], [yb], marker="x", s=24.0, color=ORANGE, linewidths=1.2, zorder=6)
    ax_c1.set_aspect("equal")
    ax_c1.set_xlim(-1.0, 1.0)
    ax_c1.set_ylim(-1.0, 1.0)
    ax_c1.set_xticks([-1, 0, 1])
    ax_c1.set_yticks([-1, 0, 1])
    ax_c1.tick_params(direction="in", top=True, right=True, labelsize=6.6)
    ax_c1.set_xlabel(r"$\Phi_{\mathbf{0}}$", fontsize=7.4)
    ax_c1.set_ylabel(r"$\Phi_{|\alpha|\geq 1}$", fontsize=7.4)
    ax_c1.set_title(r"Soft-IC ($\kappa\!\sim\!\sigma^{-4},\,\mathrm{Var}(0)>0$)", fontsize=6.9, fontweight="bold", color=INK, pad=5)

    # Exact isotropic lifted trajectory directly to (0, 0)
    lx, ly = -0.78, 0.72
    l_traj_x, l_traj_y = [lx], [ly]
    for _ in range(5):
        lx *= 0.42
        ly *= 0.42
        l_traj_x.append(lx)
        l_traj_y.append(ly)

    levels_l = np.linspace(0.0, 1.0, 10)
    ax_c2.contourf(GX, GY, Z_lift, levels=levels_l, cmap="Blues", extend="max", alpha=0.58)
    ax_c2.contour(GX, GY, Z_lift, levels=levels_l[1:6], colors=NAVY, linewidths=0.70)
    _arrow(ax_c2, (-0.78, 0.72), (-0.06, 0.06), color=INK, lw=1.35, scale=9.5, zorder=5)
    ax_c2.scatter(l_traj_x[:-1], l_traj_y[:-1], s=8.0, color=NAVY, zorder=6)
    ax_c2.scatter([0.0], [0.0], color=NAVY, edgecolors=INK, linewidths=0.8, s=34.0, zorder=7)
    ax_c2.set_aspect("equal")
    ax_c2.set_xlim(-1.0, 1.0)
    ax_c2.set_ylim(-1.0, 1.0)
    ax_c2.set_xticks([-1, 0, 1])
    ax_c2.set_yticks([-1, 0, 1])
    ax_c2.tick_params(direction="in", top=True, right=True, labelsize=6.6)
    ax_c2.set_xlabel(r"$\widetilde{\Phi}_{\mathbf{0}}$", fontsize=7.4)
    ax_c2.set_ylabel(r"$\widetilde{\Phi}_{|\alpha|\geq 1}$", fontsize=7.2, labelpad=2.0)
    ax_c2.set_title(r"Lifted ($\kappa\!\sim\!\mathcal{O}(1),\,\mathrm{Var}(0)\equiv 0$)", fontsize=6.9, fontweight="bold", color=INK, pad=5)

    # ==================== (d) FOCK-SHELL PARSEVAL ISOMETRY & CAUSAL MEASURE ====================
    sub_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], wspace=0.44)
    ax_d1 = fig.add_subplot(sub_d[0, 0])
    ax_d2 = fig.add_subplot(sub_d[0, 1])

    shells = np.array([0, 1, 2, 3])
    M_modes = 15
    n_p = np.array([math.comb(M_modes + int(p) - 1, int(p)) for p in shells], dtype=float)
    ax_d1.semilogy(shells, np.ones_like(shells), marker="o", ms=4.2, lw=1.65, color=NAVY, label=r"Parseval ($\mathcal{O}(1)$)")
    ax_d1.semilogy(shells, 1.0 / n_p, marker="s", ms=4.0, ls="--", lw=1.45, color=ORANGE, label=r"Mean-Pool ($1/N_p$)")
    ax_d1.fill_between(shells, 1.0 / n_p, np.ones_like(shells), color=ORANGE, alpha=0.10)
    _arrow(ax_d1, (3.0, 1.0 / n_p[-1] * 1.45), (3.0, 0.72), color=INK, lw=0.8, scale=7.0, arrowstyle="<|-|>", zorder=5)
    ax_d1.text(2.86, 0.045, r"$680\times$", ha="right", va="center", fontsize=6.2, fontweight="bold", color=INK)
    ax_d1.set_xticks(shells)
    ax_d1.set_xticklabels(["0\n(1)", "1\n(15)", "2\n(120)", "3\n(680)"], fontsize=6.4)
    ax_d1.set_yticks([1e-3, 1e-2, 1e-1, 1e0])
    ax_d1.minorticks_off()
    ax_d1.set_xlim(-0.35, 3.35)
    ax_d1.set_ylim(7e-4, 3.5)
    ax_d1.set_xlabel(r"Shell $p$ ($N_p$)", fontsize=7.3)
    ax_d1.set_ylabel("Per-mode weight (log)", fontsize=7.3)
    ax_d1.tick_params(direction="in", which="major", top=True, right=True, labelsize=6.6)
    ax_d1.grid(True, which="major", ls="--", alpha=0.35, color=GRID, lw=0.45)
    ax_d1.legend(loc="lower left", fontsize=6.0, handlelength=1.25, borderpad=0.25)
    ax_d1.set_title(r"Shell Weight vs. $N_p$", fontsize=7.3, fontweight="bold", pad=5)

    # Right half of (d): Exact normalized Eq. (21) causal measure w_k = tilde_w_k / mean(tilde_w)
    N_t = 64
    tt = np.linspace(0.0, 1.0, N_t)
    # Realistic slice residual energy profiles ell_j: early (front-loaded), mid (uniform), converged (vanishing)
    ell_early = np.exp(-4.0 * tt) + 0.05
    ell_mid = 0.4 + 0.6 * np.exp(-1.5 * (tt - 0.35) ** 2)
    ell_conv = np.ones_like(tt) * 1e-4

    def _causal_w(ell: np.ndarray, eps_eff: float) -> np.ndarray:
        s_norm = ell / (np.sum(ell) + 1e-12)
        cum_prev = np.concatenate([[0.0], np.cumsum(s_norm[:-1])])
        w_tilde = np.exp(-eps_eff * cum_prev)
        return w_tilde / np.mean(w_tilde)

    w_early = _causal_w(ell_early, eps_eff=2.45)
    w_mid = _causal_w(ell_mid, eps_eff=1.5)
    w_conv = _causal_w(ell_conv, eps_eff=0.05)

    ax_d2.axhline(1.0, color=LIGHT_SLATE, ls=":", lw=0.8, zorder=1)
    ax_d2.fill_between(tt, 0.0, w_early, color=ORANGE, alpha=0.09, zorder=2)
    ax_d2.plot(tt, w_early, color=ORANGE, ls="-", lw=1.50, label="Early focus", zorder=4)
    ax_d2.plot(tt, w_mid, color=TEAL, ls="--", lw=1.40, label="Mid wave", zorder=4)
    ax_d2.plot(tt, w_conv, color=NAVY, ls=":", lw=1.55, label="Converged", zorder=4)
    _arrow(ax_d2, (0.20, 2.20), (0.70, 2.20), color=INK, lw=0.85, scale=7.5, zorder=5)
    ax_d2.text(0.45, 2.36, r"$t: 0 \rightarrow T$", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax_d2.set_xlim(-0.06, 1.06)
    ax_d2.set_ylim(-0.25, 4.65)
    ax_d2.set_xticks([0.0, 0.5, 1.0])
    ax_d2.set_xticklabels(["0", "0.5", "1"])
    ax_d2.set_yticks([0, 1, 2, 3, 4])
    ax_d2.set_xlabel(r"Normalized time $t / T$", fontsize=7.3)
    ax_d2.set_ylabel(r"Causal weight $w_k(t)$", fontsize=7.3)
    ax_d2.tick_params(direction="in", top=True, right=True, labelsize=6.6)
    ax_d2.grid(True, ls="--", alpha=0.35, color=GRID, lw=0.45)
    ax_d2.legend(loc="upper right", fontsize=6.0, handlelength=1.25, borderpad=0.25)
    ax_d2.set_title(r"Causal Measure $w_k = \tilde{w}_k/\bar{w}$", fontsize=7.3, fontweight="bold", pad=5)

    # ==================== 3. ROW-ALIGNED SUPER-TITLES & LIFTING MORPHISM ====================
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_fig = fig.transFigure.inverted()

    # Corridor lifting morphism arrow between ax_c1 and ax_c2 (cleanly above ax_c2 ylabel in upper corridor)
    p_c1 = ax_c1.get_position()
    p_c2 = ax_c2.get_position()
    ym_c = 0.5 * (p_c1.y0 + p_c1.y1)
    arrow_x0 = p_c1.x1 + 0.010
    arrow_x1 = p_c2.x0 - 0.010
    arrow_y = ym_c + 0.078
    _arrow(
        fig,
        (arrow_x0, arrow_y),
        (arrow_x1, arrow_y),
        color=NAVY,
        lw=1.35,
        scale=8.5,
        transform=fig.transFigure,
        zorder=7,
    )
    fig.text(
        0.5 * (arrow_x0 + arrow_x1),
        arrow_y + 0.010,
        r"$t\sigma^{|\alpha|}$",
        ha="center",
        va="bottom",
        fontsize=6.6,
        fontweight="bold",
        color=INK,
    )

    def _top_y_fig(axes_list: list[plt.Axes]) -> float:
        tops = []
        for a in axes_list:
            bb_px = a.get_tightbbox(renderer)
            if bb_px is not None:
                _, y1_fig = inv_fig.transform((bb_px.x1, bb_px.y1))
                tops.append(y1_fig)
        return max(tops)

    row0_y = _top_y_fig([ax_a1, ax_a2, ax_b1, ax_b2]) + 0.014
    row1_y = _top_y_fig([ax_c1, ax_c2, ax_d1, ax_d2]) + 0.014

    a_xc = 0.5 * (ax_a1.get_position().x0 + ax_a2.get_position().x1)
    b_xc = 0.5 * (ax_b1.get_position().x0 + ax_b2.get_position().x1)
    c_xc = 0.5 * (ax_c1.get_position().x0 + ax_c2.get_position().x1)
    d_xc = 0.5 * (ax_d1.get_position().x0 + ax_d2.get_position().x1)

    fig.text(a_xc, row0_y, r"(a) Triangular Propagator & $\mathcal{P}_{\mathrm{sg}}$ Shield", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=INK)
    fig.text(b_xc, row0_y, r"(b) Stiefel Chaos Frame & Separable $\mathsf{jvp}$ Decoupling", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=INK)
    fig.text(c_xc, row1_y, "(c) Quotient Lifting & Hessian Preconditioning", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=INK)
    fig.text(d_xc, row1_y, "(d) Fock-Shell Parseval Isometry & Causal Measure", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=INK)

    _save_fig(fig, out_stem)


def main() -> None:
    fig_dir = Path("paper/figures")
    generate_positioning_figure(fig_dir / "fig0_positioning")
    generate_mechanism_figure(fig_dir / "fig2_mechanism")


if __name__ == "__main__":
    main()
