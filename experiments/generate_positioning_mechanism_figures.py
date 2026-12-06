"""Generate best-in-class Positioning (Fig. 1) & Mechanism (Fig. 3) at exact 1:1 journal width."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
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

# Strict 1:1 publication typography: Times New Roman + STIX math, pure #000000 black text, Type 42 PDF
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 7.6,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.titlecolor": "#000000",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.72,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "legend.frameon": False,
    }
)

# Okabe-Ito colorblind-safe focal palette (color strictly on geometry, never on text)
NAVY = "#0072B2"
HERO_HALO = "#DCEBFA"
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
SOFT_ORANGE_PILL = "#FFF8F3"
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
            out_of_bounds.append(
                f"'{content.replace(chr(10), ' ')}' ({bb.x0:.1f},{bb.y0:.1f},{bb.x1:.1f},{bb.y1:.1f})"
            )
        shrunk = mpl.transforms.Bbox.from_extents(bb.x0 + 0.7, bb.y0 + 0.7, bb.x1 - 0.7, bb.y1 - 0.7)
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
    container: plt.Axes | plt.Figure,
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
    if hasattr(container, "add_patch"):
        container.add_patch(arr)
    else:
        container.add_artist(arr)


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
    """Draw a crisp architectural space card with depth shadow, semantic ribbon, and host inset."""
    shadow = FancyBboxPatch(
        (x0 + 0.045, y0 - 0.045),
        w,
        h,
        boxstyle="square,pad=0.0",
        facecolor=SHADOW,
        edgecolor="none",
        alpha=0.88,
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

    accent = Rectangle(
        (x0, y0 + h - hdr_h),
        0.075,
        hdr_h,
        facecolor=accent_color,
        edgecolor="none",
        zorder=3.5,
    )
    ax.add_patch(accent)

    ax.text(
        x0 + 0.515 * w,
        y0 + h - 0.5 * hdr_h,
        title,
        ha="center",
        va="center",
        fontsize=5.85,
        fontweight="bold",
        color=INK,
        zorder=4,
    )

    pad_x = 0.14
    pad_b = 0.12
    pad_t = 0.10
    host = ax.inset_axes(
        [x0 + pad_x, y0 + pad_b, w - 2 * pad_x, h - hdr_h - pad_b - pad_t],
        transform=ax.transData,
        zorder=5,
    )
    host.set_xticks([])
    host.set_yticks([])
    for sp in host.spines.values():
        sp.set_visible(False)
    host.set_facecolor("white")
    return host


def _clean_sub_box(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
        sp.set_linewidth(0.60)
    ax.set_facecolor("white")


def generate_positioning_figure(out_stem: Path) -> None:
    """Figure 1: Symmetric 2x2 Orthogonal Commutative Operator Diagram at Exact 1:1 Column Width (6.55 in)."""
    fig, ax = plt.subplots(figsize=(6.55, 4.25))
    ax.set_xlim(0.0, 10.2)
    ax.set_ylim(0.0, 6.08)
    ax.axis("off")

    # Exact symmetric 2x2 operator square geometry
    W, H = 2.94, 1.92
    X_L, X_R = 0.18, 7.08
    Y_T, Y_B = 3.92, 0.22
    x_mid = 0.5 * ((X_L + W) + X_R)      # 5.10 (exact horizontal center)
    y_vert_mid = 0.5 * (Y_T + Y_B + H)   # 3.03 (exact vertical center)

    # ==================== 1. FOUR SYMMETRIC OPERATOR SPACES ====================
    # --- Top-Left: Input Manifold K = U_0 x Theta (Left: periodic u_0 + sensors; Right: param manifold Theta) ---
    host_k = _draw_space_frame(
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
    in_k_u = host_k.inset_axes([0.0, 0.0, 0.69, 1.0])
    in_k_th = host_k.inset_axes([0.72, 0.0, 0.28, 1.0])
    _clean_sub_box(in_k_u)
    _clean_sub_box(in_k_th)

    xg = torch.linspace(0.0, 1.0, 97)
    u0s = sample_periodic_initial_conditions(3, xg, generator=torch.Generator().manual_seed(2026)).numpy()
    x_np = xg.numpy()
    in_k_u.axhline(0.0, color=GRID, lw=0.55, zorder=1)
    in_k_u.fill_between(x_np, 0.0, u0s[0], color=NAVY, alpha=0.10, zorder=1)
    for arr_u, col, ls_u, lw_u in zip(u0s, (NAVY, TEAL, SLATE), ("-", "--", ":"), (1.25, 1.10, 1.00)):
        in_k_u.plot(x_np, arr_u, color=col, ls=ls_u, lw=lw_u, zorder=3)
    sens_idx = np.linspace(5, len(x_np) - 6, 8, dtype=int)
    in_k_u.vlines(x_np[sens_idx], 0.0, u0s[0, sens_idx], color=NAVY, lw=0.50, alpha=0.45, zorder=2)
    in_k_u.scatter(x_np[sens_idx], u0s[0, sens_idx], s=8.0, color=NAVY, edgecolors="white", linewidths=0.3, zorder=4)
    in_k_u.set_xlim(0.0, 1.0)
    in_k_u.set_ylim(-0.18, 2.78)
    in_k_u.text(
        0.05,
        2.62,
        r"$u_0^{(b)} \in C_{\mathrm{per}}^2$, $\{x_s\}$",
        fontsize=5.6,
        color=INK,
        va="top",
        ha="left",
        bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=5,
    )

    # Parameter fiber manifold Theta = (nu, sigma)
    in_k_th.set_facecolor(SOFT_PILL)
    for g_val in (0.25, 0.50, 0.75):
        in_k_th.axhline(g_val, color=GRID, lw=0.40, ls=":", zorder=1)
        in_k_th.axvline(g_val, color=GRID, lw=0.40, ls=":", zorder=1)
    th_nu = np.array([0.24, 0.68, 0.42, 0.76, 0.30, 0.56])
    th_sig = np.array([0.28, 0.62, 0.72, 0.34, 0.50, 0.22])
    in_k_th.scatter(th_nu[:3], th_sig[:3], s=[12, 12, 12], color=[NAVY, TEAL, SLATE], edgecolors=INK, linewidths=0.35, zorder=4)
    in_k_th.scatter(th_nu[3:], th_sig[3:], s=7.0, color=LIGHT_SLATE, zorder=3)
    in_k_th.set_xlim(0.0, 1.0)
    in_k_th.set_ylim(0.0, 1.15)
    in_k_th.text(0.50, 1.08, r"$\Theta(\nu,\sigma)$", fontsize=5.5, color=INK, fontweight="bold", ha="center", va="top")

    # --- Top-Right: Bochner Space H = L^2(W, P; L^2_{x,t}) ---
    host_h = _draw_space_frame(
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
    in_h = host_h.inset_axes([0.0, 0.0, 1.0, 1.0])
    _clean_sub_box(in_h)
    rng = np.random.default_rng(19)
    n_t = 160
    tb = np.linspace(0.0, 1.0, n_t)
    dt_b = 1.0 / (n_t - 1)
    n_ens = 60
    u_ens = np.empty((n_ens, n_t))
    for k_mc in range(n_ens):
        dW = rng.normal(0.0, math.sqrt(dt_b), size=n_t - 1)
        W_path = np.concatenate([[0.0], np.cumsum(dW)])
        sigma_b = 0.34
        u_ens[k_mc] = 0.88 * np.exp((-0.18 - 0.5 * sigma_b**2) * tb + sigma_b * W_path)
    q10, q90 = np.percentile(u_ens, [10, 90], axis=0)
    in_h.fill_between(tb, q10, q90, color=LIGHT_SLATE, alpha=0.16, zorder=1)
    for k_mc in range(3, 17):
        in_h.plot(tb, u_ens[k_mc], color=LIGHT_SLATE, lw=0.42, alpha=0.30, zorder=2)
    u_drift = 0.88 * np.exp(-0.18 * tb)
    in_h.plot(tb, u_drift, color=SLATE, ls="--", lw=0.80, alpha=0.85, zorder=3)
    in_h.plot(tb, u_ens[0], color=NAVY, lw=0.95, zorder=4)
    in_h.plot(tb, u_ens[1], color=TEAL, lw=0.95, zorder=4)
    in_h.plot(tb, u_ens[2], color=ORANGE, lw=0.95, zorder=4)

    # Bottom white-noise singular impulse strip dW \in S'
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
        fontsize=5.7,
        color=INK,
        va="top",
        ha="left",
        bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=5,
    )

    # --- Compute REAL exact analytical WCE solution ---
    idx_e = MultiIndexSet(4, 2)
    t_e = torch.linspace(0.0, 1.0, 96)
    u0_e = torch.tensor(u0s[0:1], dtype=torch.float32)
    u_modes = solve_exact_wce_advection_diffusion(
        u0_e,
        t_e,
        v=torch.tensor([0.20]),
        nu=torch.tensor([0.04]),
        sigma=torch.tensor([0.42]),
        index_set=idx_e,
    )[0].numpy()  # (15, 97, 96)

    # --- Bottom-Left: Chaos Space H_{M,P} (Left: smooth modes; Right: Fock-shell L^2 energy bars) ---
    host_wce = _draw_space_frame(
        ax,
        X_L,
        Y_B,
        W,
        H,
        r"Chaos Space $\mathcal{H}_{M,P} = \mathcal{H}_0 \oplus \cdots \oplus \mathcal{H}_P$",
        header_bg=SOFT_NAVY,
        edgecolor=NAVY,
        accent_color=NAVY,
        lw=1.40,
    )
    in_wce = host_wce.inset_axes([0.0, 0.0, 0.72, 1.0])
    in_fock = host_wce.inset_axes([0.75, 0.0, 0.25, 1.0])
    _clean_sub_box(in_wce)
    _clean_sub_box(in_fock)

    t_np = t_e.numpy()
    ix_probe = 36
    u_p0 = u_modes[0, ix_probe, :]         # p=0 exact mean trajectory
    u_p1 = 1.35 * u_modes[1, ix_probe, :]  # p=1 exact mode (1,0,0,0)
    u_p2 = 5.5 * u_modes[7, ix_probe, :]   # p=2 exact mixed mode (1,0,1,0)
    in_wce.axhline(0.0, color=GRID, ls=":", lw=0.70, zorder=1)
    in_wce.plot(t_np, u_p0, color=NAVY, lw=1.40, zorder=4)
    in_wce.plot(t_np, u_p1, color=TEAL, ls="--", lw=1.20, zorder=4)
    in_wce.plot(t_np, u_p2, color=ORANGE, ls="-.", lw=1.15, zorder=4)
    ymax_w = max(float(np.max(u_p0)), 1.25)
    ymin_w = min(float(np.min(u_p2)) - 0.30, -0.45)
    in_wce.set_xlim(0.0, 1.0)
    in_wce.set_ylim(ymin_w, ymax_w * 1.34)
    in_wce.text(
        0.04,
        ymax_w * 1.26,
        r"Smooth $C^{2,1}$; $\mathcal{H}_0\!\perp\!\mathcal{H}_1\!\perp\!\mathcal{H}_2$",
        fontsize=5.5,
        color=INK,
        va="top",
        ha="left",
        zorder=5,
    )
    in_wce.text(0.94, float(u_p0[-1]) + 0.06, r"$p=0$", fontsize=5.7, color=INK, fontweight="bold", ha="right", va="bottom")
    in_wce.text(0.44, float(u_p1[42]) + 0.05, r"$p=1$", fontsize=5.7, color=INK, fontweight="bold", ha="center", va="bottom")
    idx_min_p2 = int(np.argmin(u_p2))
    in_wce.text(float(t_np[idx_min_p2]), float(u_p2[idx_min_p2]) - 0.05, r"$p=2$", fontsize=5.7, color=INK, fontweight="bold", ha="center", va="top")

    # Miniature orthogonal Fock-shell L^2 energy bar spectrum (H_0, H_1, H_2)
    in_fock.set_facecolor(SOFT_PILL)
    e_h0 = float(np.mean(u_modes[0] ** 2))
    e_h1 = float(np.sum(np.mean(u_modes[1:5] ** 2, axis=(1, 2))))
    e_h2 = float(np.sum(np.mean(u_modes[5:] ** 2, axis=(1, 2))))
    e_bars = np.array([e_h0, max(e_h1 * 3.0, 0.25), max(e_h2 * 18.0, 0.09)])
    e_bars = e_bars / (e_bars[0] + 1e-12)
    in_fock.bar([0, 1, 2], e_bars, width=0.58, color=[NAVY, TEAL, ORANGE], edgecolor=INK, linewidth=0.45, zorder=3)
    in_fock.set_xlim(-0.6, 2.6)
    in_fock.set_ylim(0.0, 1.32)
    in_fock.text(1.0, 1.24, r"$\|\mathcal{H}_p\|^2$", fontsize=5.5, color=INK, fontweight="bold", ha="center", va="top")

    # --- Bottom-Right: Moment Space M(u) = (E[u], Var, Cov) ---
    host_m = _draw_space_frame(
        ax,
        X_R,
        Y_B,
        W,
        H,
        r"Moment Space $\mathcal{M}(u)=(\mathbb{E}[u],\mathrm{Var},\mathrm{Cov})$",
        header_bg=SOFT_NAVY,
        edgecolor=NAVY,
        accent_color=NAVY,
        lw=1.40,
    )
    in_m = host_m.inset_axes([0.0, 0.0, 1.0, 1.0])
    _clean_sub_box(in_m)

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
    xm = 0.77 * x_np
    in_m.fill_between(xm, mu_T - 2.0 * sd_T, mu_T + 2.0 * sd_T, color=NAVY, alpha=0.12, zorder=2)
    in_m.fill_between(xm, mu_T - sd_T, mu_T + sd_T, color=NAVY, alpha=0.26, zorder=3)
    in_m.plot(xm, mu_T + 2.0 * sd_T, color=NAVY, lw=0.45, alpha=0.55, zorder=3)
    in_m.plot(xm, mu_T - 2.0 * sd_T, color=NAVY, lw=0.45, alpha=0.55, zorder=3)
    in_m.plot(xm, mu_T, color=NAVY, lw=1.40, zorder=4)

    # Probe slice -> rotated non-Gaussian log-normal marginal law p(u)
    in_m.axvline(0.785, color=SLATE, ls=":", lw=0.70, zorder=2)
    mu_probe = float(mu_T[-1])
    sd_probe = max(float(sd_T[-1]), 0.18)
    s2 = math.log(1.0 + (sd_probe / mu_probe) ** 2)
    mu_ln = math.log(mu_probe) - 0.5 * s2
    u_supp = np.linspace(max(0.05, mu_probe - 2.5 * sd_probe), mu_probe + 2.7 * sd_probe, 120)
    pdf_ln = np.exp(-0.5 * (np.log(u_supp) - mu_ln) ** 2 / s2) / (u_supp * math.sqrt(2.0 * math.pi * s2))
    pdf_scaled = 0.80 + 0.17 * (pdf_ln / (np.max(pdf_ln) + 1e-12))
    in_m.fill_betweenx(u_supp, 0.80, pdf_scaled, color=NAVY, alpha=0.22, zorder=3)
    in_m.plot(pdf_scaled, u_supp, color=NAVY, lw=0.95, zorder=4)
    in_m.scatter([0.77], [mu_probe], s=9.0, color=NAVY, zorder=5)

    ymin_m = float(np.min(mu_T - 2.35 * sd_T))
    ymax_m = float(np.max(mu_T + 2.4 * sd_T))
    span_m = ymax_m - ymin_m
    in_m.set_xlim(0.0, 1.0)
    in_m.set_ylim(ymin_m - 0.15 * span_m, ymax_m + 0.44 * span_m)
    in_m.text(0.30, ymax_m + 0.36 * span_m, r"$\mathbb{E}[u]\pm 2\,\mathrm{SD}$", fontsize=5.7, color=INK, va="top", ha="left", zorder=5)
    in_m.text(0.89, ymax_m + 0.36 * span_m, r"$p(u)$", fontsize=5.7, color=INK, va="top", ha="center", zorder=5)

    # Compact two-point spatial covariance heatmap Cov(x, x') inset in top-left of M(u)
    sub_cov = u_modes_m[1:, ::6, -1]  # (14, 17)
    cov_mat = sub_cov.T @ sub_cov
    in_cov = in_m.inset_axes([0.03, 0.51, 0.23, 0.35])
    in_cov.imshow(cov_mat, cmap="Blues", aspect="equal", origin="upper")
    in_cov.set_xticks([])
    in_cov.set_yticks([])
    for sp in in_cov.spines.values():
        sp.set_color(SLATE)
        sp.set_linewidth(0.55)
    in_cov.text(0.5, 1.07, r"$\mathrm{Cov}$", transform=in_cov.transAxes, fontsize=5.2, fontweight="bold", color=INK, ha="center", va="bottom")

    # ==================== 2. STRICTLY ORTHOGONAL MORPHISMS ====================
    # --- Top Corridor (0-deg horizontal morphisms between K and H) ---
    y_kl = Y_T + 1.46
    _arrow(ax, (X_L + W + 0.10, y_kl), (X_R - 0.10, y_kl), color=ORANGE, lw=1.20, ls="--", scale=10.0)
    ax.plot([x_mid], [y_kl], marker="x", ms=5.0, mew=1.2, color=ORANGE, zorder=7)
    ax.text(
        x_mid,
        y_kl + 0.08,
        r"Pathwise KL + PI-DeepONet (WZ drift; $\mathcal{O}(M)$ var.)",
        ha="center",
        va="bottom",
        fontsize=6.1,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.10", facecolor=SOFT_ORANGE_PILL, edgecolor="none", alpha=0.85),
    )

    y_exact = Y_T + 0.89
    _arrow(ax, (X_L + W + 0.10, y_exact), (X_R - 0.10, y_exact), color=INK, lw=1.50, scale=11.0)
    ax.text(
        x_mid,
        y_exact + 0.07,
        r"Exact Rough It$\hat{\mathrm{o}}$ Operator $\mathcal{G}^\dagger$",
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=INK,
    )

    y_sup = Y_T + 0.34
    _arrow(ax, (X_R - 0.10, y_sup), (X_L + W + 0.10, y_sup), color=ORANGE, lw=1.20, ls=":", scale=10.0)
    ax.text(
        x_mid,
        y_sup - 0.07,
        "Supervised NO / WCE-NO\n" + r"(offline MC data; OOD $\sigma$ shift)",
        ha="center",
        va="top",
        fontsize=6.1,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.10", facecolor=SOFT_ORANGE_PILL, edgecolor="none", alpha=0.85),
    )

    # --- Left Vertical Corridor (K -> H_{M,P}) ---
    x_cwce = X_L + 1.18  # 1.36
    _arrow(ax, (x_cwce, Y_T - 0.06), (x_cwce, Y_B + H + 0.06), color=TEAL, lw=1.30, ls="--", scale=10.0)
    ax.text(
        x_cwce - 0.11,
        y_vert_mid,
        "Classical WCE\n/ Modal PINNs\n" + r"(1 fixed $u_0,\theta$)",
        ha="right",
        va="center",
        fontsize=5.65,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.11", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.6),
    )

    # Hero vertical morphism with Soft-Navy routing halo strictly inside corridor
    x_ours = X_L + 2.12  # 2.30
    ax.plot([x_ours, x_ours], [Y_B + H + 0.22, Y_T - 0.14], color=HERO_HALO, lw=4.8, solid_capstyle="round", zorder=4)
    _arrow(ax, (x_ours, Y_T - 0.06), (x_ours, Y_B + H + 0.06), color=NAVY, lw=2.10, scale=12.5, zorder=6)
    ax.text(
        x_ours + 0.13,
        y_vert_mid,
        r"PI-WCE-DeepONet $\mathcal{G}_\Phi$"
        + "\n"
        + r"(Ours; $\widetilde{\mathcal{R}}_\gamma=0$, $0$ MC)",
        ha="left",
        va="center",
        fontsize=6.3,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=SOFT_NAVY, edgecolor=NAVY, lw=1.0),
        zorder=7,
    )

    # --- Exact Centered Commutativity Emblem at x_mid = 5.10 ---
    arc = Arc((x_mid, y_vert_mid), width=1.18, height=0.88, angle=0.0, theta1=38.0, theta2=322.0, color=MID_SLATE, lw=0.90, zorder=4)
    ax.add_patch(arc)
    th_end = math.radians(322.0)
    _arrow(
        ax,
        (x_mid + 0.59 * math.cos(th_end - 0.18), y_vert_mid + 0.44 * math.sin(th_end - 0.18)),
        (x_mid + 0.59 * math.cos(th_end), y_vert_mid + 0.44 * math.sin(th_end)),
        color=MID_SLATE,
        lw=0.90,
        scale=7.0,
        zorder=5,
    )
    ax.text(
        x_mid,
        y_vert_mid,
        r"$\mathcal{M}\circ\mathcal{G}^\dagger \approx \mathcal{S}\circ\mathcal{G}_\Phi$",
        ha="center",
        va="center",
        fontsize=6.6,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.13", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.75),
        zorder=6,
    )

    # --- Right Vertical Corridor (H -> M(u) via MC) ---
    x_mc = X_R + 0.46  # 7.54
    _arrow(ax, (x_mc, Y_T - 0.06), (x_mc, Y_B + H + 0.06), color=SLATE, lw=1.30, ls="--", scale=10.0)
    ax.text(
        x_mc + 0.13,
        y_vert_mid,
        "Classical MC & Rollouts\n" + r"$\mathcal{O}(N_{\mathrm{MC}}^{-1/2})$ sampling",
        ha="left",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.12", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.6),
    )

    # --- Bottom Corridor (H_{M,P} -> M(u) via Hero 1-Pass Parseval Isometry) ---
    y_bot = Y_B + 0.5 * H
    ax.plot([X_L + W + 0.18, X_R - 0.28], [y_bot, y_bot], color=HERO_HALO, lw=4.8, solid_capstyle="round", zorder=4)
    _arrow(ax, (X_L + W + 0.10, y_bot), (X_R - 0.10, y_bot), color=NAVY, lw=2.10, scale=12.5, zorder=6)
    ax.text(
        x_mid,
        y_bot + 0.10,
        r"1-Pass Parseval Isometry $\mathcal{S}$",
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        x_mid,
        y_bot - 0.11,
        r"$\langle H_\alpha, H_\beta\rangle_{\mathbb{P}} = \delta_{\alpha\beta} \Rightarrow (\hat{u}_{\mathbf{0}},\, \|\hat{\mathbf{u}}_{\geq 1}\|_2^2)$",
        ha="center",
        va="top",
        fontsize=6.7,
        color=INK,
    )

    _save_fig(fig, out_stem)


def generate_mechanism_figure(out_stem: Path) -> None:
    """Figure 3: Uniform 1:1 Box-Aspect 8-Subpanel Mechanism Architecture (Exact Column Width 6.55 in)."""
    fig = plt.figure(figsize=(6.55, 5.20))
    outer = GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.24, left=0.070, right=0.982, top=0.875, bottom=0.090)

    # Shared equal 1:1 inner sub-grid geometry across ALL 4 quadrants for exact horizontal/vertical spine parity
    SUB_KW = dict(width_ratios=[1.0, 1.0], wspace=0.60)

    # ==================== (a) TRIANGULAR PROPAGATOR & FELDHEIM SPARSITY ====================
    sub_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], **SUB_KW)
    ax_a1 = fig.add_subplot(sub_a[0, 0])
    ax_a2 = fig.add_subplot(sub_a[0, 1])

    idx4 = MultiIndexSet(4, 2)
    wtp4 = WickTripleProduct(idx4)
    J = idx4.num_indices  # 15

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
    ax_a1.imshow(grid_cat, cmap=cmap_a, vmin=0, vmax=3, aspect="auto", origin="upper", interpolation="none", zorder=1)
    for k_g in np.arange(-0.5, J + 0.5, 1.0):
        ax_a1.axhline(k_g, color=CELL_EDGE, lw=0.28, zorder=2)
        ax_a1.axvline(k_g, color=CELL_EDGE, lw=0.28, zorder=2)
    ax_a1.add_patch(
        Rectangle((0.5, -0.5), J - 1.0, 1.0, facecolor="none", edgecolor=ORANGE, hatch="////", lw=0.42, zorder=3)
    )
    ax_a1.plot([-0.5, J - 0.5], [-0.5, J - 0.5], color=LIGHT_SLATE, ls=":", lw=0.72, zorder=3)
    for b in (0.5, 4.5):
        ax_a1.axvline(b, color=INK, ls="--", lw=0.72, zorder=4)
        ax_a1.axhline(b, color=INK, ls="--", lw=0.72, zorder=4)

    ax_a1.set_xticks([0, 2.5, 9.5])
    ax_a1.set_xticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=6.6)
    ax_a1.set_yticks([0, 2.5, 9.5])
    ax_a1.set_yticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=6.6)
    ax_a1.set_xlabel(r"Source shell $\beta$", fontsize=6.9)
    ax_a1.set_ylabel(r"Target eq. $\gamma$", fontsize=6.9)
    ax_a1.tick_params(direction="out", length=2.4, width=0.60)
    ax_a1.set_box_aspect(1.0)
    ax_a1.set_title(r"Propagator ($J=15$)", fontsize=6.9, fontweight="bold", pad=19)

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
        fontsize=5.7,
        columnspacing=0.55,
        handlelength=0.95,
        handletextpad=0.30,
    )
    ax_a1.text(
        9.6,
        2.5,
        "Upper Itô = 0\n(Zero WZ drift)",
        ha="center",
        va="center",
        fontsize=5.4,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=GRID, lw=0.6),
        zorder=5,
    )

    # Right half of (a): Combinatorial Feldheim triad sparsity N_nnz vs dense J^3
    m_list = [2, 4, 6, 8, 12, 15]
    j_comb, nnz_comb = [], []
    for m_k in m_list:
        iset = MultiIndexSet(m_k, 2)
        wtp_m = WickTripleProduct(iset)
        j_comb.append(iset.num_indices)
        nnz_comb.append(int(wtp_m.values.numel()))
    j_comb_arr = np.array(j_comb, dtype=float)
    nnz_arr = np.array(nnz_comb, dtype=float)
    dense_arr = j_comb_arr**3

    ax_a2.loglog(j_comb_arr, dense_arr, color=SLATE, ls="--", marker="o", ms=3.0, mfc="white", lw=1.30, label=r"Dense $J^3$")
    ax_a2.loglog(j_comb_arr, nnz_arr, color=NAVY, ls="-", marker="s", ms=3.1, lw=1.50, label=r"Feldheim $N_{\mathrm{nnz}}$")
    ax_a2.fill_between(j_comb_arr, nnz_arr, dense_arr, color=NAVY, alpha=0.10)
    ax_a2.axhline(512.0, color=TEAL, ls=":", lw=1.05, label=r"Chunk $N_{\mathrm{blk}}$")
    ax_a2.set_xlim(4.0, 220.0)
    ax_a2.set_ylim(25.0, 1.2e7)
    ax_a2.set_xticks([6, 15, 45, 136])
    ax_a2.set_xticklabels(["6", "15", "45", "136"], fontsize=6.3)
    ax_a2.set_yticks([1e2, 1e4, 1e6])
    ax_a2.minorticks_off()
    ax_a2.set_xlabel(r"Chaos modes $J$ ($P=2$)", fontsize=6.9)
    ax_a2.set_ylabel("Triad ops (log)", fontsize=6.9)
    ax_a2.tick_params(direction="in", which="major", top=True, right=True, labelsize=6.3)
    ax_a2.grid(True, which="major", ls="--", alpha=0.35, color=GRID, lw=0.42)
    ax_a2.legend(loc="upper left", fontsize=5.6, handlelength=1.1, borderpad=0.22)
    sparsity_pct = 100.0 * (1.0 - nnz_arr[-1] / dense_arr[-1])
    ratio_x = int(round(dense_arr[-1] / nnz_arr[-1]))
    ax_a2.annotate(
        f"{sparsity_pct:.1f}% sparse\n({ratio_x}" + r"$\times$)",
        xy=(136.0, nnz_arr[-1] * 0.85),
        xytext=(58.0, 92.0),
        ha="center",
        va="center",
        fontsize=5.6,
        fontweight="bold",
        color=INK,
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.75, shrinkA=2, shrinkB=2),
    )
    ax_a2.set_box_aspect(1.0)
    ax_a2.set_title("Feldheim Sparsity", fontsize=6.9, fontweight="bold", pad=5)

    # ==================== (b) STIEFEL GRAM MATRIX & SEPARABLE JVP SCALING ====================
    sub_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], **SUB_KW)
    ax_b1 = fig.add_subplot(sub_b[0, 0])
    ax_b2 = fig.add_subplot(sub_b[0, 1])

    torch.manual_seed(42)
    feats = idx4.features()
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

    off_mask = np.triu(np.ones((J, J), dtype=bool), k=1)
    mean_st_off = float(gram_st[off_mask].mean())
    mean_mlp_off = float(gram_mlp[off_mask].mean())

    split_gram = np.where(np.triu(np.ones((J, J), dtype=bool), k=0), gram_st, gram_mlp)
    im_b1 = ax_b1.imshow(split_gram, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto", origin="upper", interpolation="none", zorder=1)
    for k_g in np.arange(-0.5, J + 0.5, 1.0):
        ax_b1.axhline(k_g, color=CELL_EDGE, lw=0.22, zorder=2)
        ax_b1.axvline(k_g, color=CELL_EDGE, lw=0.22, zorder=2)
    for b in (0.5, 4.5):
        ax_b1.axvline(b, color=INK, ls=":", lw=0.60, zorder=3)
        ax_b1.axhline(b, color=INK, ls=":", lw=0.60, zorder=3)
    ax_b1.plot([-0.5, J - 0.5], [-0.5, J - 0.5], color=ORANGE, ls="--", lw=0.90, zorder=4)
    ax_b1.text(
        10.5,
        2.3,
        f"Stiefel: {mean_st_off:.2f}",
        ha="center",
        va="center",
        fontsize=5.3,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.12", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.55),
        zorder=5,
    )
    ax_b1.text(
        4.3,
        11.2,
        f"MLP: {mean_mlp_off:.2f}",
        ha="center",
        va="center",
        fontsize=5.3,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=GRID, lw=0.55),
        zorder=5,
    )
    ax_b1.set_xticks([0, 2.5, 9.5])
    ax_b1.set_xticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=6.6)
    ax_b1.set_yticks([0, 2.5, 9.5])
    ax_b1.set_yticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=6.6)
    ax_b1.set_xlabel(r"Chaos shell $\beta$", fontsize=6.9)
    ax_b1.set_ylabel(r"Chaos shell $\alpha$", fontsize=6.9)
    ax_b1.tick_params(direction="out", length=2.4, width=0.60)
    ax_b1.set_box_aspect(1.0)
    ax_b1.set_title("Gram: Stiefel vs. MLP", fontsize=6.9, fontweight="bold", pad=5)

    cax_b1 = ax_b1.inset_axes([1.035, 0.0, 0.050, 1.0])
    cb = fig.colorbar(im_b1, cax=cax_b1, ticks=[0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=5.6, length=2.0, width=0.55, pad=1.0)
    cb.outline.set_linewidth(0.60)

    # Right half of (b): 1D jvp Cost Decoupling (square aspect gives clean legend room)
    j_vals = np.logspace(1.0, 3.0, 60)
    cost_mono = j_vals * 1.0
    cost_sep = np.ones_like(j_vals) * 3.5
    j_pts = np.array([15.0, 55.0, 136.0, 680.0])
    ax_b2.loglog(j_vals, cost_mono, color=ORANGE, ls="--", lw=1.40, label=r"Monolithic $\mathcal{O}(JN_g)$")
    ax_b2.loglog(j_vals, cost_sep, color=NAVY, lw=1.60, label=r"Separable $\mathcal{O}(N_x\!+\!N_t)$")
    ax_b2.fill_between(j_vals, cost_sep, cost_mono, color=NAVY, alpha=0.10)
    ax_b2.scatter(j_pts, np.ones_like(j_pts) * 3.5, s=10.0, color=NAVY, zorder=4)
    ax_b2.scatter(j_pts, j_pts, s=10.0, facecolors="white", edgecolors=ORANGE, linewidths=0.85, zorder=4)
    _arrow(ax_b2, (136.0, 4.6), (136.0, 108.0), color=INK, lw=0.80, scale=7.0, arrowstyle="<|-|>", zorder=5)
    ax_b2.text(112.0, 22.0, r"$\mathcal{O}(J)$" + "\ngap", ha="right", va="center", fontsize=5.8, fontweight="bold", color=INK)
    ax_b2.set_xlim(7.0, 1400.0)
    ax_b2.set_ylim(0.55, 3600.0)
    ax_b2.set_xticks([10, 100, 1000])
    ax_b2.set_yticks([1e0, 1e1, 1e2, 1e3])
    ax_b2.minorticks_off()
    ax_b2.set_xlabel(r"Chaos cardinality $J$", fontsize=6.9)
    ax_b2.set_ylabel("AD cost (rel.)", fontsize=6.9, labelpad=2.5)
    ax_b2.tick_params(direction="in", which="major", top=True, right=True, labelsize=6.3)
    ax_b2.grid(True, which="major", ls="--", alpha=0.35, color=GRID, lw=0.42)
    ax_b2.legend(loc="upper left", fontsize=5.4, handlelength=1.05, borderpad=0.18)
    ax_b2.set_box_aspect(1.0)
    ax_b2.set_title(r"1D $\mathsf{jvp}$ Cost Decoupling", fontsize=6.9, fontweight="bold", pad=5)

    # ==================== (c) QUOTIENT LIFTING & HESSIAN CONDITIONING ====================
    sub_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], **SUB_KW)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c2 = fig.add_subplot(sub_c[0, 1])

    gx = np.linspace(-1.0, 1.0, 100)
    gy = np.linspace(-1.0, 1.0, 100)
    GX, GY = np.meshgrid(gx, gy)
    ang = 0.52
    ca, sa = math.cos(ang), math.sin(ang)
    xb, yb = 0.22, -0.16
    DX, DY = GX - xb, GY - yb
    U_l = DX * ca + DY * sa
    V_l = -DX * sa + DY * ca
    lam1, lam2 = 0.72, 4.20
    Z_soft = 0.5 * (lam1 * U_l**2 + lam2 * V_l**2)
    Z_lift = 0.5 * (GX**2 + GY**2)

    # Clean textbook damped zig-zag GD trajectory strictly inside [-0.9, 0.9]
    px, py = -0.78, 0.56
    traj_x, traj_y = [px], [py]
    eta_s = 0.395
    for _ in range(6):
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
    ax_c1.contour(GX, GY, Z_soft, levels=levels_s[1:7], colors=ORANGE, linewidths=0.68)
    # Subtle principal curvature eigenvector axes through biased minimum
    s_ax = np.linspace(-1.1, 1.1, 2)
    ax_c1.plot(xb + s_ax * ca, yb + s_ax * sa, color=SLATE, ls=":", lw=0.65, alpha=0.75)
    ax_c1.plot(xb - s_ax * sa, yb + s_ax * ca, color=SLATE, ls=":", lw=0.65, alpha=0.75)
    ax_c1.plot(traj_x, traj_y, color=INK, lw=1.05, marker="o", ms=2.5, mfc=ORANGE, zorder=5)
    ax_c1.scatter([0.0], [0.0], marker="+", s=34.0, color=INK, linewidths=1.0, zorder=6)
    ax_c1.scatter([xb], [yb], marker="x", s=24.0, color=ORANGE, linewidths=1.2, zorder=6)
    ax_c1.set_xlim(-1.0, 1.0)
    ax_c1.set_ylim(-1.0, 1.0)
    ax_c1.set_xticks([-1, 0, 1])
    ax_c1.set_yticks([-1, 0, 1])
    ax_c1.tick_params(direction="in", top=True, right=True, labelsize=6.3)
    ax_c1.set_xlabel(r"$\Phi_{\mathbf{0}}$", fontsize=7.0)
    ax_c1.set_ylabel(r"$\Phi_{|\alpha|\geq 1}$", fontsize=7.0)
    ax_c1.set_box_aspect(1.0)
    ax_c1.set_title(r"Soft-IC ($\kappa\!\sim\!\sigma^{-4},\,\mathrm{Var}(0)>0$)", fontsize=6.3, fontweight="bold", pad=5)

    # Radial isotropic phase portrait converging cleanly to (0, 0)
    levels_l = np.linspace(0.0, 1.0, 10)
    ax_c2.contourf(GX, GY, Z_lift, levels=levels_l, cmap="Blues", extend="max", alpha=0.58)
    ax_c2.contour(GX, GY, Z_lift, levels=levels_l[1:6], colors=NAVY, linewidths=0.68)
    ax_c2.axhline(0.0, color=SLATE, ls=":", lw=0.60, alpha=0.70)
    ax_c2.axvline(0.0, color=SLATE, ls=":", lw=0.60, alpha=0.70)
    # 3 convergent preconditioned trajectories
    for sx, sy, primary in [(-0.76, 0.68, True), (0.72, 0.66, False), (-0.66, -0.72, False)]:
        _arrow(ax_c2, (sx, sy), (0.06 * sx, 0.06 * sy), color=INK if primary else MID_SLATE, lw=1.25 if primary else 0.85, scale=8.5 if primary else 7.0, zorder=5)
        pts_s = np.array([1.0, 0.56, 0.28])
        ax_c2.scatter(pts_s * sx, pts_s * sy, s=7.0 if primary else 5.0, color=NAVY if primary else MID_SLATE, zorder=6)
    ax_c2.scatter([0.0], [0.0], color=NAVY, edgecolors=INK, linewidths=0.8, s=34.0, zorder=7)
    ax_c2.set_xlim(-1.0, 1.0)
    ax_c2.set_ylim(-1.0, 1.0)
    ax_c2.set_xticks([-1, 0, 1])
    ax_c2.set_yticks([-1, 0, 1])
    ax_c2.tick_params(direction="in", top=True, right=True, labelsize=6.3)
    ax_c2.set_xlabel(r"$\widetilde{\Phi}_{\mathbf{0}}$", fontsize=7.0)
    ax_c2.set_ylabel(r"$\widetilde{\Phi}_{|\alpha|\geq 1}$", fontsize=7.0, labelpad=2.0)
    ax_c2.set_box_aspect(1.0)
    ax_c2.set_title(r"Lifted ($\kappa\!\sim\!\mathcal{O}(1),\,\mathrm{Var}(0)\equiv 0$)", fontsize=6.3, fontweight="bold", pad=5)

    # ==================== (d) FOCK-SHELL PARSEVAL ISOMETRY & CAUSAL MEASURE ====================
    sub_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], **SUB_KW)
    ax_d1 = fig.add_subplot(sub_d[0, 0])
    ax_d2 = fig.add_subplot(sub_d[0, 1])

    shells = np.array([0, 1, 2, 3])
    M_modes = 15
    n_p = np.array([math.comb(M_modes + int(p) - 1, int(p)) for p in shells], dtype=float)
    w_lambda = np.array([1.0, 0.20, 0.05, 0.025])  # relative order weights lambda_p / lambda_0 matching Sec. 3.3
    ax_d1.semilogy(shells, np.ones_like(shells), marker="o", ms=3.8, lw=1.60, color=NAVY, label=r"Parseval $\mathcal{O}(1)$")
    ax_d1.semilogy(shells, w_lambda, marker="^", ms=3.5, ls="-.", lw=1.20, color=TEAL, label=r"Order-wt $\lambda_p$")
    ax_d1.semilogy(shells, 1.0 / n_p, marker="s", ms=3.6, ls="--", lw=1.40, color=ORANGE, label=r"Mean-Pool $1/N_p$")
    ax_d1.fill_between(shells, 1.0 / n_p, np.ones_like(shells), color=ORANGE, alpha=0.09)
    _arrow(ax_d1, (3.0, 1.0 / n_p[-1] * 1.45), (3.0, 0.72), color=INK, lw=0.78, scale=6.8, arrowstyle="<|-|>", zorder=5)
    ax_d1.text(2.86, 0.095, r"$680\times$", ha="right", va="center", fontsize=5.8, fontweight="bold", color=INK)
    ax_d1.set_xticks(shells)
    ax_d1.set_xticklabels(["0\n(1)", "1\n(15)", "2\n(120)", "3\n(680)"], fontsize=6.1)
    ax_d1.set_yticks([1e-3, 1e-2, 1e-1, 1e0])
    ax_d1.minorticks_off()
    ax_d1.set_xlim(-0.35, 3.35)
    ax_d1.set_ylim(7e-4, 3.5)
    ax_d1.set_xlabel(r"Shell $p$ ($N_p$)", fontsize=6.9)
    ax_d1.set_ylabel("Per-mode weight", fontsize=6.9)
    ax_d1.tick_params(direction="in", which="major", top=True, right=True, labelsize=6.3)
    ax_d1.grid(True, which="major", ls="--", alpha=0.35, color=GRID, lw=0.42)
    ax_d1.legend(loc="lower left", fontsize=5.3, handlelength=1.1, borderpad=0.18)
    ax_d1.set_box_aspect(1.0)
    ax_d1.set_title(r"Shell Weight vs. $N_p$", fontsize=6.9, fontweight="bold", pad=5)

    # Right half of (d): Exact normalized Eq. (21) causal measure w_k = tilde_w_k / bar_w
    N_t = 64
    tt = np.linspace(0.0, 1.0, N_t)
    ell_early = np.exp(-4.0 * tt) + 0.05
    ell_mid = 0.4 + 0.6 * np.exp(-1.5 * (tt - 0.35) ** 2)
    ell_conv = np.ones_like(tt) * 1e-4

    def _causal_w(ell: np.ndarray, eps_eff: float) -> np.ndarray:
        s_norm = ell / (np.sum(ell) + 1e-12)
        cum_prev = np.concatenate([[0.0], np.cumsum(s_norm[:-1])])
        w_tilde = np.exp(-eps_eff * cum_prev)
        return w_tilde / np.mean(w_tilde)

    w_early = _causal_w(ell_early, eps_eff=2.45)
    w_mid = _causal_w(ell_mid, eps_eff=1.50)
    w_conv = _causal_w(ell_conv, eps_eff=0.05)

    ax_d2.axhline(1.0, color=LIGHT_SLATE, ls=":", lw=0.8, zorder=1)
    ax_d2.fill_between(tt, 0.0, w_early, color=ORANGE, alpha=0.09, zorder=2)
    ax_d2.plot(tt, w_early, color=ORANGE, ls="-", lw=1.45, label="Early focus", zorder=4)
    ax_d2.plot(tt, w_mid, color=TEAL, ls="--", lw=1.35, label="Mid wave", zorder=4)
    ax_d2.plot(tt, w_conv, color=NAVY, ls=":", lw=1.50, label="Converged", zorder=4)
    _arrow(ax_d2, (0.20, 2.22), (0.70, 2.22), color=INK, lw=0.80, scale=7.0, zorder=5)
    ax_d2.text(0.45, 2.38, r"$t: 0 \rightarrow T$", ha="center", va="bottom", fontsize=5.9, color=INK)
    ax_d2.set_xlim(-0.06, 1.06)
    ax_d2.set_ylim(-0.25, 4.65)
    ax_d2.set_xticks([0.0, 0.5, 1.0])
    ax_d2.set_xticklabels(["0", "0.5", "1"])
    ax_d2.set_yticks([0, 1, 2, 3, 4])
    ax_d2.set_xlabel(r"Normalized time $t / T$", fontsize=6.9)
    ax_d2.set_ylabel(r"Causal weight $w_k(t)$", fontsize=6.9)
    ax_d2.tick_params(direction="in", top=True, right=True, labelsize=6.3)
    ax_d2.grid(True, ls="--", alpha=0.35, color=GRID, lw=0.42)
    ax_d2.legend(loc="upper right", fontsize=5.5, handlelength=1.1, borderpad=0.18)
    ax_d2.set_box_aspect(1.0)
    ax_d2.set_title(r"Causal Measure $w_k = \tilde{w}_k/\bar{w}$", fontsize=6.9, fontweight="bold", pad=5)

    # ==================== 3. ROW-ALIGNED SUPER-TITLES, RULES & MORPHISM ====================
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_fig = fig.transFigure.inverted()

    # Corridor lifting morphism arrow between ax_c1 and ax_c2 (strictly above ax_c2 ylabel)
    p_c1 = ax_c1.get_position()
    p_c2 = ax_c2.get_position()
    ym_c = 0.5 * (p_c1.y0 + p_c1.y1)
    arrow_x0 = p_c1.x1 + 0.010
    arrow_x1 = p_c2.x0 - 0.010
    arrow_y = ym_c + 0.072
    _arrow(
        fig,
        (arrow_x0, arrow_y),
        (arrow_x1, arrow_y),
        color=NAVY,
        lw=1.30,
        scale=8.0,
        transform=fig.transFigure,
        zorder=7,
    )
    fig.text(
        0.5 * (arrow_x0 + arrow_x1),
        arrow_y + 0.008,
        r"$t\sigma^{|\alpha|}$",
        ha="center",
        va="bottom",
        fontsize=6.3,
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

    row0_rule_y = _top_y_fig([ax_a1, ax_a2, ax_b1, ax_b2]) + 0.012
    row1_rule_y = _top_y_fig([ax_c1, ax_c2, ax_d1, ax_d2]) + 0.012

    def _add_pillar_header(ax_l: plt.Axes, ax_r: plt.Axes, rule_y: float, title: str) -> None:
        x0 = ax_l.get_position().x0
        x1 = ax_r.get_position().x1
        xc = 0.5 * (x0 + x1)
        fig.add_artist(Line2D([x0, x1], [rule_y, rule_y], transform=fig.transFigure, color=GRID, lw=0.80))
        fig.add_artist(Line2D([xc - 0.035, xc + 0.035], [rule_y, rule_y], transform=fig.transFigure, color=NAVY, lw=1.70))
        fig.text(xc, rule_y + 0.010, title, ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=INK)

    _add_pillar_header(ax_a1, ax_a2, row0_rule_y, r"(a) Triangular Propagator & $\mathcal{P}_{\mathrm{sg}}$ Shield")
    _add_pillar_header(ax_b1, ax_b2, row0_rule_y, r"(b) Stiefel Chaos Frame & Separable $\mathsf{jvp}$ Decoupling")
    _add_pillar_header(ax_c1, ax_c2, row1_rule_y, "(c) Quotient Lifting & Hessian Preconditioning")
    _add_pillar_header(ax_d1, ax_d2, row1_rule_y, "(d) Fock-Shell Parseval Isometry & Causal Measure")

    _save_fig(fig, out_stem)


def main() -> None:
    fig_dir = Path("paper/figures")
    generate_positioning_figure(fig_dir / "fig0_positioning")
    generate_mechanism_figure(fig_dir / "fig2_mechanism")


if __name__ == "__main__":
    main()
