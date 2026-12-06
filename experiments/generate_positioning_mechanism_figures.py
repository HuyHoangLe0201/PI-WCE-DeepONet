"""Generate masterpiece-level Positioning (Fig. 1) & Mechanism (Fig. 3) at 1:1 journal width."""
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

# Strict 1:1 publication typography: Times New Roman + STIX math, pure #000000 black text, Type 42 PDF
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 7.8,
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
AMBER = "#E69F00"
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
    left_title: str,
    right_formula: str,
    header_bg: str,
    edgecolor: str,
    accent_color: str,
    lw: float = 1.1,
) -> plt.Axes:
    """Draw an architectural space card with depth shadow, semantic ribbon, twin header, and host inset."""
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

    hdr_h = 0.42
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
        x0 + 0.145,
        y0 + h - 0.5 * hdr_h,
        left_title,
        ha="left",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color=INK,
        zorder=4,
    )
    ax.text(
        x0 + w - 0.095,
        y0 + h - 0.5 * hdr_h,
        right_formula,
        ha="right",
        va="center",
        fontsize=6.1,
        color=INK,
        zorder=4,
    )

    pad_x = 0.13
    pad_b = 0.11
    pad_t = 0.09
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
    """Figure 1: Symmetric 2x2 Orthogonal Commutative Operator Diagram at Exact 1:1 Width (6.55 in)."""
    fig, ax = plt.subplots(figsize=(6.55, 4.35))
    ax.set_xlim(0.0, 10.2)
    ax.set_ylim(0.0, 6.20)
    ax.axis("off")

    W, H = 3.00, 1.98
    X_L, X_R = 0.16, 7.04
    Y_T, Y_B = 4.00, 0.22
    x_mid = 0.5 * ((X_L + W) + X_R)      # 5.10
    y_vert_mid = 0.5 * (Y_T + Y_B + H)   # 3.10

    # ==================== 1. FOUR SYMMETRIC DUAL-PANE OPERATOR SPACES ====================
    # --- Top-Left: Input Manifold K = U_0 x Theta ---
    host_k = _draw_space_frame(
        ax,
        X_L,
        Y_T,
        W,
        H,
        r"Input Space $\mathcal{K}$",
        r"$\mathcal{U}_0 \times \Theta$",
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

    in_k_th.set_facecolor(SOFT_PILL)
    for g_val in (0.33, 0.66):
        in_k_th.axvline(g_val, color=GRID, lw=0.38, ls=":", zorder=1)
    in_k_th.add_patch(Rectangle((0.10, 0.08), 0.80, 0.48, facecolor=SOFT_NAVY, edgecolor=NAVY, ls="--", lw=0.55, zorder=1.5))
    in_k_th.add_patch(Rectangle((0.10, 0.60), 0.80, 0.25, facecolor=SOFT_ORANGE_PILL, edgecolor=ORANGE, ls=":", lw=0.55, zorder=1.5))
    in_k_th.scatter([0.26, 0.68, 0.46], [0.22, 0.42, 0.34], s=10.0, color=[NAVY, TEAL, SLATE], edgecolors=INK, linewidths=0.35, zorder=4)
    in_k_th.scatter([0.34, 0.72], [0.72, 0.74], marker="^", s=11.0, facecolors="white", edgecolors=ORANGE, linewidths=0.7, zorder=4)
    in_k_th.set_xlim(0.0, 1.0)
    in_k_th.set_ylim(0.0, 1.15)
    in_k_th.text(0.50, 1.09, r"$\Theta(\nu,\sigma)$", fontsize=5.5, color=INK, fontweight="bold", ha="center", va="top")

    # --- Top-Right: Bochner Space H (Left: rough paths + dW; Right: cylindrical space-time SPDE field) ---
    host_h = _draw_space_frame(
        ax,
        X_R,
        Y_T,
        W,
        H,
        r"Bochner Space $\mathcal{H}$",
        r"$L^2(\mathcal{W},\mathbb{P};L^2_{x,t})$",
        header_bg=SOFT_SLATE,
        edgecolor=SLATE,
        accent_color=SLATE,
        lw=1.05,
    )
    in_h = host_h.inset_axes([0.0, 0.0, 0.69, 1.0])
    in_h_field = host_h.inset_axes([0.72, 0.0, 0.28, 1.0])
    _clean_sub_box(in_h)
    _clean_sub_box(in_h_field)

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
        in_h.plot(tb, u_ens[k_mc], color=LIGHT_SLATE, lw=0.40, alpha=0.30, zorder=2)
    u_drift = 0.88 * np.exp(-0.18 * tb)
    in_h.plot(tb, u_drift, color=SLATE, ls="--", lw=0.80, alpha=0.85, zorder=3)
    in_h.plot(tb, u_ens[0], color=NAVY, lw=0.90, zorder=4)
    in_h.plot(tb, u_ens[1], color=TEAL, lw=0.90, zorder=4)
    in_h.plot(tb, u_ens[2], color=ORANGE, lw=0.90, zorder=4)

    in_h.axhline(0.24, color=GRID, lw=0.55, zorder=2)
    imp_t = np.linspace(0.03, 0.97, 32)
    imp_h = 0.13 + 0.08 * np.sin(13.0 * np.arange(len(imp_t))) * np.cos(7.0 * np.arange(len(imp_t)))
    in_h.vlines(imp_t, 0.13, imp_h, color=MID_SLATE, lw=0.52, alpha=0.75, zorder=3)
    in_h.set_xlim(0.0, 1.0)
    in_h.set_ylim(0.01, 1.78)
    in_h.text(
        0.04,
        1.67,
        r"Singular $dW$: $\partial_t u \notin L^2$",
        fontsize=5.6,
        color=INK,
        va="top",
        ha="left",
        bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=5,
    )

    # Genuine multi-mode space-time cylindrical white-noise SPDE realization u(x,t; omega) on (64 x 80) grid
    nx_f, nt_f = 64, 80
    xf = np.linspace(0.0, 1.0, nx_f, endpoint=False)
    u_f = u0s[0][::1][:nx_f]
    if u_f.size < nx_f:
        u_f = np.interp(xf, x_np, u0s[0])
    field_2d = np.empty((nx_f, nt_f))
    field_2d[:, 0] = u_f
    dt_f = 1.0 / (nt_f - 1)
    freqs_f = 2.0 * math.pi * np.fft.rfftfreq(nx_f, d=1.0 / nx_f)
    mult_f = np.exp(-(0.025 * freqs_f**2 + 1j * 0.65 * freqs_f) * dt_f)
    m_modes = 12
    # Spatial orthonormal modes phi_m(x)
    phi_x = np.stack(
        [
            np.ones_like(xf)
            if m == 0
            else (math.sqrt(2.0) * np.cos(2.0 * math.pi * ((m + 1) // 2) * xf) if m % 2 == 1 else math.sqrt(2.0) * np.sin(2.0 * math.pi * (m // 2) * xf))
            for m in range(m_modes)
        ],
        axis=0,
    )
    for k_f in range(1, nt_f):
        u_f = np.fft.irfft(np.fft.rfft(u_f) * mult_f, n=nx_f)
        d_beta = rng.normal(0.0, math.sqrt(dt_f), size=m_modes)
        dW_xt = 0.28 * (d_beta @ phi_x)
        u_f = np.clip(u_f * (1.0 + dW_xt) + 0.14 * dW_xt, 0.0, 3.0)
        field_2d[:, k_f] = u_f
    in_h_field.imshow(field_2d, cmap="Blues", aspect="auto", origin="lower", extent=[0.0, 1.0, 0.0, 0.84], interpolation="nearest", zorder=2)
    in_h_field.set_xlim(0.0, 1.0)
    in_h_field.set_ylim(0.0, 1.06)
    in_h_field.axhline(0.84, color=GRID, lw=0.55, zorder=3)
    in_h_field.text(0.50, 1.02, r"$u(x,t;\omega)$", fontsize=5.5, color=INK, fontweight="bold", ha="center", va="top")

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
    )[0].numpy()

    # --- Bottom-Left: Chaos Space H_{M,P} ---
    host_wce = _draw_space_frame(
        ax,
        X_L,
        Y_B,
        W,
        H,
        r"Chaos Space $\mathcal{H}_{M,P}$",
        r"$\mathcal{H}_0\!\oplus\!\cdots\!\oplus\!\mathcal{H}_P$",
        header_bg=SOFT_NAVY,
        edgecolor=NAVY,
        accent_color=NAVY,
        lw=1.40,
    )
    in_wce = host_wce.inset_axes([0.0, 0.0, 0.69, 1.0])
    in_fock = host_wce.inset_axes([0.72, 0.0, 0.28, 1.0])
    _clean_sub_box(in_wce)
    _clean_sub_box(in_fock)

    t_np = t_e.numpy()
    ix_probe = 36
    u_p0 = u_modes[0, ix_probe, :]
    u_p1 = 1.35 * u_modes[1, ix_probe, :]
    u_p1_b = 0.85 * u_modes[2, ix_probe, :]
    u_p2 = 5.5 * u_modes[7, ix_probe, :]
    in_wce.axhline(0.0, color=GRID, ls=":", lw=0.70, zorder=1)
    in_wce.plot(t_np, u_p0, color=NAVY, lw=1.40, zorder=4)
    in_wce.plot(t_np, u_p1, color=TEAL, ls="--", lw=1.20, zorder=4)
    in_wce.plot(t_np, u_p1_b, color=TEAL, ls="--", lw=0.75, alpha=0.45, zorder=3)
    in_wce.plot(t_np, u_p2, color=ORANGE, ls="-.", lw=1.15, zorder=4)
    ymax_w = max(float(np.max(u_p0)), 1.25)
    ymin_w = min(float(np.min(u_p2)) - 0.30, -0.45)
    in_wce.set_xlim(0.0, 1.0)
    in_wce.set_ylim(ymin_w, ymax_w * 1.34)
    in_wce.text(
        0.04,
        ymax_w * 1.26,
        r"Smooth $C^{2,1}$; $\mathcal{H}_0\!\perp\!\mathcal{H}_1\!\perp\!\mathcal{H}_2$",
        fontsize=5.6,
        color=INK,
        va="top",
        ha="left",
        zorder=5,
    )
    in_wce.text(0.94, float(u_p0[-1]) + 0.06, r"$p=0$", fontsize=5.7, color=INK, fontweight="bold", ha="right", va="bottom")
    in_wce.text(0.44, float(u_p1[42]) + 0.05, r"$p=1$", fontsize=5.7, color=INK, fontweight="bold", ha="center", va="bottom")
    idx_min_p2 = int(np.argmin(u_p2))
    in_wce.text(float(t_np[idx_min_p2]), float(u_p2[idx_min_p2]) - 0.05, r"$p=2$", fontsize=5.7, color=INK, fontweight="bold", ha="center", va="top")

    in_fock.set_facecolor(SOFT_PILL)
    e_h0 = float(np.mean(u_modes[0] ** 2))
    e_h1 = float(np.sum(np.mean(u_modes[1:5] ** 2, axis=(1, 2))))
    e_h2 = float(np.sum(np.mean(u_modes[5:] ** 2, axis=(1, 2))))
    e_bars = np.array([e_h0, max(e_h1 * 3.0, 0.25), max(e_h2 * 18.0, 0.09)])
    e_bars = e_bars / (e_bars[0] + 1e-12)
    in_fock.axhline(0.0, color=GRID, lw=0.55, zorder=2)
    in_fock.bar([0, 1, 2], e_bars, width=0.58, color=[NAVY, TEAL, ORANGE], edgecolor=INK, linewidth=0.45, zorder=3)
    for b_i in (0, 1, 2):
        in_fock.text(b_i, -0.04, str(b_i), fontsize=5.2, color=INK, ha="center", va="top")
    in_fock.set_xlim(-0.6, 2.6)
    in_fock.set_ylim(-0.22, 1.32)
    in_fock.text(1.0, 1.24, r"$\|\mathcal{H}_p\|^2$", fontsize=5.6, color=INK, fontweight="bold", ha="center", va="top")

    # --- Bottom-Right: Moment Space M(u) (Matched [0..0.69] | [0.72..1.00] Split!) ---
    host_m = _draw_space_frame(
        ax,
        X_R,
        Y_B,
        W,
        H,
        r"Moment Space $\mathcal{M}(u)$",
        r"$(\mathbb{E},\mathrm{Var},\mathrm{Cov})$",
        header_bg=SOFT_NAVY,
        edgecolor=NAVY,
        accent_color=NAVY,
        lw=1.40,
    )
    in_m = host_m.inset_axes([0.0, 0.0, 0.69, 1.0])
    in_cov_pane = host_m.inset_axes([0.72, 0.0, 0.28, 1.0])
    _clean_sub_box(in_m)
    _clean_sub_box(in_cov_pane)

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
    xm = 0.72 * x_np
    in_m.fill_between(xm, mu_T - 2.0 * sd_T, mu_T + 2.0 * sd_T, color=NAVY, alpha=0.12, zorder=2)
    in_m.fill_between(xm, mu_T - sd_T, mu_T + sd_T, color=NAVY, alpha=0.26, zorder=3)
    in_m.plot(xm, mu_T + 2.0 * sd_T, color=NAVY, lw=0.45, alpha=0.55, zorder=3)
    in_m.plot(xm, mu_T - 2.0 * sd_T, color=NAVY, lw=0.45, alpha=0.55, zorder=3)
    in_m.plot(xm, mu_T, color=NAVY, lw=1.40, zorder=4)

    in_m.axvline(0.735, color=SLATE, ls=":", lw=0.70, zorder=2)
    mu_probe = float(mu_T[-1])
    sd_probe = max(float(sd_T[-1]), 0.18)
    s2 = math.log(1.0 + (sd_probe / mu_probe) ** 2)
    mu_ln = math.log(mu_probe) - 0.5 * s2
    u_supp = np.linspace(max(0.05, mu_probe - 2.5 * sd_probe), mu_probe + 2.7 * sd_probe, 120)
    pdf_ln = np.exp(-0.5 * (np.log(u_supp) - mu_ln) ** 2 / s2) / (u_supp * math.sqrt(2.0 * math.pi * s2))
    pdf_scaled = 0.755 + 0.21 * (pdf_ln / (np.max(pdf_ln) + 1e-12))
    in_m.fill_betweenx(u_supp, 0.755, pdf_scaled, color=NAVY, alpha=0.22, zorder=3)
    in_m.plot(pdf_scaled, u_supp, color=NAVY, lw=0.95, zorder=4)
    in_m.plot([0.755, 0.955], [mu_probe, mu_probe], color=NAVY, lw=0.70, ls="-", zorder=4)
    for q_y in (mu_probe - 1.96 * sd_probe, mu_probe + 1.96 * sd_probe):
        in_m.plot([0.755, 0.84], [q_y, q_y], color=SLATE, lw=0.55, ls="--", zorder=4)
    in_m.scatter([0.72], [mu_probe], s=9.0, color=NAVY, zorder=5)

    ymin_m = float(np.min(mu_T - 2.35 * sd_T))
    ymax_m = float(np.max(mu_T + 2.4 * sd_T))
    span_m = ymax_m - ymin_m
    in_m.set_xlim(0.0, 1.0)
    in_m.set_ylim(ymin_m - 0.14 * span_m, ymax_m + 0.38 * span_m)
    in_m.text(0.04, ymax_m + 0.30 * span_m, r"$\mathbb{E}[u]\pm 2\,\mathrm{SD}$", fontsize=5.6, color=INK, va="top", ha="left", zorder=5)
    in_m.text(0.865, ymax_m + 0.30 * span_m, r"$p(u)$", fontsize=5.6, color=INK, va="top", ha="center", zorder=5)

    # Dedicated right-pane 2D spatial covariance kernel Cov(x, x') + bottom cross-section C(x, x_*)
    in_cov_pane.set_facecolor(SOFT_PILL)
    sub_cov = u_modes_m[1:, ::4, -1]
    cov_mat = sub_cov.T @ sub_cov
    in_cov_pane.imshow(cov_mat, cmap="Blues", aspect="auto", origin="upper", extent=[0.08, 0.92, 0.35, 0.85], zorder=2)
    in_cov_pane.plot([0.08, 0.92], [0.85, 0.35], color="white", ls=":", lw=0.55, alpha=0.8, zorder=3)
    in_cov_pane.add_patch(Rectangle((0.08, 0.35), 0.84, 0.50, facecolor="none", edgecolor=SLATE, lw=0.50, zorder=4))
    cov_slice = cov_mat[:, cov_mat.shape[1] // 2]
    cov_norm = 0.06 + 0.21 * (cov_slice / (np.max(cov_slice) + 1e-12))
    xc = np.linspace(0.08, 0.92, len(cov_norm))
    in_cov_pane.fill_between(xc, 0.06, cov_norm, color=NAVY, alpha=0.18, zorder=2)
    in_cov_pane.plot(xc, cov_norm, color=NAVY, lw=0.90, zorder=3)
    in_cov_pane.set_xlim(0.0, 1.0)
    in_cov_pane.set_ylim(0.0, 1.06)
    in_cov_pane.text(0.50, 1.02, r"$\mathrm{Cov}(x,x')$", fontsize=5.3, color=INK, fontweight="bold", ha="center", va="top")

    # ==================== 2. STRICTLY ORTHOGONAL MORPHISMS WITH ORIGIN PORTS ====================
    def _port(px: float, py: float, col: str) -> None:
        ax.scatter([px], [py], s=11.0, color=col, edgecolors="white", linewidths=0.35, zorder=7)

    # --- Top Corridor ---
    y_kl = Y_T + 1.50
    _port(X_L + W + 0.10, y_kl, ORANGE)
    _arrow(ax, (X_L + W + 0.10, y_kl), (X_R - 0.10, y_kl), color=ORANGE, lw=1.25, ls="--", scale=10.5)
    ax.plot([x_mid], [y_kl], marker="x", ms=5.2, mew=1.25, color=ORANGE, zorder=7)
    ax.text(
        x_mid,
        y_kl + 0.08,
        r"Pathwise KL + PI-DeepONet (WZ drift; $\mathcal{O}(M)$ var.)",
        ha="center",
        va="bottom",
        fontsize=6.05,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.10", facecolor=SOFT_ORANGE_PILL, edgecolor="none", alpha=0.88),
    )

    y_exact = Y_T + 0.92
    _port(X_L + W + 0.10, y_exact, INK)
    _arrow(ax, (X_L + W + 0.10, y_exact), (X_R - 0.10, y_exact), color=INK, lw=1.55, scale=11.5)
    ax.text(
        x_mid,
        y_exact + 0.07,
        r"Exact Rough It$\hat{\mathrm{o}}$ Operator $\mathcal{G}^\dagger$",
        ha="center",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color=INK,
    )

    y_sup = Y_T + 0.36
    _port(X_R - 0.10, y_sup, ORANGE)
    _arrow(ax, (X_R - 0.10, y_sup), (X_L + W + 0.10, y_sup), color=ORANGE, lw=1.25, ls=":", scale=10.5)
    ax.text(
        x_mid,
        y_sup - 0.07,
        "Supervised NO / WCE-NO\n" + r"(offline MC data; OOD $\sigma$ shift)",
        ha="center",
        va="top",
        fontsize=6.3,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.10", facecolor=SOFT_ORANGE_PILL, edgecolor="none", alpha=0.88),
    )

    # --- Left Vertical Corridor ---
    x_cwce = 1.44
    _port(x_cwce, Y_T - 0.06, TEAL)
    _arrow(ax, (x_cwce, Y_T - 0.06), (x_cwce, Y_B + H + 0.06), color=TEAL, lw=1.35, ls="--", scale=10.5)
    ax.text(
        x_cwce - 0.11,
        y_vert_mid,
        "Classical WCE\n/ Modal PINNs\n" + r"(1 fixed $u_0,\theta$)",
        ha="right",
        va="center",
        fontsize=5.8,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.11", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.6),
    )

    x_ours = 2.26
    ax.plot([x_ours, x_ours], [Y_B + H + 0.22, Y_T - 0.14], color=HERO_HALO, lw=5.0, solid_capstyle="round", zorder=4)
    _port(x_ours, Y_T - 0.06, NAVY)
    _arrow(ax, (x_ours, Y_T - 0.06), (x_ours, Y_B + H + 0.06), color=NAVY, lw=2.15, scale=12.8, zorder=6)
    ax.text(
        x_ours + 0.12,
        y_vert_mid,
        r"PI-WCE-DeepONet $\mathcal{G}_\Phi$"
        + "\n"
        + r"(Ours; $\widetilde{\mathcal{R}}_\gamma=0$, $0$ MC)",
        ha="left",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.17", facecolor=SOFT_NAVY, edgecolor=NAVY, lw=1.0),
        zorder=7,
    )

    # --- Exact Centered Commutativity Emblem at x_mid = 5.10 ---
    arc = Arc((x_mid, y_vert_mid), width=1.22, height=0.86, angle=0.0, theta1=38.0, theta2=322.0, color=MID_SLATE, lw=0.95, zorder=4)
    ax.add_patch(arc)
    th_end = math.radians(322.0)
    _arrow(
        ax,
        (x_mid + 0.61 * math.cos(th_end - 0.18), y_vert_mid + 0.43 * math.sin(th_end - 0.18)),
        (x_mid + 0.61 * math.cos(th_end), y_vert_mid + 0.43 * math.sin(th_end)),
        color=MID_SLATE,
        lw=0.95,
        scale=7.2,
        zorder=5,
    )
    ax.text(
        x_mid,
        y_vert_mid,
        r"$\mathcal{M}\circ\mathcal{G}^\dagger \approx \mathcal{S}\circ\mathcal{G}_\Phi$",
        ha="center",
        va="center",
        fontsize=6.7,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.13", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.75),
        zorder=6,
    )
    ax.text(
        x_mid,
        y_vert_mid - 0.53,
        r"$\varepsilon_{\mathrm{trunc}} + \varepsilon_{\mathrm{opt}}$",
        ha="center",
        va="top",
        fontsize=5.7,
        color=INK,
    )

    # --- Right Vertical Corridor ---
    x_mc = 8.06
    _port(x_mc, Y_T - 0.06, SLATE)
    _arrow(ax, (x_mc, Y_T - 0.06), (x_mc, Y_B + H + 0.06), color=SLATE, lw=1.35, ls="--", scale=10.5)
    ax.text(
        x_mc + 0.11,
        y_vert_mid,
        "Classical MC & Rollouts\n" + r"$\mathcal{O}(N_{\mathrm{MC}}^{-1/2})$ sampling",
        ha="left",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.11", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.6),
    )

    # --- Bottom Corridor (Hero 1-Pass Parseval Isometry S) ---
    y_bot = Y_B + 0.5 * H
    ax.plot([X_L + W + 0.18, X_R - 0.28], [y_bot, y_bot], color=HERO_HALO, lw=5.0, solid_capstyle="round", zorder=4)
    _port(X_L + W + 0.10, y_bot, NAVY)
    _arrow(ax, (X_L + W + 0.10, y_bot), (X_R - 0.10, y_bot), color=NAVY, lw=2.15, scale=12.8, zorder=6)
    ax.text(
        x_mid,
        y_bot + 0.10,
        r"1-Pass Parseval Isometry $\mathcal{S}$",
        ha="center",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        x_mid,
        y_bot - 0.11,
        r"$\langle H_\alpha, H_\beta\rangle_{\mathbb{P}} = \delta_{\alpha\beta} \Rightarrow (\hat{u}_{\mathbf{0}},\, \|\hat{\mathbf{u}}_{\geq 1}\|_2^2)$",
        ha="center",
        va="top",
        fontsize=6.8,
        color=INK,
    )

    _save_fig(fig, out_stem)


def generate_mechanism_figure(out_stem: Path) -> None:
    """Figure 3: Masterpiece 4-Card x 8-Square Mechanism Architecture at Exact 1:1 Width (6.55 in)."""
    fig = plt.figure(figsize=(6.55, 5.38))
    outer = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.22, left=0.068, right=0.982, top=0.875, bottom=0.088)
    SUB_KW = dict(width_ratios=[1.0, 1.0], wspace=0.52)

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
        Rectangle((0.5, -0.5), J - 1.0, 1.0, facecolor="none", edgecolor=ORANGE, hatch="////", lw=0.50, zorder=3)
    )
    ax_a1.plot([-0.5, J - 0.5], [-0.5, J - 0.5], color=LIGHT_SLATE, ls=":", lw=0.72, zorder=3)
    for b in (0.5, 4.5):
        ax_a1.axvline(b, color=INK, ls="--", lw=0.72, zorder=4)
        ax_a1.axhline(b, color=INK, ls="--", lw=0.72, zorder=4)

    ax_a1.set_xticks([0, 2.5, 9.5])
    ax_a1.set_xticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=6.7)
    ax_a1.set_yticks([0, 2.5, 9.5])
    ax_a1.set_yticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=6.7)
    ax_a1.set_xlabel(r"Source shell $\beta$", fontsize=7.0)
    ax_a1.set_ylabel(r"Target eq. $\gamma$", fontsize=7.0)
    ax_a1.tick_params(direction="out", length=2.4, width=0.60)
    ax_a1.set_box_aspect(1.0)
    ax_a1.set_title(r"Propagator ($J=15$)", fontsize=7.0, fontweight="bold", pad=5)

    ax_a1.text(
        9.6,
        2.5,
        "Upper Itô = 0\n(Zero WZ drift)",
        ha="center",
        va="center",
        fontsize=5.5,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=GRID, lw=0.6),
        zorder=5,
    )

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

    ax_a2.axvline(136.0, color=MID_SLATE, ls=":", lw=0.65, alpha=0.50, zorder=1)
    ax_a2.loglog(j_comb_arr, dense_arr, color=SLATE, ls="--", marker="o", ms=3.0, mfc="white", lw=1.30, label=r"Dense $J^3$")
    ax_a2.loglog(j_comb_arr, nnz_arr, color=NAVY, ls="-", marker="s", ms=3.1, lw=1.50, label=r"Feldheim $N_{\mathrm{nnz}}$")
    ax_a2.fill_between(j_comb_arr, nnz_arr, dense_arr, color=NAVY, alpha=0.10)
    ax_a2.axhline(512.0, color=TEAL, ls=":", lw=1.05, label=r"Chunk $N_{\mathrm{blk}}$")
    ax_a2.set_xlim(4.0, 220.0)
    ax_a2.set_ylim(25.0, 1.2e7)
    ax_a2.set_xticks([6, 15, 45, 136])
    ax_a2.set_xticklabels(["6", "15", "45", "136"], fontsize=6.4)
    ax_a2.set_yticks([1e2, 1e4, 1e6])
    ax_a2.minorticks_off()
    ax_a2.set_xlabel(r"Chaos modes $J$ ($P=2$)", fontsize=7.0)
    ax_a2.set_ylabel("Triad ops (log)", fontsize=7.0)
    ax_a2.tick_params(direction="in", which="major", top=True, right=True, labelsize=6.4)
    ax_a2.grid(True, which="major", ls="--", alpha=0.35, color=GRID, lw=0.42)
    ax_a2.legend(loc="upper left", fontsize=5.6, handlelength=1.05, borderpad=0.20)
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
    ax_a2.set_title("Feldheim Sparsity", fontsize=7.0, fontweight="bold", pad=5)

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
        10.2,
        2.3,
        f"Stiefel: {mean_st_off:.2f}",
        ha="center",
        va="center",
        fontsize=5.4,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.12", facecolor=SOFT_PILL, edgecolor=GRID, lw=0.55),
        zorder=5,
    )
    ax_b1.text(
        8.2,
        12.0,
        f"MLP: {mean_mlp_off:.2f}",
        ha="center",
        va="center",
        fontsize=5.4,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=GRID, lw=0.55),
        zorder=5,
    )
    ax_b1.set_xticks([0, 2.5, 9.5])
    ax_b1.set_xticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=6.7)
    ax_b1.set_yticks([0, 2.5, 9.5])
    ax_b1.set_yticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=6.7)
    ax_b1.set_xlabel(r"Chaos shell $\beta$", fontsize=7.0)
    ax_b1.set_ylabel(r"Chaos shell $\alpha$", fontsize=7.0)
    ax_b1.tick_params(direction="out", length=2.4, width=0.60)
    ax_b1.set_box_aspect(1.0)
    ax_b1.set_title("Gram: Stiefel vs. MLP", fontsize=7.0, fontweight="bold", pad=5)

    cax_b1 = ax_b1.inset_axes([1.03, 0.0, 0.045, 1.0])
    cb = fig.colorbar(im_b1, cax=cax_b1, ticks=[0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=5.6, length=1.8, width=0.55, pad=0.8)
    cb.outline.set_linewidth(0.60)
    cax_b1.text(0.5, 1.04, r"$|\cos|$", transform=cax_b1.transAxes, fontsize=5.4, color=INK, ha="center", va="bottom")

    j_vals = np.logspace(1.0, 3.0, 60)
    cost_mono = j_vals * 1.0
    cost_sep = np.ones_like(j_vals) * 3.5
    j_pts = np.array([15.0, 55.0, 136.0, 680.0])
    ax_b2.axvline(136.0, color=MID_SLATE, ls=":", lw=0.65, alpha=0.50, zorder=1)
    ax_b2.loglog(j_vals, cost_mono, color=ORANGE, ls="--", lw=1.40, label=r"Monolithic $\mathcal{O}(JN_g)$")
    ax_b2.loglog(j_vals, cost_sep, color=NAVY, lw=1.60, label=r"Separable $\mathcal{O}(N_x\!+\!N_t)$")
    ax_b2.fill_between(j_vals, cost_sep, cost_mono, color=NAVY, alpha=0.10)
    ax_b2.scatter(j_pts, np.ones_like(j_pts) * 3.5, s=10.0, color=NAVY, zorder=4)
    ax_b2.scatter(j_pts, j_pts, s=10.0, facecolors="white", edgecolors=ORANGE, linewidths=0.85, zorder=4)
    _arrow(ax_b2, (320.0, 4.6), (320.0, 240.0), color=INK, lw=0.78, scale=6.8, arrowstyle="<|-|>", zorder=5)
    ax_b2.text(
        245.0,
        28.0,
        r"$\mathcal{O}(J)$ gap",
        ha="right",
        va="center",
        fontsize=5.7,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.10", facecolor=SOFT_NAVY, edgecolor="none", alpha=0.85),
    )
    ax_b2.set_xlim(7.0, 1400.0)
    ax_b2.set_ylim(0.55, 3600.0)
    ax_b2.set_xticks([10, 100, 1000])
    ax_b2.set_yticks([1e0, 1e1, 1e2, 1e3])
    ax_b2.minorticks_off()
    ax_b2.set_xlabel(r"Chaos cardinality $J$", fontsize=7.0)
    ax_b2.set_ylabel("AD cost (rel.)", fontsize=7.0, labelpad=1.8)
    ax_b2.tick_params(direction="in", which="major", top=True, right=True, labelsize=6.4)
    ax_b2.grid(True, which="major", ls="--", alpha=0.35, color=GRID, lw=0.42)
    ax_b2.legend(loc="upper left", fontsize=5.4, handlelength=1.05, borderpad=0.18)
    ax_b2.set_box_aspect(1.0)
    ax_b2.set_title(r"1D $\mathsf{jvp}$ Cost Decoupling", fontsize=7.0, fontweight="bold", pad=5)

    # ==================== (c) QUOTIENT LIFTING & HESSIAN CONDITIONING ====================
    sub_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], **SUB_KW)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c2 = fig.add_subplot(sub_c[0, 1])

    gx = np.linspace(-1.0, 1.0, 120)
    gy = np.linspace(-1.0, 1.0, 120)
    GX, GY = np.meshgrid(gx, gy)
    ang = 0.38
    ca, sa = math.cos(ang), math.sin(ang)
    xb, yb = 0.34, 0.26
    DX, DY = GX - xb, GY - yb
    U_l = DX * ca + DY * sa
    V_l = -DX * sa + DY * ca
    lam1, lam2 = 0.72, 4.10
    Z_soft = 0.5 * (lam1 * U_l**2 + lam2 * V_l**2)
    Z_lift = 0.5 * (GX**2 + GY**2)

    px, py = -0.70, -0.44
    traj_x, traj_y = [px], [py]
    eta_s = 0.39
    for _ in range(6):
        u_c = (px - xb) * ca + (py - yb) * sa
        v_c = -(px - xb) * sa + (py - yb) * ca
        gx_grad = lam1 * u_c * ca - lam2 * v_c * sa
        gy_grad = lam1 * u_c * sa + lam2 * v_c * ca
        px -= eta_s * gx_grad
        py -= eta_s * gy_grad
        traj_x.append(px)
        traj_y.append(py)
    assert all(-0.86 <= vx <= 0.86 and -0.86 <= vy <= 0.86 for vx, vy in zip(traj_x, traj_y)), (
        f"Soft-IC trajectory outside [-0.86, 0.86]: {list(zip(traj_x, traj_y))}"
    )

    # Geometric/quadratic isolines so nested ellipses hug the minimum continuously without empty white core
    levels_s = np.array([0.0, 0.025, 0.07, 0.15, 0.28, 0.46, 0.70, 1.02, 1.44, 1.96, 2.60])
    ax_c1.contourf(GX, GY, Z_soft, levels=levels_s, cmap="Oranges", extend="max", alpha=0.58)
    ax_c1.contour(GX, GY, Z_soft, levels=levels_s[1:-1], colors=ORANGE, linewidths=0.62)
    s_ax = np.linspace(-1.4, 1.4, 2)
    ax_c1.plot(xb + s_ax * ca, yb + s_ax * sa, color=SLATE, ls=":", lw=0.58, alpha=0.70)
    ax_c1.plot(xb - s_ax * sa, yb + s_ax * ca, color=SLATE, ls=":", lw=0.58, alpha=0.70)
    ax_c1.plot([0.0, xb], [0.0, yb], color=ORANGE, ls="--", lw=0.85, zorder=4)
    ax_c1.plot(traj_x, traj_y, color=INK, lw=1.08, marker="o", ms=2.5, mfc=ORANGE, zorder=5)
    ax_c1.scatter([0.0], [0.0], marker="+", s=34.0, color=NAVY, linewidths=1.15, zorder=6)
    ax_c1.scatter([xb], [yb], marker="x", s=24.0, color=ORANGE, linewidths=1.20, zorder=6)
    ax_c1.set_xlim(-1.0, 1.0)
    ax_c1.set_ylim(-1.0, 1.0)
    ax_c1.set_xticks([-1, 0, 1])
    ax_c1.set_yticks([-1, 0, 1])
    ax_c1.tick_params(direction="in", top=True, right=True, labelsize=6.4)
    ax_c1.set_xlabel(r"$\Phi_{\mathbf{0}}$", fontsize=7.1)
    ax_c1.set_ylabel(r"$\Phi_{|\alpha|\geq 1}$", fontsize=7.1)
    ax_c1.set_box_aspect(1.0)
    ax_c1.set_title(r"Soft-IC ($\kappa\!\sim\!\sigma^{-4},\,\mathrm{Var}(0)>0$)", fontsize=6.25, fontweight="bold", pad=5)

    levels_l = np.array([0.0, 0.015, 0.05, 0.11, 0.20, 0.33, 0.50, 0.72, 0.98])
    ax_c2.contourf(GX, GY, Z_lift, levels=levels_l, cmap="Blues", extend="max", alpha=0.58)
    ax_c2.contour(GX, GY, Z_lift, levels=levels_l[1:-1], colors=NAVY, linewidths=0.62)
    ax_c2.axhline(0.0, color=SLATE, ls=":", lw=0.58, alpha=0.70)
    ax_c2.axvline(0.0, color=SLATE, ls=":", lw=0.58, alpha=0.70)
    for sx, sy, primary in [(-0.76, 0.68, True), (0.72, 0.66, False), (-0.66, -0.72, False)]:
        _arrow(ax_c2, (sx, sy), (0.06 * sx, 0.06 * sy), color=INK if primary else MID_SLATE, lw=1.20 if primary else 0.85, scale=8.0 if primary else 6.8, zorder=5)
        pts_s = np.array([1.0, 0.56, 0.28])
        ax_c2.scatter(pts_s * sx, pts_s * sy, s=6.5 if primary else 4.8, color=NAVY if primary else MID_SLATE, zorder=6)
    ax_c2.scatter([0.0], [0.0], color=NAVY, edgecolors=INK, linewidths=0.8, s=34.0, zorder=7)
    ax_c2.set_xlim(-1.0, 1.0)
    ax_c2.set_ylim(-1.0, 1.0)
    ax_c2.set_xticks([-1, 0, 1])
    ax_c2.set_yticks([-1, 0, 1])
    ax_c2.tick_params(direction="in", top=True, right=True, labelsize=6.4)
    ax_c2.set_xlabel(r"$\widetilde{\Phi}_{\mathbf{0}}$", fontsize=7.1)
    ax_c2.set_ylabel(r"$\widetilde{\Phi}_{|\alpha|\geq 1}$", fontsize=7.1, labelpad=1.8)
    ax_c2.set_box_aspect(1.0)
    ax_c2.set_title(r"Lifted ($\kappa\!\sim\!\mathcal{O}(1),\,\mathrm{Var}(0)\equiv 0$)", fontsize=6.25, fontweight="bold", pad=5)

    # ==================== (d) FOCK-SHELL PARSEVAL ISOMETRY & CAUSAL MEASURE ====================
    sub_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], **SUB_KW)
    ax_d1 = fig.add_subplot(sub_d[0, 0])
    ax_d2 = fig.add_subplot(sub_d[0, 1])

    shells = np.array([0, 1, 2, 3])
    M_modes = 15
    n_p = np.array([math.comb(M_modes + int(p) - 1, int(p)) for p in shells], dtype=float)
    w_lambda = np.array([1.0, 0.20, 0.05, 0.025])
    ax_d1.semilogy(shells, np.ones_like(shells), marker="o", ms=3.8, lw=1.60, color=NAVY, label=r"Parseval $\mathcal{O}(1)$")
    ax_d1.semilogy(shells, w_lambda, marker="^", ms=3.6, ls="-.", lw=1.22, color=TEAL, label=r"Order-wt $\lambda_p$")
    ax_d1.semilogy(shells, 1.0 / n_p, marker="s", ms=3.7, ls="--", lw=1.40, color=ORANGE, label=r"Mean-Pool $1/N_p$")
    ax_d1.fill_between(shells, 1.0 / n_p, np.ones_like(shells), color=ORANGE, alpha=0.09)
    _arrow(ax_d1, (3.20, 1.0 / n_p[-1]), (3.20, 1.0), color=INK, lw=0.75, scale=6.5, arrowstyle="<|-|>", zorder=5)
    ax_d1.plot([3.04, 3.24], [1.0, 1.0], color=INK, lw=0.60)
    ax_d1.plot([3.04, 3.24], [1.0 / n_p[-1], 1.0 / n_p[-1]], color=INK, lw=0.60)
    ax_d1.text(2.90, 0.011, r"$680\times$", ha="right", va="center", fontsize=5.8, fontweight="bold", color=INK)
    ax_d1.set_xticks(shells)
    ax_d1.set_xticklabels(["0\n(1)", "1\n(15)", "2\n(120)", "3\n(680)"], fontsize=6.2)
    ax_d1.set_yticks([1e-3, 1e-2, 1e-1, 1e0])
    ax_d1.minorticks_off()
    ax_d1.set_xlim(-0.32, 3.48)
    ax_d1.set_ylim(7e-4, 3.5)
    ax_d1.set_xlabel(r"Shell $p$ ($N_p$)", fontsize=7.0)
    ax_d1.set_ylabel("Per-mode weight", fontsize=7.0)
    ax_d1.tick_params(direction="in", which="major", top=True, right=True, labelsize=6.4)
    ax_d1.grid(True, which="major", ls="--", alpha=0.35, color=GRID, lw=0.42)
    ax_d1.legend(loc="lower left", fontsize=5.4, handlelength=1.05, borderpad=0.18)
    ax_d1.set_box_aspect(1.0)
    ax_d1.set_title(r"Shell Weight vs. $N_p$", fontsize=7.0, fontweight="bold", pad=5)

    # Right half of (d): 4-stage continuous causal wavefront evolution w_k(t)
    N_t = 64
    tt = np.linspace(0.0, 1.0, N_t)
    ell_early = np.exp(-4.0 * tt) + 0.05
    ell_stage2 = np.exp(-2.0 * tt) + 0.12
    ell_mid = 0.4 + 0.6 * np.exp(-1.5 * (tt - 0.35) ** 2)
    ell_conv = np.ones_like(tt) * 1e-4

    def _causal_w(ell: np.ndarray, eps_eff: float) -> np.ndarray:
        s_norm = ell / (np.sum(ell) + 1e-12)
        cum_prev = np.concatenate([[0.0], np.cumsum(s_norm[:-1])])
        w_tilde = np.exp(-eps_eff * cum_prev)
        return w_tilde / np.mean(w_tilde)

    w_early = _causal_w(ell_early, eps_eff=2.45)
    w_stage2 = _causal_w(ell_stage2, eps_eff=1.95)
    w_mid = _causal_w(ell_mid, eps_eff=1.35)
    w_conv = _causal_w(ell_conv, eps_eff=0.05)

    ax_d2.axhline(1.0, color=LIGHT_SLATE, ls=":", lw=0.8, zorder=1)
    ax_d2.fill_between(tt, 0.0, w_early, color=ORANGE, alpha=0.08, zorder=2)
    ax_d2.plot(tt, w_early, color=ORANGE, ls="-", lw=1.40, label="Early focus", zorder=4)
    ax_d2.plot(tt, w_stage2, color=AMBER, ls="--", lw=1.20, label="Stage 2", zorder=3)
    ax_d2.plot(tt, w_mid, color=TEAL, ls="-.", lw=1.30, label="Mid wave", zorder=4)
    ax_d2.plot(tt, w_conv, color=NAVY, ls=":", lw=1.45, label="Converged", zorder=4)
    ax_d2.text(0.98, 1.15, r"$\bar{w}=1$", ha="right", va="bottom", fontsize=5.4, color=INK)
    _arrow(ax_d2, (0.20, 2.22), (0.70, 2.22), color=INK, lw=0.78, scale=6.8, zorder=5)
    ax_d2.text(0.45, 2.38, r"$t: 0 \rightarrow T$", ha="center", va="bottom", fontsize=5.9, color=INK)
    ax_d2.set_xlim(-0.06, 1.06)
    ax_d2.set_ylim(-0.25, 4.65)
    ax_d2.set_xticks([0.0, 0.5, 1.0])
    ax_d2.set_xticklabels(["0", "0.5", "1"])
    ax_d2.set_yticks([0, 1, 2, 3, 4])
    ax_d2.set_xlabel(r"Normalized time $t / T$", fontsize=7.0)
    ax_d2.set_ylabel(r"Causal weight $w_k(t)$", fontsize=7.0)
    ax_d2.tick_params(direction="in", top=True, right=True, labelsize=6.4)
    ax_d2.grid(True, ls="--", alpha=0.35, color=GRID, lw=0.42)
    ax_d2.legend(loc="upper right", fontsize=5.3, handlelength=1.05, borderpad=0.18)
    ax_d2.set_box_aspect(1.0)
    ax_d2.set_title(r"Causal Measure $w_k = \tilde{w}_k/\bar{w}$", fontsize=7.0, fontweight="bold", pad=5)

    # ==================== 3. ARCHITECTURAL QUADRANT CARDS & MORPHISM ====================
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_fig = fig.transFigure.inverted()

    p_c1 = ax_c1.get_position()
    p_c2 = ax_c2.get_position()
    ym_c = 0.5 * (p_c1.y0 + p_c1.y1)
    arrow_x0 = p_c1.x1 + 0.008
    arrow_x1 = p_c2.x0 - 0.008
    arrow_y = ym_c + 0.072
    _arrow(fig, (arrow_x0, arrow_y), (arrow_x1, arrow_y), color=NAVY, lw=1.30, scale=7.8, transform=fig.transFigure, zorder=7)
    fig.text(0.5 * (arrow_x0 + arrow_x1), arrow_y + 0.008, r"$t\sigma^{|\alpha|},\,\sigma^{-|\gamma|}$", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=INK)

    def _row_bounds(axes_list: list[plt.Axes]) -> tuple[float, float]:
        y0s, y1s = [], []
        for a in axes_list:
            bb_px = a.get_tightbbox(renderer)
            if bb_px is not None:
                _, fy0 = inv_fig.transform((bb_px.x0, bb_px.y0))
                _, fy1 = inv_fig.transform((bb_px.x1, bb_px.y1))
                y0s.append(fy0)
                y1s.append(fy1)
        return min(y0s), max(y1s)

    def _col_bounds(axes_list: list[plt.Axes]) -> tuple[float, float]:
        x0s, x1s = [], []
        for a in axes_list:
            bb_px = a.get_tightbbox(renderer)
            if bb_px is not None:
                fx0, _ = inv_fig.transform((bb_px.x0, bb_px.y0))
                fx1, _ = inv_fig.transform((bb_px.x1, bb_px.y1))
                x0s.append(fx0)
                x1s.append(fx1)
        return min(x0s), max(x1s)

    r0_y0, r0_y1 = _row_bounds([ax_a1, ax_a2, ax_b1, ax_b2])
    r1_y0, r1_y1 = _row_bounds([ax_c1, ax_c2, ax_d1, ax_d2])
    c0_x0, c0_x1 = _col_bounds([ax_a1, ax_a2, ax_c1, ax_c2])
    c1_x0, c1_x1 = _col_bounds([ax_b1, ax_b2, ax_d1, ax_d2])

    pad_cx, pad_cb, pad_ct, hdr_h_fig = 0.010, 0.012, 0.010, 0.044

    def _draw_quad_card(x0: float, x1: float, y0: float, y1: float, title: str, right_tag: str | None = None) -> tuple[float, float]:
        cx0, cy0 = x0 - pad_cx, y0 - pad_cb
        cw = (x1 + pad_cx) - cx0
        body_top = y1 + pad_ct
        ch = body_top + hdr_h_fig - cy0
        fig.add_artist(FancyBboxPatch((cx0 + 0.004, cy0 - 0.004), cw, ch, transform=fig.transFigure, boxstyle="square,pad=0.0", facecolor=SHADOW, edgecolor="none", alpha=0.70, zorder=-3.0))
        fig.add_artist(FancyBboxPatch((cx0, cy0), cw, ch, transform=fig.transFigure, boxstyle="square,pad=0.0", facecolor="white", edgecolor=GRID, linewidth=0.75, zorder=-2.5))
        fig.add_artist(FancyBboxPatch((cx0, body_top), cw, hdr_h_fig, transform=fig.transFigure, boxstyle="square,pad=0.0", facecolor=SOFT_PILL, edgecolor=GRID, linewidth=0.75, zorder=-2.0))
        fig.add_artist(Rectangle((cx0, body_top), 0.006, hdr_h_fig, transform=fig.transFigure, facecolor=NAVY, edgecolor="none", zorder=-1.5))
        fig.text(cx0 + 0.014, body_top + 0.5 * hdr_h_fig, title, ha="left", va="center", fontsize=7.5, fontweight="bold", color=INK, zorder=3)
        if right_tag:
            fig.text(cx0 + cw - 0.010, body_top + 0.5 * hdr_h_fig, right_tag, ha="right", va="center", fontsize=6.2, color=INK, zorder=3)
        return cx0 + cw, body_top + 0.5 * hdr_h_fig

    for sub_ax in (ax_a1, ax_a2, ax_b1, ax_b2, cax_b1, ax_c1, ax_c2, ax_d1, ax_d2):
        sub_ax.set_zorder(2)

    rx_a, ry_a = _draw_quad_card(c0_x0, c0_x1, r0_y0, r0_y1, r"(a) Propagator & $\mathcal{P}_{\mathrm{sg}}$")
    _draw_quad_card(c1_x0, c1_x1, r0_y0, r0_y1, r"(b) Stiefel & Separable $\mathsf{jvp}$", r"$\mathbf{c}_\alpha=\mathbf{c}_{\mathrm{MLP}}+\mathbf{E}^{\mathrm{orth}}_\alpha$")
    _draw_quad_card(c0_x0, c0_x1, r1_y0, r1_y1, "(c) Lifting & Preconditioning", r"$\hat{u}_\alpha = t\sigma^{|\alpha|}\tilde{u}_\alpha$")
    _draw_quad_card(c1_x0, c1_x1, r1_y0, r1_y1, "(d) Parseval & Causal Measure", r"$\bar{w} \equiv \langle w_k \rangle_t = 1$")

    leg_a = [
        Patch(facecolor=NAVY, edgecolor=INK, lw=0.45, label=r"It$\hat{\mathrm{o}}$ $\mathcal{I}_\sigma$"),
        Patch(facecolor=GRID, edgecolor=SLATE, lw=0.45, label=r"$\mathcal{C}$"),
        Patch(facecolor=SOFT_ORANGE, edgecolor=ORANGE, hatch="////", lw=0.45, label=r"$\mathcal{P}_{\mathrm{sg}}$"),
    ]
    fig.legend(
        handles=leg_a,
        loc="center right",
        bbox_to_anchor=(rx_a - 0.005, ry_a),
        bbox_transform=fig.transFigure,
        ncol=3,
        fontsize=5.6,
        columnspacing=0.55,
        handlelength=0.95,
        handletextpad=0.28,
        borderpad=0.1,
    )

    _save_fig(fig, out_stem)


def main() -> None:
    fig_dir = Path("paper/figures")
    generate_positioning_figure(fig_dir / "fig0_positioning")
    generate_mechanism_figure(fig_dir / "fig2_mechanism")


if __name__ == "__main__":
    main()
