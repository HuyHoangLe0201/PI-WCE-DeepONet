"""Generate pixel-symmetric Positioning (Fig. 1) & GridSpec Mechanism (Fig. 3) with automated overlap QA."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.lines import Line2D
import numpy as np
import torch

from src.solvers import sample_periodic_initial_conditions
from src.wce import MultiIndexSet, WickTripleProduct

# Publication typography (Times New Roman + STIX math, pure black #000000, Type 42 PDF)
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 10.2,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.titlecolor": "#000000",
        "axes.edgecolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "legend.frameon": False,
    }
)

NAVY = "#0072B2"
TEAL = "#009E73"
ORANGE = "#D55E00"
SLATE = "#475569"
LIGHT_SLATE = "#94A3B8"
GRID = "#CBD5E1"
INK = "#000000"
SOFT_NAVY = "#EBF3FA"
SOFT_SLATE = "#F1F5F9"
SOFT_ORANGE = "#FFF4ED"


def _assert_clean_layout(fig: plt.Figure, name: str) -> None:
    """Force draw and verify zero pairwise overlaps among visible non-empty text labels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes: list[tuple[str, mpl.transforms.Bbox]] = []
    for txt in fig.findobj(mpl.text.Text):
        content = txt.get_text().strip()
        if not content or not txt.get_visible():
            continue
        bb = txt.get_window_extent(renderer)
        if bb.width <= 1.0 or bb.height <= 1.0:
            continue
        # Shrink slightly (1.5 px) so exact hairline spacing is allowed without false positives
        shrunk = mpl.transforms.Bbox.from_extents(bb.x0 + 1.5, bb.y0 + 1.5, bb.x1 - 1.5, bb.y1 - 1.5)
        if shrunk.width <= 0.0 or shrunk.height <= 0.0:
            continue
        boxes.append((content.replace("\n", " "), shrunk))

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
    print(f"[layout_check] {name}: {len(boxes)} visible text boxes, 0 overlaps")


def _save_fig(fig: plt.Figure, out_stem: Path) -> None:
    _assert_clean_layout(fig, out_stem.name)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {out_stem}.pdf and {out_stem}.png")


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = INK,
    lw: float = 1.5,
    ls: str = "-",
    scale: float = 13.0,
    zorder: int = 6,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=scale,
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _draw_space_frame(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    title: str,
    header_bg: str,
    edgecolor: str,
    lw: float = 1.15,
) -> plt.Axes:
    """Draw a uniform architectural frame with header strip and clean inner plot Axes."""
    # Outer card frame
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

    # Top header band (height 0.42)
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
    ax.text(
        x0 + 0.5 * w,
        y0 + h - 0.5 * hdr_h,
        title,
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=INK,
        zorder=4,
    )

    # Embedded visualization inset strictly inside lower (h - hdr_h) region
    pad_x = 0.16
    pad_b = 0.14
    pad_t = 0.12
    inset = ax.inset_axes(
        [x0 + pad_x, y0 + pad_b, w - 2 * pad_x, h - hdr_h - pad_b - pad_t],
        transform=ax.transData,
        zorder=5,
    )
    inset.set_xticks([])
    inset.set_yticks([])
    for sp in inset.spines.values():
        sp.set_color(GRID)
        sp.set_linewidth(0.75)
    inset.set_facecolor("white")
    return inset


def generate_positioning_figure(out_stem: Path) -> None:
    """Figure 1: Strict Symmetric 2x2 Orthogonal Commutative Operator Diagram."""
    fig, ax = plt.subplots(figsize=(10.2, 5.65))
    ax.set_xlim(0.0, 10.2)
    ax.set_ylim(0.0, 5.65)
    ax.axis("off")

    # Exact symmetric grid geometry (3.80-wide center corridor for ample clearance)
    W, H = 2.95, 1.78
    X_L, X_R = 0.25, 7.00
    Y_T, Y_B = 3.60, 0.28

    # ==================== 1. FOUR SYMMETRIC SPACE FRAMES ====================
    # Top-Left: Input Manifold K
    in_k = _draw_space_frame(
        ax,
        X_L,
        Y_T,
        W,
        H,
        r"Input Space $\mathcal{K} = \mathcal{U}_0 \times \Theta$",
        header_bg=SOFT_SLATE,
        edgecolor=SLATE,
        lw=1.15,
    )
    xg = torch.linspace(0.0, 1.0, 65)
    u0s = sample_periodic_initial_conditions(3, xg, generator=torch.Generator().manual_seed(2026)).numpy()
    x_np = xg.numpy()
    for arr_u, col, ls_u in zip(u0s, (NAVY, TEAL, SLATE), ("-", "--", ":")):
        in_k.plot(x_np, arr_u, color=col, ls=ls_u, lw=1.35)
    in_k.set_xlim(0.0, 1.0)
    in_k.set_ylim(-0.15, 2.65)
    in_k.text(
        0.04,
        2.50,
        r"$u_0^{(b)} \in C_{\mathrm{per}}^2,\ \theta \in \Theta$",
        fontsize=8.2,
        color=INK,
        va="top",
        ha="left",
    )

    # Top-Right: Bochner Solution Space H
    in_h = _draw_space_frame(
        ax,
        X_R,
        Y_T,
        W,
        H,
        r"Bochner Space $\mathcal{H} = L^2(\mathcal{W}, \mathbb{P}; L^2_{x,t})$",
        header_bg=SOFT_SLATE,
        edgecolor=SLATE,
        lw=1.15,
    )
    rng = np.random.default_rng(7)
    tb = np.linspace(0.0, 1.0, 129)
    for idx_b, col in enumerate((SLATE, LIGHT_SLATE, ORANGE)):
        wb = np.concatenate([[0.0], np.cumsum(rng.normal(0.0, math.sqrt(1.0 / 128.0), size=128))])
        in_h.plot(tb, 0.85 - 0.15 * tb + 0.30 * wb + 0.08 * (idx_b - 1), color=col, lw=1.05, alpha=0.9)
    in_h.set_xlim(0.0, 1.0)
    in_h.set_ylim(-0.05, 1.65)
    in_h.text(
        0.04,
        1.52,
        r"Singular $dW$: $\partial_t u$ undefined",
        fontsize=8.2,
        color=INK,
        va="top",
        ha="left",
        bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.88),
    )

    # Bottom-Left: Truncated Deterministic Chaos Space H_{M,P}
    in_wce = _draw_space_frame(
        ax,
        X_L,
        Y_B,
        W,
        H,
        r"Chaos Space $\mathcal{H}_{M,P} = \mathcal{H}_0 \oplus \cdots \oplus \mathcal{H}_P$",
        header_bg=SOFT_NAVY,
        edgecolor=NAVY,
        lw=1.55,
    )
    in_wce.plot(tb, 0.80 - 0.10 * tb + 0.05 * np.sin(math.pi * tb), color=NAVY, lw=1.6)
    in_wce.plot(tb, 0.36 * np.sin(0.9 * math.pi * tb), color=TEAL, ls="--", lw=1.4)
    in_wce.plot(tb, 0.15 * (1.0 - np.cos(math.pi * tb)), color=ORANGE, ls="-.", lw=1.35)
    in_wce.set_xlim(0.0, 1.0)
    in_wce.set_ylim(-0.10, 1.32)
    in_wce.text(0.04, 1.22, r"Smooth modes $\{u_\alpha(x,t)\}_{\alpha\in\mathcal{J}_{M,P}}$", fontsize=8.1, color=INK, va="top", ha="left")
    in_wce.text(0.96, 0.87, r"$p=0$", fontsize=7.8, color=NAVY, fontweight="bold", ha="right", va="bottom")
    in_wce.text(0.48, 0.41, r"$p=1$", fontsize=7.8, color=TEAL, fontweight="bold", ha="center", va="bottom")
    in_wce.text(0.65, -0.07, r"$p=2$", fontsize=7.8, color=ORANGE, fontweight="bold", ha="center", va="bottom")

    # Bottom-Right: Moment & Law Space M(u)
    in_m = _draw_space_frame(
        ax,
        X_R,
        Y_B,
        W,
        H,
        r"Moment Space $\mathcal{M}(u) = (\mathbb{E}[u], \mathrm{Var}, \mathrm{Cov})$",
        header_bg=SOFT_NAVY,
        edgecolor=NAVY,
        lw=1.55,
    )
    xm = np.linspace(0.0, 1.0, 60)
    mu_m = 0.72 + 0.24 * np.sin(2.0 * math.pi * xm)
    sd_m = 0.11 + 0.08 * np.sin(math.pi * xm) ** 2
    in_m.fill_between(xm, mu_m - 2.0 * sd_m, mu_m + 2.0 * sd_m, color=NAVY, alpha=0.16)
    in_m.fill_between(xm, mu_m - sd_m, mu_m + sd_m, color=NAVY, alpha=0.30)
    in_m.plot(xm, mu_m, color=NAVY, lw=1.65)
    in_m.set_xlim(0.0, 1.0)
    in_m.set_ylim(0.10, 1.38)
    in_m.text(0.04, 1.28, r"Single-pass $\mathbb{E}[u]\pm 2\,\mathrm{SD}$ & $\mathrm{Cov}$", fontsize=8.2, color=INK, va="top", ha="left")

    # ==================== 2. STRICTLY ORTHOGONAL MORPHISMS ====================
    x_mid = 0.5 * ((X_L + W) + X_R)  # 5.10

    # --- Top Corridor (3 horizontal 0-deg morphisms between K and H) ---
    # Upper: Pathwise KL + PI-DeepONet
    _arrow(ax, (X_L + W + 0.10, Y_T + 1.36), (X_R - 0.10, Y_T + 1.36), color=ORANGE, lw=1.4, ls="--")
    ax.text(
        x_mid,
        Y_T + 1.43,
        r"Pathwise KL + PI-DeepONet (WZ drift; $\mathcal{O}(M)$ var.)",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color=ORANGE,
    )

    # Center: Exact Rough Ito Operator G^dagger
    _arrow(ax, (X_L + W + 0.10, Y_T + 0.84), (X_R - 0.10, Y_T + 0.84), color=INK, lw=1.7)
    ax.text(
        x_mid,
        Y_T + 0.91,
        r"Exact Rough It$\hat{\mathrm{o}}$ Operator $\mathcal{G}^\dagger$",
        ha="center",
        va="bottom",
        fontsize=9.4,
        fontweight="bold",
        color=INK,
    )

    # Lower: Supervised NO / WCE-NO (from H back/labels to operator, 2 crisp lines centered in 3.80 corridor)
    _arrow(ax, (X_R - 0.10, Y_T + 0.34), (X_L + W + 0.10, Y_T + 0.34), color=ORANGE, lw=1.35, ls=":")
    ax.text(
        x_mid,
        Y_T + 0.27,
        "Supervised NO / WCE-NO\n" + r"(offline MC data; OOD $\sigma$ shift)",
        ha="center",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color=ORANGE,
    )

    # --- Left Vertical Corridor (K -> H_{M,P}) ---
    # 1) Classical WCE / Modal PINNs (arrow at x = 1.68, label cleanly to LEFT)
    x_cwce = X_L + 1.38
    _arrow(ax, (x_cwce, Y_T - 0.06), (x_cwce, Y_B + H + 0.06), color=TEAL, lw=1.55, ls="--")
    ax.text(
        x_cwce - 0.14,
        0.5 * (Y_T + Y_B + H),
        "Classical WCE\n/ Modal PINNs\n" + r"(1 fixed $u_0, \theta$)",
        ha="right",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=TEAL,
    )

    # 2) HERO MORPHISM: PI-WCE-DeepONet G_Phi (x = 2.95, highlighted badge in [3.10, 5.15])
    x_ours = X_L + W - 0.35
    _arrow(ax, (x_ours, Y_T - 0.06), (x_ours, Y_B + H + 0.06), color=NAVY, lw=2.6, scale=15.0)
    ax.text(
        x_ours + 0.14,
        0.5 * (Y_T + Y_B + H),
        r"PI-WCE-DeepONet $\mathcal{G}_\Phi$ (Ours)"
        + "\n"
        + r"Full $\mathcal{K}$ via $\widetilde{\mathcal{R}}_\gamma = 0$ ($0$ MC)",
        ha="left",
        va="center",
        fontsize=8.9,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=SOFT_NAVY, edgecolor=NAVY, lw=1.1),
        zorder=7,
    )

    # --- Right Vertical Corridor (H -> M(u) via MC, label cleanly to RIGHT) ---
    x_mc = X_R + 0.55
    _arrow(ax, (x_mc, Y_T - 0.06), (x_mc, Y_B + H + 0.06), color=SLATE, lw=1.5, ls="--")
    ax.text(
        x_mc + 0.14,
        0.5 * (Y_T + Y_B + H),
        "Classical MC & Rollouts\n" + r"$\mathcal{O}(N_{\mathrm{MC}}^{-1/2})$ sampling",
        ha="left",
        va="center",
        fontsize=8.4,
        color=SLATE,
        fontweight="bold",
    )

    # --- Center Commutativity Law (open corridor [5.40, 7.20]) ---
    ax.text(
        6.35,
        0.5 * (Y_T + Y_B + H),
        r"$\mathcal{M}\circ\mathcal{G}^\dagger \approx \mathcal{S}\circ\mathcal{G}_\Phi$",
        ha="center",
        va="center",
        fontsize=9.4,
        color=SLATE,
        bbox=dict(boxstyle="round,pad=0.16", facecolor=SOFT_SLATE, edgecolor=GRID, lw=0.8),
    )

    # --- Bottom Corridor (H_{M,P} -> M(u) via 1-Pass Parseval Isometry) ---
    y_bot = Y_B + 0.5 * H
    _arrow(ax, (X_L + W + 0.10, y_bot), (X_R - 0.10, y_bot), color=NAVY, lw=2.6, scale=15.0)
    ax.text(
        x_mid,
        y_bot + 0.10,
        r"1-Pass Parseval Isometry $\mathcal{S}$",
        ha="center",
        va="bottom",
        fontsize=9.6,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        x_mid,
        y_bot - 0.12,
        r"$\langle H_\alpha, H_\beta\rangle_{\mathbb{P}} = \delta_{\alpha\beta} \Rightarrow (\hat{u}_{\mathbf{0}},\, \|\hat{\mathbf{u}}_{\geq 1}\|_2^2)$",
        ha="center",
        va="top",
        fontsize=8.7,
        color=INK,
    )

    _save_fig(fig, out_stem)


def generate_mechanism_figure(out_stem: Path) -> None:
    """Figure 3: Four Framed Scientific GridSpec Panels of Mathematical & Optimization Geometry."""
    fig = plt.figure(figsize=(10.5, 7.85))
    outer = GridSpec(2, 2, figure=fig, hspace=0.56, wspace=0.28, left=0.06, right=0.98, top=0.90, bottom=0.07)

    # ==================== (a) TRIANGULAR PROPAGATOR & P_sg CLOSURE (J = 15) ====================
    ax_a = fig.add_subplot(outer[0, 0])
    idx4 = MultiIndexSet(4, 2)
    wtp4 = WickTripleProduct(idx4)
    J = idx4.num_indices  # 15

    # Build discrete categorical 15x15 image:
    # 0=empty (white), 1=Feldheim triad (slate), 2=Ito raising (navy), 3=P_sg shield strip (orange tint)
    grid_cat = np.zeros((J, J), dtype=int)
    triad_pairs = set(zip(wtp4.idx_b.tolist(), wtp4.idx_c.tolist())) | set(zip(wtp4.idx_a.tolist(), wtp4.idx_c.tolist()))
    for col, row in triad_pairs:
        grid_cat[row, col] = 1
    for col in range(1, J):
        if grid_cat[0, col] == 1 or col >= 1:
            grid_cat[0, col] = 3 if grid_cat[0, col] == 1 else grid_cat[0, col]
    for col, row in zip(idx4.coupling_source.tolist(), idx4.coupling_target.tolist()):
        grid_cat[row, col] = 2

    cmap_a = mpl.colors.ListedColormap(["#FFFFFF", "#CBD5E1", NAVY, "#FED7AA"])
    ax_a.imshow(grid_cat, cmap=cmap_a, vmin=0, vmax=3, aspect="equal", origin="upper", interpolation="none")

    # Clean cell grid & shell partition lines
    ax_a.plot([-0.5, J - 0.5], [-0.5, J - 0.5], color=LIGHT_SLATE, ls=":", lw=0.9)
    for b in (0.5, 4.5):
        ax_a.axvline(b, color=INK, ls="--", lw=0.9)
        ax_a.axhline(b, color=INK, ls="--", lw=0.9)

    ax_a.set_xticks([0, 2.5, 9.5])
    ax_a.set_xticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=9.8)
    ax_a.set_yticks([0, 2.5, 9.5])
    ax_a.set_yticklabels([r"$\mathcal{H}_0$", r"$\mathcal{H}_1$", r"$\mathcal{H}_2$"], fontsize=9.8)
    ax_a.set_xlabel(r"Source shell $\beta$", fontsize=10.2)
    ax_a.set_ylabel(r"Target equation $\gamma$", fontsize=10.2)
    ax_a.tick_params(direction="out", length=3.2, width=0.8)
    ax_a.set_title(r"(a) Triangular Propagator & $\mathcal{P}_{\mathrm{sg}}$ Shield ($J=15$)", fontsize=11.0, fontweight="bold", pad=26)

    leg_a = [
        Patch(facecolor=NAVY, edgecolor=INK, lw=0.5, label=r"It$\hat{\mathrm{o}}$ $\mathcal{I}_\sigma$"),
        Patch(facecolor="#CBD5E1", edgecolor=SLATE, lw=0.5, label=r"Feldheim $\mathcal{C}$"),
        Patch(facecolor="#FED7AA", edgecolor=ORANGE, lw=0.5, label=r"$\mathcal{P}_{\mathrm{sg}}$ detached"),
    ]
    ax_a.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.3, columnspacing=0.9, handlelength=1.1)
    ax_a.text(
        9.6,
        2.5,
        "Upper Itô = 0\n(Zero WZ drift)",
        ha="center",
        va="center",
        fontsize=8.3,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=GRID, lw=0.8),
    )

    # ==================== (b) STIEFEL GRAM MATRIX & SEPARABLE JVP SCALING ====================
    sub_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], width_ratios=[1.12, 1.0], wspace=0.40)
    ax_b1 = fig.add_subplot(sub_b[0, 0])
    ax_b2 = fig.add_subplot(sub_b[0, 1])

    # Real normalized Gram similarity computed from MultiIndexSet(4, 2)
    torch.manual_seed(42)
    feats = idx4.features().numpy()  # (15, 6)
    z_mlp = np.tanh(feats @ (np.random.default_rng(42).normal(0.0, 1.0 / math.sqrt(6.0), size=(6, 32))))
    z_mlp_n = z_mlp / (np.linalg.norm(z_mlp, axis=1, keepdims=True) + 1e-12)
    gram_mlp = np.abs(z_mlp_n @ z_mlp_n.T)

    # Stiefel orthogonal residual table E_orth
    q_mat, _ = np.linalg.qr(np.random.default_rng(7).normal(0.0, 1.0, size=(32, J)))
    z_stiefel = z_mlp + 2.5 * q_mat.T
    z_st_n = z_stiefel / (np.linalg.norm(z_stiefel, axis=1, keepdims=True) + 1e-12)
    gram_st = np.abs(z_st_n @ z_st_n.T)

    split_gram = np.where(np.triu(np.ones((J, J), dtype=bool), k=0), gram_st, gram_mlp)
    ax_b1.imshow(split_gram, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal", origin="upper")
    ax_b1.plot([-0.5, J - 0.5], [-0.5, J - 0.5], color=ORANGE, ls="--", lw=1.1)
    ax_b1.set_xticks([0, 2.5, 9.5])
    ax_b1.set_xticklabels(["0", "1", "2"], fontsize=9.0)
    ax_b1.set_yticks([0, 2.5, 9.5])
    ax_b1.set_yticklabels(["0", "1", "2"], fontsize=9.0)
    ax_b1.set_xlabel(r"Chaos shell $\beta$", fontsize=9.8)
    ax_b1.set_ylabel(r"Chaos shell $\alpha$", fontsize=9.8)
    ax_b1.set_title("Gram: Stiefel (up) vs. MLP (lo)", fontsize=9.3, fontweight="bold", pad=6)

    # Right half of (b): Asymptotic AD scaling Proposition 2
    j_vals = np.logspace(1.0, 3.0, 40)
    cost_mono = j_vals * 1.0
    cost_sep = np.ones_like(j_vals) * 3.5
    ax_b2.loglog(j_vals, cost_mono, color=ORANGE, ls="--", lw=1.9, label=r"Monolithic $\mathcal{O}(J N_x N_t)$")
    ax_b2.loglog(j_vals, cost_sep, color=NAVY, lw=2.2, label=r"Separable $\mathsf{jvp}$ $\mathcal{O}(N_x+N_t)$")
    ax_b2.set_xlim(7.0, 1400)
    ax_b2.set_ylim(0.55, 3600)
    ax_b2.set_xticks([10, 100, 1000])
    ax_b2.set_yticks([1e0, 1e1, 1e2, 1e3])
    ax_b2.minorticks_off()
    ax_b2.set_xlabel(r"Chaos cardinality $J$", fontsize=9.8)
    ax_b2.set_ylabel(r"Trunk AD cost (rel.)", fontsize=9.8)
    ax_b2.tick_params(direction="in", which="major", top=True, right=True)
    ax_b2.grid(True, which="major", ls="--", alpha=0.35, color=GRID)
    ax_b2.legend(loc="upper left", fontsize=7.8, handlelength=1.4)
    ax_b2.set_title(r"1D $\mathsf{jvp}$ Cost Decoupling", fontsize=9.3, fontweight="bold", pad=6)

    # ==================== (c) QUOTIENT LIFTING & HESSIAN CONDITIONING ====================
    sub_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.30)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c2 = fig.add_subplot(sub_c[0, 1])

    gx = np.linspace(-1.0, 1.0, 90)
    gy = np.linspace(-1.0, 1.0, 90)
    GX, GY = np.meshgrid(gx, gy)
    ang = 0.52
    U_l = GX * math.cos(ang) + GY * math.sin(ang)
    V_l = -GX * math.sin(ang) + GY * math.cos(ang)
    Z_soft = 0.12 * U_l**2 + 4.5 * V_l**2
    Z_lift = GX**2 + GY**2

    levels_s = np.linspace(0.0, 3.6, 10)
    ax_c1.contourf(GX, GY, Z_soft, levels=levels_s, cmap="Oranges", extend="max", alpha=0.62)
    ax_c1.contour(GX, GY, Z_soft, levels=levels_s[1:7], colors=ORANGE, linewidths=0.85)
    zx = [-0.82, -0.58, -0.44, -0.22, -0.08]
    zy = [0.75, -0.10, 0.42, -0.08, 0.20]
    ax_c1.plot(zx, zy, color=INK, lw=1.5, marker="o", ms=3.5, mfc=ORANGE)
    ax_c1.set_aspect("equal")
    ax_c1.set_xticks([-1, 0, 1])
    ax_c1.set_yticks([-1, 0, 1])
    ax_c1.tick_params(direction="in", top=True, right=True)
    ax_c1.set_xlabel(r"$\Phi_{\mathbf{0}}$", fontsize=9.8)
    ax_c1.set_ylabel(r"$\Phi_{|\alpha|\geq 1}$", fontsize=9.8)
    ax_c1.set_title(r"Soft-IC ($\kappa\sim\sigma^{-4}$, $\mathrm{Var}(0)>0$)", fontsize=9.1, fontweight="bold", color=ORANGE, pad=6)

    levels_l = np.linspace(0.0, 2.0, 10)
    ax_c2.contourf(GX, GY, Z_lift, levels=levels_l, cmap="Blues", extend="max", alpha=0.62)
    ax_c2.contour(GX, GY, Z_lift, levels=levels_l[1:6], colors=NAVY, linewidths=0.85)
    _arrow(ax_c2, (-0.72, 0.72), (-0.04, 0.04), color=INK, lw=1.7, scale=12.0)
    ax_c2.scatter([0.0], [0.0], color=NAVY, edgecolors=INK, s=48, zorder=7)
    ax_c2.set_aspect("equal")
    ax_c2.set_xticks([-1, 0, 1])
    ax_c2.set_yticks([-1, 0, 1])
    ax_c2.tick_params(direction="in", top=True, right=True)
    ax_c2.set_xlabel(r"$\widetilde{\Phi}_{\mathbf{0}}$", fontsize=9.8)
    ax_c2.set_ylabel(r"$\widetilde{\Phi}_{|\alpha|\geq 1}$", fontsize=9.8)
    ax_c2.set_title(r"Lifted ($\kappa\sim\mathcal{O}(1)$, $\mathrm{Var}(0)\equiv 0$)", fontsize=9.1, fontweight="bold", color=NAVY, pad=6)

    # ==================== (d) FOCK-SHELL PARSEVAL ISOMETRY & CAUSAL MEASURE ====================
    sub_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], wspace=0.44)
    ax_d1 = fig.add_subplot(sub_d[0, 0])
    ax_d2 = fig.add_subplot(sub_d[0, 1])

    shells = np.array([0, 1, 2, 3])
    M_modes = 15
    n_p = np.array([math.comb(M_modes + int(p) - 1, int(p)) for p in shells], dtype=float)
    ax_d1.semilogy(shells, np.ones_like(shells), marker="o", ms=6.0, lw=2.0, color=NAVY, label=r"Parseval ($\mathcal{O}(1)$)")
    ax_d1.semilogy(shells, 1.0 / n_p, marker="s", ms=5.5, ls="--", lw=1.8, color=ORANGE, label=r"Mean-Pool ($1/N_p$)")
    ax_d1.set_xticks(shells)
    ax_d1.set_xticklabels(["0\n(1)", "1\n(15)", "2\n(120)", "3\n(680)"], fontsize=8.8)
    ax_d1.set_yticks([1e-3, 1e-2, 1e-1, 1e0])
    ax_d1.minorticks_off()
    ax_d1.set_xlim(-0.3, 3.3)
    ax_d1.set_ylim(7e-4, 3.5)
    ax_d1.set_xlabel(r"Shell $p$ ($N_p$)", fontsize=9.8)
    ax_d1.set_ylabel("Per-mode weight (log)", fontsize=9.8)
    ax_d1.tick_params(direction="in", which="major", top=True, right=True)
    ax_d1.grid(True, which="major", ls="--", alpha=0.35, color=GRID)
    ax_d1.legend(loc="lower left", fontsize=7.8, handlelength=1.4)
    ax_d1.set_title(r"Shell Weight vs. $N_p$", fontsize=9.3, fontweight="bold", pad=6)

    # Right half of (d): Causal temporal measure evolution w_k(t)
    tt = np.linspace(0.0, 1.0, 80)
    for lbl_c, rate, col_c, ls_c in [
        ("Early focus", 5.0, ORANGE, "-"),
        ("Mid wave", 1.5, TEAL, "--"),
        ("Converged", 0.0, NAVY, ":"),
    ]:
        w_raw = np.exp(-rate * tt)
        w_norm = w_raw / np.mean(w_raw)
        ax_d2.plot(tt, w_norm, color=col_c, ls=ls_c, lw=1.85, label=lbl_c)
    ax_d2.set_xlim(-0.06, 1.06)
    ax_d2.set_ylim(-0.32, 5.45)
    ax_d2.set_xticks([0.0, 0.5, 1.0])
    ax_d2.set_xticklabels(["0", "0.5", "1"])
    ax_d2.set_yticks([0, 1, 2, 3, 4, 5])
    ax_d2.set_xlabel(r"Normalized time $t / T$", fontsize=9.8)
    ax_d2.set_ylabel(r"Causal weight $w_k(t)$", fontsize=9.8)
    ax_d2.tick_params(direction="in", top=True, right=True)
    ax_d2.grid(True, ls="--", alpha=0.35, color=GRID)
    ax_d2.legend(loc="upper right", fontsize=8.0, handlelength=1.4)
    ax_d2.set_title(r"Causal Measure $w_k = \tilde{w}_k/\bar{w}$", fontsize=9.3, fontweight="bold", pad=6)

    # Dynamically align (b), (c), (d) super-titles cleanly above their exact sub-axes!
    fig.canvas.draw()
    b_x0, b_x1 = ax_b1.get_position().x0, ax_b2.get_position().x1
    b_y = max(ax_b1.get_position().y1, ax_b2.get_position().y1) + 0.052
    fig.text(0.5 * (b_x0 + b_x1), b_y, r"(b) Stiefel Chaos Frame & Separable $\mathsf{jvp}$ Decoupling", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=INK)

    c_x0, c_x1 = ax_c1.get_position().x0, ax_c2.get_position().x1
    c_y = max(ax_c1.get_position().y1, ax_c2.get_position().y1) + 0.052
    fig.text(0.5 * (c_x0 + c_x1), c_y, r"(c) Quotient Lifting & Hessian Preconditioning", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=INK)

    d_x0, d_x1 = ax_d1.get_position().x0, ax_d2.get_position().x1
    d_y = max(ax_d1.get_position().y1, ax_d2.get_position().y1) + 0.052
    fig.text(0.5 * (d_x0 + d_x1), d_y, r"(d) Fock-Shell Parseval Isometry & Causal Measure", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=INK)

    _save_fig(fig, out_stem)


def main() -> None:
    fig_dir = Path("paper/figures")
    generate_positioning_figure(fig_dir / "fig0_positioning")
    generate_mechanism_figure(fig_dir / "fig2_mechanism")


if __name__ == "__main__":
    main()
