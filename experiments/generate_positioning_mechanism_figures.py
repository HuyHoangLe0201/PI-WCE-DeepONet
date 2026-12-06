"""Generate deep operator-theoretic Positioning (Fig. 1) & Mechanism (Fig. 3) figures."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon
import numpy as np

# Publication typography (Times New Roman + STIX math, pure black #000000, Type 42 PDF)
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 10.5,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.titlecolor": "#000000",
        "axes.edgecolor": "#000000",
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


def _save_fig(fig: plt.Figure, out_stem: Path) -> None:
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {out_stem}.pdf and {out_stem}.png")


def _draw_bezier_manifold(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.1,
    zorder: int = 2,
) -> None:
    """Draw a smooth curved differential manifold surface patch with isoparametric lines."""
    verts = [
        (x0, y0 + 0.14 * h),
        (x0 + 0.35 * w, y0 + 0.32 * h),
        (x0 + 0.65 * w, y0 - 0.08 * h),
        (x0 + w, y0 + 0.16 * h),
        (x0 + 1.05 * w, y0 + 0.55 * h),
        (x0 + 0.94 * w, y0 + 0.85 * h),
        (x0 + 0.96 * w, y0 + 0.96 * h),
        (x0 + 0.60 * w, y0 + 0.78 * h),
        (x0 + 0.30 * w, y0 + 1.12 * h),
        (x0 + 0.04 * w, y0 + 0.88 * h),
        (x0 - 0.04 * w, y0 + 0.50 * h),
        (x0 + 0.03 * w, y0 + 0.25 * h),
        (x0, y0 + 0.14 * h),
    ]
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * 12
    patch = PathPatch(
        MplPath(verts, codes),
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)

    ts = np.linspace(0.08, 0.92, 40)
    for frac in (0.34, 0.68):
        xs = x0 + ts * w
        ys = y0 + frac * h + 0.08 * h * np.sin(2.0 * math.pi * ts)
        ax.plot(xs, ys, color=edgecolor, lw=0.45, alpha=0.35, zorder=zorder + 1)


def _draw_iso_plane(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    skew_x: float = 0.42,
    facecolor: str = SOFT_SLATE,
    edgecolor: str = SLATE,
    lw: float = 1.0,
    zorder: int = 2,
) -> Polygon:
    pts = np.array(
        [
            [x0, y0],
            [x0 + w, y0],
            [x0 + w + skew_x, y0 + h],
            [x0 + skew_x, y0 + h],
        ]
    )
    poly = Polygon(pts, closed=True, facecolor=facecolor, edgecolor=edgecolor, lw=lw, zorder=zorder)
    ax.add_patch(poly)
    return poly


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = INK,
    lw: float = 1.5,
    ls: str = "-",
    rad: float = 0.0,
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
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


def generate_positioning_figure(out_stem: Path) -> None:
    """Figure 1: Commutative Operator-Theoretic Positioning Diagram on Bochner-Wiener Space."""
    fig, ax = plt.subplots(figsize=(10.2, 5.55))
    ax.set_xlim(0.0, 10.65)
    ax.set_ylim(-0.05, 5.95)
    ax.axis("off")

    # ==================== 1. TOP-LEFT VERTEX: INPUT MANIFOLD K ====================
    _draw_bezier_manifold(ax, 0.85, 3.72, 2.38, 1.32, facecolor=SOFT_NAVY, edgecolor=NAVY, lw=1.25)
    ax.text(
        2.04,
        5.42,
        r"Input Manifold $\mathcal{K} = \mathcal{U}_0 \times \Theta$",
        ha="center",
        va="bottom",
        fontsize=11.0,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        2.04,
        5.16,
        r"$\subset C_{\mathrm{per}}^2(\Omega) \times \mathbb{R}^{d_\theta}$",
        ha="center",
        va="bottom",
        fontsize=9.3,
        color=SLATE,
    )
    # Single point fiber vs general query point (labels tucked cleanly inside manifold)
    ax.scatter([1.45], [4.16], color=TEAL, edgecolors=INK, s=46, zorder=6)
    ax.text(1.45, 4.30, r"$(u_0^{(1)}, \theta^{(1)})$", ha="center", va="bottom", fontsize=8.6, color=TEAL, fontweight="bold")
    ax.scatter([2.55], [4.42], color=NAVY, edgecolors=INK, s=54, zorder=6)
    ax.text(2.55, 4.56, r"$(u_0, \theta)$", ha="center", va="bottom", fontsize=9.1, color=NAVY, fontweight="bold")

    # ==================== 2. TOP-RIGHT VERTEX: BOCHNER SPACE H ====================
    b_box = FancyBboxPatch(
        (7.45, 3.72),
        2.92,
        1.32,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=SOFT_SLATE,
        edgecolor=SLATE,
        linewidth=1.15,
        zorder=2,
    )
    ax.add_patch(b_box)
    ax.text(
        8.91,
        5.42,
        r"Bochner Space $\mathcal{H}$",
        ha="center",
        va="bottom",
        fontsize=11.0,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        8.91,
        5.16,
        r"$L^2(\mathcal{W}, \mathbb{P};\, L^2(\Omega \times [0, T]))$",
        ha="center",
        va="bottom",
        fontsize=9.3,
        color=SLATE,
    )
    rng = np.random.default_rng(11)
    xs_b = np.linspace(7.65, 10.18, 70)
    for k, col in enumerate((SLATE, LIGHT_SLATE, ORANGE)):
        w_b = np.cumsum(rng.normal(0.0, 0.042, size=len(xs_b)))
        ys_b = 4.44 + 0.12 * np.sin(2.5 * (xs_b - 7.65)) + w_b - 0.11 * (k - 1)
        ax.plot(xs_b, np.clip(ys_b, 4.02, 4.92), color=col, lw=0.95, alpha=0.85, zorder=4)
    ax.text(
        8.91,
        3.86,
        r"Singular $dW$: pathwise $\partial_t u$ undefined",
        ha="center",
        va="center",
        fontsize=8.5,
        color=INK,
        zorder=5,
    )

    # ==================== 3. TOP HORIZONTAL MORPHISM & OBSTRUCTIONS ====================
    _arrow(ax, (3.34, 4.42), (7.38, 4.42), color=INK, lw=1.6, rad=0.0)
    ax.text(
        5.36,
        4.48,
        r"Exact Rough It$\hat{\mathrm{o}}$ Operator $\mathcal{G}^\dagger$",
        ha="center",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=INK,
    )

    # Obstruction A: Deflected Stratonovich Manifold (Pathwise KL + PI-DeepONet)
    # Flatter arc (-0.13) peaking around y~4.90, labels strictly above y=5.06!
    _arrow(ax, (3.40, 4.58), (7.32, 4.62), color=ORANGE, lw=1.45, ls="--", rad=-0.13)
    ax.text(
        5.36,
        5.36,
        r"Pathwise KL + PI-DeepONet",
        ha="center",
        va="bottom",
        fontsize=9.2,
        color=ORANGE,
        fontweight="bold",
    )
    ax.text(
        5.36,
        5.12,
        r"Wong–Zakai drift onto Stratonovich limit; $\mathcal{O}(M)$ grad. var.",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color=ORANGE,
    )

    # Obstruction B: Supervised Offline MC Sampling Loop (strictly below G^\dagger, above y=3.45)
    _arrow(ax, (7.32, 4.10), (3.42, 4.10), color=ORANGE, lw=1.35, ls=":", rad=0.08)
    ax.text(
        5.55,
        3.76,
        r"Supervised NO (WCE-NO, FNO, SDEONet)",
        ha="center",
        va="top",
        fontsize=9.0,
        color=ORANGE,
        fontweight="bold",
    )
    ax.text(
        5.55,
        3.52,
        r"Requires $N_{\mathrm{train}} \times N_{\mathrm{MC}}$ paths; degrades OOD $\sigma$",
        ha="center",
        va="top",
        fontsize=8.2,
        color=ORANGE,
    )

    # ==================== 4. BOTTOM-LEFT VERTEX: WIENER-CHAOS FOCK SPACE ====================
    shell_specs = [
        (0.55, 1.38, r"$\mathcal{H}_0$: mean $u_{\mathbf{0}}$", SOFT_NAVY, NAVY),
        (0.55, 0.84, r"$\mathcal{H}_1$: Gaussian $\{u_{\epsilon_m}\}$", "#F0FDF9", TEAL),
        (0.55, 0.30, r"$\mathcal{H}_2$: non-Gaussian $\{u_{\gamma}\}$", SOFT_ORANGE, ORANGE),
    ]
    for sx, sy, slbl, sfc, sec in shell_specs:
        _draw_iso_plane(ax, sx, sy, 2.40, 0.42, skew_x=0.34, facecolor=sfc, edgecolor=sec, lw=1.05, zorder=3)
        xs_m = np.linspace(sx + 0.25, sx + 2.30, 35)
        ys_m = sy + 0.21 + 0.08 * np.sin(2.0 * math.pi * (xs_m - sx) / 1.9)
        ax.plot(xs_m, ys_m, color=sec, lw=1.1, zorder=4)
        ax.text(sx + 2.62, sy + 0.21, slbl, ha="left", va="center", fontsize=8.5, color=INK, zorder=5)

    ax.text(
        2.32,
        2.02,
        r"Deterministic Chaos Space $\mathcal{H}_{M,P} = \bigoplus_{p=0}^P \mathcal{H}_p \cong [L^2(\Omega\times[0,T])]^J$",
        ha="center",
        va="bottom",
        fontsize=9.4,
        fontweight="bold",
        color=INK,
    )

    # ==================== 5. BOTTOM-RIGHT VERTEX: MOMENT SPACE M(u) ====================
    _draw_bezier_manifold(ax, 7.38, 0.32, 2.98, 1.48, facecolor=SOFT_NAVY, edgecolor=NAVY, lw=1.2)
    xm = np.linspace(7.72, 9.95, 45)
    ym = 1.04 + 0.22 * np.sin(math.pi * (xm - 7.72) / 1.12)
    spr = 0.10 + 0.12 * ((xm - 7.72) / 2.23)
    ax.fill_between(xm, ym - spr, ym + spr, color=NAVY, alpha=0.22, zorder=4)
    ax.plot(xm, ym, color=NAVY, lw=1.6, zorder=5)
    ax.text(
        8.87,
        2.02,
        r"Moment & Law Space $\mathcal{M}(u)$",
        ha="center",
        va="bottom",
        fontsize=10.6,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        8.87,
        0.14,
        r"$(\mathbb{E}[u],\, \mathrm{Var}[u],\, \mathrm{Cov}(x, x'),\, p(u))$",
        ha="center",
        va="top",
        fontsize=9.3,
        color=INK,
    )

    # ==================== 6. VERTICAL & BOTTOM COMMUTING MORPHISMS ====================
    # Classical WCE / Modal PINNs: point-fiber arrow at x=1.45, label placed cleanly to the LEFT!
    _arrow(ax, (1.45, 3.68), (1.45, 2.38), color=TEAL, lw=1.55, ls="--")
    ax.text(
        1.32,
        3.02,
        r"Classical WCE / PINNs" + "\n" + r"Single-point fiber only",
        ha="right",
        va="center",
        fontsize=8.3,
        color=TEAL,
        fontweight="bold",
    )

    # OUR HERO MORPHISM: G_Phi : K -> H_{M,P} at x=2.48, label cleanly to the RIGHT (below Supervised NO!)
    _arrow(ax, (2.48, 3.68), (2.48, 2.38), color=NAVY, lw=2.6, ls="-", scale=15.0)
    ax.text(
        2.64,
        2.92,
        r"PI-WCE-DeepONet (Ours): $\mathcal{G}_\Phi$"
        + "\n"
        + r"Full manifold $\mathcal{K}$ via $\widetilde{\mathcal{R}}_\gamma=0$ ($0$ MC)",
        ha="left",
        va="center",
        fontsize=9.0,
        color=NAVY,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=SOFT_NAVY, edgecolor=NAVY, lw=1.0),
        zorder=7,
    )

    # Cameron-Martin Projection Pi_{M,P} : H -> H_{M,P} (diagonal from H bottom-left to H_{M,P} right)
    _arrow(ax, (7.42, 3.66), (5.52, 2.02), color=SLATE, lw=1.35, ls="-.")
    ax.text(
        6.62,
        2.66,
        r"Cameron–Martin $\Pi_{M,P}$",
        ha="center",
        va="center",
        rotation=38,
        fontsize=8.5,
        color=SLATE,
        fontweight="bold",
    )

    # Slow MC integration H -> M(u)
    _arrow(ax, (8.92, 3.64), (8.92, 2.32), color=SLATE, lw=1.45, ls="--")
    ax.text(
        9.06,
        2.98,
        r"Classical MC / Rollouts" + "\n" + r"$\mathcal{O}(N_{\mathrm{MC}}^{-1/2})$ sampling",
        ha="left",
        va="center",
        fontsize=8.4,
        color=SLATE,
    )

    # Exact 1-Pass Parseval Isometry H_{M,P} -> M(u) (starts at x=4.95 well past H_1 label at ~4.60!)
    _arrow(ax, (4.98, 1.06), (7.26, 1.06), color=NAVY, lw=2.4, scale=15.0)
    ax.text(
        6.12,
        1.16,
        r"1-Pass Parseval Isometry",
        ha="center",
        va="bottom",
        fontsize=9.4,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        6.12,
        0.95,
        r"$\mathbb{E}[H_\alpha H_\beta] = \delta_{\alpha\beta} \Rightarrow (\hat{u}_{\mathbf{0}},\, \|\hat{\mathbf{u}}_{\geq 1}\|_2^2)$",
        ha="center",
        va="top",
        fontsize=8.5,
        color=INK,
    )

    _save_fig(fig, out_stem)


def generate_mechanism_figure(out_stem: Path) -> None:
    """Figure 3: Four-Panel Abstract Mathematical & Optimization Geometry."""
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.05))
    (ax_a, ax_b), (ax_c, ax_d) = axes
    for ax in axes.flat:
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 7.2)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.95)
            sp.set_color("#334155")

    # ==================== (a) ORTHOGONAL FOCK FOLIATION & P_sg SHIELD ====================
    ax_a.set_title(r"(a) Fock Foliation $\mathcal{H}_{M,P} = \bigoplus_{p=0}^P \mathcal{H}_p$ & $\mathcal{P}_{\mathrm{sg}}$ Shield", fontsize=11.0, fontweight="bold", pad=7)

    # Three compact stacked Hilbert strata on left (planes span x in [0.40, 3.65])
    strata = [
        (0.40, 5.15, r"$\mathcal{H}_0$ ($\dim 1$): $\hat{u}_{\mathbf{0}}$", SOFT_NAVY, NAVY),
        (0.40, 3.05, r"$\mathcal{H}_1$ ($\dim M$): $\hat{u}_{\epsilon_m}$", "#F0FDF9", TEAL),
        (0.40, 0.95, r"$\mathcal{H}_2$ ($\dim \binom{M+1}{2}$): $\hat{u}_\gamma$", SOFT_ORANGE, ORANGE),
    ]
    for sx, sy, slbl, sfc, sec in strata:
        _draw_iso_plane(ax_a, sx, sy, 2.85, 0.95, skew_x=0.45, facecolor=sfc, edgecolor=sec, lw=1.15, zorder=2)
        ax_a.text(sx + 1.65, sy + 0.47, slbl, ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK, zorder=4)

    # Downward strictly lower-triangular Ito raising arrows I_sigma
    _arrow(ax_a, (1.35, 5.12), (1.35, 4.05), color=NAVY, lw=1.8)
    ax_a.text(1.24, 4.58, r"$\mathcal{I}_\sigma:\sigma\psi_m$", ha="right", va="center", fontsize=8.4, color=NAVY, fontweight="bold")
    _arrow(ax_a, (1.35, 3.02), (1.35, 1.95), color=NAVY, lw=1.8)
    ax_a.text(1.24, 2.48, r"$\sigma\sqrt{\gamma_m}\psi_m$", ha="right", va="center", fontsize=8.4, color=NAVY, fontweight="bold")

    # Upward Feldheim closure arrow cleanly in open corridor x=4.18 (clear of H_1 plane right edge 3.70!)
    ax_a.plot([3.30, 4.22, 4.22], [1.45, 1.45, 4.65], color=ORANGE, ls="--", lw=1.45, zorder=4)
    ax_a.plot([3.72, 4.72], [4.70, 4.70], color=ORANGE, lw=2.6, zorder=5)
    ax_a.text(
        4.22,
        4.86,
        r"$\mathcal{P}_{\mathrm{sg}}$ gate" + "\n" + r"($\nabla_{\hat{u}_{\mathbf{0}}}\mathcal{L}_{\geq 1}=0$)",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=ORANGE,
        fontweight="bold",
    )

    # Right sub-region inside (a): 3x3 Block Coupling Operator Matrix (mx0=5.75..9.45)
    mx0, my0, msz = 5.75, 1.80, 3.60
    ax_a.add_patch(Polygon([[mx0, my0], [mx0 + msz, my0], [mx0 + msz, my0 + msz], [mx0, my0 + msz]], closed=True, facecolor="white", edgecolor=INK, lw=0.95, zorder=2))
    step = msz / 3.0
    for col, row in [(0, 1), (1, 2)]:
        bx = mx0 + col * step
        by = my0 + (2 - row) * step
        ax_a.add_patch(Polygon([[bx, by], [bx + step, by], [bx + step, by + step], [bx, by + step]], closed=True, facecolor=NAVY, alpha=0.22, edgecolor="none", zorder=3))
        ax_a.text(bx + 0.5 * step, by + 0.5 * step, r"$\mathcal{I}_\sigma$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=NAVY, zorder=4)
    for col, row in [(0, 0), (1, 1), (2, 2), (1, 0), (2, 0), (2, 1)]:
        bx = mx0 + col * step
        by = my0 + (2 - row) * step
        ax_a.text(bx + 0.5 * step, by + 0.5 * step, r"$\mathcal{C}$", ha="center", va="center", fontsize=8.4, color=SLATE if row < col else INK, zorder=4)
    for k in (1, 2):
        ax_a.plot([mx0 + k * step, mx0 + k * step], [my0, my0 + msz], color=LIGHT_SLATE, ls="--", lw=0.7, zorder=4)
        ax_a.plot([mx0, mx0 + msz], [my0 + k * step, my0 + k * step], color=LIGHT_SLATE, ls="--", lw=0.7, zorder=4)
    ax_a.text(mx0 + 0.5 * msz, my0 + msz + 0.55, "Itô Triangular Block Matrix", ha="center", va="bottom", fontsize=8.9, fontweight="bold", color=INK)
    ax_a.text(mx0 + 0.5 * msz, my0 - 0.30, r"Upper It$\hat{\mathrm{o}} \equiv 0$ (Zero WZ drift)" + "\n" + r"Sparse Feldheim $\mathcal{C}_{\alpha\beta\gamma}$", ha="center", va="top", fontsize=8.2, color=SLATE)
    for idx, p_lbl in enumerate(["0", "1", "2"]):
        ax_a.text(mx0 + (idx + 0.5) * step, my0 + msz + 0.12, f"$p={p_lbl}$", ha="center", va="bottom", fontsize=7.8, color=SLATE)
        ax_a.text(mx0 - 0.12, my0 + (2 - idx + 0.5) * step, f"$p={p_lbl}$", ha="right", va="center", fontsize=7.8, color=SLATE)

    # ==================== (b) 4-WAY CP FACTORIZATION, STIEFEL & 1D JVP ====================
    ax_b.set_title(r"(b) CP Tensor Decomposition, Stiefel Frame & $\mathrm{jvp}$ Pushforward", fontsize=11.0, fontweight="bold", pad=7)

    core = FancyBboxPatch(
        (3.45, 2.65),
        3.10,
        1.85,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor=SOFT_NAVY,
        edgecolor=NAVY,
        linewidth=1.5,
        zorder=4,
    )
    ax_b.add_patch(core)
    ax_b.text(5.00, 4.12, r"Rank-$r$ CP Contraction", ha="center", va="center", fontsize=9.4, fontweight="bold", color=INK, zorder=5)
    ax_b.text(5.00, 3.50, r"$\tilde{u}_\alpha = \sum_{q=1}^{r} b_q\, c_q\, \tau_q^{(x)} \tau_q^{(t)}$", ha="center", va="center", fontsize=9.3, color=NAVY, zorder=5)
    ax_b.text(5.00, 2.90, r"Tiers $(r_0, r_1, r)$ decouple shells", ha="center", va="center", fontsize=8.1, color=SLATE, zorder=5)

    fibers = [
        (0.45, 5.15, 3.45, 1.45, SOFT_SLATE, SLATE, r"Branch $\mathbf{b}(u_0^{\mathrm{sens}}, \tilde{\theta}) \in \mathbb{R}^{B \times r}$", r"Encodes $\mathcal{K} = \mathcal{U}_0 \times \Theta$", (2.40, 5.12), (3.85, 4.54)),
        (6.10, 5.15, 3.45, 1.45, "#F0FDF9", TEAL, r"Spatial Fiber $\tau^{(x)} \in C^\infty(\mathbb{T}; \mathbb{R}^r)$", r"$\mathrm{jvp}(\tau^{(x)}, \mathbf{x}, \mathbf{1}_{N_x})$: $\mathcal{O}(N_x)$", (7.60, 5.12), (6.15, 4.54)),
        (0.45, 0.98, 3.45, 1.45, SOFT_ORANGE, ORANGE, r"Stiefel Head $\mathbf{c}(\alpha) \in \mathcal{V}_r(\mathbb{R}^J)$", r"$\mathbf{c}_{\mathrm{MLP}} + \mathbf{E}^{\mathrm{orth}}_\alpha$ ($\mathbf{E}^\top\mathbf{E}\propto\mathbf{I}_r$)", (2.40, 2.45), (3.85, 2.66)),
        (6.10, 0.98, 3.45, 1.45, "#F0FDF9", TEAL, r"Temporal Fiber $\tau^{(t)}(t) \in \mathbb{R}^{N_t \times r}$", r"$\mathrm{jvp}(\tau^{(t)}, \mathbf{t}, \mathbf{1}_{N_t})$: $\mathcal{O}(N_t)$", (7.60, 2.45), (6.15, 2.66)),
    ]
    for fx, fy, fw, fh, ffc, fec, ft1, ft2, p_s, p_e in fibers:
        bx = FancyBboxPatch((fx, fy), fw, fh, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor=ffc, edgecolor=fec, lw=1.05, zorder=2)
        ax_b.add_patch(bx)
        ax_b.text(fx + 0.5 * fw, fy + 0.65 * fh, ft1, ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK, zorder=3)
        ax_b.text(fx + 0.5 * fw, fy + 0.27 * fh, ft2, ha="center", va="center", fontsize=8.2, color=SLATE, zorder=3)
        _arrow(ax_b, p_s, p_e, color=fec, lw=1.45)

    ax_b.text(
        5.00,
        0.38,
        r"AD Graph Complexity: $\mathcal{O}(J N_x N_t W_{\mathrm{tr}}) \;\rightarrow\; \mathcal{O}((N_x + N_t) W_{\mathrm{tr}})$",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.16", facecolor=SOFT_NAVY, edgecolor=NAVY, lw=0.8),
    )

    # ==================== (c) QUOTIENT SINGULARITY LIFTING & HESSIAN CONDITIONING ====================
    ax_c.set_title(r"(c) Quotient Singularity Lifting & Hessian Conditioning", fontsize=11.0, fontweight="bold", pad=7)

    cx1 = np.linspace(0.55, 4.15, 70)
    cy1 = np.linspace(1.65, 5.45, 70)
    X1, Y1 = np.meshgrid(cx1, cy1)
    u1_l = (X1 - 2.35) * math.cos(0.45) + (Y1 - 3.55) * math.sin(0.45)
    v1_l = -(X1 - 2.35) * math.sin(0.45) + (Y1 - 3.55) * math.cos(0.45)
    Z1 = 0.08 * u1_l**2 + 4.8 * v1_l**2
    ax_c.contourf(X1, Y1, Z1, levels=[0, 0.35, 1.1, 2.5, 5.0, 9.0, 15.0], cmap="Oranges", alpha=0.55, zorder=1)
    ax_c.contour(X1, Y1, Z1, levels=[0.35, 1.1, 2.5, 5.0, 9.0], colors=ORANGE, linewidths=0.85, alpha=0.85, zorder=2)

    zx = [1.05, 1.38, 1.52, 1.82, 1.98, 2.22]
    zy = [4.95, 3.45, 4.30, 3.22, 3.85, 3.38]
    ax_c.plot(zx, zy, color=ORANGE, lw=1.6, marker="o", ms=3.5, zorder=5)
    ax_c.text(2.35, 5.75, r"Unlifted Soft-IC ($\kappa(\mathbf{H}) \sim \sigma^{-4}$)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=ORANGE)
    ax_c.text(2.35, 1.35, r"Stiff $\sigma^{2p}$ valley; $\mathrm{Var}(0) \sim (J-1)\epsilon_{\mathrm{IC}}^2 > 0$", ha="center", va="top", fontsize=8.1, color=INK)

    _arrow(ax_c, (4.30, 3.55), (5.70, 3.55), color=NAVY, lw=2.0, scale=14.0)
    ax_c.text(
        5.00,
        3.90,
        r"Quotient Lift" + "\n" + r"$t\sigma^{|\alpha|},\; \sigma^{-|\gamma|}$",
        ha="center",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none"),
        zorder=6,
    )

    cx2 = np.linspace(5.85, 9.45, 70)
    cy2 = np.linspace(1.65, 5.45, 70)
    X2, Y2 = np.meshgrid(cx2, cy2)
    Z2 = (X2 - 7.65) ** 2 + (Y2 - 3.55) ** 2
    ax_c.contourf(X2, Y2, Z2, levels=[0, 0.22, 0.65, 1.35, 2.3, 3.6, 5.5], cmap="Blues", alpha=0.55, zorder=1)
    ax_c.contour(X2, Y2, Z2, levels=[0.22, 0.65, 1.35, 2.3, 3.6], colors=NAVY, linewidths=0.85, alpha=0.85, zorder=2)

    _arrow(ax_c, (6.45, 4.95), (7.60, 3.60), color=NAVY, lw=1.8, scale=12.0)
    ax_c.scatter([7.65], [3.55], color=NAVY, edgecolors=INK, s=55, zorder=6)
    ax_c.text(7.65, 5.75, r"Lifted Preconditioned ($\kappa \sim \mathcal{O}(1)$)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)
    ax_c.text(7.65, 1.35, r"Isotropic $\widetilde{\mathcal{R}}_\gamma = \mathcal{O}(1)$; $\mathrm{Var}[\hat{u}(\cdot, 0)] \equiv 0$", ha="center", va="top", fontsize=8.1, color=INK)
    ax_c.text(2.35, 0.55, r"Parameter Coordinates $(\Phi_{\mathbf{0}}, \Phi_{|\alpha|\geq 1})$", ha="center", va="center", fontsize=8.2, color=SLATE)
    ax_c.text(7.65, 0.55, r"Rescaled Coordinates $(\widetilde{\Phi}_{\mathbf{0}}, \widetilde{\Phi}_{|\alpha|\geq 1})$", ha="center", va="center", fontsize=8.2, color=SLATE)

    # ==================== (d) PARSEVAL ISOMETRY, CAUSAL MEASURE & MOMENT DUALITY ====================
    ax_d.set_title(r"(d) Parseval Shell Isometry, Causal Measure & Moment Duality", fontsize=11.0, fontweight="bold", pad=7)

    sh_y = [5.15, 3.95, 2.75]
    sh_lbls = [
        r"$p=0$ ($N_0=1$)",
        r"$p=1$ ($N_1=M$)",
        r"$p=2$ ($N_2=\binom{M+1}{2}$)",
    ]
    ax_d.text(2.25, 6.12, r"Fock Shell Metric ($L^2$ vs. $1/N_p$)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=INK)
    mp_widths = [3.20, 1.15, 0.36]
    for idx in range(3):
        yy = sh_y[idx]
        ax_d.add_patch(FancyBboxPatch((0.45, yy), 3.30, 0.52, boxstyle="round,pad=0.02,rounding_size=0.05", facecolor=SOFT_NAVY, edgecolor=NAVY, lw=1.0, zorder=2))
        ax_d.add_patch(FancyBboxPatch((0.45, yy + 0.08), mp_widths[idx], 0.36, boxstyle="round,pad=0.01,rounding_size=0.03", facecolor=ORANGE, alpha=0.30, edgecolor=ORANGE, lw=0.8, zorder=3))
        ax_d.text(0.55, yy + 0.26, sh_lbls[idx], ha="left", va="center", fontsize=8.1, fontweight="bold", color=INK, zorder=4)
    # Place 1/N_2 collapse cleanly in open corridor to the right of p=2 bar
    ax_d.text(3.92, 3.01, r"$1/N_2$" + "\n" + "collapse", ha="left", va="center", fontsize=7.8, color=ORANGE, fontweight="bold")
    ax_d.text(2.15, 2.38, r"Parseval $\sum_p \lambda_p \sum_{|\gamma|=p} \|\widetilde{\mathcal{R}}_\gamma\|_{L^2}^2$", ha="center", va="top", fontsize=8.5, color=NAVY, fontweight="bold")

    # Right-Top: Causal Evolution Measure w_k(t) with text cleanly ABOVE curve
    tx_w = np.linspace(5.45, 9.45, 50)
    t_norm = (tx_w - 5.45) / 4.00
    yw_base = 3.60
    yw_curve = yw_base + 1.40 * np.exp(-1.20 * t_norm**2)
    ax_d.fill_between(tx_w, yw_base, yw_curve, color=TEAL, alpha=0.18, zorder=2)
    ax_d.plot(tx_w, yw_curve, color=TEAL, lw=1.8, zorder=3)
    ax_d.plot([5.45, 9.55], [yw_base, yw_base], color=INK, lw=0.85, zorder=3)
    ax_d.text(7.45, 6.12, r"Causal Time Measure $w_k(t)$", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=INK)
    ax_d.text(7.55, 5.42, r"$w_k = \tilde{w}_k / \bar{w}$ ($t=0 \rightarrow T$)", ha="center", va="bottom", fontsize=8.5, color=TEAL, fontweight="bold")
    ax_d.text(5.48, 3.38, r"$t=0$", ha="left", va="top", fontsize=8.0, color=INK)
    ax_d.text(9.45, 3.38, r"$t=T$", ha="right", va="top", fontsize=8.0, color=INK)

    # Bottom Strip inside (d): Closed-Form Parseval Inner-Product Map (jvp off at query)
    ax_d.plot([0.45, 9.55], [1.80, 1.80], color=GRID, ls="--", lw=0.85)
    ax_d.text(
        1.95,
        0.86,
        r"$\hat{\mathbf{u}}(x, t) \in \mathbb{R}^J$" + "\n" + r"($\mathsf{jvp}$ off at query)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=SOFT_SLATE, edgecolor=SLATE, lw=0.95),
    )
    _arrow(ax_d, (3.25, 0.86), (5.55, 0.86), color=NAVY, lw=2.0, scale=14.0)
    ax_d.text(
        4.40,
        0.98,
        r"$\langle H_\alpha, H_\beta \rangle_{\mathbb{P}} = \delta_{\alpha\beta}$",
        ha="center",
        va="bottom",
        fontsize=8.6,
        color=NAVY,
        fontweight="bold",
    )
    ax_d.text(
        7.58,
        0.86,
        r"$\mathbb{E}[u]=\hat{u}_{\mathbf{0}},\quad \mathrm{Var}[u]=\|\hat{\mathbf{u}}_{\geq 1}\|_2^2$"
        + "\n"
        + r"$\mathrm{Cov}(x,x') = \langle \hat{\mathbf{u}}_{\geq 1}(x),\, \hat{\mathbf{u}}_{\geq 1}(x')\rangle$",
        ha="center",
        va="center",
        fontsize=8.4,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=SOFT_NAVY, edgecolor=NAVY, lw=1.05),
    )

    fig.tight_layout(h_pad=1.45, w_pad=1.35)
    _save_fig(fig, out_stem)


def main() -> None:
    fig_dir = Path("paper/figures")
    generate_positioning_figure(fig_dir / "fig0_positioning")
    generate_mechanism_figure(fig_dir / "fig2_mechanism")


if __name__ == "__main__":
    main()
