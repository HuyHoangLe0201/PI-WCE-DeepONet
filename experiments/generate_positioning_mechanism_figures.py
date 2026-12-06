"""Generate clean, true-scale Matplotlib Positioning (Fig. 1) & Mechanism (Fig. 3) figures."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from src.wce import MultiIndexSet, WickTripleProduct

# Match paper figure typography (Times New Roman + STIX math, pure black #000000)
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 11.5,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.titlecolor": "#000000",
        "axes.edgecolor": "#000000",
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 9.4,
        "legend.frameon": False,
    }
)

NAVY = "#0072B2"
TEAL = "#009E73"
ORANGE = "#D55E00"
SLATE = "#64748B"
GRID = "#CBD5E1"
INK = "#000000"
SOFT_NAVY = "#EBF3FA"


def _save_fig(fig: plt.Figure, out_stem: Path) -> None:
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {out_stem}.pdf and {out_stem}.png")


def generate_positioning_figure(out_stem: Path) -> None:
    """Figure 1: Minimalist 2D methodological positioning map (zero empirical results)."""
    fig, ax = plt.subplots(figsize=(9.4, 4.8))

    ax.set_xlim(0.45, 2.66)
    ax.set_ylim(0.50, 3.56)

    # Clean quadrant / tier dashed grid lines
    ax.axvline(1.48, color=GRID, linestyle="--", linewidth=0.95, zorder=1)
    ax.axhline(1.50, color=GRID, linestyle="--", linewidth=0.95, zorder=1)
    ax.axhline(2.50, color=GRID, linestyle="--", linewidth=0.95, zorder=1)

    # Subtle target zone highlight at top-right (Label-Free + 1-Pass Operator)
    target_box = FancyBboxPatch(
        (1.54, 2.58),
        0.84,
        0.86,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=SOFT_NAVY,
        edgecolor=NAVY,
        linewidth=1.35,
        zorder=2,
    )
    ax.add_patch(target_box)

    nodes = [
        (
            0.96,
            1.02,
            "s",
            SLATE,
            64,
            "Classical Monte Carlo",
            r"Simulates $N_{\mathrm{MC}}$ noisy paths per $(u_0, \theta)$",
        ),
        (
            1.96,
            1.02,
            "^",
            TEAL,
            78,
            "Classical WCE / Modal PINNs",
            r"Exact It$\hat{\mathrm{o}}$ modes; re-solves $J$ PDEs per query",
        ),
        (
            0.96,
            2.02,
            "D",
            SLATE,
            64,
            "Trajectory Operators (FNO, SDEONet)",
            r"Needs offline MC data & $N_{\mathrm{MC}}$ passes",
        ),
        (
            1.96,
            2.02,
            "v",
            ORANGE,
            78,
            "Pathwise KL + PI-DeepONet",
            r"Wong–Zakai drift bias & $N_{\mathrm{MC}}$ test passes",
        ),
        (
            0.96,
            3.02,
            "P",
            ORANGE,
            82,
            "Supervised Chaos Ops (WCE-NO, gPC)",
            r"1-pass moments, but data-bound & OOD risk",
        ),
        (
            1.96,
            3.02,
            "*",
            NAVY,
            220,
            "PI-WCE-DeepONet (Ours)",
            r"0 MC data $\cdot$ Unbiased It$\hat{\mathrm{o}}$ $\cdot$ 1-pass $(u_0, \theta)$",
        ),
    ]

    for x, y, marker, color, size, title, sub in nodes:
        ax.scatter(
            [x],
            [y + 0.19],
            marker=marker,
            s=size,
            color=color,
            edgecolors=INK,
            linewidths=0.75,
            zorder=5,
        )
        t_size = 12.2 if "Ours" in title else 11.0
        s_size = 9.9 if "Ours" in title else 9.5
        ax.text(
            x,
            y + 0.05,
            title,
            ha="center",
            va="top",
            fontsize=t_size,
            fontweight="bold",
            color=INK,
            zorder=6,
        )
        ax.text(
            x,
            y - 0.13,
            sub,
            ha="center",
            va="top",
            fontsize=s_size,
            color="#1E293B" if "Ours" not in title else INK,
            zorder=6,
        )

    # Unifying arrow 1: Horizontal from Supervised Chaos Ops -> Ours
    ax.annotate(
        "",
        xy=(1.53, 3.21),
        xytext=(1.18, 3.21),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=NAVY, lw=1.6),
        zorder=5,
    )
    ax.text(
        1.34,
        3.27,
        "Lifted WCE\n(0 MC)",
        ha="center",
        va="bottom",
        fontsize=9.1,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none"),
        zorder=6,
    )

    # Unifying arrow 2: Clean right-margin route from Classical WCE -> Ours
    ax.plot([2.33, 2.47, 2.47], [1.05, 1.05, 3.02], color=NAVY, linewidth=1.6, zorder=4)
    ax.annotate(
        "",
        xy=(2.40, 3.02),
        xytext=(2.48, 3.02),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=NAVY, lw=1.6),
        zorder=5,
    )
    ax.text(
        2.56,
        2.03,
        r"Separable 1D operator over $(u_0, \theta)$",
        ha="center",
        va="center",
        rotation=90,
        fontsize=9.6,
        fontweight="bold",
        color=NAVY,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.1)
    ax.spines["bottom"].set_linewidth(1.1)
    ax.tick_params(direction="out", length=4.5, width=1.0)

    ax.set_xticks([0.96, 1.96])
    ax.set_xticklabels(
        [
            "Simulation-Driven\n(Requires Offline MC Data)",
            "Label-Free / Physics-Informed\n(Governing SPDE Only, 0 MC)",
        ],
        fontsize=10.8,
        fontweight="bold",
    )
    ax.set_yticks([1.02, 2.02, 3.02])
    ax.set_yticklabels(
        [
            "Single-Instance Solver\n(1 Fixed $u_0, \\theta$)",
            "Pathwise Operator\n($N_{\\mathrm{MC}}$ Rollouts at Query)",
            "1-Pass Moment Operator\n(Closed-Form $\\mathbb{E}[u], \\mathrm{Var}[u], \\mathrm{Cov}$)",
        ],
        fontsize=10.3,
        fontweight="bold",
    )
    ax.set_xlabel("Training Data Supervision", fontsize=12.0, fontweight="bold", labelpad=8)
    ax.set_ylabel("Generalization & Moment Inference", fontsize=12.0, fontweight="bold", labelpad=8)

    fig.tight_layout()
    _save_fig(fig, out_stem)


def generate_mechanism_figure(out_stem: Path) -> None:
    """Figure 3: Clean 2x2 scientific mechanism plot (frameless external legends, zero clutter)."""
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.8))
    (ax_a, ax_b), (ax_c, ax_d) = axes
    for ax in axes.flat:
        ax.tick_params(direction="in", length=3.8, width=0.9, top=True, right=True)
        for sp in ax.spines.values():
            sp.set_linewidth(0.95)

    # ---------------- Panel (a): Spectral Wick-Hermite Projection ----------------
    rng = np.random.default_rng(7)
    n_t = 128
    t = np.linspace(0.0, 1.0, n_t + 1)
    dt = 1.0 / n_t
    u0_mean = 0.88 - 0.16 * t + 0.08 * np.sin(math.pi * t)
    u1_mode = 0.34 * np.sin(0.85 * math.pi * t)
    u2_mode = 0.14 * (1.0 - np.cos(math.pi * t))

    for idx_p in range(3):
        dw = rng.normal(0.0, math.sqrt(dt), size=n_t)
        w = np.concatenate([[0.0], np.cumsum(dw)])
        path = u0_mean + 0.24 * w
        ax_a.plot(
            t,
            path,
            color=SLATE,
            alpha=0.45,
            lw=0.95,
            label=r"Rough paths $u(\omega)$" if idx_p == 0 else None,
        )

    ax_a.plot(t, u0_mean, color=NAVY, lw=2.2, label=r"$p=0$: $u_{\mathbf{0}}$")
    ax_a.plot(t, u1_mode, color=TEAL, ls="--", lw=1.9, label=r"$p=1$: $u_{\epsilon_m}$")
    ax_a.plot(t, u2_mode, color=ORANGE, ls="-.", lw=1.8, label=r"$p=2$: $u_{\gamma}$")

    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(-0.12, 1.30)
    ax_a.set_xlabel("Time $t$")
    ax_a.set_ylabel("Amplitude")
    ax_a.set_title("(a) Spectral Wick–Hermite Projection", pad=42)
    ax_a.grid(True, linestyle="--", alpha=0.35, color=GRID)
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=8.9,
        columnspacing=1.1,
        handlelength=1.9,
    )
    ax_a.text(
        0.50,
        1.14,
        r"$u \approx \sum_{\alpha} u_{\alpha}(x,t)\,H_{\alpha}(\xi)$ ($\partial_t u(\omega)$ undefined)",
        fontsize=9.2,
        ha="left",
        va="center",
    )

    # ---------------- Panel (b): Lower-Triangular Ito & sg[.] Coupling ----------------
    idx4 = MultiIndexSet(4, 2)
    wtp4 = WickTripleProduct(idx4)
    pairs = sorted(
        set(zip(wtp4.idx_b.tolist(), wtp4.idx_c.tolist()))
        | set(zip(wtp4.idx_a.tolist(), wtp4.idx_c.tolist()))
    )
    t_cols = [p[0] for p in pairs]
    t_rows = [p[1] for p in pairs]
    i_cols = idx4.coupling_source.tolist()
    i_rows = idx4.coupling_target.tolist()

    ax_b.scatter(
        t_cols,
        t_rows,
        s=25,
        color="#E2E8F0",
        edgecolors=SLATE,
        linewidths=0.55,
        label="Feldheim triads",
        zorder=2,
    )
    ax_b.scatter(
        i_cols,
        i_rows,
        s=36,
        marker="s",
        color=NAVY,
        edgecolors=INK,
        linewidths=0.55,
        label=r"It$\hat{\mathrm{o}}$ forcing ($|\gamma|-1$)",
        zorder=3,
    )
    ax_b.plot([0, 14], [0, 14], color=SLATE, ls=":", lw=1.0, zorder=1)
    for pos in (0.5, 4.5):
        ax_b.axvline(pos, color=INK, ls="--", lw=0.75, alpha=0.6)
        ax_b.axhline(pos, color=INK, ls="--", lw=0.75, alpha=0.6)

    ax_b.set_xlim(-0.7, 14.7)
    ax_b.set_ylim(14.7, -0.7)
    ax_b.set_xticks([0, 2.5, 9.5])
    ax_b.set_xticklabels(["$p=0$", "$p=1$", "$p=2$"])
    ax_b.set_yticks([0, 2.5, 9.5])
    ax_b.set_yticklabels(["$p=0$", "$p=1$", "$p=2$"])
    ax_b.set_xlabel(r"Source mode $\beta$")
    ax_b.set_ylabel(r"Target equation $\gamma$")
    ax_b.set_title(r"(b) Triangular It$\hat{\mathrm{o}}$ & $\mathrm{sg}[\cdot]$ Shield ($J=15$)", pad=34)
    ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=8.9,
        columnspacing=1.0,
        handletextpad=0.3,
    )
    ax_b.text(
        10.0,
        2.5,
        "Upper Itô = 0\n(Zero WZ drift)",
        ha="center",
        va="center",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=GRID, lw=0.8),
        zorder=6,
    )
    ax_b.annotate(
        r"$\mathrm{sg}[\cdot]$ shields $\hat{u}_{\mathbf{0}}$",
        xy=(4.8, 0.3),
        xytext=(10.2, 6.4),
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=ORANGE,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=ORANGE, lw=0.75),
        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.3, ls="--"),
        zorder=6,
    )

    # ---------------- Panel (c): Spectral IC Lifting & Scale Equalization ----------------
    t_c = np.linspace(0.0, 1.0, 100)
    mean_c = 0.60 + 0.16 * t_c
    soft_spread = 0.22 + 0.12 * np.sqrt(t_c)
    lift_spread = 0.24 * np.sqrt(t_c)

    ax_c.fill_between(
        t_c,
        mean_c - soft_spread,
        mean_c + soft_spread,
        color=ORANGE,
        alpha=0.16,
        label=r"Soft-IC ($\mathrm{Var}(0)>0$)",
    )
    ax_c.plot(t_c, mean_c, color=ORANGE, ls="--", lw=1.7)
    ax_c.fill_between(
        t_c,
        mean_c - lift_spread,
        mean_c + lift_spread,
        color=NAVY,
        alpha=0.24,
        label=r"Lifted $t\sigma^{|\alpha|}$ ($\mathrm{Var}(0)\equiv 0$)",
    )
    ax_c.plot(t_c, mean_c, color=NAVY, lw=2.1)
    ax_c.scatter([0.0], [mean_c[0]], color=NAVY, edgecolors=INK, s=45, zorder=5)

    ax_c.annotate(
        "",
        xy=(0.015, mean_c[0] + soft_spread[0]),
        xytext=(0.015, mean_c[0] - soft_spread[0]),
        arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.6),
    )
    ax_c.text(
        0.04,
        1.04,
        r"Spurious IC floor $\sim (J-1)\epsilon_{\mathrm{IC}}^2$ at $t=0$",
        ha="left",
        va="center",
        fontsize=8.9,
        color=ORANGE,
        fontweight="bold",
    )
    ax_c.text(
        0.04,
        0.16,
        r"Exact $\mathcal{I}_{N_s}[u_0]$ + rescaled $\widetilde{\mathcal{R}}_{\gamma} = \sigma^{-|\gamma|}\mathcal{R}_{\gamma} = \mathcal{O}(1)$",
        ha="left",
        va="center",
        fontsize=8.9,
        color=NAVY,
        fontweight="bold",
    )

    ax_c.set_xlim(-0.02, 1.0)
    ax_c.set_ylim(0.08, 1.15)
    ax_c.set_xlabel("Time $t$")
    ax_c.set_ylabel(r"Predicted envelope $\hat{u}(x_*, t)$")
    ax_c.set_title(r"(c) Spectral IC Lifting & $\sigma^{|\alpha|}$ Equalization", pad=28)
    ax_c.grid(True, linestyle="--", alpha=0.35, color=GRID)
    ax_c.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        columnspacing=1.1,
        fontsize=8.8,
    )

    # ---------------- Panel (d): Parseval Summation vs 1/Np Dilution ----------------
    orders = np.array([0, 1, 2])
    w_meanpool = np.array([1.0, 1.0 / 15.0, 1.0 / 120.0])
    w_parseval = np.array([1.0, 1.0, 1.0])

    ax_d.semilogy(
        orders,
        w_parseval,
        marker="o",
        ms=7.0,
        color=NAVY,
        lw=2.2,
        label=r"Causal Parseval ($\mathcal{O}(1)$)",
    )
    ax_d.semilogy(
        orders,
        w_meanpool,
        marker="s",
        ms=6.5,
        ls="--",
        color=ORANGE,
        lw=1.9,
        label=r"Mean-Pool ($1/N_p$)",
    )

    ax_d.annotate(
        r"$N_2 = \binom{M+1}{2} \Rightarrow 1/N_2$ collapse",
        xy=(2.0, 1.0 / 120.0),
        xytext=(0.82, 0.0085),
        ha="center",
        va="center",
        fontsize=8.9,
        color=ORANGE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.3),
    )
    ax_d.text(
        1.0,
        1.55,
        r"Isometric $\sum_p \lambda_p \sum_{|\gamma|=p} w_k(t)\,\|\widetilde{\mathcal{R}}_{\gamma}\|^2$",
        ha="center",
        va="bottom",
        fontsize=8.9,
        color=NAVY,
        fontweight="bold",
    )

    ax_d.set_xlim(-0.25, 2.25)
    ax_d.set_ylim(4e-3, 4.2)
    ax_d.set_xticks(orders)
    ax_d.set_xticklabels(
        ["$p=0$\n($N_0=1$)", "$p=1$\n($N_1=M$)", "$p=2$\n($N_2=\\binom{M+1}{2}$)"]
    )
    ax_d.set_ylabel("Per-mode gradient weight (log)")
    ax_d.set_title(r"(d) Causal Parseval Balancing vs. $1/N_p$ Dilution", pad=28)
    ax_d.grid(True, which="major", linestyle="--", alpha=0.35, color=GRID)
    ax_d.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        columnspacing=1.1,
        fontsize=8.8,
    )

    fig.tight_layout(h_pad=1.7, w_pad=1.9)
    _save_fig(fig, out_stem)


def main() -> None:
    fig_dir = Path("paper/figures")
    generate_positioning_figure(fig_dir / "fig0_positioning")
    generate_mechanism_figure(fig_dir / "fig2_mechanism")


if __name__ == "__main__":
    main()
