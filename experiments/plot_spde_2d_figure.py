"""Generate Fig. 10 (fig10_spde_2d.pdf / .png): 2D periodic SPDE fields & OOD noise sweep.

Reads verified results from results/revision/spde_2d_fields.npz and
results/revision/spde_2d_benchmark.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from experiments.generate_positioning_mechanism_figures import _assert_clean_layout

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
        "axes.linewidth": 0.70,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.68,
        "ytick.major.width": 0.68,
        "legend.fontsize": 6.4,
        "legend.frameon": False,
    }
)


def main() -> None:
    fields = np.load("results/revision/spde_2d_fields.npz")
    bench = json.loads(Path("results/revision/spde_2d_benchmark.json").read_text(encoding="utf-8"))
    sweep = bench["sigma_sweep_2d"]

    xg = fields["xg"]
    yg = fields["yg"]
    extent = [float(xg[0]), float(xg[-1]), float(yg[0]), float(yg[-1])]
    mean_pred = fields["ours_mean_T"].T
    mean_mc = fields["mc_mean_T"].T
    var_pred = fields["ours_var_T"].T
    var_mc = fields["mc_var_T"].T
    var_err = np.abs(var_pred - var_mc)

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(7.20, 1.88),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.32]},
    )
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.19, top=0.84, wspace=0.52)

    # Panel (a): OOD Mean field + 10^4-MC contours
    im0 = axes[0].imshow(
        mean_pred, origin="lower", extent=extent, cmap="viridis", aspect="equal", interpolation="bilinear"
    )
    axes[0].contour(xg, yg, mean_mc, levels=4, colors="#FFFFFF", linestyles="--", linewidths=0.7, alpha=0.85)
    axes[0].set_title(r"(a) $\mathbb{E}[\hat{u}(x,y,T)]$ (OOD)")
    axes[0].set_xlabel(r"$x$")
    axes[0].set_ylabel(r"$y$", labelpad=1.5)
    axes[0].set_xticks([0.0, 0.5, 0.9])
    axes[0].set_yticks([0.0, 0.5, 0.9])
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.048, pad=0.04)
    cb0.ax.tick_params(labelsize=6.4, length=2.0, pad=1.5)
    cb0.locator = mpl.ticker.MaxNLocator(4)
    cb0.update_ticks()

    # Panel (b): OOD Variance field + 10^4-MC contours
    im1 = axes[1].imshow(
        var_pred, origin="lower", extent=extent, cmap="cividis", aspect="equal", interpolation="bilinear"
    )
    axes[1].contour(xg, yg, var_mc, levels=4, colors="#FFFFFF", linestyles="--", linewidths=0.7, alpha=0.85)
    axes[1].set_title(r"(b) $\mathrm{Var}[\hat{u}(x,y,T)]$")
    axes[1].set_xlabel(r"$x$")
    axes[1].set_yticks([0.0, 0.5, 0.9])
    axes[1].set_yticklabels([])
    axes[1].set_xticks([0.0, 0.5, 0.9])
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.048, pad=0.04)
    cb1.ax.tick_params(labelsize=6.4, length=2.0, pad=1.5)
    cb1.locator = mpl.ticker.MaxNLocator(4)
    cb1.update_ticks()

    # Panel (c): Pointwise variance error vs. 10^4-path MC
    im2 = axes[2].imshow(
        var_err, origin="lower", extent=extent, cmap="viridis", aspect="equal", interpolation="bilinear"
    )
    axes[2].set_title(r"(c) $|\Delta \mathrm{Var}|$ vs. MC")
    axes[2].set_xlabel(r"$x$")
    axes[2].set_yticks([0.0, 0.5, 0.9])
    axes[2].set_yticklabels([])
    axes[2].set_xticks([0.0, 0.5, 0.9])
    cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.048, pad=0.04)
    cb2.ax.tick_params(labelsize=6.4, length=2.0, pad=1.5)
    cb2.locator = mpl.ticker.MaxNLocator(4)
    cb2.update_ticks()

    # Panel (d): Continuous 2D noise sweep vs. Exact 2D WCE
    ax4 = axes[3]
    ax4.set_box_aspect(0.76)
    sigs = np.array(sweep["sigmas"], dtype=float)
    m_sw = sweep["models"]
    ax4.axvspan(0.25, 0.415, color="#E2E8F0", alpha=0.55, zorder=0)
    ax4.axvline(0.25, ymin=0.0, ymax=0.58, color="#475569", ls=":", lw=0.85, zorder=1)
    ax4.semilogy(
        sigs,
        m_sw["wce_no_2d"]["rel_l2_var_vs_wce"],
        "D:",
        color="#666666",
        mfc="none",
        lw=1.1,
        ms=3.5,
        label="WCE-NO (Modal)",
        zorder=2,
    )
    ax4.semilogy(
        sigs,
        m_sw["wce_no_moment_2d"]["rel_l2_var_vs_wce"],
        "^-.",
        color="#D55E00",
        lw=1.25,
        ms=3.9,
        label="WCE-NO (Moment)",
        zorder=3,
    )
    ax4.semilogy(
        sigs,
        m_sw["soft_ic_2d"]["rel_l2_var_vs_wce"],
        "s--",
        color="#E69F00",
        lw=1.25,
        ms=3.5,
        label="Soft-IC 2D",
        zorder=4,
    )
    ax4.semilogy(
        sigs,
        m_sw["pi_wce_2d"]["rel_l2_var_vs_wce"],
        "o-",
        color="#0072B2",
        lw=1.75,
        ms=4.1,
        label="PI-WCE 2D (Ours)",
        zorder=5,
    )
    ax4.text(0.33, 0.036, "OOD", ha="center", va="bottom", fontsize=6.5, color="#000000")
    ax4.set_title(r"(d) 2D Noise Extrapolation")
    ax4.set_xlabel(r"Noise intensity $\sigma$")
    ax4.set_ylabel(r"$\mathrm{RelL}_2(\mathrm{Var})$ vs. WCE", labelpad=1.5)
    ax4.set_xlim(0.088, 0.415)
    ax4.set_ylim(0.030, 480.0)
    ax4.set_xticks([0.10, 0.25, 0.40])
    ax4.set_yticks([0.1, 1.0, 10.0, 100.0])
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.grid(True, which="major", ls="--", lw=0.4, alpha=0.4)
    ax4.legend(
        loc="upper right",
        bbox_to_anchor=(1.01, 1.02),
        ncol=1,
        fontsize=6.0,
        handlelength=1.45,
        borderpad=0.08,
        labelspacing=0.14,
    )

    _assert_clean_layout(fig, "fig10_spde_2d")
    out_pdf = Path("paper/figures/fig10_spde_2d.pdf")
    out_png = Path("paper/figures/fig10_spde_2d.png")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
