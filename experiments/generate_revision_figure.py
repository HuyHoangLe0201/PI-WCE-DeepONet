"""Generate Fig. 8: Broad Operator Generalization, Modal Attribution & High-J AD Scaling.

Reads verified JSON outputs from:
- results/revision/broad_operator_generalization.json
- results/revision/table3_classical_floor_and_modal.json
- results/revision/diagnostics_gram_val_baselines_hardware.json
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
        "font.size": 7.5,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.titlecolor": "#000000",
        "axes.edgecolor": "#000000",
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.2,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.72,
        "ytick.major.width": 0.72,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "axes.linewidth": 0.75,
        "grid.color": "#CBD5E1",
        "grid.alpha": 0.45,
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
    }
)

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_BLACK = "#000000"
C_GRAY = "#64748B"


def _style_box(ax: plt.Axes, grid_axis: str | None = "both") -> None:
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#000000")
        ax.spines[sp].set_linewidth(0.88)
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True, colors="#000000")
    if grid_axis is not None:
        ax.grid(True, axis=grid_axis, zorder=0)
    else:
        ax.grid(False)


def generate_revision_figure(fig_dir: Path) -> None:
    """Create 2x2 JCP diagnostic figure for peer-review generalization & scalability."""
    gen_data = json.loads(Path("results/revision/broad_operator_generalization.json").read_text(encoding="utf-8"))
    modal_data = json.loads(Path("results/revision/table3_classical_floor_and_modal.json").read_text(encoding="utf-8"))
    diag_data = json.loads(Path("results/revision/diagnostics_gram_val_baselines_hardware.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(6.80, 4.55))

    # ==================== (a) Continuous sigma-OOD Extrapolation ====================
    ax = axes[0, 0]
    b_sw = gen_data["sigma_sweep"]["burgers"]
    a_sw = gen_data["sigma_sweep"]["allen_cahn"]
    sigs = np.array([r["sigma"] for r in b_sw])

    b_v3_m = 100.0 * np.array([r["v3_vs_mc_var"]["mean"] for r in b_sw])
    b_v3_s = 100.0 * np.array([r["v3_vs_mc_var"]["std"] for r in b_sw])
    b_wce = 100.0 * np.array([r["wce_vs_mc_var"] for r in b_sw])

    a_v3_m = 100.0 * np.array([r["v3_vs_mc_var"]["mean"] for r in a_sw])
    a_v3_s = 100.0 * np.array([r["v3_vs_mc_var"]["std"] for r in a_sw])
    a_wce = 100.0 * np.array([r["wce_vs_mc_var"] for r in a_sw])

    ax.axvspan(0.08, 0.20, color="#EFF6FF", alpha=0.85, zorder=0)
    ax.axvline(0.20, color=C_BLACK, ls=":", lw=0.85, zorder=2)
    ax.text(0.145, 35.5, r"Train $\sigma$", ha="center", va="top", fontsize=6.5, color=C_BLACK)
    ax.text(0.275, 35.5, "OOD (+75%)", ha="center", va="top", fontsize=6.5, fontweight="bold", color=C_BLACK)

    ax.fill_between(sigs, b_v3_m - b_v3_s, b_v3_m + b_v3_s, color=C_ORANGE, alpha=0.18, zorder=2)
    ax.plot(sigs, b_v3_m, "o-", color=C_ORANGE, lw=1.35, ms=3.4, label="Burgers, three-tier (full-grid)", zorder=4)
    ax.plot(sigs, b_wce, "o--", color=C_GRAY, lw=1.05, ms=2.8, mfc="white", label="Burgers WCE ref. gap", zorder=3)

    ax.fill_between(sigs, a_v3_m - a_v3_s, a_v3_m + a_v3_s, color=C_BLUE, alpha=0.18, zorder=2)
    ax.plot(sigs, a_v3_m, "s-", color=C_BLUE, lw=1.35, ms=3.2, label="Allen\u2013Cahn, three-tier (full-grid)", zorder=4)
    ax.plot(sigs, a_wce, "s--", color=C_TEAL, lw=1.05, ms=2.8, mfc="white", label="Allen\u2013Cahn WCE ref. gap", zorder=3)

    ax.set_xlim(0.085, 0.365)
    ax.set_ylim(0.0, 38.0)
    ax.set_xticks([0.10, 0.15, 0.20, 0.25, 0.30, 0.35])
    ax.set_xlabel(r"Noise intensity $\sigma$")
    ax.set_ylabel(r"$\mathrm{RelL}_2(\mathrm{Var}[u])$ vs. MC (%)")
    ax.set_title(r"(a) $\sigma$-Extrapolation ($\sigma \in [0.10, 0.35]$)", pad=28)
    _style_box(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=6.5, columnspacing=0.65, handletextpad=0.30, labelspacing=0.18)

    # ==================== (b) Broad IC & Physical Parameter Generalization ====================
    ax = axes[0, 1]
    labels_b = [
        "Std. 20\n(In-Dist)",
        "Std. 20\n(OOD $\\sigma$)",
        "Gauss\nPulse",
        "High\n$\\nu,\\varepsilon$ OOD",
        "Low\n$\\nu,\\varepsilon$ OOD",
    ]
    m_20 = gen_data["multi_ic_20"]
    oof = gen_data["out_of_family_ics"]
    p_bur = {r["regime"]: r for r in gen_data["physical_param_ood"]["burgers"]}
    p_ac = {r["regime"]: r for r in gen_data["physical_param_ood"]["allen_cahn"]}

    bur_var = 100.0 * np.array([
        m_20["burgers_indist"]["var_rel_l2_vs_wce"]["mean"],
        m_20["burgers_ood"]["var_rel_l2_vs_wce"]["mean"],
        oof["burgers_pulse_indist"]["var_rel_l2_vs_wce"]["mean"],
        p_bur["nu_high_ood"]["v3_vs_wce_var"]["mean"],
        p_bur["nu_low_ood"]["v3_vs_wce_var"]["mean"],
    ])
    ac_var = 100.0 * np.array([
        m_20["allen_cahn_indist"]["var_rel_l2_vs_wce"]["mean"],
        m_20["allen_cahn_ood"]["var_rel_l2_vs_wce"]["mean"],
        oof["allen_cahn_pulse_indist"]["var_rel_l2_vs_wce"]["mean"],
        p_ac["eps_high_ood"]["v3_vs_wce_var"]["mean"],
        p_ac["eps_low_ood"]["v3_vs_wce_var"]["mean"],
    ])
    bur_mean = 100.0 * np.array([
        m_20["burgers_indist"]["mean_rel_l2_vs_wce"]["mean"],
        m_20["burgers_ood"]["mean_rel_l2_vs_wce"]["mean"],
        oof["burgers_pulse_indist"]["mean_rel_l2_vs_wce"]["mean"],
        p_bur["nu_high_ood"]["v3_vs_wce_mean"]["mean"],
        p_bur["nu_low_ood"]["v3_vs_wce_mean"]["mean"],
    ])
    ac_mean = 100.0 * np.array([
        m_20["allen_cahn_indist"]["mean_rel_l2_vs_wce"]["mean"],
        m_20["allen_cahn_ood"]["mean_rel_l2_vs_wce"]["mean"],
        oof["allen_cahn_pulse_indist"]["mean_rel_l2_vs_wce"]["mean"],
        p_ac["eps_high_ood"]["v3_vs_wce_mean"]["mean"],
        p_ac["eps_low_ood"]["v3_vs_wce_mean"]["mean"],
    ])

    xx_b = np.arange(len(labels_b))
    ax.plot(xx_b, bur_var, "o-", color=C_ORANGE, lw=1.35, ms=3.6, label="Burgers Var")
    ax.plot(xx_b, bur_mean, "o--", color=C_ORANGE, lw=1.00, ms=2.8, mfc="white", label="Burgers Mean")
    ax.plot(xx_b, ac_var, "s-", color=C_BLUE, lw=1.35, ms=3.4, label="Allen\u2013Cahn Var")
    ax.plot(xx_b, ac_mean, "s--", color=C_BLUE, lw=1.00, ms=2.8, mfc="white", label="Allen\u2013Cahn Mean")

    ax.annotate("Steeper shock\nOOD (56.6%)", xy=(4.0, bur_var[4]), xytext=(2.35, 36.0),
                arrowprops=dict(arrowstyle="->", color=C_BLACK, lw=0.75),
                fontsize=6.5, fontweight="bold", ha="center", color=C_BLACK)

    ax.set_xticks(xx_b)
    ax.set_xticklabels(labels_b, fontsize=6.5)
    ax.set_xlim(-0.35, 4.35)
    ax.set_ylim(-2.0, 68.0)
    ax.set_ylabel(r"$\mathrm{RelL}_2$ vs. WCE (%)")
    ax.set_title("(b) Broad IC & Physical-Parameter OOD", pad=28)
    _style_box(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=6.5, columnspacing=0.65, handletextpad=0.30, labelspacing=0.18)

    # ==================== (c) Per-Order Modal Error Attribution ====================
    ax = axes[1, 0]
    cats = ["Order 0\n($p=0$)", "Order 1\n($p=1$)", "Order 2\n($p=2$)", "Total Var\n($|\\alpha|\\geq 1$)"]
    b_id = modal_data["burgers"]["In-Dist"]["v3_agg"]
    b_ood = modal_data["burgers"]["OOD"]["v3_agg"]
    a_id = modal_data["allen_cahn"]["In-Dist"]["v3_agg"]
    a_ood = modal_data["allen_cahn"]["OOD"]["v3_agg"]

    vals_c = {
        "Burgers In-Dist": 100.0 * np.array([b_id["vs_wce_p0_full"]["mean"], b_id["vs_wce_p1_full"]["mean"], b_id["vs_wce_p2_full"]["mean"], b_id["vs_wce_var_full"]["mean"]]),
        "Burgers OOD": 100.0 * np.array([b_ood["vs_wce_p0_full"]["mean"], b_ood["vs_wce_p1_full"]["mean"], b_ood["vs_wce_p2_full"]["mean"], b_ood["vs_wce_var_full"]["mean"]]),
        "Allen\u2013Cahn In-Dist": 100.0 * np.array([a_id["vs_wce_p0_full"]["mean"], a_id["vs_wce_p1_full"]["mean"], a_id["vs_wce_p2_full"]["mean"], a_id["vs_wce_var_full"]["mean"]]),
        "Allen\u2013Cahn OOD": 100.0 * np.array([a_ood["vs_wce_p0_full"]["mean"], a_ood["vs_wce_p1_full"]["mean"], a_ood["vs_wce_p2_full"]["mean"], a_ood["vs_wce_var_full"]["mean"]]),
    }
    xc = np.arange(len(cats))
    w = 0.19
    specs_c = [
        ("Burgers In-Dist", -1.5 * w, C_ORANGE, "//"),
        ("Burgers OOD", -0.5 * w, "#9A3412", None),
        ("Allen\u2013Cahn In-Dist", 0.5 * w, C_BLUE, "//"),
        ("Allen\u2013Cahn OOD", 1.5 * w, C_TEAL, None),
    ]
    for lbl, dx_w, col, hat in specs_c:
        ax.bar(xc + dx_w, vals_c[lbl], width=w, color=col, edgecolor=C_BLACK, linewidth=0.55, hatch=hat, alpha=0.88, label=lbl, zorder=3)

    ax.annotate(r"$p=2$ term. share (OOD):" + "\nBurgers 16.1% vs.\nAllen\u2013Cahn 2.2%", xy=(2.0 - 0.5 * w, vals_c["Burgers OOD"][2]),
                xytext=(0.72, 19.8), arrowprops=dict(arrowstyle="->", color=C_BLACK, lw=0.75),
                fontsize=6.5, fontweight="bold", ha="center", color=C_BLACK)

    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=6.6)
    ax.set_ylim(0.0, 39.0)
    ax.set_ylabel(r"$\mathrm{RelL}_2$ vs. WCE (%)")
    ax.set_title("(c) Per-Order Modal Error Breakdown", pad=28)
    _style_box(ax, grid_axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=6.5, columnspacing=0.55, handletextpad=0.25, labelspacing=0.18)

    # ==================== (d) Post-Warmup AD Scaling up to J=560 (r >= J) ====================
    ax = axes[1, 1]
    sc_rows = diag_data["cpu_steady_state_scaling_r_ge_J"]
    j_arr = np.array([r["J"] for r in sc_rows], dtype=float)
    sep_ms = np.array([r["sep_steady_ms"] for r in sc_rows], dtype=float)
    jvp_ms = np.array([r["trunk_jvp_only_ms"] for r in sc_rows], dtype=float)
    mono_ms = np.array([r["mono_steady_ms"] for r in sc_rows], dtype=float)

    ax.loglog(j_arr, mono_ms, "s-", color=C_ORANGE, lw=1.35, ms=3.6, label="Monolithic Rev. AD", zorder=4)
    ax.loglog(j_arr, sep_ms, "o-", color=C_BLUE, lw=1.35, ms=3.6, label=r"Separable Total ($r=\max(128,J)$)", zorder=4)
    ax.loglog(j_arr, jvp_ms, "^--", color=C_TEAL, lw=1.20, ms=3.4, label=r"1D Trunk $\mathtt{jvp}$ Only", zorder=4)
    ax.fill_between(j_arr, sep_ms, mono_ms, color=C_BLUE, alpha=0.09, zorder=1)

    ax.annotate(r"$29.8\times$ ratio" + "\n" + r"($J=560, r=560$)", xy=(560.0, sep_ms[-1]), xytext=(85.0, 1.0e4),
                arrowprops=dict(arrowstyle="->", color=C_BLACK, lw=0.75),
                fontsize=6.5, fontweight="bold", ha="center", color=C_BLACK)

    ax.set_xlim(11.0, 780.0)
    ax.set_ylim(25.0, 4.5e5)
    ax.set_xticks(j_arr)
    ax.set_xticklabels([str(int(v)) for v in j_arr], fontsize=6.6)
    ax.set_yticks([1e2, 1e3, 1e4, 1e5])
    ax.minorticks_off()
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel(r"Chaos cardinality $J$ ($r = \max(128, J)$)")
    ax.set_ylabel("CPU latency (ms)")
    ax.set_title(r"(d) Steady-State AD Scaling to $J=560$", pad=28)
    _style_box(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=6.5, columnspacing=0.50, handletextpad=0.25, labelspacing=0.18)

    fig.tight_layout(w_pad=1.5, h_pad=1.8)
    out_stem = fig_dir / "fig8_generalization_diagnostics"
    _assert_clean_layout(fig, out_stem.name)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out_stem}.pdf and {out_stem}.png")


if __name__ == "__main__":
    generate_revision_figure(Path("paper/figures"))
