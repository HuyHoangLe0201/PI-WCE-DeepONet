"""Generate high-visibility JCP comparison figure: PI-WCE-DeepONet vs Ref vs 10 Baselines."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from experiments.generate_positioning_mechanism_figures import _assert_clean_layout

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 7.4,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.titlecolor": "#000000",
        "axes.edgecolor": "#000000",
        "axes.titlesize": 7.6,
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
        "axes.linewidth": 0.75,
        "grid.color": "#CBD5E1",
        "grid.alpha": 0.40,
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
    }
)

# Maximally distinct 12-curve palette scaled cleanly for 6.80 in JCP canvas:
STYLE_MAP: List[Tuple[str, str, Dict]] = [
    (
        "pi_wce_ours",
        "PI-WCE-DeepONet (Ours)",
        {
            "color": "#E60026",
            "lw": 1.55,
            "ls": "--",
            "marker": "o",
            "markevery": (0, 5),
            "ms": 3.0,
            "mfc": "#FFFFFF",
            "mew": 0.90,
            "zorder": 29,
        },
    ),
    (
        "wce_no",
        "WCE-NO (Supervised)",
        {"color": "#FF6B00", "lw": 0.95, "ls": (0, (6, 2, 1.5, 2)), "marker": "^", "markevery": (1, 6), "ms": 2.6, "mec": "#FFFFFF", "mew": 0.35, "zorder": 21},
    ),
    (
        "kl_pi_deeponet",
        "KL-PI-DeepONet",
        {"color": "#7B2CBF", "lw": 0.95, "ls": (0, (1.5, 1.5)), "marker": "s", "markevery": (2, 6), "ms": 2.4, "mec": "#FFFFFF", "mew": 0.35, "zorder": 20},
    ),
    (
        "fno_2d",
        "FNO-2D (Supervised)",
        {"color": "#00B4D8", "lw": 0.95, "ls": (0, (8, 2)), "marker": "D", "markevery": (3, 6), "ms": 2.4, "mec": "#FFFFFF", "mew": 0.35, "zorder": 19},
    ),
    (
        "pi_wce_meanpool",
        "PI-WCE (Mean-Pool)",
        {"color": "#15803D", "lw": 0.90, "ls": "-", "marker": "v", "markevery": (4, 6), "ms": 2.6, "mec": "#FFFFFF", "mew": 0.35, "zorder": 15},
    ),
    (
        "pi_wce_softic",
        "PI-WCE (Soft-IC)",
        {"color": "#EAB308", "lw": 0.95, "ls": (0, (4, 2)), "marker": "P", "markevery": (5, 6), "ms": 2.6, "mec": "#000000", "mew": 0.35, "zorder": 14},
    ),
    (
        "wce_p1",
        r"Truncated WCE ($P=1$)",
        {"color": "#1D4ED8", "lw": 0.90, "ls": (0, (3, 1.5, 1, 1.5, 1, 1.5)), "marker": "<", "markevery": (0, 6), "ms": 2.6, "mec": "#FFFFFF", "mew": 0.35, "zorder": 13},
    ),
    (
        "vanilla_deeponet",
        "Vanilla DeepONet",
        {"color": "#78350F", "lw": 0.90, "ls": ":", "marker": "X", "markevery": (1, 6), "ms": 2.6, "mec": "#FFFFFF", "mew": 0.35, "zorder": 12},
    ),
    (
        "sdeonet",
        "SDEONet (Pathwise)",
        {"color": "#65A30D", "lw": 0.90, "ls": (0, (5, 1.5, 1, 1.5)), "marker": ">", "markevery": (2, 6), "ms": 2.6, "mec": "#FFFFFF", "mew": 0.35, "zorder": 11},
    ),
    (
        "gpc_deeponet",
        "gPC-DeepONet",
        {"color": "#EC4899", "lw": 0.90, "ls": (0, (2, 1.5)), "marker": "*", "markevery": (3, 6), "ms": 3.0, "mec": "#FFFFFF", "mew": 0.35, "zorder": 10},
    ),
    (
        "meanfield_pi",
        "Mean-Field PI-DeepONet",
        {"color": "#475569", "lw": 0.90, "ls": (0, (10, 2, 2, 2)), "marker": "h", "markevery": (4, 6), "ms": 2.6, "mec": "#FFFFFF", "mew": 0.35, "zorder": 9},
    ),
]


def _style_ax(ax: plt.Axes) -> None:
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#000000")
        ax.spines[sp].set_linewidth(0.85)
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True, colors="#000000")
    ax.grid(True, axis="both")


def _plot_panel(
    ax: plt.Axes,
    data: np.lib.npyio.NpzFile,
    key_suffix: str,
    title: str,
    ylabel: str,
    ylim: Tuple[float, float] | None = None,
    collect_handles: bool = False,
) -> Tuple[List, List[str]]:
    x = data["x_eval"]
    ref = data[key_suffix]
    handles, labels = [], []

    (h_ref,) = ax.plot(
        x, ref, color="#000000", lw=1.65, ls="-", label="Reference (MC)", zorder=30
    )
    if collect_handles:
        handles.append(h_ref)
        labels.append("Reference (MC)")

    cwce_key = f"classical_wce__{key_suffix.replace('_ref_T', '_T')}"
    if cwce_key in data:
        ax.plot(
            x,
            data[cwce_key],
            color="#64748B",
            lw=1.20,
            ls=(0, (5, 2)),
            label="Classical WCE (same truncation)",
            zorder=28,
        )

    for slug, label, kw in STYLE_MAP:
        arr_key = f"{slug}__{key_suffix.replace('_ref_T', '_T')}"
        if arr_key not in data:
            continue
        (h,) = ax.plot(x, data[arr_key], label=label, **kw)
        if collect_handles:
            handles.append(h)
            labels.append(label)

    ax.set_title(title, pad=5)
    ax.set_xlabel(r"Spatial coordinate $x$")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0.0, 1.0)
    if ylim is not None:
        ax.set_ylim(*ylim)
        ax.set_yticks([yt for yt in ax.get_yticks() if ylim[0] <= yt <= ylim[1]])
    _style_ax(ax)
    return handles, labels


def _compute_mean_ylim(data: np.lib.npyio.NpzFile) -> Tuple[float, float]:
    core = [data["mean_ref_T"], data["pi_wce_ours__mean_T"]]
    if "classical_wce__mean_T" in data:
        core.append(data["classical_wce__mean_T"])
    extras = [data[f"{slug}__mean_T"] for slug, _, _ in STYLE_MAP if f"{slug}__mean_T" in data]
    core_arr = np.concatenate(core)
    all_arr = np.concatenate(core + extras)
    lo = min(float(core_arr.min()), float(np.percentile(all_arr, 5)))
    hi = max(float(core_arr.max()), float(np.percentile(all_arr, 95)))
    span = max(hi - lo, 0.1)
    return lo - 0.14 * span, hi + 0.14 * span


def _compute_var_ylim(data: np.lib.npyio.NpzFile, pad_top: float = 1.16) -> Tuple[float, float]:
    ref = data["var_ref_T"]
    ours = data["pi_wce_ours__var_T"]
    hi = max(float(ref.max()), float(ours.max()))
    if "classical_wce__var_T" in data:
        hi = max(hi, float(data["classical_wce__var_T"].max()))
    hi = max(hi * pad_top, 1e-3)
    return -0.04 * hi, hi


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot high-visibility 10-baseline figure.")
    parser.add_argument("--data-dir", type=str, default="results/baseline_suite_gpu")
    parser.add_argument("--out-dir", type=str, default="paper/figures")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adv = np.load(data_dir / "responses_advdiff.npz")
    bur = np.load(data_dir / "responses_burgers.npz")

    fig = plt.figure(figsize=(6.80, 3.10))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.64,
        wspace=0.25,
        top=0.79,
        bottom=0.135,
        left=0.088,
        right=0.985,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    handles, labels = _plot_panel(
        ax_a,
        adv,
        "mean_ref_T",
        r"(a) Adv.–Diff. ($v=0.6,\, \nu=0.05,\, \sigma=0.20$): $\mathbb{E}[u(x, T)]$",
        r"$\mathbb{E}[u(x, T)]$",
        ylim=_compute_mean_ylim(adv),
        collect_handles=True,
    )
    _plot_panel(
        ax_b,
        adv,
        "var_ref_T",
        r"(b) Adv.–Diff.: Variance $\mathrm{Var}[u(x, T)]$",
        r"$\mathrm{Var}[u(x, T)]$",
        ylim=_compute_var_ylim(adv, pad_top=1.15),
    )
    _plot_panel(
        ax_c,
        bur,
        "mean_ref_T",
        r"(c) Burgers OOD ($\nu=0.03,\, \sigma=0.30$): $\mathbb{E}[u(x, T)]$",
        r"$\mathbb{E}[u(x, T)]$",
        ylim=_compute_mean_ylim(bur),
    )
    # Focus main Burgers variance axis on Reference & Ours core with dynamic upper margin,
    # while upper-right inset shows the full OOD blow-up of supervised baselines!
    _plot_panel(
        ax_d,
        bur,
        "var_ref_T",
        r"(d) Burgers OOD: $\mathrm{Var}[u(x, T)]$ (Zoomed Core)",
        r"$\mathrm{Var}[u(x, T)]$",
        ylim=_compute_var_ylim(bur, pad_top=1.38),
    )
    ins_bg = Rectangle(
        (0.530, 0.548),
        0.467,
        0.449,
        transform=ax_d.transAxes,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        linewidth=0.55,
        zorder=34,
        clip_on=True,
    )
    ax_d.add_patch(ins_bg)
    for sp in ax_d.spines.values():
        sp.set_zorder(45)
    ax_ins = ax_d.inset_axes([0.598, 0.608, 0.374, 0.356], zorder=35)
    ax_ins.patch.set_facecolor("#FFFFFF")
    ax_ins.patch.set_alpha(1.0)
    x_b = bur["x_eval"]
    max_all_bur = float(bur["var_ref_T"].max())
    ax_ins.plot(x_b, bur["var_ref_T"], color="#000000", lw=1.35)
    if "classical_wce__var_T" in bur:
        max_all_bur = max(max_all_bur, float(bur["classical_wce__var_T"].max()))
        ax_ins.plot(
            x_b,
            bur["classical_wce__var_T"],
            color="#64748B",
            lw=1.15,
            ls=(0, (5, 2)),
            zorder=28,
        )
    for slug, _, kw in STYLE_MAP:
        k = f"{slug}__var_T"
        if k in bur:
            max_all_bur = max(max_all_bur, float(bur[k].max()))
            kw_ins = {**kw, "lw": max(0.70, kw["lw"] * 0.55)}
            for mk in ("marker", "markevery", "ms", "mfc", "mew", "mec"):
                kw_ins.pop(mk, None)
            ax_ins.plot(x_b, bur[k], **kw_ins)
    ax_ins.set_xlim(0.0, 1.0)
    ax_ins.set_ylim(0.0, max(0.25, max_all_bur * 1.48))
    ax_ins.text(
        0.50,
        0.94,
        "Full Scale (OOD Blow-up)",
        transform=ax_ins.transAxes,
        ha="center",
        va="top",
        fontsize=6.4,
        fontweight="bold",
        color="#000000",
        bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.92),
        zorder=40,
    )
    ax_ins.set_xticks([0.0, 0.5, 1.0])
    ax_ins.set_xticklabels(["0", "0.5", "1"])
    ax_ins.set_yticks([0.1, 0.3])
    ax_ins.tick_params(labelsize=6.4, direction="in", top=True, right=True)
    for lbl in ax_ins.get_xticklabels() + ax_ins.get_yticklabels():
        lbl.set_bbox(dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.96))
    ax_ins.grid(True, alpha=0.3)

    if "classical_wce__mean_T" in bur or "classical_wce__mean_T" in adv:
        h_cwce = Line2D([0], [0], color="#64748B", lw=1.20, ls=(0, (5, 2)))
        handles.insert(1, h_cwce)
        labels.insert(1, "Classical WCE (same truncation)")

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.995),
        ncol=4,
        frameon=False,
        fontsize=6.4,
        columnspacing=0.75,
        handlelength=1.8,
        handletextpad=0.35,
        labelspacing=0.22,
    )

    pdf_path = out_dir / "fig7_10baselines_comparison.pdf"
    png_path = out_dir / "fig7_10baselines_comparison.png"
    _assert_clean_layout(fig, "fig7_10baselines_comparison")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
