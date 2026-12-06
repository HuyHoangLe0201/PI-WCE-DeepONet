"""Generate publication-grade Positioning (Fig. 1) and Mechanism (Fig. 3) vector figures.

Follows exact 1:1 column sizing (<= 7.20 in wide), Times New Roman + STIX math in pure
black (#000000), TrueType PDF embedding (pdf.fonttype = 42), Okabe-Ito colorblind-safe
encodings, and dual PDF + 300-DPI PNG output for visual inspection.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import torch

from experiments.benchmark_classical_wce_breakeven import solve_classical_wce_burgers
from experiments.run_10baselines_suite import _normalize_burgers_theta
from experiments.run_kaggle_v3_suite import build_v3_model
from src.utils import load_config
from src.wce import MultiIndexSet, WickTripleProduct

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.titlecolor": "#000000",
        "axes.edgecolor": "#000000",
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "legend.fontsize": 7.0,
        "legend.frameon": False,
        "axes.linewidth": 0.80,
        "grid.color": "#CBD5E1",
        "grid.alpha": 0.45,
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
    }
)

C_BLUE = "#0072B2"
C_VERM = "#E60026"
C_TEAL = "#009E73"
C_ORANGE = "#D55E00"
C_SLATE = "#475569"
C_BLACK = "#000000"


def _style_boxed(ax: plt.Axes, top: bool = False, right: bool = False) -> None:
    ax.spines["top"].set_visible(top)
    ax.spines["right"].set_visible(right)
    for sp in ("left", "bottom", "top", "right"):
        if ax.spines[sp].get_visible():
            ax.spines[sp].set_color(C_BLACK)
            ax.spines[sp].set_linewidth(0.80)
    ax.tick_params(axis="both", which="both", direction="in", top=top, right=right, colors=C_BLACK)
    ax.grid(True, axis="both", zorder=0)


def make_fig0_positioning(out_dir: Path) -> None:
    """Positioning figure: (a) 2D Methodological Landscape & (b) Burgers OOD Accuracy-Latency Frontier."""
    m10 = json.loads(Path("results/baseline_suite_gpu/metrics_10baselines.json").read_text(encoding="utf-8"))
    be = json.loads(Path("results/q1/classical_wce_breakeven_v3.json").read_text(encoding="utf-8"))
    bur_npz = np.load("results/baseline_suite_gpu/responses_burgers.npz")
    cwce_var_T = float(
        np.linalg.norm(bur_npz["classical_wce__var_T"] - bur_npz["var_ref_T"])
        / np.linalg.norm(bur_npz["var_ref_T"])
    )
    ours_var_T = float(
        np.linalg.norm(bur_npz["pi_wce_ours__var_T"] - bur_npz["var_ref_T"])
        / np.linalg.norm(bur_npz["var_ref_T"])
    )

    fig = plt.figure(figsize=(7.20, 3.35))
    gs = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.05, 1.05],
        wspace=0.25,
        left=0.055,
        right=0.985,
        top=0.88,
        bottom=0.145,
    )

    # ---------- Panel (a): Methodological Landscape Quadrant ----------
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([0.24, 0.76])
    ax.set_xticklabels(["Single-Instance / MC Test", "1-Pass Parametric Operator"], fontsize=7.3)
    ax.set_yticks([0.25, 0.75])
    ax.set_yticklabels(
        ["Data-Heavy or\nPathwise Biased", "Label-Free &\nExact Itô"],
        fontsize=7.2,
        rotation=90,
        va="center",
        ha="center",
    )
    ax.tick_params(axis="y", pad=9)
    ax.set_xlabel("Query-Time Inference Regime", labelpad=4)
    ax.set_ylabel("")
    ax.set_title("(a) Methodological Positioning for White-Noise SPDEs", pad=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_linewidth(0.80)
    ax.spines["bottom"].set_linewidth(0.80)
    ax.tick_params(length=0)

    ax.axvline(0.50, color="#94A3B8", ls="--", lw=0.8, zorder=1)
    ax.axhline(0.50, color="#94A3B8", ls="--", lw=0.8, zorder=1)

    target_bg = FancyBboxPatch(
        (0.515, 0.515),
        0.470,
        0.465,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor="#EFF6FF",
        edgecolor="none",
        zorder=0,
    )
    ax.add_patch(target_bg)

    cards = [
        (
            0.03,
            0.04,
            0.44,
            0.42,
            "#F8FAFC",
            "#64748B",
            0.9,
            "Supervised Operators",
            "WCE-NO, FNO-2D, SDEONet\n• 1-pass query at test time\n• Needs 8,000 MC paths\n• OOD $\\sigma$ variance blow-up",
        ),
        (
            0.03,
            0.54,
            0.44,
            0.42,
            "#F8FAFC",
            "#64748B",
            0.9,
            "Intrusive WCE / Modal PINN",
            "Classical WCE, DO/BO PINNs\n• 0 MC labels, unbiased Itô\n• Re-solves $J$ PDEs per query\n  (7.68 s / query on CPU)",
        ),
        (
            0.53,
            0.04,
            0.44,
            0.42,
            "#F8FAFC",
            "#64748B",
            0.9,
            "Pathwise PI Operators",
            "KL + PI-DeepONet\n• 0 MC labels & operator map\n• Wong–Zakai drift & $\\mathcal{O}(M/LT)$\n• Needs 256–500 MC passes",
        ),
        (
            0.53,
            0.54,
            0.44,
            0.42,
            "#FFFFFF",
            C_VERM,
            1.6,
            "PI-WCE-DeepONet (Ours)",
            "• 0 MC labels (WCE propagator)\n• Unbiased Itô + $\\sigma^{|\\alpha|}$ lifting\n• 1-pass $\\mathbb{E}, \\mathrm{Var}, \\mathrm{Cov}$ via jvp\n• Robust OOD $\\sigma$ extrapolation",
        ),
    ]

    for x0, y0, w, h, fc, ec, lw, head, body in cards:
        box = FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0.01,rounding_size=0.025",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=3,
        )
        ax.add_patch(box)
        ax.text(
            x0 + w / 2,
            y0 + h - 0.042,
            head,
            ha="center",
            va="top",
            fontsize=7.35,
            fontweight="bold",
            color=C_BLACK,
            zorder=4,
        )
        ax.text(
            x0 + 0.024,
            y0 + h - 0.125,
            body,
            ha="left",
            va="top",
            fontsize=6.35,
            linespacing=1.24,
            color=C_BLACK,
            zorder=4,
        )

    ax.add_patch(
        FancyArrowPatch(
            (0.47, 0.75),
            (0.528, 0.75),
            arrowstyle="-|>",
            mutation_scale=8.5,
            lw=1.1,
            color=C_BLUE,
            zorder=5,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (0.75, 0.46),
            (0.75, 0.536),
            arrowstyle="-|>",
            mutation_scale=8.5,
            lw=1.1,
            color=C_BLUE,
            zorder=5,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (0.46, 0.45),
            (0.535, 0.55),
            arrowstyle="-|>",
            mutation_scale=8.5,
            lw=1.0,
            ls="--",
            color=C_TEAL,
            zorder=5,
        )
    )

    # ---------- Panel (b): Burgers OOD Accuracy-Latency Frontier ----------
    ax_b = fig.add_subplot(gs[0, 1])
    bur = m10["burgers"]

    pi_physics = ["wce_p1", "pi_wce_softic", "pi_wce_meanpool", "meanfield_pi", "kl_pi_deeponet"]
    mc_sup = ["gpc_deeponet", "wce_no", "sdeonet", "vanilla_deeponet", "fno_2d"]

    def _pts(slugs):
        return (
            [bur[s]["infer_time_ms"] for s in slugs],
            [bur[s]["rel_l2_var"] for s in slugs],
        )

    px, py = _pts(pi_physics)
    mx, my = _pts(mc_sup)
    ox, oy = bur["pi_wce_ours"]["infer_time_ms"], bur["pi_wce_ours"]["rel_l2_var"]
    cx, cy = be["classical_wce_sec_per_query_cpu"] * 1000.0, cwce_var_T

    ax_b.axhspan(0.04, 0.25, color="#EFF6FF", alpha=0.65, zorder=0)
    ax_b.axhline(cy, color=C_SLATE, ls=":", lw=0.95, zorder=1)

    ax_b.scatter(px, py, s=34, marker="s", color=C_BLUE, edgecolor=C_BLACK, linewidths=0.55, zorder=4, label="0-MC Baselines / Ablations")
    ax_b.scatter(mx, my, s=36, marker="^", color=C_ORANGE, edgecolor=C_BLACK, linewidths=0.55, zorder=4, label="MC-Supervised Operators")
    ax_b.scatter([cx], [cy], s=48, marker="D", color=C_TEAL, edgecolor=C_BLACK, linewidths=0.65, zorder=5, label="Classical WCE (CPU, $T=1$)")
    ax_b.scatter([ox], [oy], s=68, marker="o", color=C_VERM, edgecolor=C_BLACK, linewidths=0.80, zorder=6, label="PI-WCE-DeepONet v3 (Ours)")
    ax_b.scatter([ox], [ours_var_T], s=40, marker="o", facecolor="#FFFFFF", edgecolor=C_VERM, linewidths=1.25, zorder=6)
    ax_b.plot([ox, ox], [ours_var_T, oy], color=C_VERM, ls=":", lw=1.1, zorder=5)

    # Zero-overlap direct labels using clean left/right columns with leader lines
    data_labels = [
        ("kl_pi_deeponet", "KL-PI", (0.45, 1.32), "right"),
        ("vanilla_deeponet", "Vanilla DO", (0.45, 0.96), "right"),
        ("sdeonet", "SDEONet", (0.45, 0.70), "right"),
        ("gpc_deeponet", "gPC", (0.45, 0.48), "right"),
        ("fno_2d", "FNO-2D (MC)", (5.8, 1.65), "left"),
        ("meanfield_pi", "Mean-Field PI", (5.8, 0.98), "left"),
        ("wce_no", "WCE-NO (8k MC)", (5.8, 0.69), "left"),
        ("pi_wce_meanpool", "Mean-Pool", (5.8, 0.52), "left"),
        ("pi_wce_softic", "Soft-IC", (5.8, 0.40), "left"),
        ("wce_p1", "Trunc. WCE ($P=1$)", (5.8, 0.31), "left"),
    ]
    for slug, txt, (lx, ly), ha_v in data_labels:
        vx, vy = bur[slug]["infer_time_ms"], bur[slug]["rel_l2_var"]
        ax_b.annotate(
            txt,
            xy=(vx, vy),
            xytext=(lx, ly),
            textcoords="data",
            ha=ha_v,
            va="center",
            fontsize=6.45,
            color=C_BLACK,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55, shrinkA=1, shrinkB=2),
            zorder=7,
        )

    ax_b.annotate(
        "PI-WCE v3 (Ours)\nSpace-time: 0.203\nTerminal $T$: 0.113",
        xy=(ox, 0.175),
        xytext=(3.2, 0.155),
        ha="center",
        va="center",
        fontsize=6.65,
        fontweight="bold",
        color=C_BLACK,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.95),
        zorder=7,
    )
    ax_b.annotate(
        "Classical WCE\n(CPU: 7.68 s, $T$: 0.065)",
        xy=(cx, cy),
        xytext=(3200.0, 0.165),
        ha="center",
        va="bottom",
        fontsize=6.55,
        color=C_BLACK,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9),
        zorder=7,
    )
    ax_b.annotate(
        "220.8$\\times$ CPU speedup\n(break-even: 381 queries)",
        xy=(ox * 1.15, 0.070),
        xytext=(620.0, 0.056),
        ha="center",
        va="center",
        fontsize=6.45,
        color=C_BLACK,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.65),
        zorder=7,
    )
    ax_b.annotate(
        "",
        xy=(ox * 1.25, cy),
        xytext=(cx * 0.78, cy),
        arrowprops=dict(arrowstyle="<->", color=C_SLATE, lw=0.85),
        zorder=4,
    )

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(0.035, 32000.0)
    ax_b.set_ylim(0.042, 4.8)
    ax_b.set_xlabel("Single-Query Inference Latency (ms, log scale)")
    ax_b.set_ylabel(r"Burgers OOD Variance $\mathrm{RelL}_2(\mathrm{Var}[u])$ ($\downarrow$)")
    ax_b.set_title(r"(b) Burgers OOD Accuracy vs. Inference Latency", pad=8)
    _style_boxed(ax_b, top=False, right=False)
    ax_b.legend(loc="upper right", fontsize=6.45, frameon=False, borderaxespad=0.25, handletextpad=0.25)

    pdf_p = out_dir / "fig0_positioning.pdf"
    png_p = out_dir / "fig0_positioning.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}")


def _compute_or_load_spectrum() -> dict:
    cache_path = Path("results/diagnostics/mechanism_spectrum_burgers_ood.json")
    ckpt_path = Path("results/kaggle_v3_final/burgers_v3_s42/checkpoint_last.pt")
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    bur_npz = np.load("results/baseline_suite_gpu/responses_burgers.npz")
    u0 = torch.tensor(bur_npz["u0_test"], dtype=torch.float32)
    x = torch.tensor(bur_npz["x_eval"], dtype=torch.float32)
    idx15 = MultiIndexSet(15, 2)
    wtp15 = WickTripleProduct(idx15)
    u_cwce = solve_classical_wce_burgers(u0, 0.03, 0.30, idx15, wtp15, 3, 5, dt=1e-3, t_max=1.0)

    cfg = load_config("configs/burgers_v3.yaml")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = build_v3_model(
        cfg,
        2,
        idx15.features().shape[1],
        idx15.num_indices,
        torch.device("cpu"),
        advdiff_override=False,
    )
    model.load_state_dict(sd)
    model.eval()
    th = _normalize_burgers_theta(torch.tensor([0.03]), torch.tensor([0.30]), cfg["problem"])
    with torch.no_grad():
        u_nn = model(
            u0.unsqueeze(0),
            th,
            x,
            torch.tensor([1.0]),
            idx15.features(),
            return_derivs=False,
            noise_amp=torch.tensor([0.30]),
            chaos_orders=idx15.orders,
        )["u"].squeeze(0)[:, :, -1]

    e_cwce = (u_cwce ** 2).mean(dim=-1).numpy()
    e_nn = (u_nn ** 2).mean(dim=-1).numpy()
    orders = idx15.orders.numpy()

    sorted_cwce, sorted_nn, sorted_ord = [], [], []
    shell_totals = {}
    for p in (0, 1, 2):
        mask = np.where(orders == p)[0]
        order_desc = mask[np.argsort(-e_cwce[mask])]
        sorted_cwce.extend(e_cwce[order_desc].tolist())
        sorted_nn.extend(e_nn[order_desc].tolist())
        sorted_ord.extend([int(p)] * len(order_desc))
        shell_totals[str(p)] = {
            "count": int(len(order_desc)),
            "cwce_sum": float(e_cwce[mask].sum()),
            "v3_sum": float(e_nn[mask].sum()),
        }

    payload = {
        "benchmark": "1D Stochastic Burgers OOD (nu=0.03, sigma=0.30, T=1, seed 2026 IC)",
        "sorted_orders": sorted_ord,
        "cwce_energy": sorted_cwce,
        "v3_energy": sorted_nn,
        "shell_totals": shell_totals,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def make_fig2_mechanism(out_dir: Path) -> None:
    """Mechanism figure: (a) Lower-Triangular Ito & Sparse Triads, (b) Scale Stiffness & Lifting, (c) Modal Spectrum."""
    spec = _compute_or_load_spectrum()

    fig = plt.figure(figsize=(7.20, 2.75))
    gs = GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[0.95, 1.00, 1.15],
        wspace=0.33,
        left=0.065,
        right=0.980,
        top=0.81,
        bottom=0.18,
    )

    # ---------- Panel (a): Exact J=15 Lower-Triangular Ito + Sparse Triads ----------
    ax_a = fig.add_subplot(gs[0, 0])
    idx4 = MultiIndexSet(4, 2)
    wtp4 = WickTripleProduct(idx4)
    j4 = idx4.num_indices

    mat_triad = np.zeros((j4, j4), dtype=float)
    for g, b, a in zip(wtp4.idx_c.tolist(), wtp4.idx_b.tolist(), wtp4.idx_a.tolist()):
        mat_triad[g, b] = 1.0
        mat_triad[g, a] = 1.0

    tri_r, tri_c = np.where(mat_triad > 0)
    ito_r = idx4.coupling_target.numpy()
    ito_c = idx4.coupling_source.numpy()

    ax_a.scatter(tri_c, tri_r, s=11, marker="o", color="#CBD5E1", linewidths=0, zorder=2, label="Sparse triads")
    ax_a.scatter(ito_c, ito_r, s=18, marker="s", color=C_BLUE, edgecolor=C_BLACK, linewidths=0.35, zorder=4, label="Itô $(|\\gamma|-1)$")
    ax_a.plot([0, j4 - 1], [0, j4 - 1], color="#64748B", ls=":", lw=0.8, zorder=3)

    for bnd in (0.5, 4.5):
        ax_a.axhline(bnd, color=C_BLACK, lw=0.65, ls="--", alpha=0.65)
        ax_a.axvline(bnd, color=C_BLACK, lw=0.65, ls="--", alpha=0.65)

    ax_a.text(
        10.2,
        2.3,
        "Upper $\\Delta = 0$\nNo Wong–Zakai\ndrift feedback",
        ha="center",
        va="center",
        fontsize=6.3,
        color=C_BLACK,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.6),
        zorder=5,
    )
    ax_a.text(
        7.0,
        13.6,
        "$J=136$: 4,456 / $136^3$ (99.82% sparse)",
        ha="center",
        va="bottom",
        fontsize=6.2,
        color=C_BLACK,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.55),
        zorder=5,
    )

    ax_a.set_xlim(-0.7, j4 - 0.3)
    ax_a.set_ylim(j4 - 0.3, -0.7)
    ax_a.set_xticks([0, 2.5, 9.5])
    ax_a.set_xticklabels([r"$p=0$", r"$p=1$", r"$p=2$"], fontsize=7.2)
    ax_a.set_yticks([0, 2.5, 9.5])
    ax_a.set_yticklabels([r"$p=0$", r"$p=1$", r"$p=2$"], fontsize=7.2)
    ax_a.set_xlabel(r"Source Mode $\boldsymbol{\beta}$")
    ax_a.set_ylabel(r"Target Equation $\boldsymbol{\gamma}$")
    ax_a.set_title("(a) Lower-Triangular Itô & Triads", pad=22)
    for sp in ("top", "right", "left", "bottom"):
        ax_a.spines[sp].set_visible(True)
        ax_a.spines[sp].set_linewidth(0.80)
    ax_a.tick_params(length=0)
    ax_a.grid(False)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=6.2, handletextpad=0.2, columnspacing=0.5)

    # ---------- Panel (b): Direct-Labeled Asymptotic Scale Stiffness vs Lifted Rescaling ----------
    ax_b = fig.add_subplot(gs[0, 1])
    sig = np.linspace(0.05, 0.30, 80)
    p1_un = sig ** 2
    p2_un = sig ** 4
    lifted = np.ones_like(sig)

    ax_b.fill_between(sig, p2_un, np.ones_like(sig), color=C_ORANGE, alpha=0.08, zorder=1)
    ax_b.axhspan(0.55, 2.0, color="#FEF2F2", alpha=0.80, zorder=1)
    ax_b.plot(sig, p1_un, color=C_BLUE, ls="-.", lw=1.45, zorder=3)
    ax_b.plot(sig, p2_un, color=C_ORANGE, ls=":", lw=1.75, zorder=3)
    ax_b.plot(sig, lifted, color=C_VERM, ls="-", lw=2.2, zorder=5)

    # Direct curve labels (no external legend collision)
    ax_b.text(0.195, 1.45, r"Lifted $\widetilde{\mathcal{R}}_{\boldsymbol{\gamma}} = \mathcal{O}(1)$ (and $p=0$)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_BLACK)
    ax_b.text(0.295, 0.090 * 1.38, r"Unrescaled $p=1$ ($\sigma^2$)", ha="right", va="bottom", fontsize=6.4, color=C_BLACK)
    ax_b.text(0.295, 0.0105, r"Unrescaled $p=2$ ($\sigma^4$)", ha="right", va="bottom", fontsize=6.4, color=C_BLACK)

    ax_b.annotate(
        "",
        xy=(0.056, 6.25e-6),
        xytext=(0.056, 1.0),
        arrowprops=dict(arrowstyle="<->", color=C_BLACK, lw=0.95),
        zorder=6,
    )
    ax_b.text(
        0.118,
        2.3e-3,
        "$1.6\\times 10^5\\times$\nscale stiffness\nat $\\sigma=0.05$",
        ha="center",
        va="center",
        fontsize=6.35,
        fontweight="bold",
        color=C_BLACK,
        zorder=6,
    )
    ax_b.text(
        0.175,
        13.5,
        r"Ansatz: $\hat{u}_{\alpha} = t\sigma^{|\alpha|}\tilde{u}_{\alpha}$" "\n" r"$\Rightarrow \mathrm{Var}[\hat{u}(x,0)] \equiv 0$",
        ha="center",
        va="center",
        fontsize=6.35,
        color=C_BLACK,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor=C_VERM, lw=0.65),
        zorder=6,
    )

    ax_b.set_yscale("log")
    ax_b.set_xlim(0.045, 0.305)
    ax_b.set_ylim(3e-6, 75.0)
    ax_b.set_xlabel(r"Noise Amplitude $\sigma$")
    ax_b.set_ylabel(r"Residual Squared Scale $\|\mathcal{R}_p\|^2$")
    ax_b.set_title("(b) Scale Stiffness & Spectral Lifting", pad=22)
    _style_boxed(ax_b, top=False, right=False)

    # ---------- Panel (c): Modal Energy Spectrum (J=136, Burgers OOD) ----------
    ax_c = fig.add_subplot(gs[0, 2])
    mode_idx = np.arange(len(spec["cwce_energy"]))
    cwce_e = np.maximum(np.array(spec["cwce_energy"]), 1e-7)
    nn_e = np.maximum(np.array(spec["v3_energy"]), 1e-7)
    st = spec["shell_totals"]

    ax_c.axvspan(-0.5, 0.5, color="#F1F5F9", alpha=0.95, zorder=0)
    ax_c.axvspan(0.5, 15.5, color="#EFF6FF", alpha=0.70, zorder=0)
    ax_c.axvline(0.5, color=C_BLACK, ls="--", lw=0.6, alpha=0.55)
    ax_c.axvline(15.5, color=C_BLACK, ls="--", lw=0.6, alpha=0.55)

    ax_c.scatter(mode_idx[0:1], cwce_e[0:1], s=36, color=C_BLACK, marker="s", zorder=5, label="Classical WCE (Solver)")
    ax_c.scatter(mode_idx[0:1], nn_e[0:1], s=26, color=C_VERM, marker="o", edgecolor=C_BLACK, linewidths=0.5, zorder=6, label="PI-WCE-DeepONet v3")

    ax_c.plot(mode_idx[1:16], cwce_e[1:16], color=C_BLACK, lw=1.45, ls="-", zorder=4)
    ax_c.plot(mode_idx[1:16], nn_e[1:16], color=C_VERM, lw=1.35, ls="--", marker="o", ms=2.6, zorder=5)

    ax_c.plot(mode_idx[16:], cwce_e[16:], color=C_BLACK, lw=1.35, ls="-", zorder=4)
    ax_c.plot(mode_idx[16:], nn_e[16:], color=C_VERM, lw=1.25, ls="--", zorder=5)

    ax_c.text(8.0, 0.065, r"$p=1$" "\n" r"($15$)", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_BLACK)
    ax_c.text(75.0, 0.36, r"$p=2$ ($N_2=120$)", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_BLACK)

    ax_c.text(
        82.0,
        0.036,
        f"Shell $L^2$ Sum (v3 vs WCE):\n"
        f"$p=0$: {st['0']['v3_sum']:.3f} vs {st['0']['cwce_sum']:.3f}\n"
        f"$p=1$: {st['1']['v3_sum']:.3f} vs {st['1']['cwce_sum']:.3f}\n"
        f"$p=2$: {st['2']['v3_sum']:.4f} vs {st['2']['cwce_sum']:.4f}",
        ha="center",
        va="center",
        fontsize=6.1,
        linespacing=1.20,
        color=C_BLACK,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.6),
        zorder=6,
    )
    ax_c.annotate(
        "Mean-Pool dilutes $p=2$\nby $1/N_2 = 1/120\\times$",
        xy=(72.0, 2.2e-5),
        xytext=(42.0, 2.6e-6),
        ha="center",
        va="center",
        fontsize=6.15,
        color=C_BLACK,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85),
        zorder=7,
    )

    ax_c.set_yscale("log")
    ax_c.set_xlim(-4.0, 138.0)
    ax_c.set_ylim(1.0e-6, 1.35)
    ax_c.set_xlabel(r"Sorted Mode Index ($J = 136$, by Shell $p$)")
    ax_c.set_ylabel(r"Modal Energy $\|u_{\boldsymbol{\alpha}}(\cdot, T)\|_{L^2}^2$")
    ax_c.set_title("(c) Burgers OOD Spectrum ($J=136$)", pad=22)
    _style_boxed(ax_c, top=False, right=False)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=6.15, handletextpad=0.25, columnspacing=0.55)

    pdf_p = out_dir / "fig2_mechanism.pdf"
    png_p = out_dir / "fig2_mechanism.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}")


def main() -> None:
    out_dir = Path("paper/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig0_positioning(out_dir)
    make_fig2_mechanism(out_dir)


if __name__ == "__main__":
    main()
