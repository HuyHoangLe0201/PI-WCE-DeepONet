"""Generate Fig. 11 (fig9_allencahn_closure_scaling.pdf): Log-log Allen-Cahn cubic closure scaling.

Reads verified results from results/revision/allencahn_cubic_closure_audit.json.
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
        "font.size": 10.5,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.titlecolor": "#000000",
        "axes.edgecolor": "#000000",
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "legend.fontsize": 8.6,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def main() -> None:
    src = Path("results/revision/allencahn_cubic_closure_audit.json")
    data = json.loads(src.read_text(encoding="utf-8"))
    sigs = np.array([0.12, 0.20, 0.28, 0.35], dtype=float)
    eps08 = data["multi_ic_eps_sigma"]["eps_0.08"]

    # Full space-time 8-IC stats at eps=0.08
    p1_abs = np.array([eps08[f"sigma_{s:.2f}"]["full_spacetime"]["per_order"]["p1"]["abs_mean"] for s in sigs])
    p2_abs = np.array([eps08[f"sigma_{s:.2f}"]["full_spacetime"]["per_order"]["p2"]["abs_mean"] for s in sigs])
    p1_rel = np.array([eps08[f"sigma_{s:.2f}"]["full_spacetime"]["per_order"]["p1"]["rel_mean"] for s in sigs])
    p2_rel = np.array([eps08[f"sigma_{s:.2f}"]["full_spacetime"]["per_order"]["p2"]["rel_mean"] for s in sigs])
    p1_rel_std = np.array([eps08[f"sigma_{s:.2f}"]["full_spacetime"]["per_order"]["p1"]["rel_std"] for s in sigs])
    p2_rel_std = np.array([eps08[f"sigma_{s:.2f}"]["full_spacetime"]["per_order"]["p2"]["rel_std"] for s in sigs])

    tot_eps = {}
    for eps_val in (0.04, 0.08, 0.12):
        sub = data["multi_ic_eps_sigma"][f"eps_{eps_val:.2f}"]
        tot_eps[eps_val] = np.array([sub[f"sigma_{s:.2f}"]["full_spacetime"]["rel_l2_mean"] for s in sigs])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.35))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.88, wspace=0.26)

    # Panel (a): Absolute L2 closure discrepancy ||Delta(u^3)_p||_2
    s_p1_abs = _slope(sigs, p1_abs)
    s_p2_abs = _slope(sigs, p2_abs)
    ax1.loglog(sigs, p2_abs, "o-", color="#D55E00", lw=1.8, ms=5.5, label=rf"$p=2$ (slope ${s_p2_abs:.2f}$, theory $4$)")
    ax1.loglog(sigs, p1_abs, "s-", color="#0072B2", lw=1.8, ms=5.2, label=rf"$p=1$ (slope ${s_p1_abs:.2f}$, theory $5$)")

    # Reference power-law guides anchored at sigma=0.20
    g4 = p2_abs[1] * (sigs / sigs[1]) ** 4.0 * 0.72
    g5 = p1_abs[1] * (sigs / sigs[1]) ** 5.0 * 0.65
    ax1.loglog(sigs, g4, "--", color="#D55E00", lw=1.0, alpha=0.65, label=r"$\mathcal{O}(\sigma^4)$ reference")
    ax1.loglog(sigs, g5, ":", color="#0072B2", lw=1.1, alpha=0.75, label=r"$\mathcal{O}(\sigma^5)$ reference")
    ax1.set_title(r"(a) Absolute $L^2$ Closure Error ($\varepsilon=0.08$, $8$ ICs)")
    ax1.set_xlabel(r"Noise intensity $\sigma$")
    ax1.set_ylabel(r"$\|\Delta(u^3)_p\|_{L^2(\Omega\times[0,T])}$")
    ax1.set_xlim(0.105, 0.39)
    ax1.set_ylim(6e-5, 0.8)
    ax1.set_yticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax1.set_xticks(sigs)
    ax1.set_xticklabels([f"{s:.2f}" for s in sigs])
    ax1.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.grid(True, which="major", ls="--", lw=0.45, alpha=0.45)
    ax1.legend(loc="lower right", handlelength=2.1)

    # Panel (b): Per-order & total relative L2 closure error
    s_p1_rel = _slope(sigs, p1_rel)
    s_p2_rel = _slope(sigs, p2_rel)
    ax2.errorbar(
        sigs, p2_rel, yerr=p2_rel_std, fmt="o-", color="#D55E00", lw=1.8, ms=5.5, capsize=2.5,
        label=rf"$p=2$ rel. (slope ${s_p2_rel:.2f}$, theory $2$)"
    )
    ax2.errorbar(
        sigs, p1_rel, yerr=p1_rel_std, fmt="s-", color="#0072B2", lw=1.8, ms=5.2, capsize=2.5,
        label=rf"$p=1$ rel. (slope ${s_p1_rel:.2f}$, theory $4$)"
    )
    ax2.loglog(sigs, tot_eps[0.04], "^--", color="#009E73", lw=1.4, ms=4.8, label=r"Total rel. ($\varepsilon=0.04$)")
    ax2.loglog(sigs, tot_eps[0.12], "v:", color="#CC79A7", lw=1.4, ms=4.8, label=r"Total rel. ($\varepsilon=0.12$)")
    ax2.set_yscale("log")
    ax2.set_xscale("log")
    ax2.axhline(0.01, color="#555555", ls="-.", lw=0.8, alpha=0.6)
    ax2.text(0.112, 0.0063, r"$1\%$ threshold", fontsize=8.0, color="#333333")
    ax2.set_title(r"(b) Relative $L^2$ Closure Error vs. $\sigma$ and $\varepsilon$")
    ax2.set_xlabel(r"Noise intensity $\sigma$")
    ax2.set_ylabel(r"$\|\Delta(u^3)_p\|_{L^2} / \|(u^3_{\mathrm{exact}})_p\|_{L^2}$")
    ax2.set_xlim(0.105, 0.39)
    ax2.set_ylim(2e-5, 0.35)
    ax2.set_yticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax2.set_xticks(sigs)
    ax2.set_xticklabels([f"{s:.2f}" for s in sigs])
    ax2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax2.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax2.grid(True, which="major", ls="--", lw=0.45, alpha=0.45)
    ax2.legend(loc="upper left", ncol=2, columnspacing=0.9, handlelength=1.8, fontsize=7.8)

    _assert_clean_layout(fig, "fig9_allencahn_closure_scaling")
    out_pdf = Path("paper/figures/fig9_allencahn_closure_scaling.pdf")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05)

    # Also save PNG preview to scratch for immediate visual audit
    scratch_png = Path(
        r"C:\Users\Le Huy Hoang\.gemini\antigravity\brain\0363e2ee-da78-4f27-93d1-51119a945e47\scratch\fig9_ac_closure.png"
    )
    fig.savefig(scratch_png, dpi=180, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {out_pdf} and {scratch_png}")


if __name__ == "__main__":
    main()
