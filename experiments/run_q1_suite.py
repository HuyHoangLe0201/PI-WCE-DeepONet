"""Q1 Publication Suite: 3-seed benchmarks, KL baseline, scaling, and LaTeX summary."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def run_cmd(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}


def fmt(stat: dict[str, float]) -> str:
    return f"{stat['mean']:.4f} \\pm {stat['std']:.4f}"


def main() -> None:
    py = sys.executable
    seeds = [42, 43, 44]
    out_root = Path("results/q1")
    out_root.mkdir(parents=True, exist_ok=True)

    run_cmd([py, "-m", "pytest", "tests/", "-v"])

    # 1. Scaling benchmark (Separable vs Monolithic)
    run_cmd([py, "-m", "experiments.benchmark_scaling", "--results-dir", "results/q1/scaling", "--iters", "10"])

    # 2. Vanilla KL-PI-DeepONet baseline on Burgers
    run_cmd([py, "-m", "experiments.baseline_kl_deeponet", "--epochs", "1500", "--results-dir", "results/q1/kl_baseline"])

    # 3. Ablation Study
    run_cmd([py, "-m", "experiments.ablation_study", "--epochs", "2500", "--results-dir", "results/q1/ablation"])

    # 4. 3-Seed Main Benchmarks
    adv_runs, burg_runs, ac_runs = [], [], []
    for s in seeds:
        d1 = out_root / f"advdiff_s{s}"
        run_cmd([py, "-m", "experiments.train_advection_diffusion", "--config", "configs/default.yaml", "--seed", str(s), "--results-dir", str(d1)])
        adv_runs.append(json.load(open(d1 / "metrics.json")))

        d2 = out_root / f"burgers_s{s}"
        run_cmd([py, "-m", "experiments.train_burgers_and_compare", "--config", "configs/burgers.yaml", "--seed", str(s), "--results-dir", str(d2)])
        burg_runs.append(json.load(open(d2 / "metrics.json")))

        d3 = out_root / f"allen_cahn_s{s}"
        run_cmd([py, "-m", "experiments.train_allen_cahn", "--config", "configs/allen_cahn.yaml", "--seed", str(s), "--results-dir", str(d3)])
        ac_runs.append(json.load(open(d3 / "metrics.json")))

    # Aggregate 3-seed mean +/- std
    summary = {"seeds": seeds, "advdiff": [], "burgers": [], "allen_cahn": []}

    for idx in range(len(adv_runs[0]["eval_results"])):
        summary["advdiff"].append({
            "params": adv_runs[0]["eval_results"][idx]["params"],
            "rel_l2_mean": mean_std([r["eval_results"][idx]["rel_l2_mean_vs_exact"] for r in adv_runs]),
            "rel_l2_var": mean_std([r["eval_results"][idx]["rel_l2_var_vs_exact"] for r in adv_runs]),
            "wasserstein_1": mean_std([r["eval_results"][idx]["wasserstein_1_final"] for r in adv_runs]),
        })

    for idx in range(len(burg_runs[0]["comparison"])):
        reg = burg_runs[0]["comparison"][idx]["regime"]
        entry = {"regime": reg}
        for mname in ["pi_wce_deeponet", "wceno_baseline"]:
            entry[mname] = {
                k: mean_std([r["comparison"][idx][mname][k] for r in burg_runs])
                for k in ["rel_l2_mean", "rel_l2_var", "wasserstein_1", "speedup"]
            }
        summary["burgers"].append(entry)

    for idx in range(len(ac_runs[0]["eval_results"])):
        summary["allen_cahn"].append({
            "regime": ac_runs[0]["eval_results"][idx]["regime"],
            "rel_l2_mean": mean_std([r["eval_results"][idx]["rel_l2_mean"] for r in ac_runs]),
            "rel_l2_var": mean_std([r["eval_results"][idx]["rel_l2_var"] for r in ac_runs]),
            "wasserstein_1": mean_std([r["eval_results"][idx]["wasserstein_1"] for r in ac_runs]),
        })

    with open(out_root / "q1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Generate LaTeX table snippet
    tex_lines = [
        "% Auto-generated Q1 3-seed summary table",
        "\\begin{table}[h]",
        "\\centering",
        "\\begin{tabular}{llccc}",
        "\\hline",
        "Benchmark & Method / Regime & $\\mathrm{RelL}_2(\\mathbb{E}[u])$ & $\\mathrm{RelL}_2(\\mathrm{Var}[u])$ & $W_1$ \\\\",
        "\\hline",
    ]
    for i, a in enumerate(summary["advdiff"]):
        tex_lines.append(f"Adv-Diff (Test {i}) & PI-WCE-DeepONet & ${fmt(a['rel_l2_mean'])}$ & ${fmt(a['rel_l2_var'])}$ & ${fmt(a['wasserstein_1'])}$ \\\\")
    for b in summary["burgers"]:
        for mname, label in [("pi_wce_deeponet", "PI-WCE-DeepONet"), ("wceno_baseline", "WCE-NO")]:
            m = b[mname]
            tex_lines.append(f"Burgers ({b['regime']}) & {label} & ${fmt(m['rel_l2_mean'])}$ & ${fmt(m['rel_l2_var'])}$ & ${fmt(m['wasserstein_1'])}$ \\\\")
    for ac in summary["allen_cahn"]:
        tex_lines.append(f"Allen-Cahn ({ac['regime']}) & PI-WCE-DeepONet & ${fmt(ac['rel_l2_mean'])}$ & ${fmt(ac['rel_l2_var'])}$ & ${fmt(ac['wasserstein_1'])}$ \\\\")
    tex_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])

    with open(out_root / "q1_tables.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines))

    print("\n=== Q1 3-SEED SUMMARY SAVED TO results/q1/q1_summary.json & q1_tables.tex ===")


if __name__ == "__main__":
    main()
