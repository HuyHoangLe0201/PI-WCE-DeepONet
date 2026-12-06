"""Kaggle GPU Job 2 (JCP Upgrade): 3-Seed Allen-Cahn + Kt Convergence & Parseval Ablation."""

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
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "seeds": [float(v) for v in vals],
    }


def main() -> None:
    py = sys.executable
    seeds = [42, 43, 44]
    out_root = Path("results/jcp_job2")
    out_root.mkdir(parents=True, exist_ok=True)

    run_cmd([py, "-m", "pytest", "tests/", "-v"])

    ac_runs = []
    for s in seeds:
        d = out_root / f"allen_cahn_s{s}"
        run_cmd([
            py, "-m", "experiments.train_allen_cahn",
            "--config", "configs/allen_cahn.yaml",
            "--seed", str(s),
            "--results-dir", str(d),
        ])
        ac_runs.append(json.loads((d / "metrics.json").read_text(encoding="utf-8")))

    conv_dir = out_root / "convergence_kt"
    run_cmd([
        py, "-m", "experiments.convergence_kt_study",
        "--config", "configs/allen_cahn.yaml",
        "--epochs", "3000",
        "--results-dir", str(conv_dir),
    ])
    conv_res = json.loads((conv_dir / "kt_convergence.json").read_text(encoding="utf-8"))

    summary = {"seeds": seeds, "allen_cahn": [], "kt_convergence_and_parseval_ablation": conv_res}
    for idx in range(len(ac_runs[0]["eval_results"])):
        summary["allen_cahn"].append({
            "regime": ac_runs[0]["eval_results"][idx]["regime"],
            "rel_l2_mean": mean_std([r["eval_results"][idx]["rel_l2_mean"] for r in ac_runs]),
            "rel_l2_var": mean_std([r["eval_results"][idx]["rel_l2_var"] for r in ac_runs]),
            "wasserstein_1": mean_std([r["eval_results"][idx]["wasserstein_1"] for r in ac_runs]),
            "speedup": mean_std([r["eval_results"][idx]["speedup"] for r in ac_runs]),
        })

    out_file = out_root / "summary_allencahn.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== JOB 2 SUMMARY (3-SEED ALLEN-CAHN + KT CONVERGENCE) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
