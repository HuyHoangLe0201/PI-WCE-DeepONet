"""Kaggle GPU Job 1 (JCP Upgrade): 3-Seed Burgers (Parseval + Orth-Embed) + Scaling + KL."""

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
    out_root = Path("results/jcp_job1")
    out_root.mkdir(parents=True, exist_ok=True)

    run_cmd([py, "-m", "pytest", "tests/", "-v"])

    burg_runs = []
    for s in seeds:
        d = out_root / f"burgers_s{s}"
        run_cmd([
            py, "-m", "experiments.train_burgers_and_compare",
            "--config", "configs/burgers.yaml",
            "--seed", str(s),
            "--results-dir", str(d),
        ])
        burg_runs.append(json.loads((d / "metrics.json").read_text(encoding="utf-8")))

    summary = {"seeds": seeds, "burgers": []}
    for idx in range(len(burg_runs[0]["comparison"])):
        reg = burg_runs[0]["comparison"][idx]["regime"]
        entry = {"regime": reg}
        for mname in ["pi_wce_deeponet", "wceno_baseline"]:
            entry[mname] = {
                k: mean_std([r["comparison"][idx][mname][k] for r in burg_runs])
                for k in ["rel_l2_mean", "rel_l2_var", "wasserstein_1", "speedup"]
            }
        summary["burgers"].append(entry)

    out_file = out_root / "summary_burgers.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== JOB 1 SUMMARY (3-SEED BURGERS) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
