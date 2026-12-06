"""Unified GPU runner for all 3 benchmarks and ablation study (Kaggle / Colab / Cluster)."""

from __future__ import annotations

import subprocess
import sys


def run_step(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    py = sys.executable
    run_step([py, "-m", "pytest", "tests/", "-v"])
    run_step([
        py, "-m", "experiments.train_advection_diffusion",
        "--config", "configs/default.yaml",
        "--results-dir", "results/gpu_benchmark1_advdiff",
    ])
    run_step([
        py, "-m", "experiments.train_burgers_and_compare",
        "--config", "configs/burgers.yaml",
        "--epochs", "2500",
        "--results-dir", "results/gpu_benchmark2_burgers",
    ])
    run_step([
        py, "-m", "experiments.train_allen_cahn",
        "--config", "configs/allen_cahn.yaml",
        "--results-dir", "results/gpu_benchmark3_allen_cahn",
    ])
    run_step([
        py, "-m", "experiments.ablation_study",
        "--config", "configs/default.yaml",
        "--epochs", "2500",
        "--results-dir", "results/gpu_ablation",
    ])
    print("\nAll benchmarks and ablation studies completed successfully!")


if __name__ == "__main__":
    main()
