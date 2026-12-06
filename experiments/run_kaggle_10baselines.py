"""Kaggle GPU entry point for full-epoch 10-baseline comparison suite."""

from __future__ import annotations

import subprocess
import sys


def main() -> None:
    cmd = [
        sys.executable,
        "-m",
        "experiments.run_10baselines_suite",
        "--epochs",
        "3000",
        "--device",
        "cuda",
        "--mc-samples",
        "3000",
        "--output-dir",
        "results/baseline_suite_gpu",
    ]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
