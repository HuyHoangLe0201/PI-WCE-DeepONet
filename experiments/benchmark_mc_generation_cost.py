"""Measure offline Monte Carlo trajectory generation wall-clock time for supervised baselines."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import torch

from experiments.run_10baselines_suite import _generate_mc_dataset
from src.utils import load_config, resolve_device


def _bench_budget(benchmark: str, cfg: dict, n_inst: int, n_mc: int, device: torch.device) -> float:
    x_grid = torch.linspace(0.0, 1.0, 65, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, 21, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = _generate_mc_dataset(benchmark, cfg, n_inst, n_mc, x_grid, t_grid, device, seed=42)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return float(time.perf_counter() - t0)


def main() -> None:
    cfg_adv = load_config("configs/default.yaml")
    cfg_bur = load_config("configs/burgers.yaml")

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    results = {
        "hardware": {
            "platform": platform.platform(),
            "cpu_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "timings_sec": {},
    }

    for dev in devices:
        dev_key = str(dev)
        # Warmup small call
        _ = _bench_budget("advdiff", cfg_adv, 1, 8, dev)
        _ = _bench_budget("burgers", cfg_bur, 1, 8, dev)

        adv_4k = _bench_budget("advdiff", cfg_adv, 16, 256, dev)
        adv_8k = _bench_budget("advdiff", cfg_adv, 16, 500, dev)
        bur_4k = _bench_budget("burgers", cfg_bur, 16, 256, dev)
        bur_8k = _bench_budget("burgers", cfg_bur, 16, 500, dev)

        results["timings_sec"][dev_key] = {
            "advdiff_4096_16x256_dt002": round(adv_4k, 3),
            "advdiff_8000_16x500_dt002": round(adv_8k, 3),
            "burgers_4096_16x256_dt002": round(bur_4k, 3),
            "burgers_8000_16x500_dt002": round(bur_8k, 3),
        }

    out_path = Path("results/revision/mc_generation_cost.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
