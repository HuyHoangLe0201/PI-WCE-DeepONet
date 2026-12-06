"""Controlled 300-epoch CPU sanity A/B: Allen-Cahn v2-config vs v3-config."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import torch

from experiments.run_kaggle_v3_suite import train_and_eval_allen_cahn_v3
from src.utils import load_config


def build_ac_cfg(variant: str) -> Dict:
    if variant == "ac_v2":
        cfg = load_config("configs/allen_cahn_v2.yaml")
        cfg["model"]["decoupled_order1_net"] = False
        cfg["training"]["order0_weight"] = 1.0
        cfg["training"]["order1_weight"] = 1.0
        cfg["training"]["order2_weight"] = 0.5
        cfg["training"]["early_t_points"] = 0
        cfg["training"]["ema_decay"] = 0.0
        return cfg
    if variant == "ac_v3":
        cfg = load_config("configs/allen_cahn_v3.yaml")
        cfg["training"]["ema_decay"] = 0.0
        return cfg
    raise ValueError(f"Unknown variant: {variant}")


def summarize(out_dir: Path) -> None:
    print(
        f"{'Variant':<8} | {'ValPDE':>7} | {'Ep':>3} | "
        f"{'InDist E/V (E_T/V_T)':>27} | {'OOD E/V (E_T/V_T)':>27} | {'Sec':>6}"
    )
    print("-" * 92)
    for var in ("ac_v2", "ac_v3"):
        p = out_dir / var / "allen_cahn_v3_s42" / "metrics.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        r_id = m["regimes"]["In-Dist"]
        r_ood = m["regimes"]["OOD"]
        s_id = f"{r_id['rel_l2_mean']:.4f}/{r_id['rel_l2_var']:.4f} ({r_id['rel_l2_mean_T']:.4f}/{r_id['rel_l2_var_T']:.4f})"
        s_ood = f"{r_ood['rel_l2_mean']:.4f}/{r_ood['rel_l2_var']:.4f} ({r_ood['rel_l2_mean_T']:.4f}/{r_ood['rel_l2_var_T']:.4f})"
        print(
            f"{var:<8} | {m['best_val_residual']:7.4f} | {m['best_epoch']:3d} | "
            f"{s_id:>27} | {s_ood:>27} | {m['train_sec']:6.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Allen-Cahn v2 vs v3 CPU sanity A/B.")
    parser.add_argument("--variant", choices=["ac_v2", "ac_v3"], default="ac_v3")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--val-every", type=int, default=50)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--out", type=str, default="results/_sweep_ac_v3")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(out_dir)
        return

    torch.set_num_threads(args.threads)
    cfg = build_ac_cfg(args.variant)
    run_out = out_dir / args.variant
    run_out.mkdir(parents=True, exist_ok=True)
    train_and_eval_allen_cahn_v3(
        cfg,
        42,
        torch.device("cpu"),
        run_out,
        args.epochs,
        bs_override=args.bs,
        val_every_override=args.val_every,
        ema_decay_override=0.0,
    )


if __name__ == "__main__":
    main()
