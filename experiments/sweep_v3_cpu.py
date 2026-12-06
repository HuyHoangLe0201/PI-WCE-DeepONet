"""Controlled CPU A/B sweep for Burgers v3 hyperparameter/architecture choices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch

from experiments.run_kaggle_v3_suite import train_and_eval_burgers_v3
from src.utils import load_config


def _apply_override(cfg: Dict, variant: str) -> None:
    if variant == "base":
        return
    if variant == "ft5":
        cfg["model"]["num_fourier_t"] = 5
    elif variant == "tlift":
        cfg["model"]["order_matched_t_lift"] = True
    elif variant == "w331":
        cfg["training"]["order0_weight"] = 3.0
        cfg["training"]["order1_weight"] = 3.0
    else:
        raise ValueError(f"Unknown variant: {variant}")


def build_sweep_config(variant: str, combo_str: str | None) -> tuple[Dict, str]:
    cfg = load_config("configs/burgers_v3.yaml")
    cfg["training"]["ema_decay"] = 0.0
    if variant == "combo":
        items = [v.strip() for v in (combo_str or "").split(",") if v.strip()]
        if not items:
            raise ValueError("--combo requires a comma-separated list of variants.")
        for item in items:
            _apply_override(cfg, item)
        name = "combo-" + "+".join(items)
    else:
        _apply_override(cfg, variant)
        name = variant
    return cfg, name


def summarize_sweep(out_dir: Path) -> List[Dict]:
    rows: List[Dict] = []
    for p in sorted(out_dir.glob("*/burgers_v3_s*/metrics.json")):
        run_tag = p.parent.parent.name
        m = json.loads(p.read_text(encoding="utf-8"))
        id_r = m["regimes"]["In-Dist"]
        ood_r = m["regimes"]["OOD"]
        wce_ood = ood_r.get("vs_classical_wce", {})
        rows.append(
            {
                "tag": run_tag,
                "seed": m["seed"],
                "best_val": m["best_val_residual"],
                "best_ep": m["best_epoch"],
                "id_E_T": id_r["rel_l2_mean_T"],
                "id_V_T": id_r["rel_l2_var_T"],
                "id_E": id_r["rel_l2_mean"],
                "id_V": id_r["rel_l2_var"],
                "ood_E_T": ood_r["rel_l2_mean_T"],
                "ood_V_T": ood_r["rel_l2_var_T"],
                "ood_E": ood_r["rel_l2_mean"],
                "ood_V": ood_r["rel_l2_var"],
                "p0": wce_ood.get("p0", float("nan")),
                "p1": wce_ood.get("p1", float("nan")),
                "p2": wce_ood.get("p2", float("nan")),
                "sec": m["train_sec"],
            }
        )
    header = (
        f"{'Run':<20} | {'ValPDE':>7} | {'Ep':>4} | "
        f"{'ID E_T/V_T':>13} | {'ID E/V':>13} | "
        f"{'OOD E_T/V_T':>13} | {'OOD E/V':>13} | "
        f"{'p0 / p1 / p2':>18} | {'Sec':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['tag']:<20} | {r['best_val']:7.4f} | {r['best_ep']:4d} | "
            f"{r['id_E_T']:.4f}/{r['id_V_T']:.4f} | {r['id_E']:.4f}/{r['id_V']:.4f} | "
            f"{r['ood_E_T']:.4f}/{r['ood_V_T']:.4f} | {r['ood_E']:.4f}/{r['ood_V']:.4f} | "
            f"{r['p0']:.3f}/{r['p1']:.3f}/{r['p2']:.3f} | {r['sec']:6.1f}"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled CPU sweep for Burgers v3.")
    parser.add_argument("--variant", choices=["base", "ft5", "tlift", "w331", "combo"], default="base")
    parser.add_argument("--combo", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--val-every", type=int, default=50)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--out", type=str, default="results/_sweep_v3")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    if args.summarize:
        summarize_sweep(out_dir)
        return

    torch.set_num_threads(args.threads)
    cfg, name = build_sweep_config(args.variant, args.combo)
    run_out = out_dir / f"{name}_s{args.seed}"
    run_out.mkdir(parents=True, exist_ok=True)
    train_and_eval_burgers_v3(
        cfg,
        args.seed,
        torch.device("cpu"),
        run_out,
        args.epochs,
        bs_override=args.bs,
        val_every_override=args.val_every,
        ema_decay_override=0.0,
    )


if __name__ == "__main__":
    main()
