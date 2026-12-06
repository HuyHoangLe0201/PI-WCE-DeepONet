"""Offline study of label-free validation selection metrics on existing Burgers v3 checkpoints."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from experiments.benchmark_classical_wce_breakeven import solve_classical_wce_burgers
from experiments.run_10baselines_suite import _normalize_burgers_theta, _sample_ic_pair
from experiments.run_kaggle_v3_suite import build_v3_model
from experiments.sweep_v4_finetune_cpu import DEV_REGIMES, _load_v3_cfg_and_ckpt
from src.solvers import sample_periodic_initial_conditions
from src.training import compute_burgers_wce_loss, relative_l2_error
from src.utils import load_config, set_seed
from src.wce import MultiIndexSet, WickTripleProduct


def _average_ranks(vals: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks (for tie handling) without scipy."""
    n = len(vals)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals[order[j]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def _spearman(x: List[float], y: List[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    rx = _average_ranks(xa)
    ry = _average_ranks(ya)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2)))
    return float(np.sum(rx * ry) / denom) if denom > 1e-15 else 0.0


def _compute_metrics_from_residual(
    residual: torch.Tensor,
    sig_val: torch.Tensor,
    orders: torch.Tensor,
    weights: Tuple[float, float, float] = (10.0, 2.0, 0.5),
) -> Dict[str, float]:
    j_modes = residual.shape[1]
    sig_scale = torch.pow(
        sig_val.view(-1, 1), orders.float().view(1, -1)
    ).clamp_min(1e-6).view(-1, j_modes, 1, 1)

    r_norm2 = (residual / sig_scale) ** 2
    r_phys2 = residual ** 2

    norm_by_order: Dict[int, float] = {}
    phys_by_order: Dict[int, float] = {}
    for p in (0, 1, 2):
        mask = orders == p
        norm_by_order[p] = float(r_norm2[:, mask].mean(dim=(0, 2, 3)).sum().item())
        phys_by_order[p] = float(r_phys2[:, mask].mean(dim=(0, 2, 3)).sum().item())

    m0 = norm_by_order[0] + norm_by_order[1] + norm_by_order[2]
    m1 = weights[0] * norm_by_order[0] + weights[1] * norm_by_order[1] + weights[2] * norm_by_order[2]
    m2 = phys_by_order[0] + phys_by_order[1] + phys_by_order[2]
    return {
        "M0_sigma_norm": m0,
        "M1_weighted": m1,
        "M2_physical": m2,
        "phys_p0": phys_by_order[0],
        "phys_p1": phys_by_order[1],
        "phys_p2": phys_by_order[2],
    }


def _collect_checkpoints() -> List[Tuple[str, Path, bool]]:
    """Return list of (label, ckpt_path, is_seed42_subset)."""
    ckpts: List[Tuple[str, Path, bool]] = []
    for s in (42, 43, 44):
        for tag, fname in (("best", "checkpoint.pt"), ("ema", "checkpoint_ema.pt"), ("last", "checkpoint_last.pt")):
            p = Path(f"results/kaggle_v3_final/burgers_v3_s{s}/{fname}")
            if p.exists():
                ckpts.append((f"v3_s{s}_{tag}", p, s == 42))
    for var in ("ctrl", "w1x5", "c0", "w2x4"):
        for tag, fname in (("best", "checkpoint.pt"), ("last", "checkpoint_last.pt")):
            p = Path(f"results/_sweep_v4ft/{var}/burgers_v3_s42/{fname}")
            if p.exists():
                ckpts.append((f"ft_{var}_{tag}", p, True))
    return ckpts


def main() -> None:
    torch.set_num_threads(6)
    set_seed(42)
    device = torch.device("cpu")

    cfg_base = load_config("configs/burgers_v3.yaml")
    prob, wce_cfg, t_cfg = cfg_base["problem"], cfg_base["wce"], cfg_base["training"]
    kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
    index_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=wce_cfg["chaos_order_P"])
    triple = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)
    orders = index_set.orders.to(device)

    # Fixed label-free val batch identical to train_and_eval_burgers_v3
    x_sensors = torch.linspace(0.0, 1.0, cfg_base["model"]["branch_sensors"] + 1, device=device)[:-1]
    val_gen = torch.Generator(device="cpu").manual_seed(777)
    u0_val, _ = _sample_ic_pair(8, x_sensors.cpu(), x_sensors.cpu(), val_gen)
    nu_val_t = torch.empty(8).uniform_(*prob["viscosity_range"], generator=val_gen).to(device)
    sig_val_t = torch.empty(8).uniform_(*prob["noise_amplitude_range"], generator=val_gen).to(device)
    u0_val = u0_val.to(device)
    th_val = _normalize_burgers_theta(nu_val_t, sig_val_t, prob)
    t_val = torch.linspace(0.0, 1.0, 101, device=device)

    # Precompute Classical WCE dev ground truths once (dev IC seed 3030)
    x64 = torch.linspace(0.0, 1.0, 65, device=device)[:-1]
    u0_dev = sample_periodic_initial_conditions(
        1, x64, generator=torch.Generator(device="cpu").manual_seed(3030)
    ).to(device)
    dev_cache = {}
    for rname, nu_v, sig_v in DEV_REGIMES:
        print(f"Precomputing Classical WCE for {rname} (nu={nu_v}, sigma={sig_v})...", flush=True)
        u_wce_T = solve_classical_wce_burgers(
            u0_dev.squeeze(0), nu=nu_v, sigma=sig_v, index_set=index_set,
            triple_product=triple, kx=kx, kt=kt, dt=1e-3, t_max=1.0,
        )
        dev_cache[rname] = {
            "th": _normalize_burgers_theta(
                torch.tensor([nu_v], device=device), torch.tensor([sig_v], device=device), prob
            ),
            "sig": torch.tensor([sig_v], device=device),
            "m_wce_T": u_wce_T[0],
            "v_wce_T": (u_wce_T[1:] ** 2).sum(dim=0),
        }

    ckpt_list = _collect_checkpoints()
    if len(ckpt_list) < 10:
        raise RuntimeError(f"Expected >= 10 checkpoints, found {len(ckpt_list)}")

    t_one = torch.tensor([1.0], device=device)
    rows: List[Dict] = []

    for label, ckpt_path, is_s42 in ckpt_list:
        cfg_c, sd = _load_v3_cfg_and_ckpt(ckpt_path, device)
        model = build_v3_model(cfg_c, 2, chaos_feats.shape[-1], index_set.num_indices, device)
        model.load_state_dict(sd)
        model.eval()

        with torch.no_grad():
            pred_val = model(
                u0_val, th_val, x_sensors, t_val, chaos_feats,
                return_derivs=True, noise_amp=sig_val_t, chaos_orders=orders,
            )
            loss_dict = compute_burgers_wce_loss(
                pred_val, u0_val, nu_val_t, sig_val_t, x_sensors, t_val, index_set, triple,
                kx, kt, index_set.p,
                lambda_ic=t_cfg["lambda_ic"],
                parseval_loss=True,
                causal_eps=0.0,
                order0_weight=1.0,
                order1_weight=1.0,
                order2_weight=1.0,
                return_residual=True,
            )

        metrics = _compute_metrics_from_residual(loss_dict["residual"], sig_val_t, orders)
        m0_existing = float(loss_dict["pde"].item())
        if abs(metrics["M0_sigma_norm"] - m0_existing) > 1e-5:
            raise AssertionError(
                f"[{label}] M0 reproduction mismatch: {metrics['M0_sigma_norm']:.8f} vs {m0_existing:.8f}"
            )

        dev_scores = {}
        for rname, dc in dev_cache.items():
            with torch.no_grad():
                u_nn_T = model(
                    u0_dev, dc["th"], x64, t_one, chaos_feats,
                    return_derivs=False, noise_amp=dc["sig"], chaos_orders=orders,
                )["u"].squeeze(0)[:, :, -1]
            dev_scores[rname] = {
                "mean_T": float(relative_l2_error(u_nn_T[0], dc["m_wce_T"])),
                "var_T": float(relative_l2_error((u_nn_T[1:] ** 2).sum(dim=0), dc["v_wce_T"])),
            }

        avg_var = 0.5 * (dev_scores["dev_in"]["var_T"] + dev_scores["dev_edge"]["var_T"])
        avg_mean = 0.5 * (dev_scores["dev_in"]["mean_T"] + dev_scores["dev_edge"]["mean_T"])
        for val in (*metrics.values(), avg_var, avg_mean):
            if not math.isfinite(val):
                raise RuntimeError(f"Non-finite value for {label}: {metrics}, {avg_var}, {avg_mean}")

        row = {
            "label": label,
            "ckpt_path": ckpt_path.as_posix(),
            "in_seed42_subset": is_s42,
            **metrics,
            "dev_in_mean_T": dev_scores["dev_in"]["mean_T"],
            "dev_in_var_T": dev_scores["dev_in"]["var_T"],
            "dev_edge_mean_T": dev_scores["dev_edge"]["mean_T"],
            "dev_edge_var_T": dev_scores["dev_edge"]["var_T"],
            "avg_dev_mean_T": avg_mean,
            "avg_dev_var_T": avg_var,
        }
        rows.append(row)

    metric_keys = ["M0_sigma_norm", "M1_weighted", "M2_physical", "phys_p1", "phys_p2"]
    corrs_all: Dict[str, Dict[str, float]] = {}
    corrs_s42: Dict[str, Dict[str, float]] = {}
    s42_rows = [r for r in rows if r["in_seed42_subset"]]

    for mk in metric_keys:
        corrs_all[mk] = {
            "vs_avg_dev_var_T": _spearman([r[mk] for r in rows], [r["avg_dev_var_T"] for r in rows]),
            "vs_avg_dev_mean_T": _spearman([r[mk] for r in rows], [r["avg_dev_mean_T"] for r in rows]),
        }
        corrs_s42[mk] = {
            "vs_avg_dev_var_T": _spearman([r[mk] for r in s42_rows], [r["avg_dev_var_T"] for r in s42_rows]),
            "vs_avg_dev_mean_T": _spearman([r[mk] for r in s42_rows], [r["avg_dev_mean_T"] for r in s42_rows]),
        }

    out_payload = {
        "num_checkpoints_all": len(rows),
        "num_checkpoints_seed42_subset": len(s42_rows),
        "rows": rows,
        "spearman_all": corrs_all,
        "spearman_seed42_subset": corrs_s42,
    }
    out_path = Path("results/diagnostics/val_metric_study.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")

    header = (
        f"{'Checkpoint':<18} | {'M0(sig)':>8} | {'M1(wgt)':>8} | {'M2(phys)':>8} | "
        f"{'p1':>8} | {'p2':>8} | {'avgVar':>7} | {'avgMean':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['label']:<18} | {r['M0_sigma_norm']:8.4f} | {r['M1_weighted']:8.4f} | "
            f"{r['M2_physical']:8.5f} | {r['phys_p1']:8.5f} | {r['phys_p2']:8.5f} | "
            f"{r['avg_dev_var_T']:7.4f} | {r['avg_dev_mean_T']:7.4f}"
        )

    print(f"\n=== Spearman Correlations (ALL N={len(rows)}) ===")
    for mk in metric_keys:
        c = corrs_all[mk]
        print(f"  {mk:<15s}: rho(var_T)={c['vs_avg_dev_var_T']:+.4f}, rho(mean_T)={c['vs_avg_dev_mean_T']:+.4f}")

    print(f"\n=== Spearman Correlations (seed-42 subset N={len(s42_rows)}) ===")
    for mk in metric_keys:
        c = corrs_s42[mk]
        print(f"  {mk:<15s}: rho(var_T)={c['vs_avg_dev_var_T']:+.4f}, rho(mean_T)={c['vs_avg_dev_mean_T']:+.4f}")


if __name__ == "__main__":
    main()
