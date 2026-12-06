"""Update Fig. 7 baseline-suite artifacts with verified PI-WCE-DeepONet v3 (seed 42)
and Classical WCE terminal reference on Burgers.

Does not retrain any baseline; preserves pre-v3 snapshots under
``results/baseline_suite_gpu/backup_pre_v3/`` before updating ``responses_*.npz``
and ``metrics_10baselines.json``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from experiments.benchmark_classical_wce_breakeven import solve_classical_wce_burgers
from experiments.run_10baselines_suite import (
    _normalize_advdiff_theta,
    _normalize_burgers_theta,
)
from experiments.run_kaggle_v3_suite import build_v3_model
from src.solvers import (
    compute_wce_statistics,
    solve_mc_advection_diffusion,
    solve_mc_burgers_1d,
)
from src.training import mean_wasserstein_1, relative_l2_error
from src.utils import load_config, set_seed
from src.wce import MultiIndexSet, WickTripleProduct


def _backup_if_needed(base_dir: Path, files: Tuple[str, ...]) -> None:
    backup_dir = base_dir / "backup_pre_v3"
    if backup_dir.exists():
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    for fname in files:
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, backup_dir / fname)
    print(f"Backed up pre-v3 artifacts to {backup_dir}")


def _gaussian_w1_T(
    m_pred: torch.Tensor,
    v_pred: torch.Tensor,
    samples_ref_T: torch.Tensor,
    device: torch.device,
) -> float:
    torch.manual_seed(0)
    n_x = m_pred.shape[0]
    std_safe = torch.sqrt(v_pred[:, -1].clamp(min=1e-10))
    n_samp = min(500, samples_ref_T.shape[0])
    z = torch.randn((n_samp, n_x), device=device)
    samp_T = m_pred[:, -1].unsqueeze(0) + std_safe.unsqueeze(0) * z
    return float(mean_wasserstein_1(samp_T, samples_ref_T[:n_samp]))


def _measure_median_infer_ms(fn, warmup: int = 3, repeats: int = 20) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn()
        times_ms = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times_ms))


def _update_advdiff(base_dir: Path, device: torch.device) -> Dict[str, float]:
    npz_path = base_dir / "responses_advdiff.npz"
    raw = np.load(npz_path)
    payload: Dict[str, np.ndarray] = {k: raw[k] for k in raw.files}

    cfg = load_config("configs/default.yaml")
    set_seed(42)
    index_set = MultiIndexSet(
        num_modes_k=cfg["wce"]["num_noise_modes_K"],
        max_order_p=cfg["wce"]["chaos_order_P"],
    )
    chaos_feats = index_set.features(device=device)
    orders = index_set.orders.to(device)

    ckpt_path = Path("results/kaggle_v3_final/advdiff_v3_s42/checkpoint.pt")
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = build_v3_model(
        cfg,
        param_dim=3,
        chaos_feat_dim=chaos_feats.shape[1],
        num_modes=index_set.num_indices,
        device=device,
        advdiff_override=True,
    )
    model.load_state_dict(sd)
    model.eval()

    x_grid = torch.tensor(payload["x_eval"], dtype=torch.float32, device=device)
    u0_t = torch.tensor(payload["u0_test"], dtype=torch.float32, device=device).unsqueeze(0)
    t_grid = torch.linspace(0.0, 1.0, 21, device=device)

    prob = cfg["problem"]
    v_t = torch.tensor([0.6], device=device)
    nu_t = torch.tensor([0.05], device=device)
    sig_t = torch.tensor([0.20], device=device)
    th_test = _normalize_advdiff_theta(v_t, nu_t, sig_t, prob)

    mc_ref = solve_mc_advection_diffusion(
        u0_t.squeeze(0), t_grid, v=0.6, nu=0.05, sigma=0.20, num_samples=3000, dt=0.001, seed=999
    )
    mean_ref_T_new = mc_ref["mean"][:, -1].detach().cpu().numpy()
    var_ref_T_new = mc_ref["var"][:, -1].detach().cpu().numpy()
    max_diff_m = float(np.max(np.abs(mean_ref_T_new - payload["mean_ref_T"])))
    max_diff_v = float(np.max(np.abs(var_ref_T_new - payload["var_ref_T"])))
    print(f"[AdvDiff] MC verification max_abs_diff: mean_T={max_diff_m:.3e}, var_T={max_diff_v:.3e}")
    if max_diff_m > 1e-2 or max_diff_v > 1e-2:
        raise RuntimeError(f"AdvDiff MC reference mismatch: {max_diff_m}, {max_diff_v}")

    def _run():
        return model(
            u0_t,
            th_test,
            x_grid,
            t_grid,
            chaos_feats,
            return_derivs=False,
            noise_amp=sig_t,
            chaos_orders=orders,
        )["u"].squeeze(0)

    infer_ms = _measure_median_infer_ms(_run, warmup=3, repeats=20)
    with torch.no_grad():
        modes = _run()
    m_pred, v_pred = compute_wce_statistics(modes)

    rel_m = float(relative_l2_error(m_pred, mc_ref["mean"]))
    rel_v = float(relative_l2_error(v_pred, mc_ref["var"]))
    w1_t = _gaussian_w1_T(m_pred, v_pred, mc_ref["samples_final"], device)

    payload["pi_wce_ours__mean_T"] = m_pred[:, -1].detach().cpu().numpy().astype(np.float32)
    payload["pi_wce_ours__var_T"] = v_pred[:, -1].detach().cpu().numpy().astype(np.float32)
    np.savez(npz_path, **payload)

    return {
        "rel_l2_mean": rel_m,
        "rel_l2_var": rel_v,
        "w1_T": w1_t,
        "infer_time_ms": infer_ms,
    }


def _update_burgers(
    base_dir: Path, device: torch.device, burgers_ckpt: str = "checkpoint_last.pt"
) -> Dict[str, float]:
    npz_path = base_dir / "responses_burgers.npz"
    raw = np.load(npz_path)
    payload: Dict[str, np.ndarray] = {k: raw[k] for k in raw.files}

    cfg = load_config("configs/burgers_v3.yaml")
    set_seed(42)
    wce_cfg = cfg["wce"]
    kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
    m_total = kx * kt
    index_set = MultiIndexSet(num_modes_k=m_total, max_order_p=wce_cfg["chaos_order_P"])
    triple_product = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)
    orders = index_set.orders.to(device)

    ckpt_path = Path("results/kaggle_v3_final/burgers_v3_s42") / burgers_ckpt
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    t_proj_key = "trunk_t_net.u_proj.weight"
    if t_proj_key in sd:
        t_in_dim = int(sd[t_proj_key].shape[1])
        expected_dim = 1 + 2 * int(cfg["model"].get("num_fourier_t", 0))
        if t_in_dim != expected_dim and (t_in_dim - 1) % 2 == 0:
            cfg["model"]["num_fourier_t"] = (t_in_dim - 1) // 2

    model = build_v3_model(
        cfg,
        param_dim=2,
        chaos_feat_dim=chaos_feats.shape[1],
        num_modes=index_set.num_indices,
        device=device,
        advdiff_override=False,
    )
    model.load_state_dict(sd)
    model.eval()

    x_grid = torch.tensor(payload["x_eval"], dtype=torch.float32, device=device)
    u0_t = torch.tensor(payload["u0_test"], dtype=torch.float32, device=device).unsqueeze(0)
    t_grid = torch.linspace(0.0, 1.0, 21, device=device)

    prob = cfg["problem"]
    nu_t = torch.tensor([0.03], device=device)
    sig_t = torch.tensor([0.30], device=device)
    th_test = _normalize_burgers_theta(nu_t, sig_t, prob)

    mc_ref = solve_mc_burgers_1d(
        u0_t.squeeze(0),
        t_grid,
        nu=0.03,
        sigma=0.30,
        num_modes_kx=kx,
        noise_type="multiplicative",
        num_samples=3000,
        dt=0.001,
        seed=999,
    )
    mean_ref_T_new = mc_ref["mean"][:, -1].detach().cpu().numpy()
    var_ref_T_new = mc_ref["var"][:, -1].detach().cpu().numpy()
    max_diff_m = float(np.max(np.abs(mean_ref_T_new - payload["mean_ref_T"])))
    max_diff_v = float(np.max(np.abs(var_ref_T_new - payload["var_ref_T"])))
    print(f"[Burgers] MC verification max_abs_diff: mean_T={max_diff_m:.3e}, var_T={max_diff_v:.3e}")
    if max_diff_m > 1e-2 or max_diff_v > 1e-2:
        raise RuntimeError(f"Burgers MC reference mismatch: {max_diff_m}, {max_diff_v}")

    def _run():
        return model(
            u0_t,
            th_test,
            x_grid,
            t_grid,
            chaos_feats,
            return_derivs=False,
            noise_amp=sig_t,
            chaos_orders=orders,
        )["u"].squeeze(0)

    infer_ms = _measure_median_infer_ms(_run, warmup=3, repeats=20)
    with torch.no_grad():
        modes = _run()
    m_pred, v_pred = compute_wce_statistics(modes)

    rel_m = float(relative_l2_error(m_pred, mc_ref["mean"]))
    rel_v = float(relative_l2_error(v_pred, mc_ref["var"]))
    w1_t = _gaussian_w1_T(m_pred, v_pred, mc_ref["samples_final"], device)

    # Classical WCE terminal reference (same truncation Kx=3, Kt=5, P=2)
    u_wce_T = solve_classical_wce_burgers(
        u0_t.squeeze(0), 0.03, 0.30, index_set, triple_product, kx, kt, dt=1e-3, t_max=1.0
    )
    wce_mean_T_3d, wce_var_T_3d = compute_wce_statistics(u_wce_T.unsqueeze(-1))
    wce_mean_T = wce_mean_T_3d.squeeze(-1)
    wce_var_T = wce_var_T_3d.squeeze(-1)
    wce_rel_m_T = float(relative_l2_error(wce_mean_T, mc_ref["mean"][:, -1]))
    wce_rel_v_T = float(relative_l2_error(wce_var_T, mc_ref["var"][:, -1]))
    print(f"[Burgers] Classical WCE terminal RelL2 vs MC: mean_T={wce_rel_m_T:.4f}, var_T={wce_rel_v_T:.4f}")

    payload["pi_wce_ours__mean_T"] = m_pred[:, -1].detach().cpu().numpy().astype(np.float32)
    payload["pi_wce_ours__var_T"] = v_pred[:, -1].detach().cpu().numpy().astype(np.float32)
    payload["classical_wce__mean_T"] = wce_mean_T.detach().cpu().numpy().astype(np.float32)
    payload["classical_wce__var_T"] = wce_var_T.detach().cpu().numpy().astype(np.float32)
    np.savez(npz_path, **payload)

    return {
        "rel_l2_mean": rel_m,
        "rel_l2_var": rel_v,
        "w1_T": w1_t,
        "infer_time_ms": infer_ms,
    }


def _print_sorted_table(metrics: Dict, bench: str) -> None:
    print(f"\n=== {bench.upper()} (sorted by w1_T) ===")
    rows = sorted(metrics[bench].items(), key=lambda kv: kv[1]["w1_T"])
    print(f"{'Model':32s} | {'RelL2(E)':>9s} | {'RelL2(Var)':>10s} | {'W1(T)':>8s}")
    print("-" * 68)
    for _, m in rows:
        print(
            f"{m['label']:32s} | {m['rel_l2_mean']:9.4f} | {m['rel_l2_var']:10.4f} | {m['w1_T']:8.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Update Fig. 7 with v3 checkpoints.")
    parser.add_argument("--burgers-ckpt", type=str, default="checkpoint_last.pt")
    args = parser.parse_args()

    base_dir = Path("results/baseline_suite_gpu")
    _backup_if_needed(
        base_dir,
        ("responses_advdiff.npz", "responses_burgers.npz", "metrics_10baselines.json"),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating v3 seed 42 checkpoints on {device} (burgers_ckpt={args.burgers_ckpt})...")

    adv_res = _update_advdiff(base_dir, device)
    bur_res = _update_burgers(base_dir, device, burgers_ckpt=args.burgers_ckpt)

    metrics_path = base_dir / "metrics_10baselines.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    metrics["advdiff"]["pi_wce_ours"].update(
        {
            "label": "PI-WCE-DeepONet (Ours)",
            "rel_l2_mean": adv_res["rel_l2_mean"],
            "rel_l2_var": adv_res["rel_l2_var"],
            "w1_T": adv_res["w1_T"],
            "train_time_s": 1016.5,
            "infer_time_ms": adv_res["infer_time_ms"],
            "epochs_used": 5000,
            "note": "v3 seed 42; label-free val-selected checkpoint",
        }
    )
    bur_note = (
        "v3 seed 42; physical-Parseval-residual-selected checkpoint (final epoch)"
        if args.burgers_ckpt == "checkpoint_last.pt"
        else f"v3 seed 42; {args.burgers_ckpt}"
    )
    metrics["burgers"]["pi_wce_ours"].update(
        {
            "label": "PI-WCE-DeepONet (Ours)",
            "rel_l2_mean": bur_res["rel_l2_mean"],
            "rel_l2_var": bur_res["rel_l2_var"],
            "w1_T": bur_res["w1_T"],
            "train_time_s": 2906.3,
            "infer_time_ms": bur_res["infer_time_ms"],
            "epochs_used": 8000,
            "note": bur_note,
        }
    )

    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    _print_sorted_table(metrics, "advdiff")
    _print_sorted_table(metrics, "burgers")


if __name__ == "__main__":
    main()
