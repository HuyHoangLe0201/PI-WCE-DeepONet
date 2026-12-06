"""Controlled Phase B CPU A/B sweep via fine-tuning from converged Burgers v3 s42."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch

from experiments.benchmark_classical_wce_breakeven import solve_classical_wce_burgers
from experiments.run_10baselines_suite import _normalize_burgers_theta, _sample_ic_pair
from experiments.run_kaggle_v3_suite import (
    VAL_METRICS,
    _compute_val_pde_with_sig,
    build_v3_model,
    train_and_eval_burgers_v3,
)
from src.solvers import sample_periodic_initial_conditions
from src.training import compute_burgers_wce_loss, relative_l2_error
from src.utils import load_config, set_seed
from src.wce import MultiIndexSet, WickTripleProduct

DEV_REGIMES = [
    ("dev_in", 0.05, 0.12),
    ("dev_edge", 0.03, 0.20),
]


def _load_v3_cfg_and_ckpt(ckpt_path: Path, device: torch.device):
    cfg = load_config("configs/burgers_v3.yaml")
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    t_proj_key = "trunk_t_net.u_proj.weight"
    if t_proj_key in sd:
        t_in_dim = int(sd[t_proj_key].shape[1])
        expected_dim = 1 + 2 * int(cfg["model"].get("num_fourier_t", 0))
        if t_in_dim != expected_dim and (t_in_dim - 1) % 2 == 0:
            cfg["model"]["num_fourier_t"] = (t_in_dim - 1) // 2
    return cfg, sd


def _compute_dev_diagnostics(ckpt_path: Path, cfg: Dict, device: torch.device) -> Dict:
    prob, wce_cfg = cfg["problem"], cfg["wce"]
    kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
    index_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=wce_cfg["chaos_order_P"])
    triple_cpu = WickTripleProduct(index_set)
    chaos_feats = index_set.features(device=device)
    orders_dev = index_set.orders.to(device)
    orders_cpu = index_set.orders

    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = build_v3_model(cfg, 2, chaos_feats.shape[-1], index_set.num_indices, device)
    model.load_state_dict(sd)
    model.eval()

    x64_cpu = torch.linspace(0.0, 1.0, 65)[:-1]
    u0_dev_cpu = sample_periodic_initial_conditions(
        1, x64_cpu, generator=torch.Generator(device="cpu").manual_seed(3030)
    )
    x64_dev = x64_cpu.to(device)
    u0_dev = u0_dev_cpu.to(device)

    dev_res: Dict[str, Dict[str, float]] = {}
    t_one = torch.tensor([1.0], device=device)
    for rname, nu_v, sig_v in DEV_REGIMES:
        u_wce_T = solve_classical_wce_burgers(
            u0_dev_cpu.squeeze(0), nu=nu_v, sigma=sig_v, index_set=index_set,
            triple_product=triple_cpu, kx=kx, kt=kt, dt=1e-3, t_max=1.0,
        )
        m_wce_T = u_wce_T[0]
        v_wce_T = (u_wce_T[1:] ** 2).sum(dim=0)

        th_t = _normalize_burgers_theta(
            torch.tensor([nu_v], device=device), torch.tensor([sig_v], device=device), prob
        )
        sig_t = torch.tensor([sig_v], device=device)
        with torch.no_grad():
            u_nn_T = model(
                u0_dev, th_t, x64_dev, t_one, chaos_feats,
                return_derivs=False, noise_amp=sig_t, chaos_orders=orders_dev,
            )["u"].squeeze(0)[:, :, -1].cpu()
        m_nn_T = u_nn_T[0]
        v_nn_T = (u_nn_T[1:] ** 2).sum(dim=0)

        dev_res[rname] = {
            "mean_T": float(relative_l2_error(m_nn_T, m_wce_T)),
            "var_T": float(relative_l2_error(v_nn_T, v_wce_T)),
            "p0": float(relative_l2_error(u_nn_T[orders_cpu == 0], u_wce_T[orders_cpu == 0])),
            "p1": float(relative_l2_error(u_nn_T[orders_cpu == 1], u_wce_T[orders_cpu == 1])),
            "p2": float(relative_l2_error(u_nn_T[orders_cpu == 2], u_wce_T[orders_cpu == 2])),
        }
    return dev_res


def _eval_init_only(base_ckpt: Path, out_dir: Path, device: torch.device) -> None:
    set_seed(42)
    cfg, sd = _load_v3_cfg_and_ckpt(base_ckpt, device)
    prob, wce_cfg, t_cfg = cfg["problem"], cfg["wce"], cfg["training"]
    kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
    index_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=wce_cfg["chaos_order_P"])
    triple = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)
    orders = index_set.orders.to(device)

    x_sensors = torch.linspace(0.0, 1.0, cfg["model"]["branch_sensors"] + 1, device=device)[:-1]
    val_gen = torch.Generator(device="cpu").manual_seed(777)
    u0_val, _ = _sample_ic_pair(8, x_sensors.cpu(), x_sensors.cpu(), val_gen)
    nu_val_t = torch.empty(8).uniform_(*prob["viscosity_range"], generator=val_gen).to(device)
    sig_val_t = torch.empty(8).uniform_(*prob["noise_amplitude_range"], generator=val_gen).to(device)
    u0_val = u0_val.to(device)
    th_val = _normalize_burgers_theta(nu_val_t, sig_val_t, prob)
    t_val = torch.linspace(0.0, 1.0, 101, device=device)

    model = build_v3_model(cfg, 2, chaos_feats.shape[-1], index_set.num_indices, device)
    model.load_state_dict(sd)
    val_pde = _compute_val_pde_with_sig(
        model,
        u0_val,
        th_val,
        sig_val_t,
        x_sensors,
        t_val,
        chaos_feats,
        orders,
        lambda pv: compute_burgers_wce_loss(
            pv, u0_val, nu_val_t, sig_val_t, x_sensors, t_val, index_set, triple, kx, kt, index_set.p,
            lambda_ic=t_cfg["lambda_ic"], parseval_loss=True, causal_eps=0.0,
            order0_weight=1.0, order1_weight=1.0, order2_weight=1.0,
        ),
    )
    dev_res = _compute_dev_diagnostics(base_ckpt, cfg, device)

    base_metrics = json.loads((base_ckpt.parent / "metrics.json").read_text(encoding="utf-8"))
    run_dir = out_dir / "init" / "burgers_v3_s42"
    run_dir.mkdir(parents=True, exist_ok=True)
    init_metrics = {
        "seed": 42,
        "train_sec": 0.0,
        "best_epoch": 0,
        "best_val_residual": val_pde,
        "regimes": base_metrics["regimes"],
    }
    (run_dir / "metrics.json").write_text(json.dumps(init_metrics, indent=2), encoding="utf-8")
    (run_dir / "dev_metrics.json").write_text(json.dumps(dev_res, indent=2), encoding="utf-8")
    print(f"[init] val_pde={val_pde:.4f} | dev={dev_res}")


def _apply_variant(cfg: Dict, variant: str) -> None:
    if variant == "ctrl":
        return
    if variant == "w1x5":
        cfg["training"]["order1_weight"] = 10.0
    elif variant == "c0":
        cfg["training"]["causal_eps"] = 0.0
    elif variant == "w2x4":
        cfg["training"]["order2_weight"] = 2.0
    else:
        raise ValueError(f"Unknown variant: {variant}")


def summarize(out_dir: Path) -> List[Dict]:
    order = ["init", "ctrl", "w1x5", "c0", "w2x4"]
    rows: List[Dict] = []
    seen = set()
    candidates = [out_dir / n / "burgers_v3_s42" for n in order if (out_dir / n / "burgers_v3_s42" / "dev_metrics.json").exists()]
    for p in sorted(out_dir.glob("*/burgers_v3_s42")):
        if p not in candidates and (p / "dev_metrics.json").exists():
            candidates.append(p)
    for rdir in candidates:
        tag = rdir.parent.name
        if tag in seen:
            continue
        seen.add(tag)
        m = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
        dev = json.loads((rdir / "dev_metrics.json").read_text(encoding="utf-8"))
        ood = m["regimes"]["OOD"]
        di = dev["dev_in"]
        de = dev["dev_edge"]
        rows.append(
            {
                "tag": tag,
                "val_pde": m["best_val_residual"],
                "best_ep": m["best_epoch"],
                "di_var_T": di["var_T"],
                "di_p1": di["p1"],
                "di_p2": di["p2"],
                "di_mean_T": di["mean_T"],
                "de_var_T": de["var_T"],
                "de_p1": de["p1"],
                "de_p2": de["p2"],
                "de_mean_T": de["mean_T"],
                "dev_var_avg": 0.5 * (di["var_T"] + de["var_T"]),
                "dev_mean_avg": 0.5 * (di["mean_T"] + de["mean_T"]),
                "test_ood_E_T": ood["rel_l2_mean_T"],
                "test_ood_V_T": ood["rel_l2_var_T"],
                "sec": m["train_sec"],
            }
        )
    header = (
        f"{'Var':<10} | {'ValPDE':>8} | {'Ep':>3} | "
        f"{'dev_in(V/p1/p2/M)':>23} | {'dev_edge(V/p1/p2/M)':>23} | "
        f"{'avgV':>6} | {'avgM':>6} | {'reported only TestOOD(E_T/V_T)':>30} | {'Sec':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        di_s = f"{r['di_var_T']:.3f}/{r['di_p1']:.3f}/{r['di_p2']:.3f}/{r['di_mean_T']:.3f}"
        de_s = f"{r['de_var_T']:.3f}/{r['de_p1']:.3f}/{r['de_p2']:.3f}/{r['de_mean_T']:.3f}"
        to_s = f"{r['test_ood_E_T']:.4f}/{r['test_ood_V_T']:.4f}"
        print(
            f"{r['tag']:<10} | {r['val_pde']:8.5f} | {r['best_ep']:3d} | "
            f"{di_s:>23} | {de_s:>23} | {r['dev_var_avg']:6.4f} | {r['dev_mean_avg']:6.4f} | {to_s:>30} | {r['sec']:6.1f}"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase B Burgers v3 fine-tuning CPU sweep.")
    parser.add_argument("--variant", choices=["ctrl", "w1x5", "c0", "w2x4"], default="ctrl")
    parser.add_argument("--init-ckpt", type=str, default="checkpoint.pt")
    parser.add_argument("--val-metric", choices=list(VAL_METRICS), default="sigma_norm")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--val-every", type=int, default=50)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--out", type=str, default="results/_sweep_v4ft")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--init-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt = Path("results/kaggle_v3_final/burgers_v3_s42") / args.init_ckpt

    if args.summarize:
        summarize(out_dir)
        return

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    if args.init_only:
        _eval_init_only(base_ckpt, out_dir, device)
        return

    cfg, sd = _load_v3_cfg_and_ckpt(base_ckpt, device)
    cfg["training"]["ema_decay"] = 0.0
    _apply_variant(cfg, args.variant)

    run_tag = f"{args.variant}_last" if args.init_ckpt == "checkpoint_last.pt" else args.variant
    run_out = out_dir / run_tag
    run_out.mkdir(parents=True, exist_ok=True)
    train_and_eval_burgers_v3(
        cfg,
        42,
        device,
        run_out,
        args.epochs,
        bs_override=args.bs,
        val_every_override=args.val_every,
        ema_decay_override=0.0,
        init_state=sd,
        lr_override=args.lr,
        val_metric=args.val_metric,
    )
    ckpt_best = run_out / "burgers_v3_s42" / "checkpoint.pt"
    dev_res = _compute_dev_diagnostics(ckpt_best, cfg, device)
    (run_out / "burgers_v3_s42" / "dev_metrics.json").write_text(
        json.dumps(dev_res, indent=2), encoding="utf-8"
    )
    print(f"[{run_tag} dev_metrics] {dev_res}", flush=True)


if __name__ == "__main__":
    main()
