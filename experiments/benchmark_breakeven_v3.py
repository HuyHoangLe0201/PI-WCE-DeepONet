"""Measure CPU inference speed and break-even query count for PI-WCE-DeepONet v3
against the classical intrusive WCE solver timing in ``classical_wce_breakeven.json``.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from experiments.run_kaggle_v3_suite import build_v3_model
from src.solvers import sample_periodic_initial_conditions
from src.utils import load_config, set_seed
from src.wce import MultiIndexSet


def main() -> None:
    cfg = load_config("configs/burgers_v3.yaml")
    set_seed(42)
    device = torch.device("cpu")
    prob = cfg["problem"]
    wce_cfg = cfg["wce"]
    kx = wce_cfg["num_spatial_modes_Kx"]
    kt = wce_cfg["num_temporal_modes_Kt"]
    m_total = kx * kt

    index_set = MultiIndexSet(num_modes_k=m_total, max_order_p=wce_cfg["chaos_order_P"])
    chaos_feats = index_set.features(device=device)
    orders = index_set.orders.to(device)

    ckpt_path = Path("results/kaggle_v3_final/burgers_v3_s42/checkpoint_last.pt")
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

    x_grid = torch.linspace(0.0, 1.0, 65, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, 21, device=device)
    gen = torch.Generator(device=device).manual_seed(2026)
    u0 = sample_periodic_initial_conditions(1, x_grid, generator=gen).squeeze(0)

    nu_lo, nu_hi = prob["viscosity_range"]
    s_lo, s_hi = prob["noise_amplitude_range"]
    theta_norm = torch.tensor(
        [[2.0 * (0.04 - nu_lo) / (nu_hi - nu_lo) - 1.0, 2.0 * (0.15 - s_lo) / (s_hi - s_lo) - 1.0]],
        device=device,
    )
    sig_t = torch.tensor([0.15], device=device)
    u0_b = u0.unsqueeze(0)

    with torch.no_grad():
        for _ in range(5):
            _ = model(
                u0_b,
                theta_norm,
                x_grid,
                t_grid,
                chaos_feats,
                return_derivs=False,
                noise_amp=sig_t,
                chaos_orders=orders,
            )
        inf_times = []
        for _ in range(20):
            t0 = time.perf_counter()
            _ = model(
                u0_b,
                theta_norm,
                x_grid,
                t_grid,
                chaos_feats,
                return_derivs=False,
                noise_amp=sig_t,
                chaos_orders=orders,
            )
            inf_times.append(time.perf_counter() - t0)
    pi_infer_sec = sum(inf_times) / len(inf_times)

    base_path = Path("results/q1/classical_wce_breakeven.json")
    base_data = json.loads(base_path.read_text(encoding="utf-8"))
    classical_wce_sec = float(base_data["classical_wce_sec_per_query_cpu"])

    train_time_gpu_sec = 2906.3
    speedup = classical_wce_sec / pi_infer_sec
    breakeven = math.ceil(train_time_gpu_sec / max(1e-9, classical_wce_sec - pi_infer_sec))

    out = {
        "benchmark": "1D Stochastic Burgers (M=15, J=136, Nx=64, dt=1e-3)",
        "classical_wce_sec_per_query_cpu": classical_wce_sec,
        "pi_wce_v3_infer_sec_per_query_cpu": pi_infer_sec,
        "infer_speedup_vs_classical_wce_cpu": speedup,
        "pi_wce_v3_train_sec_tesla_t4": train_time_gpu_sec,
        "breakeven_queries": breakeven,
        "note": (
            "Classical WCE CPU timing carried over from classical_wce_breakeven.json; "
            "PI-WCE v3 (seed 42, 8000 epochs on Tesla T4, 2906.3 s) timed over 20 CPU passes "
            "after 5 warm-ups."
        ),
    }
    out_path = Path("results/q1/classical_wce_breakeven_v3.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
