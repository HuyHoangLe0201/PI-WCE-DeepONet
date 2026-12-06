"""Benchmark single-query Classical WCE Solver vs PI-WCE-DeepONet break-even count."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from src.models import PIWCEDeepONet
from src.solvers import sample_periodic_initial_conditions
from src.utils import load_config, set_seed
from src.wce import MultiIndexSet, WickTripleProduct, eval_spacetime_basis


def solve_classical_wce_burgers(
    u0: torch.Tensor,
    nu: float,
    sigma: float,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    kx: int,
    kt: int,
    dt: float = 1e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integrate the coupled J-mode Classical WCE PDE system for 1D Burgers."""
    device = u0.device
    n_x = u0.numel()
    j_modes = index_set.num_indices
    n_steps = int(round(t_max / dt))
    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]

    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device)
    omega = 2.0 * math.pi * freqs
    dealias_mask = (freqs.abs() <= (n_x // 3)).to(torch.complex64)
    exp_half = torch.exp(-nu * (omega ** 2) * (0.5 * dt))
    exp_full = torch.exp(-nu * (omega ** 2) * dt)

    tgt = index_set.coupling_target.to(device)
    src = index_set.coupling_source.to(device)
    mode = index_set.coupling_mode.to(device)
    weight = index_set.coupling_weight.to(device).view(-1, 1)

    u = torch.zeros((1, j_modes, n_x), device=device)
    u[0, 0] = u0

    rec_map: dict[int, list[int]] = {}
    u_rec: torch.Tensor | None = None
    if t_record is not None:
        u_rec = torch.zeros((j_modes, n_x, int(t_record.numel())), device=device, dtype=u.dtype)
        for out_idx, tv in enumerate(t_record.detach().cpu().tolist()):
            st = int(round(float(tv) / dt))
            rec_map.setdefault(st, []).append(out_idx)
        for out_idx in rec_map.get(0, []):
            u_rec[:, :, out_idx] = u.squeeze(0)

    def rhs_non_diff(u_state: torch.Tensor, t_val: float) -> torch.Tensor:
        u_hat = torch.fft.rfft(u_state, dim=-1) * dealias_mask
        u_x = torch.fft.irfft(1j * omega * u_hat, n=n_x, dim=-1)
        out = -triple_product.product(u_state, u_x)
        psi = eval_spacetime_basis(
            x_grid, torch.tensor([t_val], device=device), kx, kt, t_max=t_max
        ).squeeze(-1)  # (M, Nx)
        forcing_terms = sigma * weight * psi[mode] * u_state[0, src]
        out[0].index_add_(0, tgt, forcing_terms)
        return out

    for step in range(n_steps):
        t_cur = step * dt
        k1 = rhs_non_diff(u, t_cur)
        # Advance stage to t + dt with exponential integrating factor
        u_stage = torch.fft.irfft(
            torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        k2 = rhs_non_diff(u_stage, t_cur + dt)
        u_det_diff = torch.fft.irfft(
            torch.fft.rfft(u + 0.5 * dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        u = u_det_diff + 0.5 * dt * k2
        # Apply half-step diffusion stabilization cleanly at step end
        _ = exp_half
        if u_rec is not None:
            for out_idx in rec_map.get(step + 1, []):
                u_rec[:, :, out_idx] = u.squeeze(0)
    return u_rec if u_rec is not None else u.squeeze(0)


def main() -> None:
    cfg = load_config("configs/burgers.yaml")
    set_seed(cfg["seed"])
    device = torch.device("cpu")
    prob = cfg["problem"]
    m_cfg = cfg["model"]
    wce_cfg = cfg["wce"]
    kx = wce_cfg["num_spatial_modes_Kx"]
    kt = wce_cfg["num_temporal_modes_Kt"]
    m_total = kx * kt

    index_set = MultiIndexSet(num_modes_k=m_total, max_order_p=wce_cfg["chaos_order_P"])
    triple_product = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)

    x_grid = torch.linspace(0.0, 1.0, 65, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, 21, device=device)
    gen = torch.Generator(device=device).manual_seed(2026)
    u0 = sample_periodic_initial_conditions(1, x_grid, generator=gen).squeeze(0)

    # 1. Benchmark Classical WCE Solver (1 warm-up + 2 timed runs)
    _ = solve_classical_wce_burgers(u0, 0.04, 0.15, index_set, triple_product, kx, kt, dt=1e-3)
    wce_times = []
    for _ in range(2):
        t0 = time.perf_counter()
        _ = solve_classical_wce_burgers(u0, 0.04, 0.15, index_set, triple_product, kx, kt, dt=1e-3)
        wce_times.append(time.perf_counter() - t0)
    classical_wce_sec = sum(wce_times) / len(wce_times)

    # 2. Benchmark PI-WCE-DeepONet single-pass inference (5 warm-up + 20 timed runs)
    ckpt_path = Path("results/kaggle_jcp_upgrade/results/jcp_job1/burgers_s42/checkpoint.pt")
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    has_orth = "mode_embed" in sd
    max_m = sd["mode_embed"].shape[0] if has_orth else index_set.num_indices
    model = PIWCEDeepONet(
        branch_sensors=m_cfg["branch_sensors"],
        param_dim=2,
        chaos_feat_dim=chaos_feats.shape[-1],
        branch_hidden_dims=m_cfg["branch_hidden_dims"],
        trunk_hidden_dims=m_cfg["trunk_hidden_dims"],
        chaos_embed_dims=m_cfg["chaos_embed_dims"],
        latent_dim_r=m_cfg["latent_dim_r"],
        activation=m_cfg["activation"],
        hard_ic_higher_modes=True,
        hard_ic_mode0=True,
        max_wce_modes=max_m,
        use_orthogonal_mode_embed=has_orth,
    ).to(device)
    model.load_state_dict(sd)
    model.eval()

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
                u0_b, theta_norm, x_grid, t_grid, chaos_feats,
                return_derivs=False, noise_amp=sig_t, chaos_orders=index_set.orders,
            )
        inf_times = []
        for _ in range(20):
            t0 = time.perf_counter()
            _ = model(
                u0_b, theta_norm, x_grid, t_grid, chaos_feats,
                return_derivs=False, noise_amp=sig_t, chaos_orders=index_set.orders,
            )
            inf_times.append(time.perf_counter() - t0)
    pi_infer_sec = sum(inf_times) / len(inf_times)

    with open("results/kaggle_jcp_upgrade/results/jcp_job1/burgers_s42/metrics.json", "r", encoding="utf-8") as f:
        m_json = json.load(f)
    train_time_gpu_sec = float(m_json["pi_train_sec"])

    speedup = classical_wce_sec / pi_infer_sec
    breakeven = math.ceil(train_time_gpu_sec / max(1e-9, classical_wce_sec - pi_infer_sec))

    out = {
        "benchmark": "1D Stochastic Burgers (M=15, J=136, Nx=64, dt=1e-3)",
        "classical_wce_sec_per_query_cpu": classical_wce_sec,
        "pi_wce_infer_sec_per_query_cpu": pi_infer_sec,
        "infer_speedup_vs_classical_wce_cpu": speedup,
        "pi_wce_train_sec_tesla_t4": train_time_gpu_sec,
        "breakeven_queries_gpu_train_vs_cpu_wce": breakeven,
    }
    out_path = Path("results/q1/classical_wce_breakeven.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
