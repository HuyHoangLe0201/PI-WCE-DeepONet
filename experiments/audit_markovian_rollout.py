"""Zero-retraining multi-window Markovian operator rollout audit (Eq. 26).

Evaluates pre-trained 3-seed PI-WCE-DeepONet v3 models over multi-window horizons
T_long > 1 against exact analytical Ito moments / 10,000-path MC, single-window
global Classical WCE (K_t fixed), and direct single-window neural t-extrapolation.

Saves outputs to ``results/revision/markovian_rollout_audit.json``.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

from experiments.revision_utils import (
    load_selected_v3_ensemble,
    normalize_ac_theta,
    normalize_advdiff_theta,
    solve_classical_wce_allen_cahn_vec,
)
from src.solvers import (
    solve_deterministic_advection_diffusion,
    solve_exact_wce_advection_diffusion,
    solve_mc_allen_cahn_1d,
)
from src.training import relative_l2_error
from src.wce import MultiIndexSet, WickTripleProduct, eval_wick_hermite_basis

SEEDS = (42, 43, 44)


def _agg(vals: Sequence[float]) -> Dict:
    v_list = [float(v) for v in vals]
    return {
        "mean": float(statistics.mean(v_list)),
        "std": float(statistics.stdev(v_list)) if len(v_list) > 1 else 0.0,
        "seeds": v_list,
    }


def _run_markov_rollout(
    model: torch.nn.Module,
    u0: torch.Tensor,
    theta_norm: torch.Tensor,
    sigma: float,
    x_grid: torch.Tensor,
    chaos_feats: torch.Tensor,
    idx_set: MultiIndexSet,
    num_windows: int,
    steps_per_window: int,
    n_paths: int = 2048,
    chunk_size: int = 256,
    rollout_seed: int = 123,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Execute Eq. (26) zero-retraining multi-window Markovian operator composition."""
    t_win = torch.linspace(0.0, 1.0, steps_per_window + 1, device=u0.device, dtype=u0.dtype)
    gen = torch.Generator(device=u0.device).manual_seed(rollout_seed)
    n_x = u0.numel()
    paths_cur = u0.unsqueeze(0).expand(n_paths, n_x).clone()

    mean_segs: List[torch.Tensor] = []
    var_segs: List[torch.Tensor] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for w_idx in range(num_windows):
            xi = torch.randn((n_paths, idx_set.k), device=u0.device, generator=gen)
            h_vals = eval_wick_hermite_basis(xi, idx_set)  # (n_paths, J)
            next_paths = torch.empty((n_paths, n_x, steps_per_window + 1), device=u0.device, dtype=u0.dtype)

            if w_idx == 0:
                sig_t = torch.tensor([sigma], device=u0.device, dtype=u0.dtype)
                modes = model(
                    u0.unsqueeze(0),
                    theta_norm,
                    x_grid,
                    t_win,
                    chaos_feats,
                    noise_amp=sig_t,
                    chaos_orders=idx_set.orders,
                    return_derivs=False,
                )["u"][0]  # (J, N_x, N_t)
                next_paths = torch.einsum("nj,jxt->nxt", h_vals, modes)
            else:
                for start in range(0, n_paths, chunk_size):
                    end = min(n_paths, start + chunk_size)
                    cur_b = end - start
                    th_b = theta_norm.expand(cur_b, -1)
                    sig_b = torch.full((cur_b,), sigma, device=u0.device, dtype=u0.dtype)
                    modes_b = model(
                        paths_cur[start:end],
                        th_b,
                        x_grid,
                        t_win,
                        chaos_feats,
                        noise_amp=sig_b,
                        chaos_orders=idx_set.orders,
                        return_derivs=False,
                    )["u"]  # (cur_b, J, N_x, N_t)
                    next_paths[start:end] = torch.einsum("nj,njxt->nxt", h_vals[start:end], modes_b)

            sl = slice(None) if w_idx == 0 else slice(1, None)
            mean_segs.append(next_paths[:, :, sl].mean(dim=0))
            var_segs.append(next_paths[:, :, sl].var(dim=0, unbiased=False))
            paths_cur = next_paths[:, :, -1]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return torch.cat(mean_segs, dim=-1), torch.cat(var_segs, dim=-1), elapsed_ms


def _run_direct_extrap(
    model: torch.nn.Module,
    u0: torch.Tensor,
    theta_norm: torch.Tensor,
    sigma: float,
    x_grid: torch.Tensor,
    t_full: torch.Tensor,
    chaos_feats: torch.Tensor,
    idx_set: MultiIndexSet,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate single-window trained operator directly beyond t > 1 without rollout."""
    with torch.no_grad():
        out = model(
            u0.unsqueeze(0),
            theta_norm,
            x_grid,
            t_full,
            chaos_feats,
            noise_amp=torch.tensor([sigma], device=u0.device, dtype=u0.dtype),
            chaos_orders=idx_set.orders,
            return_derivs=False,
        )["u"][0]
    return out[0], (out[1:] ** 2).sum(dim=0)


def _eval_case_advdiff() -> Dict:
    models, cfg, idx_ad = load_selected_v3_ensemble("advdiff", seeds=SEEDS)
    feats = idx_ad.features()
    nx = 64
    xg = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    u0 = 1.0 + 0.25 * torch.sin(2.0 * math.pi * xg) + 0.15 * torch.cos(4.0 * math.pi * xg)
    v, nu, sigma = 0.5, 0.04, 0.35
    num_win, spw = 4, 20
    t_long = float(num_win)
    t_full = torch.linspace(0.0, t_long, num_win * spw + 1)
    th = normalize_advdiff_theta(torch.tensor([v]), torch.tensor([nu]), torch.tensor([sigma]), cfg["problem"])

    # Exact Ito moments & single-window global Classical WCE on [0, T_long]
    u_det = solve_deterministic_advection_diffusion(u0.unsqueeze(0), t_full, torch.tensor([v]), torch.tensor([nu]))[0]
    var_ex = (u_det ** 2) * (torch.exp((sigma ** 2) * t_full).unsqueeze(0) - 1.0)
    modes_glob = solve_exact_wce_advection_diffusion(
        u0.unsqueeze(0), t_full, torch.tensor([v]), torch.tensor([nu]), torch.tensor([sigma]), idx_ad, t_max=t_long
    )[0]
    var_glob = (modes_glob[1:] ** 2).sum(dim=0)

    per_seed_roll, per_seed_extrap = [], []
    for seed, model in models:
        m_roll, v_roll, dt_ms = _run_markov_rollout(
            model, u0, th, sigma, xg, feats, idx_ad, num_windows=num_win, steps_per_window=spw, rollout_seed=100 + seed
        )
        m_ext, v_ext = _run_direct_extrap(model, u0, th, sigma, xg, t_full, feats, idx_ad)
        per_seed_roll.append(
            {
                "seed": seed,
                "rel_l2_mean": relative_l2_error(m_roll, u_det),
                "rel_l2_var": relative_l2_error(v_roll, var_ex),
                "rel_l2_var_T": relative_l2_error(v_roll[:, -1], var_ex[:, -1]),
                "rollout_ms": dt_ms,
            }
        )
        per_seed_extrap.append(
            {
                "seed": seed,
                "rel_l2_mean": relative_l2_error(m_ext, u_det),
                "rel_l2_var": relative_l2_error(v_ext, var_ex),
                "rel_l2_var_T": relative_l2_error(v_ext[:, -1], var_ex[:, -1]),
            }
        )

    return {
        "benchmark": "Advection-Diffusion (OOD sigma=0.35, T_long=4.0, S=4)",
        "T_long": t_long,
        "S_windows": num_win,
        "reference": "Exact Ito exponential variance",
        "single_window_classical_wce": {
            "rel_l2_mean": relative_l2_error(modes_glob[0], u_det),
            "rel_l2_var": relative_l2_error(var_glob, var_ex),
            "rel_l2_var_T": relative_l2_error(var_glob[:, -1], var_ex[:, -1]),
        },
        "markov_rollout": {
            k: _agg([x[k] for x in per_seed_roll])
            for k in ("rel_l2_mean", "rel_l2_var", "rel_l2_var_T", "rollout_ms")
        },
        "direct_t_extrap": {
            k: _agg([x[k] for x in per_seed_extrap])
            for k in ("rel_l2_mean", "rel_l2_var", "rel_l2_var_T")
        },
    }


def _eval_case_allencahn(sigma: float, label: str, mc_seed: int) -> Dict:
    models, cfg, idx_ac = load_selected_v3_ensemble("allen_cahn", seeds=SEEDS)
    feats = idx_ac.features()
    wtp = WickTripleProduct(idx_ac)
    nx = 64
    xg = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    u0 = 0.75 + 0.20 * torch.sin(2.0 * math.pi * xg) - 0.12 * torch.cos(4.0 * math.pi * xg)
    eps = 0.08
    num_win, spw = 3, 10
    t_long = float(num_win)
    t_full = torch.linspace(0.0, t_long, num_win * spw + 1)
    th = normalize_ac_theta(torch.tensor([eps]), torch.tensor([sigma]), cfg["problem"])

    mc_ref = solve_mc_allen_cahn_1d(
        u0, t_full, eps=eps, sigma=sigma, num_modes_kx=3, num_samples=10000, dt=0.001, seed=mc_seed
    )
    wce_glob = solve_classical_wce_allen_cahn_vec(
        u0, eps=eps, sigma=sigma, index_set=idx_ac, triple_product=wtp, kx=3, kt=5, dt=0.001, t_max=t_long, t_record=t_full
    )
    var_glob = (wce_glob[1:] ** 2).sum(dim=0)

    per_seed_roll, per_seed_extrap = [], []
    for seed, model in models:
        m_roll, v_roll, dt_ms = _run_markov_rollout(
            model, u0, th, sigma, xg, feats, idx_ac, num_windows=num_win, steps_per_window=spw, rollout_seed=200 + seed
        )
        m_ext, v_ext = _run_direct_extrap(model, u0, th, sigma, xg, t_full, feats, idx_ac)
        per_seed_roll.append(
            {
                "seed": seed,
                "rel_l2_mean": relative_l2_error(m_roll, mc_ref["mean"]),
                "rel_l2_var": relative_l2_error(v_roll, mc_ref["var"]),
                "rel_l2_var_T": relative_l2_error(v_roll[:, -1], mc_ref["var"][:, -1]),
                "rollout_ms": dt_ms,
            }
        )
        per_seed_extrap.append(
            {
                "seed": seed,
                "rel_l2_mean": relative_l2_error(m_ext, mc_ref["mean"]),
                "rel_l2_var": relative_l2_error(v_ext, mc_ref["var"]),
                "rel_l2_var_T": relative_l2_error(v_ext[:, -1], mc_ref["var"][:, -1]),
            }
        )

    return {
        "benchmark": label,
        "T_long": t_long,
        "S_windows": num_win,
        "reference": "10,000-path 1D MC (dt=1e-3)",
        "mc_sec": float(mc_ref["elapsed_sec"]),
        "single_window_classical_wce": {
            "rel_l2_mean": relative_l2_error(wce_glob[0], mc_ref["mean"]),
            "rel_l2_var": relative_l2_error(var_glob, mc_ref["var"]),
            "rel_l2_var_T": relative_l2_error(var_glob[:, -1], mc_ref["var"][:, -1]),
        },
        "markov_rollout": {
            k: _agg([x[k] for x in per_seed_roll])
            for k in ("rel_l2_mean", "rel_l2_var", "rel_l2_var_T", "rollout_ms")
        },
        "direct_t_extrap": {
            k: _agg([x[k] for x in per_seed_extrap])
            for k in ("rel_l2_mean", "rel_l2_var", "rel_l2_var_T")
        },
    }


def main() -> None:
    torch.set_num_threads(6)
    out_path = Path("results/revision/markovian_rollout_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ad_res = _eval_case_advdiff()
    print(
        f"[Markov AdvDiff OOD T=4.0] Rollout E={ad_res['markov_rollout']['rel_l2_mean']['mean']:.4f}, "
        f"Var={ad_res['markov_rollout']['rel_l2_var']['mean']:.4f} ({ad_res['markov_rollout']['rollout_ms']['mean']:.0f}ms) | "
        f"Global WCE Var={ad_res['single_window_classical_wce']['rel_l2_var']:.4f} | "
        f"Direct Extrap Var={ad_res['direct_t_extrap']['rel_l2_var']['mean']:.4f}",
        flush=True,
    )

    ac_in = _eval_case_allencahn(sigma=0.20, label="Allen-Cahn (In-Dist sigma=0.20, T_long=3.0, S=3)", mc_seed=99)
    print(
        f"[Markov AC InDist T=3.0] Rollout E={ac_in['markov_rollout']['rel_l2_mean']['mean']:.4f}, "
        f"Var={ac_in['markov_rollout']['rel_l2_var']['mean']:.4f} ({ac_in['markov_rollout']['rollout_ms']['mean']:.0f}ms) | "
        f"Global WCE Var={ac_in['single_window_classical_wce']['rel_l2_var']:.4f} | "
        f"Direct Extrap Var={ac_in['direct_t_extrap']['rel_l2_var']['mean']:.4f}",
        flush=True,
    )

    ac_ood = _eval_case_allencahn(sigma=0.28, label="Allen-Cahn (OOD sigma=0.28, T_long=3.0, S=3)", mc_seed=100)
    print(
        f"[Markov AC OOD T=3.0] Rollout E={ac_ood['markov_rollout']['rel_l2_mean']['mean']:.4f}, "
        f"Var={ac_ood['markov_rollout']['rel_l2_var']['mean']:.4f} ({ac_ood['markov_rollout']['rollout_ms']['mean']:.0f}ms) | "
        f"Global WCE Var={ac_ood['single_window_classical_wce']['rel_l2_var']:.4f} | "
        f"Direct Extrap Var={ac_ood['direct_t_extrap']['rel_l2_var']['mean']:.4f}",
        flush=True,
    )

    payload = {
        "n_paths_per_window": 2048,
        "seeds": list(SEEDS),
        "cases": {
            "advdiff_ood": ad_res,
            "allencahn_indist": ac_in,
            "allencahn_ood": ac_ood,
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
