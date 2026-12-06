"""Mode-level CPU diagnosis of PI-WCE-DeepONet v3 vs Classical WCE on 1D Burgers."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from experiments.benchmark_classical_wce_breakeven import solve_classical_wce_burgers
from experiments.run_10baselines_suite import _normalize_burgers_theta
from experiments.run_kaggle_v3_suite import build_v3_model
from src.solvers import sample_periodic_initial_conditions
from src.training.metrics import relative_l2_error
from src.utils import load_config
from src.wce import MultiIndexSet, WickTripleProduct
from src.wce.spacetime_basis import eval_spacetime_basis


def _load_v3_burgers(ckpt_path: Path, cfg_base: Dict, device: torch.device):
    cfg = json.loads(json.dumps(cfg_base))
    wce_cfg = cfg["wce"]
    kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=wce_cfg["chaos_order_P"])
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    t_proj_key = "trunk_t_net.u_proj.weight"
    if t_proj_key in sd:
        t_in_dim = int(sd[t_proj_key].shape[1])
        expected_dim = 1 + 2 * int(cfg["model"].get("num_fourier_t", 0))
        if t_in_dim != expected_dim and (t_in_dim - 1) % 2 == 0:
            cfg["model"]["num_fourier_t"] = (t_in_dim - 1) // 2
    feats = idx_set.features(device=device)
    model = build_v3_model(
        cfg,
        param_dim=2,
        chaos_feat_dim=feats.shape[1],
        num_modes=idx_set.num_indices,
        device=device,
        advdiff_override=False,
    )
    model.load_state_dict(sd)
    model.eval()
    return model, idx_set


def _compute_classical_residual_consistency(
    u_dense: torch.Tensor,  # (J, Nx, Nt)
    nu: float,
    sigma: float,
    x_grid: torch.Tensor,
    t_dense: torch.Tensor,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    kx: int,
    kt: int,
) -> Dict[str, Dict[str, float]]:
    """Compute propagator PDE residual R_p = u_t + conv - nu u_xx - forcing on Classical WCE."""
    j_modes, n_x, _ = u_dense.shape
    dt_rec = float(t_dense[1] - t_dense[0])

    # Time derivative via second-order central differences (first-order at boundaries)
    u_t = torch.from_numpy(np.gradient(u_dense.numpy(), dt_rec, axis=-1)).to(u_dense.dtype)

    # Spectral spatial derivatives on periodic [0, 1)
    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=u_dense.device)
    omega = 2.0 * math.pi * freqs
    u_hat = torch.fft.rfft(u_dense, dim=1)
    u_x = torch.fft.irfft(1j * omega.view(1, -1, 1) * u_hat, n=n_x, dim=1)
    u_xx = torch.fft.irfft(-(omega.view(1, -1, 1) ** 2) * u_hat, n=n_x, dim=1)

    # Convection & Ito forcing matching compute_burgers_wce_loss (unnormalized)
    u_4d = u_dense.unsqueeze(0)
    ux_4d = u_x.unsqueeze(0)
    conv = triple_product.product(u_4d, ux_4d, active_modes_end=j_modes).squeeze(0)

    forcing = torch.zeros_like(u_dense)
    if index_set.coupling_target.numel() > 0:
        psi = eval_spacetime_basis(x_grid, t_dense, kx, kt, domain_length=1.0, t_max=1.0)
        tgt = index_set.coupling_target
        src = index_set.coupling_source
        mode = index_set.coupling_mode
        weight = index_set.coupling_weight.view(-1, 1, 1)
        terms = sigma * weight * psi[mode] * u_dense[src]
        forcing.index_add_(0, tgt, terms)

    res = u_t + conv - nu * u_xx - forcing

    out: Dict[str, Dict[str, float]] = {}
    for sl_name, sl in [("full", slice(None)), ("interior", slice(1, -1))]:
        ratios: Dict[str, float] = {}
        for p in (0, 1, 2):
            m = index_set.orders == p
            r_norm = float(torch.linalg.norm(res[m][:, :, sl]))
            ut_norm = float(torch.linalg.norm(u_t[m][:, :, sl]))
            ratios[f"p{p}"] = r_norm / max(ut_norm, 1e-12)
        out[sl_name] = ratios
    return out


def main() -> None:
    device = torch.device("cpu")
    cfg = load_config("configs/burgers_v3.yaml")
    prob, wce_cfg = cfg["problem"], cfg["wce"]
    kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
    m_tot = kx * kt

    index_set = MultiIndexSet(num_modes_k=m_tot, max_order_p=wce_cfg["chaos_order_P"])
    triple = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)
    orders = index_set.orders

    x64 = torch.linspace(0.0, 1.0, 65, device=device)[:-1]
    t_dense = torch.linspace(0.0, 1.0, 101, device=device)
    t_eval = torch.linspace(0.0, 1.0, 21, device=device)
    assert torch.allclose(t_eval, t_dense[::5], atol=1e-6)
    t_eval_times = [0.25, 0.5, 0.75, 1.0]
    t_eval_idx = [5, 10, 15, 20]

    # Exact mode -> (kt, kx) map for the 15 order-1 modes from MultiIndexSet & eval_spacetime_basis
    order1_ids = [i for i in range(index_set.num_indices) if int(orders[i].item()) == 1]
    mode1_meta = []
    for mid in order1_ids:
        m = int(torch.argmax(index_set.alpha_tensor[mid]).item())
        mode1_meta.append((mid, m, m // kx, m % kx))  # (mode_id, m, kt_idx, kx_idx)

    u0_test = sample_periodic_initial_conditions(
        1, x64, generator=torch.Generator(device="cpu").manual_seed(2026)
    )

    regimes = [("In-Dist", 0.04, 0.15), ("OOD", 0.03, 0.30)]
    seeds = [42, 43, 44]

    # 1. Precompute Classical WCE trajectories + residual consistency once per regime
    wce_cache: Dict[str, Dict] = {}
    for rname, nu_v, sig_v in regimes:
        print(f"Solving Classical WCE (dt=1e-3, dense 101 snapshots) for {rname} (nu={nu_v}, sigma={sig_v})...")
        u_wce_dense = solve_classical_wce_burgers(
            u0_test.squeeze(0), nu_v, sig_v, index_set, triple, kx, kt, dt=1e-3, t_max=1.0, t_record=t_dense
        )
        u_wce_eval = u_wce_dense[:, :, ::5]
        res_cons = _compute_classical_residual_consistency(
            u_wce_dense, nu_v, sig_v, x64, t_dense, index_set, triple, kx, kt
        )
        # Order variance shares at T
        v1_T = float((u_wce_eval[orders == 1, :, -1] ** 2).sum().item())
        v2_T = float((u_wce_eval[orders == 2, :, -1] ** 2).sum().item())
        vtot_T = max(v1_T + v2_T, 1e-12)
        wce_cache[rname] = {
            "nu": nu_v,
            "sigma": sig_v,
            "u_wce_eval": u_wce_eval,
            "var_share_T": {"p1": v1_T / vtot_T, "p2": v2_T / vtot_T, "sum_p1": v1_T, "sum_p2": v2_T},
            "residual_consistency": res_cons,
        }

    # 2. Evaluate each v3 checkpoint seed against Classical WCE
    results: Dict = {
        "order1_mode_mapping": [
            {"mode_id": mid, "m": m, "kt_idx": kt_i, "kx_idx": kx_i}
            for mid, m, kt_i, kx_i in mode1_meta
        ],
        "classical_wce": {
            rname: {
                "nu": v["nu"],
                "sigma": v["sigma"],
                "var_share_T": v["var_share_T"],
                "residual_consistency": v["residual_consistency"],
            }
            for rname, v in wce_cache.items()
        },
        "seeds": {},
    }

    for seed in seeds:
        ckpt_path = Path(f"results/kaggle_v3_final/burgers_v3_s{seed}/checkpoint.pt")
        model, _ = _load_v3_burgers(ckpt_path, cfg, device)
        seed_res: Dict = {}
        for rname, nu_v, sig_v in regimes:
            th_t = _normalize_burgers_theta(
                torch.tensor([nu_v], device=device), torch.tensor([sig_v], device=device), prob
            )
            sig_t = torch.tensor([sig_v], device=device)
            with torch.no_grad():
                u_nn = model(
                    u0_test, th_t, x64, t_eval, chaos_feats,
                    return_derivs=False, noise_amp=sig_t, chaos_orders=orders,
                )["u"].squeeze(0)

            u_wce = wce_cache[rname]["u_wce_eval"]

            # (a) Per-order rel L2 error at t in {0.25, 0.5, 0.75, 1.0}
            err_vs_t: Dict[str, Dict[str, float]] = {}
            for tv, ti in zip(t_eval_times, t_eval_idx):
                err_vs_t[f"{tv:.2f}"] = {
                    f"p{p}": float(relative_l2_error(u_nn[orders == p, :, ti], u_wce[orders == p, :, ti]))
                    for p in (0, 1, 2)
                }

            # (b) Amplitude ratio at T for p=1,2
            amp_ratio_T = {
                f"p{p}": float(
                    torch.linalg.norm(u_nn[orders == p, :, -1])
                    / torch.linalg.norm(u_wce[orders == p, :, -1]).clamp_min(1e-12)
                )
                for p in (1, 2)
            }

            # Terminal var error vs WCE
            v_nn_T = (u_nn[orders >= 1, :, -1] ** 2).sum(dim=0)
            v_wce_T = (u_wce[orders >= 1, :, -1] ** 2).sum(dim=0)
            var_rel_T = float(relative_l2_error(v_nn_T, v_wce_T))

            # (d) Order-1 breakdown by kx_idx and kt_idx at T
            by_kx: Dict[str, List[float]] = {str(k): [] for k in range(kx)}
            by_kt: Dict[str, List[float]] = {str(k): [] for k in range(kt)}
            per_mode1: List[Dict] = []
            for mid, m, kt_i, kx_i in mode1_meta:
                rel_e = float(relative_l2_error(u_nn[mid, :, -1], u_wce[mid, :, -1]))
                amp_r = float(
                    torch.linalg.norm(u_nn[mid, :, -1])
                    / torch.linalg.norm(u_wce[mid, :, -1]).clamp_min(1e-12)
                )
                by_kx[str(kx_i)].append(rel_e)
                by_kt[str(kt_i)].append(rel_e)
                per_mode1.append(
                    {"mode_id": mid, "kt": kt_i, "kx": kx_i, "rel_l2": rel_e, "amp_ratio": amp_r}
                )

            seed_res[rname] = {
                "var_T_vs_wce": var_rel_T,
                "per_order_rel_l2_by_t": err_vs_t,
                "amp_ratio_T": amp_ratio_T,
                "order1_by_kx_mean": {k: float(np.mean(v)) for k, v in by_kx.items()},
                "order1_by_kt_mean": {k: float(np.mean(v)) for k, v in by_kt.items()},
                "order1_modes": per_mode1,
            }
        results["seeds"][str(seed)] = seed_res

    out_path = Path("results/diagnostics/burgers_v3_modes.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Compact console summary
    print("\n=== Classical WCE Residual Consistency & Terminal Variance Share ===")
    for rname, c in results["classical_wce"].items():
        rc_full = c["residual_consistency"]["full"]
        rc_int = c["residual_consistency"]["interior"]
        vs = c["var_share_T"]
        print(
            f"{rname:8s} | VarShare(p1/p2)={vs['p1']:.3f}/{vs['p2']:.3f} | "
            f"Res/ut full(p0/p1/p2)={rc_full['p0']:.4e}/{rc_full['p1']:.4e}/{rc_full['p2']:.4e} | "
            f"int={rc_int['p0']:.4e}/{rc_int['p1']:.4e}/{rc_int['p2']:.4e}"
        )

    print("\n=== PI-WCE v3 vs Classical WCE: Per-Order RelL2(t) & Amplitude Ratio(T) ===")
    for rname in ("In-Dist", "OOD"):
        print(f"-- {rname} --")
        for seed in seeds:
            sr = results["seeds"][str(seed)][rname]
            t_str = " | ".join(
                f"t={t}:{sr['per_order_rel_l2_by_t'][t]['p0']:.3f}/{sr['per_order_rel_l2_by_t'][t]['p1']:.3f}/{sr['per_order_rel_l2_by_t'][t]['p2']:.3f}"
                for t in ("0.25", "0.50", "0.75", "1.00")
            )
            print(
                f"  s{seed} var_T={sr['var_T_vs_wce']:.4f} | amp(p1/p2)={sr['amp_ratio_T']['p1']:.3f}/{sr['amp_ratio_T']['p2']:.3f} | {t_str}"
            )
        kx_avg = {
            str(k): float(np.mean([results["seeds"][str(s)][rname]["order1_by_kx_mean"][str(k)] for s in seeds]))
            for k in range(kx)
        }
        kt_avg = {
            str(k): float(np.mean([results["seeds"][str(s)][rname]["order1_by_kt_mean"][str(k)] for s in seeds]))
            for k in range(kt)
        }
        print(f"  3-seed mean p1 RelL2(T) by kx={kx_avg}")
        print(f"  3-seed mean p1 RelL2(T) by kt={kt_avg}")


if __name__ == "__main__":
    main()
