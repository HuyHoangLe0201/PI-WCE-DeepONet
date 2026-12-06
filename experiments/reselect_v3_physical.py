"""Apply pre-registered M2 (physical Parseval residual) selection to existing v3 Burgers runs.

Does not launch training: uses the offline val-metric study results in
``results/diagnostics/val_metric_study.json`` and stored GPU test evaluations
``last_model_regimes`` in ``results/kaggle_v3_final/burgers_v3_s*/metrics.json``,
plus CPU Classical-WCE modal diagnostics for each chosen ``checkpoint_last.pt``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import torch

from experiments.benchmark_classical_wce_breakeven import solve_classical_wce_burgers
from experiments.run_10baselines_suite import _normalize_burgers_theta
from experiments.run_kaggle_v3_suite import EVAL_METRICS, _agg_runs, build_v3_model
from experiments.sweep_v4_finetune_cpu import _load_v3_cfg_and_ckpt
from src.solvers import sample_periodic_initial_conditions
from src.training import relative_l2_error
from src.utils import load_config
from src.wce import MultiIndexSet, WickTripleProduct


def main() -> None:
    study = json.loads(Path("results/diagnostics/val_metric_study.json").read_text(encoding="utf-8"))
    rows_by_label = {r["label"]: r for r in study["rows"]}
    orig_summary = json.loads(Path("results/kaggle_v3_final/summary_v3.json").read_text(encoding="utf-8"))

    cfg_base = load_config("configs/burgers_v3.yaml")
    prob, wce_cfg = cfg_base["problem"], cfg_base["wce"]
    kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
    index_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=wce_cfg["chaos_order_P"])
    device = torch.device("cpu")
    triple = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)
    orders = index_set.orders.to(device)

    x64 = torch.linspace(0.0, 1.0, 65, device=device)[:-1]
    u0_test = sample_periodic_initial_conditions(
        1, x64, generator=torch.Generator(device="cpu").manual_seed(2026)
    ).to(device)
    t_one = torch.tensor([1.0], device=device)

    # Precompute Classical WCE on test IC (seed 2026) once per regime
    regimes = [("In-Dist", 0.04, 0.15), ("OOD", 0.03, 0.30)]
    wce_cache: Dict[str, Dict] = {}
    for rname, nu_v, sig_v in regimes:
        u_wce_T = solve_classical_wce_burgers(
            u0_test.squeeze(0), nu=nu_v, sigma=sig_v, index_set=index_set,
            triple_product=triple, kx=kx, kt=kt, dt=1e-3, t_max=1.0,
        )
        wce_cache[rname] = {
            "th": _normalize_burgers_theta(
                torch.tensor([nu_v], device=device), torch.tensor([sig_v], device=device), prob
            ),
            "sig": torch.tensor([sig_v], device=device),
            "u_wce_T": u_wce_T,
            "m_wce_T": u_wce_T[0],
            "v_wce_T": (u_wce_T[1:] ** 2).sum(dim=0),
        }

    selection: Dict = {}
    phys_runs: List[Dict] = []

    for seed in (42, 43, 44):
        cands = {
            cand: float(rows_by_label[f"v3_s{seed}_{cand}"]["M2_physical"])
            for cand in ("best", "ema", "last")
        }
        chosen = min(cands, key=cands.get)
        if chosen != "last":
            raise AssertionError(f"Expected M2 to pick 'last' for seed {seed}, got {chosen}: {cands}")

        m_orig = json.loads(
            Path(f"results/kaggle_v3_final/burgers_v3_s{seed}/metrics.json").read_text(encoding="utf-8")
        )
        if "last_model_regimes" not in m_orig:
            raise KeyError(f"Missing last_model_regimes in seed {seed} metrics.json")

        last_regimes = json.loads(json.dumps(m_orig["last_model_regimes"]))
        ckpt_path = Path(f"results/kaggle_v3_final/burgers_v3_s{seed}/checkpoint_last.pt")
        cfg_c, sd = _load_v3_cfg_and_ckpt(ckpt_path, device)
        model = build_v3_model(cfg_c, 2, chaos_feats.shape[-1], index_set.num_indices, device)
        model.load_state_dict(sd)
        model.eval()

        wce_diag: Dict[str, Dict] = {}
        for rname, _, _ in regimes:
            wc = wce_cache[rname]
            with torch.no_grad():
                u_nn_T = model(
                    u0_test, wc["th"], x64, t_one, chaos_feats,
                    return_derivs=False, noise_amp=wc["sig"], chaos_orders=orders,
                )["u"].squeeze(0)[:, :, -1]
            m_nn_T = u_nn_T[0]
            v_nn_T = (u_nn_T[1:] ** 2).sum(dim=0)
            vs_wce = {
                "mean_T": float(relative_l2_error(m_nn_T, wc["m_wce_T"])),
                "var_T": float(relative_l2_error(v_nn_T, wc["v_wce_T"])),
                "p0": float(relative_l2_error(u_nn_T[orders == 0], wc["u_wce_T"][orders == 0])),
                "p1": float(relative_l2_error(u_nn_T[orders == 1], wc["u_wce_T"][orders == 1])),
                "p2": float(relative_l2_error(u_nn_T[orders == 2], wc["u_wce_T"][orders == 2])),
            }
            last_regimes[rname]["vs_classical_wce"] = vs_wce
            orig_cwce = m_orig["regimes"][rname].get("classical_wce_vs_mc")
            if orig_cwce is not None:
                last_regimes[rname]["classical_wce_vs_mc"] = orig_cwce
            wce_diag[rname] = {
                "vs_classical_wce": vs_wce,
                "classical_wce_vs_mc": orig_cwce,
            }

        selection[str(seed)] = {
            "candidates_M2_physical": cands,
            "chosen_candidate": chosen,
            "chosen_file": "checkpoint_last.pt",
            "classical_diagnostics": wce_diag,
        }
        phys_runs.append(
            {
                "seed": seed,
                "train_sec": m_orig["train_sec"],
                "ema_decay": m_orig["ema_decay"],
                "best_epoch": 8000,
                "best_source": "last",
                "regimes": last_regimes,
            }
        )

    burgers_phys_agg = _agg_runs(phys_runs, ("In-Dist", "OOD"))
    burgers_valpde_agg = orig_summary["burgers_v3_agg"]

    out_payload = {
        "burgers_v3_agg": burgers_phys_agg,
        "burgers_v3_agg_valpde": burgers_valpde_agg,
        "burgers_v3_phys_runs": phys_runs,
        "selection": selection,
    }
    out_path = Path("results/kaggle_v3_final/summary_v3_phys.json")
    out_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== Burgers v3 Selection Comparison (3 seeds: 42, 43, 44) ===")
    print(f"{'Regime':<8} | {'Selection':<18} | " + " | ".join(f"{m:<17s}" for m in EVAL_METRICS))
    print("-" * 126)
    for reg in ("In-Dist", "OOD"):
        for sname, agg in (("val-PDE (M0)", burgers_valpde_agg), ("physical (M2)", burgers_phys_agg)):
            vals = " | ".join(
                f"{agg[reg][m]['mean']:.4f} +/- {agg[reg][m]['std']:.4f}"
                for m in EVAL_METRICS
            )
            print(f"{reg:<8} | {sname:<18} | {vals}")


if __name__ == "__main__":
    main()
