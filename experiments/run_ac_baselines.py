"""3-seed external baselines (WCE-NO & Pathwise KL-PI-DeepONet) on 1D Stochastic Allen-Cahn.

Uses the exact evaluation protocol of train_and_eval_v2 (configs/allen_cahn_v2.yaml,
In-Dist eps=0.08/sigma=0.12 and OOD eps=0.06/sigma=0.28, MC reference seed=999,
test IC seed=2026) so results compare directly against PI-WCE-DeepONet on Allen-Cahn.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

from experiments.run_10baselines_suite import _sample_ic_pair
from experiments.run_kaggle_v2_suite import _agg, build_v2_model
from experiments.train_allen_cahn import normalize_ac_theta
from src.models.vanilla_kl_deeponet import VanillaKLPIDeepONet
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_mc_allen_cahn_1d,
)
from src.training import (
    mean_wasserstein_1,
    reconstruct_wce_samples,
    relative_l2_error,
)
from src.utils import load_config, resolve_device, set_seed
from src.wce import MultiIndexSet, eval_cosine_basis
from src.wce.spacetime_basis import eval_spatial_fourier_basis


REGIMES = [("In-Dist", 0.08, 0.12), ("OOD", 0.06, 0.28)]


def _build_agg(runs: List[Dict]) -> Dict:
    if not runs:
        return {}
    return {
        reg: {
            m: _agg([r["regimes"][reg][m] for r in runs])
            for m in ("rel_l2_mean", "rel_l2_var", "w1")
        }
        for reg in runs[0]["regimes"]
    }


def _save_summary(out_dir: Path, summary: Dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary_ac_baselines.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def _merge_summary(out_dir: Path, args_dict: Dict | None = None) -> Dict:
    wceno_runs: List[Dict] = []
    kl_runs: List[Dict] = []
    for mp in sorted(out_dir.glob("*/metrics.json")):
        with open(mp, "r", encoding="utf-8") as f:
            rec = json.load(f)
        method = rec.get("method")
        if method == "wceno" or mp.parent.name.startswith("wceno_"):
            wceno_runs.append(rec)
        elif method == "kl" or mp.parent.name.startswith("kl_"):
            kl_runs.append(rec)

    wceno_runs.sort(key=lambda r: r["seed"])
    kl_runs.sort(key=lambda r: r["seed"])
    seeds = sorted({r["seed"] for r in (wceno_runs + kl_runs)})
    summary: Dict = {
        "args": args_dict or {},
        "seeds": seeds,
        "wceno_runs": wceno_runs,
        "kl_runs": kl_runs,
        "wceno_agg": _build_agg(wceno_runs),
        "kl_agg": _build_agg(kl_runs),
    }
    _save_summary(out_dir, summary)
    return summary


def _compute_mc_cache(
    cfg: Dict,
    x_sensors: torch.Tensor,
    t_eval: torch.Tensor,
    n_ref: int,
    device: torch.device,
) -> Dict[str, Dict]:
    kx = cfg["wce"]["num_spatial_modes_Kx"]
    dt_ref = cfg["evaluation"]["dt_reference"]
    gen_eval = torch.Generator(device=device).manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(1, x_sensors, generator=gen_eval)
    cache: Dict[str, Dict] = {}
    for name, eps_v, sig_v in REGIMES:
        mc = solve_mc_allen_cahn_1d(
            u0_test.squeeze(0),
            t_eval,
            eps=eps_v,
            sigma=sig_v,
            num_modes_kx=kx,
            noise_type=cfg["problem"]["noise_type"],
            num_samples=n_ref,
            dt=dt_ref,
            seed=999,
        )
        cache[name] = {
            "eps": eps_v,
            "sigma": sig_v,
            "u0_test": u0_test,
            "mc": mc,
        }
    return cache


def run_wceno_ac_seed(
    cfg: Dict,
    seed: int,
    epochs: int,
    n_cases: int,
    n_mc: int,
    n_ref: int,
    mc_cache: Dict[str, Dict],
    x_sensors: torch.Tensor,
    t_eval: torch.Tensor,
    device: torch.device,
    out_dir: Path,
) -> Dict:
    set_seed(seed)
    prob, wce_cfg, t_cfg = cfg["problem"], cfg["wce"], cfg["training"]
    kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
    m_tot = kx * kt

    index_set = MultiIndexSet(num_modes_k=m_tot, max_order_p=wce_cfg["chaos_order_P"])
    chaos_feats = index_set.features(device=device)
    t_data = torch.linspace(0.0, 1.0, 11, device=device)

    gen = torch.Generator(device=device).manual_seed(seed + 999)
    u0_train = sample_periodic_initial_conditions(n_cases, x_sensors, generator=gen)
    eps_train = torch.empty(n_cases, device=device).uniform_(*prob["eps_range"], generator=gen)
    sig_train = torch.empty(n_cases, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
    theta_train = normalize_ac_theta(eps_train, sig_train, prob)

    t_gen0 = time.perf_counter()
    mean_targets, var_targets = [], []
    for i in range(n_cases):
        mc = solve_mc_allen_cahn_1d(
            u0_train[i],
            t_data,
            eps=float(eps_train[i].item()),
            sigma=float(sig_train[i].item()),
            num_modes_kx=kx,
            noise_type=prob["noise_type"],
            num_samples=n_mc,
            dt=cfg["evaluation"]["dt_reference"],
            seed=seed + 1000 + i,
        )
        mean_targets.append(mc["mean"])
        var_targets.append(mc["var"])
    data_gen_sec = time.perf_counter() - t_gen0

    mean_tgt = torch.stack(mean_targets, dim=0)
    var_tgt = torch.stack(var_targets, dim=0)

    model = build_v2_model(cfg, 2, chaos_feats.shape[-1], index_set.num_indices, device)
    lr = t_cfg["learning_rate"]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs), eta_min=lr * 0.05
    )

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        pred = model(
            u0_sensors=u0_train,
            theta_norm=theta_train,
            x_grid=x_sensors,
            t_grid=t_data,
            chaos_feats=chaos_feats,
            return_derivs=False,
            noise_amp=sig_train,
            chaos_orders=index_set.orders,
        )["u"]
        mean_p, var_p = compute_wce_statistics(pred)
        loss = F.mse_loss(mean_p, mean_tgt) + 10.0 * F.mse_loss(var_p, var_tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    train_sec = data_gen_sec + (time.perf_counter() - t0)

    res_regimes: Dict[str, Dict[str, float]] = {}
    model.eval()
    with torch.no_grad():
        for name, eps_v, sig_v in REGIMES:
            entry = mc_cache[name]
            mc = entry["mc"]
            sig_t = torch.tensor([sig_v], device=device)
            eps_t = torch.tensor([eps_v], device=device)
            th_t = normalize_ac_theta(eps_t, sig_t, prob)
            modes = model(
                entry["u0_test"],
                th_t,
                x_sensors,
                t_eval,
                chaos_feats,
                return_derivs=False,
                noise_amp=sig_t,
                chaos_orders=index_set.orders,
            )["u"].squeeze(0)
            mp, vp = compute_wce_statistics(modes)
            sp = reconstruct_wce_samples(modes[:, :, -1], index_set, num_samples=n_ref)
            res_regimes[name] = {
                "rel_l2_mean": float(relative_l2_error(mp, mc["mean"])),
                "rel_l2_var": float(relative_l2_error(vp, mc["var"])),
                "w1": float(mean_wasserstein_1(sp, mc["samples_final"])),
            }

    run_dir = out_dir / f"wceno_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_res = {
        "method": "wceno",
        "seed": seed,
        "train_sec": float(train_sec),
        "n_mc_labels": int(n_cases * n_mc),
        "regimes": res_regimes,
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(run_res, f, indent=2)

    print(
        f"[wceno_ac seed={seed}] "
        + " | ".join(
            f"{k}: E={v['rel_l2_mean']:.4f}, V={v['rel_l2_var']:.4f}, W1={v['w1']:.4f}"
            for k, v in res_regimes.items()
        )
        + f" ({train_sec:.1f}s)",
        flush=True,
    )
    del model, opt, sched, mean_tgt, var_tgt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return run_res


def run_kl_ac_seed(
    cfg: Dict,
    seed: int,
    epochs: int,
    mc_cache: Dict[str, Dict],
    x_sensors: torch.Tensor,
    t_eval: torch.Tensor,
    device: torch.device,
    out_dir: Path,
) -> Dict:
    set_seed(seed)
    prob, wce_cfg, m_cfg = cfg["problem"], cfg["wce"], cfg["model"]
    kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
    m_tot = kx * kt

    model = VanillaKLPIDeepONet(m_cfg["branch_sensors"], 2, m_tot, [128, 128, 128], 64).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)
    gen = torch.Generator(device=device).manual_seed(seed)
    bs, n_pts = 16, 512

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        u0_s, _ = _sample_ic_pair(bs, x_sensors, x_sensors, gen)
        eps = torch.empty(bs, device=device).uniform_(*prob["eps_range"], generator=gen)
        sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
        th = normalize_ac_theta(eps, sig, prob)
        xi = torch.randn((bs, m_tot), device=device, generator=gen)
        x_p = torch.rand((bs, n_pts, 1), device=device, generator=gen, requires_grad=True)
        t_p = torch.rand((bs, n_pts, 1), device=device, generator=gen, requires_grad=True)
        u = model(u0_s, th, xi, x_p, t_p)
        u_t = torch.autograd.grad(u.sum(), t_p, create_graph=True)[0].squeeze(-1)
        u_x = torch.autograd.grad(u.sum(), x_p, create_graph=True)[0].squeeze(-1)
        u_xx = torch.autograd.grad(u_x.sum(), x_p, create_graph=True)[0].squeeze(-1)
        e_x = eval_spatial_fourier_basis(x_p.reshape(-1), kx).view(bs, n_pts, kx)
        m_t = eval_cosine_basis(t_p.reshape(-1), kt).view(bs, n_pts, kt)
        psi = torch.einsum("bpj,bpk->bpjk", e_x, m_t).reshape(bs, n_pts, m_tot)
        dw = (xi.unsqueeze(1) * psi).sum(dim=-1)
        res = (
            u_t
            - (eps.view(-1, 1) ** 2) * u_xx
            - u
            + u.pow(3)
            - sig.view(-1, 1) * u * dw
            + 0.5 * (sig.view(-1, 1) ** 2) * kx * u
        )
        x_ic = x_sensors.view(1, -1, 1).expand(bs, -1, 1)
        loss_ic = F.mse_loss(model(u0_s, th, xi, x_ic, torch.zeros_like(x_ic)), u0_s)
        t_bc = torch.rand((bs, 32, 1), device=device, generator=gen)
        loss_bc = F.mse_loss(
            model(u0_s, th, xi, torch.zeros_like(t_bc), t_bc),
            model(u0_s, th, xi, torch.ones_like(t_bc), t_bc),
        )
        (res.pow(2).mean() + 10.0 * loss_ic + 5.0 * loss_bc).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    train_sec = time.perf_counter() - t0

    xx, tt = torch.meshgrid(x_sensors, t_eval, indexing="ij")
    gen_xi = torch.Generator(device=device).manual_seed(seed + 31337)
    n_eval_samples = 500
    res_regimes: Dict[str, Dict[str, float]] = {}
    model.eval()
    with torch.no_grad():
        for name, eps_v, sig_v in REGIMES:
            entry = mc_cache[name]
            mc = entry["mc"]
            th_t = normalize_ac_theta(
                torch.tensor([eps_v], device=device),
                torch.tensor([sig_v], device=device),
                prob,
            )
            xi_e = torch.randn((n_eval_samples, m_tot), device=device, generator=gen_xi)
            u_s = model(
                entry["u0_test"].expand(n_eval_samples, -1),
                th_t.expand(n_eval_samples, -1),
                xi_e,
                xx.reshape(1, -1, 1).expand(n_eval_samples, -1, -1),
                tt.reshape(1, -1, 1).expand(n_eval_samples, -1, -1),
            ).view(n_eval_samples, x_sensors.numel(), t_eval.numel())
            res_regimes[name] = {
                "rel_l2_mean": float(relative_l2_error(u_s.mean(0), mc["mean"])),
                "rel_l2_var": float(relative_l2_error(u_s.var(0), mc["var"])),
                "w1": float(mean_wasserstein_1(u_s[:, :, -1], mc["samples_final"][:n_eval_samples])),
            }

    run_dir = out_dir / f"kl_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_res = {
        "method": "kl",
        "seed": seed,
        "train_sec": float(train_sec),
        "n_mc_labels": 0,
        "regimes": res_regimes,
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(run_res, f, indent=2)

    print(
        f"[kl_ac seed={seed}] "
        + " | ".join(
            f"{k}: E={v['rel_l2_mean']:.4f}, V={v['rel_l2_var']:.4f}, W1={v['w1']:.4f}"
            for k, v in res_regimes.items()
        )
        + f" ({train_sec:.1f}s)",
        flush=True,
    )
    del model, opt, sched
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return run_res


def main() -> None:
    parser = argparse.ArgumentParser(description="Allen-Cahn 3-seed external baseline suite.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--methods", type=str, nargs="+", choices=["wceno", "kl"], default=["wceno", "kl"])
    parser.add_argument("--wceno-epochs", type=int, default=3000)
    parser.add_argument("--wceno-cases", type=int, default=16)
    parser.add_argument("--wceno-mc", type=int, default=500)
    parser.add_argument("--kl-epochs", type=int, default=1500)
    parser.add_argument("--mc-ref", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="results/kaggle_v4/ac_baselines")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if args.merge_only:
        summary = _merge_summary(out_dir, vars(args))
        print(f"Merged summary to {out_dir / 'summary_ac_baselines.json'} (wceno={len(summary['wceno_runs'])}, kl={len(summary['kl_runs'])})")
        return

    cfg = load_config("configs/allen_cahn_v2.yaml")
    device = resolve_device(args.device)
    n_ref = args.mc_ref if args.mc_ref is not None else cfg["evaluation"]["mc_samples_reference"]
    out_dir.mkdir(parents=True, exist_ok=True)

    x_sensors = torch.linspace(0.0, 1.0, cfg["model"]["branch_sensors"] + 1, device=device)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21, device=device)

    wceno_runs: List[Dict] = []
    kl_runs: List[Dict] = []
    summary: Dict = {
        "args": vars(args),
        "seeds": args.seeds,
        "wceno_runs": wceno_runs,
        "kl_runs": kl_runs,
        "wceno_agg": {},
        "kl_agg": {},
    }

    for seed in args.seeds:
        mc_cache = _compute_mc_cache(cfg, x_sensors, t_eval, n_ref, device)
        if "wceno" in args.methods:
            wceno_runs.append(
                run_wceno_ac_seed(
                    cfg,
                    seed,
                    args.wceno_epochs,
                    args.wceno_cases,
                    args.wceno_mc,
                    n_ref,
                    mc_cache,
                    x_sensors,
                    t_eval,
                    device,
                    out_dir,
                )
            )
            summary["wceno_agg"] = _build_agg(wceno_runs)
            _save_summary(out_dir, summary)

        if "kl" in args.methods:
            kl_runs.append(
                run_kl_ac_seed(
                    cfg,
                    seed,
                    args.kl_epochs,
                    mc_cache,
                    x_sensors,
                    t_eval,
                    device,
                    out_dir,
                )
            )
            summary["kl_agg"] = _build_agg(kl_runs)
            _save_summary(out_dir, summary)

        del mc_cache
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"Saved {out_dir / 'summary_ac_baselines.json'}")


if __name__ == "__main__":
    main()
