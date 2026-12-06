"""Turnkey Kaggle GPU suite for PI-WCE-DeepONet v2 + reviewer-requested ablations.

Runs:
1. 3-seed PI-WCE-DeepONet v2 on Burgers (In-Dist & OOD) and Allen-Cahn (In-Dist & OOD).
2. 3-seed Pathwise KL-PI-DeepONet on Burgers (In-Dist & OOD).
3. Spatial noise-basis convergence (Kx in {1, 3, 5}) and latent rank sensitivity (r in {64, 128, 256}).
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

from experiments.run_10baselines_suite import _normalize_burgers_theta, _sample_ic_pair
from experiments.train_allen_cahn import normalize_ac_theta
from src.models import PIWCEDeepONet
from src.models.vanilla_kl_deeponet import VanillaKLPIDeepONet
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_mc_allen_cahn_1d,
    solve_mc_burgers_1d,
)
from src.training import (
    compute_allen_cahn_wce_loss,
    compute_burgers_wce_loss,
    mean_wasserstein_1,
    reconstruct_wce_samples,
    relative_l2_error,
)
from src.utils import load_config, resolve_device, set_seed
from src.wce import MultiIndexSet, WickTripleProduct, eval_cosine_basis
from src.wce.spacetime_basis import eval_spatial_fourier_basis


def _agg(vals: List[float]) -> Dict[str, float]:
    return {
        "mean": float(statistics.mean(vals)),
        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        "seeds": [float(v) for v in vals],
    }


def build_v2_model(cfg: Dict, param_dim: int, chaos_feat_dim: int, num_modes: int, device: torch.device, r_override: int | None = None) -> PIWCEDeepONet:
    m_cfg = cfg["model"]
    return PIWCEDeepONet(
        branch_sensors=m_cfg["branch_sensors"],
        param_dim=param_dim,
        chaos_feat_dim=chaos_feat_dim,
        branch_hidden_dims=m_cfg["branch_hidden_dims"],
        trunk_hidden_dims=m_cfg["trunk_hidden_dims"],
        chaos_embed_dims=m_cfg["chaos_embed_dims"],
        latent_dim_r=r_override if r_override is not None else m_cfg["latent_dim_r"],
        activation=m_cfg["activation"],
        num_fourier_x=m_cfg.get("num_fourier_x", 6),
        hard_ic_higher_modes=True,
        hard_ic_mode0=True,
        max_wce_modes=num_modes,
        use_orthogonal_mode_embed=True,
        use_modified_mlp=m_cfg.get("use_modified_mlp", False),
        num_fourier_t=m_cfg.get("num_fourier_t", 3),
        decoupled_mean_net=m_cfg.get("decoupled_mean_net", True),
        mean_latent_dim_r=m_cfg.get("mean_latent_dim_r", 128),
        order_matched_t_lift=m_cfg.get("order_matched_t_lift", False),
    ).to(device)


def train_and_eval_v2(
    benchmark: str,
    cfg: Dict,
    seed: int,
    device: torch.device,
    out_dir: Path,
    epochs_override: int | None = None,
    kx_override: int | None = None,
    r_override: int | None = None,
) -> Dict:
    set_seed(seed)
    prob, wce_cfg, t_cfg = cfg["problem"], cfg["wce"], cfg["training"]
    kx = kx_override if kx_override is not None else wce_cfg["num_spatial_modes_Kx"]
    kt = wce_cfg["num_temporal_modes_Kt"]
    m_tot = kx * kt
    epochs = epochs_override if epochs_override is not None else t_cfg["epochs"]

    index_set = MultiIndexSet(num_modes_k=m_tot, max_order_p=wce_cfg["chaos_order_P"])
    triple = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)

    x_sensors = torch.linspace(0.0, 1.0, cfg["model"]["branch_sensors"] + 1, device=device)[:-1]
    x_col = torch.linspace(0.0, 1.0, t_cfg["collocation_x"] + 1, device=device)[:-1]
    t_col = torch.linspace(0.0, 1.0, t_cfg["collocation_t"], device=device)
    t_eval = torch.linspace(0.0, 1.0, 21, device=device)

    model = build_v2_model(cfg, 2, chaos_feats.shape[-1], index_set.num_indices, device, r_override=r_override)
    opt = torch.optim.Adam(model.parameters(), lr=t_cfg["learning_rate"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=t_cfg["learning_rate"] * 0.05)
    gen = torch.Generator(device=device).manual_seed(seed)
    bs = t_cfg["batch_size_functions"]
    if index_set.num_indices > 200:
        # Bound autograd activation VRAM for high spatial-mode counts (e.g., Kx=5 -> J=351)
        bs = min(bs, 8)

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        shift = float(torch.rand(1, device=device, generator=gen))
        x_shifted = (x_col + shift) % 1.0
        u0_s, u0_c = _sample_ic_pair(bs, x_sensors, x_shifted, gen)
        if benchmark == "burgers":
            p1 = torch.empty(bs, device=device).uniform_(*prob["viscosity_range"], generator=gen)
            sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
            th = _normalize_burgers_theta(p1, sig, prob)
        else:
            p1 = torch.empty(bs, device=device).uniform_(*prob["eps_range"], generator=gen)
            sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
            th = normalize_ac_theta(p1, sig, prob)

        pred = model(
            u0_s, th, x_shifted, t_col, chaos_feats,
            return_derivs=True, noise_amp=sig, chaos_orders=index_set.orders,
        )
        if benchmark == "burgers":
            losses = compute_burgers_wce_loss(
                pred, u0_c, p1, sig, x_shifted, t_col, index_set, triple, kx, kt, index_set.p,
                lambda_ic=t_cfg["lambda_ic"],
                parseval_loss=t_cfg.get("parseval_loss", True),
                causal_eps=t_cfg.get("causal_eps", 1.0),
                order2_weight=t_cfg.get("order2_weight", 0.5),
            )
        else:
            losses = compute_allen_cahn_wce_loss(
                pred, u0_c, p1, sig, x_shifted, t_col, index_set, triple, kx, kt, index_set.p,
                lambda_ic=t_cfg["lambda_ic"],
                parseval_loss=t_cfg.get("parseval_loss", True),
                causal_eps=t_cfg.get("causal_eps", 1.0),
                order2_weight=t_cfg.get("order2_weight", 0.5),
            )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    train_sec = time.perf_counter() - t0

    run_dir = out_dir / f"{benchmark}_v2_kx{kx}_r{model.latent_dim_r}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "checkpoint.pt")

    gen_eval = torch.Generator(device=device).manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(1, x_sensors, generator=gen_eval)
    regimes = (
        [("In-Dist", 0.04, 0.15), ("OOD", 0.03, 0.30)]
        if benchmark == "burgers"
        else [("In-Dist", 0.08, 0.12), ("OOD", 0.06, 0.28)]
    )
    res_regimes = {}
    model.eval()
    for name, p1_val, sig_val in regimes:
        sig_t = torch.tensor([sig_val], device=device)
        p1_t = torch.tensor([p1_val], device=device)
        th_t = _normalize_burgers_theta(p1_t, sig_t, prob) if benchmark == "burgers" else normalize_ac_theta(p1_t, sig_t, prob)
        with torch.no_grad():
            modes = model(
                u0_test, th_t, x_sensors, t_eval, chaos_feats,
                return_derivs=False, noise_amp=sig_t, chaos_orders=index_set.orders,
            )["u"].squeeze(0)
            mp, vp = compute_wce_statistics(modes)
            sp = reconstruct_wce_samples(modes[:, :, -1], index_set, num_samples=cfg["evaluation"]["mc_samples_reference"])
        if benchmark == "burgers":
            mc = solve_mc_burgers_1d(
                u0_test.squeeze(0), t_eval, nu=p1_val, sigma=sig_val, num_modes_kx=kx,
                num_samples=cfg["evaluation"]["mc_samples_reference"], dt=cfg["evaluation"]["dt_reference"], seed=999,
            )
        else:
            mc = solve_mc_allen_cahn_1d(
                u0_test.squeeze(0), t_eval, eps=p1_val, sigma=sig_val, num_modes_kx=kx,
                num_samples=cfg["evaluation"]["mc_samples_reference"], dt=cfg["evaluation"]["dt_reference"], seed=999,
            )
        res_regimes[name] = {
            "rel_l2_mean": float(relative_l2_error(mp, mc["mean"])),
            "rel_l2_var": float(relative_l2_error(vp, mc["var"])),
            "w1": float(mean_wasserstein_1(sp, mc["samples_final"])),
        }
    run_res = {"seed": seed, "kx": kx, "r": model.latent_dim_r, "train_sec": train_sec, "regimes": res_regimes}
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(run_res, f, indent=2)
    print(
        f"[{benchmark} kx={kx} r={model.latent_dim_r} seed={seed}] "
        + " | ".join(
            f"{k}: E={v['rel_l2_mean']:.4f}, V={v['rel_l2_var']:.4f}, W1={v['w1']:.4f}"
            for k, v in res_regimes.items()
        )
        + f" ({train_sec:.1f}s)",
        flush=True,
    )
    del model, opt, sched, triple
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return run_res


def run_kl_baseline_seed(cfg: Dict, seed: int, epochs: int, device: torch.device) -> Dict:
    set_seed(seed)
    prob, wce_cfg, m_cfg = cfg["problem"], cfg["wce"], cfg["model"]
    kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
    m_total = kx * kt
    x_sensors = torch.linspace(0.0, 1.0, m_cfg["branch_sensors"] + 1, device=device)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21, device=device)
    model = VanillaKLPIDeepONet(m_cfg["branch_sensors"], 2, m_total, [128, 128, 128], 64).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    gen = torch.Generator(device=device).manual_seed(seed)
    bs, n_pts = 16, 512

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        u0_s, _ = _sample_ic_pair(bs, x_sensors, x_sensors, gen)
        nu = torch.empty(bs, device=device).uniform_(*prob["viscosity_range"], generator=gen)
        sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
        th = _normalize_burgers_theta(nu, sig, prob)
        xi = torch.randn((bs, m_total), device=device, generator=gen)
        x_p = torch.rand((bs, n_pts, 1), device=device, generator=gen, requires_grad=True)
        t_p = torch.rand((bs, n_pts, 1), device=device, generator=gen, requires_grad=True)
        u = model(u0_s, th, xi, x_p, t_p)
        u_t = torch.autograd.grad(u.sum(), t_p, create_graph=True)[0].squeeze(-1)
        u_x = torch.autograd.grad(u.sum(), x_p, create_graph=True)[0].squeeze(-1)
        u_xx = torch.autograd.grad(u_x.sum(), x_p, create_graph=True)[0].squeeze(-1)
        e_x = eval_spatial_fourier_basis(x_p.reshape(-1), kx).view(bs, n_pts, kx)
        m_t = eval_cosine_basis(t_p.reshape(-1), kt).view(bs, n_pts, kt)
        psi = torch.einsum("bpj,bpk->bpjk", e_x, m_t).reshape(bs, n_pts, m_total)
        dw = (xi.unsqueeze(1) * psi).sum(dim=-1)
        res = u_t + u * u_x - nu.view(-1, 1) * u_xx - sig.view(-1, 1) * u * dw + 0.5 * (sig.view(-1, 1) ** 2) * kx * u
        x_ic = x_sensors.view(1, -1, 1).expand(bs, -1, 1)
        loss_ic = F.mse_loss(model(u0_s, th, xi, x_ic, torch.zeros_like(x_ic)), u0_s)
        t_bc = torch.rand((bs, 32, 1), device=device, generator=gen)
        loss_bc = F.mse_loss(model(u0_s, th, xi, torch.zeros_like(t_bc), t_bc), model(u0_s, th, xi, torch.ones_like(t_bc), t_bc))
        (res.pow(2).mean() + 10.0 * loss_ic + 5.0 * loss_bc).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    gen_eval = torch.Generator(device=device).manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(1, x_sensors, generator=gen_eval)
    xx, tt = torch.meshgrid(x_sensors, t_eval, indexing="ij")
    out = {}
    model.eval()
    with torch.no_grad():
        for name, nu_v, sig_v in [("In-Dist", 0.04, 0.15), ("OOD", 0.03, 0.30)]:
            th_t = _normalize_burgers_theta(torch.tensor([nu_v], device=device), torch.tensor([sig_v], device=device), prob)
            xi_e = torch.randn((500, m_total), device=device)
            u_s = model(
                u0_test.expand(500, -1), th_t.expand(500, -1), xi_e,
                xx.reshape(1, -1, 1).expand(500, -1, -1), tt.reshape(1, -1, 1).expand(500, -1, -1),
            ).view(500, x_sensors.numel(), t_eval.numel())
            mc = solve_mc_burgers_1d(u0_test.squeeze(0), t_eval, nu=nu_v, sigma=sig_v, num_modes_kx=kx, num_samples=cfg["evaluation"]["mc_samples_reference"], dt=1e-3, seed=999)
            out[name] = {
                "rel_l2_mean": float(relative_l2_error(u_s.mean(0), mc["mean"])),
                "rel_l2_var": float(relative_l2_error(u_s.var(0), mc["var"])),
                "w1": float(mean_wasserstein_1(u_s[:, :, -1], mc["samples_final"][:500])),
            }
    print(
        f"[kl_burgers seed={seed}] "
        + " | ".join(f"{k}: E={v['rel_l2_mean']:.4f}, V={v['rel_l2_var']:.4f}, W1={v['w1']:.4f}" for k, v in out.items()),
        flush=True,
    )
    del model, opt, sched
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _save_summary(out_dir: Path, summary: Dict) -> None:
    with open(out_dir / "summary_v2.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle GPU v2 Benchmark & Ablation Suite.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--kl-epochs", type=int, default=1500)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="results/kaggle_v2")
    parser.add_argument("--skip-kl", action="store_true")
    parser.add_argument("--skip-ablations", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_b = load_config("configs/burgers_v2.yaml")
    cfg_a = load_config("configs/allen_cahn_v2.yaml")

    summary: Dict = {"seeds": args.seeds, "burgers_v2_runs": [], "allen_cahn_v2_runs": []}
    for s in args.seeds:
        summary["burgers_v2_runs"].append(train_and_eval_v2("burgers", cfg_b, s, device, out_dir, args.epochs))
        _save_summary(out_dir, summary)
    summary["burgers_v2_agg"] = {
        reg: {m: _agg([r["regimes"][reg][m] for r in summary["burgers_v2_runs"]]) for m in ("rel_l2_mean", "rel_l2_var", "w1")}
        for reg in summary["burgers_v2_runs"][0]["regimes"]
    }
    _save_summary(out_dir, summary)

    for s in args.seeds:
        summary["allen_cahn_v2_runs"].append(train_and_eval_v2("allen_cahn", cfg_a, s, device, out_dir, args.epochs))
        _save_summary(out_dir, summary)
    summary["allen_cahn_v2_agg"] = {
        reg: {m: _agg([r["regimes"][reg][m] for r in summary["allen_cahn_v2_runs"]]) for m in ("rel_l2_mean", "rel_l2_var", "w1")}
        for reg in summary["allen_cahn_v2_runs"][0]["regimes"]
    }
    _save_summary(out_dir, summary)

    if not args.skip_kl:
        kl_runs = [run_kl_baseline_seed(cfg_b, s, args.kl_epochs, device) for s in args.seeds]
        summary["kl_burgers_runs"] = kl_runs
        summary["kl_burgers_agg"] = {
            reg: {m: _agg([r[reg][m] for r in kl_runs]) for m in ("rel_l2_mean", "rel_l2_var", "w1")}
            for reg in ("In-Dist", "OOD")
        }
        _save_summary(out_dir, summary)

    if not args.skip_ablations:
        summary["kx_convergence_burgers"] = []
        for kx in (1, 3, 5):
            summary["kx_convergence_burgers"].append(
                train_and_eval_v2("burgers", cfg_b, 42, device, out_dir, epochs_override=3000, kx_override=kx)
            )
            _save_summary(out_dir, summary)
        summary["rank_sensitivity_burgers"] = []
        for r in (64, 128, 256):
            summary["rank_sensitivity_burgers"].append(
                train_and_eval_v2("burgers", cfg_b, 42, device, out_dir, epochs_override=3000, r_override=r)
            )
            _save_summary(out_dir, summary)

    _save_summary(out_dir, summary)
    print(f"Saved {out_dir / 'summary_v2.json'}")


if __name__ == "__main__":
    main()
