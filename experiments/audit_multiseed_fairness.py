"""Multi-seed (seeds 42, 43, 44) & v3-matched compute-budget baseline fairness audit.

Evaluates 3 pre-trained PI-WCE-DeepONet v3 seeds against 3 seeds each of the
external supervised neural baselines (WCE-NO, Vanilla DeepONet, SDEONet,
gPC-DeepONet) trained on the shared 4,096-path MC protocol under BOTH the
3,000-epoch baseline budget and the v3-matched budget (5,000 epochs on
Advection-Diffusion; 8,000 epochs on Burgers OOD).

Saves results incrementally after each benchmark/seed to
``results/revision/multiseed_fairness_audit.json``.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from experiments.run_10baselines_suite import (
    _build_pi_wce_model,
    _generate_mc_dataset,
    _normalize_advdiff_theta,
    _normalize_burgers_theta,
)
from experiments.run_kaggle_v3_suite import build_v3_model
from src.models.baselines import GPCDeeponet, SDEONet, VanillaMomentDeepONet
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_mc_advection_diffusion,
    solve_mc_burgers_1d,
)
from src.training import mean_wasserstein_1, relative_l2_error
from src.utils import load_config, set_seed
from src.wce import MultiIndexSet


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


def _fast_wce_no_forward_modes(
    model: torch.nn.Module,
    u0_s: torch.Tensor,
    th: torch.Tensor,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    chaos_feats: torch.Tensor,
    sig: torch.Tensor,
    chaos_orders: torch.Tensor,
) -> torch.Tensor:
    """Mathematically equivalent MKL-GEMM contraction matching PIWCEDeepONet."""
    bs = u0_s.shape[0]
    n_x, n_t = x_grid.numel(), t_grid.numel()
    b_inp = torch.cat([u0_s, th], dim=-1)

    b_vec = model.branch_net(b_inp)
    c_vec = model.chaos_head(chaos_feats)
    if model.use_orthogonal_mode_embed and model.mode_embed is not None:
        c_vec = c_vec + model.mode_embed[: chaos_feats.shape[0]]

    tx = model._trunk_x_batch(x_grid)
    tt = model._trunk_t_batch(t_grid)
    xt = (tx.unsqueeze(1) * tt.unsqueeze(0)).reshape(n_x * n_t, -1)  # (Nx*Nt, r)

    j_tot = c_vec.shape[0]
    bc = (b_vec.unsqueeze(1) * c_vec.unsqueeze(0)).reshape(bs * j_tot, -1)
    u_tilde = torch.matmul(bc, xt.t()).view(bs, j_tot, n_x, n_t)

    t_factor = t_grid.view(1, 1, 1, n_t)
    ord_act = chaos_orders.to(u_tilde.device).float()
    amp_scale = torch.pow(sig.view(-1, 1), ord_act.view(1, -1)).view(bs, j_tot, 1, 1)

    u0_x, _, _ = model._eval_periodic_u0(u0_s, x_grid)
    u_0 = u0_x.unsqueeze(1).unsqueeze(-1) + t_factor * u_tilde[:, :1]
    u_hi = t_factor * amp_scale[:, 1:] * u_tilde[:, 1:]
    return torch.cat([u_0, u_hi], dim=1)


def _train_wce_no_fast(
    benchmark: str,
    cfg: Dict,
    index_set: MultiIndexSet,
    chaos_feats: torch.Tensor,
    mc_data: Dict[str, torch.Tensor],
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    device: torch.device,
    epochs: int,
    seed: int,
) -> Tuple[torch.nn.Module, float]:
    set_seed(seed)
    param_dim = 3 if benchmark == "advdiff" else 2
    model = _build_pi_wce_model(
        cfg, param_dim, chaos_feats.shape[1], index_set.num_indices, device, True, True
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)
    sig_lo, sig_hi = cfg["problem"]["noise_amplitude_range"]
    orders = index_set.orders.to(device)
    sig = 0.5 * (mc_data["theta"][:, -1] + 1.0) * (sig_hi - sig_lo) + sig_lo

    # Verify GEMM equivalence at epoch 0 before training
    with torch.no_grad():
        u_fast0 = _fast_wce_no_forward_modes(
            model, mc_data["u0"], mc_data["theta"], x_grid, t_grid, chaos_feats, sig, orders
        )
        u_ref0 = model(
            mc_data["u0"],
            mc_data["theta"],
            x_grid,
            t_grid,
            chaos_feats,
            return_derivs=False,
            noise_amp=sig,
            chaos_orders=orders,
        )["u"]
        diff0 = float((u_fast0 - u_ref0).abs().max().item())
        assert diff0 < 1e-4, f"GEMM forward mismatch: {diff0}"

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        u_modes = _fast_wce_no_forward_modes(
            model, mc_data["u0"], mc_data["theta"], x_grid, t_grid, chaos_feats, sig, orders
        )
        mean_p = u_modes[:, 0]
        var_p = (u_modes[:, 1:] ** 2).sum(dim=1)
        loss = F.mse_loss(mean_p, mc_data["mean"]) + 5.0 * F.mse_loss(var_p, mc_data["var"])
        loss.backward()
        opt.step()
        sched.step()
    return model, time.perf_counter() - t0


def _train_single_supervised(
    model_name: str,
    benchmark: str,
    mc_data: Dict[str, torch.Tensor],
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    m_total: int,
    device: torch.device,
    epochs: int,
    seed: int,
) -> Tuple[torch.nn.Module, float]:
    set_seed(seed)
    param_dim = 3 if benchmark == "advdiff" else 2
    n_x, n_t = x_grid.numel(), t_grid.numel()
    xx, tt = torch.meshgrid(x_grid, t_grid, indexing="ij")
    n_inst = mc_data["mean"].shape[0]

    if model_name == "vanilla_deeponet":
        mdl: torch.nn.Module = VanillaMomentDeepONet(n_x, param_dim).to(device)
    elif model_name == "sdeonet":
        mdl = SDEONet(n_x, param_dim, m_total).to(device)
    elif model_name == "gpc_deeponet":
        gpc_idx = MultiIndexSet(num_modes_k=m_total, max_order_p=2)
        mdl = GPCDeeponet(n_x, param_dim, gpc_idx.num_indices).to(device)
    else:
        raise ValueError(model_name)

    opt = torch.optim.Adam(mdl.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)

    t0 = time.perf_counter()
    if model_name == "vanilla_deeponet":
        for _ in range(epochs):
            opt.zero_grad()
            mp, vp = mdl(mc_data["u0"], mc_data["theta"], xx, tt)
            loss = F.mse_loss(mp.view(-1, n_x, n_t), mc_data["mean"]) + 5.0 * F.mse_loss(
                vp.view(-1, n_x, n_t), mc_data["var"]
            )
            loss.backward()
            opt.step()
            sched.step()
    elif model_name == "gpc_deeponet":
        for _ in range(epochs):
            opt.zero_grad()
            coeffs = mdl.forward_modes(mc_data["u0"], mc_data["theta"], xx, tt).view(
                n_inst, -1, n_x, n_t
            )
            mp = coeffs[:, 0]
            vp = (coeffs[:, 1:] ** 2).sum(dim=1)
            loss = F.mse_loss(mp, mc_data["mean"]) + 5.0 * F.mse_loss(vp, mc_data["var"])
            loss.backward()
            opt.step()
            sched.step()
    elif model_name == "sdeonet":
        gen = torch.Generator(device=device).manual_seed(seed + 303)
        n_s = mc_data["samples_final"].shape[1]
        t_final = torch.ones_like(x_grid)
        sqrt_var = torch.sqrt(mc_data["var"].clamp(min=1e-8))
        row_ar = torch.arange(n_inst, device=device)
        for _ in range(epochs):
            opt.zero_grad()
            s_idx = torch.randint(0, n_s, (n_inst,), device=device, generator=gen)
            xi = torch.randn((n_inst, m_total), device=device, generator=gen)
            u_pred_st = mdl(mc_data["u0"], mc_data["theta"], xi, xx, tt).view(n_inst, n_x, n_t)
            u_pred_T = mdl(mc_data["u0"], mc_data["theta"], xi, x_grid, t_final)
            target_st = mc_data["mean"] + sqrt_var * xi[:, :1].unsqueeze(-1)
            target_T = mc_data["samples_final"][row_ar, s_idx]
            loss = F.mse_loss(u_pred_st, target_st) + F.mse_loss(u_pred_T, target_T)
            loss.backward()
            opt.step()
            sched.step()

    return mdl, time.perf_counter() - t0


def _eval_model(
    slug: str,
    mdl: torch.nn.Module,
    u0_test: torch.Tensor,
    th_test: torch.Tensor,
    sig_t: torch.Tensor,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    chaos_feats: torch.Tensor,
    orders: torch.Tensor,
    m_total: int,
    mean_ref: torch.Tensor,
    var_ref: torch.Tensor,
    samples_ref_T: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    n_x, n_t = x_grid.numel(), t_grid.numel()
    xx, tt = torch.meshgrid(x_grid, t_grid, indexing="ij")
    mdl.eval()
    with torch.no_grad():
        if slug in ("pi_wce_v3", "wce_no"):
            modes = mdl(
                u0_test,
                th_test,
                x_grid,
                t_grid,
                chaos_feats,
                return_derivs=False,
                noise_amp=sig_t,
                chaos_orders=orders,
            )["u"].squeeze(0)
            m_pred, v_pred = compute_wce_statistics(modes)
        elif slug == "vanilla_deeponet":
            m_pred, v_pred = mdl(u0_test, th_test, xx, tt)
            m_pred, v_pred = m_pred.view(n_x, n_t), v_pred.view(n_x, n_t)
        elif slug == "gpc_deeponet":
            coeffs = mdl.forward_modes(u0_test, th_test, xx, tt).view(-1, n_x, n_t)
            m_pred = coeffs[0]
            v_pred = (coeffs[1:] ** 2).sum(dim=0)
        elif slug == "sdeonet":
            torch.manual_seed(0)
            n_eval = 256
            xi_eval = torch.randn((n_eval, m_total), device=device)
            u0_e = u0_test.expand(n_eval, -1)
            th_e = th_test.expand(n_eval, -1)
            samples = mdl(u0_e, th_e, xi_eval, xx, tt).view(n_eval, n_x, n_t)
            m_pred = samples.mean(dim=0)
            v_pred = samples.var(dim=0, unbiased=True)
        else:
            raise ValueError(slug)

        rel_m = float(relative_l2_error(m_pred, mean_ref))
        rel_v = float(relative_l2_error(v_pred, var_ref))
        w1_t = _gaussian_w1_T(m_pred, v_pred, samples_ref_T, device)

    return {"rel_l2_mean": rel_m, "rel_l2_var": rel_v, "w1_T": w1_t}


def _aggregate(per_seed: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for metric in ("rel_l2_mean", "rel_l2_var", "w1_T"):
        vals = np.array([v[metric] for v in per_seed.values()], dtype=float)
        ddof = 1 if vals.size > 1 else 0
        out[metric] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=ddof)),
        }
    return out


def _eval_v3_checkpoints(
    benchmark: str,
    seeds: List[int],
    u0_test: torch.Tensor,
    th_test: torch.Tensor,
    sig_t: torch.Tensor,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    m_total: int,
    p_ord: int,
    mean_ref: torch.Tensor,
    var_ref: torch.Tensor,
    samples_ref_T: torch.Tensor,
    device: torch.device,
) -> Dict:
    index_set = MultiIndexSet(num_modes_k=m_total, max_order_p=p_ord)
    chaos_feats = index_set.features(device=device)
    orders = index_set.orders.to(device)
    param_dim = 3 if benchmark == "advdiff" else 2

    per_seed: Dict[str, Dict[str, float]] = {}
    for seed in seeds:
        cfg_file = "configs/default.yaml" if benchmark == "advdiff" else "configs/burgers_v3.yaml"
        cfg = load_config(cfg_file)
        if benchmark == "advdiff":
            ckpt_path = Path(f"results/kaggle_v3_final/advdiff_v3_s{seed}/checkpoint.pt")
        else:
            ckpt_path = Path(f"results/kaggle_v3_final/burgers_v3_s{seed}/checkpoint_last.pt")
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        t_proj_key = "trunk_t_net.u_proj.weight"
        if t_proj_key in sd:
            t_in_dim = int(sd[t_proj_key].shape[1])
            expected_dim = 1 + 2 * int(cfg["model"].get("num_fourier_t", 0))
            if t_in_dim != expected_dim and (t_in_dim - 1) % 2 == 0:
                cfg["model"]["num_fourier_t"] = (t_in_dim - 1) // 2

        mdl = build_v3_model(
            cfg,
            param_dim=param_dim,
            chaos_feat_dim=chaos_feats.shape[1],
            num_modes=index_set.num_indices,
            device=device,
            advdiff_override=(benchmark == "advdiff"),
        )
        mdl.load_state_dict(sd)
        res = _eval_model(
            "pi_wce_v3",
            mdl,
            u0_test,
            th_test,
            sig_t,
            x_grid,
            t_grid,
            chaos_feats,
            orders,
            m_total,
            mean_ref,
            var_ref,
            samples_ref_T,
            device,
        )
        res["epochs"] = 5000 if benchmark == "advdiff" else 8000
        per_seed[str(seed)] = res
        print(
            f"  [v3 s{seed}] RelL2(E)={res['rel_l2_mean']:.4f} | "
            f"RelL2(Var)={res['rel_l2_var']:.4f} | W1(T)={res['w1_T']:.4f}"
        )
    return {"per_seed": per_seed, "summary": _aggregate(per_seed)}


def main() -> None:
    out_path = Path("results/revision/multiseed_fairness_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    seeds = [42, 43, 44]

    n_x, n_t = 64, 21
    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, n_t, device=device)
    gen_test = torch.Generator(device="cpu").manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(1, x_grid, generator=gen_test).to(device)

    payload: Dict = {
        "protocol": {
            "seeds": seeds,
            "ddof": 1,
            "mc_eval_samples": 3000,
            "mc_eval_dt": 0.001,
            "mc_train_paths": 4096,
            "mc_train_dt": 0.002,
            "device": str(device),
        },
        "benchmarks": {},
    }

    configs = [
        ("advdiff", "configs/default.yaml", 5000),
        ("burgers", "configs/burgers.yaml", 8000),
    ]
    baselines = ("wce_no", "vanilla_deeponet", "sdeonet", "gpc_deeponet")

    for benchmark, cfg_path, matched_ep in configs:
        print(f"\n=== Multi-Seed Fairness Audit: {benchmark.upper()} (matched={matched_ep} ep) ===")
        cfg = load_config(cfg_path)
        prob = cfg["problem"]
        wce_cfg = cfg["wce"]
        p_ord = int(wce_cfg["chaos_order_P"])

        if benchmark == "advdiff":
            m_total = int(wce_cfg["num_noise_modes_K"])
            v_t = torch.tensor([0.6], device=device)
            nu_t = torch.tensor([0.05], device=device)
            sig_t = torch.tensor([0.20], device=device)
            th_test = _normalize_advdiff_theta(v_t, nu_t, sig_t, prob)
            mc_ref = solve_mc_advection_diffusion(
                u0_test.squeeze(0), t_grid, v=0.6, nu=0.05, sigma=0.20, num_samples=3000, dt=0.001, seed=999
            )
        else:
            kx, kt = int(wce_cfg["num_spatial_modes_Kx"]), int(wce_cfg["num_temporal_modes_Kt"])
            m_total = kx * kt
            nu_t = torch.tensor([0.03], device=device)
            sig_t = torch.tensor([0.30], device=device)
            th_test = _normalize_burgers_theta(nu_t, sig_t, prob)
            mc_ref = solve_mc_burgers_1d(
                u0_test.squeeze(0),
                t_grid,
                nu=0.03,
                sigma=0.30,
                num_modes_kx=kx,
                num_samples=3000,
                dt=0.001,
                seed=999,
            )

        mean_ref = mc_ref["mean"]
        var_ref = mc_ref["var"]
        samples_ref_T = mc_ref["samples_final"]

        index_set = MultiIndexSet(num_modes_k=m_total, max_order_p=p_ord)
        chaos_feats = index_set.features(device=device)
        orders = index_set.orders.to(device)

        bench_res: Dict = {
            "pi_wce_v3": _eval_v3_checkpoints(
                benchmark,
                seeds,
                u0_test,
                th_test,
                sig_t,
                x_grid,
                t_grid,
                m_total,
                p_ord,
                mean_ref,
                var_ref,
                samples_ref_T,
                device,
            )
        }

        # Verify seed 42 matches Table 15 before launching baseline training
        s42 = bench_res["pi_wce_v3"]["per_seed"]["42"]
        expected = (
            (0.0084, 0.0536, 0.0156) if benchmark == "advdiff" else (0.0154, 0.2033, 0.0657)
        )
        assert abs(s42["rel_l2_mean"] - expected[0]) < 1e-3, f"{benchmark} s42 mean mismatch: {s42}"
        assert abs(s42["rel_l2_var"] - expected[1]) < 1e-3, f"{benchmark} s42 var mismatch: {s42}"
        assert abs(s42["w1_T"] - expected[2]) < 1e-3, f"{benchmark} s42 w1 mismatch: {s42}"

        for ep_budget in (3000, matched_ep):
            for mdl_name in baselines:
                key = f"{mdl_name}_ep{ep_budget}"
                bench_res[key] = {"epochs": ep_budget, "per_seed": {}}

        for seed in seeds:
            set_seed(seed)
            mc_data = _generate_mc_dataset(
                benchmark,
                cfg,
                n_inst=16,
                n_mc=256,
                x_grid=x_grid,
                t_grid=t_grid,
                device=device,
                seed=seed,
            )
            for ep_budget in (3000, matched_ep):
                for mdl_name in baselines:
                    key = f"{mdl_name}_ep{ep_budget}"
                    if mdl_name == "wce_no":
                        mdl, t_s = _train_wce_no_fast(
                            benchmark,
                            cfg,
                            index_set,
                            chaos_feats,
                            mc_data,
                            x_grid,
                            t_grid,
                            device,
                            ep_budget,
                            seed,
                        )
                    else:
                        mdl, t_s = _train_single_supervised(
                            mdl_name,
                            benchmark,
                            mc_data,
                            x_grid,
                            t_grid,
                            m_total,
                            device,
                            ep_budget,
                            seed,
                        )
                    metrics = _eval_model(
                        mdl_name,
                        mdl,
                        u0_test,
                        th_test,
                        sig_t,
                        x_grid,
                        t_grid,
                        chaos_feats,
                        orders,
                        m_total,
                        mean_ref,
                        var_ref,
                        samples_ref_T,
                        device,
                    )
                    metrics["cpu_train_sec"] = float(t_s)
                    bench_res[key]["per_seed"][str(seed)] = metrics
                    print(
                        f"  [{key} s{seed}] {t_s:6.1f}s | "
                        f"E={metrics['rel_l2_mean']:.4f} | Var={metrics['rel_l2_var']:.4f} | W1={metrics['w1_T']:.4f}"
                    )

            for ep_budget in (3000, matched_ep):
                for mdl_name in baselines:
                    key = f"{mdl_name}_ep{ep_budget}"
                    bench_res[key]["summary"] = _aggregate(bench_res[key]["per_seed"])

            payload["benchmarks"][benchmark] = bench_res
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved complete audit to {out_path}")


if __name__ == "__main__":
    main()
