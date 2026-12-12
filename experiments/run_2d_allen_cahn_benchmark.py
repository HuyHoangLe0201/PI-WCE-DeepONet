"""3-Seed Benchmark for Nonlinear Cubic 2D Periodic Multiplicative Stochastic Allen-Cahn.

Evaluates three-factor coordinate-separable PI-WCE-DeepONet2D (0 MC training paths,
with value-preserving triangular stop-gradients) against Classical WCE 2D, 10,000-path
2D Heun-FFT Monte Carlo, PI-WCE 2D (Soft-IC, 0 MC), and moment-matched WCE-NO 2D
(2,048 MC paths) across seeds 42, 43, 44.

Saves results incrementally to ``results/revision/spde_2d_allen_cahn.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import wasserstein_distance
import torch
import torch.nn.functional as F

from experiments.revision_utils import _fast_triple_product
from src.models import PIWCEDeepONet2D, lift_periodic_u0_2d
from src.solvers import (
    sample_periodic_initial_conditions_2d,
    solve_mc_allen_cahn_2d,
    solve_wce_allen_cahn_2d,
)
from src.training import relative_l2_error
from src.utils import set_seed
from src.wce import MultiIndexSet, WickTripleProduct, eval_cosine_basis, eval_wick_hermite_basis

T_MAX = 0.5
SENSOR_SIDE = 12
EVAL_SIDE = 24
EVAL_NT = 26
EPS_RANGE = (0.04, 0.10)
SIGMA_RANGE = (0.05, 0.25)
SEEDS = (42, 43, 44)
EPOCHS = 900


def _norm_theta_ac_2d(eps: torch.Tensor, sig: torch.Tensor) -> torch.Tensor:
    e_n = 2.0 * (eps - EPS_RANGE[0]) / (EPS_RANGE[1] - EPS_RANGE[0]) - 1.0
    s_n = 2.0 * (sig - SIGMA_RANGE[0]) / (SIGMA_RANGE[1] - SIGMA_RANGE[0]) - 1.0
    return torch.stack([e_n, s_n], dim=-1)


def _sample_stratified_t_2d(n_t: int, gen: torch.Generator) -> torch.Tensor:
    n_int = n_t - 2
    edges = torch.linspace(0.0, 1.0, n_int + 1)[:-1]
    interior = (edges + torch.rand(n_int, generator=gen) / float(n_int)) * T_MAX
    return torch.sort(torch.cat([torch.tensor([1e-3]), interior, torch.tensor([T_MAX])]))[0]


def _agg(vals: Sequence[float]) -> Dict:
    v_list = [float(v) for v in vals]
    return {
        "mean": float(statistics.mean(v_list)),
        "std": float(statistics.stdev(v_list)) if len(v_list) > 1 else 0.0,
        "seeds": v_list,
    }


def _compute_w1_2d(
    u_modes_T: torch.Tensor,
    mc_samples_T: torch.Tensor,
    index_set: MultiIndexSet,
    n_draws: int = 2000,
) -> float:
    """Estimate spatially averaged terminal Wasserstein-1 over 12x12 probe points."""
    gen = torch.Generator(device=u_modes_T.device).manual_seed(123)
    xi = torch.randn((n_draws, index_set.k), device=u_modes_T.device, generator=gen)
    h_vals = eval_wick_hermite_basis(xi, index_set)
    modes_sub = u_modes_T[:, ::2, ::2].reshape(index_set.num_indices, -1)
    samp_pred = (h_vals @ modes_sub).detach().cpu().numpy()
    samp_ref = mc_samples_T[:n_draws, ::2, ::2].reshape(min(n_draws, mc_samples_T.shape[0]), -1).detach().cpu().numpy()
    return float(np.mean([wasserstein_distance(samp_pred[:, i], samp_ref[:, i]) for i in range(samp_pred.shape[1])]))


def _cubic_contraction_sg(u_modes: torch.Tensor, triple: WickTripleProduct) -> torch.Tensor:
    """Compute Remark 2 value-preserving triangular stop-gradient cubic contraction."""
    bs, j_modes, n_x, n_y, n_t = u_modes.shape
    uf = u_modes.reshape(bs, j_modes, -1)
    u0_f = uf[:, :1]
    hi_det = uf[:, 1:].detach()
    var_det = (hi_det ** 2).sum(dim=1, keepdim=True)
    eta_only = torch.cat([torch.zeros_like(u0_f), hi_det], dim=1)
    eta2 = _fast_triple_product(eta_only, eta_only, triple)
    eta3_0 = _fast_triple_product(eta_only, eta2, triple)[:, :1]
    u3_0 = u0_f ** 3 + 3.0 * u0_f * var_det + eta3_0

    uf_det0 = torch.cat([u0_f.detach(), uf[:, 1:]], dim=1)
    u2_hi = _fast_triple_product(uf_det0, uf_det0, triple)
    u3_hi = _fast_triple_product(uf_det0, u2_hi, triple)[:, 1:]
    return torch.cat([u3_0, u3_hi], dim=1).reshape(bs, j_modes, n_x, n_y, n_t)


def _build_val_set_ac(gen_seed: int = 777) -> Dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(gen_seed)
    xs = torch.linspace(0.0, 1.0, SENSOR_SIDE + 1)[:-1]
    xg = torch.linspace(0.0, 1.0, 13)[:-1]
    yg = torch.linspace(0.0, 1.0, 13)[:-1]
    tg = torch.linspace(1e-3, T_MAX, 10)
    bs = 8
    u0_s = sample_periodic_initial_conditions_2d(bs, xs, xs, generator=gen)
    eps = torch.empty(bs).uniform_(*EPS_RANGE, generator=gen)
    sig = torch.empty(bs).uniform_(*SIGMA_RANGE, generator=gen)
    th = _norm_theta_ac_2d(eps, sig)
    return {"u0_s": u0_s, "eps": eps, "sig": sig, "th": th, "xg": xg, "yg": yg, "tg": tg}


def _eval_physical_val_loss_ac(
    model: PIWCEDeepONet2D,
    val_set: Dict[str, torch.Tensor],
    idx_set: MultiIndexSet,
    triple: WickTripleProduct,
    chaos_feats: torch.Tensor,
) -> float:
    model.eval()
    with torch.no_grad():
        out = model(
            val_set["u0_s"],
            val_set["th"],
            val_set["xg"],
            val_set["yg"],
            val_set["tg"],
            chaos_feats,
            noise_amp=val_set["sig"],
            chaos_orders=idx_set.orders,
            return_derivs=True,
        )
        u_phys = out["u"]
        bs, jm, nx, ny, nt = u_phys.shape
        uf = u_phys.reshape(bs, jm, -1)
        u2 = _fast_triple_product(uf, uf, triple)
        u3 = _fast_triple_product(uf, u2, triple).reshape(bs, jm, nx, ny, nt)

        m_vals = eval_cosine_basis(val_set["tg"], idx_set.k, t_max=T_MAX)
        forcing = torch.zeros_like(u_phys)
        terms = u_phys[:, idx_set.coupling_source] * (
            idx_set.coupling_weight.view(1, -1, 1, 1, 1)
            * m_vals[:, idx_set.coupling_mode].t().view(1, -1, 1, 1, nt)
        )
        forcing.index_add_(1, idx_set.coupling_target, terms)
        forcing = forcing * val_set["sig"].view(-1, 1, 1, 1, 1)
        res = out["u_t"] - ((val_set["eps"] ** 2).view(-1, 1, 1, 1, 1) * out["u_lap"] + u_phys - u3) - forcing
        return float((res ** 2).mean(dim=(0, 2, 3, 4)).sum().item())


def _eval_model_ac_2d(
    model: PIWCEDeepONet2D,
    u0_sens: torch.Tensor,
    chaos_feats: torch.Tensor,
    idx_set: MultiIndexSet,
    eval_grids: Dict[str, torch.Tensor],
    regimes: Dict[str, Dict],
) -> Dict[str, Dict[str, float]]:
    model.eval()
    xg, yg, tg = eval_grids["xg"], eval_grids["yg"], eval_grids["tg"]
    out_metrics: Dict[str, Dict[str, float]] = {}
    infer_times: List[float] = []
    with torch.no_grad():
        for r_name, reg in regimes.items():
            eps_t = torch.tensor([reg["eps"]])
            sig_t = torch.tensor([reg["sigma"]])
            th_t = _norm_theta_ac_2d(eps_t, sig_t)

            _ = model(u0_sens, th_t, xg, yg, tg, chaos_feats, sig_t, idx_set.orders, return_derivs=False)
            t0 = time.perf_counter()
            for _ in range(5):
                pred_u = model(
                    u0_sens, th_t, xg, yg, tg, chaos_feats, sig_t, idx_set.orders, return_derivs=False
                )["u"].squeeze(0)
            infer_times.append((time.perf_counter() - t0) * 1000.0 / 5.0)

            mean_p = pred_u[0]
            var_p = (pred_u[1:] ** 2).sum(dim=0)
            wce_ref = reg["wce"]
            wce_mean = wce_ref[0]
            wce_var = (wce_ref[1:] ** 2).sum(dim=0)
            mc_ref = reg["mc"]
            w1_val = _compute_w1_2d(pred_u[..., -1], mc_ref["samples_final"], idx_set)
            out_metrics[r_name] = {
                "rel_l2_mean_vs_mc": relative_l2_error(mean_p, mc_ref["mean"]),
                "rel_l2_var_vs_mc": relative_l2_error(var_p, mc_ref["var"]),
                "rel_l2_mean_vs_wce": relative_l2_error(mean_p, wce_mean),
                "rel_l2_var_vs_wce": relative_l2_error(var_p, wce_var),
                "w1_T": w1_val,
            }
    out_metrics["infer_ms"] = float(statistics.mean(infer_times))
    return out_metrics


def _train_pi_wce_ac_2d(
    idx_set: MultiIndexSet,
    triple: WickTripleProduct,
    chaos_feats: torch.Tensor,
    val_set: Dict[str, torch.Tensor],
    seed: int,
    hard_ic: bool = True,
    three_tier: bool = True,
) -> Tuple[PIWCEDeepONet2D, float, int]:
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    xs = torch.linspace(0.0, 1.0, SENSOR_SIDE + 1)[:-1]
    model = PIWCEDeepONet2D(
        sensor_side=SENSOR_SIDE,
        param_dim=2,
        chaos_feat_dim=chaos_feats.shape[-1],
        num_modes=idx_set.num_indices,
        order1_count=idx_set.k,
        three_tier=three_tier,
        hard_ic=hard_ic,
        r0=64,
        r1=64,
        r2=80,
    )
    opt = torch.optim.Adam(model.parameters(), lr=1.8e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=5e-5)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if three_tier else None
    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    bs, n_xy, n_t = 10, 10, 10
    tgt = idx_set.coupling_target
    src = idx_set.coupling_source
    mode_i = idx_set.coupling_mode
    w_c = idx_set.coupling_weight
    t_zero = torch.zeros(1)
    ord_t = idx_set.orders
    w_shells = torch.where(ord_t == 0, 8.0, torch.where(ord_t == 1, 2.0, 1.0)).view(1, idx_set.num_indices, 1, 1, 1)

    t0_wall = time.perf_counter()
    for ep in range(1, EPOCHS + 1):
        model.train()
        u0_s = sample_periodic_initial_conditions_2d(bs, xs, xs, generator=gen)
        eps = torch.empty(bs).uniform_(*EPS_RANGE, generator=gen)
        sig = torch.empty(bs).uniform_(*SIGMA_RANGE, generator=gen)
        th = _norm_theta_ac_2d(eps, sig)

        xg = torch.sort(torch.rand(n_xy, generator=gen))[0]
        yg = torch.sort(torch.rand(n_xy, generator=gen))[0]
        tg = _sample_stratified_t_2d(n_t, gen)

        out = model(
            u0_s, th, xg, yg, tg, chaos_feats, noise_amp=sig, chaos_orders=ord_t, return_derivs=True
        )
        m_vals = eval_cosine_basis(tg, idx_set.k, t_max=T_MAX)
        u_phys = out["u"]

        if hard_ic:
            u3_sg = _cubic_contraction_sg(u_phys, triple)
            terms = u_phys.detach()[:, src] * (w_c.view(1, -1, 1, 1, 1) * m_vals[:, mode_i].t().view(1, -1, 1, 1, n_t))
            forcing = torch.zeros_like(u_phys)
            forcing.index_add_(1, tgt, terms)
            forcing = forcing * sig.view(bs, 1, 1, 1, 1)

            res = out["u_t"] - ((eps ** 2).view(bs, 1, 1, 1, 1) * out["u_lap"] + u_phys - u3_sg) - forcing
            scales = (sig.view(bs, 1) ** ord_t.view(1, -1)).view(bs, idx_set.num_indices, 1, 1, 1)
            r_tilde = res / scales
            ell_t = (w_shells * (r_tilde ** 2)).mean(dim=(0, 2, 3))  # (J, N_t) -> sum modes per time
            ell_k = ell_t.sum(dim=0)  # (N_t,)
            cum_l = torch.cumsum(ell_k.detach(), dim=0) - ell_k.detach()
            denom = ell_k.detach().sum().clamp_min(1e-12)
            w_tilde = torch.exp(-1.0 * (cum_l / denom))
            w_causal = w_tilde / w_tilde.mean().clamp_min(1e-12)
            loss = (w_causal * ell_k).mean()
        else:
            uf = u_phys.reshape(bs, idx_set.num_indices, -1)
            u2 = _fast_triple_product(uf, uf, triple)
            u3 = _fast_triple_product(uf, u2, triple).reshape(bs, idx_set.num_indices, n_xy, n_xy, n_t)
            terms = u_phys[:, src] * (w_c.view(1, -1, 1, 1, 1) * m_vals[:, mode_i].t().view(1, -1, 1, 1, n_t))
            forcing = torch.zeros_like(u_phys)
            forcing.index_add_(1, tgt, terms)
            forcing = forcing * sig.view(bs, 1, 1, 1, 1)
            res = out["u_t"] - ((eps ** 2).view(bs, 1, 1, 1, 1) * out["u_lap"] + u_phys - u3) - forcing

            u0_c, _, _, _ = lift_periodic_u0_2d(u0_s, xg, yg, domain_length=1.0)
            out_ic = model(
                u0_s, th, xg, yg, t_zero, chaos_feats, noise_amp=sig, chaos_orders=ord_t, return_derivs=False
            )["u"]
            ic_loss = F.mse_loss(out_ic[:, 0, :, :, 0], u0_c) + (out_ic[:, 1:, :, :, 0] ** 2).sum(dim=1).mean()
            pde_loss = (
                8.0 * (res[:, 0] ** 2).mean()
                + 2.0 * (res[:, 1:5] ** 2).mean(dim=(0, 2, 3, 4)).sum()
                + 1.0 * (res[:, 5:] ** 2).mean(dim=(0, 2, 3, 4)).sum()
            )
            loss = pde_loss + 20.0 * ic_loss

        opt.zero_grad()
        loss.backward()
        model.clip_grad_norm_by_hierarchy(1.0)
        opt.step()
        sched.step()

        if ema is not None:
            decay = min(0.992, float(1 + ep) / float(10 + ep))
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema[k].mul_(decay).add_(v, alpha=1.0 - decay)

        if three_tier and (ep % 100 == 0 or ep == EPOCHS):
            assert ema is not None
            raw_v = _eval_physical_val_loss_ac(model, val_set, idx_set, triple, chaos_feats)
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema)
            ema_v = _eval_physical_val_loss_ac(model, val_set, idx_set, triple, chaos_feats)
            if min(raw_v, ema_v) < best_val:
                best_val = min(raw_v, ema_v)
                best_state = {k: v.detach().clone() for k, v in (model.state_dict() if ema_v <= raw_v else backup).items()}
            model.load_state_dict(backup)

        if ep % 300 == 0 or ep == EPOCHS:
            tag = "PI-WCE-AC-2D" if (three_tier and hard_ic) else "Soft-IC-AC-2D"
            print(f"  [{tag} s={seed}] ep={ep}/{EPOCHS} loss={loss.item():.5f} ({time.perf_counter()-t0_wall:.1f}s)", flush=True)

    train_sec = time.perf_counter() - t0_wall
    if three_tier:
        model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    return model, train_sec, n_params


def _generate_2d_ac_mc_dataset(
    xg: torch.Tensor,
    tg: torch.Tensor,
    n_inst: int = 16,
    n_mc: int = 128,
    dt: float = 0.002,
    seed: int = 42,
) -> Tuple[Dict[str, torch.Tensor], float]:
    """Generate 16 x 128 = 2,048 paired 2D Allen-Cahn MC paths for WCE-NO moment matching."""
    t0 = time.perf_counter()
    gen = torch.Generator().manual_seed(seed + 3000)
    n_xy = xg.numel()
    n_steps = int(round(T_MAX / dt))
    sqrt_dt = math.sqrt(dt)
    eval_steps = {int(round(float(t.item()) / dt)): i for i, t in enumerate(tg)}
    n_eval = tg.numel()

    fx = 2.0 * math.pi * torch.fft.fftfreq(n_xy, d=1.0 / n_xy)
    fy = 2.0 * math.pi * torch.fft.fftfreq(n_xy, d=1.0 / n_xy)
    wx, wy = torch.meshgrid(fx, fy, indexing="ij")

    u0_sens_list, th_list, mean_list, var_list = [], [], [], []
    for inst in range(n_inst):
        u0_eval = sample_periodic_initial_conditions_2d(1, xg, xg, generator=gen).squeeze(0)
        u0_s = u0_eval[::2, ::2]
        eps = float(torch.empty(1).uniform_(*EPS_RANGE, generator=gen).item())
        sig = float(torch.empty(1).uniform_(*SIGMA_RANGE, generator=gen).item())
        th = _norm_theta_ac_2d(torch.tensor([eps]), torch.tensor([sig])).squeeze(0)
        exp_diff = torch.exp(-(eps ** 2) * (wx ** 2 + wy ** 2) * dt)

        u = u0_eval.unsqueeze(0).expand(n_mc, n_xy, n_xy).clone()
        paths = torch.zeros((n_mc, n_xy, n_xy, n_eval), dtype=u.dtype)
        if 0 in eval_steps:
            paths[..., eval_steps[0]] = u
        dw_all = torch.randn((n_mc, n_steps), generator=torch.Generator().manual_seed(seed + 100 + inst)) * sqrt_dt
        for step in range(1, n_steps + 1):
            k1 = u - u ** 3
            u_mid = u + dt * k1
            k2 = u_mid - u_mid ** 3
            u_react = u + 0.5 * dt * (k1 + k2)
            u_det = torch.fft.ifft2(torch.fft.fft2(u_react, dim=(-2, -1)) * exp_diff.unsqueeze(0), dim=(-2, -1)).real
            dw = dw_all[:, step - 1].view(n_mc, 1, 1)
            u = u_det * torch.exp(sig * dw - 0.5 * (sig ** 2) * dt)
            if step in eval_steps:
                paths[..., eval_steps[step]] = u

        u0_sens_list.append(u0_s)
        th_list.append(th)
        mean_list.append(paths.mean(dim=0))
        var_list.append(paths.var(dim=0, unbiased=False))

    return {
        "u0_s": torch.stack(u0_sens_list),
        "th": torch.stack(th_list),
        "mean": torch.stack(mean_list),
        "var": torch.stack(var_list),
    }, time.perf_counter() - t0


def _train_wce_no_moment_ac_2d(
    idx_set: MultiIndexSet,
    chaos_feats: torch.Tensor,
    mc_data: Dict[str, torch.Tensor],
    xg: torch.Tensor,
    tg: torch.Tensor,
    seed: int,
) -> Tuple[PIWCEDeepONet2D, float, int]:
    """Train 2D WCE-NO baseline via supervised Parseval moment matching on 2,048 MC paths."""
    set_seed(seed)
    model = PIWCEDeepONet2D(
        sensor_side=SENSOR_SIDE,
        param_dim=2,
        chaos_feat_dim=chaos_feats.shape[-1],
        num_modes=idx_set.num_indices,
        order1_count=idx_set.k,
        three_tier=False,
        hard_ic=False,
        r2=80,
    )
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=5e-5)

    t0 = time.perf_counter()
    for ep in range(1, EPOCHS + 1):
        model.train()
        pred = model(
            mc_data["u0_s"], mc_data["th"], xg, xg, tg, chaos_feats, return_derivs=False
        )["u"]
        mean_p = pred[:, 0]
        var_p = (pred[:, 1:] ** 2).sum(dim=1)
        loss = F.mse_loss(mean_p, mc_data["mean"]) + 5.0 * F.mse_loss(var_p, mc_data["var"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if ep % 300 == 0 or ep == EPOCHS:
            print(f"  [WCE-NO-AC-Mom-2D s={seed}] ep={ep}/{EPOCHS} loss={loss.item():.5f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    return model, time.perf_counter() - t0, sum(p.numel() for p in model.parameters())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    out_path = Path("results/revision/spde_2d_allen_cahn.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    triple = WickTripleProduct(idx_set)
    chaos_feats = idx_set.features()

    xg = torch.linspace(0.0, 1.0, EVAL_SIDE + 1)[:-1]
    tg = torch.linspace(0.0, T_MAX, EVAL_NT)
    eval_grids = {"xg": xg, "yg": xg, "tg": tg}

    gen_test = torch.Generator().manual_seed(999)
    u0_test_eval = sample_periodic_initial_conditions_2d(1, xg, xg, generator=gen_test)  # (1, 24, 24)
    u0_test_sens = u0_test_eval[:, ::2, ::2]  # (1, 12, 12)

    regimes_spec = {
        "in_dist": {"eps": 0.06, "sigma": 0.18},
        "ood_sigma": {"eps": 0.06, "sigma": 0.35},
    }
    regimes: Dict[str, Dict] = {}
    classical_floors: Dict[str, Dict[str, float]] = {}
    for r_name, spec in regimes_spec.items():
        t0_w = time.perf_counter()
        wce_ref = solve_wce_allen_cahn_2d(
            u0_test_eval.squeeze(0),
            tg,
            eps=spec["eps"],
            sigma=spec["sigma"],
            index_set=idx_set,
            triple_product=triple,
            dt=0.001,
            t_max=T_MAX,
        )
        wce_sec = time.perf_counter() - t0_w
        mc_ref = solve_mc_allen_cahn_2d(
            u0_test_eval.squeeze(0),
            tg,
            eps=spec["eps"],
            sigma=spec["sigma"],
            num_samples=10000,
            dt=0.001,
            seed=52 if r_name == "in_dist" else 53,
        )
        wce_mean, wce_var = wce_ref[0], (wce_ref[1:] ** 2).sum(dim=0)
        w1_wce = _compute_w1_2d(wce_ref[..., -1], mc_ref["samples_final"], idx_set)
        classical_floors[r_name] = {
            "rel_l2_mean_vs_mc": relative_l2_error(wce_mean, mc_ref["mean"]),
            "rel_l2_var_vs_mc": relative_l2_error(wce_var, mc_ref["var"]),
            "w1_T": w1_wce,
            "wce_sec": wce_sec,
            "mc_sec": float(mc_ref["elapsed_sec"]),
        }
        regimes[r_name] = {**spec, "wce": wce_ref, "mc": mc_ref}
        print(
            f"[2D AC Classical WCE {r_name}] Mean={classical_floors[r_name]['rel_l2_mean_vs_mc']:.4f}, "
            f"Var={classical_floors[r_name]['rel_l2_var_vs_mc']:.4f}, W1={w1_wce:.4f} "
            f"(WCE={wce_sec:.1f}s, MC10k={mc_ref['elapsed_sec']:.1f}s)",
            flush=True,
        )

    val_set = _build_val_set_ac()
    mc_train, mc_train_gen_sec = _generate_2d_ac_mc_dataset(xg, tg, n_inst=16, n_mc=128, dt=0.002, seed=42)
    print(f"[2D AC WCE-NO train MC (16x128=2048 paths)] generated in {mc_train_gen_sec:.2f}s", flush=True)

    summary: Dict = {
        "config": {
            "pde": "stochastic_allen_cahn_2d",
            "domain": "[0, 1)^2",
            "t_max": T_MAX,
            "K_t": 4,
            "P": 2,
            "J": idx_set.num_indices,
            "N_nnz": int(triple.idx_a.numel()),
            "sensor_grid": [SENSOR_SIDE, SENSOR_SIDE],
            "eval_grid": [EVAL_SIDE, EVAL_SIDE, EVAL_NT],
            "epochs": EPOCHS,
            "seeds": list(SEEDS),
            "eps_range": list(EPS_RANGE),
            "sigma_train_range": list(SIGMA_RANGE),
            "regimes": regimes_spec,
        },
        "classical_wce_floor": classical_floors,
        "wce_no_mc_gen_sec": mc_train_gen_sec,
        "models": {},
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    runners = [
        ("pi_wce_ac_2d", lambda s: _train_pi_wce_ac_2d(idx_set, triple, chaos_feats, val_set, s, hard_ic=True, three_tier=True)),
        ("soft_ic_ac_2d", lambda s: _train_pi_wce_ac_2d(idx_set, triple, chaos_feats, val_set, s, hard_ic=False, three_tier=False)),
        ("wce_no_moment_ac_2d", lambda s: _train_wce_no_moment_ac_2d(idx_set, chaos_feats, mc_train, xg, tg, s)),
    ]

    for m_key, train_fn in runners:
        per_seed = []
        for s in SEEDS:
            model, train_sec, n_params = train_fn(s)
            metrics = _eval_model_ac_2d(model, u0_test_sens, chaos_feats, idx_set, eval_grids, regimes)
            metrics["seed"] = s
            metrics["train_sec"] = train_sec
            metrics["params"] = n_params
            per_seed.append(metrics)
            print(
                f"  -> [{m_key} s={s}] InDist(E={metrics['in_dist']['rel_l2_mean_vs_mc']:.4f}, "
                f"V={metrics['in_dist']['rel_l2_var_vs_mc']:.4f}, W1={metrics['in_dist']['w1_T']:.4f}) | "
                f"OOD(E={metrics['ood_sigma']['rel_l2_mean_vs_mc']:.4f}, "
                f"V={metrics['ood_sigma']['rel_l2_var_vs_mc']:.4f}, W1={metrics['ood_sigma']['w1_T']:.4f}) "
                f"train={train_sec:.1f}s infer={metrics['infer_ms']:.2f}ms",
                flush=True,
            )

        agg_entry: Dict = {
            "params": per_seed[0]["params"],
            "train_sec": _agg([x["train_sec"] for x in per_seed]),
            "infer_ms": _agg([x["infer_ms"] for x in per_seed]),
            "per_seed": per_seed,
        }
        for r_name in ("in_dist", "ood_sigma"):
            agg_entry[r_name] = {
                mk: _agg([x[r_name][mk] for x in per_seed])
                for mk in ("rel_l2_mean_vs_mc", "rel_l2_var_vs_mc", "rel_l2_mean_vs_wce", "rel_l2_var_vs_wce", "w1_T")
            }
        summary["models"][m_key] = agg_entry
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved complete 2D Allen-Cahn benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
