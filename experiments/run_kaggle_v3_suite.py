"""Turnkey Kaggle GPU suite for PI-WCE-DeepONet v3 (Hierarchical Order-Decoupled ModifiedMLP)."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import torch

from experiments.benchmark_classical_wce_breakeven import solve_classical_wce_burgers
from experiments.run_10baselines_suite import (
    _normalize_advdiff_theta,
    _normalize_burgers_theta,
    _sample_ic_pair,
)
from experiments.train_allen_cahn import normalize_ac_theta
from src.models import PIWCEDeepONet
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_mc_advection_diffusion,
    solve_mc_allen_cahn_1d,
    solve_mc_burgers_1d,
)
from src.training import (
    compute_advection_diffusion_wce_loss,
    compute_allen_cahn_wce_loss,
    compute_burgers_wce_loss,
    mean_wasserstein_1,
    reconstruct_wce_samples,
    relative_l2_error,
)
from src.utils import load_config, resolve_device, set_seed
from src.wce import MultiIndexSet, WickTripleProduct

EVAL_METRICS = ("rel_l2_mean", "rel_l2_var", "rel_l2_mean_T", "rel_l2_var_T", "w1")
VAL_METRICS = ("sigma_norm", "weighted", "physical")


def _agg(vals: List[float]) -> Dict:
    return {
        "mean": float(statistics.mean(vals)),
        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        "seeds": [float(v) for v in vals],
    }


def _sample_stratified_t(n_t: int, device: torch.device, gen: torch.Generator) -> torch.Tensor:
    """Sample strictly ascending stratified random collocation times over [0, 1] with exact endpoints."""
    if n_t <= 2:
        return torch.linspace(0.0, 1.0, n_t, device=device)
    n_int = n_t - 2
    edges = torch.linspace(0.0, 1.0, n_int + 1, device=device)[:-1]
    width = 1.0 / n_int
    interior = edges + torch.rand(n_int, device=device, generator=gen) * width
    return torch.cat([torch.zeros(1, device=device), interior, torch.ones(1, device=device)])


def _build_t_col(
    n_t: int, n_early: int, early_window: float, device: torch.device, gen: torch.Generator
) -> torch.Tensor:
    """Combine stratified [0, 1] collocation times with extra early-time samples."""
    t_strat = _sample_stratified_t(n_t, device, gen)
    if n_early <= 0:
        return t_strat
    t_early = torch.rand(n_early, device=device, generator=gen) * early_window
    return torch.sort(torch.cat([t_strat, t_early]))[0]


def build_v3_model(
    cfg: Dict,
    param_dim: int,
    chaos_feat_dim: int,
    num_modes: int,
    device: torch.device,
    advdiff_override: bool = False,
) -> PIWCEDeepONet:
    m_cfg = cfg["model"]
    if advdiff_override:
        return PIWCEDeepONet(
            branch_sensors=m_cfg["branch_sensors"],
            param_dim=param_dim,
            chaos_feat_dim=chaos_feat_dim,
            branch_hidden_dims=m_cfg["branch_hidden_dims"],
            trunk_hidden_dims=m_cfg["trunk_hidden_dims"],
            chaos_embed_dims=m_cfg["chaos_embed_dims"],
            latent_dim_r=128,
            activation=m_cfg["activation"],
            num_fourier_x=6,
            num_fourier_t=3,
            hard_ic_higher_modes=True,
            hard_ic_mode0=True,
            max_wce_modes=num_modes,
            use_orthogonal_mode_embed=True,
            use_modified_mlp=True,
            decoupled_mean_net=True,
            mean_latent_dim_r=64,
            decoupled_order1_net=True,
            order1_latent_dim_r=64,
        ).to(device)
    return PIWCEDeepONet(
        branch_sensors=m_cfg["branch_sensors"],
        param_dim=param_dim,
        chaos_feat_dim=chaos_feat_dim,
        branch_hidden_dims=m_cfg["branch_hidden_dims"],
        trunk_hidden_dims=m_cfg["trunk_hidden_dims"],
        chaos_embed_dims=m_cfg["chaos_embed_dims"],
        latent_dim_r=m_cfg["latent_dim_r"],
        activation=m_cfg["activation"],
        num_fourier_x=m_cfg.get("num_fourier_x", 6),
        num_fourier_t=m_cfg.get("num_fourier_t", 3),
        hard_ic_higher_modes=True,
        hard_ic_mode0=True,
        max_wce_modes=num_modes,
        use_orthogonal_mode_embed=True,
        use_modified_mlp=m_cfg.get("use_modified_mlp", True),
        decoupled_mean_net=m_cfg.get("decoupled_mean_net", True),
        mean_latent_dim_r=m_cfg.get("mean_latent_dim_r", 128),
        decoupled_order1_net=m_cfg.get("decoupled_order1_net", True),
        order1_latent_dim_r=m_cfg.get("order1_latent_dim_r", 128),
        order_matched_t_lift=m_cfg.get("order_matched_t_lift", False),
    ).to(device)


def _compute_val_pde_with_sig(
    model: PIWCEDeepONet,
    u0_val: torch.Tensor,
    th_val: torch.Tensor,
    sig_val: torch.Tensor,
    x_val: torch.Tensor,
    t_val: torch.Tensor,
    chaos_feats: torch.Tensor,
    orders: torch.Tensor,
    loss_fn: Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]],
) -> float:
    model.eval()
    with torch.no_grad():
        pred_val = model(
            u0_val,
            th_val,
            x_val,
            t_val,
            chaos_feats,
            return_derivs=True,
            noise_amp=sig_val,
            chaos_orders=orders,
        )
        val_losses = loss_fn(pred_val)
    model.train()
    return float(val_losses["pde"].item())


def _init_ema(model: PIWCEDeepONet) -> Dict[str, torch.Tensor]:
    """Create on-device EMA shadow weights for floating-point parameters/buffers."""
    return {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if v.dtype.is_floating_point
    }


def _update_ema(
    ema: Dict[str, torch.Tensor], model: PIWCEDeepONet, decay: float, ep: int
) -> None:
    """Update EMA weights in place with standard ramp-up d = min(decay, (1+ep)/(10+ep))."""
    d = min(decay, (1.0 + ep) / (10.0 + ep))
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if k in ema:
                ema[k].mul_(d).add_(v.detach(), alpha=1.0 - d)


def _eval_val_and_update_best(
    model: PIWCEDeepONet,
    ema: Dict[str, torch.Tensor] | None,
    u0_val: torch.Tensor,
    th_val: torch.Tensor,
    sig_val_t: torch.Tensor,
    x_val: torch.Tensor,
    t_val: torch.Tensor,
    chaos_feats: torch.Tensor,
    orders: torch.Tensor,
    val_loss_fn: Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]],
    best_val: float,
    best_val_ema: float,
    best_epoch: int,
    best_source: str,
    best_state: Dict[str, torch.Tensor] | None,
    ep: int,
    verify_restore: bool = False,
) -> Tuple[float, float | None, float, float, int, str, Dict[str, torch.Tensor] | None]:
    """Evaluate raw and optional EMA validation residuals and update best checkpoint."""
    raw_val = _compute_val_pde_with_sig(
        model, u0_val, th_val, sig_val_t, x_val, t_val, chaos_feats, orders, val_loss_fn
    )
    ema_val: float | None = None
    if ema is not None:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema, strict=False)
        ema_val = _compute_val_pde_with_sig(
            model, u0_val, th_val, sig_val_t, x_val, t_val, chaos_feats, orders, val_loss_fn
        )
        if ema_val < best_val_ema:
            best_val_ema = ema_val
        cand_src, cand_val = ("ema", ema_val) if ema_val < raw_val else ("raw", raw_val)
        if cand_val < best_val:
            best_val = cand_val
            best_epoch = ep
            best_source = cand_src
            src_dict = model.state_dict() if cand_src == "ema" else backup
            best_state = {k: v.detach().cpu().clone() for k, v in src_dict.items()}
        model.load_state_dict(backup)
        if verify_restore:
            restored_val = _compute_val_pde_with_sig(
                model, u0_val, th_val, sig_val_t, x_val, t_val, chaos_feats, orders, val_loss_fn
            )
            if abs(restored_val - raw_val) >= 1e-6:
                raise RuntimeError(
                    f"EMA restore check failed: raw_before={raw_val:.8f}, restored={restored_val:.8f}"
                )
    else:
        if raw_val < best_val:
            best_val = raw_val
            best_epoch = ep
            best_source = "raw"
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return raw_val, ema_val, best_val, best_val_ema, best_epoch, best_source, best_state


def _val_metrics_from_residual(
    residual: torch.Tensor,
    sig_val: torch.Tensor,
    orders: torch.Tensor,
    weights: Tuple[float, float, float] = (10.0, 2.0, 0.5),
) -> Dict[str, float]:
    """Compute M0 (sigma_norm), M1 (weighted), and M2 (physical Parseval) from raw residuals."""
    orders = orders.to(residual.device)
    sig_val = sig_val.to(residual.device)
    j_modes = residual.shape[1]
    sig_scale = torch.pow(
        sig_val.view(-1, 1), orders.float().view(1, -1)
    ).clamp_min(1e-6).view(-1, j_modes, 1, 1)
    r_norm2 = (residual / sig_scale) ** 2
    r_phys2 = residual ** 2
    m0 = 0.0
    m1 = 0.0
    m2 = 0.0
    for p, w in zip((0, 1, 2), weights):
        mask = orders == p
        if mask.any():
            np_val = float(r_norm2[:, mask].mean(dim=(0, 2, 3)).sum().item())
            pp_val = float(r_phys2[:, mask].mean(dim=(0, 2, 3)).sum().item())
            m0 += np_val
            m1 += w * np_val
            m2 += pp_val
    return {"sigma_norm": m0, "weighted": m1, "physical": m2}


def _compute_val_metrics_with_sig(
    model: PIWCEDeepONet,
    u0_val: torch.Tensor,
    th_val: torch.Tensor,
    sig_val: torch.Tensor,
    x_val: torch.Tensor,
    t_val: torch.Tensor,
    chaos_feats: torch.Tensor,
    orders: torch.Tensor,
    val_loss_fn: Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]],
    weights: Tuple[float, float, float] = (10.0, 2.0, 0.5),
) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        pred_val = model(
            u0_val,
            th_val,
            x_val,
            t_val,
            chaos_feats,
            return_derivs=True,
            noise_amp=sig_val,
            chaos_orders=orders,
        )
        val_losses = val_loss_fn(pred_val)
    model.train()
    return _val_metrics_from_residual(val_losses["residual"], sig_val, orders, weights=weights)


def _eval_val_and_update_best_multi(
    model: PIWCEDeepONet,
    ema: Dict[str, torch.Tensor] | None,
    u0_val: torch.Tensor,
    th_val: torch.Tensor,
    sig_val_t: torch.Tensor,
    x_val: torch.Tensor,
    t_val: torch.Tensor,
    chaos_feats: torch.Tensor,
    orders: torch.Tensor,
    val_loss_fn: Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]],
    best_vals: Dict[str, float],
    best_vals_ema: Dict[str, float],
    best_epochs: Dict[str, int],
    best_sources: Dict[str, str],
    best_states: Dict[str, Dict[str, torch.Tensor] | None],
    ep: int,
    primary_metric: str,
    verify_restore: bool = False,
    weights: Tuple[float, float, float] = (10.0, 2.0, 0.5),
) -> Tuple[Dict[str, float], Dict[str, float] | None]:
    """Evaluate M0/M1/M2 for raw and EMA weights and track best checkpoints per metric."""
    raw_m = _compute_val_metrics_with_sig(
        model, u0_val, th_val, sig_val_t, x_val, t_val, chaos_feats, orders, val_loss_fn, weights=weights
    )
    ema_m: Dict[str, float] | None = None
    if ema is not None:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema, strict=False)
        ema_m = _compute_val_metrics_with_sig(
            model, u0_val, th_val, sig_val_t, x_val, t_val, chaos_feats, orders, val_loss_fn, weights=weights
        )
        ema_cpu: Dict[str, torch.Tensor] | None = None
        raw_cpu: Dict[str, torch.Tensor] | None = None
        for m in VAL_METRICS:
            if ema_m[m] < best_vals_ema[m]:
                best_vals_ema[m] = ema_m[m]
            cand_src, cand_val = ("ema", ema_m[m]) if ema_m[m] < raw_m[m] else ("raw", raw_m[m])
            if cand_val < best_vals[m]:
                best_vals[m] = cand_val
                best_epochs[m] = ep
                best_sources[m] = cand_src
                if cand_src == "ema":
                    if ema_cpu is None:
                        ema_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_states[m] = ema_cpu
                else:
                    if raw_cpu is None:
                        raw_cpu = {k: v.detach().cpu().clone() for k, v in backup.items()}
                    best_states[m] = raw_cpu
        model.load_state_dict(backup)
        if verify_restore:
            restored_m = _compute_val_metrics_with_sig(
                model, u0_val, th_val, sig_val_t, x_val, t_val, chaos_feats, orders, val_loss_fn, weights=weights
            )
            if abs(restored_m[primary_metric] - raw_m[primary_metric]) >= 1e-6:
                raise RuntimeError(
                    f"EMA restore check failed ({primary_metric}): "
                    f"raw_before={raw_m[primary_metric]:.8f}, restored={restored_m[primary_metric]:.8f}"
                )
    else:
        raw_cpu = None
        for m in VAL_METRICS:
            if raw_m[m] < best_vals[m]:
                best_vals[m] = raw_m[m]
                best_epochs[m] = ep
                best_sources[m] = "raw"
                if raw_cpu is None:
                    raw_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_states[m] = raw_cpu
    return raw_m, ema_m


def _eval_against_mc_cache(
    model: PIWCEDeepONet,
    u0_test: torch.Tensor,
    x_sensors: torch.Tensor,
    t_eval: torch.Tensor,
    chaos_feats: torch.Tensor,
    index_set: MultiIndexSet,
    regime_specs: Sequence[Tuple[str, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]],
    n_w1_samples: int,
    device: torch.device,
) -> Dict[str, Dict]:
    """Evaluate model on precomputed MC references without recomputing MC trajectories."""
    model.eval()
    out: Dict[str, Dict] = {}
    for name, th_t, sig_t, mc in regime_specs:
        with torch.no_grad():
            modes = model(
                u0_test,
                th_t,
                x_sensors,
                t_eval,
                chaos_feats,
                return_derivs=False,
                noise_amp=sig_t,
                chaos_orders=index_set.orders,
            )["u"].squeeze(0)
            mp, vp = compute_wce_statistics(modes)
            sp = reconstruct_wce_samples(modes[:, :, -1], index_set, num_samples=n_w1_samples)
        out[name] = {
            "rel_l2_mean": float(relative_l2_error(mp, mc["mean"])),
            "rel_l2_var": float(relative_l2_error(vp, mc["var"])),
            "rel_l2_mean_T": float(relative_l2_error(mp[:, -1], mc["mean"][:, -1])),
            "rel_l2_var_T": float(relative_l2_error(vp[:, -1], mc["var"][:, -1])),
            "w1": float(mean_wasserstein_1(sp, mc["samples_final"])),
        }
    return out


def train_and_eval_burgers_v3(
    cfg: Dict,
    seed: int,
    device: torch.device,
    out_dir: Path,
    epochs: int,
    bs_override: int | None = None,
    val_every_override: int | None = None,
    ema_decay_override: float | None = None,
    verify_ema_restore: bool = False,
    init_state: Dict | None = None,
    lr_override: float | None = None,
    val_metric: str = "sigma_norm",
) -> Dict:
    if val_metric not in VAL_METRICS:
        raise ValueError(f"Unsupported val_metric={val_metric}; expected one of {VAL_METRICS}")
    set_seed(seed)
    prob, wce_cfg, t_cfg = cfg["problem"], cfg["wce"], cfg["training"]
    kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
    m_tot = kx * kt

    index_set = MultiIndexSet(num_modes_k=m_tot, max_order_p=wce_cfg["chaos_order_P"])
    triple = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)

    x_sensors = torch.linspace(0.0, 1.0, cfg["model"]["branch_sensors"] + 1, device=device)[:-1]
    x_col = torch.linspace(0.0, 1.0, t_cfg["collocation_x"] + 1, device=device)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21, device=device)

    n_early = int(t_cfg.get("early_t_points", 4))
    early_win = float(t_cfg.get("early_t_window", 0.1))
    val_every = int(val_every_override if val_every_override is not None else t_cfg.get("val_every", 500))
    ema_decay = float(ema_decay_override if ema_decay_override is not None else t_cfg.get("ema_decay", 0.0))

    # Fixed label-free validation batch on training parameter ranges + 101-point temporal grid
    val_gen = torch.Generator(device="cpu").manual_seed(777)
    u0_val, _ = _sample_ic_pair(8, x_sensors.cpu(), x_sensors.cpu(), val_gen)
    nu_val_t = torch.empty(8).uniform_(*prob["viscosity_range"], generator=val_gen)
    sig_val_t = torch.empty(8).uniform_(*prob["noise_amplitude_range"], generator=val_gen)
    u0_val = u0_val.to(device)
    nu_val_t = nu_val_t.to(device)
    sig_val_t = sig_val_t.to(device)
    th_val = _normalize_burgers_theta(nu_val_t, sig_val_t, prob)
    x_val = x_sensors
    t_val = torch.linspace(0.0, 1.0, 101, device=device)

    # Precompute CPU-seeded evaluation IC & MC caches (MC is strictly for final/monitor eval)
    gen_eval = torch.Generator(device="cpu").manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(1, x_sensors.cpu(), generator=gen_eval).to(device)
    n_mc_ref = cfg["evaluation"]["mc_samples_reference"]
    dt_ref = cfg["evaluation"]["dt_reference"]
    regime_params = [("In-Dist", 0.04, 0.15), ("OOD", 0.03, 0.30)]
    mc_cache = []
    for name, nu_v, sig_v in regime_params:
        th_t = _normalize_burgers_theta(
            torch.tensor([nu_v], device=device), torch.tensor([sig_v], device=device), prob
        )
        sig_t = torch.tensor([sig_v], device=device)
        mc = solve_mc_burgers_1d(
            u0_test.squeeze(0), t_eval, nu=nu_v, sigma=sig_v, num_modes_kx=kx,
            num_samples=n_mc_ref, dt=dt_ref, seed=999,
        )
        mc_cache.append((name, nu_v, sig_v, th_t, sig_t, mc))

    ood_th_chk, ood_sig_chk, mc_ood_check = mc_cache[1][3], mc_cache[1][4], mc_cache[1][5]

    model = build_v3_model(cfg, 2, chaos_feats.shape[-1], index_set.num_indices, device)
    if init_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in init_state.items()})
    lr_val = float(lr_override if lr_override is not None else t_cfg["learning_rate"])
    opt = torch.optim.Adam(model.parameters(), lr=lr_val)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_val * 0.02)
    gen = torch.Generator(device=device).manual_seed(seed)
    bs = int(bs_override if bs_override is not None else t_cfg["batch_size_functions"])

    def _val_loss_fn(pred_v: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return compute_burgers_wce_loss(
            pred_v, u0_val, nu_val_t, sig_val_t, x_val, t_val, index_set, triple, kx, kt, index_set.p,
            lambda_ic=t_cfg["lambda_ic"],
            parseval_loss=True,
            causal_eps=0.0,
            order0_weight=1.0,
            order1_weight=1.0,
            order2_weight=1.0,
            return_residual=True,
        )

    best_vals = {m: float("inf") for m in VAL_METRICS}
    best_vals_ema = {m: float("inf") for m in VAL_METRICS}
    best_epochs = {m: 0 for m in VAL_METRICS}
    best_sources = {m: "raw" for m in VAL_METRICS}
    best_states: Dict[str, Dict[str, torch.Tensor] | None] = {m: None for m in VAL_METRICS}
    last_raw_m = {m: float("nan") for m in VAL_METRICS}
    last_ema_m: Dict[str, float] | None = None
    ema = _init_ema(model) if ema_decay > 0.0 else None

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        shift = float(torch.rand(1, device=device, generator=gen))
        x_shifted = (x_col + shift) % 1.0
        t_col = _build_t_col(t_cfg["collocation_t"], n_early, early_win, device, gen)
        u0_s, u0_c = _sample_ic_pair(bs, x_sensors, x_shifted, gen)
        nu = torch.empty(bs, device=device).uniform_(*prob["viscosity_range"], generator=gen)
        sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
        th = _normalize_burgers_theta(nu, sig, prob)

        pred = model(
            u0_s, th, x_shifted, t_col, chaos_feats,
            return_derivs=True, noise_amp=sig, chaos_orders=index_set.orders,
        )
        losses = compute_burgers_wce_loss(
            pred, u0_c, nu, sig, x_shifted, t_col, index_set, triple, kx, kt, index_set.p,
            lambda_ic=t_cfg["lambda_ic"],
            parseval_loss=t_cfg.get("parseval_loss", True),
            causal_eps=t_cfg.get("causal_eps", 1.0),
            order0_weight=t_cfg.get("order0_weight", 10.0),
            order1_weight=t_cfg.get("order1_weight", 2.0),
            order2_weight=t_cfg.get("order2_weight", 0.5),
        )
        losses["total"].backward()
        model.clip_grad_norm_by_hierarchy(1.0)
        opt.step()
        if ema is not None:
            _update_ema(ema, model, ema_decay, ep)
        sched.step()

        if ep % val_every == 0 or ep == epochs:
            last_raw_m, last_ema_m = _eval_val_and_update_best_multi(
                model, ema, u0_val, th_val, sig_val_t, x_val, t_val, chaos_feats, index_set.orders,
                _val_loss_fn, best_vals, best_vals_ema, best_epochs, best_sources, best_states, ep,
                primary_metric=val_metric, verify_restore=verify_ema_restore,
            )
            ema_str = f" ema[{val_metric}]={last_ema_m[val_metric]:.5f}" if last_ema_m is not None else ""
            print(
                f"    [Burgers val s={seed}] ep={ep}/{epochs} "
                f"sig={last_raw_m['sigma_norm']:.4f} wgt={last_raw_m['weighted']:.4f} phys={last_raw_m['physical']:.5f}"
                f"{ema_str} (best[{val_metric}]={best_vals[val_metric]:.5f} [{best_sources[val_metric]}]@{best_epochs[val_metric]})",
                flush=True,
            )

        if ep % 1000 == 0 or ep == epochs:
            ema_str = f" ema[{val_metric}]={last_ema_m[val_metric]:.5f}" if last_ema_m is not None else ""
            msg = (
                f"  [Burgers v3 s={seed}] ep={ep}/{epochs} loss={losses['total'].item():.4f} "
                f"val[{val_metric}]={last_raw_m[val_metric]:.5f}{ema_str} "
                f"(best={best_vals[val_metric]:.5f} [{best_sources[val_metric]}]@{best_epochs[val_metric]}) ({time.perf_counter()-t0:.1f}s)"
            )
            if ep % 2000 == 0 or ep == epochs:
                model.eval()
                with torch.no_grad():
                    m_chk = model(
                        u0_test, ood_th_chk, x_sensors, t_eval, chaos_feats,
                        return_derivs=False, noise_amp=ood_sig_chk, chaos_orders=index_set.orders,
                    )["u"].squeeze(0)
                    mp_c, vp_c = compute_wce_statistics(m_chk)
                msg += (
                    f" | OOD E={relative_l2_error(mp_c, mc_ood_check['mean']):.4f} "
                    f"(T:{relative_l2_error(mp_c[:,-1], mc_ood_check['mean'][:,-1]):.4f}), "
                    f"V={relative_l2_error(vp_c, mc_ood_check['var']):.4f} "
                    f"(T:{relative_l2_error(vp_c[:,-1], mc_ood_check['var'][:,-1]):.4f})"
                )
            print(msg, flush=True)
    train_sec = time.perf_counter() - t0

    run_dir = out_dir / f"burgers_v3_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "checkpoint_last.pt")

    mc_specs = [(name, th_t, sig_t, mc) for name, _, _, th_t, sig_t, mc in mc_cache]
    last_regimes = _eval_against_mc_cache(
        model, u0_test, x_sensors, t_eval, chaos_feats, index_set, mc_specs, n_mc_ref, device
    )
    if ema is not None:
        model.load_state_dict(ema, strict=False)
        torch.save(model.state_dict(), run_dir / "checkpoint_ema.pt")

    for m in VAL_METRICS:
        if best_states[m] is not None:
            torch.save(best_states[m], run_dir / f"checkpoint_best_{m}.pt")

    best_state = best_states[val_metric]
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    torch.save(model.state_dict(), run_dir / "checkpoint.pt")

    best_regimes = _eval_against_mc_cache(
        model, u0_test, x_sensors, t_eval, chaos_feats, index_set, mc_specs, n_mc_ref, device
    )

    # Classical-WCE target diagnostic for best model (while triple is still alive)
    model.eval()
    for name, nu_v, sig_v, th_t, sig_t, mc in mc_cache:
        try:
            u_wce_T = solve_classical_wce_burgers(
                u0_test.squeeze(0), nu=nu_v, sigma=sig_v, index_set=index_set,
                triple_product=triple, kx=kx, kt=kt, dt=1e-3,
            )
            m_wce_T = u_wce_T[0]
            v_wce_T = (u_wce_T[1:] ** 2).sum(dim=0)
            with torch.no_grad():
                u_nn_T = model(
                    u0_test, th_t, x_sensors, torch.tensor([1.0], device=device), chaos_feats,
                    return_derivs=False, noise_amp=sig_t, chaos_orders=index_set.orders,
                )["u"].squeeze(0)[:, :, -1]
            m_nn_T = u_nn_T[0]
            v_nn_T = (u_nn_T[1:] ** 2).sum(dim=0)
            ord_dev = index_set.orders.to(device)
            best_regimes[name]["vs_classical_wce"] = {
                "mean_T": float(relative_l2_error(m_nn_T, m_wce_T)),
                "var_T": float(relative_l2_error(v_nn_T, v_wce_T)),
                "p0": float(relative_l2_error(u_nn_T[ord_dev == 0], u_wce_T[ord_dev == 0])),
                "p1": float(relative_l2_error(u_nn_T[ord_dev == 1], u_wce_T[ord_dev == 1])),
                "p2": float(relative_l2_error(u_nn_T[ord_dev == 2], u_wce_T[ord_dev == 2])),
            }
            best_regimes[name]["classical_wce_vs_mc"] = {
                "mean_T": float(relative_l2_error(m_wce_T, mc["mean"][:, -1])),
                "var_T": float(relative_l2_error(v_wce_T, mc["var"][:, -1])),
            }
        except Exception as exc:
            print(f"  [WARN] Classical WCE diagnostic failed on {name}: {exc}", flush=True)

    best_epoch = best_epochs[val_metric]
    best_source = best_sources[val_metric]
    best_val = best_vals[val_metric]
    run_res = {
        "seed": seed,
        "train_sec": train_sec,
        "ema_decay": ema_decay,
        "val_metric": val_metric,
        "best_epoch": best_epoch,
        "best_source": best_source,
        "best_val_residual": best_val,
        "best_val_ema_residual": best_vals_ema[val_metric] if ema is not None else None,
        "final_val_residual": last_raw_m[val_metric],
        "final_val_by_metric": last_raw_m,
        "best_val_by_metric": {
            m: {"val": best_vals[m], "epoch": best_epochs[m], "source": best_sources[m]}
            for m in VAL_METRICS
        },
        "regimes": best_regimes,
        "last_model_regimes": last_regimes,
    }
    (run_dir / "metrics.json").write_text(json.dumps(run_res, indent=2), encoding="utf-8")
    print(
        f"[Burgers v3 s={seed} DONE | best_ep={best_epoch}/{epochs} ({val_metric}:{best_source})] "
        + " | ".join(
            f"{k}: E={v['rel_l2_mean']:.4f} (T:{v['rel_l2_mean_T']:.4f}), "
            f"V={v['rel_l2_var']:.4f} (T:{v['rel_l2_var_T']:.4f}), W1={v['w1']:.4f}"
            for k, v in best_regimes.items()
        ),
        flush=True,
    )
    del model, opt, sched, triple, best_states, ema
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return run_res


def train_and_eval_advdiff_v3(
    cfg: Dict,
    seed: int,
    device: torch.device,
    out_dir: Path,
    epochs: int,
    bs_override: int | None = None,
    val_every_override: int | None = None,
    ema_decay_override: float | None = None,
    verify_ema_restore: bool = False,
    init_state: Dict | None = None,
    lr_override: float | None = None,
) -> Dict:
    set_seed(seed)
    prob, wce_cfg, t_cfg = cfg["problem"], cfg["wce"], cfg["training"]
    m_tot = wce_cfg["num_noise_modes_K"]
    index_set = MultiIndexSet(num_modes_k=m_tot, max_order_p=wce_cfg["chaos_order_P"])
    chaos_feats = index_set.features(device=device)

    x_sensors = torch.linspace(0.0, 1.0, cfg["model"]["branch_sensors"] + 1, device=device)[:-1]
    x_col = torch.linspace(0.0, 1.0, t_cfg["collocation_x"] + 1, device=device)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21, device=device)

    n_early = int(t_cfg.get("early_t_points", 4))
    early_win = float(t_cfg.get("early_t_window", 0.1))
    val_every = int(val_every_override if val_every_override is not None else t_cfg.get("val_every", 500))
    ema_decay = float(ema_decay_override if ema_decay_override is not None else t_cfg.get("ema_decay", 0.0))

    val_gen = torch.Generator(device="cpu").manual_seed(777)
    u0_val, _ = _sample_ic_pair(8, x_sensors.cpu(), x_sensors.cpu(), val_gen)
    v_val_t = torch.empty(8).uniform_(*prob["advection_range"], generator=val_gen)
    nu_val_t = torch.empty(8).uniform_(*prob["diffusion_range"], generator=val_gen)
    sig_val_t = torch.empty(8).uniform_(*prob["noise_amplitude_range"], generator=val_gen)
    u0_val = u0_val.to(device)
    v_val_t = v_val_t.to(device)
    nu_val_t = nu_val_t.to(device)
    sig_val_t = sig_val_t.to(device)
    th_val = _normalize_advdiff_theta(v_val_t, nu_val_t, sig_val_t, prob)
    x_val = x_sensors
    t_val = torch.linspace(0.0, 1.0, 101, device=device)

    gen_eval = torch.Generator(device="cpu").manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(1, x_sensors.cpu(), generator=gen_eval).to(device)
    eval_cfg = cfg.get("evaluation", {})
    n_mc_ref = int(eval_cfg.get("mc_samples_reference", 3000))
    dt_ref = float(eval_cfg.get("dt_reference", 0.001))
    regime_specs = []
    for name, v_v, nu_v, sig_v in [("Test0", 0.6, 0.05, 0.20), ("Test1", 0.9, 0.03, 0.28)]:
        th_t = _normalize_advdiff_theta(
            torch.tensor([v_v], device=device),
            torch.tensor([nu_v], device=device),
            torch.tensor([sig_v], device=device),
            prob,
        )
        sig_t = torch.tensor([sig_v], device=device)
        mc = solve_mc_advection_diffusion(
            u0_test.squeeze(0), t_eval, v=v_v, nu=nu_v, sigma=sig_v, num_samples=n_mc_ref, dt=dt_ref, seed=999
        )
        regime_specs.append((name, th_t, sig_t, mc))
    t0_th_chk, t0_sig_chk, mc_t0_chk = regime_specs[0][1], regime_specs[0][2], regime_specs[0][3]

    use_legacy_override = not bool(cfg["model"].get("decoupled_order1_net", False))
    model = build_v3_model(
        cfg, 3, chaos_feats.shape[-1], index_set.num_indices, device, advdiff_override=use_legacy_override
    )
    opt = torch.optim.Adam(model.parameters(), lr=t_cfg["learning_rate"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=t_cfg["learning_rate"] * 0.02)
    gen = torch.Generator(device=device).manual_seed(seed)
    bs = int(bs_override if bs_override is not None else t_cfg["batch_size_functions"])

    def _val_loss_fn(pred_v: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return compute_advection_diffusion_wce_loss(
            pred_v, u0_val, v_val_t, nu_val_t, sig_val_t, t_val, index_set, index_set.p,
            lambda_ic=t_cfg["lambda_ic"],
            parseval_loss=True,
            causal_eps=0.0,
            order0_weight=1.0,
            order1_weight=1.0,
            order2_weight=1.0,
        )

    best_val = float("inf")
    best_val_ema = float("inf")
    best_epoch = 0
    best_source = "raw"
    best_state = None
    last_val = float("nan")
    last_val_ema: float | None = None
    ema = _init_ema(model) if ema_decay > 0.0 else None

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        shift = float(torch.rand(1, device=device, generator=gen))
        x_shifted = (x_col + shift) % 1.0
        t_col = _build_t_col(t_cfg["collocation_t"], n_early, early_win, device, gen)
        u0_s, u0_c = _sample_ic_pair(bs, x_sensors, x_shifted, gen)
        v = torch.empty(bs, device=device).uniform_(*prob["advection_range"], generator=gen)
        nu = torch.empty(bs, device=device).uniform_(*prob["diffusion_range"], generator=gen)
        sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
        th = _normalize_advdiff_theta(v, nu, sig, prob)

        pred = model(
            u0_s, th, x_shifted, t_col, chaos_feats,
            return_derivs=True, noise_amp=sig, chaos_orders=index_set.orders,
        )
        losses = compute_advection_diffusion_wce_loss(
            pred, u0_c, v, nu, sig, t_col, index_set, index_set.p,
            lambda_ic=t_cfg["lambda_ic"],
            parseval_loss=bool(t_cfg.get("parseval_loss", True)),
            causal_eps=float(t_cfg.get("causal_eps", 1.0)),
            order0_weight=float(t_cfg.get("order0_weight", 5.0)),
            order1_weight=float(t_cfg.get("order1_weight", 2.0)),
            order2_weight=float(t_cfg.get("order2_weight", 0.5)),
        )
        losses["total"].backward()
        model.clip_grad_norm_by_hierarchy(1.0)
        opt.step()
        if ema is not None:
            _update_ema(ema, model, ema_decay, ep)
        sched.step()

        if ep % val_every == 0 or ep == epochs:
            last_val, last_val_ema, best_val, best_val_ema, best_epoch, best_source, best_state = (
                _eval_val_and_update_best(
                    model, ema, u0_val, th_val, sig_val_t, x_val, t_val, chaos_feats, index_set.orders,
                    _val_loss_fn, best_val, best_val_ema, best_epoch, best_source, best_state, ep,
                    verify_restore=verify_ema_restore,
                )
            )
            ema_str = f" val_ema={last_val_ema:.4f}" if last_val_ema is not None else ""
            print(
                f"    [AdvDiff val s={seed}] ep={ep}/{epochs} val_pde={last_val:.4f}{ema_str} "
                f"(best={best_val:.4f} [{best_source}]@{best_epoch})",
                flush=True,
            )

        if ep % 1000 == 0 or ep == epochs:
            ema_str = f" val_ema={last_val_ema:.4f}" if last_val_ema is not None else ""
            msg = (
                f"  [AdvDiff v3 s={seed}] ep={ep}/{epochs} loss={losses['total'].item():.4f} "
                f"val_pde={last_val:.4f}{ema_str} (best={best_val:.4f} [{best_source}]@{best_epoch}) ({time.perf_counter()-t0:.1f}s)"
            )
            if ep % 2000 == 0 or ep == epochs:
                model.eval()
                with torch.no_grad():
                    m_chk = model(
                        u0_test, t0_th_chk, x_sensors, t_eval, chaos_feats,
                        return_derivs=False, noise_amp=t0_sig_chk, chaos_orders=index_set.orders,
                    )["u"].squeeze(0)
                    mp_c, vp_c = compute_wce_statistics(m_chk)
                msg += (
                    f" | Test0 E={relative_l2_error(mp_c, mc_t0_chk['mean']):.4f} "
                    f"(T:{relative_l2_error(mp_c[:,-1], mc_t0_chk['mean'][:,-1]):.4f}), "
                    f"V={relative_l2_error(vp_c, mc_t0_chk['var']):.4f} "
                    f"(T:{relative_l2_error(vp_c[:,-1], mc_t0_chk['var'][:,-1]):.4f})"
                )
            print(msg, flush=True)
    train_sec = time.perf_counter() - t0

    run_dir = out_dir / f"advdiff_v3_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "checkpoint_last.pt")
    last_regimes = _eval_against_mc_cache(
        model, u0_test, x_sensors, t_eval, chaos_feats, index_set, regime_specs, 3000, device
    )
    if ema is not None:
        model.load_state_dict(ema, strict=False)
        torch.save(model.state_dict(), run_dir / "checkpoint_ema.pt")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    torch.save(model.state_dict(), run_dir / "checkpoint.pt")
    best_regimes = _eval_against_mc_cache(
        model, u0_test, x_sensors, t_eval, chaos_feats, index_set, regime_specs, 3000, device
    )

    run_res = {
        "seed": seed,
        "train_sec": train_sec,
        "ema_decay": ema_decay,
        "best_epoch": best_epoch,
        "best_source": best_source,
        "best_val_residual": best_val,
        "best_val_ema_residual": best_val_ema if ema is not None else None,
        "final_val_residual": last_val,
        "regimes": best_regimes,
        "last_model_regimes": last_regimes,
    }
    (run_dir / "metrics.json").write_text(json.dumps(run_res, indent=2), encoding="utf-8")
    print(
        f"[AdvDiff v3 s={seed} DONE | best_ep={best_epoch}/{epochs} ({best_source})] "
        + " | ".join(
            f"{k}: E={v['rel_l2_mean']:.4f} (T:{v['rel_l2_mean_T']:.4f}), "
            f"V={v['rel_l2_var']:.4f} (T:{v['rel_l2_var_T']:.4f}), W1={v['w1']:.4f}"
            for k, v in best_regimes.items()
        ),
        flush=True,
    )
    del model, opt, sched, best_state, ema
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return run_res


def train_and_eval_allen_cahn_v3(
    cfg: Dict,
    seed: int,
    device: torch.device,
    out_dir: Path,
    epochs: int,
    bs_override: int | None = None,
    val_every_override: int | None = None,
    ema_decay_override: float | None = None,
    verify_ema_restore: bool = False,
    init_state: Dict | None = None,
    lr_override: float | None = None,
    val_metric: str = "sigma_norm",
) -> Dict:
    if val_metric not in VAL_METRICS:
        raise ValueError(f"Unsupported val_metric={val_metric}; expected one of {VAL_METRICS}")
    set_seed(seed)
    prob, wce_cfg, t_cfg = cfg["problem"], cfg["wce"], cfg["training"]
    kx, kt = wce_cfg["num_spatial_modes_Kx"], wce_cfg["num_temporal_modes_Kt"]
    m_tot = kx * kt

    index_set = MultiIndexSet(num_modes_k=m_tot, max_order_p=wce_cfg["chaos_order_P"])
    triple = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)

    x_sensors = torch.linspace(0.0, 1.0, cfg["model"]["branch_sensors"] + 1, device=device)[:-1]
    x_col = torch.linspace(0.0, 1.0, t_cfg["collocation_x"] + 1, device=device)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21, device=device)

    n_early = int(t_cfg.get("early_t_points", 4))
    early_win = float(t_cfg.get("early_t_window", 0.1))
    val_every = int(val_every_override if val_every_override is not None else t_cfg.get("val_every", 500))
    ema_decay = float(ema_decay_override if ema_decay_override is not None else t_cfg.get("ema_decay", 0.0))

    val_gen = torch.Generator(device="cpu").manual_seed(777)
    u0_val, _ = _sample_ic_pair(8, x_sensors.cpu(), x_sensors.cpu(), val_gen)
    eps_val_t = torch.empty(8).uniform_(*prob["eps_range"], generator=val_gen).to(device)
    sig_val_t = torch.empty(8).uniform_(*prob["noise_amplitude_range"], generator=val_gen).to(device)
    u0_val = u0_val.to(device)
    th_val = normalize_ac_theta(eps_val_t, sig_val_t, prob)
    x_val = x_sensors
    t_val = torch.linspace(0.0, 1.0, 101, device=device)

    gen_eval = torch.Generator(device="cpu").manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(1, x_sensors.cpu(), generator=gen_eval).to(device)
    n_mc_ref = cfg["evaluation"]["mc_samples_reference"]
    dt_ref = cfg["evaluation"]["dt_reference"]
    regime_params = [("In-Dist", 0.08, 0.12), ("OOD", 0.06, 0.28)]
    mc_cache = []
    for name, eps_v, sig_v in regime_params:
        th_t = normalize_ac_theta(
            torch.tensor([eps_v], device=device), torch.tensor([sig_v], device=device), prob
        )
        sig_t = torch.tensor([sig_v], device=device)
        mc = solve_mc_allen_cahn_1d(
            u0_test.squeeze(0), t_eval, eps=eps_v, sigma=sig_v, num_modes_kx=kx,
            num_samples=n_mc_ref, dt=dt_ref, seed=999,
        )
        mc_cache.append((name, eps_v, sig_v, th_t, sig_t, mc))

    ood_th_chk, ood_sig_chk, mc_ood_check = mc_cache[1][3], mc_cache[1][4], mc_cache[1][5]

    model = build_v3_model(cfg, 2, chaos_feats.shape[-1], index_set.num_indices, device)
    if init_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in init_state.items()})
    lr_val = float(lr_override if lr_override is not None else t_cfg["learning_rate"])
    opt = torch.optim.Adam(model.parameters(), lr=lr_val)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_val * 0.02)
    gen = torch.Generator(device=device).manual_seed(seed)
    bs = int(bs_override if bs_override is not None else t_cfg["batch_size_functions"])

    def _val_loss_fn(pred_v: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return compute_allen_cahn_wce_loss(
            pred_v, u0_val, eps_val_t, sig_val_t, x_val, t_val, index_set, triple, kx, kt, index_set.p,
            lambda_ic=t_cfg["lambda_ic"],
            parseval_loss=True,
            causal_eps=0.0,
            order0_weight=1.0,
            order1_weight=1.0,
            order2_weight=1.0,
            return_residual=True,
        )

    best_vals = {m: float("inf") for m in VAL_METRICS}
    best_vals_ema = {m: float("inf") for m in VAL_METRICS}
    best_epochs = {m: 0 for m in VAL_METRICS}
    best_sources = {m: "raw" for m in VAL_METRICS}
    best_states: Dict[str, Dict[str, torch.Tensor] | None] = {m: None for m in VAL_METRICS}
    last_raw_m = {m: float("nan") for m in VAL_METRICS}
    last_ema_m: Dict[str, float] | None = None
    ema = _init_ema(model) if ema_decay > 0.0 else None

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        shift = float(torch.rand(1, device=device, generator=gen))
        x_shifted = (x_col + shift) % 1.0
        t_col = _build_t_col(t_cfg["collocation_t"], n_early, early_win, device, gen)
        u0_s, u0_c = _sample_ic_pair(bs, x_sensors, x_shifted, gen)
        eps = torch.empty(bs, device=device).uniform_(*prob["eps_range"], generator=gen)
        sig = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
        th = normalize_ac_theta(eps, sig, prob)

        pred = model(
            u0_s, th, x_shifted, t_col, chaos_feats,
            return_derivs=True, noise_amp=sig, chaos_orders=index_set.orders,
        )
        losses = compute_allen_cahn_wce_loss(
            pred, u0_c, eps, sig, x_shifted, t_col, index_set, triple, kx, kt, index_set.p,
            lambda_ic=t_cfg["lambda_ic"],
            parseval_loss=t_cfg.get("parseval_loss", True),
            causal_eps=t_cfg.get("causal_eps", 1.0),
            order0_weight=t_cfg.get("order0_weight", 10.0),
            order1_weight=t_cfg.get("order1_weight", 2.0),
            order2_weight=t_cfg.get("order2_weight", 0.5),
        )
        losses["total"].backward()
        model.clip_grad_norm_by_hierarchy(1.0)
        opt.step()
        if ema is not None:
            _update_ema(ema, model, ema_decay, ep)
        sched.step()

        if ep % val_every == 0 or ep == epochs:
            last_raw_m, last_ema_m = _eval_val_and_update_best_multi(
                model, ema, u0_val, th_val, sig_val_t, x_val, t_val, chaos_feats, index_set.orders,
                _val_loss_fn, best_vals, best_vals_ema, best_epochs, best_sources, best_states, ep,
                primary_metric=val_metric, verify_restore=verify_ema_restore,
            )
            ema_str = f" ema[{val_metric}]={last_ema_m[val_metric]:.5f}" if last_ema_m is not None else ""
            print(
                f"    [AllenCahn val s={seed}] ep={ep}/{epochs} "
                f"sig={last_raw_m['sigma_norm']:.4f} wgt={last_raw_m['weighted']:.4f} phys={last_raw_m['physical']:.5f}"
                f"{ema_str} (best[{val_metric}]={best_vals[val_metric]:.5f} [{best_sources[val_metric]}]@{best_epochs[val_metric]})",
                flush=True,
            )

        if ep % 1000 == 0 or ep == epochs:
            ema_str = f" ema[{val_metric}]={last_ema_m[val_metric]:.5f}" if last_ema_m is not None else ""
            msg = (
                f"  [AllenCahn v3 s={seed}] ep={ep}/{epochs} loss={losses['total'].item():.4f} "
                f"val[{val_metric}]={last_raw_m[val_metric]:.5f}{ema_str} "
                f"(best={best_vals[val_metric]:.5f} [{best_sources[val_metric]}]@{best_epochs[val_metric]}) ({time.perf_counter()-t0:.1f}s)"
            )
            if ep % 2000 == 0 or ep == epochs:
                model.eval()
                with torch.no_grad():
                    m_chk = model(
                        u0_test, ood_th_chk, x_sensors, t_eval, chaos_feats,
                        return_derivs=False, noise_amp=ood_sig_chk, chaos_orders=index_set.orders,
                    )["u"].squeeze(0)
                    mp_c, vp_c = compute_wce_statistics(m_chk)
                msg += (
                    f" | OOD E={relative_l2_error(mp_c, mc_ood_check['mean']):.4f} "
                    f"(T:{relative_l2_error(mp_c[:,-1], mc_ood_check['mean'][:,-1]):.4f}), "
                    f"V={relative_l2_error(vp_c, mc_ood_check['var']):.4f} "
                    f"(T:{relative_l2_error(vp_c[:,-1], mc_ood_check['var'][:,-1]):.4f})"
                )
            print(msg, flush=True)
    train_sec = time.perf_counter() - t0

    run_dir = out_dir / f"allen_cahn_v3_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "checkpoint_last.pt")

    mc_specs = [(name, th_t, sig_t, mc) for name, _, _, th_t, sig_t, mc in mc_cache]
    last_regimes = _eval_against_mc_cache(
        model, u0_test, x_sensors, t_eval, chaos_feats, index_set, mc_specs, n_mc_ref, device
    )
    if ema is not None:
        model.load_state_dict(ema, strict=False)
        torch.save(model.state_dict(), run_dir / "checkpoint_ema.pt")

    for m in VAL_METRICS:
        if best_states[m] is not None:
            torch.save(best_states[m], run_dir / f"checkpoint_best_{m}.pt")

    best_state = best_states[val_metric]
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    torch.save(model.state_dict(), run_dir / "checkpoint.pt")

    best_regimes = _eval_against_mc_cache(
        model, u0_test, x_sensors, t_eval, chaos_feats, index_set, mc_specs, n_mc_ref, device
    )

    best_epoch = best_epochs[val_metric]
    best_source = best_sources[val_metric]
    best_val = best_vals[val_metric]
    run_res = {
        "seed": seed,
        "train_sec": train_sec,
        "ema_decay": ema_decay,
        "val_metric": val_metric,
        "best_epoch": best_epoch,
        "best_source": best_source,
        "best_val_residual": best_val,
        "best_val_ema_residual": best_vals_ema[val_metric] if ema is not None else None,
        "final_val_residual": last_raw_m[val_metric],
        "final_val_by_metric": last_raw_m,
        "best_val_by_metric": {
            m: {"val": best_vals[m], "epoch": best_epochs[m], "source": best_sources[m]}
            for m in VAL_METRICS
        },
        "regimes": best_regimes,
        "last_model_regimes": last_regimes,
    }
    (run_dir / "metrics.json").write_text(json.dumps(run_res, indent=2), encoding="utf-8")
    print(
        f"[AllenCahn v3 s={seed} DONE | best_ep={best_epoch}/{epochs} ({val_metric}:{best_source})] "
        + " | ".join(
            f"{k}: E={v['rel_l2_mean']:.4f} (T:{v['rel_l2_mean_T']:.4f}), "
            f"V={v['rel_l2_var']:.4f} (T:{v['rel_l2_var_T']:.4f}), W1={v['w1']:.4f}"
            for k, v in best_regimes.items()
        ),
        flush=True,
    )
    del model, opt, sched, triple, best_states, ema
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return run_res


def _agg_runs(runs: List[Dict], regimes: Sequence[str]) -> Dict:
    return {
        reg: {m: _agg([r["regimes"][reg][m] for r in runs]) for m in EVAL_METRICS}
        for reg in regimes
    }


def merge_summary(out_dir: Path) -> Dict:
    """Aggregate completed burgers_v3, advdiff_v3, and allen_cahn_v3 metrics into summary_v3.json."""
    bur_runs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(out_dir.glob("burgers_v3_s*/metrics.json"))
    ]
    adv_runs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(out_dir.glob("advdiff_v3_s*/metrics.json"))
    ]
    ac_runs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(out_dir.glob("allen_cahn_v3_s*/metrics.json"))
    ]
    summary: Dict = {}
    if bur_runs:
        summary["burgers_seeds_done"] = [r["seed"] for r in bur_runs]
        summary["burgers_best_epochs"] = [r.get("best_epoch") for r in bur_runs]
        summary["burgers_v3_runs"] = bur_runs
        summary["burgers_v3_agg"] = _agg_runs(bur_runs, ("In-Dist", "OOD"))
    dev_paths = sorted(out_dir.glob("burgers_v3_s*/dev_metrics.json"))
    if dev_paths:
        dev_runs = [json.loads(p.read_text(encoding="utf-8")) for p in dev_paths]
        dev_agg: Dict = {}
        for reg in ("dev_in", "dev_edge"):
            dev_agg[reg] = {
                m: _agg([d[reg][m] for d in dev_runs])
                for m in ("mean_T", "var_T", "p0", "p1", "p2")
            }
        dev_agg["avg_dev_var_T"] = _agg(
            [0.5 * (d["dev_in"]["var_T"] + d["dev_edge"]["var_T"]) for d in dev_runs]
        )
        dev_agg["avg_dev_mean_T"] = _agg(
            [0.5 * (d["dev_in"]["mean_T"] + d["dev_edge"]["mean_T"]) for d in dev_runs]
        )
        summary["burgers_dev_agg"] = dev_agg
    dev_by_metric: Dict = {}
    for m in VAL_METRICS:
        mp_list = sorted(out_dir.glob(f"burgers_v3_s*/dev_metrics_{m}.json"))
        if mp_list:
            m_runs = [json.loads(p.read_text(encoding="utf-8")) for p in mp_list]
            m_agg: Dict = {}
            for reg in ("dev_in", "dev_edge"):
                m_agg[reg] = {
                    k: _agg([d[reg][k] for d in m_runs])
                    for k in ("mean_T", "var_T", "p0", "p1", "p2")
                }
            m_agg["avg_dev_var_T"] = _agg(
                [0.5 * (d["dev_in"]["var_T"] + d["dev_edge"]["var_T"]) for d in m_runs]
            )
            m_agg["avg_dev_mean_T"] = _agg(
                [0.5 * (d["dev_in"]["mean_T"] + d["dev_edge"]["mean_T"]) for d in m_runs]
            )
            dev_by_metric[m] = m_agg
    if dev_by_metric:
        summary["burgers_dev_agg_by_metric"] = dev_by_metric
    if adv_runs:
        summary["advdiff_seeds_done"] = [r["seed"] for r in adv_runs]
        summary["advdiff_best_epochs"] = [r.get("best_epoch") for r in adv_runs]
        summary["advdiff_v3_runs"] = adv_runs
        summary["advdiff_v3_agg"] = _agg_runs(adv_runs, ("Test0", "Test1"))
    if ac_runs:
        summary["allen_cahn_seeds_done"] = [r["seed"] for r in ac_runs]
        summary["allen_cahn_best_epochs"] = [r.get("best_epoch") for r in ac_runs]
        summary["allen_cahn_v3_runs"] = ac_runs
        summary["allen_cahn_v3_agg"] = _agg_runs(ac_runs, ("In-Dist", "OOD"))
    (out_dir / "summary_v3.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PI-WCE-DeepONet v3 GPU suite.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--burgers-epochs", type=int, default=8000)
    parser.add_argument("--advdiff-epochs", type=int, default=5000)
    parser.add_argument("--allen-epochs", type=int, default=6000)
    parser.add_argument("--burgers-seeds", type=int, nargs="*", default=[42, 43, 44])
    parser.add_argument("--advdiff-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--allen-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--burgers-ft-from", type=str, default=None)
    parser.add_argument("--burgers-ft-init", type=str, default="checkpoint.pt")
    parser.add_argument("--burgers-ft-variant", choices=["ctrl", "w1x5"], default="ctrl")
    parser.add_argument("--burgers-ft-epochs", type=int, default=2000)
    parser.add_argument("--burgers-ft-lr", type=float, default=2e-4)
    parser.add_argument("--skip-advdiff", action="store_true")
    parser.add_argument("--bs", type=int, default=None)
    parser.add_argument("--val-every", type=int, default=None)
    parser.add_argument("--val-metric", choices=list(VAL_METRICS), default="sigma_norm")
    parser.add_argument("--ema-decay", type=float, default=None)
    parser.add_argument(
        "--bench",
        choices=["advdiff", "burgers", "allen_cahn"],
        default=None,
        help="Optional single-benchmark selector (overrides --*-seeds and selects canonical output dir).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Random seeds to run when --bench is specified (default: 42 43 44).",
    )
    parser.add_argument("--verify-ema-restore", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    if args.bench is not None:
        bench_seeds = args.seeds if args.seeds is not None else [42, 43, 44]
        args.advdiff_seeds = bench_seeds if args.bench == "advdiff" else []
        args.burgers_seeds = bench_seeds if args.bench == "burgers" else []
        args.allen_seeds = bench_seeds if args.bench == "allen_cahn" else []
        default_out = (
            "results/kaggle_v4/allen_cahn"
            if args.bench == "allen_cahn"
            else "results/kaggle_v3_final"
        )
    else:
        default_out = "results/kaggle_v3"

    out_dir = Path(args.output_dir or default_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        merge_summary(out_dir)
        print(f"Merged v3 results to {out_dir / 'summary_v3.json'}")
        return

    device = resolve_device(args.device)
    cfg_bur = load_config("configs/burgers_v3.yaml")
    cfg_adv = load_config("configs/advdiff_v3.yaml")
    cfg_ac = load_config("configs/allen_cahn_v3.yaml")

    for s in args.burgers_seeds:
        if args.burgers_ft_from is not None:
            from experiments.sweep_v4_finetune_cpu import _compute_dev_diagnostics

            ft_ckpt = Path(args.burgers_ft_from) / f"burgers_v3_s{s}" / args.burgers_ft_init
            cfg_ft = json.loads(json.dumps(cfg_bur))
            sd = torch.load(ft_ckpt, map_location=device, weights_only=True)
            t_proj_key = "trunk_t_net.u_proj.weight"
            if t_proj_key in sd:
                t_in_dim = int(sd[t_proj_key].shape[1])
                expected_dim = 1 + 2 * int(cfg_ft["model"].get("num_fourier_t", 0))
                if t_in_dim != expected_dim and (t_in_dim - 1) % 2 == 0:
                    cfg_ft["model"]["num_fourier_t"] = (t_in_dim - 1) // 2
            if args.burgers_ft_variant == "w1x5":
                cfg_ft["training"]["order1_weight"] = 10.0
            train_and_eval_burgers_v3(
                cfg_ft,
                s,
                device,
                out_dir,
                args.burgers_ft_epochs,
                bs_override=args.bs,
                val_every_override=args.val_every,
                ema_decay_override=args.ema_decay,
                verify_ema_restore=args.verify_ema_restore,
                init_state=sd,
                lr_override=args.burgers_ft_lr,
                val_metric=args.val_metric,
            )
            run_dir_s = out_dir / f"burgers_v3_s{s}"
            dev_res_by_m: Dict[str, Dict] = {}
            for m in VAL_METRICS:
                ckpt_m = run_dir_s / f"checkpoint_best_{m}.pt"
                if ckpt_m.exists():
                    d_m = _compute_dev_diagnostics(ckpt_m, cfg_ft, device)
                    (run_dir_s / f"dev_metrics_{m}.json").write_text(
                        json.dumps(d_m, indent=2), encoding="utf-8"
                    )
                    dev_res_by_m[m] = d_m
            dev_res = dev_res_by_m.get(args.val_metric)
            if dev_res is None:
                dev_res = _compute_dev_diagnostics(run_dir_s / "checkpoint.pt", cfg_ft, device)
            (run_dir_s / "dev_metrics.json").write_text(
                json.dumps(dev_res, indent=2), encoding="utf-8"
            )
            print(
                f"  [Burgers FT {args.burgers_ft_variant} s={s} | {args.val_metric}] "
                f"dev_in_V={dev_res['dev_in']['var_T']:.4f}, dev_edge_V={dev_res['dev_edge']['var_T']:.4f}",
                flush=True,
            )
        else:
            train_and_eval_burgers_v3(
                cfg_bur,
                s,
                device,
                out_dir,
                args.burgers_epochs,
                bs_override=args.bs,
                val_every_override=args.val_every,
                ema_decay_override=args.ema_decay,
                verify_ema_restore=args.verify_ema_restore,
                val_metric=args.val_metric,
            )
        merge_summary(out_dir)

    adv_seeds = [] if (args.skip_advdiff and not args.advdiff_seeds) else args.advdiff_seeds
    for s in adv_seeds:
        train_and_eval_advdiff_v3(
            cfg_adv,
            s,
            device,
            out_dir,
            args.advdiff_epochs,
            bs_override=args.bs,
            val_every_override=args.val_every,
            ema_decay_override=args.ema_decay,
            verify_ema_restore=args.verify_ema_restore,
        )
        merge_summary(out_dir)

    for s in args.allen_seeds:
        train_and_eval_allen_cahn_v3(
            cfg_ac,
            s,
            device,
            out_dir,
            args.allen_epochs,
            bs_override=args.bs,
            val_every_override=args.val_every,
            ema_decay_override=args.ema_decay,
            verify_ema_restore=args.verify_ema_restore,
            val_metric=args.val_metric,
        )
        merge_summary(out_dir)

    print(f"\nSaved v3 suite results to {out_dir / 'summary_v3.json'}")


if __name__ == "__main__":
    main()
