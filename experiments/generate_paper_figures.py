"""Generate JCP best-paper vector PDF figures (Figs. 2-6) at exact 1-column JCP scale.

Design principles modeled on Journal of Computational Physics & Nature Machine Intelligence:
- Native 6.50-6.80 in canvas width (0.90-0.96x on 6.50 in textwidth -> >=5.6 pt crisp text).
- Compact 2x2, 1x3, 1x4, and 1x2 layouts aligned with paper/figures proportions.
- Times New Roman pure-black (#000000) typography, frameless external legends,
  and 4-sided scientific inward-tick frames on PDE/scaling plots.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import torch

torch.set_num_threads(6)

from experiments.benchmark_classical_wce_breakeven import solve_classical_wce_burgers
from experiments.run_kaggle_v3_suite import build_v3_model
from src.models import PIWCEDeepONet
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_exact_wce_advection_diffusion,
    solve_mc_advection_diffusion,
    solve_mc_allen_cahn_1d,
    solve_mc_burgers_1d,
)
from src.training import compute_spatial_covariance, reconstruct_wce_samples
from src.utils import load_config, set_seed
from src.wce import MultiIndexSet, WickTripleProduct, eval_spacetime_basis

# Times New Roman + pure black (#000000) + native 1-col JCP scale + frameless legends
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 7.6,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.titlecolor": "#000000",
        "axes.edgecolor": "#000000",
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.4,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.72,
        "ytick.major.width": 0.72,
        "legend.fontsize": 6.6,
        "legend.frameon": False,
        "legend.labelspacing": 0.22,
        "legend.columnspacing": 0.75,
        "legend.handletextpad": 0.35,
        "axes.linewidth": 0.75,
        "grid.color": "#CBD5E1",
        "grid.alpha": 0.45,
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
    }
)

C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#D55E00"
C_PURPLE = "#CC79A7"
C_BLACK = "#000000"
C_GRAY = "#64748B"


def style_ax(
    ax: plt.Axes,
    boxed: bool = True,
    grid_axis: str | None = "both",
    keep_right: bool = False,
) -> None:
    """Apply JCP 4-sided inward-tick frame or clean Tufte despined axes."""
    if boxed:
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color("#000000")
            ax.spines[sp].set_linewidth(0.90)
        ax.tick_params(
            axis="both", which="both", direction="in",
            top=True, right=(not keep_right), colors="#000000",
        )
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(keep_right)
        for sp in ("left", "bottom", "right"):
            if ax.spines[sp].get_visible():
                ax.spines[sp].set_color("#000000")
                ax.spines[sp].set_linewidth(0.90)
        ax.tick_params(axis="both", which="both", direction="out", top=False, right=keep_right, colors="#000000")

    if grid_axis is not None:
        ax.grid(True, axis=grid_axis, zorder=0)
    else:
        ax.grid(False)


def _assert_no_text_overlap(fig: plt.Figure, name: str) -> None:
    """Verify zero pairwise interior bounding-box overlaps across visible in-frame text."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    xt_map: dict[mpl.text.Text, tuple[plt.Axes, bool]] = {}
    yt_map: dict[mpl.text.Text, tuple[plt.Axes, bool]] = {}
    for ax in fig.axes:
        for tick in ax.xaxis.get_major_ticks() + ax.xaxis.get_minor_ticks():
            xt_map[tick.label1] = (ax, bool(getattr(tick, "label1On", True)))
            xt_map[tick.label2] = (ax, bool(getattr(tick, "label2On", False)))
        for tick in ax.yaxis.get_major_ticks() + ax.yaxis.get_minor_ticks():
            yt_map[tick.label1] = (ax, bool(getattr(tick, "label1On", True)))
            yt_map[tick.label2] = (ax, bool(getattr(tick, "label2On", False)))
    boxes: list[tuple[str, float, float, float, float]] = []
    for t in fig.findobj(mpl.text.Text):
        txt = t.get_text().strip()
        if not txt or not t.get_visible():
            continue
        if t in xt_map:
            ax, active = xt_map[t]
            vx0, vx1 = ax.get_xlim()
            px = float(t.get_position()[0])
            if not active or not (min(vx0, vx1) - 1e-6 <= px <= max(vx0, vx1) + 1e-6):
                continue
        if t in yt_map:
            ax, active = yt_map[t]
            vy0, vy1 = ax.get_ylim()
            py = float(t.get_position()[1])
            if not active or not (min(vy0, vy1) - 1e-6 <= py <= max(vy0, vy1) + 1e-6):
                continue
        # Measure text glyph box only (exclude annotation arrow shafts)
        bb = mpl.text.Text.get_window_extent(t, renderer)
        if bb.width <= 1.0 or bb.height <= 1.0:
            continue
        x0, y0, x1, y1 = bb.x0 + 2.0, bb.y0 + 2.0, bb.x1 - 2.0, bb.y1 - 2.0
        if x1 <= x0 or y1 <= y0:
            continue
        boxes.append((txt, x0, y0, x1, y1))

    for i in range(len(boxes)):
        t1, x0, y0, x1, y1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, ox0, oy0, ox1, oy1 = boxes[j]
            if x0 < ox1 and ox0 < x1 and y0 < oy1 and oy0 < y1:
                raise RuntimeError(f"Text overlap detected in {name}: {t1!r} vs {t2!r}")
    print(f"[layout_check] {name}: {len(boxes)} visible text boxes, 0 overlaps")


def gaussian_kde_1d(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Silverman-bandwidth 1D Gaussian KDE evaluated on grid (pure NumPy)."""
    s = np.asarray(samples, dtype=np.float64)
    n = max(1, s.size)
    std = max(float(np.std(s, ddof=1)), 1e-4)
    iqr = float(np.percentile(s, 75) - np.percentile(s, 25))
    scale = min(std, iqr / 1.34) if iqr > 1e-6 else std
    bw = max(0.9 * scale * (n ** (-0.2)), 1e-3)
    diff = (grid[:, None] - s[None, :]) / bw
    return np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * math.sqrt(2.0 * math.pi))


def _load_ckpt_model(ckpt_path: Path, param_dim: int, periodic_x: bool = True) -> tuple[PIWCEDeepONet, int]:
    """Load PIWCEDeepONet checkpoint inferring v1/v2 hidden/rank/Fourier/decoupled dimensions."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    chaos_in_dim = state["chaos_head.0.weight"].shape[1]
    m_modes = chaos_in_dim - 2
    latent_r = state["branch_net.6.weight"].shape[0]
    h_dim = state["branch_net.0.weight"].shape[0]
    c_dim = state["chaos_head.0.weight"].shape[0]
    has_mode_embed = "mode_embed" in state
    max_modes = state["mode_embed"].shape[0] if has_mode_embed else 512
    num_fourier_x = state["trunk_x_net.0.weight"].shape[1] // 2 if periodic_x else 0
    t_in = state["trunk_t_net.0.weight"].shape[1]
    num_fourier_t = max(0, (t_in - 1) // 2)
    decoupled_mean_net = "mean_branch_net.0.weight" in state
    mean_latent_dim_r = state["mean_branch_net.6.weight"].shape[0] if decoupled_mean_net else None

    model = PIWCEDeepONet(
        branch_sensors=64,
        param_dim=param_dim,
        chaos_feat_dim=chaos_in_dim,
        branch_hidden_dims=[h_dim, h_dim, h_dim],
        trunk_hidden_dims=[h_dim, h_dim, h_dim],
        chaos_embed_dims=[c_dim, c_dim],
        latent_dim_r=latent_r,
        periodic_x=periodic_x,
        num_fourier_x=num_fourier_x,
        num_fourier_t=num_fourier_t,
        hard_ic_higher_modes=True,
        hard_ic_mode0=True,
        use_orthogonal_mode_embed=has_mode_embed,
        max_wce_modes=max_modes,
        decoupled_mean_net=decoupled_mean_net,
        mean_latent_dim_r=mean_latent_dim_r,
    )
    model.load_state_dict(state)
    model.eval()
    return model, m_modes


def _load_v3_model(benchmark: str) -> tuple[PIWCEDeepONet, dict, MultiIndexSet]:
    """Load verified PI-WCE-DeepONet v3 seed-42 checkpoint and config."""
    device = torch.device("cpu")
    if benchmark == "advdiff":
        cfg = load_config("configs/default.yaml")
        idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
        ckpt_path = Path("results/kaggle_v3_final/advdiff_v3_s42/checkpoint.pt")
        feats = idx_set.features()
        model = build_v3_model(
            cfg,
            param_dim=3,
            chaos_feat_dim=feats.shape[1],
            num_modes=idx_set.num_indices,
            device=device,
            advdiff_override=True,
        )
    elif benchmark == "burgers":
        cfg = load_config("configs/burgers_v3.yaml")
        m_total = cfg["wce"]["num_spatial_modes_Kx"] * cfg["wce"]["num_temporal_modes_Kt"]
        idx_set = MultiIndexSet(num_modes_k=m_total, max_order_p=cfg["wce"]["chaos_order_P"])
        ckpt_path = Path("results/kaggle_v3_final/burgers_v3_s42/checkpoint_last.pt")
        feats = idx_set.features()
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
            chaos_feat_dim=feats.shape[1],
            num_modes=idx_set.num_indices,
            device=device,
            advdiff_override=False,
        )
        model.load_state_dict(sd)
        model.eval()
        return model, cfg, idx_set
    elif benchmark == "allen_cahn":
        cfg = load_config("configs/allen_cahn_v3.yaml")
        m_total = cfg["wce"]["num_spatial_modes_Kx"] * cfg["wce"]["num_temporal_modes_Kt"]
        idx_set = MultiIndexSet(num_modes_k=m_total, max_order_p=cfg["wce"]["chaos_order_P"])
        ckpt_path = Path("results/kaggle_v4/allen_cahn/allen_cahn_v3_s42/checkpoint.pt")
        feats = idx_set.features()
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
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
        return model, cfg, idx_set
    else:
        raise ValueError(f"Unsupported benchmark for v3 loader: {benchmark}")

    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    return model, cfg, idx_set


def make_fig2_benchmark1(fig_dir: Path) -> None:
    """Fig. 2: Balanced 2x2 exact modal verification on 1D Stochastic Advection-Diffusion."""
    model, cfg, idx_set = _load_v3_model("advdiff")
    set_seed(cfg["seed"])
    chaos_feats = idx_set.features()

    x_eval = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    gen = torch.Generator().manual_seed(15)
    u0_eval = sample_periodic_initial_conditions(1, x_eval, generator=gen).squeeze(0)

    v, nu, sigma = 0.6, 0.05, 0.20
    prob = cfg["problem"]
    theta_norm = torch.tensor(
        [
            [
                2.0 * (v - prob["advection_range"][0]) / (prob["advection_range"][1] - prob["advection_range"][0]) - 1.0,
                2.0 * (nu - prob["diffusion_range"][0]) / (prob["diffusion_range"][1] - prob["diffusion_range"][0]) - 1.0,
                2.0 * (sigma - prob["noise_amplitude_range"][0]) / (prob["noise_amplitude_range"][1] - prob["noise_amplitude_range"][0]) - 1.0,
            ]
        ]
    )

    with torch.no_grad():
        u_pred = model(
            u0_sensors=u0_eval.unsqueeze(0),
            theta_norm=theta_norm,
            x_grid=x_eval,
            t_grid=t_eval,
            chaos_feats=chaos_feats,
            return_derivs=False,
            noise_amp=torch.tensor([sigma]),
            chaos_orders=idx_set.orders,
        )["u"].squeeze(0)

    u_exact = solve_exact_wce_advection_diffusion(
        u0_eval.unsqueeze(0), t_eval, torch.tensor([v]), torch.tensor([nu]), torch.tensor([sigma]), idx_set
    ).squeeze(0)
    mc_ref = solve_mc_advection_diffusion(u0_eval, t_eval, v, nu, sigma, num_samples=10000, dt=0.001, seed=42)

    mean_p, var_p = compute_wce_statistics(u_pred)
    mean_e, var_e = compute_wce_statistics(u_exact)
    rel_mean = float(torch.linalg.norm(mean_p - mean_e) / torch.linalg.norm(mean_e))
    rel_var = float(torch.linalg.norm(var_p - var_e) / torch.linalg.norm(var_e))

    cov_p = compute_spatial_covariance(u_pred)[-1]
    cov_e = compute_spatial_covariance(u_exact)[-1]

    x_np = x_eval.numpy()
    fig = plt.figure(figsize=(6.80, 4.35))
    gs = GridSpec(2, 2, figure=fig, hspace=0.52, wspace=0.28, top=0.87, bottom=0.12, left=0.095, right=0.985)
    axes = np.array([[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
                     [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]])

    # (a) Terminal Mean & +/- 1,2 sigma Envelope
    ax = axes[0, 0]
    mc_m = mc_ref["mean"][:, -1].numpy()
    mc_s = np.sqrt(np.maximum(mc_ref["var"][:, -1].numpy(), 0.0))
    pr_m = mean_p[:, -1].numpy()
    pr_s = np.sqrt(np.maximum(var_p[:, -1].numpy(), 0.0))
    ex_m = mean_e[:, -1].numpy()

    ax.fill_between(x_np, mc_m - 2 * mc_s, mc_m + 2 * mc_s, color=C_GRAY, alpha=0.14, label=r"MC $\pm 2\,\mathrm{SD}$ ($10^4$)")
    ax.fill_between(x_np, mc_m - mc_s, mc_m + mc_s, color=C_GRAY, alpha=0.26, label=r"MC $\pm 1\,\mathrm{SD}$")
    ax.plot(x_np, ex_m, color=C_BLACK, lw=1.45, label="Exact WCE Mean")
    ax.plot(
        x_np, pr_m, color=C_ORANGE, ls="--", lw=1.45, marker="o", ms=2.6,
        markevery=6, markerfacecolor="white", markeredgewidth=0.80, label="Three-tier PI-WCE",
    )
    ax.plot(x_np, pr_m + 2 * pr_s, color=C_ORANGE, ls=":", lw=1.05)
    ax.plot(x_np, pr_m - 2 * pr_s, color=C_ORANGE, ls=":", lw=1.05, label=r"Pred. $\pm 2\,\mathrm{SD}$")
    ax.set_title(f"(a) Terminal State ($t=1$; Grid Mean {100*rel_mean:.2f}%, Var {100*rel_var:.2f}%)", pad=28)
    ax.set_xlabel(r"Spatial coordinate $x$")
    ax.set_ylabel(r"$u(x, T)$")
    style_ax(ax, boxed=True)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False,
        fontsize=6.4, columnspacing=0.60, handletextpad=0.28, labelspacing=0.18,
    )

    # (b) Individual Wick-Hermite Modes at t = 0.75
    t_idx = 15
    ax = axes[0, 1]
    u10_e, u10_p = u_exact[1, :, t_idx].numpy(), u_pred[1, :, t_idx].numpy()
    u01_e, u01_p = u_exact[2, :, t_idx].numpy(), u_pred[2, :, t_idx].numpy()
    u20_e, u20_p = 5.0 * u_exact[5, :, t_idx].numpy(), 5.0 * u_pred[5, :, t_idx].numpy()

    ax.plot(x_np, u10_e, color=C_BLUE, lw=1.35, label=r"Exact $u_{(1,0,0,0)}$")
    ax.plot(x_np, u10_p, color=C_BLUE, ls="--", lw=1.25, marker="o", ms=2.5, markevery=6, markerfacecolor="white", markeredgewidth=0.75, label=r"Pred. $u_{(1,0,0,0)}$")
    ax.plot(x_np, u01_e, color=C_TEAL, lw=1.35, label=r"Exact $u_{(0,1,0,0)}$")
    ax.plot(x_np, u01_p, color=C_TEAL, ls="--", lw=1.25, marker="s", ms=2.4, markevery=6, markerfacecolor="white", markeredgewidth=0.75, label=r"Pred. $u_{(0,1,0,0)}$")
    ax.plot(x_np, u20_e, color=C_PURPLE, lw=1.35, label=r"$5\times$ Exact $u_{(2,0,0,0)}$")
    ax.plot(x_np, u20_p, color=C_PURPLE, ls=":", lw=1.45, marker="^", ms=2.6, markevery=6, markerfacecolor="white", markeredgewidth=0.75, label=r"$5\times$ Pred. $u_{(2,0,0,0)}$")
    ax.set_title("(b) Individual Wick\u2013Hermite Modes ($t=0.75$)", pad=28)
    ax.set_xlabel(r"Spatial coordinate $x$")
    ax.set_ylabel(r"Modal amplitude $u_{\boldsymbol{\alpha}}(x, t)$")
    style_ax(ax, boxed=True)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False,
        fontsize=6.4, columnspacing=0.55, handletextpad=0.25, labelspacing=0.18,
    )

    # (c) Terminal Variance Var[u(x, T)]
    ax = axes[1, 0]
    ve, vp = var_e[:, -1].numpy(), var_p[:, -1].numpy()
    ax.plot(x_np, ve, color=C_BLACK, lw=1.45, label=r"Exact $\mathrm{Var}[u(x, T)]$")
    ax.plot(x_np, vp, color=C_ORANGE, ls="--", lw=1.45, marker="o", ms=2.6, markevery=6, markerfacecolor="white", markeredgewidth=0.80, label=r"Pred. $\mathrm{Var}[u(x, T)]$")
    ax.fill_between(x_np, ve, vp, color=C_ORANGE, alpha=0.10)
    ax.set_title(r"(c) Terminal Variance Profile ($t=1$)", pad=5)
    ax.set_xlabel(r"Spatial coordinate $x$")
    ax.set_ylabel(r"$\mathrm{Var}[u(x, T)]$")
    style_ax(ax, boxed=True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False, fontsize=6.5)

    # (d) Two-Point Spatial Covariance Cov(x, x'=0.5)
    ax = axes[1, 1]
    mid_idx = 32
    ce, cp = cov_e[:, mid_idx].numpy(), cov_p[:, mid_idx].numpy()
    ax.plot(x_np, ce, color=C_BLACK, lw=1.45, label=r"Exact $\mathrm{Cov}(x, x'\!=\!0.5)$")
    ax.plot(x_np, cp, color=C_BLUE, ls="--", lw=1.45, marker="s", ms=2.5, markevery=6, markerfacecolor="white", markeredgewidth=0.80, label=r"Pred. $\mathrm{Cov}(x, x'\!=\!0.5)$")
    ax.fill_between(x_np, ce, cp, color=C_BLUE, alpha=0.10)
    ax.set_title(r"(d) Two-Point Spatial Covariance ($t=1$)", pad=5)
    ax.set_xlabel(r"Spatial coordinate $x$")
    ax.set_ylabel(r"$\mathrm{Cov}(x, x'\!=\!0.5)$")
    style_ax(ax, boxed=True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False, fontsize=6.5)
    _assert_no_text_overlap(fig, "fig2_benchmark1_modal")
    fig.savefig(fig_dir / "fig2_benchmark1_modal.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(fig_dir / "fig2_benchmark1_modal.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig3_burgers(fig_dir: Path) -> None:
    """Fig. 3: Balanced 2-over-1 GridSpec Burgers OOD physical profiles + multi-seed scatter."""
    summary = json.loads(Path("results/q1/q1_summary.json").read_text(encoding="utf-8"))
    summary_v2 = json.loads(Path("results/kaggle_v2/summary_v2.json").read_text(encoding="utf-8"))
    summary_v3 = json.loads(Path("results/kaggle_v3_final/summary_v3_phys.json").read_text(encoding="utf-8"))
    model, cfg, idx_set = _load_v3_model("burgers")
    prob = cfg["problem"]
    m_modes = idx_set.num_noise_modes_k if hasattr(idx_set, "num_noise_modes_k") else 15
    chaos_feats = idx_set.features()
    x_eval = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    gen = torch.Generator().manual_seed(10)
    u0_eval = sample_periodic_initial_conditions(1, x_eval, num_harmonics=2, generator=gen).squeeze(0)

    nu, sigma = 0.03, 0.30
    theta_t = torch.tensor(
        [
            [
                2.0 * (nu - prob["viscosity_range"][0]) / (prob["viscosity_range"][1] - prob["viscosity_range"][0]) - 1.0,
                2.0 * (sigma - prob["noise_amplitude_range"][0]) / (prob["noise_amplitude_range"][1] - prob["noise_amplitude_range"][0]) - 1.0,
            ]
        ]
    )
    with torch.no_grad():
        u_modes = model(
            u0_sensors=u0_eval.unsqueeze(0),
            theta_norm=theta_t,
            x_grid=x_eval,
            t_grid=t_eval,
            chaos_feats=chaos_feats,
            return_derivs=False,
            noise_amp=torch.tensor([sigma]),
            chaos_orders=idx_set.orders,
        )["u"].squeeze(0)

    mean_p, var_p = compute_wce_statistics(u_modes)
    mc_ref = solve_mc_burgers_1d(
        u0=u0_eval,
        t_eval=t_eval,
        nu=nu,
        sigma=sigma,
        num_modes_kx=3,
        noise_type="multiplicative",
        num_samples=3000,
        dt=0.001,
        seed=3010,
    )
    rel_m = float(torch.linalg.norm(mean_p - mc_ref["mean"]) / torch.linalg.norm(mc_ref["mean"]))
    print(f"[Fig 3 Burgers v3 s42] Full-grid RelL2(Mean) = {100*rel_m:.2f}%")

    triple_product = WickTripleProduct(idx_set)
    u_wce_T = solve_classical_wce_burgers(u0_eval, nu, sigma, idx_set, triple_product, 3, 5, dt=1e-3, t_max=1.0)
    wce_m3, wce_v3 = compute_wce_statistics(u_wce_T.unsqueeze(-1))
    wce_m = wce_m3.squeeze(-1).numpy()
    wce_v = wce_v3.squeeze(-1).numpy()

    x_np = x_eval.numpy()
    fig = plt.figure(figsize=(6.80, 2.85))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.0, 1.24], wspace=0.33, top=0.75, bottom=0.18, left=0.072, right=0.988)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel (a): OOD Terminal Burgers Shock Envelope (frameless legend above)
    mc_m = mc_ref["mean"][:, -1].numpy()
    mc_s = np.sqrt(np.maximum(mc_ref["var"][:, -1].numpy(), 0.0))
    pr_m = mean_p[:, -1].numpy()
    pr_s = np.sqrt(np.maximum(var_p[:, -1].numpy(), 0.0))

    ax_a.fill_between(x_np, mc_m - 2 * mc_s, mc_m + 2 * mc_s, color=C_GRAY, alpha=0.14, label=r"MC $\pm 2\,\mathrm{SD}$")
    ax_a.fill_between(x_np, mc_m - mc_s, mc_m + mc_s, color=C_GRAY, alpha=0.26, label=r"MC $\pm 1\,\mathrm{SD}$")
    ax_a.plot(x_np, mc_m, color=C_BLACK, lw=1.40, label=r"MC Mean")
    ax_a.plot(x_np, wce_m, color="#64748B", ls=(0, (5, 2)), lw=1.25, label="Class. WCE", zorder=4)
    ax_a.plot(
        x_np, pr_m, color=C_BLUE, ls="--", lw=1.40, marker="o", ms=2.5,
        markevery=6, markerfacecolor="white", markeredgewidth=0.75, label="Three-tier PI-WCE", zorder=5,
    )
    ax_a.plot(x_np, pr_m + 2 * pr_s, color=C_BLUE, ls=":", lw=1.00)
    ax_a.plot(x_np, pr_m - 2 * pr_s, color=C_BLUE, ls=":", lw=1.00, label=r"Pred. $\pm 2\,\mathrm{SD}$")
    ax_a.set_title(f"(a) OOD Shock ($\\sigma=0.30$; {100*rel_m:.1f}%)", pad=36)
    ax_a.set_xlabel(r"Spatial coordinate $x$")
    ax_a.set_ylabel(r"$u(x, T)$")
    style_ax(ax_a, boxed=True)
    ax_a.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
        fontsize=6.4, columnspacing=0.55, handlelength=1.20, handletextpad=0.25, labelspacing=0.16,
    )

    # Panel (b): OOD Spatial Variance Profile (frameless legend above)
    mc_v = mc_ref["var"][:, -1].numpy()
    pr_v = var_p[:, -1].numpy()
    ax_b.plot(x_np, mc_v, color=C_BLACK, lw=1.40, label=r"MC ($3{,}000$)")
    ax_b.plot(x_np, wce_v, color="#64748B", ls=(0, (5, 2)), lw=1.25, label="Class. WCE", zorder=4)
    ax_b.plot(
        x_np, pr_v, color=C_BLUE, ls="--", lw=1.40, marker="o", ms=2.5,
        markevery=6, markerfacecolor="white", markeredgewidth=0.75, label="Three-tier PI-WCE", zorder=5,
    )
    ax_b.fill_between(x_np, mc_v, pr_v, color=C_BLUE, alpha=0.10)
    v_lo, v_hi = min(mc_v.min(), pr_v.min(), wce_v.min()), max(mc_v.max(), pr_v.max(), wce_v.max())
    ax_b.set_ylim(max(0.0, v_lo - 0.12 * (v_hi - v_lo)), v_hi + 0.14 * (v_hi - v_lo))
    ax_b.set_title(r"(b) OOD Variance ($\sigma=0.30$)", pad=36)
    ax_b.set_xlabel(r"Spatial coordinate $x$")
    ax_b.set_ylabel(r"$\mathrm{Var}[u(x, T)]$")
    style_ax(ax_b, boxed=True)
    ax_b.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
        fontsize=6.4, columnspacing=0.55, handlelength=1.25, handletextpad=0.25, labelspacing=0.16,
    )

    # Panel (c): Multi-Seed OOD Error Strip Plot
    b_ood = summary["burgers"][1]
    bm_ood = summary["burgers_meanpool"][1]
    v2_ood = summary_v2["burgers_v2_agg"]["OOD"]
    v3_ood = summary_v3["burgers_v3_agg"]["OOD"]
    kl_ood = summary_v2["kl_burgers_agg"]["OOD"]

    mkeys = ["rel_l2_mean", "rel_l2_var", "wasserstein_1"]
    m_labels = [r"Mean", r"Variance", r"$W_1(T)$"]
    xm = np.arange(len(mkeys), dtype=float)
    offsets = np.linspace(-0.26, 0.26, 5)

    methods_meta = [
        ("Three-tier PI-WCE (Ours)", lambda k: v3_ood["w1" if k == "wasserstein_1" else k], C_ORANGE, "o", True),
        ("Two-tier PI-WCE", lambda k: v2_ood["w1" if k == "wasserstein_1" else k], C_BLUE, "v", True),
        ("Mean-Pool", lambda k: bm_ood["pi_wce_deeponet"][k], C_TEAL, "^", True),
        ("WCE-NO", lambda k: b_ood["wceno_baseline"][k], C_PURPLE, "s", True),
        ("KL-PI-DON", lambda k: kl_ood["w1" if k == "wasserstein_1" else k], C_GRAY, "D", True),
    ]

    for j, (mlabel, getter, col, mk, has_seeds) in enumerate(methods_meta):
        x_pos = xm + offsets[j]
        means = [getter(k)["mean"] for k in mkeys]
        stds = [getter(k)["std"] for k in mkeys]
        if has_seeds:
            for xi, k in zip(x_pos, mkeys):
                pts = getter(k)["seeds"]
                ax_c.scatter(
                    np.full(len(pts), xi) + np.array([-0.012, 0.0, 0.012]),
                    pts, s=11, facecolors="none", edgecolors=col, linewidths=0.75, alpha=0.88, zorder=3,
                )
            ax_c.errorbar(
                x_pos, means, yerr=stds, fmt=mk, color=col, ms=3.8,
                capsize=1.8, capthick=0.8, elinewidth=0.95, markeredgecolor="#000000", markeredgewidth=0.50,
                linestyle="none", zorder=5 if j == 0 else 4, label=mlabel,
            )
        else:
            ax_c.plot(
                x_pos, means, marker=mk, color=col, ms=3.8, linestyle="none",
                markeredgecolor="#000000", markeredgewidth=0.50, zorder=4, label=mlabel,
            )

    ax_c.axvline(0.5, color="#CBD5E1", ls=":", lw=0.75)
    ax_c.axvline(1.5, color="#CBD5E1", ls=":", lw=0.75)
    ax_c.set_title(r"(c) 3-Seed OOD Error ($s=42\text{--}44$)", pad=36)
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels(m_labels)
    ax_c.set_xlim(-0.46, 2.46)
    ax_c.set_ylim(-0.04, 1.32)
    ax_c.set_ylabel(r"Error / Distance ($\downarrow$)")
    style_ax(ax_c, boxed=False, grid_axis="y")
    ax_c.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
        fontsize=6.4, columnspacing=0.50, handletextpad=0.22, labelspacing=0.16,
    )

    _assert_no_text_overlap(fig, "fig3_burgers_comparison")
    fig.savefig(fig_dir / "fig3_burgers_comparison.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(fig_dir / "fig3_burgers_comparison.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig4_allen_cahn(fig_dir: Path) -> None:
    """Fig. 4: True-scale 2x2 Allen-Cahn spatiotemporal phase evolution & KDE PDFs."""
    v3_ckpt = Path("results/kaggle_v4/allen_cahn/allen_cahn_v3_s42/checkpoint.pt")
    if v3_ckpt.exists():
        model, _, idx_set = _load_v3_model("allen_cahn")
        kx = 3
        chaos_feats = idx_set.features()
    else:
        v2_ckpt = Path("results/kaggle_v2/allen_cahn_v2_kx3_r256_s42/checkpoint.pt")
        new_ckpt = Path("results/kaggle_jcp_upgrade/results/jcp_job2/allen_cahn_s42/checkpoint.pt")
        if v2_ckpt.exists():
            ckpt_path = v2_ckpt
        elif new_ckpt.exists():
            ckpt_path = new_ckpt
        else:
            ckpt_path = Path("results/kaggle_gpu/results/gpu_benchmark3_allen_cahn/checkpoint.pt")
        model, m_modes = _load_ckpt_model(ckpt_path, param_dim=2, periodic_x=True)
        kx = 3

        idx_set = MultiIndexSet(num_modes_k=m_modes, max_order_p=2)
        chaos_feats = idx_set.features()

    x_sensors = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    gen = torch.Generator().manual_seed(2026)
    u0_eval = sample_periodic_initial_conditions(1, x_sensors, generator=gen).squeeze(0)

    eps, sigma = 0.08, 0.12
    theta_norm = torch.tensor(
        [[2.0 * (eps - 0.04) / (0.12 - 0.04) - 1.0, 2.0 * (sigma - 0.05) / (0.20 - 0.05) - 1.0]]
    )
    with torch.no_grad():
        u_modes = model(
            u0_sensors=u0_eval.unsqueeze(0),
            theta_norm=theta_norm,
            x_grid=x_sensors,
            t_grid=t_eval,
            chaos_feats=chaos_feats,
            return_derivs=False,
            noise_amp=torch.tensor([sigma]),
            chaos_orders=idx_set.orders,
        )["u"].squeeze(0)

    mc_ref = solve_mc_allen_cahn_1d(
        u0_eval, t_eval, eps=eps, sigma=sigma, num_modes_kx=kx,
        noise_type="multiplicative", num_samples=4000, dt=0.001, seed=3042,
    )
    mean_p, var_p = compute_wce_statistics(u_modes)
    wce_samples = reconstruct_wce_samples(u_modes[:, :, -1], idx_set, num_samples=4000, seed=123)

    x_np = x_sensors.numpy()
    t_np = t_eval.numpy()
    mean_np = mean_p.numpy()
    err_mean = np.abs(mean_np - mc_ref["mean"].numpy())

    fig, axes_grid = plt.subplots(2, 2, figsize=(6.80, 4.65))
    axes = axes_grid.ravel()
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.09, hspace=0.62, wspace=0.30)

    # (a) Predicted Mean Field
    ax = axes[0]
    im0 = ax.pcolormesh(t_np, x_np, mean_np, shading="gouraud", cmap="RdBu_r")
    if float(mean_np.min()) < 0.0 < float(mean_np.max()):
        ax.contour(t_np, x_np, mean_np, levels=[0.0], colors=["white"], linewidths=1.0, linestyles="--")
    ax.axhline(x_np[16], color=C_BLUE, ls=":", lw=1.2, label=r"$x_*=0.25$")
    ax.axhline(x_np[44], color=C_ORANGE, ls=":", lw=1.2, label=r"$x_*=0.69$")
    ax.set_title(r"(a) Mean $\mathbb{E}[\hat{u}]$", pad=34)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Space $x$")
    cb0 = fig.colorbar(im0, ax=ax, pad=0.03, fraction=0.055)
    cb0.ax.tick_params(colors=C_BLACK, labelsize=6.4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=6.4, columnspacing=0.50)

    # (b) Pointwise Absolute Error
    ax = axes[1]
    im1 = ax.pcolormesh(t_np, x_np, err_mean, shading="gouraud", cmap="magma")
    ax.set_title(r"(b) Abs. Error", pad=34)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Space $x$")
    cb1 = fig.colorbar(im1, ax=ax, pad=0.03, fraction=0.055)
    cb1.ax.tick_params(colors=C_BLACK, labelsize=6.4)

    # (c) Terminal Phase Profile
    ax = axes[2]
    mc_m = mc_ref["mean"][:, -1].numpy()
    mc_s = np.sqrt(np.maximum(mc_ref["var"][:, -1].numpy(), 0.0))
    pr_m = mean_p[:, -1].numpy()
    pr_s = np.sqrt(np.maximum(var_p[:, -1].numpy(), 0.0))
    ax.fill_between(x_np, mc_m - 2 * mc_s, mc_m + 2 * mc_s, color=C_GRAY, alpha=0.14, label=r"MC $\pm 2\mathrm{SD}$")
    ax.fill_between(x_np, mc_m - mc_s, mc_m + mc_s, color=C_GRAY, alpha=0.28, label=r"MC $\pm 1\mathrm{SD}$")
    ax.plot(x_np, mc_m, color=C_BLACK, lw=1.35, label=r"MC Mean")
    ax.plot(x_np, pr_m, color=C_TEAL, ls="--", lw=1.35, marker="o", ms=2.4, markevery=6, markerfacecolor="white", markeredgewidth=0.75, label="PI-WCE")
    ax.plot(x_np, pr_m + 2 * pr_s, color=C_TEAL, ls=":", lw=1.00)
    ax.plot(x_np, pr_m - 2 * pr_s, color=C_TEAL, ls=":", lw=1.00, label=r"Pred. $\pm 2\mathrm{SD}$")
    ax.axvline(x_np[16], color=C_BLUE, ls=":", lw=1.0, alpha=0.9)
    ax.axvline(x_np[44], color=C_ORANGE, ls=":", lw=1.0, alpha=0.9)
    ax.set_title(r"(c) Terminal ($t=1$)", pad=34)
    ax.set_xlabel(r"Space $x$")
    ax.set_ylabel(r"$u(x, T)$")
    style_ax(ax, boxed=True)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False,
        fontsize=6.4, columnspacing=0.45, handletextpad=0.22, labelspacing=0.16,
    )

    # (d) Terminal KDE Densities
    ax = axes[3]
    for p_idx, col, lbl in [(16, C_BLUE, r"$0.25$"), (44, C_ORANGE, r"$0.69$")]:
        mc_pts = mc_ref["samples_final"][:, p_idx].numpy()
        pr_pts = wce_samples[:, p_idx].numpy()
        ax.hist(mc_pts, bins=26, density=True, alpha=0.22, color=col, edgecolor=col, lw=0.40, label=f"MC ({lbl})")
        lo_g = min(mc_pts.min(), pr_pts.min()) - 0.05
        hi_g = max(mc_pts.max(), pr_pts.max()) + 0.05
        grid = np.linspace(lo_g, hi_g, 240)
        kde_y = gaussian_kde_1d(pr_pts, grid)
        ax.plot(grid, kde_y, color=col, lw=1.45, ls="-", label=f"KDE ({lbl})")
    ax.set_title(r"(d) Terminal PDF $p(u)$", pad=34)
    ax.set_xlabel(r"State $u$")
    ax.set_ylabel("Density")
    style_ax(ax, boxed=True)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False,
        fontsize=6.4, columnspacing=0.45, handletextpad=0.22, labelspacing=0.16,
    )
    _assert_no_text_overlap(fig, "fig4_allen_cahn_spatiotemporal")
    fig.savefig(fig_dir / "fig4_allen_cahn_spatiotemporal.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(fig_dir / "fig4_allen_cahn_spatiotemporal.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig5_scaling(fig_dir: Path) -> None:
    """Fig. 5: True-scale 1x2 Tesla T4 latency & VRAM scalability."""
    summary = json.loads(Path("results/q1/q1_summary.json").read_text(encoding="utf-8"))
    sc = summary["scaling"]
    j_vals = [r["J_modes"] for r in sc]
    sep_ms = [r["separable_ms"] for r in sc]
    mono_ms = [r["monolithic_ms"] for r in sc]
    sep_mb = [r["separable_vram_mb"] for r in sc]
    mono_mb = [r["monolithic_vram_mb"] for r in sc]

    fig, axes = plt.subplots(1, 2, figsize=(6.80, 2.75))

    # (a) Iteration Time
    ax = axes[0]
    ax.fill_between(j_vals[1:], sep_ms[1:], mono_ms[1:], color=C_BLUE, alpha=0.07)
    l_m1 = ax.plot(j_vals, mono_ms, "s-", color=C_ORANGE, lw=1.45, ms=4.2, label="Monolithic Reverse-Mode AD")[0]
    l_s1 = ax.plot(j_vals[1:], sep_ms[1:], "o-", color=C_BLUE, lw=1.45, ms=4.2, label="Separable Steady-State (jvp + einsum)")[0]
    ax.plot([j_vals[0]], [sep_ms[0]], "o", mfc="white", mec=C_BLUE, ms=5.5, mew=1.4, zorder=5)

    ax.annotate("53.7 ms", (15, 53.7), xytext=(7, -10), textcoords="offset points", ha="left", fontsize=6.6, color=C_BLACK, fontweight="bold")
    ax.annotate("195.4 ms", (55, 195.4), xytext=(-2, 7), textcoords="offset points", ha="center", fontsize=6.6, color=C_BLACK, fontweight="bold")
    ax.annotate("488.3 ms", (136, 488.3), xytext=(-5, 6), textcoords="offset points", ha="right", fontsize=6.6, color=C_BLACK, fontweight="bold")

    ax.annotate(
        "205.7* ms\n(1st-call)",
        (15, 205.7),
        xytext=(24, 360),
        arrowprops=dict(arrowstyle="->", color=C_BLACK, lw=0.75),
        ha="center",
        fontsize=6.6,
        color=C_BLACK,
        fontweight="bold",
    )
    ax.annotate("32.4 ms", (55, 32.4), xytext=(0, -9), textcoords="offset points", ha="center", fontsize=6.6, color=C_BLACK, fontweight="bold")
    ax.annotate("33.8 ms", (136, 33.8), xytext=(-4, -9), textcoords="offset points", ha="right", fontsize=6.6, color=C_BLACK, fontweight="bold")

    ax.annotate(
        "$14.4\\times$ faster\n(33.8 vs. 488.3 ms)",
        xy=(133.5, 42),
        xytext=(66, 84),
        arrowprops=dict(arrowstyle="->", color=C_BLACK, lw=0.8),
        fontsize=6.6,
        fontweight="bold",
        color=C_BLACK,
    )
    ax.set_title(r"(a) Step Latency vs. Mode Count $J$")
    ax.set_xlabel("Wiener\u2013Chaos Modes $J = \\binom{M+P}{P}$")
    ax.set_ylabel("Latency / iter (ms)")
    ax.set_xticks(j_vals)
    ax.set_xlim(-10, 158)
    ax.set_ylim(-165, 660)
    style_ax(ax, boxed=True)

    # (b) Peak GPU VRAM
    ax = axes[1]
    ax.fill_between(j_vals, sep_mb, mono_mb, color=C_TEAL, alpha=0.07)
    ax.plot(j_vals, mono_mb, "s-", color=C_ORANGE, lw=1.45, ms=4.2, label="Monolithic Reverse-Mode AD")
    l_s2 = ax.plot(j_vals, sep_mb, "o-", color=C_TEAL, lw=1.45, ms=4.2, label="Separable VRAM (jvp + einsum)")[0]

    ax.annotate("242 MB", (15, 242), xytext=(2, 7), textcoords="offset points", ha="center", fontsize=6.6, color=C_BLACK, fontweight="bold")
    ax.annotate("990 MB", (55, 990), xytext=(-6, 6), textcoords="offset points", ha="right", fontsize=6.6, color=C_BLACK, fontweight="bold")
    ax.annotate("3,233 MB", (136, 3233), xytext=(-5, 6), textcoords="offset points", ha="right", fontsize=6.6, color=C_BLACK, fontweight="bold")

    ax.annotate("36 MB", (15, 36), xytext=(4, -9), textcoords="offset points", ha="left", fontsize=6.6, color=C_BLACK, fontweight="bold")
    ax.annotate("78 MB", (55, 78), xytext=(0, -9), textcoords="offset points", ha="center", fontsize=6.6, color=C_BLACK, fontweight="bold")
    ax.annotate("164 MB", (136, 164), xytext=(-4, -9), textcoords="offset points", ha="right", fontsize=6.6, color=C_BLACK, fontweight="bold")

    ax.annotate(
        "$19.7\\times$ less VRAM\n(164 vs. 3,233 MB)",
        xy=(133.5, 220),
        xytext=(10, 2350),
        arrowprops=dict(arrowstyle="->", color=C_BLACK, lw=0.8),
        fontsize=6.6,
        fontweight="bold",
        color=C_BLACK,
    )
    ax.set_title(r"(b) Peak Tesla T4 VRAM vs. Mode Count $J$")
    ax.set_xlabel("Wiener\u2013Chaos Modes $J = \\binom{M+P}{P}$")
    ax.set_ylabel("Peak GPU VRAM (MB)")
    ax.set_xticks(j_vals)
    ax.set_xlim(-10, 158)
    ax.set_ylim(-1080, 4550)
    style_ax(ax, boxed=True)

    fig.legend(
        handles=[l_m1, l_s1, l_s2],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        fontsize=6.8,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90], w_pad=1.6)
    _assert_no_text_overlap(fig, "fig5_scaling")
    fig.savefig(fig_dir / "fig5_scaling.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(fig_dir / "fig5_scaling.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig6_ablation_and_truncation(fig_dir: Path) -> None:
    """Fig. 6: True-scale 1x2 Tufte lollipop ablation & two-source variance decomposition."""
    abl = json.loads(Path("results/kaggle_gpu/results/gpu_ablation/ablation_metrics.json").read_text(encoding="utf-8"))

    eval_gen = torch.Generator().manual_seed(42 + 777)
    nx, nt = 64, 201
    x = torch.linspace(0, 1, nx + 1)[:-1]
    t = torch.linspace(0, 1, nt)
    dt = 1.0 / (nt - 1)
    u0 = sample_periodic_initial_conditions(1, x, 2, generator=eval_gen).squeeze(0) - 0.5
    eps, sigma, kx = 0.08, 0.12, 3
    mc = solve_mc_allen_cahn_1d(u0, torch.linspace(0, 1, 21), eps, sigma, num_modes_kx=kx, num_samples=3000, dt=0.001, seed=42 + 3000)
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx)
    diff_decay = torch.exp(-(eps ** 2) * (2 * math.pi * freqs) ** 2 * dt)

    kt_list = [2, 3, 4, 5, 7]
    trunc_errs = []
    for kt in kt_list:
        idx = MultiIndexSet(kx * kt, 2)
        triple = WickTripleProduct(idx)
        psi = eval_spacetime_basis(x, t, kx, kt)
        u_wce = torch.zeros((1, idx.num_indices, nx))
        u_wce[0, 0] = u0
        vars_wce = [torch.zeros(nx)]
        tgt, src, mode, w = idx.coupling_target, idx.coupling_source, idx.coupling_mode, idx.coupling_weight
        for n in range(nt - 1):
            u2 = triple.product(u_wce, u_wce)
            u3 = triple.product(u_wce, u2)
            forcing = torch.zeros_like(u_wce)
            psi_n = 0.5 * (psi[mode, :, n] + psi[mode, :, n + 1])
            forcing.index_add_(1, tgt, u_wce[:, src] * (w.view(1, -1, 1) * psi_n.unsqueeze(0)) * sigma)
            u_next = u_wce + dt * (u_wce - u3 + forcing)
            u_wce = torch.fft.irfft(torch.fft.rfft(u_next, dim=-1) * diff_decay, n=nx, dim=-1)
            if (n + 1) % 10 == 0:
                vars_wce.append((u_wce[0, 1:] ** 2).sum(dim=0))
        var_grid = torch.stack(vars_wce, dim=-1)
        rel_v = float((torch.linalg.norm(var_grid - mc["var"]) / torch.linalg.norm(mc["var"])).item())
        trunc_errs.append(rel_v)

    fig, axes = plt.subplots(1, 2, figsize=(6.80, 2.85))

    # Panel (a): Tufte Horizontal Lollipop Dot-Plot
    ax = axes[0]
    order = [2, 0, 1]
    variants = ["Soft IC Only\n(Unlifted)", "Full Model\n(Hard IC+Curr.)", "No Curriculum\n(Hard IC+All)"]
    yy = np.arange(len(variants), dtype=float)
    dy_map = [0.22, 0.0, -0.22]
    m_keys = ["rel_l2_mean_vs_exact", "rel_l2_var_vs_exact", "rel_l2_cov_vs_exact"]
    m_meta = [
        (r"$\mathrm{RelL}_2(\mathbb{E}[u])$", C_BLUE, "o"),
        (r"$\mathrm{RelL}_2(\mathrm{Var}[u])$", C_ORANGE, "s"),
        (r"$\mathrm{RelL}_2(\mathrm{Cov}[u])$", C_PURPLE, "^"),
    ]

    for k_idx, (mkey, (mlbl, col, mk)) in enumerate(zip(m_keys, m_meta)):
        vals = [abl[o][mkey] for o in order]
        y_pts = yy + dy_map[k_idx]
        ax.hlines(y_pts, 1e-2, vals, color=col, lw=1.25, alpha=0.85, zorder=2)
        ax.scatter(
            vals, y_pts, color=col, marker=mk, s=22, edgecolor="#000000", linewidths=0.50,
            zorder=4, label=mlbl,
        )
        for xv, yv in zip(vals, y_pts):
            ax.annotate(
                f"{xv:.2f}" if xv >= 1.0 else f"{xv:.3f}",
                (xv, yv), xytext=(4, 0), textcoords="offset points",
                ha="left", va="center", fontsize=6.5, color=C_BLACK, fontweight="bold" if k_idx == 1 else "normal",
            )

    ax.axhline(0.5, color="#CBD5E1", ls=":", lw=0.7)
    ax.axhline(1.5, color="#CBD5E1", ls=":", lw=0.7)
    ax.set_xscale("log")
    ax.set_xlim(1e-2, 16.0)
    ax.set_ylim(-0.50, 2.50)
    ax.set_yticks(yy)
    ax.set_yticklabels(variants, fontsize=6.6)
    ax.set_xlabel("Relative $L^2$ Error (log scale)")
    ax.set_title(r"(a) IC Lifting & Modal Preconditioning", pad=24)
    style_ax(ax, boxed=False, grid_axis="x")
    ax.tick_params(axis="y", which="both", length=0, pad=3)
    ax.grid(True, axis="x", which="both", zorder=0)
    ax.annotate(
        "$28.9\\times$ larger error\n(unlifted: 277.8%)",
        xy=(abl[2]["rel_l2_var_vs_exact"] * 0.90, 0.05),
        xytext=(0.45, 0.72),
        arrowprops=dict(arrowstyle="->", color=C_BLACK, lw=0.75),
        fontsize=6.5,
        fontweight="bold",
        color=C_BLACK,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False, fontsize=6.4, columnspacing=0.45, handletextpad=0.20)

    # Panel (b): JCP Two-Source Variance Decomposition
    ax = axes[1]
    ax2 = ax.twinx()
    n2_mult = [math.comb(kx * kt + 1, 2) for kt in kt_list]

    ax.axvspan(2.75, 3.25, color="#EFF6FF", alpha=0.88, zorder=0)
    ax.fill_between(kt_list, 0.0, [100 * e for e in trunc_errs], color=C_TEAL, alpha=0.12, zorder=1)
    ax.text(4.85, 6.8, "Finite-WCE gap", ha="center", va="center", fontsize=6.5, color=C_BLACK, style="italic")
    ax.text(3.0, 29.8, r"Lowest tested ($J=55<r$)", ha="center", va="bottom", fontsize=6.5, color=C_BLACK, fontweight="bold")

    l1 = ax.plot(kt_list, [100 * e for e in trunc_errs], "o-", color=C_TEAL, lw=1.40, ms=4.0, zorder=3, label="Finite-WCE ref. gap")
    l_po = ax.plot([2, 3, 5], [26.28, 19.30, 20.25], "^-", color=C_BLUE, lw=1.45, ms=4.5, zorder=4, label=r"PI-WCE (Parseval+Orth)")
    l_mp = ax.plot([5], [34.90], "D", color=C_ORANGE, ms=4.6, markeredgecolor="#000000", markeredgewidth=0.55, zorder=4, label=r"PI-WCE (Mean-Pool)")
    l2 = ax2.plot(kt_list, n2_mult, "s--", color=C_GRAY, lw=1.10, ms=3.5, alpha=0.85, zorder=2, label=r"Order-2 Modes $N_2$")

    ax.annotate(
        "",
        xy=(5.0, 21.3),
        xytext=(5.0, 33.4),
        arrowprops=dict(arrowstyle="->", color=C_BLACK, lw=0.85),
        zorder=5,
    )
    ax.text(
        5.16, 27.5, "Parseval+Orth\n34.9%$\\rightarrow$20.3%", ha="left", va="center",
        fontsize=6.5, fontweight="bold", color=C_BLACK, zorder=5,
    )

    ax.set_title(r"(b) Finite-WCE vs. Neural Error ($K_t$)", pad=24)
    ax.set_xlabel(r"Temporal Modes $K_t$ ($K_x = 3, P = 2$)")
    ax.set_ylabel(r"Variance Error (%)", color=C_BLACK)
    ax2.set_ylabel(r"Order-2 Count $N_2$", color=C_BLACK)
    ax.set_xlim(1.75, 7.35)
    ax.set_ylim(5, 39.5)
    ax2.set_ylim(0, 290)
    ax.set_xticks(kt_list)
    style_ax(ax, boxed=True, grid_axis="both", keep_right=True)
    ax2.spines["top"].set_visible(True)
    ax2.spines["top"].set_color(C_BLACK)
    ax2.spines["right"].set_color(C_BLACK)
    ax2.tick_params(axis="y", direction="in", colors=C_BLACK)

    lines = l1 + l_po + l_mp + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=6.4, columnspacing=0.55, handletextpad=0.25)

    fig.tight_layout(w_pad=1.5)
    _assert_no_text_overlap(fig, "fig6_ablation_decomposition")
    fig.savefig(fig_dir / "fig6_ablation_decomposition.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(fig_dir / "fig6_ablation_decomposition.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate JCP paper figures.")
    parser.add_argument(
        "--only",
        choices=["all", "fig2", "fig3", "fig4", "fig5", "fig6"],
        default="all",
        help="Generate only the specified figure (default: all).",
    )
    args = parser.parse_args()

    fig_dir = Path("paper/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "fig2"):
        print("Generating Fig. 2 (2x2 Benchmark 1 modal verification)...")
        make_fig2_benchmark1(fig_dir)
    if args.only in ("all", "fig3"):
        print("Generating Fig. 3 (2-over-1 Burgers OOD shock, variance & multi-seed strip)...")
        make_fig3_burgers(fig_dir)
    if args.only in ("all", "fig4"):
        print("Generating Fig. 4 (2x2 Allen-Cahn spatiotemporal + KDE PDFs)...")
        make_fig4_allen_cahn(fig_dir)
    if args.only in ("all", "fig5"):
        print("Generating Fig. 5 (1x2 Tesla T4 scalability curves)...")
        make_fig5_scaling(fig_dir)
    if args.only in ("all", "fig6"):
        print("Generating Fig. 6 (1x2 Tufte lollipop ablation & two-source decomposition)...")
        make_fig6_ablation_and_truncation(fig_dir)
    print("All true-scale JCP best-paper vector PDFs saved to paper/figures/!")


if __name__ == "__main__":
    main()
