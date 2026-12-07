"""Unit tests for vectorized revision solvers, stop-grad flag, and v3 checkpoint loaders."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from experiments.benchmark_classical_wce_breakeven import solve_classical_wce_burgers
from experiments.revision_utils import (
    load_selected_v3_ensemble,
    normalize_burgers_theta,
    sample_high_freq_ics,
    sample_localized_pulse_ics,
    solve_classical_wce_advdiff_vec,
    solve_classical_wce_allen_cahn_vec,
    solve_classical_wce_burgers_vec,
)
from src.models import PIWCEDeepONet
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_exact_wce_advection_diffusion,
    solve_mc_burgers_1d,
)
from src.training import compute_burgers_wce_loss, relative_l2_error
from src.wce import MultiIndexSet, WickTripleProduct


def test_vectorized_burgers_wce_parity() -> None:
    idx = MultiIndexSet(num_modes_k=6, max_order_p=2)
    tri = WickTripleProduct(idx)
    x = torch.linspace(0.0, 1.0, 33)[:-1]
    t_rec = torch.linspace(0.0, 1.0, 5)
    u0 = sample_periodic_initial_conditions(2, x, generator=torch.Generator().manual_seed(11))

    ref = solve_classical_wce_burgers(u0[0], 0.04, 0.15, idx, tri, kx=2, kt=3, dt=1e-2, t_record=t_rec)
    fast = solve_classical_wce_burgers_vec(u0, 0.04, 0.15, idx, tri, kx=2, kt=3, dt=1e-2, t_record=t_rec)
    rel = relative_l2_error(fast[0], ref)
    assert rel < 1e-6, f"Vectorized Burgers WCE mismatch: {rel}"


def test_vectorized_allen_cahn_and_advdiff_wce() -> None:
    idx = MultiIndexSet(num_modes_k=6, max_order_p=2)
    tri = WickTripleProduct(idx)
    x = torch.linspace(0.0, 1.0, 33)[:-1]
    t_rec = torch.linspace(0.0, 1.0, 5)
    u0 = sample_periodic_initial_conditions(2, x, generator=torch.Generator().manual_seed(22))

    ac_out = solve_classical_wce_allen_cahn_vec(u0, 0.08, 0.15, idx, tri, kx=2, kt=3, dt=1e-2, t_record=t_rec)
    assert ac_out.shape == (2, idx.num_indices, 32, 5)
    assert torch.allclose(ac_out[:, 1:, :, 0], torch.zeros_like(ac_out[:, 1:, :, 0]))
    assert float((ac_out[:, 1:, :, -1] ** 2).sum(dim=1).mean()) > 0.0

    # For kx=1 (purely temporal forcing), AdvDiff WCE integrator matches exact analytical modal solution closely
    idx_t = MultiIndexSet(num_modes_k=3, max_order_p=2)
    ad_num = solve_classical_wce_advdiff_vec(u0, v=0.6, nu=0.05, sigma=0.20, index_set=idx_t, kx=1, kt=3, dt=2e-3, t_record=t_rec)
    ad_ex = solve_exact_wce_advection_diffusion(u0, t_rec, torch.tensor([0.6, 0.6]), torch.tensor([0.05, 0.05]), torch.tensor([0.20, 0.20]), idx_t)
    assert relative_l2_error(ad_num[:, 0], ad_ex[:, 0]) < 1e-4
    assert relative_l2_error(ad_num[:, 1:], ad_ex[:, 1:]) < 2e-3


def test_triangular_stopgrad_flag_preserves_scalar_and_changes_grad() -> None:
    idx = MultiIndexSet(num_modes_k=6, max_order_p=2)
    tri = WickTripleProduct(idx)
    feats = idx.features()
    x = torch.linspace(0.0, 1.0, 17)[:-1]
    t = torch.linspace(0.0, 1.0, 6)
    u0 = torch.ones(2, 16)
    th = torch.zeros(2, 2)
    nu = torch.full((2,), 0.05)
    sig = torch.full((2,), 0.20)

    torch.manual_seed(7)
    m = PIWCEDeepONet(16, 2, feats.shape[-1], [16, 16], [16, 16], [16, 16], latent_dim_r=32, max_wce_modes=idx.num_indices)
    out = m(u0, th, x, t, feats, return_derivs=True, noise_amp=sig, chaos_orders=idx.orders)
    l_nosg = compute_burgers_wce_loss(
        out, u0, nu, sig, x, t, idx, tri, 2, 3, 2, parseval_loss=True, causal_eps=0.0, use_triangular_stopgrad=False
    )["total"]
    m.zero_grad()
    l_nosg.backward(retain_graph=True)
    g_nosg = torch.cat([p.grad.detach().reshape(-1) for p in m.parameters() if p.grad is not None])

    out2 = m(u0, th, x, t, feats, return_derivs=True, noise_amp=sig, chaos_orders=idx.orders)
    l_sg = compute_burgers_wce_loss(
        out2, u0, nu, sig, x, t, idx, tri, 2, 3, 2, parseval_loss=True, causal_eps=0.0, use_triangular_stopgrad=True
    )["total"]
    m.zero_grad()
    l_sg.backward()
    g_sg = torch.cat([p.grad.detach().reshape(-1) for p in m.parameters() if p.grad is not None])

    assert abs(float(l_nosg.item() - l_sg.item())) < 1e-6
    assert float(torch.linalg.norm(g_nosg - g_sg).item()) > 1e-5


def test_out_of_family_ic_and_v3_loader_parity() -> None:
    x = torch.linspace(0.0, 1.0, 65)[:-1]
    gen = torch.Generator().manual_seed(99)
    hf = sample_high_freq_ics(4, x, gen)
    lp = sample_localized_pulse_ics(4, x, gen)
    assert hf.shape == (4, 64) and lp.shape == (4, 64)

    summary_path = Path("results/kaggle_v3_final/summary_v3_phys.json")
    ckpt_path = Path("results/kaggle_v3_final/burgers_v3_s42/checkpoint_last.pt")
    if summary_path.exists() and ckpt_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        models, cfg, idx_set = load_selected_v3_ensemble("burgers", seeds=(42,))
        _, model = models[0]
        feats = idx_set.features()
        u0_test = sample_periodic_initial_conditions(1, x, generator=torch.Generator().manual_seed(2026))
        t_eval = torch.linspace(0.0, 1.0, 21)
        th = normalize_burgers_theta(torch.tensor([0.04]), torch.tensor([0.15]), cfg["problem"])
        with torch.no_grad():
            modes = model(
                u0_test, th, x, t_eval, feats, return_derivs=False, noise_amp=torch.tensor([0.15]), chaos_orders=idx_set.orders
            )["u"].squeeze(0)
        mp, vp = compute_wce_statistics(modes)
        tri = WickTripleProduct(idx_set)
        wce_ref = solve_classical_wce_burgers_vec(
            u0_test.squeeze(0), 0.04, 0.15, idx_set, tri, kx=3, kt=5, dt=1e-3, t_record=t_eval
        )
        m_wce, v_wce = wce_ref[0, :, -1], (wce_ref[1:, :, -1] ** 2).sum(dim=0)
        rel_mean_wce_T = relative_l2_error(mp[:, -1], m_wce)
        rel_var_wce_T = relative_l2_error(vp[:, -1], v_wce)
        expected_wce = summary["selection"]["42"]["classical_diagnostics"]["In-Dist"]["vs_classical_wce"]
        assert abs(rel_mean_wce_T - expected_wce["mean_T"]) < 1e-4, f"{rel_mean_wce_T} vs {expected_wce['mean_T']}"
        assert abs(rel_var_wce_T - expected_wce["var_T"]) < 1e-4, f"{rel_var_wce_T} vs {expected_wce['var_T']}"
