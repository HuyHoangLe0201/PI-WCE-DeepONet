"""Unit tests for space-time basis, Burgers MC solver, and Burgers WCE loss."""

import math
import torch

from src.models import PIWCEDeepONet
from src.solvers import sample_periodic_initial_conditions, solve_mc_burgers_1d
from src.training import compute_burgers_wce_loss
from src.wce import MultiIndexSet, WickTripleProduct, eval_spacetime_basis


def test_spacetime_basis_orthonormality():
    n_x, n_t = 64, 200
    x = torch.linspace(0.0, 1.0, n_x + 1)[:-1]
    t = torch.linspace(0.0, 1.0, n_t)
    psi = eval_spacetime_basis(x, t, num_modes_kx=3, num_modes_kt=3)  # (9, N_x, N_t)
    # Approximate integral over [0,1]^2 using Riemann / trapz in t and uniform in x
    gram = torch.einsum("mxt,nxt->mn", psi[:, :, :-1], psi[:, :, :-1]) / (n_x * (n_t - 1))
    assert torch.allclose(gram, torch.eye(9), atol=0.05)


def test_burgers_mc_and_wce_loss_backward():
    kx, kt, p = 3, 3, 2
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p)
    assert idx_set.num_indices == math.comb(9 + 2, 2)  # 55 modes

    triple = WickTripleProduct(idx_set)
    x_grid = torch.linspace(0.0, 1.0, 17)[:-1]
    t_grid = torch.linspace(0.0, 1.0, 9)

    u0 = sample_periodic_initial_conditions(2, x_grid, num_harmonics=2)
    mc = solve_mc_burgers_1d(
        u0[0], t_eval=t_grid, nu=0.05, sigma=0.15, num_modes_kx=kx, num_samples=100, dt=0.01
    )
    assert mc["var"][:, -1].mean().item() > 0.0

    chaos_feats = idx_set.features()
    model = PIWCEDeepONet(
        branch_sensors=16,
        param_dim=2,
        chaos_feat_dim=chaos_feats.shape[-1],
        branch_hidden_dims=[32, 32],
        trunk_hidden_dims=[32, 32],
        chaos_embed_dims=[32],
        latent_dim_r=16,
    )
    sigma = torch.tensor([0.1, 0.2])
    nu = torch.tensor([0.04, 0.06])
    out = model(
        u0_sensors=u0,
        theta_norm=torch.zeros(2, 2),
        x_grid=x_grid,
        t_grid=t_grid,
        chaos_feats=chaos_feats,
        return_derivs=True,
        active_modes_end=idx_set.order_end[2],
        noise_amp=sigma,
        chaos_orders=idx_set.orders,
    )
    losses = compute_burgers_wce_loss(
        pred=out,
        u0_col=u0,
        nu=nu,
        sigma=sigma,
        x_grid=x_grid,
        t_grid=t_grid,
        index_set=idx_set,
        triple_product=triple,
        num_modes_kx=kx,
        num_modes_kt=kt,
        active_order=2,
    )
    losses["total"].backward()
    assert torch.isfinite(losses["total"]).item()


def test_v3_hierarchical_order_decoupled_modified_mlp():
    kx, kt, p = 2, 2, 2
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p)
    triple = WickTripleProduct(idx_set)
    x_grid = torch.linspace(0.0, 1.0, 17)[:-1]
    t_grid = torch.linspace(0.0, 1.0, 9)
    u0 = sample_periodic_initial_conditions(2, x_grid, num_harmonics=2)
    chaos_feats = idx_set.features()

    model = PIWCEDeepONet(
        branch_sensors=16,
        param_dim=2,
        chaos_feat_dim=chaos_feats.shape[-1],
        branch_hidden_dims=[32, 32],
        trunk_hidden_dims=[32, 32],
        chaos_embed_dims=[32],
        latent_dim_r=24,
        num_fourier_x=4,
        num_fourier_t=2,
        use_modified_mlp=True,
        decoupled_mean_net=True,
        mean_latent_dim_r=16,
        decoupled_order1_net=True,
        order1_latent_dim_r=16,
    )
    sigma = torch.tensor([0.1, 0.2])
    nu = torch.tensor([0.04, 0.06])
    out = model(
        u0_sensors=u0,
        theta_norm=torch.zeros(2, 2),
        x_grid=x_grid,
        t_grid=t_grid,
        chaos_feats=chaos_feats,
        return_derivs=True,
        noise_amp=sigma,
        chaos_orders=idx_set.orders,
    )
    assert out["u"].shape == (2, idx_set.num_indices, 16, 9)
    assert out["u_t"].shape == out["u"].shape
    assert torch.allclose(out["u"][:, 1:, :, 0], torch.zeros_like(out["u"][:, 1:, :, 0]), atol=1e-7)

    losses = compute_burgers_wce_loss(
        pred=out,
        u0_col=u0,
        nu=nu,
        sigma=sigma,
        x_grid=x_grid,
        t_grid=t_grid,
        index_set=idx_set,
        triple_product=triple,
        num_modes_kx=kx,
        num_modes_kt=kt,
        active_order=2,
        parseval_loss=True,
        causal_eps=1.0,
        order0_weight=10.0,
        order1_weight=2.0,
        order2_weight=0.5,
    )
    losses["total"].backward()
    model.clip_grad_norm_by_hierarchy(1.0)
    assert torch.isfinite(losses["total"]).item()
