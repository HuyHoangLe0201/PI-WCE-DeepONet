"""Unit tests for 1D Stochastic Allen-Cahn solver and cubic WCE loss."""

import torch

from src.models import PIWCEDeepONet
from src.solvers import sample_periodic_initial_conditions, solve_mc_allen_cahn_1d
from src.training import compute_allen_cahn_wce_loss
from src.wce import MultiIndexSet, WickTripleProduct


def test_allen_cahn_mc_and_wce_loss_backward():
    kx, kt, p = 3, 3, 2
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p)
    triple = WickTripleProduct(idx_set)

    x_grid = torch.linspace(0.0, 1.0, 17)[:-1]
    t_grid = torch.linspace(0.0, 1.0, 9)
    u0 = sample_periodic_initial_conditions(2, x_grid, num_harmonics=2) - 0.5

    mc = solve_mc_allen_cahn_1d(
        u0[0], t_eval=t_grid, eps=0.08, sigma=0.15, num_modes_kx=kx, num_samples=100, dt=0.01
    )
    assert torch.isfinite(mc["mean"]).all()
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
    eps = torch.tensor([0.06, 0.10])
    sigma = torch.tensor([0.1, 0.2])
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
    losses = compute_allen_cahn_wce_loss(
        pred=out,
        u0_col=u0,
        eps=eps,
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


def test_allen_cahn_v3_hierarchical_modified_mlp_backward():
    kx, kt, p = 3, 3, 2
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
        latent_dim_r=32,
        num_fourier_x=4,
        num_fourier_t=5,
        hard_ic_higher_modes=True,
        hard_ic_mode0=True,
        max_wce_modes=idx_set.num_indices,
        use_orthogonal_mode_embed=True,
        use_modified_mlp=True,
        decoupled_mean_net=True,
        mean_latent_dim_r=16,
        decoupled_order1_net=True,
        order1_latent_dim_r=16,
    )
    eps = torch.tensor([0.06, 0.10])
    sigma = torch.tensor([0.10, 0.20])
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
    losses = compute_allen_cahn_wce_loss(
        pred=out,
        u0_col=u0,
        eps=eps,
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
    assert torch.isfinite(losses["total"]).item()
    assert torch.isfinite(losses["pde"]).item()
