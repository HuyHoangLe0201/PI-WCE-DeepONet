"""Unit tests for the public pi_wce_deeponet library API."""

from __future__ import annotations

import torch

import pi_wce_deeponet as piwce


def test_public_namespace_exports() -> None:
    for attr in (
        "PIWCEDeepONet",
        "ModifiedMLP",
        "MultiIndexSet",
        "WickTripleProduct",
        "compute_semilinear_spde_wce_loss",
        "predict_moments",
    ):
        assert hasattr(piwce, attr), f"Missing public export: {attr}"


def test_custom_spde_loss_matches_burgers_loss() -> None:
    piwce.set_seed(7)
    kx, kt, p = 3, 2, 2
    idx = piwce.MultiIndexSet(num_modes_k=kx * kt, max_order_p=p)
    triple = piwce.WickTripleProduct(idx)
    feats = idx.features()

    n_x, n_t, b = 16, 8, 2
    x_grid = torch.linspace(0.0, 1.0, n_x + 1)[:-1]
    t_grid = torch.linspace(0.0, 1.0, n_t)

    model = piwce.PIWCEDeepONet(
        branch_sensors=n_x,
        param_dim=2,
        chaos_feat_dim=feats.shape[-1],
        branch_hidden_dims=[16, 16],
        trunk_hidden_dims=[16, 16],
        chaos_embed_dims=[16],
        latent_dim_r=32,
        num_fourier_x=3,
        num_fourier_t=2,
        max_wce_modes=idx.num_indices,
        decoupled_mean_net=True,
        mean_latent_dim_r=16,
        decoupled_order1_net=True,
        order1_latent_dim_r=16,
    )

    u0 = piwce.sample_periodic_initial_conditions(b, x_grid)
    nu = torch.tensor([0.04, 0.06])
    sigma = torch.tensor([0.12, 0.18])
    theta = torch.zeros((b, 2))

    pred = model(
        u0, theta, x_grid, t_grid, feats, return_derivs=True, noise_amp=sigma, chaos_orders=idx.orders
    )

    ref = piwce.compute_burgers_wce_loss(
        pred=pred,
        u0_col=u0,
        nu=nu,
        sigma=sigma,
        x_grid=x_grid,
        t_grid=t_grid,
        index_set=idx,
        triple_product=triple,
        num_modes_kx=kx,
        num_modes_kt=kt,
        active_order=p,
        parseval_loss=True,
        causal_eps=1.0,
        order0_weight=10.0,
        order1_weight=2.0,
        order2_weight=0.5,
    )

    def burgers_drift(u_m, ux_m, uxx_m, wtp):
        return -wtp.product(u_m, ux_m) + nu.view(-1, 1, 1, 1) * uxx_m

    gen = piwce.compute_semilinear_spde_wce_loss(
        pred=pred,
        drift_modes_fn=burgers_drift,
        sigma=sigma,
        x_grid=x_grid,
        t_grid=t_grid,
        index_set=idx,
        num_modes_kx=kx,
        num_modes_kt=kt,
        triple_product=triple,
        noise_type="multiplicative",
        u0_col=u0,
        parseval_loss=True,
        triangular_stop_grad=True,
        causal_eps=1.0,
        order_weights=(10.0, 2.0, 0.5),
    )

    assert torch.allclose(gen["pde"], ref["pde"], atol=1e-6, rtol=1e-5)
    assert torch.allclose(gen["ic"], ref["ic"], atol=1e-7)

    # Verify parameter gradients match mode-0 and higher-mode parameters
    g_ref = torch.autograd.grad(ref["total"], [p_ for p_ in model.parameters() if p_.requires_grad], retain_graph=True)
    g_gen = torch.autograd.grad(gen["total"], [p_ for p_ in model.parameters() if p_.requires_grad])
    for gr, gg in zip(g_ref, g_gen):
        assert torch.allclose(gr, gg, atol=1e-5, rtol=1e-4)


def test_predict_moments_shapes_and_hard_ic() -> None:
    idx = piwce.MultiIndexSet(num_modes_k=4, max_order_p=2)
    feats = idx.features()
    n_x, n_t, b = 16, 11, 2
    x_grid = torch.linspace(0.0, 1.0, n_x + 1)[:-1]
    t_grid = torch.linspace(0.0, 1.0, n_t)

    model = piwce.PIWCEDeepONet(
        branch_sensors=n_x,
        param_dim=3,
        chaos_feat_dim=feats.shape[-1],
        branch_hidden_dims=[16],
        trunk_hidden_dims=[16],
        chaos_embed_dims=[16],
        latent_dim_r=24,
        max_wce_modes=idx.num_indices,
        decoupled_mean_net=True,
        mean_latent_dim_r=16,
    )

    u0 = piwce.sample_periodic_initial_conditions(b, x_grid)
    theta = torch.zeros((b, 3))
    sigma = torch.tensor([0.1, 0.2])

    uq = piwce.predict_moments(
        model, u0, theta, x_grid, t_grid, idx, sigma, compute_cov=True, num_samples=64
    )
    assert uq["modes"].shape == (b, idx.num_indices, n_x, n_t)
    assert uq["mean"].shape == (b, n_x, n_t)
    assert uq["var"].shape == (b, n_x, n_t)
    assert uq["cov"].shape == (b, n_t, n_x, n_x)
    assert uq["samples"].shape == (b, 64, n_x)
    assert torch.all(uq["var"] >= 0.0)
    assert torch.allclose(uq["var"][:, :, 0], torch.zeros_like(uq["var"][:, :, 0]), atol=1e-7)


def test_v3_yaml_configs_match_table8_hyperparams() -> None:
    from experiments.run_kaggle_v3_suite import build_v3_model
    from src.utils import load_config

    expected = [
        ("configs/advdiff_v3.yaml", 3, 15, (5.0, 2.0, 0.5), (64, 64, 128), 5000),
        ("configs/burgers_v3.yaml", 2, 136, (10.0, 2.0, 0.5), (128, 128, 256), 8000),
        ("configs/allen_cahn_v3.yaml", 2, 136, (10.0, 2.0, 0.5), (128, 128, 256), 6000),
    ]
    device = torch.device("cpu")
    for cfg_path, p_dim, num_modes, weights, ranks, epochs in expected:
        cfg = load_config(cfg_path)
        t_cfg = cfg["training"]
        assert float(t_cfg["ema_decay"]) == 0.999
        assert int(t_cfg["early_t_points"]) == 4
        assert int(t_cfg["epochs"]) == epochs
        assert (
            float(t_cfg["order0_weight"]),
            float(t_cfg["order1_weight"]),
            float(t_cfg["order2_weight"]),
        ) == weights

        m_cfg = cfg["model"]
        assert int(m_cfg["mean_latent_dim_r"]) == ranks[0]
        assert int(m_cfg["order1_latent_dim_r"]) == ranks[1]
        assert int(m_cfg["latent_dim_r"]) == ranks[2]

        model = build_v3_model(cfg, p_dim, num_modes + 2, num_modes, device)
        assert model.mean_branch_net.out_layer.out_features == ranks[0]
        assert model.order1_branch_net.out_layer.out_features == ranks[1]
        assert model.latent_dim_r == ranks[2]
