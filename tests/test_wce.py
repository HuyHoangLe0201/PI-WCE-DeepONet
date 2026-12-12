"""Unit tests for WCE basis, Wick-Hermite triple product, exact/MC solvers, and model."""

import math
import torch

from src.models import PIWCEDeepONet
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_exact_wce_advection_diffusion,
    solve_mc_advection_diffusion,
)
from src.training import compute_advection_diffusion_wce_loss
from src.wce import (
    MultiIndexSet,
    WickTripleProduct,
    eval_cosine_basis,
    eval_wick_hermite_basis,
)


def test_multi_index_count_and_coupling():
    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    assert idx_set.num_indices == math.comb(4 + 2, 2)  # 15
    assert idx_set.order_end[0] == 1
    assert idx_set.order_end[1] == 5
    assert idx_set.order_end[2] == 15
    assert idx_set.indices[0] == (0, 0, 0, 0)


def test_wick_triple_product_exactness():
    idx_set = MultiIndexSet(num_modes_k=3, max_order_p=2)
    triple = WickTripleProduct(idx_set)

    # Check E[H_alpha H_beta H_gamma] via product of two random WCE expansions
    torch.manual_seed(0)
    u_modes = torch.randn(2, idx_set.num_indices, 5)
    v_modes = torch.randn(2, idx_set.num_indices, 5)
    # Zero out order > 1 in v_modes so product stays exactly within order <= 2?
    # Better: check order-0 of (u * v) equals sum_alpha u_alpha * v_alpha (orthonormality)!
    uv_modes = triple.product(u_modes, v_modes)
    expected_mean = (u_modes * v_modes).sum(dim=1)
    assert torch.allclose(uv_modes[:, 0], expected_mean, atol=1e-5)


def test_exact_wce_propagator_residual_is_zero():
    """Verify exact WCE solution satisfies the deterministic propagator PDE residual."""
    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    x_grid = torch.linspace(0.0, 1.0, 33)[:-1]
    t_grid = torch.linspace(0.0, 1.0, 201)

    torch.manual_seed(42)
    u0 = sample_periodic_initial_conditions(2, x_grid)
    v = torch.tensor([0.5, 0.8])
    nu = torch.tensor([0.04, 0.07])
    sigma = torch.tensor([0.15, 0.25])

    # Enable autograd on t_grid? Easier: finite-difference check on exact WCE modes!
    u_modes = solve_exact_wce_advection_diffusion(
        u0=u0, t_grid=t_grid, v=v, nu=nu, sigma=sigma, index_set=idx_set
    )

    # Spectral spatial derivatives
    n_x = x_grid.numel()
    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x)
    omega = 2.0 * math.pi * freqs
    u_hat = torch.fft.rfft(u_modes, dim=2)
    u_x = torch.fft.irfft(1j * omega.view(1, 1, -1, 1) * u_hat, n=n_x, dim=2)
    u_xx = torch.fft.irfft(-(omega ** 2).view(1, 1, -1, 1) * u_hat, n=n_x, dim=2)

    # Central time derivative at interior time steps
    dt = t_grid[1] - t_grid[0]
    u_t = (u_modes[..., 2:] - u_modes[..., :-2]) / (2.0 * dt)

    # Ito forcing at interior time steps
    t_mid = t_grid[1:-1]
    m_basis = eval_cosine_basis(t_mid, idx_set.k, t_max=1.0)
    forcing = torch.zeros_like(u_t)
    tgt = idx_set.coupling_target
    src = idx_set.coupling_source
    mode = idx_set.coupling_mode
    weight = idx_set.coupling_weight
    terms = u_modes[:, src, :, 1:-1] * (
        weight.view(1, -1, 1, 1) * m_basis[:, mode].t().view(1, -1, 1, t_mid.numel())
    )
    forcing.index_add_(1, tgt, terms)
    forcing = forcing * sigma.view(-1, 1, 1, 1)

    res = u_t + v.view(-1, 1, 1, 1) * u_x[..., 1:-1] - nu.view(-1, 1, 1, 1) * u_xx[..., 1:-1] - forcing
    assert res.abs().max().item() < 1e-2  # 2nd-order FD truncation error in t


def test_exact_wce_matches_monte_carlo():
    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    x_grid = torch.linspace(0.0, 1.0, 33)[:-1]
    t_grid = torch.linspace(0.0, 1.0, 6)

    torch.manual_seed(7)
    u0 = sample_periodic_initial_conditions(1, x_grid).squeeze(0)
    v, nu, sigma = 0.6, 0.05, 0.2

    u_exact = solve_exact_wce_advection_diffusion(
        u0=u0.unsqueeze(0),
        t_grid=t_grid,
        v=torch.tensor([v]),
        nu=torch.tensor([nu]),
        sigma=torch.tensor([sigma]),
        index_set=idx_set,
    ).squeeze(0)
    mean_ex, var_ex = compute_wce_statistics(u_exact)

    mc = solve_mc_advection_diffusion(
        u0=u0, t_eval=t_grid, v=v, nu=nu, sigma=sigma, num_samples=5000, dt=0.002, seed=7
    )
    rel_mean = torch.linalg.norm(mean_ex - mc["mean"]) / torch.linalg.norm(mc["mean"])
    rel_var = torch.linalg.norm(var_ex - mc["var"]) / torch.linalg.norm(mc["var"])
    assert rel_mean.item() < 0.02
    assert rel_var.item() < 0.08


def test_model_forward_backward_and_hard_ic():
    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    chaos_feats = idx_set.features()
    model = PIWCEDeepONet(
        branch_sensors=16,
        param_dim=3,
        chaos_feat_dim=chaos_feats.shape[-1],
        branch_hidden_dims=[32, 32],
        trunk_hidden_dims=[32, 32],
        chaos_embed_dims=[16],
        latent_dim_r=16,
        hard_ic_higher_modes=True,
    )
    x_grid = torch.linspace(0.0, 1.0, 17)[:-1]
    t_grid = torch.linspace(0.0, 1.0, 9)
    u0 = torch.randn(4, 16)
    theta = torch.zeros(4, 3)

    out = model(
        u0_sensors=u0,
        theta_norm=theta,
        x_grid=x_grid,
        t_grid=t_grid,
        chaos_feats=chaos_feats,
        return_derivs=True,
        active_modes_end=idx_set.order_end[2],
    )
    # Hard IC check: higher modes are exactly 0 at t=0
    assert torch.allclose(out["u"][:, 1:, :, 0], torch.zeros_like(out["u"][:, 1:, :, 0]))

    losses = compute_advection_diffusion_wce_loss(
        pred=out,
        u0_col=u0,
        v=torch.full((4,), 0.5),
        nu=torch.full((4,), 0.05),
        sigma=torch.full((4,), 0.2),
        t_grid=t_grid,
        index_set=idx_set,
        active_order=2,
    )
    losses["total"].backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"


def test_advdiff_truncation_bound_tightness():
    """Verify exact multinomial truncation identity and O(Kt^-1 + sigma^(2P+2)/(P+1)!) bound."""
    x_grid = torch.linspace(0.0, 1.0, 33)[:-1]
    t_grid = torch.linspace(0.0, 1.0, 21)
    torch.manual_seed(11)
    u0 = sample_periodic_initial_conditions(1, x_grid)
    v_val, nu_val, sig_val, t_max = 0.6, 0.05, 0.20, 1.0
    v = torch.tensor([v_val])
    nu = torch.tensor([nu_val])
    sigma = torch.tensor([sig_val])

    # Exact deterministic PDE solution
    n_x = x_grid.numel()
    k_freq = torch.fft.rfftfreq(n_x, d=1.0 / n_x)
    omega = 2.0 * math.pi * k_freq
    u0_hat = torch.fft.rfft(u0, dim=-1)
    exponent = (-1j * v_val * omega.view(-1, 1) - nu_val * (omega ** 2).view(-1, 1)) * t_grid.view(1, -1)
    u_det = torch.fft.irfft(u0_hat.transpose(0, 1) * torch.exp(exponent), n=n_x, dim=0)
    var_exact = (u_det ** 2) * (torch.exp((sig_val ** 2) * t_grid).view(1, -1) - 1.0)

    for kt, p_ord in [(2, 1), (4, 2), (8, 2), (8, 3)]:
        idx_set = MultiIndexSet(num_modes_k=kt, max_order_p=p_ord)
        u_modes = solve_exact_wce_advection_diffusion(
            u0=u0, t_grid=t_grid, v=v, nu=nu, sigma=sigma, index_set=idx_set, t_max=t_max
        ).squeeze(0)
        _, var_wce = compute_wce_statistics(u_modes)

        # Projected Brownian energy sigma_Kt^2(t) = t^2 / T + sum_{k=1}^{Kt-1} 2T/(pi^2 k^2) sin^2(k*pi*t/T)
        sig_kt_sq = (t_grid ** 2) / t_max
        for k_idx in range(1, kt):
            sig_kt_sq = sig_kt_sq + (2.0 * t_max / (math.pi ** 2)) * (
                torch.sin(k_idx * math.pi * t_grid / t_max) ** 2
            ) / (k_idx ** 2)

        poly = torch.zeros_like(t_grid)
        for p in range(1, p_ord + 1):
            poly = poly + ((sig_val ** 2) * sig_kt_sq) ** p / math.factorial(p)
        var_formula = (u_det ** 2) * poly.view(1, -1)
        assert torch.allclose(var_wce, var_formula, atol=1e-5)

        e_trunc = var_exact - var_wce
        assert e_trunc.min().item() >= -1e-7
        ub = (u_det ** 2) * torch.exp((sig_val ** 2) * t_grid).view(1, -1) * (
            (((sig_val ** 2) * t_grid) ** (p_ord + 1)) / math.factorial(p_ord + 1)
            + (2.0 * (sig_val ** 2) * t_max) / ((math.pi ** 2) * (kt - 1))
        ).view(1, -1)
        assert torch.all(e_trunc <= ub + 1e-7)
