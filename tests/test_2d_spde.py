"""Unit tests for 2D periodic multiplicative-noise SPDE solvers and separable PI-WCE-DeepONet2D."""

from __future__ import annotations

import math

import torch

from src.models import PIWCEDeepONet2D, lift_periodic_u0_2d
from src.solvers import (
    sample_periodic_initial_conditions_2d,
    solve_exact_wce_advection_diffusion_2d,
    solve_mc_advection_diffusion_2d,
    solve_mc_allen_cahn_2d,
    solve_wce_allen_cahn_2d,
)
from src.wce import MultiIndexSet, WickTripleProduct, eval_cosine_basis


def test_2d_exact_wce_propagator_zero_residual_and_mc_agreement():
    """Verify exact 2D WCE solution satisfies the 2D propagator PDE and matches 2D Milstein MC."""
    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    t_max = 0.5
    n_xy = 16
    x_grid = torch.linspace(0.0, 1.0, n_xy + 1)[:-1]
    t_grid = torch.linspace(0.0, t_max, 101)

    torch.manual_seed(42)
    u0 = sample_periodic_initial_conditions_2d(2, x_grid, x_grid)
    vx = torch.tensor([0.4, 0.7])
    vy = torch.tensor([0.3, 0.6])
    nu = torch.tensor([0.04, 0.06])
    sigma = torch.tensor([0.15, 0.22])

    u_modes = solve_exact_wce_advection_diffusion_2d(
        u0=u0,
        t_grid=t_grid,
        vx=vx,
        vy=vy,
        nu=nu,
        sigma=sigma,
        index_set=idx_set,
        t_max=t_max,
    )

    fx = 2.0 * math.pi * torch.fft.fftfreq(n_xy, d=1.0 / n_xy)
    wx, wy = torch.meshgrid(fx, fx, indexing="ij")
    u_hat = torch.fft.fft2(u_modes, dim=(2, 3))
    u_x = torch.fft.ifft2(1j * wx.view(1, 1, n_xy, n_xy, 1) * u_hat, dim=(2, 3)).real
    u_y = torch.fft.ifft2(1j * wy.view(1, 1, n_xy, n_xy, 1) * u_hat, dim=(2, 3)).real
    u_lap = torch.fft.ifft2(-(wx ** 2 + wy ** 2).view(1, 1, n_xy, n_xy, 1) * u_hat, dim=(2, 3)).real

    dt = float((t_grid[1] - t_grid[0]).item())
    u_t = (u_modes[..., 2:] - u_modes[..., :-2]) / (2.0 * dt)

    t_mid = t_grid[1:-1]
    m_basis = eval_cosine_basis(t_mid, idx_set.k, t_max=t_max)
    forcing = torch.zeros_like(u_t)
    tgt = idx_set.coupling_target
    src = idx_set.coupling_source
    mode = idx_set.coupling_mode
    weight = idx_set.coupling_weight
    terms = u_modes[:, src, :, :, 1:-1] * (
        weight.view(1, -1, 1, 1, 1) * m_basis[:, mode].t().view(1, -1, 1, 1, t_mid.numel())
    )
    forcing.index_add_(1, tgt, terms)
    forcing = forcing * sigma.view(-1, 1, 1, 1, 1)

    res = (
        u_t
        + vx.view(-1, 1, 1, 1, 1) * u_x[..., 1:-1]
        + vy.view(-1, 1, 1, 1, 1) * u_y[..., 1:-1]
        - nu.view(-1, 1, 1, 1, 1) * u_lap[..., 1:-1]
        - forcing
    )
    assert res.abs().max().item() < 1e-2

    t_eval = torch.linspace(0.0, t_max, 6)
    u_ex0 = solve_exact_wce_advection_diffusion_2d(
        u0=u0[:1],
        t_grid=t_eval,
        vx=vx[:1],
        vy=vy[:1],
        nu=nu[:1],
        sigma=sigma[:1],
        index_set=idx_set,
        t_max=t_max,
    ).squeeze(0)
    mean_ex = u_ex0[0]
    var_ex = (u_ex0[1:] ** 2).sum(dim=0)

    mc = solve_mc_advection_diffusion_2d(
        u0=u0[0],
        t_eval=t_eval,
        vx=float(vx[0].item()),
        vy=float(vy[0].item()),
        nu=float(nu[0].item()),
        sigma=float(sigma[0].item()),
        num_samples=5000,
        dt=0.002,
        seed=7,
    )
    rel_mean = torch.linalg.norm(mean_ex - mc["mean"]) / torch.linalg.norm(mc["mean"])
    rel_var = torch.linalg.norm(var_ex - mc["var"]) / torch.linalg.norm(mc["var"])
    assert rel_mean.item() < 0.02
    assert rel_var.item() < 0.08


def test_2d_trigonometric_lifting_and_separable_jvp():
    """Verify exact 2D spectral IC derivatives and 1D forward-mode jvp accuracy."""
    n_s = 12
    xs = torch.linspace(0.0, 1.0, n_s + 1)[:-1]
    xg = torch.linspace(0.05, 0.91, 9)
    yg = torch.linspace(0.07, 0.88, 11)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    qx, qy = torch.meshgrid(xg, yg, indexing="ij")

    def _fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return 1.1 + 0.3 * torch.cos(2.0 * math.pi * a) + 0.2 * torch.sin(2.0 * math.pi * (a + 2.0 * b))

    u0_s = _fn(gx, gy).unsqueeze(0)
    u0_xy, u0_x, u0_y, u0_lap = lift_periodic_u0_2d(u0_s, xg, yg)
    u0_true = _fn(qx, qy).unsqueeze(0)
    ux_true = (
        -0.3 * 2.0 * math.pi * torch.sin(2.0 * math.pi * qx)
        + 0.2 * 2.0 * math.pi * torch.cos(2.0 * math.pi * (qx + 2.0 * qy))
    ).unsqueeze(0)
    uy_true = (0.2 * 4.0 * math.pi * torch.cos(2.0 * math.pi * (qx + 2.0 * qy))).unsqueeze(0)
    ulap_true = (
        -0.3 * ((2.0 * math.pi) ** 2) * torch.cos(2.0 * math.pi * qx)
        - 0.2 * ((2.0 * math.pi) ** 2 + (4.0 * math.pi) ** 2) * torch.sin(2.0 * math.pi * (qx + 2.0 * qy))
    ).unsqueeze(0)

    assert torch.allclose(u0_xy, u0_true, atol=1e-5)
    assert torch.allclose(u0_x, ux_true, atol=1e-5)
    assert torch.allclose(u0_y, uy_true, atol=1e-4)
    assert torch.allclose(u0_lap, ulap_true, atol=1e-3)

    torch.manual_seed(0)
    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    cf = idx_set.features()
    model = PIWCEDeepONet2D(
        sensor_side=n_s,
        param_dim=4,
        chaos_feat_dim=cf.shape[-1],
        num_modes=idx_set.num_indices,
        order1_count=idx_set.k,
        three_tier=True,
        hard_ic=True,
        r0=16,
        r1=16,
        r2=24,
        branch_hidden_dims=(32, 32),
        trunk_hidden_dims=(24, 24),
        chaos_embed_dims=(16,),
    )
    t_grid = torch.linspace(0.0, 0.5, 6)
    theta = torch.zeros(2, 4)
    sig = torch.full((2,), 0.2)
    u0_batch = u0_s.expand(2, n_s, n_s).clone()
    out = model(
        u0_batch,
        theta,
        xg,
        yg,
        t_grid,
        cf,
        noise_amp=sig,
        chaos_orders=idx_set.orders,
        return_derivs=True,
    )
    assert torch.allclose(out["u"][:, 1:, :, :, 0], torch.zeros_like(out["u"][:, 1:, :, :, 0]))
    assert torch.allclose(out["u"][:, 0, :, :, 0], u0_xy.expand(2, -1, -1), atol=1e-5)

    xg_ag = xg.clone().detach().requires_grad_(True)
    yg_ag = yg.clone().detach().requires_grad_(True)
    tg_ag = t_grid.clone().detach().requires_grad_(True)
    out_ag = model(
        u0_batch,
        theta,
        xg_ag,
        yg_ag,
        tg_ag,
        cf,
        noise_amp=sig,
        chaos_orders=idx_set.orders,
        return_derivs=False,
    )["u"]
    u_sel = out_ag[0, 5]
    dt_ag = torch.autograd.grad(u_sel.sum(), tg_ag, retain_graph=True)[0]
    dx_ag = torch.autograd.grad(u_sel.sum(), xg_ag, create_graph=True, retain_graph=True)[0]
    dy_ag = torch.autograd.grad(u_sel.sum(), yg_ag, create_graph=True, retain_graph=True)[0]
    dxx_ag = torch.autograd.grad(dx_ag.sum(), xg_ag, retain_graph=True)[0]
    dyy_ag = torch.autograd.grad(dy_ag.sum(), yg_ag, create_graph=False)[0]

    assert torch.allclose(out["u_t"][0, 5].sum(dim=(0, 1)), dt_ag, atol=1e-4)
    assert torch.allclose(out["u_x"][0, 5].sum(dim=(1, 2)), dx_ag, atol=1e-4)
    assert torch.allclose(out["u_y"][0, 5].sum(dim=(0, 2)), dy_ag, atol=1e-4)
    assert torch.allclose(out["u_lap"][0, 5].sum(), (dxx_ag.sum() + dyy_ag.sum()), atol=1e-3)


def test_2d_model_backward_and_grad_flow():
    """Verify backward pass populates finite gradients on all 2D three-tier parameters."""
    torch.manual_seed(1)
    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    cf = idx_set.features()
    model = PIWCEDeepONet2D(
        sensor_side=12,
        param_dim=4,
        chaos_feat_dim=cf.shape[-1],
        num_modes=idx_set.num_indices,
        order1_count=idx_set.k,
        three_tier=True,
        hard_ic=True,
        r0=16,
        r1=16,
        r2=24,
        branch_hidden_dims=(32, 32),
        trunk_hidden_dims=(24, 24),
        chaos_embed_dims=(16,),
    )
    xg = torch.linspace(0.0, 1.0, 9)[:-1]
    yg = torch.linspace(0.0, 1.0, 9)[:-1]
    tg = torch.linspace(0.01, 0.5, 5)
    u0 = torch.randn(3, 12, 12)
    theta = torch.zeros(3, 4)
    sig = torch.full((3,), 0.2)

    out = model(u0, theta, xg, yg, tg, cf, noise_amp=sig, chaos_orders=idx_set.orders, return_derivs=True)
    loss = (
        (out["u_t_scaled"] ** 2).mean()
        + (out["u_x_scaled"] ** 2).mean()
        + (out["u_y_scaled"] ** 2).mean()
        + (out["u_lap_scaled"] ** 2).mean()
    )
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


def test_2d_moment_matching_loss_and_grad():
    """Verify moment-matching WCE-NO 2D training objective computes finite moments and gradients."""
    torch.manual_seed(2)
    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    cf = idx_set.features()
    model = PIWCEDeepONet2D(
        sensor_side=12,
        param_dim=4,
        chaos_feat_dim=cf.shape[-1],
        num_modes=idx_set.num_indices,
        order1_count=idx_set.k,
        three_tier=False,
        hard_ic=False,
        r2=24,
        branch_hidden_dims=(32, 32),
        trunk_hidden_dims=(24, 24),
        chaos_embed_dims=(16,),
    )
    xg = torch.linspace(0.0, 1.0, 9)[:-1]
    tg = torch.linspace(0.0, 0.5, 5)
    u0 = torch.randn(2, 12, 12)
    theta = torch.zeros(2, 4)
    target_mean = torch.randn(2, 8, 8, 5)
    target_var = torch.rand(2, 8, 8, 5) * 0.1

    pred = model(u0, theta, xg, xg, tg, cf, return_derivs=False)["u"]
    mean_p = pred[:, 0]
    var_p = (pred[:, 1:] ** 2).sum(dim=1)
    loss = torch.nn.functional.mse_loss(mean_p, target_mean) + 5.0 * torch.nn.functional.mse_loss(var_p, target_var)
    loss.backward()
    assert torch.isfinite(loss)
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


def test_2d_allen_cahn_wce_vs_mc_and_zero_noise():
    """Verify 2D cubic Allen-Cahn Classical WCE matches zero-noise PDE and stochastic MC."""
    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    triple = WickTripleProduct(idx_set)
    t_max = 0.5
    n_xy = 16
    x_grid = torch.linspace(0.0, 1.0, n_xy + 1)[:-1]
    t_eval = torch.linspace(0.0, t_max, 6)

    gen = torch.Generator().manual_seed(17)
    u0 = sample_periodic_initial_conditions_2d(1, x_grid, x_grid, generator=gen).squeeze(0)

    wce0 = solve_wce_allen_cahn_2d(
        u0, t_eval, eps=0.06, sigma=0.0, index_set=idx_set, triple_product=triple, dt=0.002, t_max=t_max
    )
    assert torch.allclose(wce0[1:], torch.zeros_like(wce0[1:]), atol=1e-7)
    mc0 = solve_mc_allen_cahn_2d(u0, t_eval, eps=0.06, sigma=0.0, num_samples=4, dt=0.002, seed=5)
    rel_det = torch.linalg.norm(wce0[0] - mc0["mean"]) / torch.linalg.norm(mc0["mean"])
    assert rel_det.item() < 1e-4

    wce_stoch = solve_wce_allen_cahn_2d(
        u0, t_eval, eps=0.06, sigma=0.18, index_set=idx_set, triple_product=triple, dt=0.002, t_max=t_max
    )
    mean_wce = wce_stoch[0]
    var_wce = (wce_stoch[1:] ** 2).sum(dim=0)
    mc_stoch = solve_mc_allen_cahn_2d(u0, t_eval, eps=0.06, sigma=0.18, num_samples=4000, dt=0.002, seed=11)
    rel_mean = torch.linalg.norm(mean_wce - mc_stoch["mean"]) / torch.linalg.norm(mc_stoch["mean"])
    rel_var = torch.linalg.norm(var_wce - mc_stoch["var"]) / torch.linalg.norm(mc_stoch["var"])
    assert rel_mean.item() < 0.02
    assert rel_var.item() < 0.10


def test_2d_allen_cahn_triangular_stopgrad_residual():
    """Verify Remark 2 value preservation and block-triangular gradient blocking on 2D Allen-Cahn."""
    torch.manual_seed(3)
    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    triple = WickTripleProduct(idx_set)
    cf = idx_set.features()
    model = PIWCEDeepONet2D(
        sensor_side=12,
        param_dim=2,
        chaos_feat_dim=cf.shape[-1],
        num_modes=idx_set.num_indices,
        order1_count=idx_set.k,
        three_tier=True,
        hard_ic=True,
        r0=16,
        r1=16,
        r2=24,
        branch_hidden_dims=(32, 32),
        trunk_hidden_dims=(24, 24),
        chaos_embed_dims=(16,),
    )
    xg = torch.linspace(0.0, 1.0, 7)[:-1]
    tg = torch.linspace(0.02, 0.5, 5)
    u0 = torch.randn(2, 12, 12) * 0.2 + 0.8
    theta = torch.zeros(2, 2)
    sig = torch.full((2,), 0.2)
    eps_t = torch.full((2, 1, 1, 1, 1), 0.06)
    mv = eval_cosine_basis(tg, idx_set.k, t_max=0.5)

    def _eval_res(use_sg: bool) -> torch.Tensor:
        out = model(u0, theta, xg, xg, tg, cf, noise_amp=sig, chaos_orders=idx_set.orders, return_derivs=True)
        u = out["u"]
        bs, jm, nx, ny, nt = u.shape
        uf = u.reshape(bs, jm, -1)
        if use_sg:
            u0_f = uf[:, :1]
            hi_det = uf[:, 1:].detach()
            var_det = (hi_det ** 2).sum(dim=1, keepdim=True)
            eta_only = torch.cat([torch.zeros_like(u0_f), hi_det], dim=1)
            eta2 = triple.product(eta_only, eta_only)
            eta3_0 = triple.product(eta_only, eta2)[:, :1]
            u3_0 = u0_f ** 3 + 3.0 * u0_f * var_det + eta3_0
            uf_det0 = torch.cat([u0_f.detach(), uf[:, 1:]], dim=1)
            u2_hi = triple.product(uf_det0, uf_det0)
            u3_hi = triple.product(uf_det0, u2_hi)[:, 1:]
            u3 = torch.cat([u3_0, u3_hi], dim=1).reshape(bs, jm, nx, ny, nt)
            u_src = u.detach()[:, idx_set.coupling_source]
        else:
            u2 = triple.product(uf, uf)
            u3 = triple.product(uf, u2).reshape(bs, jm, nx, ny, nt)
            u_src = u[:, idx_set.coupling_source]
        forc = torch.zeros_like(u)
        forc.index_add_(
            1,
            idx_set.coupling_target,
            u_src * (idx_set.coupling_weight.view(1, -1, 1, 1, 1) * mv[:, idx_set.coupling_mode].t().view(1, -1, 1, 1, nt)),
        )
        forc = forc * sig.view(bs, 1, 1, 1, 1)
        return out["u_t"] - (eps_t * out["u_lap"] + u - u3) - forc

    res_sg = _eval_res(True)
    res_full = _eval_res(False)
    assert torch.allclose(res_sg, res_full, atol=1e-6)

    # Higher-mode residual must send zero gradient into tier0 parameters under triangular sg.
    model.zero_grad()
    (res_sg[:, 1:] ** 2).mean().backward()
    for p in model.tier0.parameters():
        assert p.grad is None or torch.allclose(p.grad, torch.zeros_like(p.grad))

    # Mode-0 residual must produce non-zero self-gradients on tier0 parameters.
    model.zero_grad()
    res_sg = _eval_res(True)
    (res_sg[:, 0] ** 2).mean().backward()
    tier0_grad_norm = sum(float(p.grad.abs().sum().item()) for p in model.tier0.parameters() if p.grad is not None)
    assert tier0_grad_norm > 0.0
