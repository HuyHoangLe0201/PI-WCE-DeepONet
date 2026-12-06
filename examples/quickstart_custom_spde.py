"""Quickstart: label-free PI-WCE-DeepONet for a custom nonlinear Ito SPDE.

Solves the 1D periodic stochastic Fisher-KPP advection-diffusion SPDE:
    du = (-v u_x + nu u_xx + alpha * u * (1 - u)) dt + sigma * u * dW(x, t)
using zero simulated Monte Carlo training trajectories.
"""

from __future__ import annotations

import argparse
import torch

import pi_wce_deeponet as piwce


def main() -> None:
    parser = argparse.ArgumentParser(description="Custom SPDE quickstart with pi_wce_deeponet.")
    parser.add_argument("--epochs", type=int, default=300, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Function batch size per step.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    piwce.set_seed(args.seed)
    device = piwce.resolve_device()

    # 1. Define the truncated space-time Wiener-Chaos basis (Kx=3, Kt=3 -> M=9, P=2 -> J=55 modes)
    kx, kt, order_p = 3, 3, 2
    index_set = piwce.MultiIndexSet(num_modes_k=kx * kt, max_order_p=order_p)
    triple = piwce.WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)

    # 2. Construct the three-tier chaos-decoupled Modified-MLP DeepONet
    #    Parameters theta = (v, nu, alpha, sigma) -> param_dim = 4
    n_sensors = 64
    model = piwce.PIWCEDeepONet(
        branch_sensors=n_sensors,
        param_dim=4,
        chaos_feat_dim=chaos_feats.shape[-1],
        branch_hidden_dims=[128, 128, 128],
        trunk_hidden_dims=[128, 128, 128],
        chaos_embed_dims=[64, 64],
        latent_dim_r=128,
        num_fourier_x=4,
        num_fourier_t=3,
        max_wce_modes=index_set.num_indices,
        use_orthogonal_mode_embed=True,
        use_modified_mlp=True,
        decoupled_mean_net=True,
        mean_latent_dim_r=64,
        decoupled_order1_net=True,
        order1_latent_dim_r=64,
    ).to(device)

    x_grid = torch.linspace(0.0, 1.0, n_sensors + 1, device=device)[:-1]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 3. Label-free training loop via deterministic WCE propagator residuals
    for epoch in range(1, args.epochs + 1):
        b = args.batch_size
        u0 = piwce.sample_periodic_initial_conditions(b, x_grid)
        v = torch.empty(b, device=device).uniform_(0.2, 0.8)
        nu = torch.empty(b, device=device).uniform_(0.02, 0.08)
        alpha = torch.empty(b, device=device).uniform_(0.2, 1.0)
        sigma = torch.empty(b, device=device).uniform_(0.05, 0.25)

        theta_norm = torch.stack(
            [
                2.0 * (v - 0.2) / 0.6 - 1.0,
                2.0 * (nu - 0.02) / 0.06 - 1.0,
                2.0 * (alpha - 0.2) / 0.8 - 1.0,
                2.0 * (sigma - 0.05) / 0.20 - 1.0,
            ],
            dim=-1,
        )

        # Stratified temporal collocation nodes over [0, 1]
        t_col = torch.linspace(0.0, 1.0, 24, device=device)

        def drift_fn(u_m, ux_m, uxx_m, wtp):
            u2 = wtp.product(u_m, u_m)
            return (
                -v.view(-1, 1, 1, 1) * ux_m
                + nu.view(-1, 1, 1, 1) * uxx_m
                + alpha.view(-1, 1, 1, 1) * (u_m - u2)
            )

        pred = model(
            u0,
            theta_norm,
            x_grid,
            t_col,
            chaos_feats,
            return_derivs=True,
            noise_amp=sigma,
            chaos_orders=index_set.orders,
        )
        losses = piwce.compute_semilinear_spde_wce_loss(
            pred=pred,
            drift_modes_fn=drift_fn,
            sigma=sigma,
            x_grid=x_grid,
            t_grid=t_col,
            index_set=index_set,
            num_modes_kx=kx,
            num_modes_kt=kt,
            triple_product=triple,
            noise_type="multiplicative",
            order_weights=(5.0, 2.0, 0.5),
        )
        optimizer.zero_grad()
        losses["total"].backward()
        model.clip_grad_norm_by_hierarchy(1.0)
        optimizer.step()

        if epoch == 1 or epoch == args.epochs or epoch % 100 == 0:
            print(f"[Epoch {epoch:4d}/{args.epochs}] PDE loss = {losses['pde'].item():.4e}")

    # 4. Single-pass analytical UQ inference (no Monte Carlo sampling or AD needed)
    u0_test = piwce.sample_periodic_initial_conditions(1, x_grid)
    th_test = torch.zeros((1, 4), device=device)  # midpoint parameters: v=0.5, nu=0.05, alpha=0.6, sigma=0.15
    sig_test = torch.tensor([0.15], device=device)
    t_eval = torch.linspace(0.0, 1.0, 21, device=device)

    uq = piwce.predict_moments(
        model, u0_test, th_test, x_grid, t_eval, index_set, sig_test, compute_cov=True, num_samples=500
    )
    print(
        "Single-pass output shapes:",
        f"mean={tuple(uq['mean'].shape)},",
        f"var={tuple(uq['var'].shape)},",
        f"cov={tuple(uq['cov'].shape)},",
        f"samples={tuple(uq['samples'].shape)}",
    )
    print(f"Max initial variance at t=0: {uq['var'][0, :, 0].max().item():.2e}")


if __name__ == "__main__":
    main()
