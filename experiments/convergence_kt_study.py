"""JCP Convergence & Parseval Ablation Study across K_t in {2, 3, 5} on Allen-Cahn."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm

from src.models import PIWCEDeepONet
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_mc_allen_cahn_1d,
)
from src.training import (
    compute_allen_cahn_wce_loss,
    mean_wasserstein_1,
    reconstruct_wce_samples,
    relative_l2_error,
)
from src.utils import load_config, resolve_device, set_seed
from src.wce import MultiIndexSet, WickTripleProduct
from experiments.train_allen_cahn import normalize_ac_theta


def run_ac_config(
    cfg: dict,
    kt: int,
    parseval_loss: bool,
    use_orth_embed: bool,
    epochs: int,
    device: torch.device,
) -> dict:
    set_seed(cfg["seed"])
    prob = cfg["problem"]
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    kx = cfg["wce"]["num_spatial_modes_Kx"]
    p_ord = cfg["wce"]["chaos_order_P"]

    m_total = kx * kt
    index_set = MultiIndexSet(num_modes_k=m_total, max_order_p=p_ord)
    triple_product = WickTripleProduct(index_set).to(device)
    chaos_feats = index_set.features(device=device)

    x_sensors = torch.linspace(0.0, 1.0, m_cfg["branch_sensors"] + 1, device=device)[:-1]
    model = PIWCEDeepONet(
        branch_sensors=m_cfg["branch_sensors"],
        param_dim=2,
        chaos_feat_dim=chaos_feats.shape[-1],
        branch_hidden_dims=m_cfg["branch_hidden_dims"],
        trunk_hidden_dims=m_cfg["trunk_hidden_dims"],
        chaos_embed_dims=m_cfg["chaos_embed_dims"],
        latent_dim_r=m_cfg["latent_dim_r"],
        activation=m_cfg["activation"],
        periodic_x=True,
        hard_ic_higher_modes=True,
        hard_ic_mode0=True,
        use_orthogonal_mode_embed=use_orth_embed,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=t_cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=t_cfg["learning_rate"] * 0.05
    )

    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    n_x_col = t_cfg["collocation_x"]
    n_t_col = t_cfg["collocation_t"]
    bs = t_cfg["batch_size_functions"]

    tag = f"Kt={kt}, J={index_set.num_indices}, parseval={parseval_loss}"
    t0 = time.perf_counter()
    for _ in tqdm(range(1, epochs + 1), desc=tag):
        model.train()
        dx = 1.0 / n_x_col
        x_shift = torch.rand(1, device=device, generator=gen) * dx
        x_col = (torch.linspace(0.0, 1.0 - dx, n_x_col, device=device) + x_shift) % 1.0
        t_col = torch.linspace(0.0, prob["domain_t"][1], n_t_col, device=device)

        c0 = torch.empty((bs, 1), device=device).uniform_(-0.3, 0.3, generator=gen)
        u0_s = c0.expand(bs, x_sensors.numel()).clone()
        u0_c = c0.expand(bs, x_col.numel()).clone()
        for k in range(1, 3):
            a_k = torch.empty((bs, 1), device=device).uniform_(-0.5, 0.5, generator=gen) / k
            b_k = torch.empty((bs, 1), device=device).uniform_(-0.5, 0.5, generator=gen) / k
            u0_s = u0_s + a_k * torch.cos(2.0 * torch.pi * k * x_sensors.unsqueeze(0)) + b_k * torch.sin(2.0 * torch.pi * k * x_sensors.unsqueeze(0))
            u0_c = u0_c + a_k * torch.cos(2.0 * torch.pi * k * x_col.unsqueeze(0)) + b_k * torch.sin(2.0 * torch.pi * k * x_col.unsqueeze(0))

        eps = torch.empty(bs, device=device).uniform_(*prob["eps_range"], generator=gen)
        sigma = torch.empty(bs, device=device).uniform_(*prob["noise_amplitude_range"], generator=gen)
        theta_norm = normalize_ac_theta(eps, sigma, prob)

        optimizer.zero_grad()
        pred = model(
            u0_sensors=u0_s,
            theta_norm=theta_norm,
            x_grid=x_col,
            t_grid=t_col,
            chaos_feats=chaos_feats,
            return_derivs=True,
            noise_amp=sigma,
            chaos_orders=index_set.orders,
        )
        losses = compute_allen_cahn_wce_loss(
            pred=pred,
            u0_col=u0_c,
            eps=eps,
            sigma=sigma,
            x_grid=x_col,
            t_grid=t_col,
            index_set=index_set,
            triple_product=triple_product,
            num_modes_kx=kx,
            num_modes_kt=kt,
            active_order=p_ord,
            noise_type=prob["noise_type"],
            lambda_ic=t_cfg["lambda_ic"],
            t_max=prob["domain_t"][1],
            parseval_loss=parseval_loss,
        )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

    train_sec = time.perf_counter() - t0
    model.eval()
    t_eval = torch.linspace(0.0, prob["domain_t"][1], 21, device=device)
    eval_gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 777)
    u0_eval = sample_periodic_initial_conditions(1, x_sensors, num_harmonics=2, generator=eval_gen).squeeze(0) - 0.5
    eps_t = torch.tensor([0.08], device=device)
    sig_t = torch.tensor([0.12], device=device)

    with torch.no_grad():
        u_modes = model(
            u0_sensors=u0_eval.unsqueeze(0),
            theta_norm=normalize_ac_theta(eps_t, sig_t, prob),
            x_grid=x_sensors,
            t_grid=t_eval,
            chaos_feats=chaos_feats,
            return_derivs=False,
            noise_amp=sig_t,
            chaos_orders=index_set.orders,
        )["u"].squeeze(0)

    mc_ref = solve_mc_allen_cahn_1d(
        u0=u0_eval,
        t_eval=t_eval,
        eps=0.08,
        sigma=0.12,
        num_modes_kx=kx,
        noise_type=prob["noise_type"],
        num_samples=cfg["evaluation"]["mc_samples_reference"],
        dt=cfg["evaluation"]["dt_reference"],
        seed=cfg["seed"] + 3000,
    )
    mean_p, var_p = compute_wce_statistics(u_modes)
    samples_p = reconstruct_wce_samples(
        u_modes[:, :, -1], index_set, num_samples=mc_ref["samples_final"].shape[0]
    )
    w1 = mean_wasserstein_1(
        samples_p.detach().cpu().numpy(),
        mc_ref["samples_final"].detach().cpu().numpy(),
    )
    return {
        "Kt": kt,
        "M": m_total,
        "J_modes": index_set.num_indices,
        "parseval_loss": parseval_loss,
        "use_orth_embed": use_orth_embed,
        "rel_l2_mean": relative_l2_error(mean_p, mc_ref["mean"]),
        "rel_l2_var": relative_l2_error(var_p, mc_ref["var"]),
        "wasserstein_1": w1,
        "train_sec": train_sec,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/allen_cahn.yaml")
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--results-dir", type=str, default="results/jcp_job2/convergence_kt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.get("device", "cuda"))
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1)Kt convergence with Parseval + Orth-Embed, 2) Mean-pool baseline at Kt=5
    runs = [
        (2, True, True),
        (3, True, True),
        (5, True, True),
        (5, False, False),
    ]
    results = []
    for kt, parv, orth in runs:
        res = run_ac_config(cfg, kt, parv, orth, args.epochs, device)
        results.append(res)
        print(
            f"[Kt={kt}, J={res['J_modes']}, parseval={parv}] "
            f"meanL2={res['rel_l2_mean']:.4f}, varL2={res['rel_l2_var']:.4f}, W1={res['wasserstein_1']:.4f}"
        )

    with open(out_dir / "kt_convergence.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
