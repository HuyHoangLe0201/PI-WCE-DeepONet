"""Scalability benchmark: Separable Trunk (jvp + einsum) vs. Non-Separable Trunk."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.models import PIWCEDeepONet
from src.models.pi_wce_deeponet import build_mlp
from src.utils import resolve_device
from src.wce import MultiIndexSet


class MonolithicWCEDeepONet(nn.Module):
    """Non-separable baseline trunk (x, t) -> R^{N_x * N_t * r} using reverse-mode AD."""

    def __init__(self, branch_sensors: int, param_dim: int, chaos_feat_dim: int, r: int = 64) -> None:
        super().__init__()
        self.branch = build_mlp(branch_sensors + param_dim, [128, 128, 128], r)
        self.trunk = build_mlp(2, [128, 128, 128], r)
        self.chaos = build_mlp(chaos_feat_dim, [64, 64], r)

    def forward_pde_step(
        self, u0: torch.Tensor, theta: torch.Tensor, xt: torch.Tensor, chaos_feats: torch.Tensor
    ) -> torch.Tensor:
        b = self.branch(torch.cat([u0, theta], dim=-1))  # (B, r)
        c = self.chaos(chaos_feats)  # (J, r)
        tau = self.trunk(xt)  # (N_p, r)
        u = torch.einsum("br,mr,pr->bmp", b, c, tau)
        # Compute first and second derivatives over (B, J, N_p)
        loss = 0.0
        for m_idx in range(u.shape[1]):
            um = u[:, m_idx, :]
            grads = torch.autograd.grad(um.sum(), xt, create_graph=True)[0]
            u_x, u_t = grads[:, 0], grads[:, 1]
            u_xx = torch.autograd.grad(u_x.sum(), xt, create_graph=True)[0][:, 0]
            loss = loss + ((u_t - 0.05 * u_xx) ** 2).mean()
        return loss / u.shape[1]


def benchmark_config(k_modes: int, p_order: int, device: torch.device, n_iters: int = 10) -> dict:
    idx_set = MultiIndexSet(k_modes, p_order)
    j_modes = idx_set.num_indices
    chaos_feats = idx_set.features(device=device)

    bs, n_x, n_t = 16, 48, 24
    u0 = torch.randn(bs, 64, device=device)
    theta = torch.randn(bs, 2, device=device)
    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, n_t, device=device)

    # 1. Separable PI-WCE-DeepONet
    sep_model = PIWCEDeepONet(
        64, 2, chaos_feats.shape[-1], [128, 128, 128], [128, 128, 128], [64, 64], latent_dim_r=64
    ).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        sep_model.zero_grad()
        out = sep_model(u0, theta, x_grid, t_grid, chaos_feats, return_derivs=True)
        loss = ((out["u_t"] - 0.05 * out["u_xx"]) ** 2).mean()
        loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    sep_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    sep_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    # 2. Monolithic Non-Separable Trunk
    xx, tt = torch.meshgrid(x_grid, t_grid, indexing="ij")
    xt = torch.stack([xx.reshape(-1), tt.reshape(-1)], dim=-1).requires_grad_(True)
    mono_model = MonolithicWCEDeepONet(64, 2, chaos_feats.shape[-1], r=64).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        mono_model.zero_grad()
        loss = mono_model.forward_pde_step(u0, theta, xt, chaos_feats)
        loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    mono_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    mono_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    return {
        "K": k_modes,
        "P": p_order,
        "J_modes": j_modes,
        "separable_ms_per_iter": sep_ms,
        "monolithic_ms_per_iter": mono_ms,
        "speedup_factor": mono_ms / max(sep_ms, 1e-6),
        "separable_vram_mb": sep_mb,
        "monolithic_vram_mb": mono_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results/q1_scaling")
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()

    device = resolve_device("cuda")
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = [(4, 2), (9, 2), (15, 2)]
    results = []
    for k, p in configs:
        res = benchmark_config(k, p, device, n_iters=args.iters)
        results.append(res)
        print(
            f"[K={k}, P={p}, J={res['J_modes']}] "
            f"Sep={res['separable_ms_per_iter']:.1f}ms ({res['separable_vram_mb']:.0f}MB) vs "
            f"Mono={res['monolithic_ms_per_iter']:.1f}ms ({res['monolithic_vram_mb']:.0f}MB) "
            f"-> {res['speedup_factor']:.1f}x faster"
        )

    with open(out_dir / "scaling_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"device": str(device), "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
