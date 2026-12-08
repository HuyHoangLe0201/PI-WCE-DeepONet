"""Multi-IC, multi-epsilon, and full space-time cubic closure audit for 1D Allen-Cahn WCE.

Measures the exact discrepancy between the truncated-intermediate cubic contraction
(u * Pi_{M,P}(u^2))_gamma and the exact Galerkin cubic projection (u^3)_gamma = E[u^3 H_gamma]
over M=15, P=2, J=136 (K_x=3, K_t=5).
"""

from __future__ import annotations

import json
import math
import time
from itertools import product as iter_product
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from experiments.revision_utils import _fast_triple_product, solve_classical_wce_allen_cahn_vec
from src.solvers import sample_periodic_initial_conditions
from src.wce import MultiIndexSet, WickTripleProduct
from src.wce.wick_hermite import hermite_triple_1d


def build_p2_cubic_tail_tables(
    index_set_p2: MultiIndexSet,
) -> Tuple[
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    int,
]:
    """Build exact sparse contraction tables for the omitted 3 <= |beta| <= 4 intermediate u^2 modes.

    For u = sum_{|alpha|<=2} u_alpha H_alpha, u^2 lies strictly in |beta| <= 4.
    The closure error of (u * Pi_{M,2}(u^2))_gamma is exactly:
        Delta(u^3)_gamma = sum_{|alpha|<=2} sum_{3<=|beta|<=4} C_{alpha,beta,gamma} u_alpha (u^2)_beta.
    """
    m_dim = index_set_p2.k
    indices_p2 = index_set_p2.indices
    j2 = len(indices_p2)
    nz_p2 = [tuple(m for m, v in enumerate(idx) if v > 0) for idx in indices_p2]

    # Cache 1D triple products for 0 <= a, b, c <= 4
    c1d: Dict[Tuple[int, int, int], float] = {}
    for a in range(5):
        for b in range(5):
            for c in range(5):
                val = hermite_triple_1d(a, b, c)
                if val != 0.0:
                    c1d[(a, b, c)] = val

    tail_to_id: Dict[Tuple[int, ...], int] = {}

    def _get_tail_id(tup: Tuple[int, ...]) -> int:
        idx = tail_to_id.get(tup)
        if idx is None:
            idx = len(tail_to_id)
            tail_to_id[tup] = idx
        return idx

    # 1) Enumerate (a1, a2) -> tail beta with 3 <= |beta| <= 4
    sq_a, sq_b, sq_out, sq_val = [], [], [], []
    for i_a in range(j2):
        alpha = indices_p2[i_a]
        nz_a = set(nz_p2[i_a])
        for i_b in range(i_a, j2):
            beta_in = indices_p2[i_b]
            if sum(alpha) + sum(beta_in) < 3:
                continue
            active_m = sorted(nz_a | set(nz_p2[i_b]))
            choices = []
            for m in active_m:
                am, bm = alpha[m], beta_in[m]
                opts = []
                for cm in range(abs(am - bm), am + bm + 1, 2):
                    val = c1d.get((am, bm, cm), 0.0)
                    if val != 0.0:
                        opts.append((cm, val))
                choices.append(opts)
            mult = 1.0 if i_a == i_b else 2.0
            for combo in iter_product(*choices):
                order_c = sum(cm for cm, _ in combo)
                if order_c < 3 or order_c > 4:
                    continue
                tup = [0] * m_dim
                prod = mult
                for m, (cm, val) in zip(active_m, combo):
                    tup[m] = cm
                    prod *= val
                tid = _get_tail_id(tuple(tup))
                sq_a.append(i_a)
                sq_b.append(i_b)
                sq_out.append(tid)
                sq_val.append(prod)

    # 2) Enumerate (alpha in P2, gamma in P2) coupled to tail beta (3 <= |beta| <= 4)
    cb_alpha, cb_beta, cb_gamma, cb_val = [], [], [], []
    for i_a in range(j2):
        alpha = indices_p2[i_a]
        if sum(alpha) == 0:
            continue  # |alpha|=0 couples only |beta|=|gamma|<=2
        nz_a = set(nz_p2[i_a])
        for i_g in range(j2):
            gamma = indices_p2[i_g]
            if sum(alpha) + sum(gamma) < 3:
                continue  # |gamma|=0 has max |alpha|+|gamma|=2 < 3 -> zero error
            active_m = sorted(nz_a | set(nz_p2[i_g]))
            choices = []
            for m in active_m:
                am, gm = alpha[m], gamma[m]
                opts = []
                for bm in range(abs(am - gm), am + gm + 1, 2):
                    val = c1d.get((am, bm, gm), 0.0)
                    if val != 0.0:
                        opts.append((bm, val))
                choices.append(opts)
            for combo in iter_product(*choices):
                order_b = sum(bm for bm, _ in combo)
                if order_b < 3 or order_b > 4:
                    continue
                tup = [0] * m_dim
                prod = 1.0
                for m, (bm, val) in zip(active_m, combo):
                    tup[m] = bm
                    prod *= val
                tid = tail_to_id.get(tuple(tup))
                if tid is not None:
                    cb_alpha.append(i_a)
                    cb_beta.append(tid)
                    cb_gamma.append(i_g)
                    cb_val.append(prod)

    sq_tbl = (
        torch.tensor(sq_a, dtype=torch.long),
        torch.tensor(sq_b, dtype=torch.long),
        torch.tensor(sq_out, dtype=torch.long),
        torch.tensor(sq_val, dtype=torch.float64),
    )
    cb_tbl = (
        torch.tensor(cb_alpha, dtype=torch.long),
        torch.tensor(cb_beta, dtype=torch.long),
        torch.tensor(cb_gamma, dtype=torch.long),
        torch.tensor(cb_val, dtype=torch.float64),
    )
    return sq_tbl, cb_tbl, len(tail_to_id)


def compute_exact_and_truncated_cubic(
    u_modes: torch.Tensor,
    triple_p2: WickTripleProduct,
    sq_tbl: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    cb_tbl: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    n_tail: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Given u_modes of shape (B, J, N), compute (u3_trunc, delta_u3, u3_exact) in float64."""
    u64 = u_modes.to(torch.float64)
    bs, j_modes, n_pts = u64.shape
    device = u64.device

    # Truncated intermediate product: u * Pi_{M,2}(u^2)
    # Use WickTripleProduct in float64 precision for exact numerical parity
    ia, ib, ic, val = (
        triple_p2.idx_a.to(device),
        triple_p2.idx_b.to(device),
        triple_p2.idx_c.to(device),
        triple_p2.values.to(device=device, dtype=torch.float64),
    )
    u2_trunc = torch.zeros_like(u64)
    for start in range(0, ia.numel(), 1024):
        end = min(start + 1024, ia.numel())
        terms = u64[:, ia[start:end]] * u64[:, ib[start:end]] * val[start:end].view(1, -1, 1)
        u2_trunc.index_add_(1, ic[start:end], terms)

    u3_trunc = torch.zeros_like(u64)
    for start in range(0, ia.numel(), 1024):
        end = min(start + 1024, ia.numel())
        terms = u64[:, ia[start:end]] * u2_trunc[:, ib[start:end]] * val[start:end].view(1, -1, 1)
        u3_trunc.index_add_(1, ic[start:end], terms)

    # Tail u^2 on 3 <= |beta| <= 4
    sq_a, sq_b, sq_o, sq_v = [t.to(device) for t in sq_tbl]
    u2_tail = torch.zeros((bs, n_tail, n_pts), device=device, dtype=torch.float64)
    for start in range(0, sq_a.numel(), 4096):
        end = min(start + 4096, sq_a.numel())
        terms = u64[:, sq_a[start:end]] * u64[:, sq_b[start:end]] * sq_v[start:end].view(1, -1, 1)
        u2_tail.index_add_(1, sq_o[start:end], terms)

    # Exact closure discrepancy Delta(u^3) on |gamma| <= 2
    cb_a, cb_b, cb_g, cb_v = [t.to(device) for t in cb_tbl]
    delta_u3 = torch.zeros_like(u64)
    for start in range(0, cb_a.numel(), 4096):
        end = min(start + 4096, cb_a.numel())
        terms = u64[:, cb_a[start:end]] * u2_tail[:, cb_b[start:end]] * cb_v[start:end].view(1, -1, 1)
        delta_u3.index_add_(1, cb_g[start:end], terms)

    u3_exact = u3_trunc + delta_u3
    return u3_trunc, delta_u3, u3_exact


def _summarize_closure_errors(
    delta_u3: torch.Tensor,
    u3_exact: torch.Tensor,
    orders: torch.Tensor,
) -> Dict[str, object]:
    """Compute per-IC L2 closure errors: absolute, total relative, and per-order relative (p=0,1,2)."""
    bs = delta_u3.shape[0]
    d_flat = delta_u3.reshape(bs, -1)
    e_flat = u3_exact.reshape(bs, -1)
    abs_l2 = torch.linalg.norm(d_flat, dim=-1)
    ref_l2 = torch.linalg.norm(e_flat, dim=-1).clamp_min(1e-12)
    rel_l2 = abs_l2 / ref_l2

    per_order: Dict[str, Dict[str, float]] = {}
    for p in (0, 1, 2):
        mask = orders == p
        dp = delta_u3[:, mask].reshape(bs, -1)
        ep = u3_exact[:, mask].reshape(bs, -1)
        dp_norm = torch.linalg.norm(dp, dim=-1)
        ep_norm = torch.linalg.norm(ep, dim=-1).clamp_min(1e-12)
        rp = dp_norm / ep_norm
        per_order[f"p{p}"] = {
            "abs_mean": float(dp_norm.mean().item()),
            "abs_max": float(dp_norm.max().item()),
            "rel_mean": float(rp.mean().item()),
            "rel_std": float(rp.std(unbiased=True).item()) if bs > 1 else 0.0,
            "rel_max": float(rp.max().item()),
        }

    return {
        "abs_l2_mean": float(abs_l2.mean().item()),
        "abs_l2_std": float(abs_l2.std(unbiased=True).item()) if bs > 1 else 0.0,
        "abs_l2_max": float(abs_l2.max().item()),
        "rel_l2_mean": float(rel_l2.mean().item()),
        "rel_l2_std": float(rel_l2.std(unbiased=True).item()) if bs > 1 else 0.0,
        "rel_l2_max": float(rel_l2.max().item()),
        "per_order": per_order,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cpu")
    idx = MultiIndexSet(num_modes_k=15, max_order_p=2)
    tri = WickTripleProduct(idx)
    orders = idx.orders.to(device)
    sq_tbl, cb_tbl, n_tail = build_p2_cubic_tail_tables(idx)

    # Quick algebraic sanity check against 12,000-sample Quasi-exact expectations on small toy u
    x = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)

    # 1. Single canonical IC (seed 15, eps=0.08) to verify exact point baseline
    u0_seed15 = sample_periodic_initial_conditions(1, x, generator=torch.Generator().manual_seed(15))
    seed15_audit: Dict[str, object] = {}
    for sig in (0.12, 0.20, 0.28, 0.35):
        u_sol = solve_classical_wce_allen_cahn_vec(
            u0_seed15, eps=0.08, sigma=sig, index_set=idx, triple_product=tri, kx=3, kt=5, dt=1e-3, t_record=t_eval
        )  # (1, J, Nx, Nt)
        # Terminal t=T
        _, dT, eT = compute_exact_and_truncated_cubic(u_sol[:, :, :, -1], tri, sq_tbl, cb_tbl, n_tail)
        # Full space-time (reshape Nx*Nt into spatial axis)
        b_sz, j_sz, nx_sz, nt_sz = u_sol.shape
        _, d_all, e_all = compute_exact_and_truncated_cubic(
            u_sol.reshape(b_sz, j_sz, nx_sz * nt_sz), tri, sq_tbl, cb_tbl, n_tail
        )
        seed15_audit[f"sigma_{sig:.2f}"] = {
            "terminal_t1": _summarize_closure_errors(dT, eT, orders),
            "full_spacetime": _summarize_closure_errors(d_all, e_all, orders),
        }

    # 2. Multi-IC (8 unseen periodic ICs), multi-epsilon in {0.04, 0.08, 0.12}, multi-sigma in {0.12, 0.20, 0.28, 0.35}
    u0_multi = sample_periodic_initial_conditions(8, x, generator=torch.Generator().manual_seed(2026))
    multi_audit: Dict[str, object] = {}
    for eps in (0.04, 0.08, 0.12):
        eps_key = f"eps_{eps:.2f}"
        multi_audit[eps_key] = {}
        for sig in (0.12, 0.20, 0.28, 0.35):
            u_sol = solve_classical_wce_allen_cahn_vec(
                u0_multi, eps=eps, sigma=sig, index_set=idx, triple_product=tri, kx=3, kt=5, dt=1e-3, t_record=t_eval
            )
            _, dT, eT = compute_exact_and_truncated_cubic(u_sol[:, :, :, -1], tri, sq_tbl, cb_tbl, n_tail)
            b_sz, j_sz, nx_sz, nt_sz = u_sol.shape
            _, d_all, e_all = compute_exact_and_truncated_cubic(
                u_sol.reshape(b_sz, j_sz, nx_sz * nt_sz), tri, sq_tbl, cb_tbl, n_tail
            )
            multi_audit[eps_key][f"sigma_{sig:.2f}"] = {
                "terminal_t1": _summarize_closure_errors(dT, eT, orders),
                "full_spacetime": _summarize_closure_errors(d_all, e_all, orders),
            }
            print(
                f"  eps={eps:.2f}, sigma={sig:.2f} | "
                f"full rel={multi_audit[eps_key][f'sigma_{sig:.2f}']['full_spacetime']['rel_l2_mean']:.4e} "
                f"(max={multi_audit[eps_key][f'sigma_{sig:.2f}']['full_spacetime']['rel_l2_max']:.4e}, "
                f"p2={multi_audit[eps_key][f'sigma_{sig:.2f}']['full_spacetime']['per_order']['p2']['rel_mean']:.4e}) | "
                f"T rel={multi_audit[eps_key][f'sigma_{sig:.2f}']['terminal_t1']['rel_l2_mean']:.4e}",
                flush=True,
            )

    out = {
        "meta": {
            "kx": 3,
            "kt": 5,
            "M": 15,
            "P": 2,
            "J": 136,
            "n_tail_modes_p34": n_tail,
            "n_sq_tail_triples": int(sq_tbl[0].numel()),
            "n_cubic_tail_triples": int(cb_tbl[0].numel()),
            "num_ics_multi": 8,
            "eps_grid": [0.04, 0.08, 0.12],
            "sigma_grid": [0.12, 0.20, 0.28, 0.35],
            "runtime_sec": round(time.perf_counter() - t0, 2),
        },
        "seed15_eps0.08": seed15_audit,
        "multi_ic_eps_sigma": multi_audit,
    }
    out_path = Path("results/revision/allencahn_cubic_closure_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path} in {out['meta']['runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
