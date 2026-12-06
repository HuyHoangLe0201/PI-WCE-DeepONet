"""Export real data tables and compile native TikZ/PGFPlots Positioning (Fig. 1) & Mechanism (Fig. 3) figures."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import fitz
import numpy as np
import torch

from experiments.benchmark_classical_wce_breakeven import solve_classical_wce_burgers
from experiments.run_10baselines_suite import _normalize_burgers_theta
from experiments.run_kaggle_v3_suite import build_v3_model
from src.solvers import sample_periodic_initial_conditions
from src.utils import load_config
from src.wce import MultiIndexSet, WickTripleProduct


def _find_pdflatex() -> str:
    found = shutil.which("pdflatex")
    if found:
        return found
    win_tex = Path(r"D:\texlive\2026\bin\windows\pdflatex.exe")
    if win_tex.exists():
        return str(win_tex)
    raise FileNotFoundError("pdflatex executable not found on PATH or D:\\texlive\\2026.")


def _export_tsv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    lines = ["\t".join(header)]
    for row in rows:
        vals = []
        for item in row:
            if isinstance(item, float):
                vals.append(f"{item:.6g}")
            else:
                vals.append(str(item))
        lines.append("\t".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _compute_or_load_spectrum() -> dict:
    cache_path = Path("results/diagnostics/mechanism_spectrum_burgers_ood.json")
    ckpt_path = Path("results/kaggle_v3_final/burgers_v3_s42/checkpoint_last.pt")
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    bur_npz = np.load("results/baseline_suite_gpu/responses_burgers.npz")
    u0 = torch.tensor(bur_npz["u0_test"], dtype=torch.float32)
    x = torch.tensor(bur_npz["x_eval"], dtype=torch.float32)
    idx15 = MultiIndexSet(15, 2)
    wtp15 = WickTripleProduct(idx15)
    u_cwce = solve_classical_wce_burgers(u0, 0.03, 0.30, idx15, wtp15, 3, 5, dt=1e-3, t_max=1.0)

    cfg = load_config("configs/burgers_v3.yaml")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = build_v3_model(
        cfg,
        2,
        idx15.features().shape[1],
        idx15.num_indices,
        torch.device("cpu"),
        advdiff_override=False,
    )
    model.load_state_dict(sd)
    model.eval()
    th = _normalize_burgers_theta(torch.tensor([0.03]), torch.tensor([0.30]), cfg["problem"])
    with torch.no_grad():
        u_nn = model(
            u0.unsqueeze(0),
            th,
            x,
            torch.tensor([1.0]),
            idx15.features(),
            return_derivs=False,
            noise_amp=torch.tensor([0.30]),
            chaos_orders=idx15.orders,
        )["u"].squeeze(0)[:, :, -1]

    e_cwce = (u_cwce ** 2).mean(dim=-1).numpy()
    e_nn = (u_nn ** 2).mean(dim=-1).numpy()
    orders = idx15.orders.numpy()

    sorted_cwce, sorted_nn, sorted_ord = [], [], []
    shell_totals = {}
    for p in (0, 1, 2):
        mask = np.where(orders == p)[0]
        order_desc = mask[np.argsort(-e_cwce[mask])]
        sorted_cwce.extend(e_cwce[order_desc].tolist())
        sorted_nn.extend(e_nn[order_desc].tolist())
        sorted_ord.extend([int(p)] * len(order_desc))
        shell_totals[str(p)] = {
            "count": int(len(order_desc)),
            "cwce_sum": float(e_cwce[mask].sum()),
            "v3_sum": float(e_nn[mask].sum()),
        }

    payload = {
        "benchmark": "1D Stochastic Burgers OOD (nu=0.03, sigma=0.30, T=1, seed 2026 IC)",
        "sorted_orders": sorted_ord,
        "cwce_energy": sorted_cwce,
        "v3_energy": sorted_nn,
        "shell_totals": shell_totals,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def export_figure_data(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample periodic initial profiles u0^(1..3)(x)
    x_grid = torch.linspace(0.0, 1.0, 65)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    u0_samps = sample_periodic_initial_conditions(3, x_grid, generator=gen).numpy()
    _export_tsv(
        data_dir / "pos_u0.tsv",
        ["x", "u1", "u2", "u3"],
        [[float(x_grid[i]), float(u0_samps[0, i]), float(u0_samps[1, i]), float(u0_samps[2, i])] for i in range(65)],
    )

    # 2. Rough Brownian path W(t) and finite-dt increment oscillation indicator
    rng = np.random.default_rng(7)
    n_b = 128
    t_b = np.linspace(0.0, 1.0, n_b + 1)
    dt_b = 1.0 / n_b
    dw = rng.normal(0.0, math.sqrt(dt_b), size=n_b)
    w_path = np.concatenate([[0.0], np.cumsum(dw)])
    w_dot_scaled = np.concatenate([[0.0], dw / dt_b * 0.04])  # scaled delta W / dt to visualize non-diff bursts
    _export_tsv(
        data_dir / "pos_brownian.tsv",
        ["t", "w", "wdot"],
        [[float(t_b[i]), float(w_path[i]), float(w_dot_scaled[i])] for i in range(n_b + 1)],
    )

    # 3. Real Burgers OOD (nu=0.03, sigma=0.30) variance slices from responses_burgers.npz
    bur_npz = np.load("results/baseline_suite_gpu/responses_burgers.npz")
    xb = np.append(bur_npz["x_eval"], 1.0)
    def _wrap(arr: np.ndarray) -> np.ndarray:
        return np.append(arr, arr[0])

    ref_v = _wrap(bur_npz["var_ref_T"])
    cwce_v = _wrap(bur_npz["classical_wce__var_T"])
    kl_v = _wrap(bur_npz["kl_pi_deeponet__var_T"])
    wceno_v = _wrap(bur_npz["wce_no__var_T"])
    ours_v = _wrap(bur_npz["pi_wce_ours__var_T"])
    _export_tsv(
        data_dir / "pos_burgers_var.tsv",
        ["x", "ref", "cwce", "kl", "wceno", "ours"],
        [
            [float(xb[i]), float(ref_v[i]), float(cwce_v[i]), float(kl_v[i]), float(wceno_v[i]), float(ours_v[i])]
            for i in range(len(xb))
        ],
    )

    # 4. Quantitative OOD Variance ranking (y=0 worst -> y=10 best)
    m10 = json.loads(Path("results/baseline_suite_gpu/metrics_10baselines.json").read_text(encoding="utf-8"))["burgers"]
    be = json.loads(Path("results/q1/classical_wce_breakeven_v3.json").read_text(encoding="utf-8"))
    order_specs = [
        ("fno_2d", "FNO-2D (MC)"),
        ("vanilla_deeponet", "Vanilla DO (MC)"),
        ("kl_pi_deeponet", "KL-PI (0 MC)"),
        ("meanfield_pi", "Mean-Field (0 MC)"),
        ("sdeonet", "SDEONet (MC)"),
        ("wce_no", "WCE-NO (8k MC)"),
        ("pi_wce_meanpool", "Mean-Pool (0 MC)"),
        ("gpc_deeponet", "gPC (MC)"),
        ("pi_wce_softic", "Soft-IC (0 MC)"),
        ("wce_p1", "Trunc. WCE P=1"),
        ("pi_wce_ours", "PI-WCE v3 (Ours)"),
    ]
    rank_rows = []
    for y_idx, (slug, lbl) in enumerate(order_specs):
        rank_rows.append([y_idx, float(m10[slug]["rel_l2_var"]), lbl])
    _export_tsv(data_dir / "pos_ood_ranking.tsv", ["y", "err", "name"], rank_rows)

    # 5. Amortization curves N_q in [1, 10000]
    cwce_s = float(be["classical_wce_sec_per_query_cpu"])
    ours_s = float(be["pi_wce_v3_infer_sec_per_query_cpu"])
    train_s = float(be["pi_wce_v3_train_sec_tesla_t4"])
    nq_grid = np.logspace(0.0, 4.0, 25)
    _export_tsv(
        data_dir / "pos_amortization.tsv",
        ["nq", "cwce", "ours", "mc3k"],
        [
            [float(nq), float(cwce_s * nq), float(train_s + ours_s * nq), float(15.0 * nq)]
            for nq in nq_grid
        ],
    )

    # 6. Exact J=15 coupling matrix (Ito lower-triangular & Feldheim triad pairs)
    idx4 = MultiIndexSet(4, 2)
    wtp4 = WickTripleProduct(idx4)
    pairs = sorted(set(zip(wtp4.idx_b.tolist(), wtp4.idx_c.tolist())) | set(zip(wtp4.idx_a.tolist(), wtp4.idx_c.tolist())))
    _export_tsv(data_dir / "mech_triads.tsv", ["col", "row"], [[int(c), int(r)] for c, r in pairs])
    ito_pairs = list(zip(idx4.coupling_source.tolist(), idx4.coupling_target.tolist()))
    _export_tsv(data_dir / "mech_ito.tsv", ["col", "row"], [[int(c), int(r)] for c, r in ito_pairs])

    # 7. Scale stiffness curves over sigma in [0.05, 0.30]
    sigs = np.linspace(0.05, 0.30, 30)
    _export_tsv(
        data_dir / "mech_scaling.tsv",
        ["sig", "p0", "p1", "p2", "lifted"],
        [[float(s), 1.0, float(s ** 2), float(s ** 4), 1.0] for s in sigs],
    )

    # 8. Real J=136 Burgers OOD modal spectrum
    spec = _compute_or_load_spectrum()
    c_e = spec["cwce_energy"]
    v_e = spec["v3_energy"]
    ords = spec["sorted_orders"]
    _export_tsv(
        data_dir / "mech_spectrum.tsv",
        ["idx", "cwce", "v3", "ord"],
        [[i, max(float(c_e[i]), 5e-7), max(float(v_e[i]), 5e-7), int(ords[i])] for i in range(len(c_e))],
    )


def _compile_standalone_tikz(tex_path: Path, pdflatex: str) -> None:
    work_dir = tex_path.parent
    res = subprocess.run(
        [pdflatex, "-interaction=nonstopmode", tex_path.name],
        cwd=work_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    pdf_path = tex_path.with_suffix(".pdf")
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"pdflatex failed for {tex_path}:\n{res.stdout[-1500:]}\n{res.stderr}")
    doc = fitz.open(str(pdf_path))
    if len(doc) != 1:
        raise RuntimeError(f"Expected 1 page for {pdf_path}, got {len(doc)} (check geometry margins)")
    pix = doc[0].get_pixmap(dpi=300)
    png_path = tex_path.with_suffix(".png")
    pix.save(str(png_path))
    doc.close()
    print(f"Compiled {pdf_path} and rendered {png_path}")


def main() -> None:
    fig_dir = Path("paper/figures")
    export_figure_data(fig_dir / "data")
    pdflatex = _find_pdflatex()
    for name in ("fig0_positioning.tex", "fig2_mechanism.tex"):
        _compile_standalone_tikz(fig_dir / name, pdflatex)


if __name__ == "__main__":
    main()
