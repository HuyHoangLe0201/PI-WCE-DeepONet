"""Export mathematical curves & WCE coupling tables and compile standalone TikZ Positioning (Fig. 1) & Mechanism (Fig. 3) figures."""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import fitz
import numpy as np
import torch

from src.solvers import sample_periodic_initial_conditions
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
        vals = [f"{item:.6g}" if isinstance(item, float) else str(item) for item in row]
        lines.append("\t".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_figure_data(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample smooth periodic initial conditions u0^(1..3)(x)
    x_grid = torch.linspace(0.0, 1.0, 65)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    u0_samps = sample_periodic_initial_conditions(3, x_grid, generator=gen).numpy()
    _export_tsv(
        data_dir / "pos_u0.tsv",
        ["x", "u1", "u2", "u3"],
        [
            [float(x_grid[i]), float(u0_samps[0, i]), float(u0_samps[1, i]), float(u0_samps[2, i])]
            for i in range(65)
        ],
    )

    # 2. Conceptual Brownian forcing W(t), singular burst indicator dW/dt, and rough SPDE probe paths
    rng = np.random.default_rng(7)
    n_b = 128
    t_b = np.linspace(0.0, 1.0, n_b + 1)
    dt_b = 1.0 / n_b
    dw = rng.normal(0.0, math.sqrt(dt_b), size=n_b)
    w_path = np.concatenate([[0.0], np.cumsum(dw)])
    w_dot_scaled = np.concatenate([[0.0], dw / dt_b * 0.04])

    # Three rough SPDE sample trajectories starting from common u0(x*) = 0.85
    base = 0.85 * np.exp(-0.35 * t_b) + 0.18 * np.sin(math.pi * t_b)
    noise_paths = []
    for _ in range(3):
        dw_s = rng.normal(0.0, math.sqrt(dt_b), size=n_b)
        b_s = np.concatenate([[0.0], np.cumsum(dw_s)])
        noise_paths.append(base + 0.34 * b_s)

    _export_tsv(
        data_dir / "pos_brownian.tsv",
        ["t", "w", "wdot", "p1", "p2", "p3"],
        [
            [
                float(t_b[i]),
                float(w_path[i]),
                float(w_dot_scaled[i]),
                float(noise_paths[0][i]),
                float(noise_paths[1][i]),
                float(noise_paths[2][i]),
            ]
            for i in range(n_b + 1)
        ],
    )

    # 3. Exact J=15 (M=4, P=2) WCE coupling structure (Ito sub-diagonal + Feldheim triads)
    idx4 = MultiIndexSet(4, 2)
    wtp4 = WickTripleProduct(idx4)
    pairs = sorted(
        set(zip(wtp4.idx_b.tolist(), wtp4.idx_c.tolist()))
        | set(zip(wtp4.idx_a.tolist(), wtp4.idx_c.tolist()))
    )
    _export_tsv(data_dir / "mech_triads.tsv", ["col", "row"], [[int(c), int(r)] for c, r in pairs])
    ito_pairs = list(zip(idx4.coupling_source.tolist(), idx4.coupling_target.tolist()))
    _export_tsv(data_dir / "mech_ito.tsv", ["col", "row"], [[int(c), int(r)] for c, r in ito_pairs])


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

    log_path = tex_path.with_suffix(".log")
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else res.stdout
    bad_lines = [
        line.strip()
        for line in log_text.splitlines()
        if "Overfull \\" in line or "LaTeX Warning:" in line
    ]
    if bad_lines:
        raise RuntimeError(f"Warnings/overfull detected in {tex_path}:\n" + "\n".join(bad_lines))

    doc = fitz.open(str(pdf_path))
    if len(doc) != 1:
        raise RuntimeError(f"Expected 1 page for {pdf_path}, got {len(doc)} (check geometry margins)")
    pix = doc[0].get_pixmap(dpi=300)
    png_path = tex_path.with_suffix(".png")
    pix.save(str(png_path))
    doc.close()
    print(f"Compiled {pdf_path} (1 page, 0 warnings/overfull) -> {png_path}")


def main() -> None:
    fig_dir = Path("paper/figures")
    export_figure_data(fig_dir / "data")
    pdflatex = _find_pdflatex()
    for name in ("fig0_positioning.tex", "fig2_mechanism.tex"):
        _compile_standalone_tikz(fig_dir / name, pdflatex)


if __name__ == "__main__":
    main()
