# PI-WCE-DeepONet

**Label-Free Physics-Informed Wiener–Chaos Deep Operator Network for Multiplicative White-Noise SPDEs**

[![Python >=3.10](https://img.shields.io/badge/python-%3E%3D3.10-blue.svg)](https://www.python.org/)
[![PyTorch >=2.1](https://img.shields.io/badge/PyTorch-%3E%3D2.1-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`pi_wce_deeponet` is a PyTorch library and reproducibility suite for learning parametric solution operators and single-pass statistical moments of semilinear Itô and Stratonovich-converted stochastic partial differential equations (SPDEs) driven by white and multiplicative noise **without Monte Carlo training trajectories**.

<p align="center">
  <img src="paper/figures/fig3_burgers_comparison.png" width="90%" alt="PI-WCE-DeepONet Burgers OOD comparison"/>
</p>

## Key Features

- **Zero Simulation Labels (`0 MC Paths`):** Trains directly on the deterministic Cameron–Martin / Wiener–Chaos propagator PDE system with sparse Feldheim triple-product contractions.
- **Scale-Invariant Initial-Condition Lifting:** Enforces exact periodic trigonometric initial conditions at $t = 0$ ($\mathrm{Var}[\hat{u}(x, 0)] \equiv 0$) and $\sigma^{|\bm{\alpha}|}$ scaling across chaos orders.
- **Separable Forward-Mode AD (`torch.func.jvp`):** Decouples trunk differentiation cost from the chaos mode count $J = \binom{M+P}{P}$ ($14.4\times$ faster and $19.7\times$ less Tesla T4 VRAM at $J = 136$).
- **Three-Tier Chaos-Decoupled Modified-MLP & Causal Parseval Loss:** Prevents cross-order capacity interference, combinatorial $1/N_p$ gradient dilution, and temporal collocation aliasing.
- **Single-Pass Analytical UQ & Speedup:** Predicts $\mathbb{E}[u]$, $\mathrm{Var}[u]$, $\mathrm{Cov}(u(x,t), u(x',t))$, and arbitrary pathwise samples in a single AD-free forward pass ($220.8\times$ faster than classical WCE on CPU with a $381$-query break-even, and $8.4\times$ lower OOD $W_1$ than WCE-NO).

---

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/HuyHoangLe0201/PI-WCE-DeepONet.git
```

Or clone the repository for local development and reproducing the paper:

```bash
git clone https://github.com/HuyHoangLe0201/PI-WCE-DeepONet.git
cd PI-WCE-DeepONet
pip install -e ".[dev]"
```

---

## Quickstart: Apply `pi_wce_deeponet` to Your Own SPDE

Use `compute_semilinear_spde_wce_loss` and `predict_moments` to train on any custom 1D periodic semilinear Itô SPDE $du = \mathcal{D}(u, \partial_x u, \partial_{xx} u; \bm{\theta})\,dt + \sigma\,g(u)\,dW(x, t)$:

```python
import torch
import pi_wce_deeponet as piwce

device = piwce.resolve_device()
index_set = piwce.MultiIndexSet(num_modes_k=9, max_order_p=2)  # Kx=3, Kt=3 -> M=9, J=55
triple = piwce.WickTripleProduct(index_set).to(device)
chaos_feats = index_set.features(device=device)

model = piwce.PIWCEDeepONet(
    branch_sensors=64, param_dim=4, chaos_feat_dim=chaos_feats.shape[-1],
    branch_hidden_dims=[128, 128, 128], trunk_hidden_dims=[128, 128, 128],
    chaos_embed_dims=[64, 64], latent_dim_r=128, num_fourier_x=4, num_fourier_t=3,
    max_wce_modes=index_set.num_indices, use_modified_mlp=True,
    decoupled_mean_net=True, mean_latent_dim_r=64,
    decoupled_order1_net=True, order1_latent_dim_r=64,
).to(device)

x_grid = torch.linspace(0.0, 1.0, 65, device=device)[:-1]
t_col = torch.linspace(0.0, 1.0, 24, device=device)
u0 = piwce.sample_periodic_initial_conditions(8, x_grid)
sigma = torch.empty(8, device=device).uniform_(0.05, 0.25)
theta_norm = torch.zeros((8, 4), device=device)

def custom_drift(u_m, ux_m, uxx_m, wtp):
    # Example: du = (-0.5 u_x + 0.05 u_xx + 0.5 * u * (1 - u)) dt + sigma * u * dW
    return -0.5 * ux_m + 0.05 * uxx_m + 0.5 * (u_m - wtp.product(u_m, u_m))

pred = model(
    u0, theta_norm, x_grid, t_col, chaos_feats,
    return_derivs=True, noise_amp=sigma, chaos_orders=index_set.orders,
)
losses = piwce.compute_semilinear_spde_wce_loss(
    pred=pred, drift_modes_fn=custom_drift, sigma=sigma,
    x_grid=x_grid, t_grid=t_col, index_set=index_set,
    num_modes_kx=3, num_modes_kt=3, triple_product=triple,
)
losses["total"].backward()

# Single-pass analytical UQ inference (zero Monte Carlo paths)
uq = piwce.predict_moments(
    model, u0[:1], theta_norm[:1], x_grid, t_col, index_set, sigma[:1],
    compute_cov=True, num_samples=500,
)
print(uq["mean"].shape, uq["var"].shape, uq["cov"].shape)
```

Run the full runnable quickstart script:

```bash
python examples/quickstart_custom_spde.py --epochs 300
```

---

## Reproducing the Paper

### Verified 3-Seed Benchmark Summary (Tesla T4 GPU, `0 MC Training Labels`)

| Benchmark (Regime) | Method | $\mathrm{RelL}_2(\mathbb{E}[u])$ | $\mathrm{RelL}_2(\mathrm{Var}[u])$ | $W_1(T)$ |
| :--- | :--- | :---: | :---: | :---: |
| Advection–Diffusion (Test 0) | **PI-WCE-DeepONet v3** | **0.0054 ± 0.0021** | **0.0405 ± 0.0010** | **0.0064 ± 0.0005** |
| Advection–Diffusion (Test 1) | **PI-WCE-DeepONet v3** | **0.0220 ± 0.0029** | **0.0584 ± 0.0071** | **0.0161 ± 0.0050** |
| Burgers (In-Dist) | **PI-WCE-DeepONet v3 (phys)** | **0.0056 ± 0.0008** | **0.2032 ± 0.0081** | **0.0072 ± 0.0003** |
| Burgers (OOD $\sigma=0.30$) | **PI-WCE-DeepONet v3 (phys)** | 0.0172 ± 0.0033 | **0.2307 ± 0.0072** | 0.0237 ± 0.0028 |
| Burgers (OOD $\sigma=0.30$) | **PI-WCE-DeepONet v3 ($\sigma$-norm)** | **0.0171 ± 0.0027** | 0.2748 ± 0.0012 | **0.0199 ± 0.0010** |
| Burgers (OOD $\sigma=0.30$) | Supervised WCE-NO (8k MC) | 0.1224 ± 0.1105 | 1.0079 ± 0.1763 | 0.1999 ± 0.0366 |
| Allen–Cahn (In-Dist) | **PI-WCE-DeepONet v3** | **0.0037 ± 0.0003** | **0.1043 ± 0.0005** | **0.0052 ± 0.0010** |
| Allen–Cahn (OOD $\sigma=0.28$) | **PI-WCE-DeepONet v3** | **0.0086 ± 0.0019** | **0.0894 ± 0.0016** | **0.0122 ± 0.0018** |

### Commands

```bash
# 1. Unit tests (WCE algebra, exact modal benchmark, library API)
python -m pytest tests -q

# 2. Train PI-WCE-DeepONet v3 (Advection-Diffusion, Burgers, Allen-Cahn; 3 seeds)
python -m experiments.run_kaggle_v3_suite --bench advdiff --seeds 42 43 44
python -m experiments.run_kaggle_v3_suite --bench burgers --seeds 42 43 44 --val-metric physical
python -m experiments.reselect_v3_physical
python -m experiments.run_kaggle_v3_suite --bench allen_cahn --seeds 42 43 44 --val-metric physical

# 3. Baselines, 10-baseline spatial suite, and GPU scaling / break-even benchmarks
python -m experiments.run_advdiff_baselines
python -m experiments.run_ac_baselines
python -m experiments.run_kaggle_10baselines
python -m experiments.update_fig7_with_v3
python -m experiments.benchmark_scaling
python -m experiments.benchmark_breakeven_v3

# 4. Regenerate publication figures (paper/figures/) from canonical JSON & npz results
python -m experiments.generate_architecture_figure
python -m experiments.generate_positioning_mechanism_figures
python -m experiments.generate_paper_figures
python -m experiments.plot_10baselines_figure

# 5. Compile manuscript PDF
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Repository Structure

```text
├── pi_wce_deeponet/          # Public installable Python library namespace
├── src/
│   ├── wce/                  # Orthonormal bases, MultiIndexSet, sparse WickTripleProduct
│   ├── models/               # Separable Modified-MLP PIWCEDeepONet & baseline models
│   ├── training/             # Causal Parseval losses, custom SPDE API, UQ metrics
│   ├── solvers/              # Exact linear WCE & pseudo-spectral Monte Carlo reference solvers
│   └── utils/                # Config loader, device resolution, deterministic seeding
├── configs/                  # YAML experiment configurations (v1, v2, v3)
├── examples/                 # Self-contained custom-SPDE quickstart script
├── experiments/              # Benchmark training, baseline, scaling, and figure scripts
├── tests/                    # Automated unit tests
├── results/                  # Canonical multi-seed JSON summaries & LaTeX tables
└── paper/                    # Complete LaTeX manuscript, bibliography, and publication figures
```

## Citation

If you use this library or benchmark suite in your research, please cite:

```bibtex
@article{le2026piwcedeeponet,
  title={Label-Free Physics-Informed Wiener--Chaos Operator Networks for Multiplicative White-Noise Stochastic Partial Differential Equations},
  author={Le, Huy Hoang},
  year={2026},
  url={https://github.com/HuyHoangLe0201/PI-WCE-DeepONet}
}
```
