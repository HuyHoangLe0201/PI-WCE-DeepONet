# PI-WCE-DeepONet

**Physics-Informed Wiener Chaos Operators for Itô Stochastic Partial Differential Equations with Dynamics-Dependent Uncertainty Fidelity**

[![Python >=3.10](https://img.shields.io/badge/python-%3E%3D3.10-blue.svg)](https://www.python.org/)
[![PyTorch >=2.1](https://img.shields.io/badge/PyTorch-%3E%3D2.1-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`pi_wce_deeponet` is a PyTorch library and reproducibility suite for learning parametric solution operators and single-pass statistical moments of semilinear Itô and Stratonovich-converted stochastic partial differential equations (SPDEs) driven by white and multiplicative noise **without Monte Carlo training trajectories**.

## Key Features

- **Zero Simulated SPDE Trajectories for Training (`0 MC Paths`):** Trains directly on the deterministic Itô–Wick Wiener–Chaos propagator PDE system with sparse Feldheim triple-product contractions and block-triangular semi-gradient stabilization.
- **Scale-Invariant Initial-Condition Lifting:** Enforces exact trigonometric interpolant initial conditions at $t = 0$ ($\mathrm{Var}[\hat{u}(x, 0)] \equiv 0$) and $\sigma^{|\bm{\alpha}|}$ scaling across chaos orders.
- **Separable Forward-Mode AD (`torch.func.jvp`):** Decouples trunk differentiation cost from the chaos mode count $J = \binom{M+P}{P}$ ($14.4\times$ faster and $19.7\times$ less Tesla T4 VRAM at $J = 136$, and $29.8\times$ / $28.1\times$ CPU AD speedup in 1D / 2D at $J = 560$ / $136$; full modal assembly remains $\mathcal{O}(B J N_x N_t r)$).
- **Three-Tier Chaos-Decoupled Modified-MLP & Causal Parseval Loss:** Prevents cross-order capacity interference, combinatorial $1/N_p$ gradient dilution, and temporal collocation aliasing.
- **Closed-Form Moments & Lightweight Density Sampling:** Predicts $\mathbb{E}[u]$, $\mathrm{Var}[u]$, and $\mathrm{Cov}(u(x,t), u(x',t))$ in a single AD-free Parseval pass ($220.8\times$ faster than classical WCE on CPU with a $381$-query Burgers break-even, and $8.4\times$ lower OOD $W_1$ than 8k-MC WCE-NO), plus lightweight Gaussian-draw $\bm{\xi} \sim \mathcal{N}(\bm{0}, \bm{I}_M)$ polynomial evaluation for terminal densities and $W_1$.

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

# Closed-form Parseval moments + 500 Gaussian-draw path evaluations (0 MC training paths)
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

### 2D Periodic SPDE & Long-Horizon Markovian Rollout Summary (3 Seeds `42–44`, `0 MC` Training)

| Benchmark / Regime | Method | $\mathrm{RelL}_2(\mathbb{E}[u])$ | $\mathrm{RelL}_2(\mathrm{Var}[u])$ | $W_1(T)$ or $\mathrm{Var}_T$ |
| :--- | :--- | :---: | :---: | :---: |
| 2D Adv.–Diff. (In-Dist / OOD $\sigma=0.35$) | **PI-WCE-DeepONet 2D** | **0.0248 ± 0.0031** / **0.0257 ± 0.0033** | **0.1111 ± 0.0008** / **0.1161 ± 0.0019** | $W_1$: **0.0318** / **0.0346** |
| 2D Adv.–Diff. (OOD $\sigma=0.35$) | WCE-NO (Moment / Modal, 2k MC) | 0.0864 ± 0.0064 / 0.1115 ± 0.0162 | 0.6203 ± 0.0380 / 2.7820 ± 0.1530 | $W_1$: 0.1131 / 0.1357 |
| 2D Allen–Cahn (In-Dist / OOD $\sigma=0.35$) | **PI-WCE-DeepONet 2D** | **0.0141 ± 0.0024** / **0.0163 ± 0.0011** | **0.1183 ± 0.0026** / **0.1275 ± 0.0007** | $W_1$: **0.0165** / **0.0273** |
| 1D Adv.–Diff. Rollout ($T=4, S=4$, OOD) | **PI-WCE v3 Rollout** (Zero Retrain) | **0.0075 ± 0.0019** | **0.0623 ± 0.0223** | $\mathrm{Var}_T$: **0.0586 ± 0.0741** |
| 1D Allen–Cahn Rollout ($T=3, S=3$, ID / OOD) | **PI-WCE v3 Rollout** (Zero Retrain) | **0.0074 ± 0.0003** / **0.0156 ± 0.0026** | **0.0897 ± 0.0061** / **0.0724 ± 0.0068** | $\mathrm{Var}_T$: **0.0300** / **0.0561** |

### Commands

```bash
# 1. Unit tests (WCE algebra, exact modal benchmark, non-asymptotic rate, library API)
python -m pytest -q

# 2. Train PI-WCE-DeepONet v3 (1D Advection-Diffusion, Burgers, Allen-Cahn; 3 seeds)
python -m experiments.run_kaggle_v3_suite --bench advdiff --seeds 42 43 44
python -m experiments.run_kaggle_v3_suite --bench burgers --seeds 42 43 44 --val-metric physical
python -m experiments.reselect_v3_physical
python -m experiments.run_kaggle_v3_suite --bench allen_cahn --seeds 42 43 44 --val-metric physical

# 3. Baselines, 11-model fairness suite, scaling & break-even benchmarks
python -m experiments.run_advdiff_baselines
python -m experiments.run_ac_baselines
python -m experiments.run_kaggle_10baselines
python -m experiments.update_fig7_with_v3
python -m experiments.benchmark_scaling
python -m experiments.benchmark_breakeven_v3

# 4. 2D periodic SPDEs, Markovian rollout, multi-seed fairness, and Allen-Cahn closure audits
python -m experiments.run_2d_spde_benchmark
python -m experiments.run_2d_allen_cahn_benchmark
python -m experiments.audit_markovian_rollout
python -m experiments.audit_multiseed_fairness
python -m experiments.audit_allencahn_cubic_closure

# 5. Strengthening, stability, selective-prediction & bound-effectivity audits
python -m experiments.run_jcp_strengthen_v6
python -m experiments.run_jcp_strengthen_v7
python -m experiments.run_jcp_strengthen_v8
python -m experiments.run_jcp_strengthen_v9
python -m experiments.run_prof_lin_audit_checks
python -m experiments.run_prof_lin_v34_audits
python -m experiments.run_prof_lin_v34_training

# 6. Regenerate publication figures (written to paper/figures/ locally by default)
python -m experiments.generate_architecture_figure
python -m experiments.generate_positioning_mechanism_figures
python -m experiments.generate_paper_figures
python -m experiments.plot_10baselines_figure
python -m experiments.plot_spde_2d_figure
python -m experiments.plot_allencahn_closure_scaling
```

### Archived Results & Artifact Map

- `results/q1/q1_tables.tex`: Canonical multi-seed 1D summary tables.
- `results/revision/`: Canonical JSON outputs for the 2D SPDE suites (`spde_2d_benchmark.json`, `spde_2d_allen_cahn.json`), Markovian rollout (`markovian_rollout_audit.json`), multi-seed matched-epoch fairness (`multiseed_fairness_audit.json`), cubic closure scaling (`allencahn_cubic_closure_audit.json`), broad OOD diagnostics (`broad_operator_generalization.json`), covariance Frobenius errors (`table25_cov_frob.json`), stability/selective-prediction/bound-effectivity audits (`jcp_strengthen_v6.json` through `jcp_strengthen_v9.json`, `prof_lin_audit_checks.json`), and controlled v34 audit/training suites (`prof_lin_v34_audits.json`, `prof_lin_v34_training.json`).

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
└── results/                  # Canonical multi-seed JSON summaries & LaTeX tables
```

## Citation

If you use this library or benchmark suite in your research, please cite:

```bibtex
@article{le2026piwcedeeponet,
  title={Physics-Informed Wiener Chaos Operators for It{\^o} Stochastic Partial Differential Equations with Dynamics-Dependent Uncertainty Fidelity},
  author={Le, Huy Hoang and Nguyen, Kim-Anh and Lin, Guang},
  year={2026},
  url={https://github.com/HuyHoangLe0201/PI-WCE-DeepONet}
}
```
