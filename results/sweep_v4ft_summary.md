# Burgers v3 Modal Diagnosis (Phase A) & Converged Fine-Tuning CPU Sweep (Phase B)

## Phase A — Mode-Level Diagnosis (`results/diagnostics/burgers_v3_modes.json`)

- **Residual Consistency (`||R_p|| / ||u_{t,p}||` on Classical WCE dense `dt_rec=0.01`):**
  - **In-Dist (`nu=0.04, sigma=0.15`):** full `[0, 1]` = `2.2337e-02 / 8.6007e-03 / 7.7436e-03` (`p0 / p1 / p2`); interior `t in [0.01, 0.99]` = `3.7136e-03 / 2.4215e-03 / 3.1838e-03`.
  - **OOD (`nu=0.03, sigma=0.30`):** full `[0, 1]` = `1.9178e-02 / 8.1205e-03 / 8.4892e-03` (`p0 / p1 / p2`); interior `t in [0.01, 0.99]` = `3.6830e-03 / 2.8930e-03 / 4.1793e-03`.
  - All orders are well below `0.1`, confirming no formulation mismatch between the solver and loss.
- **Classical-WCE Terminal Variance Share (`Var(T)`):**
  - **In-Dist:** `p1 = 96.3%`, `p2 = 3.7%`.
  - **OOD:** `p1 = 83.9%`, `p2 = 16.1%`.
- **Terminal Amplitude Ratio `||u_nn,p|| / ||u_wce,p||` at `t=T` (seeds `42 / 43 / 44`):**
  - **In-Dist:** `p1 = 0.961 / 0.971 / 0.967`, `p2 = 0.877 / 0.858 / 0.870`.
  - **OOD:** `p1 = 0.961 / 0.969 / 0.963`, `p2 = 0.851 / 0.828 / 0.837`.

## Phase B — Fine-Tuning CPU A/B Sweep (`400` epochs, `lr=2e-4`, `bs=8`, `ema=0`, `seed=42`)

Dev diagnostics use dev IC seed `3030` on `dev_in (nu=0.05, sigma=0.12)` and `dev_edge (nu=0.03, sigma=0.20)`. Test-IC numbers (`TestOOD`) are **reported only** and never used for selection.

| Var | ValPDE ↓ | Ep | `dev_in (V / p1 / p2 / M)` | `dev_edge (V / p1 / p2 / M)` | avg dev `var_T` ↓ | reported only `TestOOD (E_T / V_T)` | Sec |
|---|---:|---:|---|---|---:|---|---:|
| `init` | 0.8089 | 0 | 0.085 / 0.056 / 0.148 / 0.010 | 0.138 / 0.098 / 0.289 / 0.023 | 0.1116 | 0.0073 / 0.1452 | 0.0 |
| `ctrl` | 0.8877 | 400 | 0.061 / 0.047 / 0.122 / 0.008 | 0.109 / 0.090 / 0.268 / 0.021 | 0.0849 | 0.0106 / 0.1077 | 2096.0 |
| `w1x5` | 1.1926 | 400 | 0.044 / 0.033 / 0.091 / 0.008 | 0.083 / 0.087 / 0.216 / 0.020 | 0.0635 | 0.0096 / 0.0692 | 2098.4 |
| `c0` | 0.8015 | 350 | 0.066 / 0.050 / 0.142 / 0.011 | 0.118 / 0.091 / 0.290 / 0.025 | 0.0921 | 0.0108 / 0.1153 | 2390.0 |
| `w2x4` | 0.7249 | 400 | 0.100 / 0.072 / 0.183 / 0.008 | 0.170 / 0.110 / 0.339 / 0.023 | 0.1349 | 0.0126 / 0.1563 | 2429.7 |

### Pre-Registered Decision-Rule Evaluation (vs. `ctrl`)

- **`w1x5` (`order1_weight = 10.0`):** `avg dev var_T` improves by **-25.2%** (`0.0635` vs `0.0849`, PASS), `avg dev mean_T` improves by **-3.5%** (`0.0141` vs `0.0146`, PASS), but unweighted `ValPDE` worsens by **+34.3%** (`1.1926` vs `0.8877`, **FAIL** $> +10\%$). Thus `w1x5` does **not** qualify under the pre-registered rule as written.
- **`c0` (`causal_eps = 0.0`) & `w2x4` (`order2_weight = 2.0`):** both **FAIL** on `avg dev var_T` (`+8.5%` and `+58.8%` vs `ctrl`, respectively).
- **Important Observation (no decision made):** `ctrl` itself improves `avg dev var_T` by **-23.9%** vs `init` (`0.1116 -> 0.0849`) while its unweighted `ValPDE` rises (`0.8089 -> 0.8877`, `+9.7%`). Together with `w1x5` (lowest `avg dev var_T`, highest `ValPDE`) and `w2x4` (lowest `ValPDE`, worst `avg dev var_T`), unweighted `ValPDE` is anti-correlated with dev variance accuracy across these comparisons.

## Allen–Cahn v3 Sanity (`300` epochs, `bs=8`, `val_every=50`, `ema=0`, `seed=42`)

Note: `ac_v2` reuses the v3 trainer (`train_and_eval_allen_cahn_v3`) with v2 YAML settings (`use_modified_mlp=false`, `num_fourier_t=3`, `decoupled_order1_net=false`, `order0_weight=1.0`, `order1_weight=1.0`, `early_t_points=0`), while still inheriting stratified temporal collocation and hierarchy gradient clipping, so it is a controlled architecture/loss comparison rather than the exact v2 training loop.

| Variant | ValPDE ↓ | Ep | In-Dist E / V (E_T / V_T) | In-Dist W1 ↓ | OOD E / V (E_T / V_T) | OOD W1 ↓ | Sec |
|---|---:|---:|---|---:|---|---:|---:|
| `ac_v2` | 0.5090 | 300 | 0.1009 / 0.1885 (0.0725 / 0.0640) | 0.0429 | 0.1197 / 0.2255 (0.1045 / 0.1485) | 0.0612 | 2020.2 |
| `ac_v3` | 0.2662 | 300 | 0.0225 / 0.1321 (0.0289 / 0.0836) | 0.0204 | 0.0301 / 0.1679 (0.0275 / 0.1641) | 0.0234 | 2634.6 |

## Pre-Registered v4 Selection Rule (Recorded 2026-12-04, Pre-GPU)

Before launching or observing any v4 GPU run or test-set evaluation:

1. **Allen–Cahn:** Full 3-seed v3 GPU run (`configs/allen_cahn_v3.yaml`, `6,000` epochs, seeds `42, 43, 44`) replaces v2 based on the 300-epoch CPU no-regression sanity A/B above (`ac_v3` improved `ValPDE` from `0.5090` to `0.2662` and reduced all In-Dist/OOD moment and $W_1$ errors).
2. **Burgers Fine-Tuning (`ft_ctrl` vs. `ft_w1x5`):** Fine-tune from the 3 converged v3 checkpoints (`results/kaggle_v3_final/burgers_v3_s{42,43,44}/checkpoint.pt`, `2,000` epochs, `lr = 2e-4`, `ema_decay = 0.999`, `val_every = 250`) under two variants:
   - `ft_ctrl`: baseline v3 weights (`order1_weight = 2.0`),
   - `ft_w1x5`: boosted order-1 weight (`order1_weight = 10.0`).
   - **Selection Rule:** Between `ft_ctrl` and `ft_w1x5`, the paper's main Burgers row uses whichever achieves the lower 3-seed mean `avg_dev_var_T` (mean of `dev_in` and `dev_edge` terminal variance $L^2$ error vs.\ Classical WCE on the separate dev IC seed `3030`, saved in `burgers_dev_agg.avg_dev_var_T`). If the relative difference between the two variants is within $5\%$, select `ft_ctrl` for simplicity. Both variants and plain v3 are reported in an ablation table, and the paper discloses explicitly that this hyperparameter was selected using a separate dev IC against the Classical-WCE solver diagnostic rather than Monte Carlo data or the test IC.

## Pre-Registered Label-Free Selection-Metric Rule (2026-12-05, Pre-Study)

Before running `experiments/study_val_metrics_cpu.py`:

- Candidate label-free metrics on the fixed 101-point validation batch:
  - **M0 (`sigma_norm`):** $\sum_p \sum_{|\bm{\alpha}|=p} \mathrm{mean}(R^2 / \sigma_b^{2p})$ (current unweighted $\sigma$-normalized Parseval PDE residual).
  - **M1 (`weighted`):** $\sum_p \lambda_p \sum_{|\bm{\alpha}|=p} \mathrm{mean}(R^2 / \sigma_b^{2p})$ with training order weights $(\lambda_0, \lambda_1, \lambda_2) = (10, 2, 0.5)$.
  - **M2 (`physical`):** $\sum_{\bm{\alpha}} \mathrm{mean}(R^2)$ (unrescaled physical Parseval residual $\mathbb{E}\|\mathcal{R}_{M,P}\|_{L^2}^2$).
- **Rule:** Adopt metric $M^* \in \{M_1, M_2\}$ for v4 checkpoint selection if over all evaluated checkpoints:
  1. Spearman $\rho(M^*, \mathrm{avg\_dev\_var\_T}) \ge 0.5$,
  2. Spearman $\rho(M^*, \mathrm{avg\_dev\_mean\_T}) \ge 0.0$, and
  3. $\rho(M^*, \mathrm{avg\_dev\_var\_T}) - \rho(M_0, \mathrm{avg\_dev\_var\_T}) \ge 0.2$.
- If both $M_1$ and $M_2$ qualify, select the one with higher $\rho(\cdot, \mathrm{avg\_dev\_var\_T})$. Otherwise retain $M_0$. All three metrics are logged and saved regardless of outcome.

### Offline Val-Metric Study Outcome (`results/diagnostics/val_metric_study.json`, `N=17`)

| Metric / Component | Spearman $\rho(\cdot, \mathrm{avg\_dev\_var\_T})$ (`ALL`, `N=17`) | Spearman $\rho(\cdot, \mathrm{avg\_dev\_mean\_T})$ (`ALL`, `N=17`) | Spearman $\rho(\cdot, \mathrm{avg\_dev\_var\_T})$ (`s42`, `N=11`) | Rule Outcome |
|---|---:|---:|---:|---|
| `M0_sigma_norm` (`sigma_norm`) | `-0.6113` | `-0.4662` | `-0.7419` | Baseline (anti-correlated) |
| `M1_weighted` (`weighted`) | `+0.6753` | `+0.5670` | `+0.5207` | Qualifies |
| **`M2_physical` (`physical`)** | **`+0.9065`** | **`+0.8327`** | **`+0.9447`** | **SELECTED ($\rho_{\mathrm{var}}$ highest)** |
| `phys_p1` | `+0.8007` | `+0.6285` | `+0.8433` | Diagnostic component |
| `phys_p2` | `-0.6384` | `-0.4982` | `-0.7419` | Diagnostic component |

- **Adopted Selection Metric for v4:** **`physical` ($M_2$)** via `--val-metric physical` across Allen–Cahn v3 and Burgers FT (`ft_ctrl`, `ft_w1x5`), while still tracking and saving `checkpoint_best_{sigma_norm,weighted,physical}.pt` and `dev_metrics_{metric}.json`.
- **v4 `ft_ctrl` vs `ft_w1x5` Comparison:** Remains decided strictly by 3-seed mean `avg_dev_var_T` of `checkpoint.pt` (selected using `--val-metric physical`).

## Pre-Registered Gate for v4 Burgers FT from Final-Epoch Checkpoint (2026-12-05)

- **Baseline (`init_last`):** `burgers_v3_s42/checkpoint_last.pt` (epoch `8,000`, selected by pre-registered `M2`), with `avg_dev_var_T = 0.0458` and `avg_dev_mean_T = 0.0083` from `val_metric_study.json`.
- **Gate Rule:** Retain Burgers fine-tuning in v4 (starting from `checkpoint_last.pt`) **iff** at least one of `ctrl_last` / `w1x5_last` improves `avg_dev_var_T` by $\ge 10\%$ relative vs. `init_last` ($\le 0.0412$) **AND** its `avg_dev_mean_T` does not worsen by $> 10\%$ ($\le 0.0091$).
- **Routing:**
  - If **both** pass $\implies$ keep both variants in v4 (post-GPU `avg_dev_var_T` rule chooses between them).
  - If **only one** passes $\implies$ v4 runs only that passing variant.
  - If **neither** passes $\implies$ drop Burgers fine-tuning from v4 entirely; v4 runs Allen–Cahn v3 only (split across 2×T4).

### CPU A/B Results Starting from `checkpoint_last.pt` (`400` epochs, `lr=2e-4`, `bs=8`, `--val-metric physical`, `ema=0`)

| Var | `ValPDE (phys)` ↓ | Ep | `dev_in (V / p1 / p2 / M)` | `dev_edge (V / p1 / p2 / M)` | `avg dev var_T` ↓ | `avg dev mean_T` ↓ | `TestOOD (E_T / V_T)` *(reported only)* | Sec |
|---|---:|---:|---|---|---:|---:|---|---:|
| `init_last` (`v3_s42_last`) | 0.01282 | 0 | 0.029 / 0.027 / — / 0.004 | 0.062 / — / — / 0.013 | 0.0458 | 0.0083 | 0.0242 / 0.1133 | 0.0 |
| `ctrl_last` | 0.01288 | 400 | 0.034 / 0.031 / 0.076 / 0.003 | 0.069 / 0.079 / 0.202 / 0.013 | 0.0514 | 0.0083 | 0.0210 / 0.0787 | 2572.0 |
| `w1x5_last` | 0.01245 | 400 | 0.025 / 0.022 / 0.061 / 0.003 | 0.064 / 0.077 / 0.166 / 0.013 | 0.0446 | 0.0079 | 0.0214 / 0.0443 | 2475.6 |

- **Literal Gate Verdict vs. `init_last` (`avg_dev_var_T` $\le 0.0412$ AND `avg_dev_mean_T` $\le 0.0091$):**
  - `ctrl_last`: `avg_dev_var_T = 0.0514` (**+12.4%**, worse -> **FAIL**), `avg_dev_mean_T = 0.0083`.
  - `w1x5_last`: `avg_dev_var_T = 0.0446` (**-2.6%**, fails $\ge 10\%$ threshold $0.0412$ -> **FAIL**), `avg_dev_mean_T = 0.0079` (-4.2%).
  - **Outcome:** Neither variant passes the pre-registered $10\%$ gate. Per Step 0/3, **Burgers fine-tuning is dropped from v4**; v4 runs **Allen–Cahn v3 only** (`6,000` epochs, seeds `42, 43, 44`, `--val-metric physical`, split across 2×T4).
