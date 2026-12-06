# Burgers v3 Controlled CPU Sweep Summary

Controlled 300-epoch CPU comparison (`bs=8`, `val_every=50`, `threads=6`, `ema_decay=0.0`, full width `[256, 256, 256]`, `r=256`, `r0=r1=128`, `ModifiedMLP`).

## Sweep Table

| Run | ValPDE ↓ | Best Ep | ID E_T / V_T | ID E / V | OOD E_T / V_T | OOD E / V | OOD vs WCE (p0 / p1 / p2) | Time (s) |
|---|---:|---:|---|---|---|---|---|---:|
| `base_s42` | 2.5839 | 300 | 0.0957 / 0.3400 | 0.1217 / 0.4032 | 0.1147 / 0.3236 | 0.1330 / 0.4433 | 0.115 / 0.294 / 0.650 | 1328.1 |
| `base_s43` | 2.5995 | 300 | 0.1229 / 0.3340 | 0.1129 / 0.3929 | 0.1213 / 0.3249 | 0.1352 / 0.4439 | 0.121 / 0.315 / 0.676 | 1025.1 |
| **`ft5_s42`** | **2.3935** | 300 | 0.1208 / 0.3690 | 0.1175 / 0.4284 | 0.1226 / 0.3309 | 0.1395 / 0.4571 | 0.122 / 0.313 / 0.648 | 1346.5 |
| `tlift_s42` | 2.6848 | 300 | 0.0922 / 0.3315 | 0.1238 / 0.3973 | 0.1119 / 0.3222 | 0.1362 / 0.4443 | 0.112 / 0.292 / 0.654 | 1966.0 |
| `w331_s42` | 2.8062 | 300 | 0.0933 / 0.3284 | 0.1226 / 0.3962 | 0.1137 / 0.3121 | 0.1342 / 0.4396 | 0.114 / 0.266 / 0.621 | 1958.2 |

## Selection Decision & Rationale

- **Measured Seed Noise (`base_s42` vs `base_s43`):** $|2.5839 - 2.5995| / 2.5839 = 0.60\%$.
- **Qualification (`> 5%` relative improvement over `base_s42`):** Only **`ft5`** (`num_fourier_t = 5`) qualified with `-7.37%` lower label-free validation PDE residual (`2.3935` vs `2.5839`), beating `max(5%, 0.60%) = 5%` by >12x the seed noise. Neither `tlift` (`+3.90%`) nor `w331` (`+8.60%`) improved over `base`, so no `combo` run was needed.
- **Physical Interpretation:** Burgers space-time forcing uses $K_t = 5$ temporal cosine basis modes ($0, \pi t, 2\pi t, 3\pi t, 4\pi t$). Expanding `num_fourier_t` from `3` to `5` covers the full forcing frequency spectrum, reducing PDE approximation residual across the 101-point validation grid.
- **Safety Check on OOD Metrics:** `ft5_s42` OOD `rel_l2_mean_T` (`0.1226` vs `0.1147`, `+6.89%`) and `rel_l2_var_T` (`0.3309` vs `0.3236`, `+2.26%`) are both well within the `+10%` safety tolerance.
- **Chosen Final Configuration (`configs/burgers_v3.yaml`):** Adopt `ft5` (`model.num_fourier_t = 5`) plus `training.ema_decay = 0.999` (label-free validation chooses strictly between raw and EMA weights).
