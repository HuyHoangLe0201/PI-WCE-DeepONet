# Báo cáo Kết quả Thực nghiệm JCP (Q1) — PI-WCE-DeepONet

- **Phần cứng:** Kaggle Tesla T4 GPU (CUDA), chạy lặp trên 3 random seeds (`42, 43, 44`)
- **Kiểm thử tự động:** `pytest tests/ -v` — **8/8 passed** (`6.26s`)
- **Dữ liệu số & bảng LaTeX:** [q1_summary.json](file:///d:/bách%20khoa%20Đà%20Nẵng/nghiencuukhoahoc/baotri/ML/gap_1_pi_wce_deeponet/results/q1/q1_summary.json), [q1_tables.tex](file:///d:/bách%20khoa%20Đà%20Nẵng/nghiencuukhoahoc/baotri/ML/gap_1_pi_wce_deeponet/results/q1/q1_tables.tex)
- **Gói kết quả nâng cấp (Parseval + Orth-Embed + $K_t$ Convergence):** `results/kaggle_jcp_upgrade/`

## Tóm tắt Kết luận Thực nghiệm Chính
1. **Độ khả mở tính toán & bộ nhớ (`Table 3`, `Fig. 5`):** Ở $J=136$ mode WCE ($M=15, P=2$), `Separable Trunk (jvp + einsum)` nhanh hơn **14.4x** (`33.8 ms` vs `488.3 ms`) và giảm **19.7x VRAM** (`164 MB` vs `3,233 MB`) so với monolithic reverse-mode AD.
2. **Stochastic Burgers ($M=15, J=136$, `Table 2`, `Fig. 3`):**
   - **In-Distribution ($\nu=0.04, \sigma=0.15$):** `PI-WCE-DeepONet (Parseval + Orth, 0 MC)` đạt `RelL2(E[u]) = 0.0780 ± 0.0504`, `RelL2(Var[u]) = 0.5136 ± 0.1938`, `W1 = 0.0789 ± 0.0766` — vượt cả `WCE-NO` có giám sát (`8,000` quỹ đạo MC, `RelL2(Var[u]) = 0.6853 ± 0.2955`) ngay trên miền nội suy.
   - **OOD High-Noise ($\nu=0.03, \sigma=0.30$):** Dẫn đầu tuyệt đối trên cả 3 chỉ số (`RelL2(E[u]) = 0.0922 ± 0.0538`, `RelL2(Var[u]) = 0.5573 ± 0.1057`, `W1 = 0.0871 ± 0.0573`), giảm 2.3x sai số $W_1$ so với `WCE-NO` (`0.1999 ± 0.0366`) và 6.7x so với `Pathwise KL-PI-DeepONet` (`0.5817`), tăng tốc suy luận **>210x** trên GPU.
3. **Stochastic Allen–Cahn ($u - u^3$, $M=15, J=136$, `Table 2 & Table 5`, `Fig. 4 & Fig. 6b`):**
   - `Mean-Pool` ưu tiên mode kỳ vọng (`RelL2(E[u]) = 0.0367 ± 0.0137` In-Dist, `0.0538 ± 0.0501` OOD; `W1 = 0.0249–0.0407`) nhưng dừng ở phương sai `0.3788 ± 0.0040` do pha loãng gradient $1/N_2 = 1/120$.
   - `Parseval + Orth-Embed + Triangular Stop-Gradient` kéo sai số phương sai xuống **`0.2413 ± 0.0491` (In-Dist)** và **`0.2030 ± 0.0605` (OOD)** (giảm >36%).
   - **Điểm tối ưu hội tụ $K_t = 3$ ($M=9, J=55 < r=128$, `Table 5`):** Đạt đồng thời `RelL2(E[u]) = 0.0356`, `W1 = 0.0216` và **`RelL2(Var[u]) = 0.1930`** — tiệm cận sát ngưỡng cắt cụt lý thuyết của bộ giải WCE cổ điển (`0.1822`, chênh lệch chỉ `1.08%`) chỉ sau `237s` huấn luyện không nhãn.
4. **Ablation độ cứng thang bậc tiệm cận (`Table 4`, `Fig. 6a`):** Lifted Spectral IC + $\sigma^{|\alpha|}$ scaling triệt tiêu hoàn toàn hiện tượng sụp đổ phương sai (`2.7780` ở `Soft IC Only` xuống `0.0960`, cải thiện **28.9x**).
