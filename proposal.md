# Proposal 1: Physics-Informed Wiener–Chaos DeepONet (PI-WCE-DeepONet) cho SPDE Nhiễu Trắng & Nhiễu Nhân

## 1. Tên đề tài & Đóng góp cốt lõi

* **Tên tiếng Anh:** *PI-WCE-DeepONet: Label-Free Physics-Informed Wiener–Chaos Deep Operator Network for White-Noise and Multiplicative SPDEs*
* **Tên tiếng Việt:** *Mạng Toán tử Sâu Vật lý kết hợp Khai triển Wiener–Chaos (PI-WCE-DeepONet) cho Phương trình Vi phân Đạo hàm riêng Ngẫu nhiên Nhiễu Trắng và Nhiễu Nhân*

### Đóng góp cốt lõi (Core Contributions)
1. **Chuyển hóa bài toán không khả vi sang Physics-Informed hoàn toàn:** Thay vì áp dụng AD trực tiếp lên quỹ đạo nhiễu trắng không khả vi, đề xuất học toán tử sinh **các mode Wiener–Chaos** thông qua hệ PDE propagator tất định (Cameron–Martin / Wick–Hermite propagator), loại bỏ nhu cầu chạy hàng nghìn mô phỏng Monte Carlo để tạo nhãn huấn luyện.
2. **Kiến trúc Multi-Mode Separable PI-DeepONet:** Kết hợp cấu trúc Branch–Trunk tách chiều (kế thừa ưu điểm giảm độ phức tạp của `Sep-PI-DeepONet`) với **embeddings cho chỉ số đa chỉ số (multi-index $\alpha$)**, cho phép một mạng duy nhất xuất ra toàn bộ phân cấp mode $u_\alpha(x, t)$ thay vì phải tạo hàng trăm head độc lập.
3. **Lấy mẫu thích nghi theo năng lượng bậc Chaos (Chaos-Aware Sampling):** Mở rộng ý tưởng importance sampling của `DONIS` sang không gian chỉ số $\alpha$, ưu tiên lấy mẫu và cân bằng trọng số gradient giữa mode bậc 0 (trung bình) và các mode bậc cao (phương sai, bất đối xứng).

---

## 2. Mô hình hóa toán học (Problem Formulation)

Xét lớp SPDE Itô (hoặc Stratonovich quy đổi) trên miền $\Omega \subset \mathbb{R}^d$, $t \in [0, T]$:

$$
du(x, t) = \big[\mathcal{A}(x; \theta)u(x, t) + f(u, x, t)\big]\,dt + \sum_{k=1}^{\infty} \sigma_k(u, x, t)\,dW_k(t), \quad u(x, 0) = u_0(x)
$$

trong đó $\{W_k(t)\}_{k \ge 1}$ là chuỗi chuyển động Brown độc lập (hoặc chiếu Karhunen–Loève / cơ sở trực chuẩn của space-time white noise $W(x, t)$ với hàm cơ sở thời gian–không gian $\{m_i(t)\}$, $\{e_j(x)\}$).

### Khai triển Wiener–Chaos cắt cụt bậc $P$ và $K$ mode nhiễu
Đặt tập đa chỉ số cắt cụt $\mathcal{J}_{K, P} = \{\alpha = (\alpha_1, \dots, \alpha_M) \in \mathbb{N}_0^M : |\alpha| = \sum \alpha_m \le P\}$. Nghiệm $u(x, t, \omega)$ được biểu diễn dưới dạng:

$$
u_{K,P}(x, t, \omega) = \sum_{\alpha \in \mathcal{J}_{K,P}} u_{\alpha}(x, t) \, H_{\alpha}(\boldsymbol{\xi}(\omega))
$$

với $\boldsymbol{\xi}(\omega) \sim \mathcal{N}(0, I_M)$ và $H_\alpha(\boldsymbol{\xi}) = \prod_{m=1}^M \frac{1}{\sqrt{\alpha_m!}} h_{\alpha_m}(\xi_m)$ là đa thức Hermite chuẩn hóa.

### Hệ PDE Propagator tất định
Áp dụng tính trực giao của $\{H_\alpha\}$ và tích Wick / nhân đối xứng với tính chất $dW \leftrightarrow \sum_m m_m(t)\xi_m\,dt$, hệ số $u_\alpha(x, t)$ thỏa mãn hệ PDE liên kết tất định:

$$
\partial_t u_{\alpha}(x, t) = \mathcal{A}(x; \theta)u_{\alpha}(x, t) + \mathcal{F}_{\alpha}\big(\{u_{\beta}\}_{\beta \le \alpha}\big) + \sum_{m=1}^M \sqrt{\alpha_m}\, m_m(t)\, \mathcal{S}_{\alpha - \epsilon_m}\big(\{u_{\gamma}\}\big)
$$

với điều kiện đầu: $u_{\mathbf{0}}(x, 0) = u_0(x)$ và $u_{\alpha}(x, 0) = 0$ với mọi $|\alpha| \ge 1$.

**Mục tiêu toán tử:** Học ánh xạ $\mathcal{G}_{\Phi}: (u_0, \theta) \mapsto \{u_{\alpha}(x, t)\}_{\alpha \in \mathcal{J}_{K,P}}$. Khi suy luận với bất kỳ realization nhiễu mới $\boldsymbol{\xi}(\omega)$, nghiệm quỹ đạo và toàn bộ thống kê giải tích được tái tạo tức thì:
- Trung bình: $\mathbb{E}[u(x, t)] = u_{\mathbf{0}}(x, t)$
- Phương sai: $\mathrm{Var}[u(x, t)] = \sum_{|\alpha| \ge 1} u_{\alpha}(x, t)^2$

---

## 3. Phương pháp & Kiến trúc đề xuất

### Kiến trúc PI-WCE-DeepONet
1. **Branch Network:** Nhận vector mã hóa hàm điều kiện đầu $u_0$ tại các sensor points và vector tham số hệ số vật lý $\theta$ (hệ số khuếch tán, độ lớn nhiễu $\sigma$, hệ số phản ứng), xuất ra vector ẩn $\mathbf{b}(u_0, \theta) \in \mathbb{R}^{r}$.
2. **Separable Trunk Network (kế thừa ý tưởng `Sep-PI-DeepONet`):** Tách tọa độ không gian $x$ và thời gian $t$ thành các sub-MLP 1D nhằm tính nhanh tích outer-product và giảm bộ nhớ AD bậc hai khi tính $\nabla_x^2 u_\alpha$.
3. **Chaos-Index Conditioned Head (FiLM / Tensor Factorized Mode Embedding):** Thay vì xuất $|\mathcal{J}_{K,P}|$ đầu ra rời rạc gây bùng nổ tham số, ta mã hóa đa chỉ số $\alpha$ (ví dụ dùng positional/polynomial encoding của $\alpha$ và bậc $|\alpha|$) thông qua mạng $\mathbf{c}(\alpha) \in \mathbb{R}^r$, rồi tính hợp:
   $$\hat{u}_{\alpha}(x, t; u_0, \theta) = \sum_{j=1}^{r} b_j(u_0, \theta) \, \tau_j(x, t) \, c_j(\alpha)$$
   (hoặc phân rã Tucker/CP bậc thấp để tăng biểu diễn cho bậc cao).

### Hàm mất mát vật lý (Physics-Informed Loss)
Không cần dữ liệu nghiệm Monte Carlo (hoặc chỉ dùng rất ít dữ liệu ở chế độ hybrid):

$$
\mathcal{L}(\Phi) = \lambda_{\text{IC}} \mathcal{L}_{\text{IC}} + \lambda_{\text{BC}} \mathcal{L}_{\text{BC}} + \sum_{p=0}^{P} \lambda_p \, \mathcal{L}_{\text{PDE}}^{(p)}(\Phi)
$$

trong đó $\mathcal{L}_{\text{PDE}}^{(p)}$ là phần dư bình phương trung bình của hệ PDE propagator trên các mode có bậc $|\alpha| = p$.
- **Chaos-Level Weighting & Sampling:** Vì năng lượng các mode giảm nhanh theo bậc $p$, sử dụng trọng số động (NTK-guided hoặc inverse-variance scaling) và lấy mẫu collocation ưu tiên vùng có độ biến thiên lớn của $u_\mathbf{0}$ và các mode bậc 1–2 (kế thừa chiến lược `DONIS`).
- **Tối ưu hóa phân tầng (Curriculum Chaos Training):** Huấn luyện mode bậc $0 \to 1 \to 2 \to \dots \to P$ theo kiểu curriculum hoặc semi-detached coupling ở những epoch đầu để tránh mode bậc cao làm nhiễu gradient của mode bậc 0.

---

## 4. Thiết kế thực nghiệm

### Benchmarks (Phương trình kiểm thử)
1. **1D Stochastic Advection-Diffusion với Multiplicative Noise:** Kiểm chứng giải tích đối chiếu trực tiếp với nghiệm đóng hoặc WCE tham chiếu (so sánh sai số từng mode $u_\alpha$).
2. **1D/2D Stochastic Burgers Equation với Space-Time White Noise:** Hệ phi tuyến mạnh (có tích chập Wick/nonlinear coupling giữa các mode $\mathcal{F}_\alpha$), kiểm tra khả năng xử lý số hạng phi tuyến trong propagator.
3. **Stochastic Allen–Cahn / Reaction-Diffusion Equation:** Hệ có chuyển pha và biên khuếch tán nhạy cảm với biên độ nhiễu $\sigma$.
4. *(Mở rộng)* **2D Stochastic Darcy / Subsurface Flow:** Đầu vào là trường độ thấm ngẫu nhiên kết hợp nguồn nhiễu trắng.

### Baselines so sánh
- **Monte Carlo Finite Difference / Spectral Solver** (chuẩn đối chiếu — Ground Truth, đo tốc độ suy luận speedup).
- **Expanding the Chaos (WCE-NO)** (`arXiv:2601.01021`) & **SDEONet**: so sánh trường hợp thiếu dữ liệu nhãn (zero-shot / low-data regime) và ngoại suy tham số $\theta$ ngoài miền train.
- **Vanilla PI-DeepONet + Karhunen–Loève** (xấp xỉ trơn nhiễu trắng để làm baseline đối chứng cho giới hạn của KL truyền thống).

### Metrics định lượng
- Sai số tương đối $L_2$ của trung bình $\mathbb{E}[u]$, phương sai $\mathrm{Var}[u]$, và hàm hiệp phương sai $\mathrm{Cov}(u(x,t), u(x',t))$.
- Khoảng cách phân phối tại các điểm thăm dò: **Wasserstein-1 distance** và **KL divergence** giữa phân phối dự đoán từ mẫu $\hat{u}_{K,P}$ và Monte Carlo chuẩn.
- Chi phí huấn luyện (GPU-hours, peak VRAM) và **Inference Speedup** (so với solver Monte Carlo 10,000 mẫu).

---

## 5. Ablation Study, Rủi ro kỹ thuật & Phương án giảm thiểu

### Kế hoạch Ablation
1. So sánh **Factorized Chaos Embedding** vs. **Multi-head tách rời** khi tăng $P \in \{1, 2, 3\}$ và $K \in \{4, 8, 16\}$.
2. Đánh giá tác động của **Separable Trunk** (`Sep-PI-DeepONet`-style) đến tốc độ backward AD và VRAM.
3. So sánh **Curriculum Chaos Training + Chaos-Aware Sampling** vs. huấn luyện đồng thời trọng số đều.
4. Thử nghiệm **Label-Free 100%** vs. **Hybrid (thêm 5–10% dữ liệu quỹ đạo thưa)** cho phương trình phi tuyến mạnh (Burgers / Allen–Cahn).

### Rủi ro kỹ thuật & Mitigation
- **Rủi ro 1 — Sai số cắt cụt WCE trong hệ phi tuyến mạnh hoặc thời gian dài:**
  *Giảm thiểu:* Kết hợp cửa sổ thời gian ngắn theo kiểu multi-step / restarting WCE hoặc giới hạn trên bài toán có phổ nhiễu chi phối ở bậc $P \le 3$; phân tích rõ ngưỡng biên độ nhiễu $\sigma$ nơi WCE bậc 2–3 còn hội tụ tốt.
- **Rủi ro 2 — Số hạng tích phi tuyến trong propagator ($u^2, u^3$) làm công thức đối với $\mathcal{F}_\alpha$ phức tạp:**
  *Giảm thiểu:* Tính trước bảng hệ số triple-product Wick–Hermite $C_{\alpha\beta\gamma} = \mathbb{E}[H_\alpha H_\beta H_\gamma]$ dưới dạng tensor thưa (sparse tensor) và vector hóa hoàn toàn phép tính trên PyTorch/JAX.
- **Rủi ro 3 — Gradient giữa mode bậc 0 và bậc cao xung đột:**
  *Giảm thiểu:* Dùng curriculum theo bậc chaos kết hợp chuẩn hóa từng mode theo chuẩn năng lượng $\|u_\alpha\|$.
