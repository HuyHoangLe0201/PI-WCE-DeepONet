# Research Gap 1: Physics-Informed Wiener–Chaos DeepONet (Label-Free) cho SPDE Nhiễu Trắng & Nhiễu Nhân

## 1. Bối cảnh bài toán (Problem Context)

Các phương trình vi phân đạo hàm riêng ngẫu nhiên (**SPDE**) xuất hiện rộng rãi trong mô hình hóa chất lưu nhiễu loạn, truyền dẫn trong môi trường ngẫu nhiên, tài chính và cơ học thống kê. Một lớp bài toán cốt lõi là SPDE chịu tác động của **nhiễu trắng không gian–thời gian (space-time white noise)** hoặc **nhiễu nhân (multiplicative Brownian / white noise)**:

$$
du(x, t) = \mathcal{L}(u; a)\,dt + \mathcal{G}(u; b)\,dW(x, t)
$$

Để giải bài toán học toán tử cho SPDE mà **không cần mô phỏng Monte Carlo lặp lại hàng nghìn lần ở pha suy luận**, người ta kỳ vọng dùng **PI-DeepONet** (huấn luyện dựa trên phần dư vật lý — physics residual, không cần hoặc cần rất ít dữ liệu nhãn). Tuy nhiên, việc áp dụng trực tiếp PI-DeepONet lên dạng pathwise gặp trở ngại toán học căn bản: **quỹ đạo của white noise không nằm trong không gian hàm trơn/liên tục**, làm cho các đạo hàm theo thời gian và không gian trong loss vật lý của PI-DeepONet mất nghĩa hoặc phát nổ về mặt số học.

---

## 2. Hiện trạng nghiên cứu & Đối chiếu các paper liên quan trực tiếp

| Paper / Phương pháp | Cơ chế xử lý ngẫu nhiên | Có cần dữ liệu nhãn SPDE? | Hỗ trợ white noise / multiplicative noise? | Khoảng trống còn lại |
| :--- | :--- | :--- | :--- | :--- |
| **PI-DeepONet chuẩn** & **Sep-PI-DeepONet** (11/2024) | Thường tham số hóa trường ngẫu nhiên trơn qua Karhunen–Loève (KL) cắt cụt | Không (label-free PDE residual) | **Không** (chỉ áp dụng tốt cho hệ tham số ngẫu nhiên trơn, không áp dụng trực tiếp cho space-time white noise) | Thất bại khi nhiễu là white noise không khả vi theo $t$ hoặc không gian |
| **Expanding the Chaos: Neural Operator for SDEs/SPDEs** (Dai Shi, Lequan Lin, Andi Han et al., ICML 2026, `arXiv:2601.01552`) | Chiếu nhiễu trắng qua **Wiener–Chaos Expansion (WCE)** sử dụng đa thức trực chuẩn Wick–Hermite; học hệ số chaos trong 1 forward pass | **Có (thuần data-driven)** — cần tạo cặp dữ liệu $(W, u)$ từ bộ giải SPDE cổ điển | **Có** | Phụ thuộc hoàn toàn vào bộ giải số truyền thống để sinh dữ liệu train; không tận dụng phương trình PDE propagator tất định của các mode WCE |
| **SDEONet** (*Functional SDE approximation inspired by a deep operator network* — Eigel & Miranda) | Lấy cảm hứng từ DeepONet kết hợp Polynomial Chaos Expansion (PCE) cho SDE | **Có (data-driven)** | **Có (cho SDE)** | Mới xử lý SDE hữu hạn chiều theo hướng xấp xỉ dữ liệu, chưa thiết kế hàm mất mát physics-informed không nhãn cho SPDE |
| **Wiener Chaos Expansion based Neural Operator for Singular SPDEs** (WCE-NO) | Kết hợp WCE với FiLM backbone cho singular SPDE (ví dụ $\Phi^4_2$) | **Có (data-driven)** | **Có** | Vẫn yêu cầu tập dữ liệu nghiệm tham chiếu lớn; chi phí sinh dữ liệu với SPDE nhiều chiều rất đắt |
| **DONIS** (IJCAI 2024/2025) & **PAS-Net** (2025/2026) | Importance sampling kép & adaptive scale embeddings cho PI-DeepONet | Không (physics-informed) | Chưa giải quyết cho WCE/white noise | Mới cải thiện tối ưu hóa cho PDE/hệ đa thang đo thông thường |

---

## 3. Phân tích kỹ thuật: Vì sao các phương pháp hiện tại chưa đủ?

1. **Rào cản đạo hàm tự động (AD) trên quỹ đạo thô:** Trong `PI-DeepONet` truyền thống, hàm mất mát tính trực tiếp $\partial_t \hat{u}$ bằng Automatic Differentiation. Với white noise $\dot{W}(t)$, nghiệm $u(x,t)$ chỉ có tính liên tục Hölder (không khả vi theo $t$). Do đó không thể ép residual theo kiểu pathwise trên từng realization của $\dot{W}$.
2. **Khoảng trống giữa WCE cổ điển và Neural Operator vật lý:** Theo định lý Cameron–Martin và khai triển Wiener–Chaos, nghiệm của SPDE tuyến tính/nửa tuyến tính với white noise phân rã thành chuỗi trực giao:
   $$u(x, t, \omega) = \sum_{\alpha \in \mathcal{J}} u_{\alpha}(x, t)\, H_{\alpha}(\xi(\omega))$$
   trong đó $H_{\alpha}$ là đa thức Wick–Hermite, còn **các hệ số $u_\alpha(x, t)$ thỏa mãn một hệ PDE liên kết hoàn toàn tất định (deterministic propagator system)**. Dù `Expanding the Chaos` (`arXiv:2601.01552`) và `WCE-NO` đã đưa WCE vào kiến trúc mạng nơ-ron, các nhóm này **bỏ qua hệ PDE propagator tất định** và vẫn huấn luyện theo kiểu supervised regression trên dữ liệu Monte Carlo.
3. **Chi phí bùng nổ số lượng mode $|\mathcal{J}|$:** Nếu dùng PI-DeepONet thông thường giải đồng thời tất cả các mode $\alpha$ (với bậc chaos $P$ và số cơ sở thời gian/không gian $K$, số mode là $\binom{K+P}{P}$), số lần gọi AD sẽ tăng theo tổ hợp, dẫn đến nghẽn bộ nhớ GPU nếu không có cơ chế tách biến hoặc chia sẻ tham số thông minh (như hướng tiếp cận của `Sep-PI-DeepONet`).

---

## 4. Phát biểu Research Gap & Câu hỏi nghiên cứu

> **Research Gap:** Hiện chưa có khung **Physics-Informed DeepONet (không cần hoặc gần như không cần dữ liệu quỹ đạo SPDE)** có khả năng giải trực tiếp các **SPDE chịu nhiễu trắng không gian–thời gian và nhiễu nhân** thông qua việc nhúng hệ PDE propagator của **Wiener–Chaos Expansion (WCE)** vào toán tử học sâu một cách khả mở theo số lượng mode chaos.

### Các câu hỏi nghiên cứu (Research Questions)
* **RQ1:** Làm thế nào để thiết kế một kiến trúc PI-DeepONet học ánh xạ từ tham số vật lý/điều kiện đầu $(a, u_0)$ sang toàn bộ tập hệ số Wiener–Chaos $\{u_\alpha(x, t)\}_{\alpha \in \mathcal{J}}$ chỉ bằng **physics loss trên hệ propagator tất định** (label-free)?
* **RQ2:** Làm thế nào để kết hợp cơ chế **tách chiều / chia sẻ biểu diễn (lấy cảm hứng từ `Sep-PI-DeepONet`)** và **lấy mẫu trọng tâm theo phân cấp năng lượng chaos (`DONIS`-style sampling)** nhằm tránh bùng nổ chi phí AD khi số mode $|\mathcal{J}|$ tăng?
* **RQ3:** Khi so sánh với hướng data-driven (`Expanding the Chaos`, `SDEONet`) và Monte Carlo cổ điển ở các chế độ **nhiễu nhân mạnh** hoặc **ngoại suy tham số (out-of-parameter generalization)**, phương pháp đề xuất đạt tỷ lệ tăng tốc, độ chính xác thống kê (mean, variance, covariance, higher-order moments) và khả năng tái tạo quỹ đạo như thế nào?
