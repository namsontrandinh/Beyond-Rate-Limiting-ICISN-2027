# Tóm tắt Giai đoạn B (bản nháp, 30/11/2026, trước khi có dữ liệu PC)

Tham số mô hình $\xi$ là **tạm thời**. Chưa hiệu chỉnh trên dữ liệu Giai đoạn A, nên mọi con số dưới đây chỉ dùng để định hướng, không đưa vào bài.

## 1. Đã cài đặt

- `sim/engine.py`: vòng lặp sự kiện dùng `heapq`; client có timeout và retry; $\lambda$ hiện thực bằng token bucket; $\theta$ được kiểm tra khi lấy việc và quét mỗi 100 ms; ba thứ tự phục vụ FIFO/ORIG/LIFO (hai deque); log đúng schema ở Mục 2.
- Mô hình $\xi$ (`sim/config.py`, `ServiceConfig`):
  - Mỗi task chiếm một trong $m = 100$ luồng, làm `cpu_work` giây-CPU rồi `sleep` 100 ms, và giữ bộ nhớ trong suốt thời gian đó.
  - CPU (2 core) chia đều cho các task đang ở pha CPU (processor sharing). GC làm mỗi đơn vị công việc tốn thêm $h(U_f) = g_0 + \beta\,U_f/(1-U_f)$.
  - $U$ = bộ nhớ sống / heap. $U_f$ là $U$ qua bộ lọc thông thấp bất đối xứng ($\tau_{up} = 2$ s, $\tau_{down} = 10$ s).
- `metrics/core.py`: G, M, $meta(t)$, recovery time, rejection, drop, wasted, độ nhạy. Module đọc được cả log mô phỏng lẫn `events.csv.gz` của JVM (đã thử trên một log JVM thật).
- Controller: `Fixed` (B0, B1, B3, B4, B5 đều là cấu hình cố định), `AIMD` (B2).
- `experiments/`: `calibrate.py` (load test tìm $\mu_0$ và kiểm tiêu chí a/b/c), `sweep.py` (chạy song song, ghi tiếp được khi bị ngắt), `plot_fig1.py`.
- 15 test pytest đều qua. Các test kiểm tra:
  - mọi attempt đi đúng một trong ba đường vòng đời;
  - cùng seed thì log giống hệt nhau;
  - ngữ nghĩa retry và backoff;
  - $\theta$ được tôn trọng;
  - tốc độ token bucket;
  - thứ tự FIFO/ORIG/LIFO;
  - stall của S6;
  - G, M, meta, recovery trên các log viết tay.
- Tốc độ: một episode 300 s mất khoảng 0,6 s trên một core. Quét đầy đủ (55 cấu hình × 6 kịch bản × 20 seed) mất khoảng 30 phút trên 2 core.

## 2. Các lựa chọn [ĐỀ XUẤT] đã chốt tạm

| Mục | Lựa chọn | Lý do |
|---|---|---|
| $\lambda$ | token bucket, độ sâu 0,1 s ($\max(1, 0{,}1\lambda)$ token) | chặn được đợt dồn tải của S6 |
| Drop | client chỉ biết khi tới timeout (`drop_notify=False`) | đúng như mô tả gốc |
| $\Delta T$ | 1 s | AIMD tăng 5% $\mu_0$/s |
| B2 | p95 > $d/2$ thì $\lambda \leftarrow 0{,}7\lambda$, ngược lại $+0{,}05\mu_0$; $\lambda_0 = 1{,}1\mu_0$; kẹp trong $[0{,}1; 1{,}5]\mu_0$ | |
| S2 | 2,0 $\mu_0$ trong 20 s | |
| S3 | "chậm hơn 40%" áp vào **phần sleep** (0,10 → 0,14 s) | Nếu làm CPU chậm 40% thì năng lực còn khoảng 0,71 $\mu_0$, thấp hơn tải nền 0,8 $\mu_0$: đó là quá tải thường, không phải metastable. **Cần chat viết bài xác nhận.** |
| S6 | client dừng gửi 10 s rồi gửi dồn; thời điểm `arrive` là lúc request thực sự tới server | Xử lý được vấn đề $M$ bị thổi phồng đã nêu trước đó. Log JVM cũng đổi sang dùng thời điểm đẩy vào server. |
| Rời rạc hóa $meta$ | lưới cố định các ô rộng $\delta$; $meta(t) = 0$ khi $t < T_m$ | |
| `mem_task_mb` | 1,8 | tính từ layout object trong task của Huang |

## 3. Hiệu chỉnh tạm

Load test cho $\mu_0 = 216$ RPS. Tiêu chí: tải không đổi trong 180 s, ba seed, goodput ≥ 98% tốc độ đến và hàng đợi không tồn đọng.

- **(a) Đạt.** Ở 0,8 $\mu_0$, không trigger, 10/10 seed: G_frac = 1, M = 0.
- **(b) Đạt.** S1 với B0: 10/10 seed kẹt (`healthy_at_end = False`, G_frac ≈ 0,20).
- **(c) Đạt.** Trigger nhỏ thì tự hồi phục. Bảng dưới là tỉ lệ seed còn khỏe ở cuối episode, trên 5 seed:

| biên độ \ thời lượng | 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|
| 1,1 $\mu_0$ | 1,0 | 1,0 | 0,8 | 0,6 |
| 1,2 $\mu_0$ | 1,0 | 1,0 | 0,2 | 0,0 |
| 1,5 $\mu_0$ | 0,8 | 0,0 | 0,0 | 0,0 |

- **(d) Chưa làm.** Cần dữ liệu PC.

## 4. Phát hiện cần chat viết bài quyết định

### 4.1. Với $\delta = 1$ s và $\eta = 0{,}9$, nhãn $meta$ nhấp nháy ngay cả khi hệ thống kẹt hoàn toàn

Tải nền là 0,8 $\mu_0$, cách ngưỡng $\eta\mu_0$ chỉ 0,1 $\mu_0$. Nhiễu Poisson trong ô 1 s là khoảng $\sqrt{0{,}8\mu_0}$ (khoảng 13 RPS khi $\mu_0 = 216$). Kết quả: khoảng 5% số ô vượt ngưỡng điều kiện (i), và một cửa sổ 10 ô hỏng mất khoảng 40% số lần.

Đo trên S1 với B0, 10 seed. Cả 10 seed đều kẹt thật: goodput bằng 0 trong suốt 230 s sau trigger.

| $\eta$ | $\delta$ | tỉ lệ seed bị gán nhãn "hồi phục" | $M$ sau trigger (TB / min) |
|---|---|---|---|
| 0,9 | 1 s | **0,3** | 0,56 / 0,47 |
| 0,9 | 2 s | 0,0 | 0,91 / 0,87 |
| 0,9 | 5 s | 0,0 | 0,96 / 0,96 |
| 1,0 | 1 s | 0,1 | 0,95 / 0,90 |

Đề xuất: $\delta = 5$ s (giữ $T_m = 10$ s), hoặc $\delta = 2$ s. Mức nhiễu phụ thuộc giá trị tuyệt đối của $\mu_0$, nên khi có $\mu_0$ của PC phải kiểm lại. Đây là lý do module có thêm cột `healthy_at_end`. Cột này là nhãn kiểm tra độc lập, **không** thuộc định nghĩa trong bài.

### 4.2. Quét sơ bộ (3 seed): khi cấu hình cố định chạy từ $t = 0$, chỉ $\lambda$ là đủ, $\theta$ và $p$ không thêm gì

Đây là kết quả ngược kỳ vọng cho RQ1, nên ghi rõ ở đây.

| Kịch bản | B0 G_frac | AIMD | $\lambda$-only tốt nhất | đủ 3 biến tốt nhất |
|---|---|---|---|---|
| S1 | 0,21 | 0,95 | 0,98 ($\lambda = 1{,}1$) | 0,98 (giống hệt) |
| S2 | 0,19 | 0,91 | 0,93 | 0,93 |
| S3 | 0,21 | 0,95 | 0,97 ($\lambda = 0{,}9$) | 0,97 |
| S4 | 0,22 | 0,94 | 0,98 | 0,98 |
| S6 | 0,21 | 0,97 | 0,97 | 0,97 |
| S5 (test) | 0,20 | 0,88 | 0,93 | 0,93 |

Lý do: $\lambda \approx \mu_0$ hoạt động như một cơ chế **phòng ngừa**. Nó chặn phần tải vượt trong lúc trigger, nên hàng đợi không bao giờ hình thành, và $\theta$, $p$ không có dịp phát huy tác dụng.

$\theta$ và $p$ chỉ có tác dụng khi $\lambda$ đặt sai (quá cao). Ví dụ ở S3 với $\lambda = 1{,}1$: FIFO đạt 0,74, ORIG 0,87, LIFO 0,96. Ở S5 với $\lambda = \infty$: $\theta = d/2$ đạt 0,85, còn $\theta = \infty$ chỉ 0,20.

Ngoài ra, trong mô hình này **$\theta$ đi cùng FIFO không giúp thoát kẹt**. Bộ nhớ bị giữ bởi 100 task đang chạy, không phải bởi hàng đợi. Drop bớt hàng đợi thì 100 luồng vẫn đầy. Điều này đúng với code Huang, nhưng cần đối chiếu lại khi có dữ liệu PC.

### 4.3. Thí nghiệm thăm dò: bật điều khiển ở $t = 90$ s, khi hệ thống đã kẹt (bài toán "thoát" thay vì "phòng ngừa")

Đây **không** thuộc giao thức trong bài. Số liệu: G_frac trung bình, 3 seed. Mức trần thực tế là khoảng 0,92.

- **S1:**
  - Chỉ $\lambda$ (FIFO, $\theta = \infty$): tốt nhất 0,36 ở $\lambda = 0{,}3$. Mọi mức $\lambda \ge 0{,}5$ cho 0,20–0,30, tức vẫn kẹt.
  - Đủ 3 biến: 0,79–0,82, ví dụ $\lambda = 0{,}7$, $\theta = 0{,}5d$, LIFO hoặc ORIG.
- **S4:**
  - Chỉ $\lambda$: 0,22–0,23.
  - $\theta = d/2$ với mọi $p$ và $\lambda \ge 0{,}9$: 0,84.

Như vậy RQ1 chỉ có câu trả lời đáng nói khi đặt bài toán theo hướng "thoát khỏi trạng thái đã kẹt": hoặc điều khiển được bật sau khi đã kẹt, hoặc so sánh các policy thích nghi. Đây là quyết định về giao thức thí nghiệm, nên mình **không tự đổi**. Code đã có sẵn wrapper `controllers.Delayed` để chạy nếu chat viết bài chọn hướng này.

## 5. File

- `results/prelim/sweep_prelim.csv`: quét 3 seed, gồm 54 cấu hình cố định và AIMD.
- `figures/fig1_stuck_s1.pdf`: bản nháp Hình 1 (S1 với B0, seed 1).
- `results/calibration.json`: $\mu_0$ tạm.

## 6. Bổ sung tối 30/11

### 6.1. Kết luận RQ1 phụ thuộc vào cách hiện thực $\lambda$

Spec cho phép chọn giữa sliding window 1 s và token bucket. Mình chạy lại quét sơ bộ (3 seed) với token bucket sâu **1 s**, tức gần tương đương sliding window 1 s:

| Kịch bản | $\lambda$-only tốt nhất, bucket 0,1 s | 3 biến tốt nhất, bucket 0,1 s | $\lambda$-only tốt nhất, bucket 1 s | 3 biến tốt nhất, bucket 1 s | AIMD, bucket 1 s |
|---|---|---|---|---|---|
| S1 | 0,98 | 0,98 | 0,85 ($\lambda = 0{,}7$) | 0,93 ($\lambda = 0{,}9$, $\theta = d/2$, LIFO) | 0,93 |
| S2 | 0,93 | 0,93 | 0,80 | 0,92 | 0,88 |
| S6 | 0,97 | 0,97 | 0,86 | 0,86 | 0,93 |
| S5 | 0,93 | 0,93 | 0,80 | 0,86 | 0,87 |

Số trong bảng là G_frac.

Với bucket 1 s, $\lambda$ đặt ở 0,9–1,1 $\mu_0$ vẫn cho lọt một đợt khoảng 200–240 request ngay đầu trigger. Mô hình hiện tại đủ "giòn" để chừng đó cũng đẩy hệ thống vào trạng thái kẹt. Hệ quả: $\lambda$-only phải hạ xuống 0,7 và mất khoảng 15% goodput lúc bình thường. $\theta$ và $p$ khi đó bắt đầu có giá trị.

Như vậy **kết luận RQ1 đang phụ thuộc vào một chi tiết hiện thực ([ĐỀ XUẤT]) và vào độ "giòn" của mô hình**. Cả hai phải chốt trước khi chạy quét chính. Độ giòn thì phải hiệu chỉnh theo Hình 4c của Huang và dữ liệu PC.

Bucket nông (0,1 s) còn có một tác dụng phụ: reject nhầm do dao động Poisson ngay cả khi tải nằm dưới $\lambda$. Ví dụ S1 với $\lambda = 1{,}1\mu_0$ có 3% reject.

### 6.2. Với $\kappa = 0{,}5$, hình vùng hồi phục (dạng nhị phân) không phân biệt được các cấu hình

Hai trường hợp đều được tính là "không metastable" theo định nghĩa:
- $\lambda = 0{,}7\mu_0$: hệ thống chủ động cắt bớt tải. Goodput / $\lambda_{orig}$ ≈ 0,87.
- $\lambda = \infty$, $\theta = d/2$, LIFO: hệ thống vẫn ở trạng thái GC suy giảm, nhưng LIFO giữ goodput / $\lambda_{orig}$ ≈ 0,75.

Cả hai đều lớn hơn $\kappa = 0{,}5$. Hệ quả: hình vùng hồi phục theo định nghĩa gốc (`fig_recovery_region_prelim_bucket1.pdf`) toàn ô bằng 1. Hình theo G_frac (`*_G_frac.pdf`) thì phân biệt được.

Đề xuất: hình vùng hồi phục nên tô màu theo G_frac, hoặc theo $M$ cộng thêm G_frac. Chat viết bài cũng cần cân nhắc lại $\kappa$.

### 6.3. Testbed JVM có điều khiển đã viết xong (`jvm_testbed/controlled/`)

- Giữ **nguyên** phần thân task của Huang.
- Đã thêm:
  - client có timeout và retry, mỗi attempt có `request_id` và `attempt_index`;
  - Poisson có seed;
  - token bucket;
  - $\theta$ (kiểm tra khi lấy việc và quét mỗi 100 ms);
  - FIFO/ORIG/LIFO;
  - trigger kiểu spike hoặc stall;
  - log theo schema chung.
- Build bằng `--release 8`.
- Đã chạy thử trên sandbox với JDK 21, Serial GC, 2 CPU, ở 210 RPS, stall 10 s:
  - B0 kẹt: G_frac 0,31, 40% là retry.
  - $\lambda = 230$, $\theta = 0{,}5$ s, LIFO thì khỏe lại: G_frac 0,81, không còn retry storm sau đợt burst.
  - Module metric đọc trực tiếp `events.csv` của JVM.
  - Hình: `results/prelim/jvm_ctl_probe.png`.
- Lưu ý: bản có điều khiển nhẹ hơn bản gốc một chút (không tạo `RuntimeMXBean` cho từng task). Vì vậy **$\mu_0$ của Giai đoạn E phải đo lại bằng load test trên chính bản này**, không lấy lại $\mu_0$ của Giai đoạn A.

## 7. Bổ sung lần 2 (23h, 30/11)

### 7.1. Sửa một lỗi mô hình: 100 luồng chạy "đồng bộ"

Khi so mô phỏng với log JVM (`results/prelim/sim_vs_sandboxjvm.png`), goodput của mô phỏng dao động răng cưa 100/200 mỗi giây. Nguyên nhân: mọi task có cùng `cpu_work`, nên 100 luồng bắt đầu và xong cùng lúc. JVM thật không có hiện tượng này.

Cách sửa: thêm `cpu_cv = 0,5` ([ĐỀ XUẤT]). `cpu_work` giờ là biến ngẫu nhiên phân phối gamma, trung bình vẫn như cũ, và dùng một luồng ngẫu nhiên riêng nên thời điểm đến không đổi giữa các lần chạy. Sau khi sửa:
- $\mu_0$ đo lại được 221 RPS;
- ba tiêu chí (a), (b), (c) vẫn đạt.

### 7.2. Quét sơ bộ chạy lại với `cpu_cv = 0,5` (3 seed). Kết luận cũ chỉ còn đúng một phần

Số trong bảng là G_frac.

| Kịch bản | Bucket 0,1 s: chỉ $\lambda$ | Bucket 0,1 s: 3 biến | Bucket 1 s: chỉ $\lambda$ | Bucket 1 s: 3 biến | Bucket 1 s: AIMD |
|---|---|---|---|---|---|
| S1 | 0,976 | 0,976 (giống hệt) | 0,854 | 0,854 (giống hệt) | **0,936** |
| S2 | 0,916 | 0,916 | 0,798 | **0,918** | 0,875 |
| S3 | 0,974 | 0,974 | 0,854 | 0,854 | **0,934** |
| S4 | 0,984 | 0,984 | 0,854 | 0,895 | **0,932** |
| S6 | 0,968 | 0,970 | 0,855 | **0,970** | 0,939 |
| S5 (test) | 0,916 | 0,916 | 0,798 | 0,840 | **0,873** |

Đọc bảng:
- **Bucket 0,1 s:** $\lambda$ cố định khoảng 0,9 $\mu_0$ là đủ ở mọi kịch bản. B1 trùng với B4.
- **Bucket 1 s:** ba biến chỉ hơn $\lambda$-only rõ ràng ở S2, S6 và S5. Ở S1 và S3 thì hòa. **AIMD, một bộ điều khiển chỉ chỉnh $\lambda$ nhưng có thích nghi, là tốt nhất ở 4/6 kịch bản.**
- Nhận định cho chat viết bài: trong mô hình hiện tại, khả năng *thích nghi theo thời gian* quan trọng hơn việc *có thêm biến* $\theta$ và $p$ khi cấu hình đứng yên.
  - Đây là tin tốt cho RQ3: RL thích nghi có chỗ để thắng.
  - Nhưng RQ1 đang yếu. Khung "cấu hình cố định chỉ $\lambda$ so với cấu hình cố định đủ ba biến" có thể không đủ mạnh để làm luận điểm chính.

### 7.3. Mô phỏng hiện "giòn" hơn JVM

So trên log JVM ở sandbox (JDK 21, không phải cấu hình PC):
- Ở 150 RPS với 5 s stall, JVM hồi phục trong khoảng 10 s, còn mô phỏng mất 50 s trở lên.
- Ở 210 RPS với 10 s stall, cả hai đều kẹt hoặc xả rất chậm. Nhưng năng lực khi suy giảm của JVM là khoảng 220/s, của mô phỏng chỉ khoảng 155/s.

Vì vậy mọi kết luận ở 7.2 phải chạy lại sau khi hiệu chỉnh bằng dữ liệu PC. Script `experiments/fit_xi.py` đã sẵn sàng: dò ngẫu nhiên 5 tham số (`cpu_work`, `gc_base`, `gc_beta`, `tau_up`, `tau_down`) sao cho đường backlog và completions của mô phỏng khớp với các lần chạy Giai đoạn A, có phạt khi kết luận kẹt/hồi phục lệch nhau. Đã thử trên log sandbox: chạy đúng (40 mẫu, 17 s). Kết quả thử này không dùng.

### 7.4. Pipeline Giai đoạn D đã chạy được từ đầu đến cuối

Theo MDP nháp trong bài. Sẽ chỉnh khi có `mdp.md`.

- **`controllers/rl.py`:**
  - 54 action;
  - `Featurizer` 27 chiều: 11 đặc trưng quan sát được, EWMA của chúng, và control hiện tại. **Không** dùng $U$, $U_f$, $h$ vì đó là $\xi$ mà bộ điều khiển không được thấy;
  - `GridBehavior`: làm tròn action về lưới 54, với xác suất $\varepsilon$ thay bằng một action lân cận (khác đúng một tọa độ);
  - `LearnedPolicy`: bọc model đã train thành controller cho mô phỏng.
- **`experiments/collect_data.py`:** 11 behavior gồm các biến thể B1, B2 (ba bộ tham số AIMD), B3, B4. Mỗi episode khoảng 0,3 s. Có báo cáo độ phủ action.
- **`experiments/train_cql.py`:** DiscreteCQL hoặc DiscreteBC của d3rlpy 2.8.1, chạy CPU. Mỗi bước khoảng 9 ms, nên 50k bước mất khoảng 8 phút.
- **`experiments/evaluate.py`:** chạy policy trong vòng lặp mô phỏng, dùng seed riêng, cùng bộ metric với Giai đoạn C.
- Chạy thử với 110 episode, 5k bước:
  - CQL đạt G_frac 0,984 ở S1, 0,967 ở S6, 0,930 ở S5;
  - BC tương đương.
  - Đây chỉ là kiểm tra pipeline, chưa có ý nghĩa khoa học.
- **Độ phủ: 18/54 action chưa bao giờ xuất hiện** khi dùng nhiễu kiểu lân cận. Nếu `mdp.md` giữ không gian 54 action thì cần thêm behavior đa dạng hơn, hoặc nhiễu rộng hơn.
- **B6** (RL chỉ học $\lambda$) chưa cài đặt. Cần biết B6 học trên dữ liệu nào: lọc lại từ cùng dataset, hay thu thập riêng bằng behavior chỉ dùng $\lambda$.
