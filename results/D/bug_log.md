# Nhật ký lỗi code bước D (mdp.md mục 6: "nếu phát hiện bug, sửa và chạy lại toàn bộ, ghi rõ")

## D-1 (04/12, phát hiện khi đánh giá validation lần 1)

- **Lỗi:** dưới giao thức E, `controllers.Delayed` chỉ chuyển observation cho bộ điều khiển học được từ $t_{on}$ + 1 s trở đi. Vì vậy EWMA (nửa chu kỳ 3 s và 15 s) của `Featurizer` khởi đầu từ trạng thái kẹt. Trong dataset, EWMA được tính liên tục từ t = 1 s.
  - Ví dụ, với S1 và seed validation 0, ở quyết định đầu tiên: `queue_ew15` = 30,8 khi đánh giá, 13,1 trong dataset.
  - Ngoài ra, bộ điều khiển học được ra quyết định đầu tiên ở $t_{on}$ + 1 s, trễ 1 s so với các cấu hình cố định.
- **Phạm vi:** chỉ ảnh hưởng phần **đánh giá** model dưới giao thức E. Dataset và việc train không bị ảnh hưởng, vì featurizer offline duyệt toàn bộ trace từ t = 1. Baseline B4, B2 và hai pha không dùng EWMA, nên kết quả của chúng không đổi.
- **Sửa:**
  - `Delayed` gọi `inner.observe(t, obs)` trong pha B0.
  - `LearnedPolicy` có `observe` để cập nhật EWMA, và có cờ `first_decision_at_switch = True` để quyết định ngay tại $t_{on}$.
- **Chạy lại:** toàn bộ đánh giá validation của 27 model. Kết quả lần 1 lưu ở `eval_val_models_bugD1.csv` và không dùng.
