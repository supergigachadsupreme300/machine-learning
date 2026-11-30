# PHASE 18 — CONTROLLED UPGRADE REPORT (`R1` `ZOOM_OUT` Tilt + `R3` EMA FPS + `R4` HUD Feedback)

**Phạm vi:** `D:\MayHoc\machine-learning\Danh-model\` ONLY  
**Cơ sở phê duyệt:** Người dùng chọn **Bước 2** từ [PHASE16_RECOMMENDATIONS.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/PHASE16_RECOMMENDATIONS.md).

---

## 1. Các thay đổi đã triển khai (`R1 + R3 + R4`)

1. **`R1` — Train-only XY Wrist-Tilt Augmentation cho cả `ZOOM_IN` và `ZOOM_OUT`:**
   - [config.py](file:///d:/MayHoc/machine-learning/Danh-model/config.py): thêm `ZOOM_OUT_TILT_AUGMENT_ANGLES = (-45.0, -30.0, -15.0, 15.0, 30.0, 45.0)` bên cạnh `ZOOM_IN_TILT_AUGMENT_ANGLES = (-50.0, -35.0, -20.0, 20.0, 35.0, 50.0)`.
   - [train.py](file:///d:/MayHoc/machine-learning/Danh-model/train.py): hợp nhất logic qua `augment_class_rotations()` (chỉ augment lúc train trên tập `Train`: `base = 3,841 → 8,281` mẫu; giữ nguyên SHA-256 của `features_*.npz` và `extraction_manifest.json`), dùng `joblib.parallel_backend("threading")` cho `GridSearchCV` tránh treo IPC worker `loky` trên Windows.
2. **`R3` — EMA FPS Smoothing trên HUD:**
   - [virtual_mouse.py](file:///d:/MayHoc/machine-learning/Danh-model/virtual_mouse.py): thêm `update_fps_ema(prev_ema, inst_fps, alpha=0.2)` để làm mượt chỉ số FPS hiển thị trên HUD (tránh nhảy giật `24.7 ↔ 47.4 FPS` do nhịp chờ VSYNC webcam 30 Hz), trong khi JSONL telemetry vẫn ghi FPS tức thời từng frame.
3. **`R4` — Hiển thị HUD rõ ràng khi Rate-Limited / Latched / Deadzone:**
   - [virtual_mouse.py](file:///d:/MayHoc/machine-learning/Danh-model/virtual_mouse.py): thêm `format_hud_action_line()` tô màu cảnh báo và ghi rõ ngữ cảnh:
     - `SCROLL_COOLDOWN` → màu vàng hổ phách + `[SCROLL_LEFT/RIGHT firing every 0.15s]`
     - `*_LATCHED` → `(relax/change hand to re-arm)`
     - `MOVE_DEADZONE` → `(move > 3.0px)`
     - Action thực thi thành công → màu xanh lá.

---

## 2. Kết quả Training & Evaluation

- **Best Hyperparameters (`GridSearchCV`):** `C = 100.0`, `gamma = 0.01`, `class_weight = None` (`CV Macro-F1 = 0.9881`).
- **Validation (`N=654`, Subjects A/B/C):** Accuracy **`0.9908`**, Macro-F1 **`0.9918`**, `ZOOM_IN` Recall **`1.0000` (`59/59`)**, `ZOOM_OUT` Recall **`1.0000` (`74/74`)**, `CLICK` F1 **`1.0000`**.
- **Test (`N=1,161`, Subject D):** Accuracy **`0.9388`**, Macro-F1 **`0.9360`**, `ZOOM_IN` `P=0.8943 / R=1.0000 / F1=0.9442`, `ZOOM_OUT` `P=0.9391 / R=1.0000 / F1=0.9686`, `MOUSE_LEFT` `P=1.0000 / R=0.9633`, `SCROLL_LEFT` `P=0.9913 / R=1.0000` — [evaluation_test.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/evaluation_test.json).
- **Khả năng chịu nghiêng cổ tay trên Test D:** Cả `ZOOM_IN` (`-60°..+60°`) lẫn `ZOOM_OUT` (`-60°..+60°`) đều đạt recall `>= 90%` (kiểm chứng trong [test_phase17_zoom_robustness.py](file:///d:/MayHoc/machine-learning/Danh-model/tests/test_phase17_zoom_robustness.py) & [test_phase18_zoom_out_and_hud.py](file:///d:/MayHoc/machine-learning/Danh-model/tests/test_phase18_zoom_out_and_hud.py)).

---

## 3. Kiểm chứng Pytest & Tính toàn vẹn

- Full pytest suite (`python -u -m pytest machine-learning/Danh-model/tests -q -ra --tb=short`): **`246 passed in 67.79s`** (`0` failed).
- `features_train.npz` (`01DF59F0...`), `features_val.npz` (`8D1D61A2...`), `features_test.npz` (`A54EEB34...`) giữ nguyên SHA-256; [best_svm_pipeline.joblib](file:///d:/MayHoc/machine-learning/Danh-model/models/best_svm_pipeline.joblib) (`6A3D6560...`) và [metadata.json](file:///d:/MayHoc/machine-learning/Danh-model/models/metadata.json) (`7EF2F4FE...`) cập nhật đồng bộ.
