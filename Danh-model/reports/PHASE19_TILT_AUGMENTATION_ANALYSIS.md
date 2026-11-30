# PHASE 19 — TILT AUGMENTATION REVIEW (`Danh-model/` ONLY)

**Nguồn kiểm tra:** [train.py](file:///d:/MayHoc/machine-learning/Danh-model/train.py) (`augment_class_rotations`, `rotate_landmarks_xy`), [features_train.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_train.npz), [best_svm_pipeline.joblib](file:///d:/MayHoc/machine-learning/Danh-model/models/best_svm_pipeline.joblib).  
*(Không retrain lại trong Phase 19.)*

---

## 1. Số lượng mẫu, Góc xoay & Tính toàn vẹn Dữ liệu

| Thông số | Giá trị xác minh |
|---|---|
| **Base train samples (`features_train.npz`)** | `3,841` (khớp `extraction_manifest.json`) |
| **Góc xoay `ZOOM_IN`** | `[-50.0, -35.0, -20.0, 20.0, 35.0, 50.0]` (`6` biến thể/mẫu) |
| **`ZOOM_IN` train count** | `327` gốc → `2,289` (`+1,962`) |
| **Góc xoay `ZOOM_OUT`** | `[-45.0, -30.0, -15.0, 15.0, 30.0, 45.0]` (`6` biến thể/mẫu) |
| **`ZOOM_OUT` train count** | `413` gốc → `2,891` (`+2,478`) |
| **Tổng mẫu sau augment** | `8,281` (`3,841 + 1,962 + 2,478`) |
| **Label preservation** | Chỉ nhân bản đúng class ID của lớp đích (`y == zi_id` / `zo_id`) |
| **Feature finiteness & dtype** | `np.all(np.isfinite(X_aug)) == True`, `dtype == float32` |
| **Original data mutated?** | **KHÔNG** (`np.array_equal(X_tr_before, X_tr_after) == True`; `features_train.npz` giữ nguyên SHA-256) |

---

## 2. Đánh giá Overlap giữa Các Lớp & Tác động Lợi / Hại

Đo khoảng cách Euclid ngắn nhất trong không gian `StandardScaler` từ các mẫu augment (`n=1,962 ZOOM_IN`, `n=2,478 ZOOM_OUT`) tới mẫu Train gốc của các lớp khác:

| Từ mẫu augment | Lớp lân cận | Min scaled dist | P5 | Median | Tác động thực tế trên Test D (`N=1,161`) |
|---|---|---:|---:|---:|---|
| **`ZOOM_IN` augment** | `CLICK` | `0.781` | `2.361` | `3.966` | Không giảm recall `ZOOM_IN` (`100%`) |
| **`ZOOM_IN` augment** | `MOUSE_LEFT` | `1.118` | `2.285` | `4.815` | `MOUSE_LEFT` precision tăng **`0.972 → 1.000`** |
| **`ZOOM_IN` augment** | `MOUSE_RIGHT` | `1.744` | `2.556` | `5.022` | `ZOOM_IN` F1 tăng **`0.9217 → 0.9442`** |
| **`ZOOM_IN` augment** | `MOUSE_UP` | `1.527` | `2.192` | `3.802` | `MOUSE_UP → ZOOM_IN` giảm nhẹ (`14 → 13`) |
| **`ZOOM_OUT` augment** | **`CLICK`** | `1.341` | **`1.734`** | **`2.709`** | **Overlap nhẹ**: `CLICK → ZOOM_OUT` tăng `2 → 6` (`CLICK` recall `0.968 → 0.952`, F1 vẫn `0.9714`) |
| **`ZOOM_OUT` augment** | `SCROLL_LEFT` | `2.282` | `3.589` | `7.641` | `SCROLL_LEFT` F1 giữ nguyên **`0.9956`** (`R=1.0000`) |
| **`ZOOM_OUT` augment** | `SCROLL_RIGHT` | `2.657` | `3.541` | `7.814` | `SCROLL_RIGHT` `R=0.9901` (F1 `0.9050`) |

### Kết luận Task D

- **Cải thiện rõ rệt khả năng chống nghiêng cổ tay:** trên Test D, cả `ZOOM_IN` và `ZOOM_OUT` ở các góc xoay `-60°..+60°` đều đạt recall **`>= 90%`** (khắc phục hoàn toàn lỗi sụp độ chính xác sang `MOUSE_LEFT/RIGHT` và `SCROLL_LEFT/RIGHT` khi cổ tay nghiêng).
- **Đánh đổi nhỏ chấp nhận được:** `ZOOM_OUT` xoay ±45° tiến gần cụm `CLICK` (`P5 = 1.734`), làm 6/125 mẫu `CLICK` bị đoán sang `ZOOM_OUT` trên Test D (`CLICK` F1 `0.9798 → 0.9714`) và 1/63 `SCROLL_LEFT` trên Val. Tổng Macro-F1 Test (`0.9360`) giữ cao hơn baseline pre-Phase 17 (`0.9359`). Không cần retrain thêm ở Phase 19 trước khi thu thập kết quả LIVE có nhãn.
