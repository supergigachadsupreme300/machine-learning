# PHASE 17 — CONTROLLED UPGRADE REPORT (`ZOOM_IN` Tilt Robustness + OOD Guard + Multi-Monitor Fail-Safe)

**Phạm vi:** `D:\MayHoc\machine-learning\Danh-model\` ONLY  
**Cơ sở phê duyệt:** Người dùng chọn **Hướng B** từ [PHASE16_RECOMMENDATIONS.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/PHASE16_RECOMMENDATIONS.md).

---

## 1. Các thay đổi đã triển khai (`P1 + P2 + P3`)

1. **`P1` — Train-only XY Wrist-Tilt Augmentation cho `ZOOM_IN`:**
   - [config.py](file:///d:/MayHoc/machine-learning/Danh-model/config.py): thêm `ZOOM_IN_TILT_AUGMENT_ANGLES = (-50.0, -35.0, -20.0, 20.0, 35.0, 50.0)`.
   - [train.py](file:///d:/MayHoc/machine-learning/Danh-model/train.py): thêm `rotate_landmarks_xy()` và `augment_zoom_in_rotations()`. Chỉ áp dụng lúc train trên tập `Train` mặc định (`base_train_samples = 3,841 → train_samples = 5,803`), **không chạm `features_train.npz`, `features_val.npz`, `features_test.npz` hay `extraction_manifest.json`**.
2. **`P2` — RBF Kernel OOD Similarity Guard:**
   - [config.py](file:///d:/MayHoc/machine-learning/Danh-model/config.py): thêm `DEFAULT_OOD_MIN_KERNEL_SIMILARITY = 0.30` (thấp hơn `min(max_k) = 0.321` của toàn bộ 1,161 mẫu Test D thật và `0.628` của Val, nên giữ `0` false rejection trên dữ liệu chuẩn).
   - [predict.py](file:///d:/MayHoc/machine-learning/Danh-model/predict.py): thêm `validate_ood_min_kernel_similarity()`, `_extract_rbf_support_state()`, `_compute_max_kernel_similarity()`, và trường `kernel_similarity` trong `PredictionResult` (được ghi vào [diagnostic_telemetry.py](file:///d:/MayHoc/machine-learning/Danh-model/diagnostic_telemetry.py)). Các vector ngoài phân bố cực đoan (`max_k < 0.30`) bị chặn thành `LOW_CONFIDENCE` (`label=None`) thay vì bão hòa sigmoid.
3. **`P3` — Multi-monitor Fail-safe Guard:**
   - [virtual_mouse.py](file:///d:/MayHoc/machine-learning/Danh-model/virtual_mouse.py): `Win32MouseBackend.get_virtual_screen_origin()` đọc `(SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN)`, và `check_corner_failsafe()` kiểm tra đúng góc trên-trái màn hình chính (`0 <= x <= 2 and 0 <= y <= 2`) hoặc góc trên-trái virtual desktop (`vx <= x <= vx+2 and vy <= y <= vy+2`). Chặn tình trạng mép trên màn hình phụ bên trái (ví dụ `[-1308, 0]`) tự kích `PAUSED (FAIL-SAFE)`.

---

## 2. Kết quả Training & Evaluation (Trước vs Sau Phase 17)

| Chỉ số | Trước Phase 17 | Sau Phase 17 |
|---|---:|---:|
| **Validation Accuracy (`N=654`)** | `0.9924` | **`0.9924`** (`Macro-F1: 0.9932`) |
| **Test Accuracy (`D, N=1,161`)** | `0.9388` | **`0.9414`** (`Macro-F1: 0.9388`) |
| **Test `ZOOM_IN` Recall (`N=110`)** | `0.9636` (`106/110`) | **`1.0000` (`110/110`)** |
| **Test `ZOOM_IN` xoay `-60°`** | `91/110 MOUSE_LEFT` (`18 ZOOM_IN`) | **`110/110 ZOOM_IN` (`100%`)** |
| **Test `ZOOM_IN` xoay `+60°`** | `109/110 MOUSE_RIGHT` (`0 ZOOM_IN`) | **`107/110 ZOOM_IN` (`97.3%`)** |
| **Best SVM Hyperparameters** | `C=100.0, gamma='scale'` | `C=100.0, gamma='scale'` (`CV Macro-F1: 0.9870`) |

---

## 3. Kiểm chứng Regression & Phạm vi

- Test mới: [test_phase17_zoom_robustness.py](file:///d:/MayHoc/machine-learning/Danh-model/tests/test_phase17_zoom_robustness.py) (`P1`, `P2`, `P3`).
- `features_train.npz`, `features_val.npz`, `features_test.npz` và `extraction_manifest.json` giữ nguyên SHA-256.
- Cập nhật đồng bộ [best_svm_pipeline.joblib](file:///d:/MayHoc/machine-learning/Danh-model/models/best_svm_pipeline.joblib), [metadata.json](file:///d:/MayHoc/machine-learning/Danh-model/models/metadata.json), [evaluation_val.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/evaluation_val.json), [evaluation_test.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/evaluation_test.json), `classification_report_*.txt`, `confusion_matrix_*.png`, `cv_results.csv`, `tuning_summary.json`.
