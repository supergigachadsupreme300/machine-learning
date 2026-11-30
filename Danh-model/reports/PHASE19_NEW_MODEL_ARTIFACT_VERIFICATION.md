> **SUPERSEDED (historical snapshot as of prior 11-class / earlier QA cycle).** Current authoritative state (2026-11-30, 12 classes including `RIGHT_CLICK`, `best_svm_pipeline.joblib` SHA-256 `0a65457419156ecaa6138fb85fd304b03b3989751f6c4d9ce3f02c9285bf367d`): see `PHASE20_LOW_INFO_CLOSURE_REPORT.md` and `PHASE21_RIGHT_CLICK_ACCEPTANCE_REPORT.md`.

# PHASE 19 — NEW MODEL ARTIFACT VERIFICATION (`Danh-model/` ONLY)

**Phạm vi:** Xác minh toàn bộ model artifact hiện hành trong `Danh-model/models/` (không ghi đè hoặc sửa artifact).

---

## 1. Danh tính Artifact hiện hành

| File trong `Danh-model/models/` | Kích thước (bytes) | SHA-256 | Thời điểm ghi |
|---|---:|---|---|
| [best_svm_pipeline.joblib](file:///d:/MayHoc/machine-learning/Danh-model/models/best_svm_pipeline.joblib) | `582,197` | `6A3D6560DBDA5BF24E5254490D202E539EB9B66A30C50A16B73F8723576D4210` | `2026-11-27 16:26:21` |
| [metadata.json](file:///d:/MayHoc/machine-learning/Danh-model/models/metadata.json) | `2,024` | `7EF2F4FE68E08AECC375B21A39F76AF3CFC4A63219488CBD4DFA71883E01BF99` | `2026-11-27 16:26:21` |
| [classes.json](file:///d:/MayHoc/machine-learning/Danh-model/models/classes.json) | `182` | `8422F1B8D4E6CB4F5C06FA13F9E8E891DDC40B2F3DFBE1E062721C386AA872AA` | `2026-11-27 16:26:21` |
| [extraction_manifest.json](file:///d:/MayHoc/machine-learning/Danh-model/models/extraction_manifest.json) | `1,724` | `507220D96FC2B22A310B315A3BA667E0299D903433E319CDF847A9DD20011719` | `2026-11-26 22:03:37` |
| [features_train.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_train.npz) | `870,180` | `01DF59F03E892671A248DE082C2DDD378D5D9B8FF895DFCD5DB4B64F41E4BD93` | `2026-11-26 22:02:57` |
| [features_val.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_val.npz) | `150,781` | `8D1D61A29D8B06A4F51C1F66ED0C83A0E2D1C47CAC4202C92D1AF0255B192CCA` | `2026-11-26 22:03:13` |
| [features_test.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_test.npz) | `263,681` | `A54EEB34C74D7B5DF790D722FCCE4A3A064A948E1748DDC40BB7F10717F8EA3C` | `2026-11-26 22:03:37` |

---

## 2. Xác minh Cấu hình, Metadata & Mapping 11 lớp

- **Model type:** `Pipeline(StandardScaler -> CalibratedClassifierCV[SVC(kernel='rbf'), method='sigmoid', cv=5, ensemble=False])`, `sklearn_version = 1.9.1`, `n_support_vectors_total = 862`.
- **Feature dim & output shape:** `n_features_in_ = 63`, `predict_proba` output shape = **`[1, 11]`**, tổng xác suất = `1.0`.
- **Class mapping (`11` lớp khớp tuyệt đối `config.CLASSES`):**
  `['CLICK', 'MOUSE_DOWN', 'MOUSE_LEFT', 'MOUSE_RIGHT', 'MOUSE_UP', 'SCROLL_DOWN', 'SCROLL_LEFT', 'SCROLL_RIGHT', 'SCROLL_UP', 'ZOOM_IN', 'ZOOM_OUT']`, `pipeline.classes_ = [0..10]`.
- **Training & Augmentation config (`metadata.json`):**
  - `base_train_samples = 3841` (khớp cache gốc & `extraction_manifest.json`), `train_samples = 8281`, `val_samples = 654`.
  - `class_tilt_augment_angles`: `{"ZOOM_IN": [-50.0, -35.0, -20.0, 20.0, 35.0, 50.0], "ZOOM_OUT": [-45.0, -30.0, -15.0, 15.0, 30.0, 45.0]}`.
  - `best_params`: `{"C": 100.0, "gamma": 0.01, "class_weight": null}`, `cv_best_macro_f1 = 0.988137`, `val_accuracy = 0.990826`, `val_macro_f1 = 0.991772`.

---

## 3. Truy vết đường dẫn nạp Model trong LIVE (`virtual_mouse.py`)

Kiểm tra trực tiếp chuỗi nạp artifact từ [virtual_mouse.py](file:///d:/MayHoc/machine-learning/Danh-model/virtual_mouse.py) đến [predict.py](file:///d:/MayHoc/machine-learning/Danh-model/predict.py) và [config.py](file:///d:/MayHoc/machine-learning/Danh-model/config.py):
1. `virtual_mouse.run_virtual_mouse()` gọi `GesturePredictor(confidence_threshold=threshold, running_mode=vision.RunningMode.VIDEO)` (không truyền `model_path` riêng).
2. `GesturePredictor.__init__()` dùng giá trị mặc định:
   - `model_path = BEST_MODEL_FILE` → `MODULE_DIR / "models" / "best_svm_pipeline.joblib"` (`D:\MayHoc\machine-learning\Danh-model\models\best_svm_pipeline.joblib`)
   - `classes_path = CLASSES_FILE` → `D:\MayHoc\machine-learning\Danh-model\models\classes.json`
   - `metadata_path = METADATA_FILE` → `D:\MayHoc\machine-learning\Danh-model\models\metadata.json`
3. Cùng `BEST_MODEL_FILE` này được [evaluate.py](file:///d:/MayHoc/machine-learning/Danh-model/evaluate.py#L177) nạp khi đánh giá `val`/`test`. → **Xác nhận LIVE và Evaluation nạp chính xác cùng một artifact `582,197 bytes` (`SHA-256: 6A3D6560...`).**
