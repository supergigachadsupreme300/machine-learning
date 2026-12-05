# Generalization Validation Report — `Danh-model/`

- **Timestamp:** `2026-12-03T11:00:30+07:00`
- **Scope:** `D:\MayHoc\machine-learning\Danh-model\` ONLY (cập nhật hậu retrain đối xứng; không tạo dữ liệu giả, không chia lại test set gốc)
- **Source Revision:** `aa7570c` + uncommitted symmetric-tilt update in `config.py`, `train.py`, `tests/test_phase22_symmetric_click_tilt.py`
- **Model Artifact:** [best_svm_pipeline.joblib](file:///d:/MayHoc/machine-learning/Danh-model/models/best_svm_pipeline.joblib) (`952,029` bytes / `0.9079 MB`)
- **Artifact SHA-256:** `2C52EDF059F538EDC8580EBF8C813B7FFA752D7569A4CEEEF40DBA01ABE65A83`
- **Test Results (`Danh-model/tests/`):** `320 passed, 0 failed, 0 skipped` in `72.95s`
- **Final Verdict:** **PASS WITH WARNINGS** *(Không được tuyên bố model đã tổng quát hóa với mọi người dùng do test chính chỉ có 1 unseen subject D và tổng dataset chỉ có 4 subjects)*

---

## 1. Kiểm tra tính độc lập của Split & Subject Overlap

Kiểm tra trực tiếp [split_dataset.py](file:///d:/MayHoc/machine-learning/Danh-model/split_dataset.py), [dataset.py](file:///d:/MayHoc/machine-learning/Danh-model/dataset.py), và nội dung `subjects` + `paths` trong `features_train.npz`, `features_val.npz`, `features_test.npz`:

| Split | Số mẫu phát hiện tay | Subjects | Số lớp | Overlap với Test `D` |
|---|---:|---|---:|---:|
| `train` | `7,420` (base) / `19,348` (aug) | `A` (`3,552`), `B` (`2,130`), `C` (`1,738`) | `12` | **`0`** subjects, **`0`** base files |
| `val` | `1,463` | `A` (`615`), `B` (`439`), `C` (`409`) | `12` | **`0`** subjects, **`0`** base files |
| `test` | `2,985` | `D` (`2,985`) | `12` | — |

### Phát hiện quan trọng về `Train` vs `Val` (trong nhóm `A/B/C`)

- **Test set (`D`) hoàn toàn độc lập:** `Train+Val` (`A/B/C`) vs `Test` (`D`) có **`0`** trùng lặp subject và **`0`** trùng lặp base image / mirror pair.
- **Tuy nhiên `Train` và `Val` KHÔNG độc lập ở mức session/mirror:** `split_dataset.py` xáo trộn từng file ảnh trong `A/B/C` (`85/15`) mà không gom cặp `<tên>.jpg` và `<tên>_mirror.jpg`. Kiểm tra thực tế cho thấy **`427 / 1,463` (`29.19%`)** mẫu trong `features_val.npz` có bản gốc/bản mirror nằm trong `features_train.npz`, chưa kể các frame liên tiếp cùng phiên thu. Đây là lý do Val Accuracy đạt **`0.9911`** cao hơn đáng kể so với Test Subject D (**`0.9551`**).

---

## 2. Xác minh Anti-Leakage trong Cross-Validation & Augmentation

Kiểm tra [train.py](file:///d:/MayHoc/machine-learning/Danh-model/train.py#L228-L327) (`augment_class_rotations_with_groups()`, `build_grouped_cv_splits()`, `validate_cv_folds_no_group_leakage()`) trên dữ liệu thực tế `features_train.npz`:

- `StandardScaler` nằm bên trong `sklearn.pipeline.Pipeline`, chỉ fit trên từng training fold.
- Tilt augmentation (`CLICK`: `±15/30/45°`, `ZOOM_IN`: `±20/35/50°`, `ZOOM_OUT`: `±15/30/45°`) chỉ áp dụng trên `Train` (`7,420 -> 19,348` mẫu), kế thừa `group_id` của mẫu gốc (`0..7419`) và gắn cờ `is_augmented=True`.
- Kiểm chứng trực tiếp cả `5` fold `StratifiedGroupKFold`:

| Fold | `train_n` (gồm aug) | `val_n` (chỉ base) | `group_overlap` | `aug_in_val` |
|---:|---:|---:|---:|---:|
| Fold 0 | `12,206` | `1,484` | **`0`** | **`0`** |
| Fold 1 | `12,200` | `1,484` | **`0`** | **`0`** |
| Fold 2 | `12,206` | `1,484` | **`0`** | **`0`** |
| Fold 3 | `12,206` | `1,484` | **`0`** | **`0`** |
| Fold 4 | `12,206` | `1,484` | **`0`** | **`0`** |

*(Ghi chú: Trong `Train`, `group_id` phân biệt từng ảnh gốc với 6 bản xoay của nó, nhưng chưa gộp các frame liên tiếp cùng session hay cặp mirror trong `A/B/C` thành 1 group — điểm cần lưu ý khi đánh giá CV nội bộ `0.9887`.)*

---

## 3. Đánh giá khả năng mở rộng sang nhiều Unseen Subjects (LOSO 4-Fold)

Dataset hiện có đúng **4 subjects** (`A=4,167`, `B=2,569`, `C=2,147`, `D=2,985`, tổng `11,868` mẫu phát hiện tay, đủ cả 12 lớp ở mỗi subject). Không có subject thứ 5 (`E`, `F`, ...). Dưới đây là kết quả **Leave-One-Subject-Out (LOSO) 4-fold** in-memory trên cấu hình `SVM-RBF (C=100.0, gamma=0.01, balanced)` với symmetric tilt augmentation (`CLICK`, `ZOOM_IN`, `ZOOM_OUT`) chỉ nằm trong train fold:

| Held-out Subject | Baseline cũ Acc (Macro-F1) | Symmetric Mới Acc (Macro-F1) | `CLICK` F1 | `ZOOM_OUT` F1 | `RIGHT_CLICK` F1 | `CLICK -> ZOOM_OUT` (Cũ -> Mới) |
|---|---:|---:|---:|---:|---:|---|
| **`A`** (`n=4,167`) | `0.9626` (`0.9619`) | `0.9597` (`0.9597`) | `0.9529` | `0.9716` | `0.9971` | `8 -> 7` |
| **`B`** (`n=2,569`) | `0.9724` (`0.9721`) | **`0.9743` (`0.9740`)** | `0.9908` | `0.9891` | `0.9815` | `11 -> 4` |
| **`C`** (`n=2,147`) | `0.9539` (`0.9533`) | **`0.9618` (`0.9612`)** | `0.9918` | `0.9861` | `0.9944` | `9 -> 2` |
| **`D`** (`n=2,985`) | `0.9601` (`0.9610`) | **`0.9625` (`0.9631`)** | `0.9498` | `0.9609` | `1.0000` | `21 -> 15` |
| **Trung bình ± ĐLC** | `0.9622 ± 0.0066` | **`0.9646 ± 0.0057`** (`F1: 0.9645 ± 0.0056`) | — | — | — | **`49 -> 28` (`-42.9%`)** |

*(Lưu ý: Fold held-out `D` ở đây dùng toàn bộ `100%` `A+B+C` (`8,883` base) thay vì `85%` `Train` (`7,420` base) như mô hình ship, nên đạt `0.9601` so với `0.9551` của mô hình ship.)*

---

## 4. Limitations (Giới hạn tổng quát hóa)

1. **Chỉ có 4 người tham gia (`A, B, C, D`), chỉ 1 unseen subject `D` trong benchmark chính:** Không đủ để tuyên bố mô hình tổng quát hóa tốt với mọi người dùng ngoài thực tế (khác kích thước bàn tay, sắc tố da, góc camera, ánh sáng, phông nền, thiết bị webcam).
2. **Độ lệch giữa `Val` (`0.9911`) và `LOSO` (`0.9539–0.9724`):** Do `Train`/`Val` trộn chung `A/B/C` và chồng lấn `427` cặp mirror, không nên dùng `Val` làm thước đo tổng quát hóa sang người mới.
3. **Thiếu test đa môi trường:** Chưa có benchmark tách theo điều kiện ánh sáng yếu, nền phức tạp, hoặc khoảng cách tay xa/gần cực đoan.
4. **Cần tối thiểu 3–5 unseen subjects mới** (thu qua `collect_dataset.py` với nhãn thành viên riêng) để kiểm định thống kê độ tin cậy cross-user trước khi kết luận tổng quát hóa rộng.
