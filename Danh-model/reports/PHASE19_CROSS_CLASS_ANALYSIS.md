# PHASE 19 — OFFLINE CROSS-CLASS ANALYSIS (6 TARGET GESTURES)

**Artifact đánh giá:** [best_svm_pipeline.joblib](file:///d:/MayHoc/machine-learning/Danh-model/models/best_svm_pipeline.joblib) (`6A3D6560...`)  
**Dữ liệu:** Val (`A/B/C`, `N=654`) & Test holdout (`Subject D`, `N=1,161`).  
**So sánh lịch sử:** Chỉ đối chiếu cùng tập Test Subject D (`N=1,161`) giữa baseline pre-Phase 17 (`0.938846 / 0.935914`, `PHASE15`/`PHASE16`) và model hiện hành (`0.938846 / 0.935974`).

---

## 1. Chỉ số 6 lớp mục tiêu (Val & Test Subject D)

### Validation (`A/B/C`, `N=654`, tổng Accuracy `0.9908`, Macro-F1 `0.9918`)

| Lớp | Support | Precision | Recall | F1 | Nhầm lẫn |
|---|---:|---:|---:|---:|---|
| **`ZOOM_IN`** | 59 | `0.9833` | `1.0000` | `0.9916` | `pred_from`: `MOUSE_UP (1)` |
| **`ZOOM_OUT`** | 74 | `0.9867` | `1.0000` | `0.9933` | `pred_from`: `SCROLL_LEFT (1)` |
| **`MOUSE_LEFT`** | 54 | `1.0000` | `1.0000` | `1.0000` | Không |
| **`MOUSE_RIGHT`** | 71 | `0.9855` | `0.9577` | `0.9714` | `true→SCROLL_RIGHT (3)`; `pred_from: MOUSE_UP (1)` |
| **`SCROLL_LEFT`** | 63 | `1.0000` | `0.9841` | `0.9920` | `true→ZOOM_OUT (1)` |
| **`SCROLL_RIGHT`** | 69 | `0.9583` | `1.0000` | `0.9787` | `pred_from: MOUSE_RIGHT (3)` |

### Held-out Test (`Subject D`, `N=1,161`, tổng Accuracy `0.9388`, Macro-F1 `0.9360`)

| Lớp | Support | Precision | Recall | F1 | F1 Baseline (pre-P17) | Thay đổi & Nhầm lẫn trên Test D |
|---|---:|---:|---:|---:|---:|---|
| **`ZOOM_IN`** | 110 | `0.8943` | **`1.0000`** | **`0.9442`** | `0.9217` *(R=0.9636)* | **+0.0225 F1**, `true_as={}` (`0` lỗi!); `pred_from: MOUSE_UP (13)` *(giảm từ 14)* |
| **`ZOOM_OUT`** | 108 | `0.9391` | **`1.0000`** | **`0.9686`** | `0.9908` *(R=1.0000)* | `true_as={}` (`0` lỗi!); `pred_from: CLICK (6), SCROLL_UP (1)` |
| **`MOUSE_LEFT`** | 109 | **`1.0000`** | `0.9633` | **`0.9813`** | `0.9677` | **+0.0136 F1**; `true→CLICK(1), MOUSE_UP(1), SCROLL_DOWN(1), SCROLL_LEFT(1)` |
| **`MOUSE_RIGHT`** | 112 | `0.9892` | `0.8214` | `0.8976` | `0.9126` | `true→SCROLL_RIGHT (20)` *(vs 18 trước)*; `pred_from: MOUSE_UP (1)` |
| **`SCROLL_LEFT`** | 114 | `0.9913` | **`1.0000`** | `0.9956` | `0.9956` | `pred_from: MOUSE_LEFT (1)` |
| **`SCROLL_RIGHT`** | 101 | `0.8333` | `0.9901` | `0.9050` | `0.9091` | `true→MOUSE_DOWN (1)`; `pred_from: MOUSE_RIGHT (20)` |

---

## 2. Ma trận nhầm lẫn 6×6 & Các cặp nhầm chính

**Test Subject D (trích 6 lớp mục tiêu):**

| True \ Pred | `ZOOM_IN` | `ZOOM_OUT` | `MOUSE_LEFT` | `MOUSE_RIGHT` | `SCROLL_LEFT` | `SCROLL_RIGHT` | *(Ngoài 6 lớp)* |
|---|---:|---:|---:|---:|---:|---:|---|
| **`ZOOM_IN` (110)** | **110** | 0 | 0 | 0 | 0 | 0 | — |
| **`ZOOM_OUT` (108)** | 0 | **108** | 0 | 0 | 0 | 0 | — |
| **`MOUSE_LEFT` (109)** | 0 | 0 | **105** | 0 | 1 | 0 | `CLICK(1), MOUSE_UP(1), SCROLL_DOWN(1)` |
| **`MOUSE_RIGHT` (112)** | 0 | 0 | 0 | **92** | 0 | 20 | — |
| **`SCROLL_LEFT` (114)** | 0 | 0 | 0 | 0 | **114** | 0 | — |
| **`SCROLL_RIGHT` (101)** | 0 | 0 | 0 | 0 | 0 | **100** | `MOUSE_DOWN(1)` |

**Kiểm tra riêng 4 cặp nhạy cảm của Task C trên Val & Test:**
- `ZOOM_IN → MOUSE_LEFT`: **`0 / 169`** (Val+Test).
- `ZOOM_IN → MOUSE_RIGHT`: **`0 / 169`** (Val+Test).
- `ZOOM_OUT → SCROLL_LEFT`: **`0 / 182`** (Val+Test).
- `ZOOM_OUT → SCROLL_RIGHT`: **`0 / 182`** (Val+Test).

**Cặp nhầm thực tế nhiều nhất + Top-3 xác suất trên mẫu lỗi:**
1. **`MOUSE_RIGHT → SCROLL_RIGHT`** (`3/71` Val, `20/112` Test): e.g. `test[343]`: `SCROLL_RIGHT (0.8164)`, `Top-2: MOUSE_RIGHT (0.1814)`, `Top-3: MOUSE_DOWN (0.0021)`.
2. **`MOUSE_UP → ZOOM_IN`** (`13/102` Test) — giảm nhẹ so với baseline (`14/102`).
3. **`CLICK → ZOOM_OUT`** (`6/125` Test — hệ quả phụ nhẹ của `ZOOM_OUT` augmentation nghiêng về phía `CLICK` trên một số mẫu ngón trỏ mở vừa).
4. **`SCROLL_LEFT → ZOOM_OUT`** (`1/63` Val, `val[369]`: `ZOOM_OUT 0.9692`, `MOUSE_RIGHT 0.0179`, `MOUSE_DOWN 0.0085`).
