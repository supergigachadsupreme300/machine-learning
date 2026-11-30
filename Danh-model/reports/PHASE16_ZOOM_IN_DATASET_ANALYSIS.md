# PHASE 16 — 6-CLASS DATASET ANALYSIS (`ZOOM_IN`, `ZOOM_OUT`, `MOUSE_LEFT/RIGHT`, `SCROLL_LEFT/RIGHT`)

**Phạm vi:** `Danh-model/` ONLY (phân tích từ [features_train.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_train.npz), [features_val.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_val.npz), [features_test.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_test.npz), [feature_extraction_summary.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/feature_extraction_summary.json), [evaluation_val.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/evaluation_val.json), [evaluation_test.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/evaluation_test.json)).  
**Ghi chú phạm vi:** Không sửa hoặc bổ sung dataset; giữ nguyên toàn bộ nhãn và mẫu gốc.

---

## 1. Số lượng mẫu & Phân bố Subject cho 6 lớp mục tiêu

| Lớp | Train (`A, B, C`) detected / raw | Val (`A, B, C`) detected / raw | Test (`D`) detected / raw | Phân bố Subject Train (`A / B / C`) |
|---|---:|---:|---:|---|
| **`ZOOM_IN`** | `327 / 427` | `59 / 75` | `110 / 110` | `A=158, B=87, C=82` |
| **`MOUSE_LEFT`** | `311 / 419` | `54 / 74` | `109 / 112` | `A=143, B=82, C=86` |
| **`MOUSE_RIGHT`** | `386 / 430` | `71 / 76` | `112 / 112` | `A=216, B=85, C=85` |
| **`ZOOM_OUT`** | `413 / 423` | `74 / 75` | `108 / 108` | `A=237, B=90, C=86` |
| **`SCROLL_LEFT`** | `379 / 421` | `63 / 74` | `114 / 114` | `A=205, B=86, C=88` |
| **`SCROLL_RIGHT`** | `388 / 427` | `69 / 75` | `101 / 101` | `A=224, B=77, C=87` |

---

## 2. Hình dạng bàn tay, cấu hình ngón, hướng lòng bàn tay & góc cổ tay (6 lớp)

Tọa độ chuẩn hóa `(21, 3)` quanh `Wrist 0`, chia khoảng cách `0→9` (`+x` phải ảnh, `-y` hướng lên, `-z` gần camera):

| Lớp | `Palm(0→9)` trung bình | Góc cổ tay `p5 / p50 / p95` (`0°`=đứng) | Độ thẳng 5 ngón (`thumb / index / middle / ring / pinky`) | Định nghĩa tư thế dataset |
|---|---|---|---|---|
| **`ZOOM_IN`** | `(-0.03, -0.96, -0.03)` | **`-21.3° / -3.9° / +21.7°`** | `0.889 / 0.447 / 0.413 / 0.386 / 0.415` | Nắm tay **thẳng đứng**, ngón cái dựng lên, 4 ngón gập chặt |
| **`MOUSE_LEFT`** | `(-0.70, -0.56, -0.19)` | `-85.6° / -53.9° / -6.8°` | `0.921 / 0.987 / 0.543 / 0.486 / 0.500` | Chỉ **1 ngón trỏ** ngang sang **trái** |
| **`MOUSE_RIGHT`** | `(+0.73, -0.42, -0.29)` | `+12.7° / +60.9° / +99.6°` | `0.937 / 0.985 / 0.570 / 0.506 / 0.524` | Chỉ **1 ngón trỏ** ngang sang **phải** |
| **`ZOOM_OUT`** | `(+0.04, -0.96, -0.10)` | **`-15.5° / +5.7° / +21.0°`** *(Test D: `-12.9° / -4.7° / +17.5°`)* | **`0.993 / 0.997 / 0.993 / 0.989 / 0.991`** | **Xòe cả 5 ngón thẳng đứng** hướng lên |
| **`SCROLL_LEFT`** | `(-0.81, -0.43, -0.18)` | `-80.9° / -69.4° / -16.8°` *(Test D: `-72.0° / -44.7° / -2.9°`)* | `0.869 / 0.994 / 0.994 / 0.510 / 0.616` | Duỗi **2 ngón (trỏ + giữa)** sang **trái**, áp út/út gập |
| **`SCROLL_RIGHT`** | `(+0.76, -0.40, -0.32)` | `+14.7° / +65.5° / +88.3°` *(Test D: `+48.4° / +74.7° / +101.4°`)* | `0.892 / 0.996 / 0.991 / 0.436 / 0.514` | Duỗi **2 ngón (trỏ + giữa)** sang **phải**, áp út/út gập |

**Khác biệt theo Subject trên `ZOOM_OUT`:**
- `A (n=237)`: `palm=(+0.11, -0.96, -0.08)` (nghiêng phải nhẹ `~6.5°`).
- `B (n=90)`: `palm=(+0.02, -0.96, -0.16)` (hơi ngả ra gần camera).
- `C (n=86)`: `palm=(-0.14, -0.97, -0.09)` (nghiêng trái nhẹ `~8°`).
- `D (Test, n=108)`: `palm=(-0.01, -0.97, -0.17)` (thẳng đứng chặt trong `-12.9°..+17.5°`).

---

## 3. Khoảng cách liên lớp & Confusion Matrix 6×6 (Val & Test)

**Khoảng cách centroid trong `StandardScaler` từ `ZOOM_IN` và `ZOOM_OUT`:**
- Từ `ZOOM_IN`: `ZOOM_OUT=3.753`, `MOUSE_LEFT=7.344`, `SCROLL_LEFT=8.406`, `MOUSE_RIGHT=8.891`, `SCROLL_RIGHT=9.559`.
- Từ `ZOOM_OUT`: `ZOOM_IN=3.753`, `MOUSE_LEFT=8.373`, `MOUSE_RIGHT=8.998`, **`SCROLL_LEFT=9.500`**, **`SCROLL_RIGHT=9.618`**.

### Ma trận nhầm lẫn 6×6 trên tập Val (`A/B/C`) và Test (`D`)

**Validation (`N=654`, trích 6 lớp):**

| True \ Pred | `ZOOM_IN` | `MOUSE_LEFT` | `MOUSE_RIGHT` | `ZOOM_OUT` | `SCROLL_LEFT` | `SCROLL_RIGHT` |
|---|---:|---:|---:|---:|---:|---:|
| **`ZOOM_IN` (59)** | **59** | 0 | 0 | 0 | 0 | 0 |
| **`MOUSE_LEFT` (54)** | 0 | **54** | 0 | 0 | 0 | 0 |
| **`MOUSE_RIGHT` (71)** | 0 | 0 | **68** | 0 | 0 | 3 |
| **`ZOOM_OUT` (74)** | 0 | 0 | 0 | **74** | 0 | 0 |
| **`SCROLL_LEFT` (63)** | 0 | 0 | 1 | 0 | **62** | 0 |
| **`SCROLL_RIGHT` (69)** | 0 | 0 | 0 | 0 | 0 | **69** |

**Test Subject D (`N=1,161`, trích 6 lớp; ngoài 6 lớp còn `MOUSE_LEFT→CLICK(1), SCROLL_DOWN(1)`, `SCROLL_RIGHT→MOUSE_DOWN(1)`):**

| True \ Pred | `ZOOM_IN` | `MOUSE_LEFT` | `MOUSE_RIGHT` | `ZOOM_OUT` | `SCROLL_LEFT` | `SCROLL_RIGHT` |
|---|---:|---:|---:|---:|---:|---:|
| **`ZOOM_IN` (110)** | **110** | 0 | 0 | 0 | 0 | 0 |
| **`MOUSE_LEFT` (109)** | 0 | **105** | 0 | 0 | 2 | 0 |
| **`MOUSE_RIGHT` (112)** | 1 | 0 | **94** | 0 | 0 | 17 |
| **`ZOOM_OUT` (108)** | 0 | 0 | 0 | **108** | 0 | 0 |
| **`SCROLL_LEFT` (114)** | 0 | 0 | 0 | 0 | **114** | 0 |
| **`SCROLL_RIGHT` (101)** | 0 | 0 | 0 | 0 | 0 | **100** |

**Kết luận Task A / Section 3:** Không có bất kỳ overlap trực tiếp nào trong dataset giữa **`ZOOM_OUT` (`0/182`)** với **`SCROLL_LEFT`/`SCROLL_RIGHT`** trên cả Val và Test.

---

## 4. Thực nghiệm nhạy góc xoay & co ngón trên toàn bộ `108` mẫu Test `ZOOM_OUT`

Vì Phase 17 chỉ augment góc nghiêng cho `ZOOM_IN` (chưa augment cho `ZOOM_OUT`), khi xoay `108` mẫu Test `ZOOM_OUT` trong mặt phẳng `XY`:

| Biến thể trên `108` mẫu `ZOOM_OUT` | Phân loại SVM | `mean P(ZOOM_OUT)` | `mean P(SCROLL_LEFT)` | `mean P(SCROLL_RIGHT)` |
|---|---|---:|---:|---:|
| Gốc `0°` (5 ngón thẳng đứng) | **`108/108 ZOOM_OUT`** | `0.895` | `0.000` | `0.000` |
| Nghiêng `-45°` | `62 CLICK`, `24 SCROLL_LEFT`, `20 ZOOM_OUT`, `2 ZOOM_IN` | `0.195` | `0.214` | `0.000` |
| Nghiêng **`-60°`** | **`81/108 SCROLL_LEFT` (`75.0%`)**, `23 CLICK`, `4 ZOOM_IN` | `0.001` | **`0.616`** | `0.000` |
| Nghiêng **`-75°`** | **`92/108 SCROLL_LEFT` (`85.2%`)**, `15 ZOOM_IN`, `1 CLICK` | `0.000` | **`0.728`** | `0.000` |
| Nghiêng `+45°` | `57 ZOOM_OUT`, `21 CLICK`, `15 MOUSE_RIGHT`, `7 SCROLL_RIGHT` | `0.530` | `0.000` | `0.077` |
| Nghiêng `+60°` | `40 ZOOM_OUT`, `29 SCROLL_RIGHT`, `29 MOUSE_RIGHT` | `0.327` | `0.000` | `0.306` |
| Nghiêng **`+75°`** | **`79/108 SCROLL_RIGHT` (`73.1%`)**, `29 MOUSE_RIGHT` | `0.009` | `0.000` | **`0.653`** |
| Áp út/út hơi khép 50% + nghiêng `-45°` | `46 SCROLL_LEFT`, `39 ZOOM_IN`, `16 ZOOM_OUT`, `5 MOUSE_LEFT` | — | — | — |
| Áp út/út hơi khép 50% + nghiêng `+45°` | `52 ZOOM_IN`, `24 SCROLL_RIGHT`, `16 MOUSE_RIGHT`, `14 ZOOM_OUT` | — | — | — |

→ Giải thích trực tiếp hiện tượng đối xứng: cũng như `ZOOM_IN` trước đây, **`ZOOM_OUT` nghiêng sang trái/phải vượt quá `±30°..±60°` (đặc biệt khi ngón áp út/út bị che khuất hoặc hơi gập) đi thẳng vào vùng `SCROLL_LEFT` / `SCROLL_RIGHT`**.
