# PHASE 10.1 — READ-ONLY DATASET WORKFLOW INSPECTION & OWNERSHIP GATE

**Repository:** `D:\MayHoc\machine-learning`  
**Git HEAD:** `37a0de521090d719530c1af5b6c38c9b67851834` (`37a0de5`)  
**Inspection Mode:** Strict read-only (0 source, dataset, or artifact files modified)

---

## 1. Repository Location & Ownership Finding (**STOP GATE TRIGGERED**)

Inspection of repository structure and Git commit history establishes:

| Target File | Actual Path | Git Author History | Inside `Danh-model/`? |
|---|---|---|---|
| `collect_dataset.py` | `machine-learning/collect_dataset.py` (root) | `04569fe` — `Le Vu Duc <leduc16102006@gmail.com>` | **NO** (shared repository root) |
| `split_dataset.py` | `machine-learning/split_dataset.py` (root) | `04569fe`, `f47070c` — `Le Vu Duc <leduc16102006@gmail.com>` | **NO** (shared repository root) |

### Scope Conflict Detected
- **Phase 10 §3 & §11:** Requires establishing actual location/ownership before editing, forbids modifying other team members' modules or ambiguous-ownership files, and requires **STOP + handoff** instead of modifying out-of-scope files. Also forbids modifying `Danh-model/` production source or model artifacts.
- **Explicit User Instruction:** Appended `"chỉ thực hien trên Danh-model"` ("only perform on `Danh-model`").

Because fixing `QA-A03`, `QA-A04`, and `QA-A05` requires modifying root files `machine-learning/collect_dataset.py` and `machine-learning/split_dataset.py` (authored by `Le Vu Duc`, outside `Danh-model/`), **all code edits are paused at Phase 10.1** pending explicit authorization (either owner handoff or permission to modify the two root scripts).

---

## 2. Verified Dataset Contract & Answers to Questions 1–9

### Q1. What directory structure does `collect_dataset.py` currently produce?
- `collect_dataset.py:9,27-28,87,155-166`:
  - Sets `DATA_DIR = Path("data/raw")`.
  - Saves captured frames to `data/raw/<LABEL>/<LABEL>_<image_count + 1:06d>.jpg` (e.g., `data/raw/MOUSE_UP/MOUSE_UP_000001.jpg`).
  - Does **not** organize images under a member directory (`A`, `B`, `C`, `D`).
  - Only counts `{".jpg", ".jpeg", ".png"}` in `count_images()` (`collect_dataset.py:36`).

### Q2. What directory structure does `split_dataset.py` currently consume?
- `split_dataset.py:11,14-15,38-44,139,197` and `readme.md:80-118`:
  - Reads `data/raw/<member>/<LABEL>/` where `<member>` in `["A", "B", "C", "D"]`.
  - Requires identical `EXPECTED_CLASSES = 11` gesture subdirectories inside each member folder.
  - Accepts extensions `{".jpg", ".jpeg", ".png", ".bmp", ".webp"}` (`split_dataset.py:22-24`).
  - Outputs prefixed copies `<member>__<filename>` into `data/split/{train,val,test}/<LABEL>/` (`train` 85% + `val` 15% from `A/B/C`; `test` 100% from `D`).

### Q3. How is the member identifier determined?
- In `split_dataset.py:14-15`: hardcoded `TRAIN_MEMBERS = ["A", "B", "C"]` and `TEST_MEMBER = "D"`.
- In `collect_dataset.py`: **not supported** — no CLI flag, environment variable, or prompt exists to choose member `A`, `B`, `C`, or `D`.

### Q4. Which labels are supported?
- **Documented & production dataset contract (11 classes)** across `readme.md:37-51`, `Danh-model/config.py:37-49`, and `tests/test_dataset_integrity.py:26-38`:
  `CLICK`, `MOUSE_DOWN`, `MOUSE_LEFT`, `MOUSE_RIGHT`, `MOUSE_UP`, `SCROLL_DOWN`, `SCROLL_LEFT`, `SCROLL_RIGHT`, `SCROLL_UP`, `ZOOM_IN`, `ZOOM_OUT`.
- **`collect_dataset.py:11-24` (12 labels):** includes those 11 labels **plus `"NEUTRAL"`**.
- **`split_dataset.py:26,52-80`:** discovers sorted subdirectory names from `data/raw/A/`, checks `len(labels) == 11`, and requires every member (`A`, `B`, `C`, `D`) to match the exact same 11 folder names.

### Q5. Is `NEUTRAL` intentionally the 12th class?
- **No.** `readme.md:7,24,37,61` explicitly states:
  > "**Lưu ý:** `NEUTRAL` không nằm trong 11 class của dataset hiện tại. Khi triển khai hệ thống, cần có cơ chế bỏ qua dự đoán không đủ tin cậy thay vì thực hiện hành động với mọi dự đoán."
- Confirmed by `Danh-model/config.py:36-49` (fixed 11 classes), `tests/test_dataset_integrity.py:26-38,67-75` (rejects any extra class in `data/raw/<member>/` or `data/split/*`), and `split_dataset.py:26` (`EXPECTED_CLASSES = 11`). Including `NEUTRAL` in default collection folders breaks the 11-class contract if placed under `data/raw/<member>/`.

### Q6. Are collection and split scripts using the same label definitions?
- **No:**
  1. `collect_dataset.py` uses 12 labels (with `NEUTRAL`) in `data/raw/<LABEL>/`; `split_dataset.py` enforces 11 labels in `data/raw/<member>/<LABEL>/`.
  2. `collect_dataset.py:36` counts only `.jpg/.jpeg/.png`; `split_dataset.py:22-24` & `readme.md:112-118` accept `.jpg/.jpeg/.png/.bmp/.webp`.

### Q7. What operations happen at module import time?
Both root scripts lack `main()` functions and `if __name__ == "__main__":` guards:
- **Importing `collect_dataset` (`collect_dataset.py:27-179`):**
  1. Unconditionally executes `mkdir(parents=True, exist_ok=True)` for all 12 label folders under `data/raw/` (`:27-28`).
  2. Unconditionally initializes `cv2.VideoCapture(0)` (`:48`) and calls `exit()` on failure (`:50-52`).
  3. Unconditionally enters the infinite OpenCV capture loop (`:77-176`) and calls `imshow`/`waitKey`/`imwrite`.
- **Importing `split_dataset` (`split_dataset.py:32-286`):**
  1. Unconditionally checks `Path("data/raw")` (`:32-44`) and `OUTPUT_DIR = Path("data/split")` (`:90-101`), raising `FileNotFoundError` / `ValueError` / `FileExistsError` on import.
  2. Unconditionally creates `data/split/` subdirectories (`:104-111`), prints Vietnamese text (triggering `UnicodeEncodeError` on cp1252 at `:82`), and runs `shutil.copy2` (`:181,191,212`).

### Q8. Which operations should occur only inside `main()` or an explicitly invoked function?
- Only constants (`DEFAULT_RAW_DIR`, `LABELS`, `TRAIN_MEMBERS`, `TEST_MEMBER`, `TRAIN_RATIO`, `VAL_RATIO`, `IMAGE_EXTENSIONS`, etc.) and pure helper definitions should exist at module top level.
- Safe stdio configuration, CLI argument parsing (`--member`, `--raw-dir`, `--output-dir`, etc.), `mkdir`, webcam opening (`cv2.VideoCapture`), interactive capture loop, dataset discovery/validation, file copying (`shutil.copy2`), and console summaries must execute **only** inside `main()` (under `if __name__ == "__main__":`) or explicitly invoked functions.

### Q9. How does the splitter identify existing output and refuse overwrites?
- `split_dataset.py:90-101`:
  ```python
  if OUTPUT_DIR.exists():
      existing_files = [
          path for path in OUTPUT_DIR.rglob("*")
          if path.is_file()
      ]
      if existing_files:
          raise FileExistsError(
              f"\n{OUTPUT_DIR} đã có file!\n"
              "Hãy xóa thư mục split cũ trước khi chạy lại."
          )
  ```
- Existing overwrite refusal already preserves files safely without modifying them, but letting `FileExistsError` escape uncaught dumps a Python traceback and exits with `1` instead of a clean CLI error (`QA-A05`). Note also that `OUTPUT_DIR` directory-creation loop (`:104-111`) runs *after* all validation checks (`:32-101`) except empty/tiny-class check (`:157-160`), so validating class sample counts *before* creating `OUTPUT_DIR` subdirectories avoids leaving empty directories behind on partial failures (`QA-A03`/validation errors).

---

## 3. Recommended Owner Handoff (for Root `collect_dataset.py` & `split_dataset.py`)

If `Le Vu Duc` (or explicit repo authorization) approves changes to root `collect_dataset.py` and `split_dataset.py`:
1. **`QA-A04` (`collect_dataset.py`):**
   - Refactor into pure helpers + `main()` guarded by `if __name__ == "__main__":` (zero import-time `mkdir`, camera open, or loop).
   - Add `--member` (`A`, `B`, `C`, `D` — or interactive prompt when run as CLI) and `--raw-dir` (default `Path("data/raw")`), writing to `<raw_dir>/<member>/<LABEL>/`.
   - Keep default `LABELS` aligned with the 11 documented gesture classes (remove `NEUTRAL` from default dataset collection, or require explicit opt-in flag writing outside the 11-class `<member>/` dataset tree such as `data/neutral/<member>/` so `split_dataset.py`'s `EXPECTED_CLASSES = 11` never breaks).
   - Align `IMAGE_EXTENSIONS` to `{".jpg", ".jpeg", ".png", ".bmp", ".webp"}` and guard camera open cleanly before creating folders.
2. **`QA-A03` (`split_dataset.py`):**
   - Wrap script body in `split_dataset(...)` + `main()` guarded by `if __name__ == "__main__":`.
   - Reconfigure `sys.stdout` / `sys.stderr` locally inside `main()` with UTF-8 + `errors="replace"` (fallback-safe when stream lacks `.reconfigure`) so cp1252 consoles never crash without requiring `PYTHONIOENCODING=utf-8`.
   - Validate all inputs (raw dir, 4 members, 11 classes, >= 2 images per class across A/B/C) **before** creating `OUTPUT_DIR` directories so validation/encoding errors cannot leave partial empty splits.
   - Preserve exact split algorithm (`RANDOM_SEED = 42`, A/B/C 85/15 `round`, D-only test, `<member>__<filename>` prefix).
3. **`QA-A05` (`split_dataset.py`):**
   - Catch `FileExistsError` (and CLI operational `FileNotFoundError`/`ValueError`) in `main()`, print a clear actionable message to `stderr`, and exit cleanly with code `2` (or `parser.error(...)`) with zero raw traceback while preserving existing files untouched.
