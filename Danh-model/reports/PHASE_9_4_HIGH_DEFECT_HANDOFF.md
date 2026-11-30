# PHASE 9.4 — HIGH-SEVERITY DEFECT OWNER HANDOFF

**Repository:** `D:\MayHoc` (`machine-learning/`)  
**Target Baseline:** `37a0de521090d719530c1af5b6c38c9b67851834` (`37a0de5`)  
**Scope Policy:** `Quy-model/` is strictly protected (another team member's module). `machine_learning/ui/` is outside `Danh-model/` remediation scope pending explicit UI-owner or user authorization. Neither module was modified in Phase 9.

---

## Release Gate Status

Repository release verdict remains **FAIL** until all **4 High-severity blockers** below are fixed by their owners and verified with the existing `strict=True` xfail tests passing:

1. **BUG-Q01** (`Quy-model/dataset.py:34`) — `Quy-model` owner
2. **BUG-Q02** (`Quy-model/evaluate.py:28`) — `Quy-model` owner
3. **BUG-Q03** (`Quy-model/requirements.txt:1-5`) — `Quy-model` owner
4. **BUG-U04** (`machine_learning/ui/model_adapter.py:378-397`) — `UI` owner

---

## 1. BUG-Q01 — Windows Unicode / Vietnamese Path Read Failure

- **Owner:** `Quy-model` team member
- **Severity:** **HIGH** (Release Blocker)
- **File & Line:** `machine-learning/Quy-model/dataset.py:31-37`
- **Existing Strict Test:** `Quy-model/tests/test_quy_model.py:285` (`test_extract_landmarks_supports_unicode_path`, `@pytest.mark.xfail(strict=True)`)

### Exact Current Code (`Quy-model/dataset.py:33-37`)
```python
    if isinstance(img_bgr, (str, Path)):
        img = cv2.imread(str(img_bgr))
        if img is None:
            return None
        img_bgr = img
```

### Root Cause & Reproduction
- **Root cause:** `cv2.imread()` on Windows uses narrow ANSI byte APIs (`fopen`), returning `None` when the file path contains non-ASCII characters (e.g., Vietnamese paths like `ảnh_cử_chỉ_tay.jpg`).
- **Reproduction:**
  ```powershell
  cd D:\MayHoc\machine-learning
  python -m pytest Quy-model/tests -k test_extract_landmarks_supports_unicode_path -rx
  ```

### Recommended Minimal Fix
Decode via UTF-8 `Path` bytes + `cv2.imdecode`:
```python
    if isinstance(img_bgr, (str, Path)):
        path = Path(img_bgr)
        if not path.is_file():
            return None
        buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        if buf.size == 0:
            return None
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return None
        img_bgr = img
```

### Verification & Risk
- Remove `@pytest.mark.xfail(strict=True, ...)` from `test_extract_landmarks_supports_unicode_path` once fixed, then run `python -m pytest Quy-model/tests -v`.
- **Dependencies:** Fixes `predict.py`, `link.py`, and `load_data()` on Windows Unicode paths simultaneously. Zero risk to model artifact format or landmark math.

---

## 2. BUG-Q02 — `evaluate.py` Silently Caps Dataset Using `IMG_SIZE = 64`

- **Owner:** `Quy-model` team member
- **Severity:** **HIGH** (Release Blocker)
- **File & Line:** `machine-learning/Quy-model/evaluate.py:28` (and `dataset.py:52`, `config.py:18`)
- **Existing Strict Test:** `Quy-model/tests/test_quy_model.py:309` (`test_evaluate_uses_full_dataset_not_img_size_as_cap`, `@pytest.mark.xfail(strict=True)`)

### Exact Current Code
- `Quy-model/evaluate.py:28`:
  ```python
  X, y, class_names = load_data(data_dir, IMG_SIZE)
  ```
- `Quy-model/dataset.py:52`:
  ```python
  def load_data(data_dir, max_per_class: int = 0):
  ```
- `Quy-model/config.py:18`:
  ```python
  IMG_SIZE = 64  # not used for landmarks, kept for compat
  ```
- *(Note: `Quy-model/train.py:22,31` separately defaults `--max-per-class` to `80` via keyword `max_per_class=args.max_per_class`; owner should also review whether production model training intends `--max-per-class 0` for full dataset.)*

### Root Cause & Reproduction
- **Root cause:** `evaluate.py:28` passes legacy `IMG_SIZE` (`64`) as the 2nd positional argument to `load_data()`, which interprets it as `max_per_class=64`, silently dropping all samples beyond 64 per class before splitting/scoring.
- **Reproduction:**
  ```powershell
  cd D:\MayHoc\machine-learning
  python -m pytest Quy-model/tests -k test_evaluate_uses_full_dataset_not_img_size_as_cap -rx
  ```

### Recommended Minimal Fix
- In `Quy-model/evaluate.py`:
  1. Optionally add `--max-per-class` CLI arg defaulting to `0` (all images), or pass `max_per_class=0`:
     ```python
     X, y, class_names = load_data(data_dir, max_per_class=0)
     ```
  2. Remove unused `IMG_SIZE` import in `evaluate.py:12`.
- Owner should also re-run `python Quy-model/evaluate.py` on the dataset and update `Quy-model/reports/evaluation.json` with true full-dataset metrics (plus consider whether `train.py` default `--max-per-class 80` should be `0` or documented).

### Verification & Risk
- Remove `@pytest.mark.xfail(strict=True, ...)` from `test_evaluate_uses_full_dataset_not_img_size_as_cap` once fixed and run `python -m pytest Quy-model/tests -v`.
- **Risk:** Reported accuracy/Macro-F1 in `Quy-model/reports/evaluation.json` will likely change once all hold-out images are evaluated.

---

## 3. BUG-Q03 — Missing Runtime Dependencies in `Quy-model/requirements.txt`

- **Owner:** `Quy-model` team member
- **Severity:** **HIGH** (Release Blocker)
- **File & Line:** `machine-learning/Quy-model/requirements.txt:1-5`
- **Existing Strict Test:** `Quy-model/tests/test_quy_model.py:349` (`test_requirements_declare_runtime_imports`, `@pytest.mark.xfail(strict=True)`)

### Exact Current File (`Quy-model/requirements.txt`)
```text
numpy>=1.23.0
pillow>=9.0.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
joblib>=1.2.0
```

### Root Cause & Reproduction
- **Root cause:** `Quy-model/dataset.py:7,9-11` (and `camera_test.py`) import `cv2` (`opencv-python`) and `mediapipe`, which are absent from `Quy-model/requirements.txt`.
- **Reproduction:**
  ```powershell
  cd D:\MayHoc\machine-learning
  python -m pytest Quy-model/tests -k test_requirements_declare_runtime_imports -rx
  ```

### Recommended Minimal Fix
Add tested `opencv-python` and `mediapipe` entries (ideally pinned or bounded to compatible runtime versions verified in `.venv`):
```text
numpy>=1.23.0
pillow>=9.0.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
joblib>=1.2.0
opencv-python>=4.8.0
mediapipe>=0.10.0
```
*(Verify exact installed versions via `python -c "import cv2, mediapipe; print(cv2.__version__, mediapipe.__version__)"` and ensure Python/ABI compatibility on target machines.)*

### Verification & Risk
- Test in a fresh temporary virtualenv (`pip install -r Quy-model/requirements.txt`) and verify `import dataset, predict, evaluate` succeeds.
- Remove `@pytest.mark.xfail(strict=True, ...)` from `test_requirements_declare_runtime_imports` and run `python -m pytest Quy-model/tests -v`.

---

## 4. BUG-U04 — UI Index Pointing Never Detects `point_down`, `point_left`, or `point_right`

- **Owner:** `machine_learning/ui` owner (confirm ownership before modification)
- **Severity:** **HIGH** (Release Blocker)
- **File & Line:** `machine-learning/machine_learning/ui/model_adapter.py:378-397`
- **Existing Strict Test:** `machine-learning/ui/tests/test_ui_core.py:170` (`test_index_pointing_works_for_all_four_directions`, `@pytest.mark.xfail(strict=True)`)

### Exact Current Code (`machine_learning/ui/model_adapter.py:378-397`)
```python
    @staticmethod
    def _finger_extended(lm, tip: int, pip: int) -> bool:
        """True if a finger is extended (tip above its PIP joint)."""
        return lm[tip].y < lm[pip].y - 0.015
...
    @staticmethod
    def _is_index_pointing(lm) -> bool:
        """Index extended while middle, ring and pinky stay closed."""
        return (
            ModelAdapter._finger_extended(lm, 8, 6)
            and not ModelAdapter._finger_extended(lm, 12, 10)
            and not ModelAdapter._finger_extended(lm, 16, 14)
            and not ModelAdapter._finger_extended(lm, 20, 18)
        )
```

### Root Cause & Reproduction
- **Root cause:** `_is_index_pointing` relies on `_finger_extended(lm, 8, 6)`, which assumes upward pointing (`lm[8].y < lm[6].y - 0.015`). When the index finger points horizontally (`left`/`right`) or downward (`down`), `lm[8].y` is greater than or equal to `lm[6].y`, so `_is_index_pointing` returns `False`. `_classify()` (`model_adapter.py:359-372`) never reaches `_point_direction(lm)` and falls back to `str(fingers)` (`"0"`, etc.).
- **Reproduction:**
  ```powershell
  cd D:\MayHoc\machine-learning
  $env:QT_QPA_PLATFORM="offscreen"
  python -m pytest machine_learning/ui/tests -k test_index_pointing_works_for_all_four_directions -rx
  ```

### Recommended Minimal Fix (Design Outline)
Evaluate finger extension orientation-invariantly inside `_is_index_pointing` (using distance from wrist `lm[0]` or MCP joint vs PIP joint, e.g., `dist(lm[tip], wrist) > dist(lm[pip], wrist) + margin`, or index tip-to-MCP vector magnitude compared to curled middle/ring/pinky):
- **Check carefully:** Existing synthetic test helper `make_index_point(direction)` (`machine_learning/ui/tests/test_ui_core.py:54-67`) sets:
  - Wrist `lm[0] = (0.5, 0.5)`, `lm[5] = (0.5, 0.5)`, `lm[6] = (0.5, 0.5)`
  - Index tip `lm[8]` at `(0.5, 0.1)` / `(0.5, 0.9)` / `(0.1, 0.5)` / `(0.9, 0.5)` (radius `0.4` from MCP/PIP)
  - Closed middle/ring/pinky have `pip = (0.5, 0.5)`, `tip = (0.5, 0.9)`! Wait — note that in `make_hand`/`make_index_point`, closed middle/ring/pinky have `tip=(0.5, 0.9)` while index down ALSO has `tip=(0.5, 0.9)` and `pip=(0.5, 0.5)`! Wait: check `make_index_point("down")`:
    - In `make_index_point("down")`: `lm[6] = (0.5, 0.5)` (default from `make_hand` where `pip_y=0.5`), `lm[8] = (0.5, 0.9)`, `lm[12] = (0.5, 0.9)`! That means in the synthetic fixture `make_index_point`, curled fingers ALSO sit at `y=0.9, x=0.5`!
    - **Critical insight for UI owner:** Simply swapping `dist(tip, wrist) > dist(pip, wrist)` would treat closed fingers at `(0.5, 0.9)` as extended if wrist is `(0.5, 0.5)`! On real MediaPipe hands, MCPs sit near `(x_mcp, y_mcp)` and curled tips curl toward the palm/wrist (`dist(tip, mcp) < dist(pip, mcp)` or `dot(tip-pip, pip-mcp)`). Therefore, the UI owner must check both real hand landmark geometry (distance from MCP vs PIP, or angle `(pip - mcp) · (tip - pip)`) AND update synthetic test fixtures (`make_index_point`) if they do not represent anatomically curled middle/ring/pinky fingers when rotated downward/sideways.
- Keep `"ok"` priority check (`_is_ok_gesture` before `_is_index_pointing`), `"fist"`, `"open_hand"`, and `_finger_extended` behavior verified against all existing `test_ui_core.py` tests.

### Acceptance Criteria
- `@pytest.mark.xfail` removed from `test_index_pointing_works_for_all_four_directions` and all tests in `machine_learning/ui/tests` pass with `QT_QPA_PLATFORM=offscreen`.
- Manual/recorded hand landmark validation confirms all 4 directions (`point_up`, `point_down`, `point_left`, `point_right`) classify accurately without breaking `fist`, `open_hand`, `ok`, or swipes.

---

## 5. Additional Non-Blocker Owner Items (Reference)

- **BUG-Q04 (Medium, `Quy-model/dataset.py:54,58`):** Support documented formats (`*.jpg`, `*.jpeg`, `*.png`, `*.bmp`, `*.webp`) in `load_data()`.
- **BUG-Q05 (Medium, `Quy-model/link.py:31`):** Guard `label = result.get("label")` against `None` before `.upper()`.
- **BUG-F01 (Medium, `functions/screen_actions.py:31-55`):** Wrap `keyDown`/`scroll`/`keyUp` in `try...finally` to prevent stuck Shift/Ctrl keys.
- **BUG-U01 (Low, `machine_learning/ui/model_adapter.py:127-136`):** Align `_mock_gestures` IDs with `config/gestures.json`.
- **BUG-U03 (Low, `machine_learning/ui/data_collector.py:446`):** Remove previous items/stretchers before appending new rows in `_rebuild_gesture_grid()`.
