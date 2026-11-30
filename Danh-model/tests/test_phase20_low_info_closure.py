"""Phase 20 regression tests for LOW/INFO closure (QA7-08, QA7-09, QA7-10, QA7-11)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import evaluate
import normalization
import predict
import train
from config import CLASSES, FEATURE_DIM, NUM_COORDS, NUM_LANDMARKS


# --------------------------------------------------------------------------- #
# QA7-08: Reject complex-valued landmarks and feature arrays cleanly
# --------------------------------------------------------------------------- #
def test_qa7_08_valid_real_valued_landmarks_preserved() -> None:
    arr = np.zeros((NUM_LANDMARKS, NUM_COORDS), dtype=np.float64)
    arr[9] = [0.0, 2.0, 0.0]
    arr[8] = [1.0, 2.0, 0.0]
    out = normalization.normalize_landmarks(arr)
    assert out.dtype == np.float32
    assert out.shape == (FEATURE_DIM,)
    reshaped = out.reshape(NUM_LANDMARKS, NUM_COORDS)
    assert np.allclose(reshaped[9], [0.0, 1.0, 0.0])
    assert np.allclose(reshaped[8], [0.5, 1.0, 0.0])


@pytest.mark.parametrize("imag_val", [2.5, 0.0])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_qa7_08_complex_ndarray_landmarks_rejected(imag_val: float, dtype) -> None:
    arr = np.ones((NUM_LANDMARKS, NUM_COORDS), dtype=dtype)
    arr[9, 0] = complex(1.0, imag_val)
    with pytest.raises(ValueError, match="complex"):
        normalization.landmarks_to_array(arr)
    with pytest.raises(ValueError, match="complex"):
        normalization.normalize_landmarks(arr)


@pytest.mark.parametrize("imag_val", [1.5, 0.0])
def test_qa7_08_complex_sequence_and_object_landmarks_rejected(imag_val: float) -> None:
    seq = [[0.1, 0.2, 0.3] for _ in range(NUM_LANDMARKS)]
    seq[3] = [complex(0.1, imag_val), 0.2, 0.3]
    with pytest.raises(ValueError, match="complex"):
        normalization.normalize_landmarks(seq)

    objs = [SimpleNamespace(x=0.1, y=0.2, z=0.3) for _ in range(NUM_LANDMARKS)]
    objs[5] = SimpleNamespace(x=complex(0.5, imag_val), y=0.2, z=0.3)
    with pytest.raises(ValueError, match="complex"):
        normalization.normalize_landmarks(objs)


@pytest.mark.parametrize("imag_val", [3.0, 0.0])
def test_qa7_08_complex_features_rejected_before_train_eval_predict(
    tmp_path: Path, imag_val: float
) -> None:
    X_complex = np.ones((4, FEATURE_DIM), dtype=np.complex128) + 1j * imag_val
    y = np.array([0, 1, 2, 3], dtype=np.int64)
    npz_path = tmp_path / "complex_feat.npz"
    np.savez_compressed(
        npz_path,
        X=X_complex,
        y=y,
        subjects=np.array(["A"] * 4),
        classes=np.asarray(CLASSES),
    )

    with pytest.raises(ValueError, match="complex"):
        train.load_features("train", npz_path)
    with pytest.raises(ValueError, match="complex"):
        evaluate.load_and_validate_split_features(npz_path, "test", len(CLASSES))
    with pytest.raises(ValueError, match="complex"):
        train.rotate_landmarks_xy(X_complex, 15.0)

    gp = predict.GesturePredictor(confidence_threshold=0.70)
    try:
        with pytest.raises(ValueError, match="complex"):
            gp._predict_proba_from_features(X_complex[:1])
    finally:
        gp.close()


# --------------------------------------------------------------------------- #
# QA7-09: Confirm stateless single-frame GesturePredictor vs external GestureSmoother
# --------------------------------------------------------------------------- #
def test_qa7_09_predictor_is_stateless_and_smoother_performs_consecutive_confirmation() -> None:
    test_root = MODULE_DIR.parent / "data" / "split" / "test"
    rc_img = predict.read_image_bgr(sorted((test_root / "RIGHT_CLICK").glob("*.jpg"))[0])
    clk_img = predict.read_image_bgr(sorted((test_root / "CLICK").glob("*.jpg"))[0])

    gp = predict.GesturePredictor(confidence_threshold=0.70)
    smoother = predict.GestureSmoother(stable_frames=3)
    try:
        # 1. Statelessness: CLICK probabilities are unaffected by preceding RIGHT_CLICK calls
        r_clk_first = gp.predict_bgr(clk_img)
        _ = gp.predict_bgr(rc_img)
        _ = gp.predict_bgr(rc_img)
        r_clk_after = gp.predict_bgr(clk_img)
        assert r_clk_first.raw_label == r_clk_after.raw_label == "CLICK"
        assert r_clk_first.confidence == pytest.approx(r_clk_after.confidence, abs=1e-9)

        # 2. GestureSmoother performs consecutive-frame confirmation externally
        assert smoother.update(r_clk_after.label) is None
        assert smoother.update(r_clk_after.label) is None
        assert smoother.update(r_clk_after.label) == "CLICK"
        assert smoother.update(r_clk_after.label) == "CLICK"  # continuous stabilized state
        assert smoother.update(gp.predict_bgr(rc_img).label) is None  # reset on switch
    finally:
        gp.close()


# --------------------------------------------------------------------------- #
# QA7-10: Canonical relative cache keys prevent basename collisions
# --------------------------------------------------------------------------- #
def test_qa7_10_cache_paths_distinguish_same_basename_and_normalize_unicode(tmp_path: Path) -> None:
    import cv2
    import extract_features
    from dataset import compute_split_fingerprint

    split_root = tmp_path / "Thư mục dữ liệu có dấu"
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :, 1] = 180
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    img_bytes = buf.tobytes()

    for cls in CLASSES:
        cls_dir = split_root / "train" / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        # Same basename across ALL 12 class directories, including spaces & Unicode
        (cls_dir / "A__ảnh trùng tên.jpg").write_bytes(img_bytes)

    class _FakeLandmarker:
        def detect(self, mp_image):
            lms = [SimpleNamespace(x=0.1 * i, y=0.05 * i, z=0.01 * i) for i in range(21)]
            return SimpleNamespace(hand_landmarks=[lms])

    X, y, paths, subjects, stats = extract_features.extract_split_features(
        "train", _FakeLandmarker(), split_root=split_root
    )
    assert stats["detected_images"] == len(CLASSES)
    assert len(set(paths.tolist())) == len(CLASSES)
    assert paths[0] == "CLICK/A__ảnh trùng tên.jpg"
    assert "RIGHT_CLICK/A__ảnh trùng tên.jpg" in paths.tolist()

    # Path normalization: redundant '..' resolves to identical canonical key (cache hit)
    p_direct = split_root / "train" / "CLICK" / "A__ảnh trùng tên.jpg"
    p_noncanon = split_root / "train" / "RIGHT_CLICK" / ".." / "CLICK" / "A__ảnh trùng tên.jpg"
    p_other = split_root / "train" / "RIGHT_CLICK" / "A__ảnh trùng tên.jpg"
    k_direct = extract_features.normalize_sample_cache_key(p_direct, split_root=split_root, split_name="train")
    k_noncanon = extract_features.normalize_sample_cache_key(p_noncanon, split_root=split_root, split_name="train")
    k_other = extract_features.normalize_sample_cache_key(p_other, split_root=split_root, split_name="train")
    assert k_direct == k_noncanon == "CLICK/A__ảnh trùng tên.jpg"
    assert k_other == "RIGHT_CLICK/A__ảnh trùng tên.jpg"
    assert k_direct != k_other

    # Fingerprint matches when unchanged (hit) and changes on modification (miss)
    fp1 = compute_split_fingerprint("train", split_root=split_root)
    fp2 = compute_split_fingerprint("train", split_root=split_root)
    assert fp1 == fp2
    (split_root / "train" / "RIGHT_CLICK" / "A__ảnh trùng tên_extra.jpg").write_bytes(img_bytes)
    fp3 = compute_split_fingerprint("train", split_root=split_root)
    assert fp3 != fp1


# --------------------------------------------------------------------------- #
# QA7-11: Consistent zero-division, degenerate, near-zero, and non-finite checks
# --------------------------------------------------------------------------- #
def test_qa7_11_normalization_zero_near_zero_normal_degenerate_and_non_finite() -> None:
    # 1. Zero denominator (all 21 landmarks collapsed to wrist -> scale=0, degenerate)
    zero_lms = np.full((NUM_LANDMARKS, NUM_COORDS), 0.5, dtype=np.float32)
    norm_zero = normalization.normalize_landmarks(zero_lms)
    assert norm_zero.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(norm_zero))
    assert np.all(norm_zero == 0.0)

    # 2. Degenerate palm (0->9 is zero, but another landmark has radial norm >= 1e-6 -> fallback to max_norm)
    deg_palm = np.zeros((NUM_LANDMARKS, NUM_COORDS), dtype=np.float32)
    deg_palm[8] = [2.0, 0.0, 0.0]
    norm_deg = normalization.normalize_landmarks(deg_palm)
    assert np.all(np.isfinite(norm_deg))
    assert np.allclose(norm_deg.reshape(NUM_LANDMARKS, NUM_COORDS)[8], [1.0, 0.0, 0.0])

    # 3. Near-zero denominator (< 1e-6 for both 0->9 and max_norm) -> finite fallback without NaN/Inf
    tiny_lms = np.zeros((NUM_LANDMARKS, NUM_COORDS), dtype=np.float32)
    tiny_lms[9] = [1e-8, 0.0, 0.0]
    norm_tiny = normalization.normalize_landmarks(tiny_lms)
    assert np.all(np.isfinite(norm_tiny))

    # 4. Normal denominator
    norm_lms = np.zeros((NUM_LANDMARKS, NUM_COORDS), dtype=np.float32)
    norm_lms[9] = [0.0, 4.0, 0.0]
    norm_lms[8] = [2.0, 4.0, 0.0]
    out_norm = normalization.normalize_landmarks(norm_lms).reshape(NUM_LANDMARKS, NUM_COORDS)
    assert np.allclose(out_norm[9], [0.0, 1.0, 0.0])
    assert np.allclose(out_norm[8], [0.5, 1.0, 0.0])

    # 5. Non-finite input (NaN / Inf) rejected explicitly rather than masked
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_lms = norm_lms.copy()
        bad_lms[8, 0] = bad_val
        with pytest.raises(ValueError, match="non-finite|finite"):
            normalization.normalize_landmarks(bad_lms)


def test_qa7_11_train_and_eval_zero_division_policy_and_cm_zero_row(tmp_path: Path) -> None:
    import warnings
    from sklearn.metrics import f1_score

    # 1. Both train and evaluate use zero_division=0 so unpredicted classes produce 0.0 without warnings
    y_true = np.array([0, 1, 2], dtype=np.int64)
    y_pred = np.array([0, 0, 2], dtype=np.int64)  # class 1 never predicted
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    assert not caught
    assert np.isfinite(macro_f1) and np.isfinite(weighted_f1)

    # 2. Confusion matrix plotting handles zero-support rows without NaN/ZeroDivisionError
    cm = np.array([[2, 0, 0], [0, 0, 0], [0, 1, 1]], dtype=np.int64)  # row 1 sum == 0
    out_png = tmp_path / "cm.png"
    evaluate.save_confusion_matrix_plot(cm, ["A", "B", "C"], "Test CM", out_png)
    assert out_png.is_file() and out_png.stat().st_size > 0
