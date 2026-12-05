"""Stateless single-frame gesture prediction and external consecutive-frame smoother.

Architecture note (QA7-09):
- ``GesturePredictor.predict_bgr()`` performs stateless single-frame inference
  (MediaPipe HandLandmarker + 63D normalization + calibrated SVM probabilities +
  confidence/OOD gating). It intentionally does NOT perform probability smoothing
  or temporal stabilization internally.
- ``GestureSmoother`` performs consecutive-frame confirmation (gesture stabilization)
  in real-time caller loops such as ``camera_test.py`` and ``virtual_mouse.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

import cv2
import joblib
import mediapipe as mp
import numpy as np
import sklearn
from mediapipe.tasks import python as mp_tasks_python
from mediapipe.tasks.python import vision

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import (
    BEST_MODEL_FILE,
    CLASSES,
    CLASSES_FILE,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_OOD_MIN_KERNEL_SIMILARITY,
    DEFAULT_SMOOTHING_WINDOW,
    FEATURE_DIM,
    HAND_LANDMARKER_TASK,
    METADATA_FILE,
    MIN_HAND_DETECTION_CONFIDENCE,
    MIN_HAND_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
)
from dataset import CorruptImageError, read_image_bgr
from normalization import normalize_landmarks

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
        VisionTaskRunningMode as RunningModeType,
    )
else:
    RunningModeType = Any


@dataclass
class PredictionResult:
    status: str  # "OK" | "LOW_CONFIDENCE" | "NO_HAND"
    label: Optional[str]
    raw_label: Optional[str]
    confidence: float
    latency_ms: float
    landmarks: Optional[List] = None
    top_probabilities: Optional[List[tuple[str, float]]] = None
    class_probabilities: Optional[dict[str, float]] = None
    kernel_similarity: Optional[float] = None
    mediapipe_latency_ms: Optional[float] = None
    feature_extraction_latency_ms: Optional[float] = None
    svm_latency_ms: Optional[float] = None


def validate_ood_min_kernel_similarity(similarity: float) -> float:
    """Validate RBF OOD minimum kernel similarity threshold in [0.0, 1.0]."""
    if isinstance(similarity, (bool, np.bool_)) or not isinstance(
        similarity, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"ood_min_kernel_similarity must be a numeric value in [0.0, 1.0], got {similarity!r}."
        )
    val = float(similarity)
    if not np.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(
            f"ood_min_kernel_similarity must be within [0.0, 1.0], got {similarity!r}."
        )
    return val


def validate_confidence_threshold(threshold: float) -> float:
    """Validate confidence threshold is a finite number in [0.0, 1.0]."""
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"confidence_threshold must be a numeric value in [0.0, 1.0], got {threshold!r}."
        )
    val = float(threshold)
    if not np.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(
            f"confidence_threshold must be within [0.0, 1.0], got {threshold!r}."
        )
    return val


def validate_stable_frames(stable_frames: int) -> int:
    """Validate smoothing window size is an integer >= 1 without silent clamping."""
    if isinstance(stable_frames, (bool, np.bool_)) or not isinstance(
        stable_frames, (int, np.integer)
    ):
        raise ValueError(
            f"stable_frames must be an integer >= 1, got {stable_frames!r}."
        )
    val = int(stable_frames)
    if val < 1:
        raise ValueError(f"stable_frames must be >= 1, got {stable_frames!r}.")
    return val


def validate_release_frames(release_frames: int) -> int:
    """Validate release hysteresis frame count is an integer >= 0."""
    if isinstance(release_frames, (bool, np.bool_)) or not isinstance(
        release_frames, (int, np.integer)
    ):
        raise ValueError(
            f"release_frames must be an integer >= 0, got {release_frames!r}."
        )
    val = int(release_frames)
    if val < 0:
        raise ValueError(f"release_frames must be >= 0, got {release_frames!r}.")
    return val


class GestureSmoother:
    """Temporal state stabilizer using consecutive-frame confirmation and release hysteresis.

    Semantics:
    - Confirmation threshold: requires ``stable_frames`` (N >= 1) consecutive
      calls to ``update(label)`` with the same non-empty string label before
      confirming that gesture. Confidence gating (``conf >= threshold``) must be
      applied upstream (passing ``None`` when below threshold or no hand).
    - Release hysteresis: once confirmed, passing ``None`` holds the confirmed
      gesture for up to ``release_frames`` (default 0) missed frames before
      resetting to ``None`` to tolerate brief single-frame detection dropouts.
    - Label switch: passing a different non-empty label resets the run count to
      1 for the new label (requiring ``stable_frames`` consecutive frames to confirm).
    """

    def __init__(
        self,
        stable_frames: int = DEFAULT_SMOOTHING_WINDOW,
        release_frames: int = 0,
    ):
        self.stable_frames: int = validate_stable_frames(stable_frames)
        self.release_frames: int = validate_release_frames(release_frames)
        self._run_label: Optional[str] = None
        self._run_count: int = 0
        self._miss_count: int = 0

    @property
    def run_label(self) -> Optional[str]:
        return self._run_label

    @property
    def run_count(self) -> int:
        return self._run_count

    @property
    def miss_count(self) -> int:
        return self._miss_count

    @property
    def is_stable(self) -> bool:
        return self._run_label is not None and self._run_count >= self.stable_frames

    def update(self, label: Optional[str]) -> Optional[str]:
        """Feed one upstream prediction (or None) and return stabilized state or None."""
        if label is None:
            if self.is_stable and self.release_frames > 0:
                self._miss_count += 1
                if self._miss_count <= self.release_frames:
                    return self._run_label
            self.reset()
            return None
        if not isinstance(label, str) or not label.strip():
            raise ValueError(
                f"GestureSmoother.update() expects a non-empty string or None, got {label!r}."
            )

        self._miss_count = 0
        if label == self._run_label:
            self._run_count += 1
        else:
            self._run_label = label
            self._run_count = 1

        if self._run_count >= self.stable_frames:
            return self._run_label
        return None

    def reset(self) -> None:
        """Clear consecutive gesture tracking state."""
        self._run_label = None
        self._run_count = 0
        self._miss_count = 0


def _load_and_validate_classes(classes_path: Path) -> List[str]:
    """Load classes.json and validate structure, uniqueness, and alignment with CLASSES."""
    if not classes_path.is_file():
        raise FileNotFoundError(
            f"Classes mapping file not found: {classes_path}. "
            "Cannot guarantee safe label mapping."
        )

    try:
        with open(classes_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in classes file {classes_path}: {exc}") from exc

    if (
        not isinstance(loaded, list)
        or not loaded
        or not all(isinstance(item, str) and item.strip() for item in loaded)
    ):
        raise ValueError(
            f"Classes file {classes_path} must contain a non-empty list of class names."
        )

    if len(set(loaded)) != len(loaded):
        raise ValueError(f"Duplicate class names found in {classes_path}: {loaded}")

    if loaded != list(CLASSES):
        raise ValueError(
            f"Class mapping in {classes_path} does not match configured CLASSES. "
            f"Expected {list(CLASSES)}, got {loaded}."
        )

    return loaded


def _validate_pipeline(pipeline: Any, classes: List[str]) -> List[int]:
    """Validate that loaded model pipeline supports predict_proba and valid class IDs."""
    if not hasattr(pipeline, "predict_proba") or not callable(pipeline.predict_proba):
        raise ValueError("Loaded model artifact does not expose a callable predict_proba().")

    if not hasattr(pipeline, "classes_"):
        raise ValueError("Loaded model artifact is missing required 'classes_' attribute.")

    raw_classes = list(pipeline.classes_)
    if not raw_classes:
        raise ValueError("Loaded model 'classes_' attribute is empty.")

    validated_ids: List[int] = []
    for cid in raw_classes:
        if isinstance(cid, (bool, np.bool_)) or not isinstance(cid, (int, np.integer)):
            raise ValueError(
                f"Model classes_ must contain integer class IDs matching classes.json indices, "
                f"got {cid!r} ({type(cid).__name__})."
            )
        int_cid = int(cid)
        if int_cid < 0 or int_cid >= len(classes):
            raise ValueError(
                f"Model class ID {int_cid} is out of valid range [0, {len(classes) - 1}] "
                f"for classes.json."
            )
        validated_ids.append(int_cid)

    if len(set(validated_ids)) != len(validated_ids):
        raise ValueError(f"Duplicate class IDs in model.classes_: {validated_ids}")

    return validated_ids


def _parse_version_tuple(version_str: str) -> tuple[int, ...]:
    """Parse a semantic version string such as '1.9.1' into integer parts."""
    if not isinstance(version_str, str) or not version_str.strip():
        raise ValueError(f"Invalid version string: {version_str!r}")
    parts = []
    for token in version_str.strip().split("."):
        digits = ""
        for ch in token:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            raise ValueError(f"Cannot parse version component {token!r} in {version_str!r}")
        parts.append(int(digits))
    if len(parts) < 2:
        raise ValueError(f"Version string must include major.minor, got {version_str!r}")
    return tuple(parts)


def _validate_sklearn_version(
    artifact_version: Any,
    runtime_version: str = sklearn.__version__,
    allow_version_mismatch: bool = False,
) -> None:
    """Enforce scikit-learn version compatibility policy for loaded artifacts.

    Policy:
    - Major or minor mismatch (e.g. 1.8.x vs 1.9.x) is rejected with ValueError
      unless ``allow_version_mismatch=True`` (which emits a warning).
    - Patch-only difference (same major.minor) emits a UserWarning.
    """
    if not isinstance(artifact_version, str) or not artifact_version.strip():
        raise ValueError("Metadata is missing valid 'sklearn_version' string.")

    art_tuple = _parse_version_tuple(artifact_version)
    run_tuple = _parse_version_tuple(runtime_version)

    if art_tuple[:2] != run_tuple[:2]:
        msg = (
            f"Incompatible scikit-learn version: artifact built with {artifact_version}, "
            f"current runtime is {runtime_version}. "
            f"Install pinned dependencies from Danh-model/requirements.txt or retrain in this environment."
        )
        if allow_version_mismatch:
            warnings.warn(msg, UserWarning, stacklevel=3)
        else:
            raise ValueError(msg)
    elif art_tuple != run_tuple:
        warnings.warn(
            f"Patch version difference for scikit-learn: artifact={artifact_version}, "
            f"runtime={runtime_version}.",
            UserWarning,
            stacklevel=3,
        )


def _validate_metadata_if_present(
    metadata_path: Optional[Path],
    classes: List[str],
    require_exists: bool = True,
    allow_version_mismatch: bool = False,
) -> Optional[dict]:
    """Validate model metadata presence, classes, feature dimensions, and sklearn version."""
    if metadata_path is None:
        if require_exists:
            raise FileNotFoundError("Metadata path is required when require_metadata=True.")
        return None
    if not metadata_path.is_file():
        if require_exists:
            raise FileNotFoundError(
                f"Metadata file not found: {metadata_path}. "
                "Cannot verify artifact provenance and scikit-learn version compatibility."
            )
        warnings.warn(
            f"Metadata file missing ({metadata_path}); skipping version verification.",
            UserWarning,
            stacklevel=2,
        )
        return None

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in metadata file {metadata_path}: {exc}") from exc

    if not isinstance(meta, dict):
        raise ValueError(f"Metadata file {metadata_path} must contain a JSON object.")

    if "classes" in meta and meta["classes"] != classes:
        raise ValueError(
            f"Metadata classes mismatch in {metadata_path}: "
            f"expected {classes}, got {meta['classes']}."
        )
    if "num_classes" in meta:
        is_subset_meta = bool(meta.get("subset_mode", False))
        trained_ids = meta.get("trained_class_ids")
        if is_subset_meta:
            if not isinstance(trained_ids, list) or meta["num_classes"] != len(trained_ids):
                raise ValueError(
                    f"Subset metadata num_classes mismatch in {metadata_path}: "
                    f"num_classes={meta['num_classes']} vs trained_class_ids={trained_ids}."
                )
        elif meta["num_classes"] != len(classes):
            raise ValueError(
                f"Metadata num_classes mismatch in {metadata_path}: "
                f"expected {len(classes)}, got {meta['num_classes']}."
            )
    if "feature_dim" in meta and meta["feature_dim"] != FEATURE_DIM:
        raise ValueError(
            f"Metadata feature_dim mismatch in {metadata_path}: "
            f"expected {FEATURE_DIM}, got {meta['feature_dim']}."
        )

    if "sklearn_version" not in meta:
        if require_exists:
            raise ValueError(
                f"Metadata file {metadata_path} is missing 'sklearn_version'."
            )
    else:
        _validate_sklearn_version(
            meta["sklearn_version"],
            allow_version_mismatch=allow_version_mismatch,
        )

    return meta


class GesturePredictor:
    """Stateless single-frame MediaPipe HandLandmarker + SVM RBF gesture predictor.

    Does not apply temporal smoothing internally; callers needing consecutive-frame
    confirmation should feed ``res.label`` into ``GestureSmoother``.
    """

    def __init__(
        self,
        model_path: Path = BEST_MODEL_FILE,
        classes_path: Path = CLASSES_FILE,
        task_path: Path = HAND_LANDMARKER_TASK,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        running_mode: RunningModeType = vision.RunningMode.IMAGE,
        metadata_path: Optional[Path] = None,
        require_metadata: bool = True,
        allow_version_mismatch: bool = False,
        ood_min_kernel_similarity: float = DEFAULT_OOD_MIN_KERNEL_SIMILARITY,
    ):
        model_path = Path(model_path)
        classes_path = Path(classes_path)
        task_path = Path(task_path)

        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not task_path.is_file():
            resolved_task = task_path.resolve()
            raise FileNotFoundError(
                f"MediaPipe task file not found at expected path: {resolved_task}. "
                f"Place 'hand_landmarker.task' at '{resolved_task}' or update HAND_LANDMARKER_TASK in "
                f"'{MODULE_DIR / 'config.py'}'."
            )

        self.classes: List[str] = _load_and_validate_classes(classes_path)

        try:
            self.pipeline = joblib.load(model_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load model artifact {model_path}: {exc}") from exc

        self._model_class_ids: List[int] = _validate_pipeline(self.pipeline, self.classes)

        resolved_meta_path = (
            Path(metadata_path)
            if metadata_path is not None
            else (METADATA_FILE if model_path == BEST_MODEL_FILE else model_path.parent / "metadata.json")
        )
        self.metadata = _validate_metadata_if_present(
            resolved_meta_path,
            self.classes,
            require_exists=require_metadata,
            allow_version_mismatch=allow_version_mismatch,
        )
        if self.metadata is not None and self.metadata.get("subset_mode") is False:
            if len(self._model_class_ids) != len(self.classes) or self._model_class_ids != list(
                range(len(self.classes))
            ):
                raise ValueError(
                    f"Pipeline classes_ ({self._model_class_ids}) do not match full classes.json "
                    f"mapping ({len(self.classes)} classes) for non-subset model."
                )

        self.confidence_threshold = validate_confidence_threshold(confidence_threshold)
        self.ood_min_kernel_similarity = validate_ood_min_kernel_similarity(
            ood_min_kernel_similarity
        )
        self.running_mode = running_mode
        self._ood_scaler, self._ood_sv, self._ood_gamma = self._extract_rbf_support_state()

        base_options = mp_tasks_python.BaseOptions(model_asset_path=str(task_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=running_mode,
            num_hands=1,
            min_hand_detection_confidence=MIN_HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = 0

    def _extract_rbf_support_state(self) -> tuple[Any, Optional[np.ndarray], Optional[float]]:
        """Extract fitted scaler, support vectors, and RBF gamma for OOD distance checks."""
        named_steps = getattr(self.pipeline, "named_steps", None)
        if not isinstance(named_steps, dict):
            return None, None, None
        scaler = named_steps.get("scaler")
        svm_step = named_steps.get("svm")
        inner = None
        if svm_step is not None:
            calibrated = getattr(svm_step, "calibrated_classifiers_", None)
            if calibrated:
                inner = getattr(calibrated[0], "estimator", None)
            elif hasattr(svm_step, "support_vectors_"):
                inner = svm_step
        sv = getattr(inner, "support_vectors_", None) if inner is not None else None
        gamma = getattr(inner, "_gamma", None) if inner is not None else None
        if scaler is None or sv is None or gamma is None:
            return None, None, None
        try:
            sv_arr = np.asarray(sv, dtype=np.float64)
            gamma_f = float(gamma)
        except (TypeError, ValueError):
            return None, None, None
        if sv_arr.ndim != 2 or sv_arr.shape[0] == 0 or not np.isfinite(gamma_f) or gamma_f <= 0.0:
            return None, None, None
        return scaler, sv_arr, gamma_f

    def _compute_max_kernel_similarity(self, features: np.ndarray) -> Optional[float]:
        """Return max exp(-gamma * ||x_scaled - sv||^2) over fitted support vectors."""
        if self._ood_scaler is None or self._ood_sv is None or self._ood_gamma is None:
            return None
        try:
            xs = np.asarray(self._ood_scaler.transform(features), dtype=np.float64)
            sq_dists = np.sum((self._ood_sv - xs[0]) ** 2, axis=1)
            return float(np.exp(-self._ood_gamma * float(np.min(sq_dists))))
        except Exception:
            return None

    def _predict_proba_from_features(
        self, features: np.ndarray
    ) -> tuple[str, float, List[tuple[str, float]], dict[str, float]]:
        """Run probability prediction and return top-1, top-3 list, and full class map."""
        if isinstance(features, np.ndarray) and np.issubdtype(features.dtype, np.complexfloating):
            raise ValueError(
                f"Expected real-valued feature array, got complex dtype {features.dtype}."
            )
        probs = self.pipeline.predict_proba(features)[0]
        if len(probs) != len(self.pipeline.classes_):
            raise ValueError(
                f"Probability vector length ({len(probs)}) does not match "
                f"pipeline.classes_ length ({len(self.pipeline.classes_)})."
            )
        best_idx = int(np.argmax(probs))
        raw_label = self.classes[int(self.pipeline.classes_[best_idx])]
        conf = float(probs[best_idx])
        class_probs: dict[str, float] = {
            self.classes[int(cid)]: float(prob)
            for cid, prob in zip(self.pipeline.classes_, probs)
        }
        ranked = sorted(class_probs.items(), key=lambda item: item[1], reverse=True)
        return raw_label, conf, ranked[:3], class_probs

    def _predict_from_features(self, features: np.ndarray) -> tuple[str, float]:
        """Run probability prediction and map via pipeline.classes_ safely."""
        raw_label, conf, _, _ = self._predict_proba_from_features(features)
        return raw_label, conf

    def predict_bgr(self, bgr_frame: np.ndarray) -> PredictionResult:
        """Predict static hand gesture from a BGR OpenCV image/frame."""
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        t_mp0 = time.perf_counter()
        if self.running_mode == vision.RunningMode.VIDEO:
            ts = int(time.monotonic() * 1000)
            if ts <= self._last_timestamp_ms:
                ts = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts
            mp_res = self.landmarker.detect_for_video(mp_image, ts)
        else:
            mp_res = self.landmarker.detect(mp_image)
        mp_ms = (time.perf_counter() - t_mp0) * 1000.0

        if not mp_res.hand_landmarks:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return PredictionResult(
                status="NO_HAND",
                label=None,
                raw_label=None,
                confidence=0.0,
                latency_ms=latency_ms,
                landmarks=None,
                mediapipe_latency_ms=mp_ms,
                feature_extraction_latency_ms=0.0,
                svm_latency_ms=0.0,
            )

        hand_lms = mp_res.hand_landmarks[0]
        t_feat0 = time.perf_counter()
        features = normalize_landmarks(hand_lms).reshape(1, -1)
        feat_ms = (time.perf_counter() - t_feat0) * 1000.0

        t_svm0 = time.perf_counter()
        raw_label, conf, top_3, class_probs = self._predict_proba_from_features(features)
        kernel_sim = self._compute_max_kernel_similarity(features)
        svm_ms = (time.perf_counter() - t_svm0) * 1000.0

        latency_ms = (time.perf_counter() - t0) * 1000.0
        ood_rejected = (
            kernel_sim is not None
            and self.ood_min_kernel_similarity > 0.0
            and kernel_sim < self.ood_min_kernel_similarity
        )
        if conf < self.confidence_threshold or ood_rejected:
            return PredictionResult(
                status="LOW_CONFIDENCE",
                label=None,
                raw_label=raw_label,
                confidence=conf,
                latency_ms=latency_ms,
                landmarks=hand_lms,
                top_probabilities=top_3,
                class_probabilities=class_probs,
                kernel_similarity=kernel_sim,
                mediapipe_latency_ms=mp_ms,
                feature_extraction_latency_ms=feat_ms,
                svm_latency_ms=svm_ms,
            )

        return PredictionResult(
            status="OK",
            label=raw_label,
            raw_label=raw_label,
            confidence=conf,
            latency_ms=latency_ms,
            landmarks=hand_lms,
            top_probabilities=top_3,
            class_probabilities=class_probs,
            kernel_similarity=kernel_sim,
            mediapipe_latency_ms=mp_ms,
            feature_extraction_latency_ms=feat_ms,
            svm_latency_ms=svm_ms,
        )

    def close(self) -> None:
        self.landmarker.close()


def _configure_safe_stdio() -> None:
    """Safely configure stdio streams to avoid UnicodeEncodeError on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        reconfigure: Any = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        encoding = (getattr(stream, "encoding", None) or "").lower()
        is_tty = bool(hasattr(stream, "isatty") and stream.isatty())
        try:
            if stream is sys.stderr:
                if not encoding.startswith("utf"):
                    reconfigure(encoding="utf-8", errors="replace")
                else:
                    reconfigure(errors="replace")
            elif is_tty and not encoding.startswith("utf"):
                reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            # Some wrapped/mocked streams do not support reconfigure().
            pass


def format_json_for_stream(payload: dict, stream: Any = None) -> str:
    """Serialize JSON preserving Unicode when stream supports it, else lossless ASCII escapes."""
    target = sys.stdout if stream is None else stream
    encoding = getattr(target, "encoding", None) or "utf-8"
    text_unicode = json.dumps(payload, indent=2, ensure_ascii=False)
    try:
        text_unicode.encode(encoding)
        return text_unicode
    except (UnicodeEncodeError, LookupError):
        return json.dumps(payload, indent=2, ensure_ascii=True)


def save_debug_mismatch_frame(
    bgr_frame: np.ndarray,
    *,
    image_path: Path,
    res: PredictionResult,
    expected_label: str,
    debug_dir: Path = MODULE_DIR / "debug",
    conf_threshold: float = 0.8,
) -> Optional[Path]:
    """Save a frame to ``debug_dir`` when ``confidence >= conf_threshold`` and label mismatches."""
    norm_expected = expected_label.strip().upper()
    if norm_expected not in CLASSES:
        raise ValueError(f"Unknown --expected-label {expected_label!r}; expected one of {CLASSES}.")

    predicted = res.raw_label
    if predicted is None or res.confidence < conf_threshold or predicted == norm_expected:
        return None

    out_dir = Path(debug_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", bgr_frame)
    if not ok:
        raise RuntimeError("Failed to encode debug mismatch frame as JPEG.")

    stem = Path(image_path).stem or "frame"
    base_name = f"mismatch_exp_{norm_expected}_pred_{predicted}_conf_{res.confidence:.2f}_{stem}"
    candidate = out_dir / f"{base_name}.jpg"
    idx = 1
    while candidate.exists():
        candidate = out_dir / f"{base_name}_{idx}.jpg"
        idx += 1
    candidate.write_bytes(encoded.tobytes())
    return candidate


def main() -> None:
    _configure_safe_stdio()
    parser = argparse.ArgumentParser(description="Predict gesture on a single image.")
    parser.add_argument("image_path", type=Path, help="Path to input image.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="Minimum confidence threshold.",
    )
    parser.add_argument(
        "--debug-predict",
        action="store_true",
        help="Print top-3 class probabilities and save high-confidence mismatches to debug/.",
    )
    parser.add_argument(
        "--expected-label",
        type=str,
        default=None,
        help="Expected gesture label used with --debug-predict to capture conf>=0.8 mismatches.",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=MODULE_DIR / "debug",
        help="Output folder for --debug-predict mismatch frames (default: Danh-model/debug).",
    )
    args = parser.parse_args()
    try:
        threshold = validate_confidence_threshold(args.threshold)
        expected_label: Optional[str] = None
        if args.expected_label is not None:
            expected_label = args.expected_label.strip().upper()
            if expected_label not in CLASSES:
                raise ValueError(
                    f"Unknown --expected-label {args.expected_label!r}; expected one of {CLASSES}."
                )
    except ValueError as exc:
        parser.error(str(exc))

    try:
        bgr = read_image_bgr(args.image_path)
        predictor = GesturePredictor(confidence_threshold=threshold)
        try:
            res = predictor.predict_bgr(bgr)
        finally:
            predictor.close()
    except (FileNotFoundError, IsADirectoryError, CorruptImageError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))

    payload: dict[str, Any] = {
        "image": str(args.image_path),
        "status": res.status,
        "label": res.label,
        "raw_label": res.raw_label,
        "confidence": round(res.confidence, 4),
        "latency_ms": round(res.latency_ms, 2),
    }
    if args.debug_predict:
        top_3 = [
            {"class": cls, "probability": round(float(prob), 4)}
            for cls, prob in (res.top_probabilities or [])
        ]
        payload["top_3"] = top_3
        top_summary = ", ".join(f"{item['class']}={item['probability']:.4f}" for item in top_3)
        print(f"[DEBUG-PREDICT] Top-3: {top_summary or 'NONE'}", file=sys.stderr)
        if expected_label is not None:
            saved_debug = save_debug_mismatch_frame(
                bgr,
                image_path=args.image_path,
                res=res,
                expected_label=expected_label,
                debug_dir=args.debug_dir,
            )
            if saved_debug is not None:
                payload["debug_saved_path"] = str(saved_debug)
                print(f"[DEBUG-PREDICT] Saved mismatch -> {saved_debug}", file=sys.stderr)

    output_text = format_json_for_stream(payload, sys.stdout)
    try:
        print(output_text)
    except UnicodeEncodeError:
        print(json.dumps(payload, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
