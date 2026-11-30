"""Offline feature extraction from dataset images using MediaPipe HandLandmarker."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks_python
from mediapipe.tasks.python import vision

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import (
    CLASSES,
    DEFAULT_MAX_EXTRACTION_FAILURE_RATE,
    EXTRACTION_MANIFEST_FILE,
    EXTRACTION_REPORT_FILE,
    EXTRACTION_WARNING_FAILURE_RATE,
    FEATURE_DIM,
    FEATURES_FILES,
    HAND_LANDMARKER_TASK,
    MAX_FAILED_FILE_DETAILS,
    MIN_HAND_DETECTION_CONFIDENCE,
    MIN_HAND_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MODELS_DIR,
    REPORTS_DIR,
    SPLIT_DATA_DIR,
)
from dataset import (
    CorruptImageError,
    ImageSample,
    compute_extraction_config_fingerprint,
    compute_file_sha256,
    compute_split_fingerprint,
    load_split_samples,
    read_image_bgr,
)
from normalization import normalize_landmarks

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker


def create_image_landmarker(
    model_path: Path = HAND_LANDMARKER_TASK,
    min_detection_confidence: float = MIN_HAND_DETECTION_CONFIDENCE,
) -> HandLandmarker:
    """Create a MediaPipe HandLandmarker instance in IMAGE mode."""
    if not model_path.is_file():
        raise FileNotFoundError(f"MediaPipe task file not found: {model_path}")

    base_options = mp_tasks_python.BaseOptions(model_asset_path=str(model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=min_detection_confidence,
        min_hand_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    return vision.HandLandmarker.create_from_options(options)


def _validate_failure_rate_arg(rate: float) -> float:
    if isinstance(rate, (bool, np.bool_)) or not isinstance(
        rate, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"max_failure_rate must be a float in [0.0, 1.0], got {rate!r}")
    val = float(rate)
    if not np.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"max_failure_rate must be in [0.0, 1.0], got {rate!r}")
    return val


def normalize_sample_cache_key(
    sample_path: Path,
    *,
    split_root: Path,
    split_name: str,
    fallback_label: Optional[str] = None,
) -> str:
    """Return a canonical POSIX relative path key (e.g. 'CLICK/A__img.jpg') avoiding basename collisions."""
    resolved_sample = Path(sample_path).resolve()
    resolved_split = (Path(split_root) / split_name).resolve()
    try:
        return resolved_sample.relative_to(resolved_split).as_posix()
    except ValueError:
        if fallback_label:
            return f"{fallback_label}/{resolved_sample.name}"
        return resolved_sample.as_posix()


def extract_split_features(
    split_name: str,
    landmarker: HandLandmarker,
    split_root: Path = SPLIT_DATA_DIR,
    max_failure_rate: float = DEFAULT_MAX_EXTRACTION_FAILURE_RATE,
    warning_failure_rate: float = EXTRACTION_WARNING_FAILURE_RATE,
    max_failure_details: int = MAX_FAILED_FILE_DETAILS,
    strict_dataset: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Extract normalized 63D hand landmark vectors for a given dataset split."""
    max_failure_rate = _validate_failure_rate_arg(max_failure_rate)
    samples: List[ImageSample] = load_split_samples(
        split_name, split_root=split_root, strict=strict_dataset
    )

    features_list: List[np.ndarray] = []
    label_ids: List[int] = []
    paths_list: List[str] = []
    subjects_list: List[str] = []

    class_stats = {
        cls: {
            "total": 0,
            "detected": 0,
            "failed": 0,
            "failed_no_hand": 0,
            "failed_corrupt": 0,
            "failed_read_error": 0,
            "failed_other": 0,
            "failure_rate_pct": 0.0,
        }
        for cls in CLASSES
    }
    failed_files: List[Dict[str, str]] = []
    corrupt_files: List[Dict[str, str]] = []
    total_failed_recorded = 0
    total_corrupt_recorded = 0

    def _record_failure(sample_item: ImageSample, reason: str, detail: str) -> None:
        nonlocal total_failed_recorded, total_corrupt_recorded
        cs = class_stats[sample_item.label]
        cs["failed"] += 1
        if reason == "no_hand_detected":
            cs["failed_no_hand"] += 1
        elif reason == "corrupt_image":
            cs["failed_corrupt"] += 1
            total_corrupt_recorded += 1
            if len(corrupt_files) < max_failure_details:
                corrupt_files.append(
                    {
                        "path": str(sample_item.path),
                        "split": split_name,
                        "label": sample_item.label,
                        "reason": reason,
                        "detail": detail,
                    }
                )
        elif reason == "read_error":
            cs["failed_read_error"] += 1
        else:
            cs["failed_other"] += 1

        total_failed_recorded += 1
        if len(failed_files) < max_failure_details:
            failed_files.append(
                {
                    "path": str(sample_item.path),
                    "split": split_name,
                    "label": sample_item.label,
                    "reason": reason,
                    "detail": detail,
                }
            )

    start_time = time.perf_counter()

    for idx, sample in enumerate(samples, start=1):
        class_stats[sample.label]["total"] += 1

        try:
            bgr = read_image_bgr(sample.path)
        except CorruptImageError as exc:
            _record_failure(sample, "corrupt_image", str(exc))
            continue
        except OSError as exc:
            _record_failure(sample, "read_error", str(exc))
            continue

        try:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)
        except Exception as exc:
            _record_failure(sample, "processing_error", f"{type(exc).__name__}: {exc}")
            continue

        if not result.hand_landmarks:
            _record_failure(sample, "no_hand_detected", "MediaPipe returned 0 hands")
            continue

        try:
            vec = normalize_landmarks(result.hand_landmarks[0])
        except Exception as exc:
            _record_failure(sample, "processing_error", f"Normalization error: {exc}")
            continue

        features_list.append(vec)
        label_ids.append(sample.label_id)
        paths_list.append(
            normalize_sample_cache_key(
                sample.path,
                split_root=split_root,
                split_name=split_name,
                fallback_label=sample.label,
            )
        )
        subjects_list.append(sample.subject_id)
        class_stats[sample.label]["detected"] += 1

        if idx % 500 == 0 or idx == len(samples):
            print(
                f"  [{split_name}] Processed {idx}/{len(samples)} "
                f"(detected: {len(features_list)})"
            )

    duration = time.perf_counter() - start_time

    for cls, cs in class_stats.items():
        cs["failure_rate_pct"] = (
            round(cs["failed"] / cs["total"] * 100, 2) if cs["total"] > 0 else 0.0
        )
        if cs["total"] > 0 and cs["detected"] == 0:
            print(
                f"WARNING: Class '{cls}' in split '{split_name}' had 0 detected hands "
                f"out of {cs['total']} images (100% per-class failure).",
                file=sys.stderr,
            )

    total_images = len(samples)
    detected_images = len(features_list)
    failed_images = total_images - detected_images
    failure_rate = (failed_images / total_images) if total_images > 0 else 0.0
    detection_rate_pct = round(detected_images / total_images * 100, 2) if total_images > 0 else 0.0
    failure_rate_pct = round(failure_rate * 100, 2)

    X = (
        np.vstack(features_list).astype(np.float32)
        if features_list
        else np.empty((0, FEATURE_DIM), dtype=np.float32)
    )
    y = np.asarray(label_ids, dtype=np.int64)
    paths = np.asarray(paths_list)
    subjects = np.asarray(subjects_list)

    stats = {
        "split": split_name,
        "total_images": total_images,
        "detected_images": detected_images,
        "failed_images": failed_images,
        "failed_no_hand": sum(c["failed_no_hand"] for c in class_stats.values()),
        "failed_corrupt": sum(c["failed_corrupt"] for c in class_stats.values()),
        "failed_read_error": sum(c["failed_read_error"] for c in class_stats.values()),
        "failed_other": sum(c["failed_other"] for c in class_stats.values()),
        "detection_rate_pct": detection_rate_pct,
        "failure_rate_pct": failure_rate_pct,
        "corrupt_images": total_corrupt_recorded,
        "corrupt_files": corrupt_files,
        "corrupt_files_truncated": total_corrupt_recorded > len(corrupt_files),
        "failed_files": failed_files,
        "failed_files_truncated": total_failed_recorded > len(failed_files),
        "duration_seconds": round(duration, 2),
        "per_class": class_stats,
    }

    if total_images > 0 and detected_images == 0:
        raise RuntimeError(
            f"Extraction produced 0 valid feature vectors out of {total_images} images "
            f"in split '{split_name}' (100% failure)."
        )

    if failure_rate > max_failure_rate:
        raise RuntimeError(
            f"Extraction failure rate for split '{split_name}' is {failure_rate_pct:.2f}%, "
            f"exceeding max_failure_rate={max_failure_rate * 100:.2f}%."
        )

    if failure_rate > warning_failure_rate:
        warnings.warn(
            f"High extraction failure rate in split '{split_name}': {failure_rate_pct:.2f}% "
            f"({failed_images}/{total_images} failed).",
            UserWarning,
            stacklevel=2,
        )

    return X, y, paths, subjects, stats


def _update_manifest_entry(manifest_path: Path, split_name: str, entry: Dict) -> None:
    """Safely update one split entry in extraction_manifest.json (fail-loud on corrupt manifest)."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Dict] = {}
    if manifest_path.is_file():
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Corrupt extraction manifest {manifest_path}: {exc}. "
                "Refusing to overwrite existing provenance."
            ) from exc
        if not isinstance(loaded, dict):
            raise ValueError(
                f"Extraction manifest {manifest_path} must contain a JSON object, "
                f"got {type(loaded).__name__}."
            )
        manifest = loaded
    manifest[split_name] = entry
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    with open(tmp_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    os.replace(tmp_manifest, manifest_path)


def run_extraction(
    splits: List[str],
    landmarker: HandLandmarker,
    split_root: Path = SPLIT_DATA_DIR,
    features_files: Optional[Dict[str, Path]] = None,
    manifest_path: Path = EXTRACTION_MANIFEST_FILE,
    report_path: Path = EXTRACTION_REPORT_FILE,
    task_path: Path = HAND_LANDMARKER_TASK,
    max_failure_rate: float = DEFAULT_MAX_EXTRACTION_FAILURE_RATE,
    min_detection_confidence: float = MIN_HAND_DETECTION_CONFIDENCE,
) -> Dict[str, Dict]:
    """Run extraction with atomic cache writes and manifest provenance tracking."""
    target_files = features_files if features_files is not None else FEATURES_FILES
    run_id = uuid.uuid4().hex
    config_fp = compute_extraction_config_fingerprint(
        task_path=task_path,
        min_detection_confidence=min_detection_confidence,
    )
    summary_report: Dict[str, Dict] = {}

    for split_name in splits:
        out_file = Path(target_files[split_name])
        out_file.parent.mkdir(parents=True, exist_ok=True)

        _update_manifest_entry(
            manifest_path,
            split_name,
            {
                "split": split_name,
                "status": "in_progress",
                "run_id": run_id,
                "cache_file": str(out_file),
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )

        try:
            print(f"\nExtracting features for split: {split_name}...")
            dataset_fp = compute_split_fingerprint(split_name, split_root=split_root)
            X, y, paths, subjects, stats = extract_split_features(
                split_name,
                landmarker,
                split_root=split_root,
                max_failure_rate=max_failure_rate,
            )

            tmp_npz = out_file.with_name(f"{out_file.stem}.tmp.{run_id}.npz")
            np.savez_compressed(
                tmp_npz,
                X=X,
                y=y,
                paths=paths,
                subjects=subjects,
                classes=np.asarray(CLASSES),
                run_id=np.asarray(run_id),
                dataset_fingerprint=np.asarray(dataset_fp),
                config_fingerprint=np.asarray(config_fp),
            )
            os.replace(tmp_npz, out_file)

            cache_sha = compute_file_sha256(out_file)
            _update_manifest_entry(
                manifest_path,
                split_name,
                {
                    "split": split_name,
                    "status": "completed",
                    "run_id": run_id,
                    "cache_file": str(out_file),
                    "cache_sha256": cache_sha,
                    "dataset_fingerprint": dataset_fp,
                    "config_fingerprint": config_fp,
                    "num_samples": int(X.shape[0]),
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )

            summary_report[split_name] = stats
            print(
                f"Saved {X.shape[0]} samples (shape={X.shape}, "
                f"failed={stats['failed_images']}/{stats['total_images']} "
                f"[{stats['failure_rate_pct']}%]) -> {out_file} in {stats['duration_seconds']}s"
            )
        except Exception as exc:
            _update_manifest_entry(
                manifest_path,
                split_name,
                {
                    "split": split_name,
                    "status": "aborted",
                    "aborted_run_id": run_id,
                    "cache_file": str(out_file),
                    "error": f"{type(exc).__name__}: {exc}",
                    "aborted_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            raise

    report_path.parent.mkdir(parents=True, exist_ok=True)
    if report_path.is_file():
        with open(report_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        existing.update(summary_report)
        summary_report = existing

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved extraction summary -> {report_path}")
    return summary_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract 63D MediaPipe landmark features for train/val/test."
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
        help="Dataset splits to process.",
    )
    parser.add_argument(
        "--max-failure-rate",
        type=float,
        default=DEFAULT_MAX_EXTRACTION_FAILURE_RATE,
        help="Abort extraction if failure rate exceeds this fraction in [0.0, 1.0].",
    )
    args = parser.parse_args()
    try:
        max_failure_rate = _validate_failure_rate_arg(args.max_failure_rate)
    except ValueError as exc:
        parser.error(str(exc))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Initializing MediaPipe HandLandmarker from: {HAND_LANDMARKER_TASK}")
    landmarker = create_image_landmarker()

    try:
        run_extraction(
            splits=args.splits,
            landmarker=landmarker,
            max_failure_rate=max_failure_rate,
        )
    finally:
        landmarker.close()


if __name__ == "__main__":
    main()
