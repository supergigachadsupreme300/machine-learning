"""Real-time webcam gesture recognition display (display-only, no mouse control)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from mediapipe.tasks.python import vision

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_SMOOTHING_WINDOW
from predict import (
    GesturePredictor,
    GestureSmoother,
    PredictionResult,
    validate_confidence_threshold,
    validate_stable_frames,
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def draw_landmarks(frame: np.ndarray, landmarks) -> None:
    """Render 21 hand landmarks and bone connections onto a BGR frame."""
    h, w, _ = frame.shape
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (200, 160, 130), 2)
    for idx, (x, y) in enumerate(pts):
        color = (0, 255, 0) if idx in (0, 4, 8, 12, 16, 20) else (64, 156, 255)
        cv2.circle(frame, (x, y), 4, color, -1)


def render_hud_overlay(
    frame: np.ndarray,
    res: PredictionResult,
    stable_label: Optional[str],
    smoother: GestureSmoother,
    fps: float,
    threshold: float,
) -> None:
    """Draw semi-transparent status header and recognition metrics (display-only)."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (520, 132), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    display_label = stable_label if stable_label else f"({res.status})"
    color = (0, 255, 0) if stable_label else (0, 200, 255)

    cv2.putText(
        frame,
        f"Gesture: {display_label}",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        color,
        2,
    )
    cv2.putText(
        frame,
        f"Raw: {res.raw_label or 'None'} | Conf: {res.confidence:.2f} (thr={threshold:.2f})",
        (16, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"Stable: {smoother.run_count}/{smoother.stable_frames} | FPS: {fps:.1f} | {res.latency_ms:.1f} ms",
        (16, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (210, 210, 210),
        1,
    )
    cv2.putText(
        frame,
        "MODE: DISPLAY ONLY (Mouse disabled) | Press 'q' or ESC to quit",
        (16, 122),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (160, 220, 255),
        1,
    )


def process_frame(
    bgr_frame: np.ndarray,
    predictor: GesturePredictor,
    smoother: GestureSmoother,
    fps: float = 0.0,
    annotate: bool = True,
) -> Tuple[np.ndarray, PredictionResult, Optional[str]]:
    """Run prediction + temporal stabilization on a single BGR frame."""
    res = predictor.predict_bgr(bgr_frame)
    stable_label = smoother.update(res.label)

    out_frame = bgr_frame
    if annotate:
        if res.landmarks is not None:
            draw_landmarks(out_frame, res.landmarks)
        render_hud_overlay(
            out_frame,
            res=res,
            stable_label=stable_label,
            smoother=smoother,
            fps=fps,
            threshold=predictor.confidence_threshold,
        )
    return out_frame, res, stable_label


def run_camera_loop(
    camera_index: int = 0,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    smooth_frames: int = DEFAULT_SMOOTHING_WINDOW,
    max_frames: int = 0,
    show_window: bool = True,
) -> dict:
    """Run real-time webcam gesture display loop and return session telemetry."""
    if camera_index < 0:
        raise ValueError(f"camera_index must be >= 0, got {camera_index}")
    if max_frames < 0:
        raise ValueError(f"max_frames must be >= 0, got {max_frames}")

    threshold = validate_confidence_threshold(threshold)
    smooth_frames = validate_stable_frames(smooth_frames)

    predictor = GesturePredictor(
        confidence_threshold=threshold,
        running_mode=vision.RunningMode.VIDEO,
    )
    smoother = GestureSmoother(stable_frames=smooth_frames)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        predictor.close()
        raise RuntimeError(f"Cannot open webcam index {camera_index}")

    print(
        "Camera started in DISPLAY-ONLY mode (no virtual mouse actions). "
        "Press 'q' or ESC to quit."
    )
    prev_time = time.perf_counter()
    frames_processed = 0
    latencies_ms = []
    status_counts = {"OK": 0, "LOW_CONFIDENCE": 0, "NO_HAND": 0}
    stable_emissions = 0
    resolution = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if resolution is None:
                h, w = frame.shape[:2]
                resolution = f"{w}x{h}"

            frame = cv2.flip(frame, 1)
            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            annotated, res, stable_label = process_frame(
                frame,
                predictor=predictor,
                smoother=smoother,
                fps=fps,
                annotate=show_window,
            )

            frames_processed += 1
            latencies_ms.append(res.latency_ms)
            status_counts[res.status] = status_counts.get(res.status, 0) + 1
            if stable_label is not None:
                stable_emissions += 1

            if show_window:
                cv2.imshow("Danh-model SVM Gesture Recognition", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            if max_frames > 0 and frames_processed >= max_frames:
                break
    finally:
        cap.release()
        if show_window:
            cv2.destroyAllWindows()
        predictor.close()

    arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
    mean_ms = float(np.mean(arr))
    est_fps = round(1000.0 / mean_ms, 1) if latencies_ms and mean_ms > 0.0 else 0.0
    return {
        "camera_index": camera_index,
        "resolution": resolution,
        "frames_processed": frames_processed,
        "status_counts": status_counts,
        "stable_emissions": stable_emissions,
        "mean_latency_ms": round(mean_ms, 2),
        "p50_latency_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
        "estimated_max_fps": est_fps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time webcam gesture display (display-only mode)."
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="Confidence threshold in [0.0, 1.0].",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=DEFAULT_SMOOTHING_WINDOW,
        help="Consecutive frames required for stable gesture (>= 1).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional frame limit (0 = unlimited until 'q'/ESC).",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="Disable OpenCV GUI window (useful for headless telemetry verification).",
    )
    args = parser.parse_args()
    if args.camera < 0:
        parser.error(f"--camera must be >= 0, got {args.camera}")
    if args.max_frames < 0:
        parser.error(f"--max-frames must be >= 0, got {args.max_frames}")
    try:
        threshold = validate_confidence_threshold(args.threshold)
        smooth_frames = validate_stable_frames(args.smooth)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        summary = run_camera_loop(
            camera_index=args.camera,
            threshold=threshold,
            smooth_frames=smooth_frames,
            max_frames=args.max_frames,
            show_window=not args.no_window,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Session summary: {summary}")


if __name__ == "__main__":
    main()
