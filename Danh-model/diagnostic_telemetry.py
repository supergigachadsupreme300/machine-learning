"""Opt-in JSONL diagnostic telemetry for Phase 15 real-time & HITL debugging.

Strictly read-only with respect to predictions and mouse actions: recording an
event never alters PredictionResult, GestureSmoother state, ActionOutcome, or
MouseBackend behavior. Disabled by default unless ``--diagnostic-log`` is set.
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Tuple


class DiagnosticTelemetryLogger:
    """Append structured per-frame pipeline telemetry to a JSONL file when enabled."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.log_path, "a", encoding="utf-8")
        self._t0_perf = time.perf_counter()
        self._prev_frame_perf: Optional[float] = None

        self.frame_id = 0
        self.dropped_frame_count = 0
        self.no_hand_frame_count = 0
        self.low_confidence_count = 0
        self.hand_detected_count = 0
        self._gesture_wait_start_perf: Optional[float] = None
        self._gesture_wait_frames = 0
        self._closed = False

    def record_frame(
        self,
        *,
        frame_perf: float,
        read_success: bool,
        frame_width: int,
        frame_height: int,
        fps: float,
        res: Optional[Any],
        threshold: float,
        incoming_label: Optional[str],
        prev_run_label: Optional[str],
        prev_run_count: int,
        smoother: Any,
        emitted_stable_label: Optional[str],
        index_tip: Optional[Tuple[float, float]],
        config: Any,
        outcome: Optional[Any],
        manager: Any,
        pause_reason: str,
        failsafe_triggered: bool,
        backend: Any,
        live: bool,
        stage_timings: Optional[dict[str, Optional[float]]] = None,
        ground_truth: Optional[str] = None,
    ) -> Optional[dict]:
        """Serialize and write one frame record; returns the dict or None if disabled/errored."""
        if self._closed:
            return None

        self.frame_id += 1
        if not read_success:
            self.dropped_frame_count += 1

        interval_ms = (
            round((frame_perf - self._prev_frame_perf) * 1000.0, 2)
            if self._prev_frame_perf is not None
            else None
        )
        self._prev_frame_perf = frame_perf

        landmarks = getattr(res, "landmarks", None) if res is not None else None
        landmark_count = len(landmarks) if landmarks is not None else 0
        hand_detected = bool(res is not None and getattr(res, "status", "NO_HAND") != "NO_HAND")
        landmark_valid = bool(hand_detected and landmark_count == 21)

        if res is not None:
            status = getattr(res, "status", "NO_HAND")
            if status == "NO_HAND":
                self.no_hand_frame_count += 1
            else:
                self.hand_detected_count += 1
                if status == "LOW_CONFIDENCE":
                    self.low_confidence_count += 1

        detection_rate = round(self.hand_detected_count / max(self.frame_id, 1), 4)

        # Track smoother reset reason and confirmation latency safely from before/after state.
        reset_reason: Optional[str] = None
        if incoming_label is None:
            if prev_run_label is not None:
                reset_reason = getattr(res, "status", "NONE")
            self._gesture_wait_start_perf = None
            self._gesture_wait_frames = 0
        elif prev_run_label != incoming_label:
            if prev_run_label is not None:
                reset_reason = "LABEL_CHANGED"
            self._gesture_wait_start_perf = frame_perf
            self._gesture_wait_frames = 1
        else:
            if self._gesture_wait_start_perf is None:
                self._gesture_wait_start_perf = frame_perf
                self._gesture_wait_frames = 1
            else:
                self._gesture_wait_frames += 1

        frames_until_stable: Optional[int] = None
        time_until_stable_ms: Optional[float] = None
        if (
            emitted_stable_label is not None
            and getattr(smoother, "run_count", 0) == getattr(smoother, "stable_frames", 1)
            and self._gesture_wait_start_perf is not None
        ):
            frames_until_stable = self._gesture_wait_frames
            time_until_stable_ms = round((frame_perf - self._gesture_wait_start_perf) * 1000.0, 2)

        try:
            actual_cursor = list(backend.get_cursor_pos())
        except Exception:
            actual_cursor = None

        outcome_action = getattr(outcome, "action", None)
        req_coords: Optional[list[int]] = None
        if outcome_action in ("MOVE", "DRAG_MOVE") and actual_cursor is not None:
            req_coords = actual_cursor

        raw_top = getattr(res, "top_probabilities", None) if res is not None else None
        raw_cls_probs = getattr(res, "class_probabilities", None) if res is not None else None
        if raw_top is None and isinstance(raw_cls_probs, dict) and raw_cls_probs:
            raw_top = sorted(raw_cls_probs.items(), key=lambda kv: kv[1], reverse=True)[:3]

        top_3_records = (
            [
                {"class": str(lbl), "probability": round(float(prob), 4)}
                for lbl, prob in raw_top[:3]
            ]
            if raw_top
            else []
        )
        top_1 = top_3_records[0] if len(top_3_records) >= 1 else None
        top_2 = top_3_records[1] if len(top_3_records) >= 2 else None
        top_3 = top_3_records[2] if len(top_3_records) >= 3 else None

        tracked_probs = (
            {
                cname: round(float(raw_cls_probs[cname]), 4)
                if cname in raw_cls_probs
                else None
                for cname in (
                    "ZOOM_IN",
                    "ZOOM_OUT",
                    "MOUSE_LEFT",
                    "MOUSE_RIGHT",
                    "SCROLL_LEFT",
                    "SCROLL_RIGHT",
                )
            }
            if isinstance(raw_cls_probs, dict)
            else None
        )

        raw_ks = getattr(res, "kernel_similarity", None) if res is not None else None
        kernel_sim_val = round(float(raw_ks), 4) if raw_ks is not None else None
        raw_mp_ms = getattr(res, "mediapipe_latency_ms", None) if res is not None else None
        raw_feat_ms = (
            getattr(res, "feature_extraction_latency_ms", None) if res is not None else None
        )
        raw_svm_ms = getattr(res, "svm_latency_ms", None) if res is not None else None
        timings = dict(stage_timings) if isinstance(stage_timings, dict) else {}
        timings.setdefault(
            "mediapipe_ms", round(float(raw_mp_ms), 3) if raw_mp_ms is not None else None
        )
        timings.setdefault(
            "feature_extraction_ms",
            round(float(raw_feat_ms), 3) if raw_feat_ms is not None else None,
        )
        timings.setdefault(
            "svm_ms", round(float(raw_svm_ms), 3) if raw_svm_ms is not None else None
        )
        timings.setdefault("total_frame_ms", interval_ms)

        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "t_rel_ms": round((frame_perf - self._t0_perf) * 1000.0, 2),
            "frame_id": self.frame_id,
            "ground_truth": ground_truth,
            "camera": {
                "read_success": read_success,
                "width": frame_width,
                "height": frame_height,
                "frame_interval_ms": interval_ms,
                "fps": round(fps, 2),
                "dropped_frame_count": self.dropped_frame_count,
            },
            "mediapipe": {
                "hand_detected": hand_detected,
                "landmark_count": landmark_count,
                "landmark_valid": landmark_valid,
                "no_hand_frame_count": self.no_hand_frame_count,
                "detection_rate": detection_rate,
                "processing_latency_ms": timings.get("mediapipe_ms"),
            },
            "svm": {
                "raw_label": getattr(res, "raw_label", None),
                "predicted_label": getattr(res, "label", None),
                "confidence": round(float(getattr(res, "confidence", 0.0)), 4),
                "status": getattr(res, "status", None),
                "inference_latency_ms": round(float(getattr(res, "latency_ms", 0.0)), 3),
                "feature_extraction_latency_ms": timings.get("feature_extraction_ms"),
                "svm_latency_ms": timings.get("svm_ms"),
                "low_confidence_count": self.low_confidence_count,
                "top_1_class": top_1["class"] if top_1 else getattr(res, "raw_label", None),
                "top_1_probability": (
                    top_1["probability"]
                    if top_1
                    else round(float(getattr(res, "confidence", 0.0)), 4)
                ),
                "top_2_class": top_2["class"] if top_2 else None,
                "top_2_probability": top_2["probability"] if top_2 else None,
                "top_3_class": top_3["class"] if top_3 else None,
                "top_3_probability": top_3["probability"] if top_3 else None,
                "top_3": top_3_records,
                "tracked_probabilities": tracked_probs,
                "kernel_similarity": kernel_sim_val,
            },
            "timings_ms": timings,
            "threshold_filter": {
                "configured_threshold": threshold,
                "accepted": bool(res is not None and getattr(res, "status", None) == "OK"),
                "rejection_reason": (
                    getattr(res, "status", None)
                    if res is not None and getattr(res, "status", None) != "OK"
                    else None
                ),
            },
            "smoother": {
                "incoming_label": incoming_label,
                "previous_label": prev_run_label,
                "previous_run_count": prev_run_count,
                "current_label": getattr(smoother, "run_label", None),
                "current_run_count": getattr(smoother, "run_count", 0),
                "required_stable_frames": getattr(smoother, "stable_frames", 0),
                "emitted_stable_label": emitted_stable_label,
                "reset_reason": reset_reason,
                "frames_until_stable": frames_until_stable,
                "time_until_stable_ms": time_until_stable_ms,
            },
            "command_manager": {
                "stable_label": emitted_stable_label,
                "index_tip": list(index_tip) if index_tip is not None else None,
                "pointer_mode": getattr(config, "pointer_mode", None),
                "mouse_down_mode": getattr(config, "mouse_down_mode", None),
                "action_name": outcome_action,
                "action_executed": bool(getattr(outcome, "executed", False)),
                "action_reason": getattr(outcome, "reason", None),
                "drag_state": bool(getattr(manager, "is_dragging", False)),
                "cooldown_blocked": bool(outcome_action and outcome_action.endswith("_COOLDOWN")),
                "latched_blocked": bool(outcome_action and outcome_action.endswith("_LATCHED")),
                "pause_state": bool(getattr(manager, "paused", False)),
                "pause_reason": pause_reason,
                "failsafe_state": failsafe_triggered,
            },
            "backend": {
                "backend_type": type(backend).__name__,
                "live_enabled": live,
                "dpi_mode": getattr(backend, "dpi_mode", None),
                "send_failure_count": getattr(backend, "send_failure_count", 0),
                "last_send_error": getattr(backend, "last_send_error", None),
                "requested_action": outcome_action,
                "requested_coordinates": req_coords,
                "actual_cursor_position": actual_cursor,
            },
        }

        try:
            self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._fh.flush()
        except OSError as exc:
            self._closed = True
            warnings.warn(
                f"Diagnostic telemetry write failed for {self.log_path}: {exc}; disabling telemetry.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
        return record

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._fh.close()
            except OSError:
                pass
