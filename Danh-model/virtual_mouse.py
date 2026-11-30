"""Virtual mouse controller integrating SVM gesture recognition with safety guardrails.

By default, runs in safe DRY-RUN mode (no OS mouse/keyboard input).
Pass ``--live`` explicitly to enable actual Win32 mouse/scroll/zoom control.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Optional, Tuple, cast

import cv2
import numpy as np
from mediapipe.tasks.python import vision

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import (
    CLASSES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_CURSOR_SPEED_PX_PER_S,
    DEFAULT_INVERT_HORIZONTAL,
    DEFAULT_RELEASE_FRAMES,
    DEFAULT_SMOOTHING_WINDOW,
)
from diagnostic_telemetry import DiagnosticTelemetryLogger
from gesture_manager import (
    ActionOutcome,
    CommandConfig,
    DryRunMouseBackend,
    GestureCommandManager,
    MouseBackend,
)
from predict import (
    GesturePredictor,
    GestureSmoother,
    PredictionResult,
    save_debug_mismatch_frame,
    validate_confidence_threshold,
    validate_release_frames,
    validate_stable_frames,
)

INDEX_FINGER_TIP_IDX = 8

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]


def _enable_dpi_awareness(user32: object) -> str:
    """Enable Windows DPI awareness before querying GetSystemMetrics."""
    try:
        set_dpi_awareness_context = getattr(
            user32, "SetProcessDpiAwarenessContext", None
        )
        if callable(set_dpi_awareness_context):
            if set_dpi_awareness_context(ctypes.c_void_p(-4)):
                return "per_monitor_v2"
    except Exception:
        pass
    try:
        shcore = getattr(ctypes.windll, "shcore", None)
        if shcore is not None and hasattr(shcore, "SetProcessDpiAwareness"):
            if shcore.SetProcessDpiAwareness(2) == 0:
                return "per_monitor_v1"
    except Exception:
        pass
    try:
        set_dpi_aware = getattr(user32, "SetProcessDPIAware", None)
        if callable(set_dpi_aware):
            if set_dpi_aware():
                return "system_aware"
    except Exception:
        pass
    return "unaware"


class Win32MouseBackend:
    """Zero-dependency Windows user32 virtual mouse backend using SendInput."""

    INPUT_MOUSE = 0
    INPUT_KEYBOARD = 1
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_WHEEL = 0x0800
    MOUSEEVENTF_HWHEEL = 0x01000
    KEYEVENTF_KEYUP = 0x0002
    VK_CONTROL = 0x11
    WHEEL_DELTA = 120

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Win32MouseBackend is supported on Windows only.")
        self._user32 = ctypes.windll.user32
        self.dpi_mode: str = _enable_dpi_awareness(self._user32)
        self._send_failure_warned: bool = False
        self.send_failure_count: int = 0
        self.last_send_error: Optional[int] = None
        self._user32.SendInput.argtypes = (
            wintypes.UINT,
            ctypes.POINTER(_INPUT),
            ctypes.c_int,
        )
        self._user32.SendInput.restype = wintypes.UINT

    def _send(self, *inputs: _INPUT) -> int:
        arr = (_INPUT * len(inputs))(*inputs)
        sent = int(self._user32.SendInput(len(inputs), arr, ctypes.sizeof(_INPUT)) or 0)
        if sent != len(inputs):
            try:
                err_code = int(ctypes.windll.kernel32.GetLastError())
            except Exception:
                err_code = 0
            self.send_failure_count += 1
            self.last_send_error = err_code
            if not self._send_failure_warned:
                self._send_failure_warned = True
                print(
                    f"WARNING: SendInput injected {sent}/{len(inputs)} event(s) "
                    f"(GetLastError={err_code}). Windows UIPI may be blocking input into an "
                    "Administrator/elevated window; focus a standard window or run with matching privileges.",
                    file=sys.stderr,
                )
        return sent

    def _mouse_event(self, flags: int, data: int = 0) -> None:
        inp = _INPUT(
            type=self.INPUT_MOUSE,
            union=_INPUT_UNION(
                mi=_MOUSEINPUT(dx=0, dy=0, mouseData=data & 0xFFFFFFFF, dwFlags=flags, time=0, dwExtraInfo=0)
            ),
        )
        self._send(inp)

    def _key_event(self, vk: int, key_up: bool = False) -> None:
        flags = self.KEYEVENTF_KEYUP if key_up else 0
        inp = _INPUT(
            type=self.INPUT_KEYBOARD,
            union=_INPUT_UNION(
                ki=_KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=0)
            ),
        )
        self._send(inp)

    def get_screen_size(self) -> Tuple[int, int]:
        return int(self._user32.GetSystemMetrics(0)), int(self._user32.GetSystemMetrics(1))

    def get_cursor_pos(self) -> Tuple[int, int]:
        pt = wintypes.POINT()
        self._user32.GetCursorPos(ctypes.byref(pt))
        return int(pt.x), int(pt.y)

    def get_virtual_screen_origin(self) -> Tuple[int, int]:
        """Return virtual desktop top-left coordinates (supports left secondary monitors)."""
        return int(self._user32.GetSystemMetrics(76)), int(self._user32.GetSystemMetrics(77))

    def move_to(self, x: int, y: int) -> None:
        w, h = self.get_screen_size()
        cx = max(0, min(w - 1, int(x)))
        cy = max(0, min(h - 1, int(y)))
        self._user32.SetCursorPos(cx, cy)

    def move_rel(self, dx: int, dy: int) -> None:
        cx, cy = self.get_cursor_pos()
        self.move_to(cx + int(dx), cy + int(dy))

    def left_click(self) -> None:
        self._mouse_event(self.MOUSEEVENTF_LEFTDOWN)
        self._mouse_event(self.MOUSEEVENTF_LEFTUP)

    def right_click(self) -> None:
        self._mouse_event(self.MOUSEEVENTF_RIGHTDOWN)
        self._mouse_event(self.MOUSEEVENTF_RIGHTUP)

    def mouse_down(self) -> None:
        self._mouse_event(self.MOUSEEVENTF_LEFTDOWN)

    def mouse_up(self) -> None:
        self._mouse_event(self.MOUSEEVENTF_LEFTUP)

    def scroll_vertical(self, ticks: int) -> None:
        self._mouse_event(self.MOUSEEVENTF_WHEEL, data=int(ticks) * self.WHEEL_DELTA)

    def scroll_horizontal(self, ticks: int) -> None:
        self._mouse_event(self.MOUSEEVENTF_HWHEEL, data=int(ticks) * self.WHEEL_DELTA)

    def zoom_in(self) -> None:
        self._key_event(self.VK_CONTROL, key_up=False)
        try:
            self.scroll_vertical(1)
        finally:
            self._key_event(self.VK_CONTROL, key_up=True)

    def zoom_out(self) -> None:
        self._key_event(self.VK_CONTROL, key_up=False)
        try:
            self.scroll_vertical(-1)
        finally:
            self._key_event(self.VK_CONTROL, key_up=True)


def check_corner_failsafe(backend: MouseBackend, corner_px: int = 2) -> bool:
    """Return True if cursor is inside primary or virtual top-left emergency corner."""
    x, y = backend.get_cursor_pos()
    if 0 <= x <= corner_px and 0 <= y <= corner_px:
        return True
    origin_getter = getattr(backend, "get_virtual_screen_origin", None)
    if callable(origin_getter):
        vx, vy = cast(Tuple[int, int], origin_getter())
        return vx <= x <= vx + corner_px and vy <= y <= vy + corner_px
    return False


def toggle_pause_state(
    manager: GestureCommandManager,
    backend: MouseBackend,
    *,
    live: bool,
    current_reason: str = "",
    smoother: Optional[GestureSmoother] = None,
) -> Tuple[bool, str]:
    """Toggle pause state, refusing resume while live cursor remains in fail-safe corner."""
    if not manager.paused:
        manager.set_paused(True)
        if smoother is not None:
            smoother.reset()
        return True, "USER"
    if live and check_corner_failsafe(backend):
        manager.set_paused(True)
        print("Cannot resume: Move the real mouse out of the top-left corner, then press 'p'.")
        return True, (current_reason or "FAIL-SAFE")
    manager.set_paused(False)
    manager.reset_all()
    if smoother is not None:
        smoother.reset()
    return False, ""


def update_fps_ema(
    prev_ema: Optional[float],
    inst_fps: float,
    alpha: float = 0.2,
) -> float:
    """Smooth instantaneous frame-rate spikes caused by USB webcam VSYNC waits."""
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise ValueError(f"alpha must be finite in (0.0, 1.0], got {alpha!r}")
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f <= 0.0 or alpha_f > 1.0:
        raise ValueError(f"alpha must be finite in (0.0, 1.0], got {alpha!r}")

    if isinstance(inst_fps, (bool, np.bool_)) or not isinstance(inst_fps, (int, float, np.integer, np.floating)):
        raise ValueError(f"inst_fps must be finite and >= 0, got {inst_fps!r}")
    fps_val = float(inst_fps)
    if not math.isfinite(fps_val) or fps_val < 0.0:
        raise ValueError(f"inst_fps must be finite and >= 0, got {inst_fps!r}")

    if prev_ema is None:
        return fps_val
    if isinstance(prev_ema, (bool, np.bool_)) or not isinstance(prev_ema, (int, float, np.integer, np.floating)):
        raise ValueError(f"prev_ema must be finite and >= 0, got {prev_ema!r}")
    prev_val = float(prev_ema)
    if not math.isfinite(prev_val) or prev_val < 0.0:
        raise ValueError(f"prev_ema must be finite and >= 0, got {prev_ema!r}")
    return alpha_f * fps_val + (1.0 - alpha_f) * prev_val


def format_hud_action_line(
    stable_label: Optional[str],
    outcome: ActionOutcome,
    config: CommandConfig,
) -> Tuple[str, Tuple[int, int, int]]:
    """Format actionable HUD feedback and color for executed vs rate-limited states."""
    action = outcome.action
    if action == "SCROLL_COOLDOWN":
        label = stable_label or "SCROLL"
        return (
            f"Action: {action} [{label} firing every {config.scroll_cooldown_s:.2f}s]",
            (0, 215, 255),
        )
    if action.endswith("_COOLDOWN"):
        return f"Action: {action} ({outcome.reason})", (0, 215, 255)
    if action.endswith("_LATCHED"):
        return f"Action: {action} (relax/change hand to re-arm)", (80, 230, 255)
    if action == "MOVE_DEADZONE":
        return f"Action: {action} (move > {config.deadzone_px:.1f}px)", (180, 210, 230)
    if outcome.executed:
        return f"Action: {action} ({outcome.reason})", (120, 255, 140)
    return f"Action: {action} ({outcome.reason})", (255, 255, 255)


def format_cursor_status_line(
    stable_label: Optional[str],
    outcome: ActionOutcome,
    paused: bool,
) -> str:
    """Format explicit cursor motion status line for HUD diagnostics."""
    if paused:
        return "Cursor: PAUSED (frozen)"
    if (
        stable_label in {"MOUSE_UP", "MOUSE_DOWN", "MOUSE_LEFT", "MOUSE_RIGHT"}
        and outcome.executed
        and outcome.action == "MOVE"
    ):
        direction = stable_label.replace("MOUSE_", "")
        return f"Cursor: MOVING {direction}"
    return "Cursor: IDLE"


def draw_virtual_mouse_hud(
    frame: np.ndarray,
    res: PredictionResult,
    stable_label: Optional[str],
    outcome: ActionOutcome,
    config: CommandConfig,
    fps: float,
    live_mode: bool,
    paused: bool,
    threshold: Optional[float] = None,
    pause_reason: str = "",
) -> None:
    """Draw landmarks (visual debug only), prediction, stable state, and cursor diagnostics."""
    h, w = frame.shape[:2]

    # Calibration ROI rectangle (only relevant in explicit landmark mode)
    if config.pointer_mode == "landmark":
        x0 = int(config.roi_margin_x * w)
        y0 = int(config.roi_margin_y * h)
        x1 = int((1.0 - config.roi_margin_x) * w)
        y1 = int((1.0 - config.roi_margin_y) * h)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (100, 180, 255), 1)

    if res.landmarks is not None and not paused:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in res.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (200, 160, 130), 2)
        for idx, (x, y) in enumerate(pts):
            color = (0, 255, 255) if idx == INDEX_FINGER_TIP_IDX else (64, 156, 255)
            radius = 6 if idx == INDEX_FINGER_TIP_IDX else 4
            cv2.circle(frame, (x, y), radius, color, -1)

    overlay = frame.copy()
    box_bottom = 224 if (paused and pause_reason == "FAIL-SAFE") else 204
    cv2.rectangle(overlay, (8, 8), (min(w - 8, 630), min(h - 8, box_bottom)), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    if paused:
        mode_str = f"PAUSED ({pause_reason})" if pause_reason else "PAUSED"
        mode_color = (0, 200, 255)
    elif live_mode:
        mode_str = "LIVE CONTROL"
        mode_color = (0, 120, 255)
    else:
        mode_str = "DRY-RUN (SAFE)"
        mode_color = (0, 255, 0)

    cv2.putText(
        frame,
        f"Mode: {mode_str} | Gesture: {stable_label or f'({res.status})'}",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        mode_color,
        2,
    )
    thresh_cmp = ""
    if threshold is not None:
        op = ">=" if res.confidence >= threshold else "<"
        thresh_cmp = f" {op} thr {threshold:.2f}"
    cv2.putText(
        frame,
        f"Status: {res.status} | Raw: {res.raw_label or 'NONE'} | Conf: {res.confidence:.2f}{thresh_cmp}",
        (16, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 235, 235),
        1,
    )
    cv2.putText(
        frame,
        f"Stable: {stable_label or 'NONE'} | {format_cursor_status_line(stable_label, outcome, paused)}",
        (16, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (180, 255, 220) if not paused else (0, 200, 255),
        1,
    )
    action_text, action_color = format_hud_action_line(stable_label, outcome, config)
    cv2.putText(
        frame,
        action_text,
        (16, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        action_color,
        1,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | {res.latency_ms:.1f} ms | Speed: {config.cursor_speed_px_per_s:.0f} px/s",
        (16, 148),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (210, 210, 210),
        1,
    )
    cv2.putText(
        frame,
        "Keys: 'p' Pause/Resume | 'q'/ESC Quit | Top-left corner: Fail-Safe",
        (16, 174),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (160, 220, 255),
        1,
    )
    if paused and pause_reason == "FAIL-SAFE":
        cv2.putText(
            frame,
            "Move real mouse out of top-left corner, then press 'p' to resume",
            (16, 198),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (80, 180, 255),
            1,
        )


def run_virtual_mouse(
    camera_index: int = 0,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    smooth_frames: int = DEFAULT_SMOOTHING_WINDOW,
    release_frames: int = DEFAULT_RELEASE_FRAMES,
    live: bool = False,
    command_config: Optional[CommandConfig] = None,
    max_frames: int = 0,
    show_window: bool = True,
    diagnostic_log: Optional[Path] = None,
    ground_truth: Optional[str] = None,
    debug_predict: bool = False,
    debug_dir: Path = MODULE_DIR / "debug",
) -> dict:
    """Run virtual mouse loop (dry-run unless live=True)."""
    if camera_index < 0:
        raise ValueError(f"camera_index must be >= 0, got {camera_index}")
    if max_frames < 0:
        raise ValueError(f"max_frames must be >= 0, got {max_frames}")

    threshold = validate_confidence_threshold(threshold)
    smooth_frames = validate_stable_frames(smooth_frames)
    release_frames = validate_release_frames(release_frames)
    norm_ground_truth: Optional[str] = None
    if ground_truth is not None:
        norm_ground_truth = ground_truth.strip().upper()
        if norm_ground_truth not in CLASSES:
            raise ValueError(f"Unknown ground_truth {ground_truth!r}; expected one of {CLASSES}.")
    cfg = command_config if command_config is not None else CommandConfig()

    backend: MouseBackend = Win32MouseBackend() if live else DryRunMouseBackend()
    manager = GestureCommandManager(backend=backend, config=cfg)

    cap = None
    predictor: Optional[GesturePredictor] = None
    telemetry: Optional[DiagnosticTelemetryLogger] = None
    loop_started = False

    try:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open webcam index {camera_index}")
        predictor = GesturePredictor(
            confidence_threshold=threshold,
            running_mode=vision.RunningMode.VIDEO,
        )

        smoother = GestureSmoother(
            stable_frames=smooth_frames,
            release_frames=release_frames,
        )

        if live:
            print(
                "LIVE CONTROL ENABLED: real OS mouse/keyboard input is active. "
                "Move the real mouse to the top-left corner for FAIL-SAFE pause. "
                "Press 'p' to pause/resume, 'q' or ESC to quit."
            )
        else:
            print(
                "DRY-RUN: the real mouse will NOT move. Use --live to control the real mouse. "
                "Press 'p' to pause/resume, 'q' or ESC to quit."
            )

        prev_time = time.perf_counter()
        fps_ema: Optional[float] = None
        prev_render_ms: Optional[float] = None
        prev_telemetry_ms: Optional[float] = None
        frames_processed = 0
        executed_actions = 0
        failsafe_triggered = False
        pause_reason = ""
        if diagnostic_log is not None:
            telemetry = DiagnosticTelemetryLogger(diagnostic_log)

        loop_started = True
        while True:
            if live and not manager.paused and check_corner_failsafe(backend):
                manager.set_paused(True)
                smoother.reset()
                pause_reason = "FAIL-SAFE"
                failsafe_triggered = True
                print("FAIL-SAFE triggered: cursor moved to top-left corner; paused virtual mouse.")

            t_cap0 = time.perf_counter()
            ret, frame = cap.read()
            camera_read_ms = round((time.perf_counter() - t_cap0) * 1000.0, 3)
            if not ret:
                if telemetry is not None:
                    telemetry.record_frame(
                        frame_perf=time.perf_counter(),
                        read_success=False,
                        frame_width=0,
                        frame_height=0,
                        fps=0.0,
                        res=None,
                        threshold=threshold,
                        incoming_label=None,
                        prev_run_label=smoother.run_label,
                        prev_run_count=smoother.run_count,
                        smoother=smoother,
                        emitted_stable_label=None,
                        index_tip=None,
                        config=cfg,
                        outcome=None,
                        manager=manager,
                        pause_reason=pause_reason,
                        failsafe_triggered=failsafe_triggered,
                        backend=backend,
                        live=live,
                        stage_timings={
                            "camera_acquisition_ms": camera_read_ms,
                            "prev_rendering_ms": prev_render_ms,
                            "prev_telemetry_ms": prev_telemetry_ms,
                        },
                        ground_truth=ground_truth,
                    )
                break

            frame = cv2.flip(frame, 1)
            raw_frame = frame.copy()
            now = time.perf_counter()
            dt = max(0.0, now - prev_time)
            fps = 1.0 / max(dt, 1e-6)
            fps_ema = update_fps_ema(fps_ema, fps)
            prev_time = now

            res = predictor.predict_bgr(raw_frame)
            prev_run_label = smoother.run_label
            prev_run_count = smoother.run_count

            if manager.paused:
                smoother.reset()
                stable_label = None
                smoothing_ms = 0.0
                index_tip = None
                t_cmd0 = time.perf_counter()
                outcome = manager.handle_prediction(None, index_tip=None, dt=dt)
                command_ms = round((time.perf_counter() - t_cmd0) * 1000.0, 3)
            else:
                t_sm0 = time.perf_counter()
                stable_label = smoother.update(res.label)
                smoothing_ms = round((time.perf_counter() - t_sm0) * 1000.0, 3)

                index_tip: Optional[Tuple[float, float]] = None
                if (
                    cfg.pointer_mode == "landmark"
                    and res.landmarks is not None
                    and len(res.landmarks) > INDEX_FINGER_TIP_IDX
                ):
                    lm8 = res.landmarks[INDEX_FINGER_TIP_IDX]
                    index_tip = (float(lm8.x), float(lm8.y))

                t_cmd0 = time.perf_counter()
                outcome = manager.handle_prediction(stable_label, index_tip=index_tip, dt=dt)
                command_ms = round((time.perf_counter() - t_cmd0) * 1000.0, 3)

            if outcome.executed:
                executed_actions += 1
            frames_processed += 1

            if debug_predict:
                top_3 = res.top_probabilities or []
                top_str = ", ".join(f"{c}={p:.4f}" for c, p in top_3)
                print(
                    f"[DEBUG-PREDICT] frame={frames_processed} raw={res.raw_label} conf={res.confidence:.4f} | Top-3: {top_str or 'NONE'}",
                    file=sys.stderr,
                )
                if norm_ground_truth is not None:
                    save_debug_mismatch_frame(
                        raw_frame,
                        image_path=Path(f"vm_frame_{frames_processed:06d}.jpg"),
                        res=res,
                        expected_label=norm_ground_truth,
                        debug_dir=debug_dir,
                    )

            if telemetry is not None:
                h, w = frame.shape[:2]
                t_tel0 = time.perf_counter()
                telemetry.record_frame(
                    frame_perf=now,
                    read_success=True,
                    frame_width=int(w),
                    frame_height=int(h),
                    fps=fps,
                    res=res,
                    threshold=threshold,
                    incoming_label=res.label,
                    prev_run_label=prev_run_label,
                    prev_run_count=prev_run_count,
                    smoother=smoother,
                    emitted_stable_label=stable_label,
                    index_tip=index_tip,
                    config=cfg,
                    outcome=outcome,
                    manager=manager,
                    pause_reason=pause_reason,
                    failsafe_triggered=failsafe_triggered,
                    backend=backend,
                    live=live,
                    stage_timings={
                        "camera_acquisition_ms": camera_read_ms,
                        "smoothing_ms": smoothing_ms,
                        "command_processing_ms": command_ms,
                        "prev_rendering_ms": prev_render_ms,
                        "prev_telemetry_ms": prev_telemetry_ms,
                    },
                    ground_truth=ground_truth,
                )
                prev_telemetry_ms = round((time.perf_counter() - t_tel0) * 1000.0, 3)

            if show_window:
                t_ren0 = time.perf_counter()
                draw_virtual_mouse_hud(
                    frame,
                    res=res,
                    stable_label=stable_label,
                    outcome=outcome,
                    config=cfg,
                    fps=fps_ema if fps_ema is not None else fps,
                    live_mode=live,
                    paused=manager.paused,
                    threshold=threshold,
                    pause_reason=pause_reason,
                )
                cv2.imshow("Danh-model Virtual Mouse", frame)
                key = cv2.waitKey(1) & 0xFF
                prev_render_ms = round((time.perf_counter() - t_ren0) * 1000.0, 3)
                if key in (ord("q"), 27):
                    break
                if key == ord("p"):
                    _, pause_reason = toggle_pause_state(
                        manager,
                        backend,
                        live=live,
                        current_reason=pause_reason,
                        smoother=smoother,
                    )
            else:
                prev_render_ms = 0.0

            if max_frames > 0 and frames_processed >= max_frames:
                break
    finally:
        if telemetry is not None:
            telemetry.close()
        manager.reset_all()
        if cap is not None:
            cap.release()
        if show_window and loop_started:
            cv2.destroyAllWindows()
        if predictor is not None:
            predictor.close()

    return {
        "live": live,
        "frames_processed": frames_processed,
        "executed_actions": executed_actions,
        "failsafe_triggered": failsafe_triggered,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Virtual Mouse Controller driven by MediaPipe + SVM (dry-run by default)."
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
        "--release-frames",
        type=int,
        default=DEFAULT_RELEASE_FRAMES,
        help="Missed frames tolerated after confirmation before stopping (>= 0).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=DEFAULT_CURSOR_SPEED_PX_PER_S,
        help="Directional cursor drift speed in pixels/second (> 0).",
    )
    parser.add_argument(
        "--invert-horizontal",
        action="store_true",
        default=DEFAULT_INVERT_HORIZONTAL,
        help="Invert horizontal MOUSE_LEFT / MOUSE_RIGHT cursor direction.",
    )
    parser.add_argument(
        "--pointer-mode",
        choices=["landmark", "directional"],
        default="directional",
        help="Cursor control mode: directional label drift (default) or legacy landmark ROI.",
    )
    parser.add_argument(
        "--mouse-down-mode",
        choices=["drag", "move_down"],
        default="move_down",
        help="Behavior for MOUSE_DOWN gesture: move cursor down (default) or hold left-drag.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable real OS mouse/keyboard execution (default is safe dry-run).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional frame limit (0 = unlimited).",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="Run headless without OpenCV GUI window.",
    )
    parser.add_argument(
        "--diagnostic-log",
        type=Path,
        default=None,
        help="Optional JSONL telemetry output path (disabled by default).",
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=None,
        help="Optional intended gesture label recorded in telemetry / --debug-predict.",
    )
    parser.add_argument(
        "--debug-predict",
        action="store_true",
        help="Print top-3 probabilities per frame and save conf>=0.8 mismatches to debug/.",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=MODULE_DIR / "debug",
        help="Output folder for --debug-predict mismatch frames (default: Danh-model/debug).",
    )
    args = parser.parse_args()

    if args.camera < 0:
        parser.error(f"--camera must be >= 0, got {args.camera}")
    if args.max_frames < 0:
        parser.error(f"--max-frames must be >= 0, got {args.max_frames}")
    try:
        threshold = validate_confidence_threshold(args.threshold)
        smooth_frames = validate_stable_frames(args.smooth)
        release_frames = validate_release_frames(args.release_frames)
        cfg = CommandConfig(
            pointer_mode=args.pointer_mode,
            mouse_down_mode=args.mouse_down_mode,
            cursor_speed_px_per_s=args.speed,
            invert_horizontal=args.invert_horizontal,
        )
    except ValueError as exc:
        parser.error(str(exc))

    try:
        summary = run_virtual_mouse(
            camera_index=args.camera,
            threshold=threshold,
            smooth_frames=smooth_frames,
            release_frames=release_frames,
            live=args.live,
            command_config=cfg,
            max_frames=args.max_frames,
            show_window=not args.no_window,
            diagnostic_log=args.diagnostic_log,
            ground_truth=args.ground_truth,
            debug_predict=args.debug_predict,
            debug_dir=args.debug_dir,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Virtual mouse summary: {summary}")


if __name__ == "__main__":
    main()
