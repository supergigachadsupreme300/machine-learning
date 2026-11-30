"""Gesture command manager with debounce, cooldown, anti-repeat, and cursor smoothing."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol, Tuple

from config import (
    CLASSES,
    DEFAULT_CURSOR_SPEED_PX_PER_S,
    DEFAULT_INVERT_HORIZONTAL,
    DEFAULT_MAX_DT_S,
)


class MouseBackend(Protocol):
    """Abstract interface for dry-run, mock, or Win32 virtual mouse backends."""

    def get_screen_size(self) -> Tuple[int, int]: ...

    def get_cursor_pos(self) -> Tuple[int, int]: ...

    def move_to(self, x: int, y: int) -> None: ...

    def move_rel(self, dx: int, dy: int) -> None: ...

    def left_click(self) -> None: ...

    def right_click(self) -> None: ...

    def mouse_down(self) -> None: ...

    def mouse_up(self) -> None: ...

    def scroll_vertical(self, ticks: int) -> None: ...

    def scroll_horizontal(self, ticks: int) -> None: ...

    def zoom_in(self) -> None: ...

    def zoom_out(self) -> None: ...


class DryRunMouseBackend:
    """Safe non-destructive backend that tracks virtual state without OS input."""

    def __init__(self, screen_width: int = 1920, screen_height: int = 1080):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.cursor_x = screen_width // 2
        self.cursor_y = screen_height // 2
        self.button_down = False
        self.events: list[tuple[str, tuple]] = []

    def get_screen_size(self) -> Tuple[int, int]:
        return self.screen_width, self.screen_height

    def get_cursor_pos(self) -> Tuple[int, int]:
        return self.cursor_x, self.cursor_y

    def move_to(self, x: int, y: int) -> None:
        self.cursor_x = max(0, min(self.screen_width - 1, int(x)))
        self.cursor_y = max(0, min(self.screen_height - 1, int(y)))
        self.events.append(("move_to", (self.cursor_x, self.cursor_y)))

    def move_rel(self, dx: int, dy: int) -> None:
        self.move_to(self.cursor_x + int(dx), self.cursor_y + int(dy))

    def left_click(self) -> None:
        self.events.append(("left_click", (self.cursor_x, self.cursor_y)))

    def right_click(self) -> None:
        self.events.append(("right_click", (self.cursor_x, self.cursor_y)))

    def mouse_down(self) -> None:
        if not self.button_down:
            self.button_down = True
            self.events.append(("mouse_down", (self.cursor_x, self.cursor_y)))

    def mouse_up(self) -> None:
        if self.button_down:
            self.button_down = False
            self.events.append(("mouse_up", (self.cursor_x, self.cursor_y)))

    def scroll_vertical(self, ticks: int) -> None:
        self.events.append(("scroll_vertical", (int(ticks),)))

    def scroll_horizontal(self, ticks: int) -> None:
        self.events.append(("scroll_horizontal", (int(ticks),)))

    def zoom_in(self) -> None:
        self.events.append(("zoom_in", ()))

    def zoom_out(self) -> None:
        self.events.append(("zoom_out", ()))


@dataclass(frozen=True)
class CommandConfig:
    """Validated parameters for cursor control, smoothing, debounce, and cooldown."""

    pointer_mode: str = "directional"  # "directional" | "landmark"
    mouse_down_mode: str = "move_down"  # "move_down" | "drag"
    cursor_speed_px_per_s: float = DEFAULT_CURSOR_SPEED_PX_PER_S
    max_dt_s: float = DEFAULT_MAX_DT_S
    invert_horizontal: bool = DEFAULT_INVERT_HORIZONTAL
    roi_margin_x: float = 0.15
    roi_margin_y: float = 0.15
    ema_alpha: float = 0.35
    deadzone_px: float = 3.0
    directional_step_px: int = 18
    scroll_ticks: int = 2
    click_cooldown_s: float = 0.70
    zoom_cooldown_s: float = 0.60
    scroll_cooldown_s: float = 0.15
    move_cooldown_s: float = 0.0
    release_frames_required: int = 2
    failsafe_inset_px: int = 4

    def __post_init__(self) -> None:
        if self.pointer_mode not in {"landmark", "directional"}:
            raise ValueError(f"pointer_mode must be 'landmark' or 'directional', got {self.pointer_mode!r}")
        if self.mouse_down_mode not in {"drag", "move_down"}:
            raise ValueError(f"mouse_down_mode must be 'drag' or 'move_down', got {self.mouse_down_mode!r}")

        spd = _to_finite_float(self.cursor_speed_px_per_s)
        if spd is None or spd <= 0.0:
            raise ValueError(
                f"cursor_speed_px_per_s must be finite and > 0.0, got {self.cursor_speed_px_per_s!r}"
            )
        mdt = _to_finite_float(self.max_dt_s)
        if mdt is None or mdt <= 0.0:
            raise ValueError(f"max_dt_s must be finite and > 0.0, got {self.max_dt_s!r}")
        if not isinstance(self.invert_horizontal, bool):
            raise ValueError(
                f"invert_horizontal must be a bool, got {self.invert_horizontal!r}"
            )

        rx = _to_finite_float(self.roi_margin_x)
        if rx is None or not (0.0 <= rx < 0.45):
            raise ValueError(f"roi_margin_x must be finite and in [0.0, 0.45), got {self.roi_margin_x!r}")
        ry = _to_finite_float(self.roi_margin_y)
        if ry is None or not (0.0 <= ry < 0.45):
            raise ValueError(f"roi_margin_y must be finite and in [0.0, 0.45), got {self.roi_margin_y!r}")
        alpha = _to_finite_float(self.ema_alpha)
        if alpha is None or not (0.0 < alpha <= 1.0):
            raise ValueError(f"ema_alpha must be finite and in (0.0, 1.0], got {self.ema_alpha!r}")
        dz = _to_finite_float(self.deadzone_px)
        if dz is None or dz < 0.0:
            raise ValueError(f"deadzone_px must be finite and >= 0.0, got {self.deadzone_px!r}")

        for name in ("directional_step_px", "scroll_ticks", "release_frames_required"):
            val = getattr(self, name)
            if (
                isinstance(val, bool)
                or type(val).__name__ == "bool_"
                or not isinstance(val, int)
                or val < 1
            ):
                raise ValueError(f"{name} must be an int >= 1, got {val!r}")

        for name in ("click_cooldown_s", "zoom_cooldown_s", "scroll_cooldown_s", "move_cooldown_s"):
            raw = getattr(self, name)
            val = _to_finite_float(raw)
            if val is None or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {raw!r}")

        if (
            isinstance(self.failsafe_inset_px, bool)
            or type(self.failsafe_inset_px).__name__ == "bool_"
            or not isinstance(self.failsafe_inset_px, int)
        ):
            raise ValueError(
                f"failsafe_inset_px must be an int >= 0, got {self.failsafe_inset_px!r}"
            )
        if self.failsafe_inset_px < 0:
            raise ValueError(
                f"failsafe_inset_px must be >= 0, got {self.failsafe_inset_px}"
            )


def _to_finite_float(value: Any) -> Optional[float]:
    """Convert non-boolean numeric value to finite float, else return None."""
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return None
    if isinstance(value, (str, bytes)) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


class CursorSmoother:
    """Calibrated ROI mapper + EMA smoother + deadzone filter for index-tip coordinates."""

    def __init__(
        self,
        screen_width: int,
        screen_height: int,
        roi_margin_x: float = 0.15,
        roi_margin_y: float = 0.15,
        ema_alpha: float = 0.35,
        deadzone_px: float = 3.0,
    ):
        if isinstance(screen_width, bool) or type(screen_width).__name__ == "bool_":
            raise ValueError(f"screen_width must be a positive integer, got {screen_width!r}")
        if isinstance(screen_height, bool) or type(screen_height).__name__ == "bool_":
            raise ValueError(f"screen_height must be a positive integer, got {screen_height!r}")
        try:
            sw = int(screen_width)
            sh = int(screen_height)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"screen dimensions must be positive integers, got ({screen_width!r}, {screen_height!r})"
            ) from exc
        if sw <= 0 or sh <= 0:
            raise ValueError(f"screen dimensions must be > 0, got ({sw}, {sh})")

        rx = _to_finite_float(roi_margin_x)
        ry = _to_finite_float(roi_margin_y)
        alpha = _to_finite_float(ema_alpha)
        dz = _to_finite_float(deadzone_px)
        if rx is None or not (0.0 <= rx < 0.5):
            raise ValueError(f"roi_margin_x must be finite and in [0.0, 0.5), got {roi_margin_x!r}")
        if ry is None or not (0.0 <= ry < 0.5):
            raise ValueError(f"roi_margin_y must be finite and in [0.0, 0.5), got {roi_margin_y!r}")
        if alpha is None or not (0.0 < alpha <= 1.0):
            raise ValueError(f"ema_alpha must be finite and in (0.0, 1.0], got {ema_alpha!r}")
        if dz is None or dz < 0.0:
            raise ValueError(f"deadzone_px must be finite and >= 0.0, got {deadzone_px!r}")

        self.screen_width = sw
        self.screen_height = sh
        self.roi_margin_x = rx
        self.roi_margin_y = ry
        self.ema_alpha = alpha
        self.deadzone_px = dz
        self._smooth_x: Optional[float] = None
        self._smooth_y: Optional[float] = None

    def map_normalized_to_screen(self, norm_x: Any, norm_y: Any) -> Optional[Tuple[float, float]]:
        """Map finite camera normalized coordinates within calibrated ROI to screen pixels.

        Returns None without raising or clamping when either coordinate is non-finite
        (NaN, +Inf, -Inf) or non-numeric so invalid detections cannot jump the cursor.
        """
        fx = _to_finite_float(norm_x)
        fy = _to_finite_float(norm_y)
        if fx is None or fy is None:
            return None

        x_min, x_max = self.roi_margin_x, 1.0 - self.roi_margin_x
        y_min, y_max = self.roi_margin_y, 1.0 - self.roi_margin_y

        clamped_x = max(x_min, min(x_max, fx))
        clamped_y = max(y_min, min(y_max, fy))

        rel_x = (clamped_x - x_min) / max(x_max - x_min, 1e-6)
        rel_y = (clamped_y - y_min) / max(y_max - y_min, 1e-6)

        px_x = rel_x * (self.screen_width - 1)
        px_y = rel_y * (self.screen_height - 1)
        if not (math.isfinite(px_x) and math.isfinite(px_y)):
            return None
        return px_x, px_y

    def update(self, norm_x: Any, norm_y: Any) -> Optional[Tuple[int, int]]:
        """Update smoothed target position; returns None if invalid or inside deadzone."""
        mapped = self.map_normalized_to_screen(norm_x, norm_y)
        if mapped is None:
            return None
        target_x, target_y = mapped
        if self._smooth_x is None or self._smooth_y is None:
            self._smooth_x = target_x
            self._smooth_y = target_y
            return int(round(target_x)), int(round(target_y))

        prev_x, prev_y = self._smooth_x, self._smooth_y
        new_x = self.ema_alpha * target_x + (1.0 - self.ema_alpha) * prev_x
        new_y = self.ema_alpha * target_y + (1.0 - self.ema_alpha) * prev_y

        dist = ((new_x - prev_x) ** 2 + (new_y - prev_y) ** 2) ** 0.5
        if dist < self.deadzone_px:
            return None

        self._smooth_x = new_x
        self._smooth_y = new_y
        return int(round(new_x)), int(round(new_y))

    def reset(self) -> None:
        self._smooth_x = None
        self._smooth_y = None


@dataclass(frozen=True)
class ActionOutcome:
    """Result of evaluating one stabilized frame in GestureCommandManager."""

    action: str  # e.g., "IDLE", "MOVE", "CLICK", "DRAG_START", "DRAG_MOVE", "DRAG_END", "SCROLL_UP", ...
    executed: bool
    reason: str


class GestureCommandManager:
    """Translates stabilized static SVM predictions + landmarks into safe virtual mouse actions."""

    _CURSOR_GESTURES = {"MOUSE_UP", "MOUSE_DOWN", "MOUSE_LEFT", "MOUSE_RIGHT"}
    _DISCRETE_GESTURES = {"CLICK", "RIGHT_CLICK", "ZOOM_IN", "ZOOM_OUT"}
    _SCROLL_GESTURES = {"SCROLL_UP", "SCROLL_DOWN", "SCROLL_LEFT", "SCROLL_RIGHT"}
    _VALID_GESTURES = set(CLASSES)

    def __init__(
        self,
        backend: MouseBackend,
        config: Optional[CommandConfig] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.backend = backend
        self.config = config if config is not None else CommandConfig()
        self.clock = clock

        screen_w, screen_h = self.backend.get_screen_size()
        self.cursor_smoother = CursorSmoother(
            screen_width=screen_w,
            screen_height=screen_h,
            roi_margin_x=self.config.roi_margin_x,
            roi_margin_y=self.config.roi_margin_y,
            ema_alpha=self.config.ema_alpha,
            deadzone_px=self.config.deadzone_px,
        )

        self._is_dragging = False
        self._paused = False
        self._accum_dx: float = 0.0
        self._accum_dy: float = 0.0
        self._last_action_ts: dict[str, float] = {}
        self._discrete_latched: dict[str, bool] = {g: False for g in self._DISCRETE_GESTURES}
        self._discrete_release_counts: dict[str, int] = {g: 0 for g in self._DISCRETE_GESTURES}

    @property
    def is_dragging(self) -> bool:
        return self._is_dragging

    @property
    def paused(self) -> bool:
        return self._paused

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        if self._paused:
            self.release_drag()
            self.cursor_smoother.reset()
            self._accum_dx = 0.0
            self._accum_dy = 0.0

    def release_drag(self) -> bool:
        """Safely release active left-mouse drag if held."""
        if self._is_dragging:
            self.backend.mouse_up()
            self._is_dragging = False
            return True
        return False

    def reset_all(self) -> None:
        """Release drag, reset cursor smoother, and clear latches."""
        self.release_drag()
        self.cursor_smoother.reset()
        self._accum_dx = 0.0
        self._accum_dy = 0.0
        for g in self._DISCRETE_GESTURES:
            self._discrete_latched[g] = False
            self._discrete_release_counts[g] = 0

    def _update_discrete_releases(self, active_gesture: Optional[str]) -> None:
        for g in self._DISCRETE_GESTURES:
            if active_gesture != g and self._discrete_latched[g]:
                self._discrete_release_counts[g] += 1
                if self._discrete_release_counts[g] >= self.config.release_frames_required:
                    self._discrete_latched[g] = False
                    self._discrete_release_counts[g] = 0
            elif active_gesture == g:
                self._discrete_release_counts[g] = 0

    def _cooldown_ready(self, bucket: str, cooldown_s: float, now: float) -> bool:
        last = self._last_action_ts.get(bucket)
        if last is None:
            return True
        return (now - last) >= cooldown_s

    def _clamp_outside_failsafe_corner(self, x: int, y: int) -> Tuple[int, int]:
        """Keep gesture-driven cursor positions outside the top-left fail-safe corner."""
        inset = self.config.failsafe_inset_px
        if inset <= 0:
            return x, y
        sw = self.cursor_smoother.screen_width
        sh = self.cursor_smoother.screen_height
        if x < inset and y < inset and (sw > inset or sh > inset):
            return min(sw - 1, inset), min(sh - 1, inset)
        return x, y

    def _step_landmark(
        self,
        index_tip: Optional[Tuple[float, float]],
    ) -> Tuple[Optional[Tuple[int, int]], Optional[str]]:
        """Validate, map, and smooth index_tip; returns (pixel_pos, invalid_reason)."""
        if not isinstance(index_tip, (tuple, list)) or len(index_tip) != 2:
            return None, "malformed index_tip coordinate"
        if self.cursor_smoother.map_normalized_to_screen(index_tip[0], index_tip[1]) is None:
            return None, "non-finite or non-numeric coordinate"
        pos = self.cursor_smoother.update(index_tip[0], index_tip[1])
        if pos is None:
            return None, None
        return self._clamp_outside_failsafe_corner(pos[0], pos[1]), None

    def _move_cursor(
        self,
        gesture: str,
        index_tip: Optional[Tuple[float, float]],
        now: float,
        dt: Optional[float] = None,
    ) -> ActionOutcome:
        if not self._cooldown_ready("MOVE", self.config.move_cooldown_s, now):
            return ActionOutcome("MOVE_COOLDOWN", False, "move cooldown active")

        if self.config.pointer_mode == "landmark" and index_tip is not None:
            pos, invalid_reason = self._step_landmark(index_tip)
            if invalid_reason is not None:
                return ActionOutcome("MOVE_INVALID", False, invalid_reason)
            if pos is None:
                return ActionOutcome("MOVE_DEADZONE", False, "within deadzone")
            self.backend.move_to(pos[0], pos[1])
            self._last_action_ts["MOVE"] = now
            return ActionOutcome("MOVE", True, f"landmark->({pos[0]}, {pos[1]})")

        if dt is not None:
            eff_dt = min(float(dt), self.config.max_dt_s)
            raw_step = self.config.cursor_speed_px_per_s * eff_dt
        else:
            raw_step = float(self.config.directional_step_px)

        sign_x = -1.0 if self.config.invert_horizontal else 1.0
        unit_dirs = {
            "MOUSE_UP": (0.0, -1.0),
            "MOUSE_DOWN": (0.0, 1.0),
            "MOUSE_LEFT": (-1.0 * sign_x, 0.0),
            "MOUSE_RIGHT": (1.0 * sign_x, 0.0),
        }
        ux, uy = unit_dirs[gesture]
        total_dx = self._accum_dx + ux * raw_step
        total_dy = self._accum_dy + uy * raw_step
        dx = int(round(total_dx))
        dy = int(round(total_dy))
        self._accum_dx = total_dx - dx
        self._accum_dy = total_dy - dy

        if dx == 0 and dy == 0:
            return ActionOutcome("MOVE_SUBPIXEL", False, "accumulating sub-pixel step")

        self.backend.move_rel(dx, dy)
        self._last_action_ts["MOVE"] = now
        return ActionOutcome("MOVE", True, f"directional({dx}, {dy})")

    def handle_prediction(
        self,
        stable_gesture: Optional[str],
        index_tip: Optional[Tuple[float, float]] = None,
        dt: Optional[float] = None,
    ) -> ActionOutcome:
        """Process one stabilized gesture frame and execute at most one safe action."""
        if dt is not None:
            dt_val = _to_finite_float(dt)
            if dt_val is None or dt_val < 0.0:
                raise ValueError(f"dt must be finite and >= 0.0, got {dt!r}")

        if self._paused:
            return ActionOutcome("PAUSED", False, "manager paused")

        if stable_gesture is not None and stable_gesture not in self._VALID_GESTURES:
            raise ValueError(f"Unknown gesture label: {stable_gesture!r}")

        now = self.clock()
        self._update_discrete_releases(stable_gesture)

        # Unstable or no-hand prediction: halt actions and release any held drag safely
        if stable_gesture is None:
            released = self.release_drag()
            self.cursor_smoother.reset()
            self._accum_dx = 0.0
            self._accum_dy = 0.0
            if released:
                return ActionOutcome("DRAG_END", True, "released on unstable/no-hand")
            return ActionOutcome("IDLE", False, "unstable or no hand")

        # Release drag immediately if gesture switched away from MOUSE_DOWN
        if self._is_dragging and stable_gesture != "MOUSE_DOWN":
            self.release_drag()
            # QA7-07: Ending a drag must never fire an unintended click at the drop point
            if stable_gesture in {"CLICK", "RIGHT_CLICK"}:
                self._discrete_latched[stable_gesture] = True
                self._discrete_release_counts[stable_gesture] = 0
                return ActionOutcome(
                    "DRAG_END",
                    True,
                    f"released drag without triggering {stable_gesture}",
                )

        # 1. Drag mode for MOUSE_DOWN when configured
        if stable_gesture == "MOUSE_DOWN" and self.config.mouse_down_mode == "drag":
            if not self._is_dragging:
                if index_tip is not None and self.config.pointer_mode == "landmark":
                    _, invalid_reason = self._step_landmark(index_tip)
                    if invalid_reason is not None:
                        return ActionOutcome("DRAG_INVALID", False, invalid_reason)
                self.backend.mouse_down()
                self._is_dragging = True
                return ActionOutcome("DRAG_START", True, "left button down")
            if self.config.pointer_mode == "landmark" and index_tip is not None:
                pos, invalid_reason = self._step_landmark(index_tip)
                if invalid_reason is not None:
                    return ActionOutcome("DRAG_INVALID", False, invalid_reason)
                if pos is None:
                    return ActionOutcome("DRAG_HOLD", False, "dragging within deadzone")
                self.backend.move_to(pos[0], pos[1])
                return ActionOutcome("DRAG_MOVE", True, f"drag->({pos[0]}, {pos[1]})")
            return ActionOutcome("DRAG_HOLD", False, "holding drag")

        # 2. Cursor movement gestures
        if stable_gesture in self._CURSOR_GESTURES:
            return self._move_cursor(stable_gesture, index_tip, now, dt=dt)

        self._accum_dx = 0.0
        self._accum_dy = 0.0

        # 3. Discrete anti-repeat + cooldown gestures (CLICK, RIGHT_CLICK, ZOOM_IN, ZOOM_OUT)
        if stable_gesture in self._DISCRETE_GESTURES:
            self.cursor_smoother.reset()
            if self._discrete_latched[stable_gesture]:
                return ActionOutcome(
                    f"{stable_gesture}_LATCHED",
                    False,
                    "anti-repeat latch active until release",
                )
            cooldown_s = (
                self.config.click_cooldown_s
                if stable_gesture in {"CLICK", "RIGHT_CLICK"}
                else self.config.zoom_cooldown_s
            )
            if not self._cooldown_ready(stable_gesture, cooldown_s, now):
                return ActionOutcome(
                    f"{stable_gesture}_COOLDOWN",
                    False,
                    "cooldown active",
                )

            if stable_gesture == "CLICK":
                self.backend.left_click()
            elif stable_gesture == "RIGHT_CLICK":
                self.backend.right_click()
            elif stable_gesture == "ZOOM_IN":
                self.backend.zoom_in()
            else:
                self.backend.zoom_out()

            self._last_action_ts[stable_gesture] = now
            self._discrete_latched[stable_gesture] = True
            return ActionOutcome(stable_gesture, True, "executed discrete command")

        # 4. Scroll gestures (rate-limited by scroll_cooldown_s)
        if stable_gesture in self._SCROLL_GESTURES:
            self.cursor_smoother.reset()
            if not self._cooldown_ready("SCROLL", self.config.scroll_cooldown_s, now):
                return ActionOutcome("SCROLL_COOLDOWN", False, "scroll cooldown active")

            ticks = self.config.scroll_ticks
            if stable_gesture == "SCROLL_UP":
                self.backend.scroll_vertical(ticks)
            elif stable_gesture == "SCROLL_DOWN":
                self.backend.scroll_vertical(-ticks)
            elif stable_gesture == "SCROLL_LEFT":
                self.backend.scroll_horizontal(-ticks)
            else:
                self.backend.scroll_horizontal(ticks)

            self._last_action_ts["SCROLL"] = now
            return ActionOutcome(stable_gesture, True, f"ticks={ticks}")

        return ActionOutcome("IDLE", False, "no matching command")
