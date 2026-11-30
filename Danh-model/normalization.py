"""Geometric normalization for 21 MediaPipe hand landmarks (63 features)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from config import FEATURE_DIM, NUM_COORDS, NUM_LANDMARKS


def _extract_point_coords(lm: Any, idx: int) -> tuple[float, float, float]:
    """Extract and validate (x, y, z) coordinates from a single landmark entry."""
    if hasattr(lm, "x") and hasattr(lm, "y") and hasattr(lm, "z"):
        raw = (lm.x, lm.y, lm.z)
    elif isinstance(lm, (Sequence, np.ndarray)) and not isinstance(lm, (str, bytes, bytearray)):
        if isinstance(lm, np.ndarray) and lm.ndim != 1:
            raise ValueError(
                f"Landmark at index {idx} must be 1D with 3 coordinates, got shape {lm.shape}."
            )
        if len(lm) != NUM_COORDS:
            raise ValueError(
                f"Landmark at index {idx} must have exactly {NUM_COORDS} coordinates (x, y, z), "
                f"got {len(lm)}."
            )
        raw = (lm[0], lm[1], lm[2])
    else:
        raise ValueError(
            f"Landmark at index {idx} must expose (.x, .y, .z) or be a 3-element sequence, "
            f"got {type(lm).__name__}."
        )

    coords = []
    for axis_name, val in zip(("x", "y", "z"), raw):
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(
                f"Landmark {idx} coordinate '{axis_name}' cannot be boolean ({val!r})."
            )
        if isinstance(val, (complex, np.complexfloating)):
            raise ValueError(
                f"Landmark {idx} coordinate '{axis_name}' cannot be complex ({val!r})."
            )
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Landmark {idx} coordinate '{axis_name}' is not numeric: {val!r}."
            ) from exc
        if not np.isfinite(fval):
            raise ValueError(
                f"Landmark {idx} coordinate '{axis_name}' must be finite, got {fval!r}."
            )
        coords.append(fval)

    return coords[0], coords[1], coords[2]


def landmarks_to_array(hand_landmarks: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Validate and convert 21 hand landmarks into a finite (21, 3) float32 array.

    Enforces identical shape and value validation across numpy arrays and Python sequences.
    """
    if isinstance(hand_landmarks, np.ndarray):
        if hand_landmarks.ndim != 2 or hand_landmarks.shape != (NUM_LANDMARKS, NUM_COORDS):
            raise ValueError(
                f"Expected landmarks ndarray with shape ({NUM_LANDMARKS}, {NUM_COORDS}), "
                f"got shape {hand_landmarks.shape}."
            )
        if hand_landmarks.dtype == np.bool_ or not np.issubdtype(hand_landmarks.dtype, np.number):
            raise ValueError(
                f"Expected numeric landmarks ndarray, got dtype {hand_landmarks.dtype}."
            )
        if np.issubdtype(hand_landmarks.dtype, np.complexfloating):
            raise ValueError(
                f"Expected real-valued landmarks ndarray, got complex dtype {hand_landmarks.dtype}."
            )
        coords = np.asarray(hand_landmarks, dtype=np.float32)
        if not np.all(np.isfinite(coords)):
            raise ValueError("Landmarks ndarray contains non-finite values (NaN or Inf).")
        return coords

    if isinstance(hand_landmarks, (str, bytes, bytearray)) or not isinstance(
        hand_landmarks, Sequence
    ):
        raise ValueError(
            f"Expected a sequence or ndarray of {NUM_LANDMARKS} landmarks, "
            f"got {type(hand_landmarks).__name__}."
        )

    if len(hand_landmarks) != NUM_LANDMARKS:
        raise ValueError(
            f"Expected {NUM_LANDMARKS} landmarks, got {len(hand_landmarks)}."
        )

    coords = np.empty((NUM_LANDMARKS, NUM_COORDS), dtype=np.float32)
    for idx, lm in enumerate(hand_landmarks):
        x, y, z = _extract_point_coords(lm, idx)
        coords[idx, 0] = x
        coords[idx, 1] = y
        coords[idx, 2] = z
    return coords


def normalize_landmarks(hand_landmarks: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Normalize 21 3D landmarks for translation and scale invariance.

    1. Translation invariance: shift origin to Wrist (landmark 0).
    2. Scale invariance: divide by Euclidean distance from Wrist (0) to
       Middle Finger MCP (landmark 9), falling back to max radial norm if degenerate.

    Returns:
        1D float32 numpy array of shape (63,).
    """
    coords = landmarks_to_array(hand_landmarks)

    # 1. Translation relative to Wrist (landmark 0)
    wrist = coords[0].copy()
    centered = coords - wrist

    # 2. Scale normalization using palm reference distance (0 -> 9)
    scale = float(np.linalg.norm(centered[9]))
    if scale < 1e-6:
        max_norm = float(np.max(np.linalg.norm(centered, axis=1)))
        scale = max_norm if max_norm >= 1e-6 else 1.0

    normalized = centered / scale
    flat = normalized.reshape(FEATURE_DIM).astype(np.float32)
    return flat
