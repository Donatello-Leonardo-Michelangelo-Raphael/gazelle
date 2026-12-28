"""Hard-light check: is direct sun (or a bare lamp from one side) throwing sharp shadows on the face?

Why: direct sun on the face can cost several degrees of accuracy, because the gaze network reads half-shaded
eyes steadily but wrongly. Brightness is not the problem (smart exposure handles that) and nor is a soft
left/right gradient: the problem is *hard* light, i.e. sharp shadow edges and sunlit patches on the skin.

Two numbers, measured on the face region (brows to jaw) resized to 96×96:

* ``edge``: 90th percentile of the gradient magnitude after a light blur, relative to the median brightness.
  Sharp shadow edges raise it.
* ``blotch``: residual after removing a plane (a smooth left/right or top/bottom gradient is fine) from a heavily
  blurred copy, relative to brightness. Sunlit/shaded patches raise it.

A frame is "hard" when both are over their thresholds. ``LightMonitor`` smooths the per-frame flag with hysteresis.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

EDGE_HARD = 1.1
BLOTCH_HARD = 0.34
SIZE = 96
MEASURE_EVERY = 10          # frames between measurements in the pipeline (~3 per second at 30 fps)

# MediaPipe face-mesh landmarks bounding the region: brows (67, 297) to jaw (207, 427), face sides
BROW_L, BROW_R, JAW_L, JAW_R = 67, 297, 207, 427

WARNING_SHORT = ("⚠ Hard light on your face (direct sun?): close the curtain or face the light. "
                 "It costs accuracy.")
WARNING_LONG = ("Hard light on your face: direct sun or a bright lamp from one side is casting sharp shadows. "
                "It throws the gaze off by several degrees. "
                "Close the curtain or face the light.")

_yy, _xx = np.mgrid[0:SIZE, 0:SIZE]
_PLANE = np.c_[_xx.ravel(), _yy.ravel(), np.ones(SIZE * SIZE)].astype(np.float64)
_PLANE_PINV = np.linalg.pinv(_PLANE)


@dataclass(frozen=True)
class LightStats:
    edge: float
    blotch: float
    brightness: float

    @property
    def hard(self) -> bool:
        return self.edge >= EDGE_HARD and self.blotch >= BLOTCH_HARD


def face_region(frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
    """Gray face region (brows to jaw, full face width) or None if it's too small / off the picture."""
    import cv2
    h, w = frame.shape[:2]
    pts = np.asarray(landmarks, float)[:, :2] * (w, h)
    x1, x2 = int(max(pts[:, 0].min(), 0)), int(min(pts[:, 0].max(), w))
    y1 = int(max(min(pts[BROW_L, 1], pts[BROW_R, 1]), 0))
    y2 = int(min(max(pts[JAW_L, 1], pts[JAW_R, 1]), h))
    if x2 - x1 < 40 or y2 - y1 < 30:
        return None
    reg = frame[y1:y2, x1:x2]
    if reg.ndim == 3:
        reg = cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY)
    return cv2.resize(reg, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)


def measure_region(reg: np.ndarray) -> LightStats:
    import cv2
    reg = np.asarray(reg, np.float32)
    b = cv2.GaussianBlur(reg, (0, 0), 1.5)
    mag = np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1))
    level = max(1.0, float(np.median(b)))
    bb = cv2.GaussianBlur(reg, (0, 0), 6).ravel().astype(np.float64)
    resid = bb - _PLANE @ (_PLANE_PINV @ bb)
    blotch_level = max(1.0, float(np.median(bb)))
    return LightStats(float(np.percentile(mag, 90)) / level, float(np.std(resid)) / blotch_level, level)


def measure_light(frame: np.ndarray, landmarks: np.ndarray | None) -> LightStats | None:
    """`landmarks`: MediaPipe (≥ 468, ≥ 2) in normalised image coords. None without a usable face."""
    if landmarks is None or len(landmarks) < 468:
        return None
    reg = face_region(frame, landmarks)
    return None if reg is None else measure_region(reg)


class LightMonitor:
    """Hysteresis over the last `window` measurements: on when ≥ `on` of them are hard, off at ≤ `off`.
    With MEASURE_EVERY = 10 at 30 fps, 9 measurements ≈ 3 s."""

    def __init__(self, window: int = 9, on: int = 7, off: int = 2):
        self.window, self.on, self.off = window, on, off
        self._flags: deque[bool] = deque(maxlen=window)
        self.hard = False
        self.last: LightStats | None = None

    def update(self, stats: LightStats | None) -> bool:
        if stats is None:                  # no face: keep the current state
            return self.hard
        self.last = stats
        self._flags.append(stats.hard)
        n = sum(self._flags)
        if not self.hard and len(self._flags) == self.window and n >= self.on:
            self.hard = True
        elif self.hard and n <= self.off:
            self.hard = False
        return self.hard

    def reset(self) -> None:
        self._flags.clear()
        self.hard = False
        self.last = None
