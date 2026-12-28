"""Dwell detection for eye-mouse mode: "the gaze has stayed near one spot for `dwell_s` seconds".

The vicinity radius R comes from the measured precision (`latch_radius_px`): 3 × the fixation noise
(`GazeProfile.noise_px`, per-axis SD), clamped to [25, 120] logical px. 3σ covers the fixation jitter;
the UIA target search inside R (control/targets.py) absorbs a small bias.

`DwellDetector.update(x, y, t)` is fed the filtered gaze (logical px) every frame:
- the dwell anchor is the running centroid of the samples since the dwell started;
- a sample more than R from the anchor restarts the dwell at that sample;
- dwell time accumulates frame by frame; gaps longer than `max_gap_s` (dropped frames, or the
  controller not calling `update` while a gesture is busy / a blink is held) are NOT counted, so
  "frozen" time never fills the ring;
- when the accumulated time reaches `dwell_s` it fires once, returning the anchor; it then stays
  quiet (progress 0) until the gaze moves more than R from that anchor, which re-arms it.
"""
from __future__ import annotations

import math

from eyetracker.model.filters import DEFAULT_NOISE_PX

_EPS = 1e-9


def latch_radius_px(noise_px, mult: float = 3.0, lo: float = 25, hi: float = 120) -> float:
    """Vicinity radius R = clamp(mult × noise_px, lo, hi) in logical px.

    `noise_px` may be a number or an (σx, σy) pair (their mean is used). None / non-finite /
    non-positive values fall back to the filters' DEFAULT_NOISE_PX (an uncalibrated tracker is
    assumed to be imprecise, so this usually lands on `hi`).
    """
    sigma = _noise_scalar(noise_px)
    return float(min(max(mult * sigma, lo), hi))


def _noise_scalar(noise_px) -> float:
    if noise_px is None:
        return DEFAULT_NOISE_PX
    try:
        vals = [float(v) for v in noise_px][:2]
    except TypeError:
        vals = [float(noise_px)]
    vals = [v for v in vals if math.isfinite(v) and v > 0]
    return sum(vals) / len(vals) if vals else DEFAULT_NOISE_PX


class DwellDetector:
    """Fires once when the gaze dwells `dwell_s` seconds within `radius_px` of its running centroid."""

    def __init__(self, radius_px: float, dwell_s: float = 0.5, max_gap_s: float = 0.2):
        self.radius_px = float(radius_px)
        self.dwell_s = float(dwell_s)
        self.max_gap_s = float(max_gap_s)
        self.frozen = False
        self.reset()

    # ---------------------------------------------------------------- control
    def reset(self) -> None:
        """Forget everything: the next sample starts a new dwell."""
        self._sx = self._sy = 0.0
        self._n = 0
        self._acc = 0.0           # accumulated dwell time (s)
        self._last_t: float | None = None
        self.fired = False        # True after firing, until the gaze moves > R away

    def set_radius(self, radius_px: float) -> None:
        """Change R without restarting the current dwell."""
        self.radius_px = float(radius_px)

    def freeze(self) -> None:
        """Pause: `update` is ignored until `unfreeze`, and the paused time is never counted."""
        self.frozen = True

    def unfreeze(self) -> None:
        self.frozen = False
        self._last_t = None       # the next sample adds no time (the gap is not dwell time)

    # ---------------------------------------------------------------- state
    @property
    def anchor(self) -> tuple[float, float] | None:
        """The current dwell centre (running centroid), or None before the first sample."""
        if self._n == 0:
            return None
        return self._sx / self._n, self._sy / self._n

    @property
    def progress(self) -> float:
        """0..1 progress of the pending dwell; 0 once it has fired (nothing pending)."""
        if self.fired or self._n == 0:
            return 0.0
        return min(1.0, self._acc / self.dwell_s) if self.dwell_s > 0 else 1.0

    # ---------------------------------------------------------------- update
    def update(self, x: float, y: float, t: float) -> tuple[float, tuple[float, float] | None]:
        """Feed one gaze sample (logical px, seconds). Returns (progress 0..1, fired point or None)."""
        if self.frozen:
            return self.progress, None
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(t)):
            return self.progress, None

        a = self.anchor
        if a is None or math.hypot(x - a[0], y - a[1]) > self.radius_px:
            self._restart(x, y, t)          # moved away (also re-arms after a fire)
            return self.progress, None

        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        if self.fired:                       # anchor frozen at the fire point until the gaze moves away
            return 0.0, None
        if 0.0 < dt <= self.max_gap_s:
            self._acc += dt
        self._sx += x
        self._sy += y
        self._n += 1
        if self._acc + _EPS >= self.dwell_s:
            self.fired = True
            return 1.0, self.anchor
        return self.progress, None

    def _restart(self, x: float, y: float, t: float) -> None:
        self._sx, self._sy, self._n = float(x), float(y), 1
        self._acc = 0.0
        self._last_t = t
        self.fired = False
