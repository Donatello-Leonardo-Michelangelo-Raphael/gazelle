"""Smart exposure: keep the *face and eyes* well exposed as the lighting changes.

Why not the camera's own auto-exposure? It meters the whole picture (a bright window behind you darkens your
face; a dark room slows the C270 to ~19 fps at 720p) and it knows nothing about eyes. This controller meters
only what gaze needs:

* **skin**: median brightness of small forehead + cheek patches (avoids hair, beard, glasses, background).
  Target 140 / 255, acceptable 110-170.
* **eye whites**: share of fully white pixels (>= 250) inside the eye boxes. Above 3 % means the sclera is
  clipped, so the iris edge is lost: step darker even if the skin looks fine.
* **iris**: 5th percentile in the eye boxes; below 15 means the dark iris is crushed: don't go darker.

It drives the DirectShow exposure value (log2 seconds: one step = 2x the light). What one step does to the
8-bit brightness is learned from the camera (starts at 1.37x, the gamma-2.2 guess; the C270 measured ~1.53x),
and the number of steps is chosen so the predicted brightness lands closest to the target. The slowest allowed
exposure is -5 (~31 ms), so 30 fps is never lost. In a dark room the controller keeps going on a *level* scale:
levels -4…0 keep the exposure at -5 and raise the camera gain instead, each level about one exposure step
brighter (GAIN_LEVELS, measured on a Logitech C270). Gain adds some
noise, so it is only used once the exposure is maxed out. Two modes:
``continuous`` (tracking: quick for the first few seconds, then one step at a time, only when the face is
outside 95-190 for ~2 s, and never undoing the last change within 10 s unless the light really changed) and ``settle`` (calibration and accuracy test: quick for the first few seconds, then
holds still so the image doesn't change under the calibration dots). With no face it meters the centre of the picture, so an extreme exposure can
still be pulled back far enough for the face to be found.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

SKIN_TARGET = 140.0
SKIN_LOW, SKIN_HIGH = 110.0, 170.0           # aim band while settling
ACT_LOW, ACT_HIGH = 95.0, 190.0             # tracking only acts outside this wider band (face moves ±20 %)
REVERSE_HOLD_S = 10.0                       # no change back the other way this soon after a change…
FAR_LOW, FAR_HIGH = 80.0, 215.0             # …unless the light really changed (outside these)
NOFACE_LOW, NOFACE_HIGH = 60.0, 215.0     # wider band when only the picture centre can be metered
CLIP_LEVEL = 250
EYE_CLIP_MAX = 0.03                         # > 3 % white pixels in the eye boxes = sclera clipped
EYE_CLIP_OK = 0.01                          # brightening is only allowed below 1 %
IRIS_CRUSHED = 15.0
STEP_GAIN = 2 ** (1 / 2.2)                  # starting guess for one exposure step's brightness ratio (gamma 2.2);
GAIN_MIN, GAIN_MAX = 1.15, 2.5              # the real ratio is learned from the camera (C270 ≈ 1.6)
EXPOSURE_MIN, EXPOSURE_MAX = -11.0, -5.0    # -5 ≈ 31 ms still allows 30 fps
# camera gain for levels -5, -4, …, 0 (exposure stays -5). C270: brightness ×1, 2.2, 4.0, 6.1, 8.6
# at gain 0, 64, 128, 200, 255 → these values give ~×1.53 per level, the same as one exposure step
GAIN_LEVELS = (0, 28, 69, 113, 179, 251)
LEVEL_MAX = EXPOSURE_MAX + len(GAIN_LEVELS) - 1
LIGHT_CHANGE_LEVELS = 2  # |level − calibration level| ≥ 2 (≈ 3-4× the light) → suggest a quick re-anchor
LOW_LIGHT_LEVEL = -1     # gain ≥ 179: the app suggests adding light
MODES = ("continuous", "settle", "off")
MARK_TTL_S = 20.0                           # forget clipped/black exposures after this long
WARMUP_S = 0.8                              # ignore the first frames after the camera opens

# MediaPipe face-mesh landmarks used for metering
FOREHEAD, CHEEK_A, CHEEK_B = 151, 50, 280
EYE_CONTOURS = (
    (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
    (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466),
)


@dataclass(frozen=True)
class ExposureStats:
    skin: float                 # median brightness of the metering area (0-255)
    eye_clip: float             # share of pixels >= 250 inside the eye boxes (0-1); 0 without a face
    iris_dark: float            # 5th percentile inside the eye boxes; 255 without a face
    face: bool                  # True = skin/eyes measured on the face; False = picture centre fallback


def _gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    # BT.601 luma; cheaper than cv2 for the small patches we use and keeps this module OpenCV-free
    return (0.114 * frame[..., 0] + 0.587 * frame[..., 1] + 0.299 * frame[..., 2])


def _patch(gray: np.ndarray, cx: float, cy: float, half: int) -> np.ndarray:
    h, w = gray.shape[:2]
    x1, y1 = max(int(cx - half), 0), max(int(cy - half), 0)
    x2, y2 = min(int(cx + half) + 1, w), min(int(cy + half) + 1, h)
    return gray[y1:y2, x1:x2]


def measure(frame: np.ndarray, landmarks: np.ndarray | None) -> ExposureStats:
    """Meter `frame` (BGR or gray). `landmarks`: MediaPipe (≥ 468, ≥ 2) in normalised image coords, or None."""
    h, w = frame.shape[:2]
    if landmarks is None or len(landmarks) < 468:
        g = _gray(frame[int(h * 0.3):int(h * 0.7), int(w * 0.3):int(w * 0.7)])
        return ExposureStats(float(np.median(g)), 0.0, 255.0, False)
    pts = np.asarray(landmarks, float)[:, :2] * (w, h)
    face_w = float(pts[:, 0].max() - pts[:, 0].min())
    half = max(3, int(face_w * 0.04))
    skin = np.concatenate([
        _gray(_patch(frame, *pts[i], half)).ravel() for i in (FOREHEAD, CHEEK_A, CHEEK_B)])
    eyes = []
    for contour in EYE_CONTOURS:
        c = pts[list(contour)]
        (x1, y1), (x2, y2) = c.min(0), c.max(0)
        pad_x, pad_y = (x2 - x1) * 0.1, (y2 - y1) * 0.3
        x1, x2 = max(int(x1 - pad_x), 0), min(int(x2 + pad_x) + 1, w)
        y1, y2 = max(int(y1 - pad_y), 0), min(int(y2 + pad_y) + 1, h)
        if x2 > x1 and y2 > y1:
            eyes.append(_gray(frame[y1:y2, x1:x2]).ravel())
    if skin.size == 0:
        return measure(frame, None)
    if eyes:
        e = np.concatenate(eyes)
        eye_clip, iris_dark = float(np.mean(e >= CLIP_LEVEL)), float(np.percentile(e, 5))
    else:
        eye_clip, iris_dark = 0.0, 255.0
    return ExposureStats(float(np.median(skin)), eye_clip, iris_dark, True)


def split_level(level: float) -> tuple[float, int]:
    """Controller level → (DirectShow exposure, camera gain). Levels up to -5 are plain exposures (gain 0)."""
    level = float(round(level))
    if level <= EXPOSURE_MAX:
        return level, 0
    k = int(min(level - EXPOSURE_MAX, len(GAIN_LEVELS) - 1))
    return EXPOSURE_MAX, GAIN_LEVELS[k]


class ExposureController:
    """Decides when and by how much to change the exposure. Pure logic: no camera, no clock of its own."""

    def __init__(self, exposure: float, mode: str = "continuous", settle_s: float = 4.0,
                 lo: float = EXPOSURE_MIN, hi: float = LEVEL_MAX):
        if mode not in MODES:
            raise ValueError(f"unknown exposure mode {mode!r}")
        self.mode = mode
        self.lo, self.hi = lo, hi
        self.exposure = float(min(max(round(exposure), lo), hi))
        self.settle_s = settle_s
        self._t0: float | None = None
        self._last_change: float | None = None
        self._hist: deque[ExposureStats] = deque(maxlen=30)
        self._last_dir = 0
        self._last_t = 0.0
        self.changes = 0
        self.gain = STEP_GAIN               # learned brightness ratio of one exposure step
        self._learn: tuple[float, float, bool] | None = None   # (skin, exposure, face) just before a change
        self._ceiling: tuple[float, float] | None = None       # (exposure that was clipped white, when)
        self._floor: tuple[float, float] | None = None         # (exposure that was black, when)

    def override(self, exposure: float, now: float) -> None:
        """Someone else set the exposure (e.g. the user): adopt it and start judging from there."""
        self.exposure = float(min(max(round(exposure), self.lo), self.hi))
        self._last_change = now
        self._hist.clear()
        self._learn = None
        self._last_dir = 0

    def _in_settle_window(self) -> bool:
        return self._t0 is None or self._last_t - self._t0 < self.settle_s

    @property
    def settling(self) -> bool:
        """True during the first `settle_s` seconds, when big, quick corrections are allowed."""
        return self.mode != "off" and self._in_settle_window()

    def frozen(self) -> bool:
        return self.mode == "off" or (self.mode == "settle" and not self._in_settle_window())

    def update(self, stats: ExposureStats, now: float) -> float | None:
        """Feed one measurement; returns the new exposure when it should change, else None."""
        if self._t0 is None:
            self._t0 = now
        self._last_t = now
        if self.frozen():
            return None
        if now - self._t0 < WARMUP_S:
            return None                     # first frames after opening are often black / still settling
        fast = self._in_settle_window()      # both modes start fast; continuous then slows down
        if self._last_change is not None and now - self._last_change < (0.4 if fast else 1.5):
            return None                     # let the camera's new exposure show up first
        self._hist.append(stats)
        need = 3 if fast else 30            # consistent for ~0.2 s (settle) / ~2 s (continuous)
        if len(self._hist) < need:
            return None
        recent = list(self._hist)[-need:]
        if len({s.face for s in recent}) > 1:
            return None
        skin = float(np.median([s.skin for s in recent]))
        clip = float(np.median([s.eye_clip for s in recent]))
        iris = float(np.median([s.iris_dark for s in recent]))
        face = recent[-1].face
        self._learn_gain(skin, face)
        # remember exposures that were fully white / black: going back there would only bounce
        if skin >= 250:
            self._ceiling = (self.exposure, now)
        elif skin <= 5:
            self._floor = (self.exposure, now)
        for name in ("_ceiling", "_floor"):
            mark = getattr(self, name)
            if mark is not None and now - mark[1] > MARK_TTL_S:
                setattr(self, name, None)   # the light may have changed since
        if not face:
            lo, hi = NOFACE_LOW, NOFACE_HIGH
        else:
            lo, hi = (SKIN_LOW, SKIN_HIGH) if fast else (ACT_LOW, ACT_HIGH)
        steps = 0
        if skin > hi or skin < lo:
            # the whole number of steps whose predicted brightness lands closest to the target. With the
            # learned step size this never overshoots to the far side of the band (which made it hunt).
            ideal = math.log(SKIN_TARGET / max(skin, 1.0)) / math.log(self.gain)
            steps = min((math.floor(ideal), math.ceil(ideal)),
                        key=lambda s: abs(math.log(max(skin, 1.0) * self.gain ** s / SKIN_TARGET)))
            # a fully clipped / black picture says nothing about how far off we are: move boldly
            if skin >= 250:
                steps = min(steps, -3)
            elif skin <= 5:
                steps = max(steps, 3)
        if clip > EYE_CLIP_MAX:
            steps = min(steps, -1)          # eye whites blown out: darker, whatever the skin says
        if steps > 0 and clip > EYE_CLIP_OK:
            steps = 0                       # brighter would clip the eye whites
        if steps < 0 and iris < IRIS_CRUSHED and clip <= EYE_CLIP_MAX:
            steps = 0                       # darker would crush the iris
        limit = 3 if fast else 1
        steps = max(-limit, min(limit, steps))
        if (not fast and steps and self._last_dir and (steps > 0) != (self._last_dir > 0) and clip <= EYE_CLIP_MAX
                and now - (self._last_change or 0) < REVERSE_HOLD_S and FAR_LOW <= skin <= FAR_HIGH):
            steps = 0                       # anti-hunting: don't undo the last change for small swings
        new = min(max(self.exposure + steps, self.lo), self.hi)
        if self._ceiling is not None and steps > 0:
            new = min(new, self._ceiling[0] - 1)
        if self._floor is not None and steps < 0:
            new = max(new, self._floor[0] + 1)
        if new == self.exposure or (steps > 0 and new < self.exposure) or (steps < 0 and new > self.exposure):
            return None
        self._learn = (skin, self.exposure, face)
        self._last_dir = 1 if new > self.exposure else -1
        self.exposure = new
        self._last_change = now
        self._hist.clear()
        self.changes += 1
        return new

    def _learn_gain(self, skin_after: float, face: bool) -> None:
        """After a change, compare brightness before/after to learn what one step really does."""
        if self._learn is None:
            return
        skin_before, exp_before, face_before = self._learn
        self._learn = None
        n = self.exposure - exp_before
        if n == 0 or face != face_before or not (15 < skin_before < 245 and 15 < skin_after < 245):
            return                          # clipped / black or a different metering area: nothing to learn
        observed = (skin_after / skin_before) ** (1 / n)
        if not (1.0 < observed < 4.0):
            return                          # the light itself changed at the same time
        g = math.exp(0.5 * math.log(self.gain) + 0.5 * math.log(observed))
        self.gain = min(max(g, GAIN_MIN), GAIN_MAX)
