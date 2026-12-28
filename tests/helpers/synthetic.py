"""Synthetic data generators used across the test-suite.

Nothing in here touches a camera. The goal is *deterministic, realistic-enough*
inputs so that every algorithm in the tracker can be tested automatically.

    SyntheticSubject     a fake person: gaze point (px) -> backend feature vector
    make_eye_points      the 5 landmarks of one eye with a chosen iris offset / roll
    make_face_landmarks  a full (478, 3) MediaPipe-style landmark array
    wiggle_moves         a stream of mouse moves that forms a Ctrl+wiggle gesture

`eyetracker` is imported lazily inside functions so this module can be imported
even before the package exists (tests then skip via importorskip).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------- #
# Screen used by most tests: a 1920x1080 primary monitor at the origin.
# --------------------------------------------------------------------------- #
SCREEN_W, SCREEN_H = 1920, 1080

# Eye openness (EAR) values for the synthetic person.
EAR_OPEN = 0.30
EAR_LOOKING_DOWN = 0.22   # lids drop when looking at the keyboard - still "open"
EAR_CLOSED = 0.06

# Where the synthetic person's eyes point for each look-away prompt (px, can be off-screen).
LOOK_AWAY_TARGETS: dict[str, tuple[float, float]] = {
    "off_left": (-0.70 * SCREEN_W, 0.50 * SCREEN_H),
    "off_right": (1.70 * SCREEN_W, 0.50 * SCREEN_H),
    "off_up": (0.50 * SCREEN_W, -0.80 * SCREEN_H),
    # Keyboard: only *just* below the screen -> the regressor alone would say
    # "bottom edge". The classifier must use the lowered eyelids to call it OFF.
    "off_down": (0.50 * SCREEN_W, 1.08 * SCREEN_H),
    "off_monitor": (1.90 * SCREEN_W, 0.45 * SCREEN_H),
}


CONTEXT_NAMES = ["head_yaw", "head_pitch", "face_cx", "face_cy", "face_scale"]
CONTEXT_BASE = np.array([0.0, 0.0, 0.5, 0.5, 0.25])
# A realistic "sat down differently" shift, like the real failure: ~7° pitch, closer, lower in frame
POSTURE_SHIFT = np.array([0.05, 0.16, 0.012, 0.086, 0.06])


class SyntheticSubject:
    """A deterministic fake person.

    Features are a fixed random linear mix of a small non-linear basis of the
    normalised gaze point plus eyelid openness, plus Gaussian noise:

        basis = [u, v, 0.3·u², 0.3·v², 0.3·u·v, 4·(ear − EAR_OPEN)]
        u, v  = gaze point mapped to [-1, 1] across the screen (beyond ±1 off-screen)

    That mimics real backends: features vary smoothly (slightly non-linearly)
    with the gaze point, the eyelids carry extra information, and every frame is
    a bit noisy.
    """

    N_BASIS = 6

    def __init__(self, width: int = SCREEN_W, height: int = SCREEN_H,
                 n_features: int = 19, noise: float = 0.01, seed: int = 0,
                 n_context: int = 0, context_coupling: float = 3.0):
        """n_context > 0 appends head/face 'context' features (CONTEXT_NAMES). Moving the head
        (context ≠ CONTEXT_BASE) also shifts the gaze features, as it does with real eyes."""
        self.width, self.height = width, height
        self.n_gaze = n_features
        self.n_context = n_context
        self.n_features = n_features + n_context
        self.noise = noise
        mix_rng = np.random.default_rng(seed)
        self._mix = mix_rng.normal(size=(n_features, self.N_BASIS))
        self._ctx_mix = mix_rng.normal(size=(n_features, max(n_context, 1))) * context_coupling
        self._rng = np.random.default_rng(seed + 1)

    @property
    def feature_names(self) -> list[str]:
        return [f"iris_{i}" for i in range(self.n_gaze)] + CONTEXT_NAMES[:self.n_context]

    def context(self, offset=None, jitter: float = 0.002) -> np.ndarray:
        """Head/face context: base posture + offset + a little natural jitter."""
        c = CONTEXT_BASE[:self.n_context].copy()
        if offset is not None:
            c = c + np.asarray(offset, float)[:self.n_context]
        if jitter:
            c = c + self._rng.normal(0.0, jitter, size=c.shape)
        return c

    # ---- raw features ---------------------------------------------------- #
    def _basis(self, x: float, y: float, ear: float) -> np.ndarray:
        u = (x / self.width - 0.5) * 2.0
        v = (y / self.height - 0.5) * 2.0
        return np.array([u, v, 0.3 * u * u, 0.3 * v * v, 0.3 * u * v, 4.0 * (ear - EAR_OPEN)])

    def features(self, x: float, y: float, ear: float = EAR_OPEN, noisy: bool = True,
                 context: np.ndarray | None = None) -> np.ndarray:
        f = self._mix @ self._basis(x, y, ear)
        if self.n_context:
            ctx = self.context(jitter=0.002 if noisy else 0.0) if context is None else np.asarray(context, float)
            f = f + self._ctx_mix @ (ctx - CONTEXT_BASE[:self.n_context])
        if noisy and self.noise > 0:
            f = f + self._rng.normal(0.0, self.noise, size=f.shape)
        if self.n_context:
            f = np.concatenate([f, ctx])
        return f.astype(np.float64)

    # ---- FeatureResults (what a backend returns) ------------------------- #
    def result(self, x: float, y: float, ear: float = EAR_OPEN, noisy: bool = True,
               context: np.ndarray | None = None):
        from eyetracker.backends.base import FeatureResult
        return FeatureResult(features=self.features(x, y, ear, noisy, context), face_found=True,
                             eye_openness=ear, head_pose=(0.0, 0.0, 0.0))

    def look_away(self, label: str, noisy: bool = True):
        x, y = LOOK_AWAY_TARGETS[label]
        ear = EAR_LOOKING_DOWN if label == "off_down" else EAR_OPEN
        return self.result(x, y, ear, noisy)

    def closed(self):
        from eyetracker.backends.base import FeatureResult
        return FeatureResult(features=self.features(self.width / 2, self.height / 2, EAR_CLOSED),
                             face_found=True, eye_openness=EAR_CLOSED, head_pose=(0.0, 0.0, 0.0))

    @staticmethod
    def no_face():
        from eyetracker.backends.base import FeatureResult
        return FeatureResult.no_face()

    # ---- ready-made datasets -------------------------------------------- #
    def on_screen_dataset(self, n: int = 1500, seed: int = 10, context_offset=None,
                          head_motion: float = 0.0, head_follow: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Uniformly random on-screen gaze points -> (X features, Y points).

        context_offset shifts the posture for every sample; head_motion adds random head movement
        (std per context dim) as in the calibration's head-move phase. head_follow makes the head
        turn slightly toward each target (real people do this), which tempts a naive model to rely
        on head features.
        """
        rng = np.random.default_rng(seed)
        Y = np.column_stack([rng.uniform(0, self.width, n), rng.uniform(0, self.height, n)])
        rows = []
        for x, y in Y:
            ctx = None
            if self.n_context:
                off = np.zeros(self.n_context) if context_offset is None else np.asarray(context_offset)[:self.n_context]
                if head_follow:
                    u, v = (x / self.width - 0.5) * 2, (y / self.height - 0.5) * 2
                    off = off + head_follow * np.array([u, v, 0.1 * u, 0.1 * v, 0.0])[:self.n_context]
                if head_motion:
                    off = off + rng.normal(0.0, head_motion, size=self.n_context) * np.array([1, 1, 0.3, 0.3, 0.3])[:self.n_context]
                ctx = self.context(off)
            rows.append(self.features(x, y, context=ctx))
        return np.vstack(rows), Y

    def off_screen_dataset(self, per_label: int = 90) -> tuple[np.ndarray, list[str]]:
        X, labels = [], []
        for label in LOOK_AWAY_TARGETS:
            for _ in range(per_label):
                X.append(self.look_away(label).features)
                labels.append(label)
        return np.vstack(X), labels


# --------------------------------------------------------------------------- #
# Landmark generators (for backend maths tests)
# --------------------------------------------------------------------------- #
@dataclass
class EyePoints:
    left_corner: np.ndarray
    right_corner: np.ndarray
    top: np.ndarray
    bottom: np.ndarray
    iris: np.ndarray
    ear6: np.ndarray            # (6, 2) points p1..p6 for the EAR formula


def _rot(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def make_eye_points(center=(100.0, 100.0), width: float = 40.0, height: float = 14.0,
                    iris_h: float = 0.0, iris_v: float = 0.0, roll_deg: float = 0.0,
                    openness: float = 1.0) -> EyePoints:
    """One eye in image coordinates (y grows downward).

    iris_h / iris_v are the *expected* normalised iris position in [-1, 1]; `openness` scales the lid gap
    (1 = normal, ~0.2 = closed). The whole eye is rotated by roll_deg.
    """
    c = np.asarray(center, dtype=float)
    R = _rot(roll_deg)
    hw, hh = width / 2.0, height / 2.0 * openness

    def place(local):
        return c + R @ np.asarray(local, dtype=float)

    ear6 = np.array([place(p) for p in [(-hw, 0), (-hw / 3, -hh), (hw / 3, -hh),
                                         (hw, 0), (hw / 3, hh), (-hw / 3, hh)]])
    return EyePoints(left_corner=place((-hw, 0)), right_corner=place((hw, 0)),
                     top=place((0, -hh)), bottom=place((0, hh)),
                     iris=place((iris_h * hw, iris_v * max(hh, 1e-6))), ear6=ear6)


def make_face_landmarks(iris_h: float = 0.0, iris_v: float = 0.0, openness: float = 1.0,
                        roll_deg: float = 0.0) -> np.ndarray:
    """A (478, 3) landmark array in MediaPipe's normalised [0, 1] image coordinates.

    Only the indices the backend uses are meaningful; the rest sit on a plausible
    face oval so face centre / scale features stay finite.
    """
    from eyetracker.backends.mediapipe_backend import LEFT_EYE, RIGHT_EYE

    lm = np.zeros((478, 3), dtype=float)
    # a face oval around (0.5, 0.5)
    ang = np.linspace(0, 2 * np.pi, 478, endpoint=False)
    lm[:, 0] = 0.5 + 0.15 * np.cos(ang)
    lm[:, 1] = 0.5 + 0.20 * np.sin(ang)

    scale = 1 / 640.0  # build eyes in "pixels" of a 640-wide frame, then normalise
    for idx, cx in ((LEFT_EYE, 280.0), (RIGHT_EYE, 360.0)):
        e = make_eye_points(center=(cx, 220.0), iris_h=iris_h, iris_v=iris_v,
                            roll_deg=roll_deg, openness=openness)
        lm[idx.outer, :2] = e.left_corner * scale if idx is LEFT_EYE else e.right_corner * scale
        lm[idx.inner, :2] = e.right_corner * scale if idx is LEFT_EYE else e.left_corner * scale
        lm[idx.top, :2] = e.top * scale
        lm[idx.bottom, :2] = e.bottom * scale
        lm[idx.iris, :2] = e.iris * scale
        # Both EAR index sets run p1 = image-left corner … p4 = image-right corner,
        # matching make_eye_points' ear6 order, so no remapping is needed.
        for k, p in zip(idx.ear, e.ear6):
            lm[k, :2] = p * scale
    return lm


# --------------------------------------------------------------------------- #
# Calibration session simulator (for calibration + end-to-end tests)
# --------------------------------------------------------------------------- #
def simulate_calibration(schedule, subject: SyntheticSubject, collector, fps: float = 30.0,
                         eye_lag_s: float = 0.1, blink_every_s: float | None = 3.0,
                         blink_frames: int = 4) -> int:
    """Play a whole calibration schedule through `collector` as if a person did it.

    * The synthetic eyes follow the target with `eye_lag_s` delay (as real eyes do),
      so right after a dot jumps they are still on the previous dot -> the settle
      window must remove those samples.
    * Every `blink_every_s` seconds the person blinks for `blink_frames` frames
      -> the collector must drop those.
    * Look-away prompts produce the matching look-away features; the eyes-closed
      prompt produces closed-eye results.
    Returns the number of samples fed.
    """
    from eyetracker.calibration.routine import Phase

    n = 0
    t = 0.0
    dt = 1.0 / fps
    blink_period = int(round((blink_every_s or 0) * fps))
    while t < schedule.total_duration:
        seg = schedule.segment_at(t)
        if seg is None:
            break
        blinking = blink_period and (n % blink_period) < blink_frames and n > blink_frames
        if seg.phase is Phase.LOOK_AWAY:
            result = subject.closed() if seg.label == "eyes_closed" else subject.look_away(seg.label)
        elif blinking:
            result = subject.closed()
        else:
            target = schedule.target_at(max(t - eye_lag_s, 0.0)) or schedule.target_at(t)
            ctx = None
            if getattr(subject, "n_context", 0) and getattr(Phase, "HEAD", None) is seg.phase:
                # slow head movement while the eyes stay on the dot (yaw, pitch, position, distance)
                w = 2 * np.pi * (t - seg.start) / seg.duration
                ctx = subject.context(np.array([0.18 * np.sin(w), 0.18 * np.cos(w), 0.04 * np.sin(w),
                                                0.06 * np.cos(w), 0.05 * np.sin(2 * w)]))
            result = subject.result(*target, context=ctx)
        collector.add(t, result)
        n += 1
        t += dt
    return n


# --------------------------------------------------------------------------- #
# Mouse gesture generator (for activation tests)
# --------------------------------------------------------------------------- #
def wiggle_moves(t0: float = 0.0, swings: int = 4, amplitude: float = 60.0,
                 step_ms: float = 30.0, steps_per_swing: int = 3, axis: str = "x",
                 x0: float = 500.0, y0: float = 500.0) -> list[tuple[float, float, float]]:
    """Mouse moves (x, y, t_ms) for `swings` alternating swings of `amplitude` px.

    Default: 4 swings × 3 steps × 30 ms = 360 ms — a brisk, deliberate wiggle.
    """
    moves = []
    pos = x0 if axis == "x" else y0
    t = t0
    direction = 1
    for _ in range(swings):
        for _ in range(steps_per_swing):
            pos += direction * amplitude / steps_per_swing
            t += step_ms
            moves.append((pos, y0, t) if axis == "x" else (x0, pos, t))
        direction = -direction
    return moves
