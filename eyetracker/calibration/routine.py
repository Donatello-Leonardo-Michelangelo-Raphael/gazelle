"""Calibration schedule, sample labelling and profile training (pure logic, no Qt).

"""
from __future__ import annotations

import bisect
import logging
import math
import random
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Iterable, NamedTuple, Sequence

import numpy as np

from eyetracker.backends.base import FeatureResult, backend_preprocess
from eyetracker.geometry import ScreenRect
from eyetracker.model.onscreen import LABEL_DIRECTIONS, OnScreenClassifier
from eyetracker.model.profile import GazeProfile
from eyetracker.model.regressor import GazeRegressor

log = logging.getLogger(__name__)

MIN_ON_SAMPLES = 30
# 3×3 incl. corners (was 5 dots, centre + edge midpoints only: no corners, where gaze error is largest,
# and a ±0.2-0.4° standard error that hid real differences)
VALIDATION_FRACTIONS = [(0.15, 0.15), (0.50, 0.85), (0.85, 0.50), (0.15, 0.85), (0.50, 0.50),
                        (0.85, 0.15), (0.50, 0.15), (0.15, 0.50), (0.85, 0.85)]
GRID_FRACTIONS = (0.08, 0.36, 0.64, 0.92)      # 4×4: more vertical coverage than the old 3×3+4
VALIDATION_EVERY = 2                           # one validation dot after every 2 grid dots (one grid pass)
# Every grid point 3 times (each pass reshuffled); validation spread over all passes. More visits per dot
# help; more frames per visit do not.
GRID_PASSES = 3
# Warm-up: the first dots of a calibration tend to be less accurate than the later ones, so 4 practice dots
# come first and are never used.
WARMUP_FRACTIONS = [(0.30, 0.30), (0.70, 0.30), (0.70, 0.70), (0.30, 0.70)]
# Posture check: after the main calibration the user shifts in the seat (two blocks) and looks at 5 dots.
# Scored first with the model that never saw them (honest "after you move" accuracy), then added to the
# training, which lowers the moved-posture error with little effect on the main posture.
POSTURE_FRACTIONS = [(0.15, 0.15), (0.85, 0.15), (0.50, 0.50), (0.15, 0.85), (0.85, 0.85)]
POSTURE_BLOCKS = [("posture_back", "SIT BACK: lean back in your chair the way you do when relaxed,\n"
                                   "then look at each dot (eyes only)."),
                  ("posture_in", "LEAN IN: move a bit closer to the screen, as when reading small text,\n"
                                 "then look at each dot (eyes only).")]
POSTURE_TRAIN_TOLERANCE_DEG = 0.15   # posture dots join the training unless main validation worsens by more
# Which posture blocks join the training (select_posture_blocks). Each policy is a pair of tolerances in
# degrees of main-validation worsening: (all blocks together, a single block as the fallback).
# "first_within": all blocks if within 0.15°, else the best single block within 0.15°, else none.
# "always_both": all blocks whatever validation does (fallback only if that fit fails).
# "both_within_0.30": all blocks if within 0.30°, else as "first_within".
POSTURE_POLICIES: dict[str, tuple[float, float]] = {
    "first_within": (POSTURE_TRAIN_TOLERANCE_DEG, POSTURE_TRAIN_TOLERANCE_DEG),
    "always_both": (math.inf, POSTURE_TRAIN_TOLERANCE_DEG),
    "both_within_0.30": (0.30, POSTURE_TRAIN_TOLERANCE_DEG),
}
POSTURE_POLICY = "first_within"
CV_FOLDS = 5
CLICK_TARGETS = 9                              # "click the dots" step (window-driven, after the timed phases)
BLINK_REL_EAR = 0.6        # sample dropped if EAR < 0.6 × segment median
OUTLIER_FACTOR = 3.0       # sample dropped if feature distance > 3 × segment median distance


class Phase(Enum):
    GRID = "grid"
    PURSUIT = "pursuit"
    HEAD = "head"              # eyes stay on a dot while the head moves -> teaches head-motion tolerance
    LOOK_AWAY = "look_away"
    VALIDATION = "validation"
    POSTURE = "posture"        # after-you-move check (scored, then trained on)
    WARMUP = "warmup"          # practice dots at the start: shown, recorded as "warmup", never used
    GESTURE = "gesture"        # wink / double-blink training for the eye mouse (never gaze training)


# Wink training (eye mouse): after the look-away step the user winks each eye and blinks twice quickly,
# 3 cues each. Before every cue a "get ready" rest (label "open") says what comes next; the cue itself shows
# a short "NOW" prompt in the centre. The per-eye signals (GazeSample.eyes) of these segments go to
# control.gestures.fit_thresholds; no gaze sample from them reaches training or validation.
# "LEFT" is the user's own left eye (EyeSignals use the person's left/right, not the image's).
GESTURE_CUES = 3
GESTURE_PROMPTS: dict[str, tuple[str, str]] = {      # label -> (get-ready text, "now" text)
    "wink_left": ("Get ready: wink your LEFT eye\n(the eye on your left side; keep the right one open)",
                  "NOW\nwink your LEFT eye"),
    "wink_right": ("Get ready: wink your RIGHT eye\n(the eye on your right side; keep the left one open)",
                   "NOW\nwink your RIGHT eye"),
    "double_blink": ("Get ready: blink TWICE quickly\n(both eyes, like a double-click)",
                     "NOW\nblink twice quickly"),
}
GESTURE_DONE_PROMPT = "Eyes open, relax…"
GESTURE_EYE_FIELDS = ("ear_l", "ear_r", "blink_l", "blink_r", "squint_l", "squint_r")


# Guided head step: one movement per dot (labels/prompts in telemetry.HEAD_MOVES), 6 s each. Head-movement
# data lowers the error after sitting back.
from eyetracker.calibration.telemetry import HEAD_MOVES  # noqa: E402
HEAD_FRACTIONS = [(0.36, 0.36), (0.64, 0.36), (0.64, 0.64), (0.36, 0.64)]   # training-grid points


@dataclass(frozen=True)
class Segment:
    phase: Phase
    start: float
    duration: float
    settle: float
    label: str
    point: tuple[float, float] | None
    prompt: str | None = None


LOOK_AWAY_PROMPTS: list[tuple[str, str, tuple[float, float] | None]] = [
    ("off_left", "Look at the wall to your LEFT\n(turn your head and eyes naturally)", (-1.0, 0.0)),
    ("off_right", "Look at the wall to your RIGHT\n(turn your head and eyes naturally)", (1.0, 0.0)),
    ("off_up", "Look UP at the ceiling\n(head and eyes, naturally)", (0.0, -1.0)),
    ("off_down", "Look DOWN at your keyboard\n(as you normally would)", (0.0, 1.0)),
    ("off_monitor", "Look at your OTHER monitor\n(as you normally would)", None),
    ("eyes_closed", "Close your eyes until you hear the chime", None),
]


# --------------------------------------------------------------------------- target layout
def grid_points(screen: ScreenRect, margin_frac: float = 0.08) -> list[tuple[float, float]]:
    m = margin_frac
    f = [m, GRID_FRACTIONS[1], GRID_FRACTIONS[2], 1 - m]
    fracs = [(x, y) for y in f for x in f]
    return [(screen.x + fx_ * screen.width, screen.y + fy_ * screen.height) for fx_, fy_ in fracs]


def validation_points(screen: ScreenRect) -> list[tuple[float, float]]:
    return [(screen.x + fx * screen.width, screen.y + fy * screen.height) for fx, fy in VALIDATION_FRACTIONS]


def click_targets(screen: ScreenRect, seed: int | None = None) -> list[tuple[float, float]]:
    """9 targets for the 'click the dots' step: a jittered, shuffled 3×3 layout."""
    rng = random.Random(seed)
    pts = []
    for row in range(3):
        for col in range(3):
            fx = 0.12 + (col + rng.uniform(0.2, 0.8)) * 0.76 / 3
            fy = 0.12 + (row + rng.uniform(0.2, 0.8)) * 0.76 / 3
            pts.append((screen.x + fx * screen.width, screen.y + fy * screen.height))
    rng.shuffle(pts)
    return pts[:CLICK_TARGETS]


def lissajous(t: float, screen: ScreenRect, period: float = 20.0) -> tuple[float, float]:
    cx, cy = screen.center
    x = cx + 0.42 * screen.width * math.sin(2 * math.pi * 2 * t / period + math.pi / 2)
    y = cy + 0.42 * screen.height * math.sin(2 * math.pi * 3 * t / period)
    return x, y


# --------------------------------------------------------------------------- schedule

def gesture_segments(t: float = 0.0, open_s: float = 0.9, open_settle_s: float = 0.35, wink_s: float = 1.3,
                     double_s: float = 1.5) -> tuple[list[Segment], float]:
    """The wink step from t: rest ("open"; its settle holds the tail of the previous gesture) → cue, 3 × each
    gesture, then a last rest. The cue has no settle: the reaction and the whole gesture fall inside it.
    Returns (segments, end time). Also used alone by the tray's "Train winks…" (ui/wink_trainer.py)."""
    segs: list[Segment] = []
    for label, (ready, now) in GESTURE_PROMPTS.items():
        cue_s = double_s if label == "double_blink" else wink_s
        for _ in range(GESTURE_CUES):
            segs.append(Segment(Phase.GESTURE, t, open_s, open_settle_s, "open", None, ready))
            t += open_s
            segs.append(Segment(Phase.GESTURE, t, cue_s, 0.0, label, None, now))
            t += cue_s
    segs.append(Segment(Phase.GESTURE, t, open_s, open_settle_s, "open", None, GESTURE_DONE_PROMPT))
    return segs, t + open_s

class CalibrationSchedule:
    def __init__(self, screen: ScreenRect, point_s: float = 1.2, settle_s: float = 0.4,
                 pursuit_s: float = 16.0, pursuit_settle_s: float = 1.0,
                 head_s: float = 6.0, head_settle_s: float = 0.5, lookaway_s: float = 2.5,
                 lookaway_settle_s: float = 0.8, posture_s: float = 1.5, posture_settle_s: float = 0.6,
                 posture: bool = True, grid_passes: int = GRID_PASSES, warmup: bool = True,
                 other_monitor_direction: tuple[float, float] | None = None,
                 shuffle_seed: int | None = None, gestures: bool = True,
                 gesture_open_s: float = 0.9, gesture_open_settle_s: float = 0.35,
                 gesture_wink_s: float = 1.3, gesture_double_s: float = 1.5):
        self.screen = screen
        self.pursuit_s = pursuit_s
        self.other_monitor_direction = other_monitor_direction
        segs: list[Segment] = []
        t = 0.0

        if warmup:
            for fx, fy in WARMUP_FRACTIONS:
                p = (screen.x + fx * screen.width, screen.y + fy * screen.height)
                segs.append(Segment(Phase.WARMUP, t, point_s, settle_s, "warmup", p))
                t += point_s
        rng = random.Random(shuffle_seed)
        visits: list[tuple[int, tuple[float, float]]] = []
        for k in range(max(1, grid_passes)):
            grid = grid_points(screen)
            rng.shuffle(grid)
            if visits and grid[0] == visits[-1][1]:         # never the same point twice in a row
                grid.append(grid.pop(0))
            visits += [(k + 1, p) for p in grid]
        val = list(validation_points(screen))
        every = max(VALIDATION_EVERY, len(visits) // max(1, len(val)))
        for k, (pass_no, p) in enumerate(visits, start=1):
            suffix = "" if pass_no == 1 else str(pass_no)   # labels "on"/"val" (pass 1), "on2"/"val2", "on3"/…
            segs.append(Segment(Phase.GRID, t, point_s, settle_s, "on" + suffix, p))
            t += point_s
            if k % every == 0 and val:                      # interleaved: validation isn't all end-of-session
                segs.append(Segment(Phase.VALIDATION, t, point_s, settle_s, "val" + suffix, val.pop(0)))
                t += point_s
        for p in val:                                       # (only if the grid were shorter)
            segs.append(Segment(Phase.VALIDATION, t, point_s, settle_s, "val", p))
            t += point_s

        segs.append(Segment(Phase.PURSUIT, t, pursuit_s, pursuit_settle_s, "on", None,
                            "Follow the moving dot with your eyes"))
        t += pursuit_s

        for (fx, fy), (label, (prompt, _, _)) in zip(HEAD_FRACTIONS, HEAD_MOVES.items()):
            p = (screen.x + fx * screen.width, screen.y + fy * screen.height)
            segs.append(Segment(Phase.HEAD, t, head_s, head_settle_s, label, p, prompt))
            t += head_s

        for label, text, _ in LOOK_AWAY_PROMPTS:
            if label == "off_monitor" and other_monitor_direction is None:
                continue
            segs.append(Segment(Phase.LOOK_AWAY, t, lookaway_s, lookaway_settle_s, label, None, text))
            t += lookaway_s

        if gestures:
            g, t = gesture_segments(t, gesture_open_s, gesture_open_settle_s, gesture_wink_s, gesture_double_s)
            segs += g

        if posture:
            for b, (label, text) in enumerate(POSTURE_BLOCKS):
                fracs = POSTURE_FRACTIONS if b % 2 == 0 else POSTURE_FRACTIONS[::-1]
                for fx, fy in fracs:
                    p = (screen.x + fx * screen.width, screen.y + fy * screen.height)
                    segs.append(Segment(Phase.POSTURE, t, posture_s, posture_settle_s, label, p, text))
                    t += posture_s

        self.segments = segs
        self.total_duration = t
        self._starts = [s.start for s in segs]

    def segment_at(self, t: float) -> Segment | None:
        if t < 0 or t >= self.total_duration:
            return None
        return self.segments[bisect.bisect_right(self._starts, t) - 1]

    def target_at(self, t: float) -> tuple[float, float] | None:
        """Where the user is asked to look at schedule time t. The wink step has no dot (Segment.point is
        None) but its prompt is in the centre of the screen, so that's where the eyes rest."""
        seg = self.segment_at(t)
        if seg is None:
            return None
        if seg.phase is Phase.PURSUIT:
            return lissajous(t - seg.start, self.screen, self.pursuit_s)
        if seg.phase is Phase.GESTURE:
            return self.screen.center
        return seg.point

    @property
    def label_directions(self) -> dict[str, tuple[float, float]]:
        dirs = dict(LABEL_DIRECTIONS)
        if self.other_monitor_direction is not None:
            dirs["off_monitor"] = self.other_monitor_direction
        return dirs


# --------------------------------------------------------------------------- sample collection
@dataclass
class CalibrationData:
    X_on: np.ndarray
    Y_on: np.ndarray
    X_off: np.ndarray
    off_labels: list[str]
    X_val: np.ndarray
    Y_val: np.ndarray
    ear_open: np.ndarray
    ear_closed: np.ndarray
    label_directions: dict[str, tuple[float, float]] = field(default_factory=dict)
    groups_on: np.ndarray = field(default_factory=lambda: np.empty(0, int))   # CV groups for X_on rows
    phase_on: np.ndarray = field(default_factory=lambda: np.empty(0, str))    # "grid" | "pursuit" | "head"
    X_click: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))     # click step: features (NOT training)
    Y_click: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))     # click step: target positions
    X_post: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))      # posture check (see POSTURE_*)
    Y_post: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    groups_post: np.ndarray = field(default_factory=lambda: np.empty(0, int))
    post_labels: np.ndarray = field(default_factory=lambda: np.empty(0, str))  # "posture_back" | "posture_in"
    val_frames: int = 0             # frames shown during validation dots (after settle) …
    val_face_frames: int = 0        # … of which had a face (data loss = 1 − face/frames)
    # wink step: (label, schedule time, EyeSignals) with label "open" / "wink_left" / "wink_right" /
    # "double_blink", in time order (control.gestures.fit_thresholds input; never gaze training)
    gesture_samples: list = field(default_factory=list)


class SampleCollector:
    def __init__(self, schedule: CalibrationSchedule, pursuit_lag_s: float = 0.1):
        self.schedule = schedule
        self.pursuit_lag_s = pursuit_lag_s
        self._records: dict[int, list[tuple[float, FeatureResult]]] = {}
        self._gesture: list[tuple[str, float, object]] = []
        self._index = {id(s): i for i, s in enumerate(schedule.segments)}

    def add(self, t: float, result: FeatureResult, eyes=None) -> None:
        """One sample at schedule time t. `eyes` (EyeSignals, else result.eyes) is kept only in the wink
        step, whose samples never reach the gaze data."""
        seg = self.schedule.segment_at(t)
        if seg is None:
            return
        if seg.phase is Phase.GESTURE:
            label = seg.label
            if t - seg.start < seg.settle:
                # A rest's settle holds the tail of the previous cue's gesture: keep it under that cue's
                # label. Dropping it would leave a > 0.25 s hole, which makes the recogniser abort a wink
                # still under way when the cue ended (fit_thresholds replays these samples).
                i = self._index[id(seg)]
                prev = self.schedule.segments[i - 1] if i > 0 else None
                if prev is None or prev.phase is not Phase.GESTURE:
                    return
                label = prev.label
            eyes = eyes if eyes is not None else getattr(result, "eyes", None)
            if eyes is not None:
                self._gesture.append((label, float(t), eyes))
            return
        if t - seg.start < seg.settle:
            return
        self._records.setdefault(self._index[id(seg)], []).append((t, result))

    @staticmethod
    def _clean(records: list[tuple[float, FeatureResult]], outliers: bool) -> list[tuple[float, FeatureResult]]:
        """Drop no-face, blink and (optionally) outlier samples within one segment."""
        recs = [(t, r) for t, r in records if r.face_found and r.features is not None]
        if not recs:
            return []
        med_ear = float(np.median([r.eye_openness for _, r in recs]))
        recs = [(t, r) for t, r in recs if r.eye_openness >= BLINK_REL_EAR * med_ear]
        if outliers and len(recs) >= 3:
            F = np.vstack([r.features for _, r in recs])
            d = np.linalg.norm(F - np.median(F, axis=0), axis=1)
            md = float(np.median(d))
            if md > 0:
                recs = [rec for rec, di in zip(recs, d) if di <= OUTLIER_FACTOR * md]
        return recs

    def build(self) -> CalibrationData:
        X_on, Y_on, X_off, off_labels, X_val, Y_val = [], [], [], [], [], []
        groups_on, phase_on = [], []
        ear_open, ear_closed = [], []
        X_post, Y_post, groups_post, post_labels = [], [], [], []
        val_frames = val_face = 0
        for i, seg in enumerate(self.schedule.segments):
            records = self._records.get(i, [])
            if not records:
                continue
            if seg.phase in (Phase.WARMUP, Phase.GESTURE):
                continue
            if seg.phase is Phase.VALIDATION:
                val_frames += len(records)
                val_face += sum(1 for _, r in records if r.face_found and r.features is not None)
            if seg.phase is Phase.POSTURE:
                for _, r in self._clean(records, outliers=True):
                    X_post.append(r.features)
                    Y_post.append(seg.point)
                    groups_post.append(i)
                    post_labels.append(seg.label)
                continue
            if seg.phase in (Phase.GRID, Phase.VALIDATION):
                for _, r in self._clean(records, outliers=True):
                    if seg.phase is Phase.GRID:
                        X_on.append(r.features)
                        Y_on.append(seg.point)
                        groups_on.append(i)
                        phase_on.append("grid")
                        ear_open.append(r.eye_openness)
                    else:
                        X_val.append(r.features)
                        Y_val.append(seg.point)
            elif seg.phase is Phase.PURSUIT:
                for t, r in self._clean(records, outliers=False):
                    X_on.append(r.features)
                    Y_on.append(lissajous(t - self.pursuit_lag_s - seg.start, self.schedule.screen,
                                          self.schedule.pursuit_s))
                    groups_on.append(1000 + int((t - seg.start) // 1.0))     # 1-second blocks
                    phase_on.append("pursuit")
                    ear_open.append(r.eye_openness)
            elif seg.phase is Phase.HEAD:
                # features vary on purpose (the head moves), so no per-dot outlier rule; blinks still dropped
                for _, r in self._clean(records, outliers=False):
                    X_on.append(r.features)
                    Y_on.append(seg.point)
                    groups_on.append(i)
                    phase_on.append("head")
            elif seg.label == "eyes_closed":
                ear_closed.extend(r.eye_openness for _, r in records if r.face_found)
            else:
                for _, r in self._clean(records, outliers=False):
                    X_off.append(r.features)
                    off_labels.append(seg.label)

        def arr(rows, width=None):
            if rows:
                return np.vstack(rows).astype(float)
            return np.empty((0, width or 0))

        nf = len(X_on[0]) if X_on else (len(X_off[0]) if X_off else 0)
        return CalibrationData(
            X_on=arr(X_on, nf), Y_on=np.array(Y_on, float).reshape(-1, 2),
            X_off=arr(X_off, nf), off_labels=off_labels,
            X_val=arr(X_val, nf), Y_val=np.array(Y_val, float).reshape(-1, 2),
            ear_open=np.array(ear_open, float), ear_closed=np.array(ear_closed, float),
            label_directions=self.schedule.label_directions,
            groups_on=np.array(groups_on, int), phase_on=np.array(phase_on, dtype=str),
            X_post=arr(X_post, nf), Y_post=np.array(Y_post, float).reshape(-1, 2),
            groups_post=np.array(groups_post, int), post_labels=np.array(post_labels, dtype=str),
            val_frames=val_frames, val_face_frames=val_face,
            gesture_samples=sorted(self._gesture, key=lambda s: s[1]),
        )


# --------------------------------------------------------------------------- training
def validation_error(regressor: GazeRegressor, X_val: np.ndarray, Y_val: np.ndarray) -> float | None:
    """Mean distance between each validation dot and the mean predicted gaze on it."""
    if len(X_val) == 0:
        return None
    return float(np.mean(per_dot_errors(regressor.predict(X_val), Y_val)))


NOISE_SKIP = 3            # first samples of each dot (after the settle window) left out of the noise estimate
NOISE_MIN_SAMPLES = 4     # dots with fewer remaining samples are ignored


def fixation_noise_px(pred: np.ndarray, groups: np.ndarray, skip: int = NOISE_SKIP,
                      min_samples: int = NOISE_MIN_SAMPLES) -> tuple[float, float] | None:
    """Per-axis SD of the predicted gaze while fixating a dot, pooled over the dots.

    `pred` are regressor outputs (rows in time order), `groups` the dot each row belongs to. Each dot's
    SD is taken around its own mean (so calibration bias doesn't count). The noise really differs from
    dot to dot (real L2CS data: 21-85 px), so the median per-dot SD under-states the noise the filter
    meets (~0.8×); instead the per-dot variances are pooled (RMS), after dropping dots whose SD is more
    than 3× the median (a glance away / a late saccade, not noise). None if < 3 dots are usable.
    """
    pred = np.asarray(pred, float).reshape(-1, 2)
    groups = np.asarray(groups)
    if len(pred) != len(groups):
        return None
    sds = []
    for g in dict.fromkeys(groups.tolist()):
        rows = pred[groups == g][skip:]
        if len(rows) >= min_samples:
            sds.append(rows.std(axis=0, ddof=1))
    if len(sds) < 3:
        return None
    sds = np.array(sds)
    keep = np.all(sds <= 3.0 * np.median(sds, axis=0), axis=1)
    sx, sy = np.sqrt(np.mean(sds[keep] ** 2, axis=0))
    if not (np.isfinite(sx) and np.isfinite(sy)):
        return None
    return float(sx), float(sy)


def fit_gaze_model(kind: str, X: np.ndarray, Y: np.ndarray, names: list[str] | None, groups,
                   screen: ScreenRect, screen_width_mm: float | None = None,
                   frame: tuple[int, int] | None = None, screen_pose=None, engine: str | None = None):
    """Fit the gaze model of `kind` (see model/geometric.py MODEL_KINDS); Ridge if the geometric fit
    isn't possible (backend without L2CS angles, or the solver fails). The geometric model's own inner
    cross-validation is switched off: train_profile measures held-out error itself (cv_dot_error).
    `engine` (the backend name) picks the iris-blend weight (geometric.IRIS_BLEND_BY_ENGINE)."""
    from eyetracker.model.geometric import build_gaze_model
    model = build_gaze_model(kind, names, screen_width_mm, frame, screen_pose, engine=engine)
    if hasattr(model, "cv"):
        model.cv = False
    try:
        return model.fit(X, Y, groups=groups, feature_names=names, screen=screen)
    except Exception as exc:  # noqa: BLE001 - a failed geometric fit must not lose the calibration
        if isinstance(model, GazeRegressor):
            raise
        log.warning("Geometric gaze model failed (%s); using Ridge", exc)
        return GazeRegressor().fit(X, Y, groups=groups, feature_names=names, screen=screen)


def per_dot_errors(pred: np.ndarray, Y: np.ndarray, groups: np.ndarray | None = None) -> list[float]:
    """Distance between each dot and the mean prediction on it (dots = `groups`, else unique targets)."""
    pred, Y = np.asarray(pred, float).reshape(-1, 2), np.asarray(Y, float).reshape(-1, 2)
    keys = np.asarray(groups) if groups is not None and len(groups) == len(Y) else None
    out = []
    if keys is None:
        for target in np.unique(Y, axis=0):
            m = np.all(Y == target, axis=1)
            out.append(float(np.linalg.norm(pred[m].mean(axis=0) - target)))
    else:
        for g in dict.fromkeys(keys.tolist()):
            m = keys == g
            out.append(float(np.linalg.norm(pred[m].mean(axis=0) - Y[m][0])))
    return out


def precision_s2s_px(pred: np.ndarray, Y: np.ndarray) -> float | None:
    """RMS sample-to-sample distance of the (unsmoothed) predictions within each dot, pooled over dots."""
    pred, Y = np.asarray(pred, float).reshape(-1, 2), np.asarray(Y, float).reshape(-1, 2)
    sq = []
    for target in np.unique(Y, axis=0):
        rows = pred[np.all(Y == target, axis=1)]
        if len(rows) >= 2:
            sq.extend((np.diff(rows, axis=0) ** 2).sum(axis=1).tolist())
    return float(np.sqrt(np.mean(sq))) if sq else None


def location_groups(groups: np.ndarray, Y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """`groups` with the rows under `mask` regrouped by target location (all visits of a point = one group)."""
    out = np.asarray(groups).copy()
    if mask.any():
        _, inv = np.unique(np.round(np.asarray(Y)[mask], 1), axis=0, return_inverse=True)
        out[mask] = 3_000_000 + inv.ravel()
    return out


def cv_dot_error(kind: str, data: CalibrationData, names: list[str] | None, screen: ScreenRect,
                 screen_width_mm: float | None = None, frame: tuple[int, int] | None = None,
                 screen_pose=None, engine: str | None = None) -> float | None:
    """Mean per-dot error over the 16 grid points, each predicted by a model that never saw it
    (CV_FOLDS-fold, grouped by grid *location*, so with two passes a held-out point isn't seen through its
    other visit; pursuit blocks / head dots keep their own groups). A second, steadier accuracy figure next
    to the 9 validation dots; costs no extra calibration time."""
    from sklearn.model_selection import GroupKFold
    if len(data.groups_on) != len(data.X_on) or len(data.phase_on) != len(data.X_on):
        return None
    grid = data.phase_on == "grid"
    groups = location_groups(data.groups_on, data.Y_on, grid)
    n_groups = len(np.unique(groups))
    if grid.sum() == 0 or n_groups < 3:
        return None
    oof = np.full((len(data.X_on), 2), np.nan)
    for tr, te in GroupKFold(n_splits=min(CV_FOLDS, n_groups)).split(data.X_on, data.Y_on, groups):
        m = fit_gaze_model(kind, data.X_on[tr], data.Y_on[tr], names, groups[tr], screen, screen_width_mm, frame,
                           screen_pose, engine=engine)
        oof[te] = m.predict(data.X_on[te])
    errs = per_dot_errors(oof[grid], data.Y_on[grid], groups[grid])
    return float(np.mean(errs)) if errs else None


class PostureCandidate(NamedTuple):
    """One "main + these posture blocks" training option (see select_posture_blocks)."""
    blocks: list[str]
    v_px: float | None         # validation error (px) of the model trained with these blocks
    usable: bool = True        # False if the fit fell back to another model kind
    model: object = None


def select_posture_blocks(candidates: Iterable[PostureCandidate], labels: Sequence[str],
                          v_base: float | None, ppd: float, policy: str | None = None) -> PostureCandidate | None:
    """Which posture blocks join the training: the chosen candidate, or None (main posture only).

    `candidates` come in order: all of `labels` together first, then subsets (single blocks). They may be
    a lazy iterator: it is consumed only until the all-blocks candidate is accepted. `v_base` is the
    validation error (px) of the main-only model. The policy (POSTURE_POLICIES) gives the tolerance, in
    degrees of validation worsening, for all blocks and for a single block; single blocks within theirs
    are ranked by validation error. No validation (v_base or v_px None) counts as within tolerance."""
    all_tol, part_tol = POSTURE_POLICIES[policy or POSTURE_POLICY]
    within = lambda v, tol: v_base is None or v is None or v <= v_base + tol * ppd  # noqa: E731
    everything = set(labels)
    parts = []
    for cand in candidates:
        if not cand.usable:
            continue
        if set(cand.blocks) == everything:
            if within(cand.v_px, all_tol):
                return cand
        elif within(cand.v_px, part_tol):
            parts.append(cand)
    return min(parts, key=lambda c: c.v_px if c.v_px is not None else 0.0) if parts else None


def train_profile(data: CalibrationData, backend: str, camera_name: str, screen: ScreenRect,
                  feature_names: list[str], px_per_deg: float | None = None, model: str | None = None,
                  screen_width_mm: float | None = None, frame: tuple[int, int] | None = None,
                  screen_pose=None) -> GazeProfile:
    from eyetracker.model.geometric import DEFAULT_MODEL, MODEL_KINDS, model_kind
    if len(data.X_on) < MIN_ON_SAMPLES:
        raise ValueError(
            f"Not enough calibration data ({len(data.X_on)} usable on-screen samples, "
            f"need ≥ {MIN_ON_SAMPLES}). Make sure your face is visible and well lit, then try again.")
    names = list(feature_names) if feature_names and len(feature_names) == data.X_on.shape[1] else None
    groups = data.groups_on if len(data.groups_on) == len(data.X_on) else None
    ppd = px_per_deg or 46.8
    fit = lambda kind, X, Y, G: fit_gaze_model(kind, X, Y, names, G, screen, screen_width_mm, frame,  # noqa: E731
                                               screen_pose, engine=backend)

    base = fit(model or DEFAULT_MODEL, data.X_on, data.Y_on, groups)
    kind = model_kind(base)
    scores = {}                     # validation error of every model kind (diagnostics, shown in the log)
    if px_per_deg and len(data.X_val):
        for other in MODEL_KINDS:
            m = base if other == kind else None
            if m is None:
                try:
                    m = fit(other, data.X_on, data.Y_on, groups)
                except Exception:  # noqa: BLE001
                    continue
                if model_kind(m) != other:
                    continue
            e = validation_error(m, data.X_val, data.Y_val)
            if e is not None:
                scores[other] = round(e / px_per_deg, 2)
        log.info("Calibration model %s; validation error by model: %s", kind, scores)

    cv_px = None
    try:
        cv_px = cv_dot_error(kind, data, names, screen, screen_width_mm, frame, screen_pose, engine=backend)
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never lose the calibration
        log.warning("Cross-validated calibration score failed: %s", exc)

    # ---- posture check: score with the model that never saw it, then (usually) train on it too
    reg, posture_px, posture_by_block, posture_trained = base, None, {}, False
    posture_blocks: list[str] = []
    n_post_dots = len(np.unique(data.groups_post)) if len(data.groups_post) == len(data.X_post) else 0
    if len(data.X_post) and n_post_dots >= 3:
        post_pred = base.predict(data.X_post)
        posture_px = float(np.mean(per_dot_errors(post_pred, data.Y_post, data.groups_post)))
        for label in dict.fromkeys(data.post_labels.tolist()):
            m = data.post_labels == label
            posture_by_block[label] = round(float(np.mean(
                per_dot_errors(post_pred[m], data.Y_post[m], data.groups_post[m]))) / ppd, 2)
        try:
            # Candidates: every block, then each block alone (one block can help where both together cost the
            # main posture accuracy). Which one wins is POSTURE_POLICY's call (select_posture_blocks); fitted
            # lazily, in this order.
            v_base = validation_error(base, data.X_val, data.Y_val)
            labels = list(dict.fromkeys(data.post_labels.tolist()))
            options = [labels] + ([[lb] for lb in labels] if len(labels) > 1 else [])
            tried = []

            def candidates():
                for blocks in options:
                    m = np.isin(data.post_labels, blocks)
                    if len(np.unique(data.groups_post[m])) < 3:
                        continue
                    G = None if groups is None else np.r_[groups, 500_000 + data.groups_post[m]]
                    cand = fit(kind, np.vstack([data.X_on, data.X_post[m]]), np.vstack([data.Y_on, data.Y_post[m]]),
                               G)
                    v_cand = validation_error(cand, data.X_val, data.Y_val)
                    tried.append(("+".join(blocks), v_cand and round(v_cand)))
                    yield PostureCandidate(blocks, v_cand, model_kind(cand) == kind, cand)

            chosen = select_posture_blocks(candidates(), labels, v_base, ppd)
            if chosen is not None:
                reg, posture_blocks = chosen.model, chosen.blocks
            posture_trained = bool(posture_blocks)
            log.info("Posture check %.2f° (%s); trained on: %s (validation px: main only %s, tried %s)",
                     posture_px / ppd, posture_by_block, posture_blocks or "nothing", v_base and round(v_base), tried)
        except Exception as exc:  # noqa: BLE001
            log.warning("Training on the posture check failed: %s", exc)

    clf = None
    if len(data.X_off) >= 10:
        feats = np.vstack([data.X_on, data.X_off])
        raw = np.vstack([reg.predict(data.X_on), reg.predict(data.X_off)])
        labels = np.r_[np.ones(len(data.X_on), bool), np.zeros(len(data.X_off), bool)]
        clf = OnScreenClassifier().fit(feats, raw, labels, screen, feature_names=names)

    if len(data.ear_open) and len(data.ear_closed):
        ear_t = (float(np.median(data.ear_open)) + float(np.median(data.ear_closed))) / 2.0
        ear_t = min(max(ear_t, 0.12), 0.25)
    else:
        ear_t = 0.18

    centroids = {}
    labels_arr = np.array(data.off_labels)
    for label in sorted(set(data.off_labels)):
        centroids[label] = data.X_off[labels_arr == label].mean(axis=0)

    err_px = validation_error(reg, data.X_val, data.Y_val)
    prec_px = precision_s2s_px(reg.predict(data.X_val), data.Y_val) if len(data.X_val) else None
    loss_pct = (100.0 * (1.0 - data.val_face_frames / data.val_frames)) if data.val_frames else None

    corrector, click_raw, click_corrected = None, None, None
    from eyetracker.model.corrector import GazeCorrector
    if len(data.X_click):
        corrector, click_raw, click_corrected = GazeCorrector.from_calibration_clicks(
            reg.predict(data.X_click), data.Y_click, screen.width, screen.height, ppd)
    else:
        corrector = GazeCorrector(screen.width, screen.height, ppd)
    deg = (lambda v: v / px_per_deg if (v is not None and px_per_deg) else None)  # noqa: E731

    noise_px = None                  # per-frame fixation noise -> the smoothing filter's noise model
    if len(data.phase_on) == len(data.X_on) and len(data.groups_on) == len(data.X_on):
        grid = data.phase_on == "grid"
        if grid.any():
            noise_px = fixation_noise_px(reg.predict(data.X_on[grid]), data.groups_on[grid])

    gesture_thresholds, gesture_report = fit_gesture_thresholds(getattr(data, "gesture_samples", None) or [])

    return GazeProfile(
        backend=backend, camera_name=camera_name, screen=screen,
        feature_names=list(feature_names), regressor=reg, classifier=clf,
        ear_threshold=ear_t, off_direction_centroids=centroids,
        validation_error_px=err_px, validation_error_deg=deg(err_px),
        created_at=datetime.now().isoformat(timespec="seconds"),
        posture_ref=posture_reference(data, names),
        corrector=corrector, click_error_px=click_raw, click_error_corrected_px=click_corrected,
        noise_px=noise_px, model_kind=kind, model_scores=scores, preprocess=backend_preprocess(backend),
        validation_dots=len(np.unique(data.Y_val, axis=0)) if len(data.Y_val) else 0,
        cv_error_deg=deg(cv_px), precision_deg=deg(prec_px), data_loss_pct=loss_pct,
        posture_error_deg=deg(posture_px), posture_errors=posture_by_block, posture_trained=posture_trained,
        posture_blocks=list(posture_blocks),
        gesture_thresholds=gesture_thresholds, gesture_report=gesture_report,
    )


# --------------------------------------------------------------------------- wink training
GESTURE_REPORT_KEYS = {"wink_left": "left", "wink_right": "right", "double_blink": "double"}


def gesture_status(report, label: str) -> tuple[bool | None, str | None]:
    """(learned?, tip) for one gesture label from fit_thresholds' report; (None, None) if it doesn't say.
    The report has report["gestures"][label] = {"ok": …, "tips": [...]}; also accepted (tolerant):
    report[label] = {"ok": …, "tip": …} or a bool, report["ok"][label] / report["tips"][label], and the
    short keys "left" / "right" / "double"."""
    if not isinstance(report, dict):
        return None, None
    keys = (label, GESTURE_REPORT_KEYS.get(label, label))
    ok, tip = None, None
    per = report.get("gestures") if isinstance(report.get("gestures"), dict) else {}
    for k in keys:
        v = per.get(k, report.get(k))
        if isinstance(v, dict):
            ok = v.get("ok", ok)
            tips = v.get("tips")
            tip = v.get("tip") or (tips[0] if isinstance(tips, (list, tuple)) and tips else None) or tip
        elif isinstance(v, (bool, np.bool_)):
            ok = bool(v)
        if ok is not None:
            break
    for flags_key, tips_key in (("ok", "tips"), ("ok", "tip")):
        flags, tips = report.get(flags_key), report.get(tips_key)
        for k in keys:
            if ok is None and isinstance(flags, dict) and k in flags:
                ok = flags[k]
            if tip is None and isinstance(tips, dict) and tips.get(k):
                tip = tips[k]
    return (None if ok is None else bool(ok)), (str(tip) if tip else None)


def gesture_summary(report) -> str:
    """One line for the log: 'left ✓ right ✗ double ✓' (+ the report's other numbers)."""
    parts = []
    for label, short in GESTURE_REPORT_KEYS.items():
        ok, _ = gesture_status(report, label)
        parts.append(f"{short} {'?' if ok is None else ('ok' if ok else 'FAILED')}")
    return ", ".join(parts)


def fit_gesture_thresholds(samples: list) -> tuple[dict | None, dict | None]:
    """Wink / double-blink thresholds from the wink step: (GestureThresholds.to_dict(), report), or
    (None, None) without eye samples, without the gestures module, or if the fit fails. Never raises: a
    missing wink training must not lose the calibration."""
    if not samples:
        log.info("Wink training: no eye samples (engine without per-eye signals, or no face)")
        return None, None
    try:
        from eyetracker.control.gestures import fit_thresholds
    except ImportError as exc:
        log.info("Wink training skipped: gestures module unavailable (%s)", exc)
        return None, None
    try:
        th, report = fit_thresholds(list(samples))
    except Exception as exc:  # noqa: BLE001
        log.warning("Wink training failed: %s", exc)
        return None, None
    if th is None:
        thresholds = None
    elif hasattr(th, "to_dict"):
        thresholds = th.to_dict()
    else:
        thresholds = dict(th) if isinstance(th, dict) else None
    report = dict(report) if isinstance(report, dict) else None
    counts = {}
    for label, _, _ in samples:
        counts[label] = counts.get(label, 0) + 1
    log.info("Wink training (%s samples): %s; report %s", counts, gesture_summary(report), report)
    return thresholds, report


def _eyes_row(eyes) -> list[float]:
    return [float(getattr(eyes, f, 0.0) or 0.0) for f in GESTURE_EYE_FIELDS]


def _make_eyes(row):
    """EyeSignals from a saved row (a plain namespace with the same fields if backends lack EyeSignals)."""
    vals = dict(zip(GESTURE_EYE_FIELDS, (float(v) for v in row)))
    try:
        from eyetracker.backends.base import EyeSignals
        return EyeSignals(**vals)
    except Exception:  # noqa: BLE001
        from types import SimpleNamespace
        return SimpleNamespace(**vals)


def load_gesture_samples(path) -> list:
    """The wink step's (label, t, EyeSignals) from a saved calibration npz; [] for older files."""
    with np.load(path, allow_pickle=False) as z:
        if "gesture_labels" not in z.files:
            return []
        labels, ts, eyes = z["gesture_labels"], z["gesture_t"], z["gesture_eyes"]
        return [(str(lb), float(t), _make_eyes(e)) for lb, t, e in zip(labels, ts, eyes)]


def posture_reference(data: CalibrationData, feature_names: list[str] | None) -> dict[str, float]:
    """Median head pose / face position+scale while looking at the grid dots (for drift detection)."""
    if not feature_names or len(data.X_on) == 0:
        return {}
    rows = data.X_on[data.phase_on == "grid"] if len(data.phase_on) == len(data.X_on) else data.X_on
    if len(rows) == 0:
        rows = data.X_on
    return {n: float(np.median(rows[:, i])) for i, n in enumerate(feature_names)
            if n.startswith(("head_", "face_"))}


def save_calibration_data(data: CalibrationData, path, feature_names: list[str] | None = None):
    """Store the numeric calibration samples (no images) so a poor calibration can be analysed offline."""
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gs = list(getattr(data, "gesture_samples", None) or [])
    np.savez_compressed(path, gesture_labels=np.array([s[0] for s in gs], dtype=str),
                        gesture_t=np.array([s[1] for s in gs], float),
                        gesture_eyes=np.array([_eyes_row(s[2]) for s in gs], float).reshape(-1, len(GESTURE_EYE_FIELDS)),
                        X_on=data.X_on, Y_on=data.Y_on, groups_on=data.groups_on, phase_on=data.phase_on,
                        X_post=data.X_post, Y_post=data.Y_post, groups_post=data.groups_post,
                        post_labels=data.post_labels,
                        X_click=data.X_click, Y_click=data.Y_click,
                        X_off=data.X_off, off_labels=np.array(data.off_labels, dtype=str),
                        X_val=data.X_val, Y_val=data.Y_val, ear_open=data.ear_open, ear_closed=data.ear_closed,
                        feature_names=np.array(feature_names or [], dtype=str))
    return path
