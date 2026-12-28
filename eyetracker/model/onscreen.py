"""Is the user looking at the screen?  Rules + learned classifier + hysteresis.

"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eyetracker.backends.base import FeatureResult
from eyetracker.geometry import ScreenRect


class GazeState(Enum):
    ON_SCREEN = "ON_SCREEN"
    OFF_SCREEN = "OFF_SCREEN"
    EYES_CLOSED = "EYES_CLOSED"
    NO_FACE = "NO_FACE"


@dataclass(frozen=True)
class GateDecision:
    state: GazeState
    point: tuple[float, float] | None
    direction: tuple[float, float] | None
    held: bool = False


# Direction of each look-away label (screen coordinates: +y is down).
LABEL_DIRECTIONS: dict[str, tuple[float, float]] = {
    "off_left": (-1.0, 0.0), "off_right": (1.0, 0.0),
    "off_up": (0.0, -1.0), "off_down": (0.0, 1.0),
}


class OnScreenClassifier:
    """LogisticRegression on [clipped standardised features…, raw_x/W, raw_y/H (clipped to −1…2)].

    Inputs are standardised with a floor on the spread and clipped to ±4σ (same as the regressor),
    so sitting closer / tilting your head can't push it to absurd, over-confident answers.
    """

    def __init__(self, C: float = 0.3):
        self.C = C
        self._model: Pipeline | None = None
        self._scaler = None
        self._constant: float | None = None
        self._screen: ScreenRect | None = None

    def _raw(self, raw_xy: np.ndarray) -> np.ndarray:
        r = np.atleast_2d(np.asarray(raw_xy, float))
        s = self._screen
        nx = np.clip((r[:, 0] - s.x) / s.width, -1.0, 2.0)
        ny = np.clip((r[:, 1] - s.y) / s.height, -1.0, 2.0)
        return np.column_stack([nx, ny])

    def _inputs(self, features: np.ndarray, raw_xy: np.ndarray) -> np.ndarray:
        f = np.atleast_2d(np.asarray(features, float))[:, self._keep]
        return np.column_stack([self._scaler.transform(f), self._raw(raw_xy)])

    def fit(self, features: np.ndarray, raw_xy: np.ndarray, on_screen: np.ndarray,
            screen: ScreenRect, feature_names=None) -> "OnScreenClassifier":
        from eyetracker.model.regressor import build_feature_transform, split_feature_groups
        self._screen = screen
        y = np.asarray(on_screen, bool)
        if y.all() or (~y).all():
            self._constant = 1.0 if y.all() else 0.0
            return self
        feats = np.atleast_2d(np.asarray(features, float))
        # Eye features + the regressor's (head-compensated, clamped) point only. Head/face features are
        # left out: they also change when you merely sit differently, which made it call gaze "off".
        gaze_idx, _ = split_feature_groups(feature_names, feats.shape[1])
        self._keep = gaze_idx
        self._scaler = build_feature_transform(list(range(len(gaze_idx))), [], degree=1).fit(feats[:, gaze_idx])
        self._model = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000)),
        ])
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1, user_api="blas"):
            self._model.fit(self._inputs(feats, raw_xy), y.astype(int))
        return self

    def predict_proba(self, features: np.ndarray, raw_xy: tuple[float, float]) -> float:
        if self._constant is not None:
            return self._constant
        if self._model is None:
            raise RuntimeError("OnScreenClassifier used before fit")
        return float(self._model.predict_proba(self._inputs(features, raw_xy))[0, 1])


class GazeGate:
    """Per-frame state machine turning (FeatureResult, raw point) into a GateDecision."""

    def __init__(self, screen: ScreenRect, classifier: OnScreenClassifier | None = None,
                 ear_threshold: float = 0.18, closed_ms: float = 300,
                 hysteresis_frames: int = 3, outside_margin_frac: float = 0.15,
                 off_direction_centroids: dict[str, np.ndarray] | None = None,
                 label_directions: dict[str, tuple[float, float]] | None = None):
        self.screen = screen
        self.classifier = classifier
        self.ear_threshold = ear_threshold
        self.closed_ms = closed_ms
        self.hysteresis_frames = max(1, hysteresis_frames)
        self.outside_margin_frac = outside_margin_frac
        self.centroids = off_direction_centroids or {}
        self.label_directions = {**LABEL_DIRECTIONS, **(label_directions or {})}
        self.reset()

    def reset(self) -> None:
        self._last: GateDecision | None = None
        self._closed_since: float | None = None
        self._pending: GazeState | None = None
        self._pending_count = 0

    # ------------------------------------------------------------------ helpers
    def _commit(self, d: GateDecision) -> GateDecision:
        self._last = d
        self._pending, self._pending_count = None, 0
        return d

    def _is_far(self, raw: tuple[float, float]) -> bool:
        s = self.screen
        ox = max(s.x - raw[0], 0.0, raw[0] - (s.x + s.width)) / s.width
        oy = max(s.y - raw[1], 0.0, raw[1] - (s.y + s.height)) / s.height
        return ox > self.outside_margin_frac or oy > self.outside_margin_frac

    def _direction(self, features: np.ndarray | None, raw: tuple[float, float] | None) -> tuple[float, float]:
        cx, cy = self.screen.center
        if raw is not None and not self.screen.contains(*raw):
            dx, dy = raw[0] - cx, raw[1] - cy
        elif features is not None and self.centroids:
            label = min(self.centroids, key=lambda k: float(np.linalg.norm(features - self.centroids[k])))
            dx, dy = self.label_directions.get(label, (0.0, 1.0))
        elif raw is not None:
            dx, dy = raw[0] - cx, raw[1] - cy
        else:
            dx, dy = 0.0, 1.0
        n = math.hypot(dx, dy)
        return (dx / n, dy / n) if n > 1e-9 else (0.0, 1.0)

    def hold(self, result: FeatureResult, t_ms: float) -> GateDecision | None:
        """During a blink (model/blink.py): keep the last decision without feeding the blink-corrupted
        prediction into the on/off-screen logic. Still times a real eye closure. None = nothing to hold."""
        if not result.face_found or self._last is None:
            return None
        if result.eye_openness < self.ear_threshold:
            if self._closed_since is None:
                self._closed_since = t_ms
            if t_ms - self._closed_since >= self.closed_ms:
                return None                  # eyes really closed (≥ closed_ms): update() reports EYES_CLOSED
        else:
            self._closed_since = None
        return replace(self._last, held=True)

    # ------------------------------------------------------------------ main entry
    def update(self, result: FeatureResult, raw_xy: tuple[float, float] | None, t_ms: float) -> GateDecision:
        # Layer 1a: no face
        if not result.face_found:
            self._closed_since = None
            return self._commit(GateDecision(GazeState.NO_FACE, None, None))

        # Layer 1b: eyes closed vs blink
        if result.eye_openness < self.ear_threshold:
            if self._closed_since is None:
                self._closed_since = t_ms
            last = self._last
            if (t_ms - self._closed_since >= self.closed_ms or last is None
                    or last.state in (GazeState.EYES_CLOSED, GazeState.NO_FACE)):
                return self._commit(GateDecision(GazeState.EYES_CLOSED, None, None))
            return replace(last, held=True)                      # blink: freeze
        self._closed_since = None

        # Layers 1c + 2: candidate state
        if raw_xy is None:
            candidate = GateDecision(GazeState.ON_SCREEN, None, None)
        else:
            if self._is_far(raw_xy):
                on = False
            elif self.classifier is not None and result.features is not None:
                on = self.classifier.predict_proba(result.features, raw_xy) >= 0.5
            else:
                on = True
            candidate = (GateDecision(GazeState.ON_SCREEN, (float(raw_xy[0]), float(raw_xy[1])), None) if on
                         else GateDecision(GazeState.OFF_SCREEN, None, self._direction(result.features, raw_xy)))

        # Layer 3: hysteresis (skipped at start-up and when coming back from closed/no-face)
        last = self._last
        if last is None or last.state in (GazeState.EYES_CLOSED, GazeState.NO_FACE):
            return self._commit(candidate)
        if candidate.state is last.state:
            return self._commit(candidate)
        if self._pending is candidate.state:
            self._pending_count += 1
        else:
            self._pending, self._pending_count = candidate.state, 1
        if self._pending_count >= self.hysteresis_frames:
            return self._commit(candidate)
        return last
