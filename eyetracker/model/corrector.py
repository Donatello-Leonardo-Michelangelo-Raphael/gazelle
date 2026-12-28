"""GazeCorrector: learns a small correction (offset, later affine) from moments where the true gaze
point is known: calibration click targets and everyday mouse clicks (you look where you click).


* robust: blind clicks are gated out (6° from the corrected prediction; 10° from the raw one while
  fewer than 5 clicks have been accepted, so the corrector can't lock itself into its own error)
* adaptive: exponential time decay (half-life 5 min) follows posture drift
* offset first (2 params); robust affine (6 params) once ≥ 15 clicks cover ≥ 3 screen regions
* move check: the gate throws away clicks far from the prediction (blind clicks). If most recent clicks
  are thrown away AND they all miss in the same direction, it isn't blind clicking: the setup changed
  (you or the camera moved) and the gate is refusing exactly the clicks that would fix it.
  `move_suspected()` reports that, so the app can suggest getting back into position or re-anchoring.
* re-anchor: a short dot check (accuracy test / quick re-anchor) fits a per-axis scale + offset
  (`anchor`) that is applied BEFORE the click offset/affine. A calibration doesn't carry over well to a
  new posture or lighting (several degrees); re-anchoring on a few dots brings that
  back down. Re-anchoring drops the clicks learned so far (they were for the old posture).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MISS_WINDOW = 8          # look at the last 8 clicks …
MISS_MIN = 4             # … at least 4 of them refused by the gate …
MISS_CONSISTENCY = 0.8   # … missing in the same direction: |mean miss| ≥ 0.8 × mean |miss|


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, c[-1] / 2.0)])


@dataclass
class ClickPair:
    pred: tuple[float, float]     # uncorrected regressor prediction
    target: tuple[float, float]   # where the user clicked / the calibration target
    t: float
    accepted: bool


@dataclass
class GazeCorrector:
    screen_w: float
    screen_h: float
    px_per_deg: float = 46.8
    half_life_s: float = 300.0
    gate_deg: float = 6.0
    initial_gate_deg: float = 10.0
    warmup: int = 5
    min_affine: int = 15
    prior_weight: float = 3.0         # pseudo-clicks pulling toward the calibration offset
    base_offset: np.ndarray = field(default_factory=lambda: np.zeros(2))
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))
    affine: np.ndarray | None = None  # 2×3 on normalised coords [x/W, y/H, 1] → pixels
    pairs: list[ClickPair] = field(default_factory=list)
    anchor: np.ndarray | None = None  # 2×2 [[scale_x, offset_x], [scale_y, offset_y]] on raw predictions
    anchor_info: dict = field(default_factory=dict)   # when / how many dots / errors (for the UI)

    # ------------------------------------------------------------------ queries
    @property
    def n_accepted(self) -> int:
        return sum(p.accepted for p in self.pairs)

    def anchored(self, x: float, y: float) -> tuple[float, float]:
        """The re-anchor step on its own (identity when none is set)."""
        a = getattr(self, "anchor", None)          # older pickled correctors lack the field
        if a is None:
            return float(x), float(y)
        return float(a[0, 0] * x + a[0, 1]), float(a[1, 0] * y + a[1, 1])

    def apply(self, x: float, y: float) -> tuple[float, float]:
        x, y = self.anchored(x, y)
        if self.affine is not None:
            v = np.array([x / self.screen_w, y / self.screen_h, 1.0])
            cx, cy = self.affine @ v
            return float(cx), float(cy)
        return float(x + self.offset[0]), float(y + self.offset[1])

    def _from_anchored(self, x: float, y: float) -> tuple[float, float]:
        if self.affine is not None:
            cx, cy = self.affine @ np.array([x / self.screen_w, y / self.screen_h, 1.0])
            return float(cx), float(cy)
        return float(x + self.offset[0]), float(y + self.offset[1])

    def move_suspected(self) -> np.ndarray | None:
        """Mean miss (px, target − corrected gaze) when recent clicks are refused by the gate and all miss
        the same way: the setup changed. None otherwise."""
        recent = self.pairs[-MISS_WINDOW:]
        refused = [p for p in recent if not p.accepted]
        if len(refused) < MISS_MIN:
            return None
        R = np.array([np.subtract(p.target, self._from_anchored(*p.pred)) for p in refused], float)
        mean = R.mean(axis=0)
        mags = np.linalg.norm(R, axis=1)
        if np.linalg.norm(mean) < MISS_CONSISTENCY * mags.mean():
            return None
        return mean

    def summary(self) -> str:
        mode = "affine" if self.affine is not None else "offset"
        return (f"{self.n_accepted} clicks learned ({mode}, offset {self.offset[0]:+.0f}, {self.offset[1]:+.0f} px)")

    # ------------------------------------------------------------------ learning
    def set_base(self, offset) -> None:
        self.base_offset = np.asarray(offset, float).copy()
        self.offset = self.base_offset.copy()
        self.affine = None

    def would_accept(self, pred: tuple[float, float], target: tuple[float, float]) -> bool:
        """The blind-click gate on its own (no learning): is `target` plausibly where the user looked,
        given the uncorrected prediction `pred`? Also used to screen weak pointer labels."""
        if self.n_accepted >= self.warmup:
            ref, limit = self.apply(*pred), self.gate_deg
        else:
            ref, limit = self.anchored(*pred), self.initial_gate_deg
        return math.dist(ref, target) <= limit * self.px_per_deg

    def add(self, pred: tuple[float, float], target: tuple[float, float], t: float) -> bool:
        """Learn from one known-gaze moment. Returns True if accepted (not a blind click)."""
        accepted = self.would_accept(pred, target)
        pred = self.anchored(*pred)                # clicks are learned on top of the re-anchor
        self.pairs.append(ClickPair((float(pred[0]), float(pred[1])), (float(target[0]), float(target[1])),
                                    float(t), accepted))
        if accepted:
            self._refit(t)
        return accepted

    def _weights(self, now: float, acc: list[ClickPair]) -> np.ndarray:
        return np.array([0.5 ** (max(now - p.t, 0.0) / self.half_life_s) for p in acc])

    def _refit(self, now: float) -> None:
        acc = [p for p in self.pairs if p.accepted]
        if not acc:
            return
        P = np.array([p.pred for p in acc])
        T = np.array([p.target for p in acc])
        w = self._weights(now, acc)
        R = T - P
        # robust offset: weighted median, with the calibration offset as `prior_weight` pseudo-observations
        vals_w = np.r_[w, self.prior_weight]
        self.offset = np.array([weighted_median(np.r_[R[:, k], self.base_offset[k]], vals_w) for k in range(2)])
        self.affine = None
        if len(acc) >= self.min_affine and self._regions(T) >= 3:
            self.affine = self._fit_affine(P, T, w)

    def _regions(self, T: np.ndarray) -> int:
        cx = np.clip((T[:, 0] / self.screen_w * 3).astype(int), 0, 2)
        cy = np.clip((T[:, 1] / self.screen_h * 3).astype(int), 0, 2)
        return len(set(zip(cx.tolist(), cy.tolist())))

    def _fit_affine(self, P: np.ndarray, T: np.ndarray, w: np.ndarray, iters: int = 10) -> np.ndarray:
        """Huber-IRLS weighted ridge toward 'identity + offset' (so few clicks can't distort it)."""
        V = np.column_stack([P[:, 0] / self.screen_w, P[:, 1] / self.screen_h, np.ones(len(P))])
        A0 = np.array([[self.screen_w, 0.0, self.offset[0]], [0.0, self.screen_h, self.offset[1]]])
        lam = 0.5 * np.eye(3)                   # gentle ridge toward A0 = identity + current offset
        delta = 1.5 * self.px_per_deg
        A = A0.copy()
        for _ in range(iters):
            r = np.linalg.norm(V @ A.T - T, axis=1)
            hub = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-9))
            W = w * hub
            M = V.T @ (W[:, None] * V) + lam
            for k in range(2):
                A[k] = np.linalg.solve(M, V.T @ (W * T[:, k]) + lam @ A0[k])
        return A

    def set_anchor(self, anchor: np.ndarray | None, info: dict | None = None) -> None:
        """Install a re-anchor (from `fit_anchor`); the click offsets/affine start again from zero."""
        self.anchor = None if anchor is None else np.asarray(anchor, float).reshape(2, 2).copy()
        self.anchor_info = dict(info or {})
        self.base_offset = np.zeros(2)
        self.offset = np.zeros(2)
        self.affine = None
        self.pairs = []

    # ------------------------------------------------------------------ calibration helpers
    @classmethod
    def from_calibration_clicks(cls, preds: np.ndarray, targets: np.ndarray, screen_w: float, screen_h: float,
                                px_per_deg: float = 46.8) -> tuple["GazeCorrector", float | None, float | None]:
        """Initial corrector from the calibration click step + honest scores.

        Returns (corrector, uncorrected_error_px, leave-one-out corrected_error_px).
        """
        c = cls(screen_w, screen_h, px_per_deg)
        preds, targets = np.asarray(preds, float), np.asarray(targets, float)
        if len(preds) == 0:
            return c, None, None
        R = targets - preds
        ok = np.linalg.norm(R, axis=1) <= c.initial_gate_deg * px_per_deg
        if ok.sum() == 0:
            return c, float(np.mean(np.linalg.norm(R, axis=1))), None
        c.set_base(np.median(R[ok], axis=0))
        raw_err = float(np.mean(np.linalg.norm(R, axis=1)))
        loo = []
        for i in range(len(R)):
            others = np.delete(np.arange(len(R)), i)
            others = others[ok[others]]
            off = np.median(R[others], axis=0) if len(others) else np.zeros(2)
            loo.append(float(np.linalg.norm(R[i] - off)))
        return c, raw_err, float(np.mean(loo))


# --------------------------------------------------------------------------- re-anchoring
ANCHOR_SCALE_SD = 0.5           # prior on the per-axis scale (around 1). Real sessions differ a lot: the
                                # the engine's yaw gain can differ a lot between sessions
ANCHOR_NOISE = 0.05             # per-dot error of the mean prediction, in screen widths/heights (~2.5°)
ANCHOR_MIN_SCALE, ANCHOR_MAX_SCALE = 0.4, 2.5


def fit_anchor(preds: np.ndarray, targets: np.ndarray, screen_w: float, screen_h: float) -> np.ndarray:
    """Per-axis scale + offset mapping mean raw predictions on k dots to the dots.

    k < 3: offset only. k ≥ 3: scale + offset per axis (MAP with a N(1, ANCHOR_SCALE_SD²) prior on the
    scale, dot noise ANCHOR_NOISE, both in normalised screen units), clamped to [0.4, 2.5] so a bad dot
    can't fold the map.
    Returns [[sx, ox], [sy, oy]] such that corrected = s·raw + o.
    """
    P = np.asarray(preds, float).reshape(-1, 2)
    T = np.asarray(targets, float).reshape(-1, 2)
    A = np.array([[1.0, 0.0], [1.0, 0.0]])
    if len(P) == 0:
        return A
    for k, size in enumerate((screen_w, screen_h)):
        p, t = P[:, k] / size, T[:, k] / size          # normalised, so the prior is screen-size free
        if len(P) < 3:
            A[k] = (1.0, float(np.mean(t - p)) * size)
            continue
        lam = (ANCHOR_NOISE / ANCHOR_SCALE_SD) ** 2     # minimise Σ(s·p + o − t)² + lam·(s − 1)²
        M = np.array([[np.sum(p * p) + lam, np.sum(p)], [np.sum(p), len(p)]])
        b = np.array([np.sum(p * t) + lam, np.sum(t)])
        s_, o_ = np.linalg.solve(M, b)
        s_ = float(np.clip(s_, ANCHOR_MIN_SCALE, ANCHOR_MAX_SCALE))
        o_ = float(np.mean(t - s_ * p))
        A[k] = (s_, o_ * size)
    return A


def apply_anchor(anchor: np.ndarray, P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, float).reshape(-1, 2)
    return np.column_stack([anchor[0, 0] * P[:, 0] + anchor[0, 1], anchor[1, 0] * P[:, 1] + anchor[1, 1]])


def anchor_loo_error(preds: np.ndarray, targets: np.ndarray, screen_w: float, screen_h: float) -> float | None:
    """Honest score of re-anchoring: mean error on each dot with the anchor fitted on the other dots."""
    P = np.asarray(preds, float).reshape(-1, 2)
    T = np.asarray(targets, float).reshape(-1, 2)
    if len(P) < 2:
        return None
    errs = []
    for i in range(len(P)):
        keep = np.arange(len(P)) != i
        A = fit_anchor(P[keep], T[keep], screen_w, screen_h)
        errs.append(float(np.linalg.norm(apply_anchor(A, P[i:i + 1])[0] - T[i])))
    return float(np.mean(errs))
