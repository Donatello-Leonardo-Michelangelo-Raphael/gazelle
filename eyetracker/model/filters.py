"""Smoothing filters (fixation-aware, One-Euro, Kalman) and saccade-aware outlier rejection.

"""
from __future__ import annotations

import math
from collections import deque
from typing import Protocol

import numpy as np

MIN_DT = 1e-3
DEFAULT_NOISE_PX = 40.0     # per-axis SD of raw gaze in a fixation (typical for L2CS on a 720p webcam)


def _noise_pair(noise_px) -> tuple[float, float]:
    """(σx, σy) from None / a number / a pair; non-finite or tiny values fall back to the default."""
    if noise_px is None:
        return DEFAULT_NOISE_PX, DEFAULT_NOISE_PX
    if np.isscalar(noise_px):
        noise_px = (noise_px, noise_px)
    out = []
    for v in tuple(noise_px)[:2]:
        v = float(v)
        out.append(min(max(v, 2.0), 500.0) if math.isfinite(v) else DEFAULT_NOISE_PX)
    return out[0], out[1]


class OneEuroFilter:
    """Casiez, Roussel & Vogel (CHI 2012): low-pass filter whose cutoff rises with speed."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: float | None = None
        self._dx = 0.0
        self._t: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self._x is None or self._t is None:
            self._x, self._t = float(x), t
            return float(x)
        dt = max(t - self._t, MIN_DT)
        self._t = max(t, self._t)
        dx = (x - self._x) / dt
        self._dx += self._alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        self._x += self._alpha(cutoff, dt) * (x - self._x)
        return self._x


class PointFilter(Protocol):
    def filter(self, x: float, y: float, t: float) -> tuple[float, float]: ...

    def reset(self) -> None: ...


class OneEuroPointFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0):
        self._fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def filter(self, x: float, y: float, t: float) -> tuple[float, float]:
        return self._fx(x, t), self._fy(y, t)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()


class KalmanPointFilter:
    """Constant-velocity Kalman filter on (x, y).

    `measurement_noise` is the per-frame noise variance in px² (a number, or (σx², σy²) per axis).
    The default 1600 px² = (40 px)² matches the noise typical of a real calibration; the old
    400 px² (20 px) under-estimated it by half, so the filter trusted each noisy frame too much.
    """

    def __init__(self, process_noise: float = 1000.0,
                 measurement_noise: float | tuple[float, float] = DEFAULT_NOISE_PX ** 2):
        self.q = process_noise
        self.r = measurement_noise
        self.reset()

    def reset(self) -> None:
        self._s: np.ndarray | None = None   # [x, y, vx, vy]
        self._P: np.ndarray | None = None
        self._t: float | None = None

    def filter(self, x: float, y: float, t: float) -> tuple[float, float]:
        z = np.array([x, y], float)
        r = np.broadcast_to(np.asarray(self.r, float), (2,))
        if self._s is None:
            self._s = np.array([x, y, 0.0, 0.0])
            self._P = np.diag([r[0], r[1], 1e4, 1e4])
            self._t = t
            return float(x), float(y)
        dt = max(t - self._t, MIN_DT)
        self._t = max(t, self._t)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        # white-acceleration process noise
        q = self.q * self.q
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        Q = G @ G.T * q
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.diag(r)
        s = F @ self._s
        P = F @ self._P @ F.T + Q
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        self._s = s + K @ (z - H @ s)
        self._P = (np.eye(4) - K @ H) @ P
        return float(self._s[0]), float(self._s[1])


class FixationFilter:
    """Fixation/saccade switching estimator for webcam gaze (white noise of ~1° per frame).

    Gaze is a sequence of fixations (the point barely moves) joined by saccades (it jumps within
    one frame). So instead of a motion model, the estimate is

    * **in a fixation**: the running mean of the samples since the fixation started, i.e. a Kalman
      filter with ~zero process noise. The effective sample count `n` grows 1, 2, 3, ... and is capped
      at `window_s` worth of frames, which turns the mean into an exponential moving average with that
      time constant -- so slow drift and smooth pursuit are still followed;
    * **on a saccade**: a generalized-likelihood-ratio change test (Willsky & Jones) with per-axis noise
      (σx, σy). For each candidate change point k = 1..`max_lookback` frames back, the mean of the last k
      samples is compared with the estimate as it was before them::

          stat_k = |(mean(z[-k:]) - m_before) / σ|² / (1/k + 1/n_before)      (~ χ²₂ when nothing moved)

      - big jump: the last `confirm_frames` samples (default 2, so a one-frame glitch is ignored) are each
        > `jump_sigma` σ away and agree with each other -> switch now;
      - moderate shift: stat_k > `shift_chi2` for some k ≥ 2, and every one of those k samples lies on the
        same side (projection onto the shift ≥ `consistency` × its length, so one wild sample can't fire it).
      On a switch the estimate is re-seeded from the post-jump samples (their mean, n = k), never from a
      single noisy frame unless the jump is unmistakable;
    * **smooth pursuit / drift**: over the last `trend_window` samples, if a straight line's slope is
      significant (|slope/σ|²·Σ(t-t̄)² > `trend_chi2`) and the line fits better than any single step
      (a step would be a saccade), the estimate jumps to the line's current value instead of lagging.

    σ starts at `noise_px` (measured at calibration, GazeProfile.noise_px) and, if `noise_adapt_s` > 0,
    slowly follows the clipped squared residuals seen in fixations (within `noise_adapt_range` × the
    start value) -- the real noise differs between screen regions and sessions. The learned σ survives
    reset(), which GazeEngine calls after every big saccade or state change.

    Constant-velocity Kalman models are wrong for gaze (the eye does not keep moving after a saccade),
    which is why they overshoot or lag; this filter has neither by construction.
    Evaluation: eyetracker/tools/filter_eval.py.
    """

    def __init__(self, noise_px: float | tuple[float, float] | None = None, window_s: float = 0.4,
                 shift_chi2: float = 14.0, jump_sigma: float = 5.0, confirm_frames: int = 2,
                 max_lookback: int = 6, consistency: float = 0.3, trend_window: int = 12,
                 trend_min: int = 6, trend_chi2: float = 16.0, noise_adapt_s: float = 2.0,
                 noise_adapt_range: tuple[float, float] = (0.7, 2.0), gap_s: float = 0.5):
        self.noise0 = np.array(_noise_pair(noise_px))
        self.noise = self.noise0.copy()
        self.noise_adapt_s = max(float(noise_adapt_s), 0.0)
        self.noise_adapt_range = noise_adapt_range
        self.trend_window = max(0, int(trend_window))
        self.trend_min = max(3, int(trend_min))
        self.trend_chi2 = float(trend_chi2)
        self.window_s = max(float(window_s), 0.0)
        self.shift_chi2 = float(shift_chi2)
        self.jump_sigma = float(jump_sigma)
        self.confirm_frames = max(1, int(confirm_frames))
        self.max_lookback = max(2, int(max_lookback), self.confirm_frames)
        self.consistency = float(consistency)
        self.gap_s = float(gap_s)
        self._var = self.noise0 ** 2          # online per-axis noise variance (if noise_adapt_s > 0)
        self.switches = 0                     # diagnostics: saccades detected since construction
        self.reset()

    def reset(self) -> None:
        """Forget the trajectory (new fixation next sample); the learned noise level is kept."""
        self._m: np.ndarray | None = None
        self._n = 0.0
        self._t: float | None = None
        self._dt = 1.0 / 15.0
        # samples since the last switch, each with the estimate as it was before that sample
        self._hist: deque[tuple[np.ndarray, np.ndarray, float]] = deque(maxlen=self.max_lookback)
        # last (t, z) samples (cleared by big saccades only), for the smooth-pursuit trend test
        self._since: deque[tuple[float, np.ndarray]] = deque(maxlen=max(self.trend_window, 1))
        self.pursuit = False       # diagnostics: the last sample was explained as smooth pursuit

    @property
    def n_cap(self) -> float:
        """Most samples the fixation mean remembers (window_s at the current frame rate)."""
        return max(1.0, self.window_s / self._dt)

    def _seed(self, z: np.ndarray, n: float) -> None:
        self._m, self._n = z.astype(float), float(n)
        self._hist.clear()

    def _big_jump(self) -> tuple[np.ndarray, int] | None:
        """(new mean, k) if the last `confirm_frames` samples are all far away and agree, else None."""
        hist, k = self._hist, self.confirm_frames
        if len(hist) < k:
            return None
        _, m0, _ = hist[-k]
        recent = np.array([h[0] for h in list(hist)[-k:]])
        d = np.linalg.norm((recent - m0) / self.noise, axis=1)
        spread = np.linalg.norm((recent - recent.mean(axis=0)) / self.noise, axis=1)
        if np.all(d > self.jump_sigma) and np.all(spread < self.jump_sigma):
            return recent.mean(axis=0), k
        return None

    def _shift(self) -> tuple[np.ndarray, int] | None:
        """(new mean, k) if a moderate shift is significant (GLR over change points k >= 2), else None."""
        hist = self._hist
        zs = np.array([h[0] for h in hist])
        best = None
        for k in range(2, len(hist) + 1):
            _, m0, n0 = hist[-k]
            recent = zs[-k:]
            mean = recent.mean(axis=0)
            dv = (mean - m0) / self.noise
            stat = float(dv @ dv) / (1.0 / k + 1.0 / max(n0, 1.0))
            if stat <= self.shift_chi2 or (best is not None and stat <= best[0]):
                continue
            proj = ((recent - m0) / self.noise) @ dv / float(dv @ dv)      # 1.0 == exactly at the new mean
            if np.all(proj >= self.consistency):
                best = (stat, mean, k)
        return (best[1], best[2]) if best else None

    def _trend(self) -> tuple[np.ndarray, float] | None:
        """(line-fit position now, its variance in units of σ²) if the recent samples move steadily
        (smooth pursuit / drift): the slope is significant AND a straight line explains them better
        than a single step (which would be a saccade). Else None."""
        if self.trend_window < self.trend_min or len(self._since) < self.trend_min:
            return None
        ts = np.array([s[0] for s in self._since])
        zs = np.array([s[1] for s in self._since]) / self.noise          # in σ units
        tc = ts - ts.mean()
        sxx = float(tc @ tc)
        if sxx <= 0:
            return None
        zm = zs.mean(axis=0)
        slope = tc @ (zs - zm) / sxx
        if float(slope @ slope) * sxx <= self.trend_chi2:
            return None
        sse_line = float(np.sum((zs - zm - np.outer(tc, slope)) ** 2))
        n = len(zs)
        for c in range(2, n - 1):                                         # best single step
            a, b = zs[:c], zs[c:]
            if float(np.sum((a - a.mean(axis=0)) ** 2) + np.sum((b - b.mean(axis=0)) ** 2)) <= sse_line:
                return None
        return (zm + slope * tc[-1]) * self.noise, 1.0 / n + tc[-1] ** 2 / sxx

    def filter(self, x: float, y: float, t: float) -> tuple[float, float]:
        z = np.array([x, y], float)
        if self._m is None or self._t is None:
            self._seed(z, 1)
            self._since.clear()
            self._since.append((t, z))
            self._t = t
            return float(x), float(y)
        dt = t - self._t
        if MIN_DT < dt < 0.5:
            self._dt += 0.1 * (dt - self._dt)
        elif dt >= self.gap_s:            # frames lost (blink, hiccup): trust the old mean less
            self._n = min(self._n, 2.0)
        self._t = max(t, self._t)
        self._hist.append((z, self._m.copy(), self._n))
        self._since.append((t, z))
        jump = self._big_jump()
        trend = None if jump is not None else self._trend()
        shift = None if (jump is not None or trend is not None) else self._shift()
        self.pursuit = trend is not None
        if jump is not None or shift is not None:
            mean, k = jump if jump is not None else shift
            self._seed(mean, k)
            if jump is not None:                 # the trend window must not straddle a big saccade
                post = list(self._since)[-k:]
                self._since.clear()
                self._since.extend(post)
            self.switches += 1
        elif trend is not None:
            # follow the line fit; n = the information the fit carries, so the mean restarts from it
            m, var = trend
            self._seed(m, max(1.0, 1.0 / var))
        else:
            innov = z - self._m
            if self.noise_adapt_s > 0:
                # slow, clipped estimate of the per-frame noise in fixations (noise differs by screen region,
                # lighting, distance); innovations carry σ²(1 + 1/n)
                a = min(1.0, self._dt / self.noise_adapt_s)
                e2 = np.minimum(innov ** 2 / (1.0 + 1.0 / max(self._n, 1.0)), 9.0 * self._var)
                lo, hi = self.noise_adapt_range
                self._var = np.clip(self._var + a * (e2 - self._var),
                                    (lo * self.noise0) ** 2, (hi * self.noise0) ** 2)
                self.noise = np.sqrt(self._var)
            self._n = min(self._n + 1.0, max(self.n_cap, 1.0))
            self._m = self._m + innov / self._n
        return float(self._m[0]), float(self._m[1])


class NullFilter:
    def filter(self, x: float, y: float, t: float) -> tuple[float, float]:
        return x, y

    def reset(self) -> None:
        pass


class OutlierRejector:
    """Drops 1-frame glitches; accepts a big jump once it persists (a real saccade)."""

    def __init__(self, max_jump_px: float = 300.0, confirm_frames: int = 2):
        self.max_jump_px = max_jump_px
        self.confirm_frames = max(1, confirm_frames)
        self.reset()

    def reset(self) -> None:
        self._last: tuple[float, float] | None = None
        self._pending: list[tuple[float, float]] = []

    def accept(self, x: float, y: float) -> tuple[bool, bool]:
        """Returns (use_point, reset_filter)."""
        p = (float(x), float(y))
        if self._last is None:
            self._last = p
            return True, False
        if math.dist(p, self._last) <= self.max_jump_px:
            self._last, self._pending = p, []
            return True, False
        if self._pending and math.dist(p, self._pending[-1]) > self.max_jump_px:
            self._pending = []
        self._pending.append(p)
        if len(self._pending) >= self.confirm_frames:
            self._last, self._pending = p, []
            return True, True
        return False, False


SMOOTHING_KINDS = ("fixation", "one_euro", "kalman", "none")


def fixation_params(strength: float) -> dict:
    """Settings slider (0..1) -> FixationFilter parameters: more strength = longer memory (less jitter,
    slower to follow small shifts / pursuit) and a slightly stricter saccade test."""
    s = min(max(float(strength), 0.0), 1.0)
    return {"window_s": 0.15 + 0.5 * s, "shift_chi2": 12.0 + 4.0 * s}


def make_filter(kind: str, strength: float = 0.5,
                noise_px: float | tuple[float, float] | None = None) -> PointFilter:
    """Factory used by the app; `strength` (0..1) is the Settings slider, `noise_px` the per-axis
    fixation noise SD measured at calibration (GazeProfile.noise_px; None -> 40 px)."""
    s = min(max(float(strength), 0.0), 1.0)
    if kind == "fixation":
        return FixationFilter(noise_px=noise_px, **fixation_params(s))
    if kind == "one_euro":
        return OneEuroPointFilter(min_cutoff=3.0 * 10 ** (-s), beta=0.007)
    if kind == "kalman":
        sx, sy = _noise_pair(noise_px)
        scale = 0.5 + s                      # 0.5..1.5 × the measured noise variance
        return KalmanPointFilter(process_noise=3000.0 * 10 ** (-s),
                                 measurement_noise=(scale * sx * sx, scale * sy * sy))
    if kind == "none":
        return NullFilter()
    raise ValueError(f"Unknown smoothing kind {kind!r}; expected one of {', '.join(SMOOTHING_KINDS)}")
