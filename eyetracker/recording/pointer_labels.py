"""Weak gaze labels from the mouse pointer: clicks, the end of pointing movements, slow motions/drags.

While the mouse is in use, the pointer is a proxy for gaze (eye–hand coordination):
* the eyes reach a pointing target BEFORE the cursor (gaze leads by ~100–300 ms), so during the
  fast middle of a movement the gaze is at the target, not at the cursor → never labelled;
* at the end of a movement (deceleration → stop/dwell) and at clicks, gaze ≈ cursor →
  `move_end` labels (final cursor position) and `click` labels;
* during slow continuous motion (drag, text selection, drawing, tracing) the gaze follows the
  cursor closely → `drag` (button held) / `slow` labels, one per 150 ms window;
* an idle pointer (beyond the first 200 ms of dwell) or recent typing says nothing about gaze → no labels.

Inputs (all on the same time.monotonic() clock, positions in logical screen px):
gaze samples via add() (inherited from ClickCollector), pointer moves via on_move(), left-button
state via on_button(), and key ACTIVITY via on_key() (a timestamp only: key identities are never seen).
Weak labels come out of poll(now), which only evaluates windows once their data is complete.

Only CLICK labels feed the GazeCorrector for now; the other kinds are logged for offline evaluation
(python -m eyetracker.tools.click_report).
"""
from __future__ import annotations

import bisect
import math
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from eyetracker.recording.click_log import ClickCollector

# ----------------------------------------------------------------------------- label kinds & weights
KIND_CLICK, KIND_MOVE_END, KIND_DRAG, KIND_SLOW = "click", "move_end", "drag", "slow"
WEIGHTS = {
    KIND_CLICK: 1.0,       # you look at what you click (300–50 ms before the press)
    KIND_MOVE_END: 0.6,    # end of a pointing movement: gaze ≈ final cursor position
    KIND_DRAG: 0.4,        # slow motion with the button held (drag / text selection): gaze follows the cursor
    KIND_SLOW: 0.3,        # slow steady motion without a button: usually followed by the eyes, less reliably
}

# ----------------------------------------------------------------------------- pointer kinematics
SPEED_WINDOW_S = 0.05             # pointer speed = displacement over the last ~50 ms of move events
STOP_GAP_S = 0.10                 # no move event for 100 ms → the pointer has stopped
MOVE_START_SPEED_PX_S = 100.0     # a movement starts once the pointer goes faster than this
POINTING_PEAK_SPEED_PX_S = 800.0  # a POINTING movement peaks at ≥ 800 px/s …
POINTING_MIN_AMPLITUDE_PX = 100.0  # … and travels ≥ 100 px from its start to its stop

# ----------------------------------------------------------------------------- movement-end labels
MOVE_END_PRE_S = 0.25             # gaze from the last 250 ms of the movement …
MOVE_END_DWELL_S = 0.20           # … through the first 200 ms of the dwell (later dwell = idle, unlabelled)
MIN_DWELL_S = 0.10                # the pointer must rest ≥ 100 ms …
DWELL_RADIUS_PX = 12.0            # … within 12 px of where it stopped

# ----------------------------------------------------------------------------- slow-motion labels
SLOW_WINDOW_S = 0.15              # one label per 150 ms window of continuous slow motion
SLOW_STEP_S = 0.05                # search step while windows don't qualify
SLOW_MIN_SPEED_PX_S = 30.0        # path length / window ≥ 30 px/s (it really moves) …
SLOW_MAX_SPEED_PX_S = 400.0       # … and the speed never exceeds 400 px/s (no ballistic motion) …
SLOW_CALM_BEFORE_S = 0.30         # … also not in the 300 ms before (a ballistic tail belongs to move_end)
SLOW_CURSOR_OFFSET_S = 0.05       # gaze sample at t ↔ cursor at t + 50 ms (gaze leads ~100 ms, camera lags ~50 ms)

# ----------------------------------------------------------------------------- exclusions & housekeeping
KEY_QUIET_S = 0.75                # any key activity within 750 ms → typing, no weak labels
SETTLE_S = 0.05                   # evaluate a window only once events up to 50 ms past its end could have arrived
KEEP_S = 2.0                      # history kept for samples, moves, keys and clicks


@dataclass
class PointerLabel:
    t: float                              # click time / stop time / window start
    target: tuple[float, float]           # where the gaze is assumed to be (logical px)
    features: np.ndarray                  # median feature vector over the label window
    pred: tuple[float, float]             # median UNCORRECTED prediction (raw0) over the window
    n: int                                # gaze samples used
    kind: str                             # click | move_end | drag | slow
    weight: float                         # label reliability (WEIGHTS)
    accepted: bool = True                 # passed the corrector's blind-click gate (weak kinds only)

    @property
    def click(self) -> tuple[float, float]:   # ClickSample compatibility
        return self.target


@dataclass
class _Movement:
    start_xy: tuple[float, float]
    peak: float


class PointerLabeler(ClickCollector):
    """ClickCollector plus pointer-based weak labels (see the module docstring for the rules).

    gate(pred, target) -> bool screens weak labels (pass GazeCorrector.would_accept);
    bounds = (x, y, w, h) of the tracked screen: labels outside it are dropped."""

    def __init__(self, keep_s: float = KEEP_S,
                 gate: Callable[[tuple[float, float], tuple[float, float]], bool] | None = None,
                 bounds: tuple[float, float, float, float] | None = None):
        super().__init__(keep_s=keep_s)
        self.gate = gate
        self.bounds = bounds
        self._moves: deque = deque()          # (t, x, y, speed), in time order
        self._mt: deque = deque()             # the same times, for bisect
        self._keys: deque = deque()           # key-activity times (no identities)
        self._clicks: deque = deque()         # click times
        self._presses: deque = deque()        # [down_t, up_t | None] left-button intervals
        self._mv: _Movement | None = None
        self._pending: list[tuple[float, tuple[float, float]]] = []     # movement ends awaiting their dwell
        self._slow_t: float | None = None     # slow windows evaluated up to here
        self._now = -math.inf

    # ------------------------------------------------------------------ inputs
    def on_move(self, t: float, x: float, y: float) -> None:
        self._see(t)
        last = self._moves[-1] if self._moves else None
        if last is not None:
            t = max(t, last[0])                # keep the history sorted even if events arrive out of order
        if last is not None and self._mv is not None and t - last[0] >= STOP_GAP_S:
            self._end_movement(last[0], (last[1], last[2]))
        v = self._speed(t, x, y)
        if self._mv is None:
            if v >= MOVE_START_SPEED_PX_S:
                start = (last[1], last[2]) if last is not None else (x, y)
                self._mv = _Movement(start, v)
        else:
            self._mv.peak = max(self._mv.peak, v)
        self._moves.append((t, float(x), float(y), v))
        self._mt.append(t)
        self._prune()

    def on_button(self, t: float, pressed: bool) -> None:
        self._see(t)
        if pressed:
            self._presses.append([t, None])
        elif self._presses and self._presses[-1][1] is None:
            self._presses[-1][1] = t

    def on_key(self, t: float) -> None:
        """Key activity (typing). Only the time is kept, never which key."""
        self._see(t)
        self._keys.append(t)

    def label_click(self, t: float, click: tuple[float, float]) -> PointerLabel | None:
        """A left click: label = gaze 300–50 ms before it (all usable samples, blinks dropped)."""
        self._see(t)
        self._clicks.append(t)
        s = self.label(t, click)
        if s is None:
            return None
        return PointerLabel(s.t, s.click, s.features, s.pred, s.n, KIND_CLICK, WEIGHTS[KIND_CLICK])

    # ------------------------------------------------------------------ weak labels
    def poll(self, now: float) -> list[PointerLabel]:
        """Weak labels whose windows are complete by `now` (call after every gaze sample)."""
        self._see(now)
        now = self._now
        self._prune()
        out: list[PointerLabel] = []
        last = self._moves[-1] if self._moves else None
        if self._mv is not None and last is not None and now - last[0] >= STOP_GAP_S + SETTLE_S:
            self._end_movement(last[0], (last[1], last[2]))
        still = []
        for t_stop, xy in self._pending:
            if now < t_stop + MOVE_END_DWELL_S + SETTLE_S:
                still.append((t_stop, xy))
                continue
            lab = self._move_end_label(t_stop, xy)
            if lab is not None:
                out.append(lab)
        self._pending = still
        out.extend(self._slow_labels(now))
        return out

    def clear(self) -> None:
        super().clear()
        for d in (self._moves, self._mt, self._keys, self._clicks, self._presses):
            d.clear()
        self._mv, self._pending, self._slow_t = None, [], None

    # ------------------------------------------------------------------ internals
    def _see(self, t: float) -> None:
        self._now = max(self._now, t)

    def _prune(self) -> None:
        horizon = self._now - self.keep_s
        while len(self._moves) > 1 and self._moves[0][0] < horizon:     # keep the latest position
            self._moves.popleft()
            self._mt.popleft()
        for d in (self._keys, self._clicks):
            while d and d[0] < horizon:
                d.popleft()
        while self._presses and self._presses[0][1] is not None and self._presses[0][1] < horizon:
            self._presses.popleft()

    def _speed(self, t: float, x: float, y: float) -> float:
        ref = None
        for m in reversed(self._moves):
            ref = m
            if m[0] <= t - SPEED_WINDOW_S:
                break
        if ref is None:
            return 0.0
        return math.hypot(x - ref[1], y - ref[2]) / max(t - ref[0], SPEED_WINDOW_S)

    def _end_movement(self, t_stop: float, xy: tuple[float, float]) -> None:
        mv, self._mv = self._mv, None
        if mv is not None and mv.peak >= POINTING_PEAK_SPEED_PX_S \
                and math.dist(mv.start_xy, xy) >= POINTING_MIN_AMPLITUDE_PX:
            self._pending.append((t_stop, xy))

    def _typing(self, t0: float, t1: float) -> bool:
        return any(t0 - KEY_QUIET_S <= k <= t1 for k in self._keys)

    def _button_held(self, t0: float, t1: float) -> bool:
        return any(d <= t0 and (u is None or u >= t1) for d, u in self._presses)

    def _in_bounds(self, xy: tuple[float, float]) -> bool:
        if self.bounds is None:
            return True
        x, y, w, h = self.bounds
        return x <= xy[0] < x + w and y <= xy[1] < y + h

    def _finish(self, t: float, target, w, kind: str) -> PointerLabel | None:
        if w is None or not self._in_bounds(target):
            return None
        feats, pred, n = w
        if pred[0] != pred[0]:                 # no prediction (NaN): can't gate or evaluate
            return None
        accepted = True if self.gate is None else bool(self.gate(pred, target))
        return PointerLabel(t, (float(target[0]), float(target[1])), feats, pred, n, kind, WEIGHTS[kind], accepted)

    def _move_end_label(self, t_stop: float, xy: tuple[float, float]) -> PointerLabel | None:
        dwell_end = t_stop + MOVE_END_DWELL_S
        for t, x, y, _ in self._between(t_stop, dwell_end):    # leaving the stop position ends the dwell early
            if t > t_stop and math.hypot(x - xy[0], y - xy[1]) > DWELL_RADIUS_PX:
                dwell_end = t
                break
        t0 = t_stop - MOVE_END_PRE_S
        if dwell_end - t_stop < MIN_DWELL_S or self._typing(t0, dwell_end):
            return None
        if any(t0 <= c <= dwell_end + SETTLE_S for c in self._clicks):
            return None                         # a click here is labelled as a (stronger) click already
        return self._finish(t_stop, xy, self.window(t0, dwell_end, require_on_screen=True), KIND_MOVE_END)

    def _between(self, a: float, b: float) -> list:
        i, j = bisect.bisect_left(self._mt, a), bisect.bisect_right(self._mt, b)
        return [self._moves[k] for k in range(i, j)]

    def _cursor_at(self, t: float) -> tuple[float, float] | None:
        """Pointer position at time t (it stays put between move events)."""
        j = bisect.bisect_right(self._mt, t) - 1
        return (self._moves[j][1], self._moves[j][2]) if j >= 0 else None

    def _slow_labels(self, now: float) -> list[PointerLabel]:
        limit = now - SETTLE_S - max(SLOW_CURSOR_OFFSET_S, 0.0)
        a = self._slow_t if self._slow_t is not None else limit - SLOW_WINDOW_S
        a = max(a, now - self.keep_s + SLOW_CALM_BEFORE_S)       # bounded work after a long pause
        out = []
        while a + SLOW_WINDOW_S <= limit:
            lab = self._slow_window(a, a + SLOW_WINDOW_S)
            if lab is not None:
                out.append(lab)
                a += SLOW_WINDOW_S
            else:
                a += SLOW_STEP_S
        self._slow_t = a
        return out

    def _slow_window(self, a: float, b: float) -> PointerLabel | None:
        inside = self._between(a, b)
        if len(inside) < 2:
            return None
        times = [a] + [m[0] for m in inside] + [b]
        if max(np.diff(times)) > STOP_GAP_S:                   # it paused: not continuous motion
            return None
        path = sum(math.hypot(q[1] - p[1], q[2] - p[2]) for p, q in zip(inside, inside[1:]))
        if path / (b - a) < SLOW_MIN_SPEED_PX_S:
            return None
        if any(m[3] > SLOW_MAX_SPEED_PX_S for m in self._between(a - SLOW_CALM_BEFORE_S, b)):
            return None
        if self._typing(a, b):
            return None
        w = self.window(a, b, require_on_screen=True)
        if w is None:
            return None
        targets = [self._cursor_at(r[0] + SLOW_CURSOR_OFFSET_S) for r in self._buf if a <= r[0] <= b]
        targets = [p for p in targets if p is not None]
        if not targets:
            return None
        target = tuple(np.median(np.array(targets), axis=0))
        kind = KIND_DRAG if self._button_held(a, b) else KIND_SLOW
        return self._finish(a, target, w, kind)
