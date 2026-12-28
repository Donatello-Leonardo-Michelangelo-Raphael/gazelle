"""Eye-mouse mode: latch the cursor onto objects you dwell on, click with winks and double blinks.

Qt-free core. The app calls ``on_sample(sample)`` on the main thread for every gaze sample (~30 fps)
while it is in the "eye_mouse" state. Every collaborator is injected, so the controller is testable
without UI Automation, SendInput or MediaPipe:

* ``finder``             ``find_async(x, y, radius, callback)`` → callback(Target | None), any thread
                         (control/targets.py ``TargetFinder``); optional ``close()``
* ``input``              ``move_cursor(x, y)``, ``click(button)``, ``double_click()`` (control/os_input.py)
* ``recogniser_factory`` ``() -> recogniser`` with ``update(eyes, t) -> Gesture | None`` and ``busy``
                         (control/gestures.py ``GestureRecognizer``)
* ``dwell_factory``      ``(radius_px, dwell_s) -> detector`` with ``update(x, y, t) -> (progress, point|None)``
                         and ``reset()`` (control/dwell.py ``DwellDetector``)
* ``clock``              monotonic seconds, same clock as pynput event times (``time.monotonic``)

Rules (all from the plan):
* Dwell runs on the filtered gaze, ON_SCREEN only; it is frozen (not reset) while the recogniser is
  busy, during a blink and while the eyes are closed. A dwell → async target search within R; the
  result, if still relevant, moves the cursor to the target centre and latches it.
* Gestures read the raw per-eye signals on every sample (EYES_CLOSED included). A gesture clicks only
  when latched AND the gaze from just before the closure began is within R of the latched rect.
* Unlatch: the gaze stays more than ``unlatch_mult``·R outside the latched rect for ``unlatch_s`` of
  clean samples in a row. Blinks / closures / no-face neither count nor reset. The cursor stays put.
* Real (non-injected) mouse movement clears the latch and pauses latching for 2 s.
"""
from __future__ import annotations

import logging
import math
import time
from collections import deque
from typing import Any, Callable

log = logging.getLogger("eyetracker.eye_mouse")

GESTURE_BUTTONS = {"LEFT_CLICK": "left", "RIGHT_CLICK": "right", "DOUBLE_CLICK": "double"}


def rect_ltrb(target) -> tuple[float, float, float, float]:
    """The target's rectangle as (left, top, right, bottom) in logical px."""
    left, top, right, bottom = (float(v) for v in target.rect)
    return left, top, right, bottom


def distance_to_rect(x: float, y: float, rect: tuple[float, float, float, float]) -> float:
    """0 inside the rectangle, else the distance to its nearest edge."""
    left, top, right, bottom = rect
    dx = max(left - x, 0.0, x - right)
    dy = max(top - y, 0.0, y - bottom)
    return math.hypot(dx, dy)


def _state_name(sample) -> str:
    st = getattr(sample, "state", None)
    return getattr(st, "name", str(st))


def _default_dwell_factory(radius_px: float, dwell_s: float):
    from eyetracker.control.dwell import DwellDetector
    return DwellDetector(radius_px, dwell_s)


class EyeMouseController:
    MOUSE_PAUSE_S = 2.0          # real mouse movement pauses latching this long
    SYNTHETIC_MOVE_S = 0.3       # our own cursor moves / clicks echo back as "mouse" events for this long
    SYNTHETIC_CLICK_S = 0.6
    PRE_CLOSE_SKIP_S = 0.07      # the frames right before a closure: the lid is already dropping
    PRE_CLOSE_MAX_AGE_S = 1.5    # an older "before the closure" gaze is not trusted
    MAX_DT_S = 0.1               # one sample never adds more than this to the unlatch timer
    HISTORY_S = 1.0
    QUIET_FRAC = 0.5            # a search that changed nothing silences dwell within 0.5 R of its spot

    def __init__(self, *, finder, input, recogniser_factory: Callable[[], Any], radius_px: float,
                 dwell_s: float = 0.5, unlatch_s: float = 1.0, unlatch_mult: float = 2.0,
                 double_gap_s: float = 0.3, dwell_factory: Callable[[float, float], Any] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.finder = finder
        self.input = input
        self.recogniser_factory = recogniser_factory
        self.dwell_factory = dwell_factory or _default_dwell_factory
        self.clock = clock
        self.radius_px = float(radius_px)
        self.dwell_s = float(dwell_s)
        self.unlatch_s = float(unlatch_s)
        self.unlatch_mult = float(unlatch_mult)
        self.double_gap_s = float(double_gap_s)
        self.recogniser = recogniser_factory()
        self.dwell = self.dwell_factory(self.radius_px, self.dwell_s)
        self.closed = False
        self._dwell_frozen = False
        # public state for the overlay
        self.dwell_progress = 0.0
        self.dwell_point: tuple[float, float] | None = None
        self.latched = None                     # Target or None
        self.synthetic_until = -math.inf        # clock time until which mouse events are probably ours
        self.paused_until = -math.inf
        self.n_clicks = 0
        self.n_ignored = 0
        self._inbox: deque = deque()            # (seq, query point, target) from the finder thread
        self._seq = 0
        self._pending: tuple[int, tuple[float, float]] | None = None
        self._quiet_at: tuple[float, float] | None = None
        self._history: deque = deque()          # clean (t, x, y) gaze samples
        self._gaze: tuple[float, float] | None = None   # latest clean gaze
        self._was_busy = False
        self._closure_gaze: tuple[float, float, float] | None = None
        self._closure_end_t: float | None = None
        self._open_states: deque = deque(maxlen=10)    # (t, gaze state) of the last samples with eyes open
        self._away_s = 0.0
        self._last_clean_t: float | None = None

    # ------------------------------------------------------------------ public API
    @property
    def latched_rect(self) -> tuple[float, float, float, float] | None:
        return rect_ltrb(self.latched) if self.latched is not None else None

    @property
    def paused(self) -> bool:
        return self.clock() < self.paused_until

    def synthetic_recent(self, t: float | None = None) -> bool:
        """True right after this controller moved the cursor or clicked (pynput/monotonic clock)."""
        return (self.clock() if t is None else t) <= self.synthetic_until

    def on_sample(self, sample) -> None:
        if self.closed:
            return
        self._drain_inbox()
        t = float(sample.t)
        state = _state_name(sample)
        gesture = self.recogniser.update(getattr(sample, "eyes", None), t)
        busy = bool(getattr(self.recogniser, "busy", False))
        blink = bool(getattr(sample, "blink", False))
        on_screen = state == "ON_SCREEN" and sample.x is not None and sample.y is not None
        clean = on_screen and not busy and not blink
        closing = busy or blink or state == "EYES_CLOSED"     # an eye is shut / shutting: gaze unreliable

        if closing and not self._was_busy:
            self._on_closure_start(t)
        if not closing and self._was_busy:
            self._closure_end_t = t
        self._was_busy = closing
        if not closing:
            self._open_states.append((t, state))

        if clean:
            gx, gy = float(sample.x), float(sample.y)
            self._gaze = (gx, gy)
            self._history.append((t, gx, gy))
            while self._history and t - self._history[0][0] > self.HISTORY_S:
                self._history.popleft()

        self._update_unlatch(t, state, clean, closing)
        self._update_dwell(t, state, clean, closing)
        if gesture is not None:
            self._on_gesture(gesture, t)

    def on_real_mouse_moved(self, *_args) -> None:
        """A real (non-injected) mouse movement: drop the latch and pause latching for 2 s."""
        if self.closed:
            return
        now = self.clock()
        if now <= self.synthetic_until:
            return                               # most likely the echo of our own move / click
        if self.latched is not None:
            log.info("Eye mouse: unlatched '%s' (real mouse moved); latching paused %.0f s",
                     self.latched.name, self.MOUSE_PAUSE_S)
        elif now >= self.paused_until:
            log.info("Eye mouse: real mouse moved; latching paused %.0f s", self.MOUSE_PAUSE_S)
        self.latched = None
        self.paused_until = now + self.MOUSE_PAUSE_S
        self._cancel_search()
        self._reset_dwell()

    def poll(self) -> None:
        """Apply finder results that arrived since the last sample (on_sample does this too)."""
        self._drain_inbox()

    def unlatch(self, reason: str = "") -> None:
        if self.latched is not None:
            log.info("Eye mouse: unlatched '%s'%s", self.latched.name, f" ({reason})" if reason else "")
        self.latched = None
        self._away_s = 0.0
        self._last_clean_t = None

    def close(self) -> None:
        """Leave eye-mouse mode: forget the latch, ignore late finder results, close the finder."""
        if self.closed:
            return
        self.closed = True
        self.latched = None
        self._cancel_search()
        self.dwell_progress, self.dwell_point = 0.0, None
        close = getattr(self.finder, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # noqa: BLE001 - closing must never break leaving the mode
                log.warning("Eye mouse: finder close failed: %s", exc)

    # ------------------------------------------------------------------ dwell → latch
    def _reset_dwell(self) -> None:
        self._freeze_dwell(False)
        self.dwell.reset()
        self.dwell_progress, self.dwell_point = 0.0, None

    def _freeze_dwell(self, frozen: bool) -> None:
        """Pause the dwell clock during closures (DwellDetector.freeze: the gap is never dwell time)."""
        if frozen == self._dwell_frozen:
            return
        self._dwell_frozen = frozen
        fn = getattr(self.dwell, "freeze" if frozen else "unfreeze", None)
        if callable(fn):
            fn()

    def _cancel_search(self) -> None:
        self._seq += 1
        self._pending = None
        self._inbox.clear()

    def _near_latched(self, x: float, y: float, mult: float = 1.0) -> bool:
        rect = self.latched_rect
        return rect is not None and distance_to_rect(x, y, rect) <= mult * self.radius_px

    def _update_dwell(self, t: float, state: str, clean: bool, closing: bool) -> None:
        if self.paused:
            if self.dwell_progress or self.dwell_point is not None:
                self._reset_dwell()
            return
        if not clean:
            if closing or state == "EYES_CLOSED":
                self._freeze_dwell(True)                     # frozen: neither advance nor reset
                return
            self._reset_dwell()                              # off screen / no face
            return
        self._freeze_dwell(False)
        x, y = self._gaze
        progress, point = self.dwell.update(x, y, t)
        center = getattr(self.dwell, "anchor", None) or getattr(self.dwell, "center", None) or (x, y)
        # Quiet (no ring, no search): on the latched object itself, or still near a spot whose search
        # changed nothing (empty space / the same object). A neighbour just outside the latched rect
        # can still be dwelt on, so adjacent icons re-latch.
        in_quiet_spot = (self._quiet_at is not None and math.hypot(x - self._quiet_at[0], y - self._quiet_at[1])
                         <= self.QUIET_FRAC * self.radius_px)
        if self._quiet_at is not None and not in_quiet_spot:
            self._quiet_at = None                            # moved away from that spot
        quiet = in_quiet_spot or self._near_latched(x, y, mult=0.0)
        self.dwell_progress = 0.0 if quiet else float(progress)
        self.dwell_point = None if quiet else (float(center[0]), float(center[1]))
        if point is None:
            return
        # (DwellDetector fires once, then re-arms only when the gaze moves more than R away.)
        if quiet or self._pending is not None:
            return
        px, py = float(point[0]), float(point[1])
        self._seq += 1
        seq = self._seq
        self._pending = (seq, (px, py))
        log.debug("Eye mouse: dwell at (%.0f, %.0f), searching R=%.0f px", px, py, self.radius_px)

        def _done(target, _seq=seq, _pt=(px, py)) -> None:   # may run on the finder's thread
            self._inbox.append((_seq, _pt, target))

        try:
            self.finder.find_async(px, py, self.radius_px, _done)
        except Exception as exc:  # noqa: BLE001 - a broken finder must not stop gestures
            self._pending = None
            log.warning("Eye mouse: target search failed: %s", exc)

    def _drain_inbox(self) -> None:
        while self._inbox:
            try:
                seq, point, target = self._inbox.popleft()
            except IndexError:
                break
            self._apply_result(seq, point, target)

    def _apply_result(self, seq: int, point: tuple[float, float], target) -> None:
        if self.closed or self._pending is None or seq != self._pending[0]:
            log.debug("Eye mouse: stale target result ignored")
            return
        self._pending = None
        if self.paused:
            return
        if target is None:
            self._quiet_at = point
            log.info("Eye mouse: dwell at (%.0f, %.0f): nothing clickable within %.0f px",
                     point[0], point[1], self.radius_px)
            return
        rect = rect_ltrb(target)
        gaze = self._gaze or point
        if distance_to_rect(gaze[0], gaze[1], rect) > self.unlatch_mult * self.radius_px:
            log.info("Eye mouse: found '%s' but the gaze has moved on; not latched", target.name)
            return
        if self.latched is not None and tuple(self.latched.rect) == tuple(target.rect):
            self._quiet_at = point                           # already latched there: nothing to do
            return
        cx, cy = target.center
        self._move(cx, cy)
        self.latched = target
        self._away_s, self._last_clean_t = 0.0, None
        self._quiet_at = None
        self.dwell_progress, self.dwell_point = 0.0, None
        log.info("Eye mouse: latched '%s' (%s) at (%d, %d), rect %s, R=%.0f px",
                 target.name, target.control_type, cx, cy, tuple(target.rect), self.radius_px)

    def _move(self, x: float, y: float) -> None:
        self.synthetic_until = max(self.synthetic_until, self.clock() + self.SYNTHETIC_MOVE_S)
        self.input.move_cursor(x, y)

    # ------------------------------------------------------------------ unlatch
    def _update_unlatch(self, t: float, state: str, clean: bool, closing: bool) -> None:
        if self.latched is None:
            return
        off_screen = state == "OFF_SCREEN" and not closing
        if not (clean or off_screen):
            self._last_clean_t = None                        # blink / closure / no face: pause the timer
            return
        dt = 0.0 if self._last_clean_t is None else min(max(t - self._last_clean_t, 0.0), self.MAX_DT_S)
        self._last_clean_t = t
        if clean and not self._near_latched(*self._gaze, mult=self.unlatch_mult):
            self._away_s += dt
        elif off_screen:
            self._away_s += dt
        else:
            self._away_s = 0.0
            return
        if self._away_s >= self.unlatch_s - 1e-6:
            self.unlatch(f"gaze more than {self.unlatch_mult:g}R away for {self.unlatch_s:g} s")

    # ------------------------------------------------------------------ gestures → clicks
    def _on_closure_start(self, t: float) -> None:
        """Remember where you looked just before this closure (the gaze is unreliable while shut). The
        second blink of a double blink keeps the gaze from before the first one."""
        if (self._closure_gaze is not None and self._closure_end_t is not None
                and t - self._closure_end_t <= self.double_gap_s + 0.1):
            return
        before = None                       # gaze state just before the closure (skipping the lid-drop frames)
        for st_t, st in reversed(self._open_states):
            before = st
            if t - st_t >= self.PRE_CLOSE_SKIP_S:
                break
        if before is not None and before != "ON_SCREEN":
            # Looking away (head turned to a wall: MediaPipe's per-eye signals get lopsided and fake
            # winks) or no face: never a click.
            self._closure_gaze = None
            return
        pick = None
        for ht, hx, hy in reversed(self._history):
            if t - ht >= self.PRE_CLOSE_SKIP_S:
                pick = (ht, hx, hy)
                break
        if pick is None and self._history:
            pick = self._history[-1]
        if pick is not None and t - pick[0] > self.PRE_CLOSE_MAX_AGE_S:
            pick = None
        self._closure_gaze = pick

    def _on_gesture(self, gesture, t: float) -> None:
        name = getattr(gesture, "name", str(gesture))
        button = GESTURE_BUTTONS.get(name)
        if button is None:
            return
        reason = self._guard()
        self._closure_gaze = None
        if reason:
            self.n_ignored += 1
            log.info("Eye mouse: gesture %s ignored (%s)", name, reason)
            return
        target = self.latched
        cx, cy = target.center
        self._move(cx, cy)                                   # the click lands on the latched object
        self.synthetic_until = max(self.synthetic_until, self.clock() + self.SYNTHETIC_CLICK_S)
        if button == "double":
            self.input.double_click()
        else:
            self.input.click(button)
        self.synthetic_until = max(self.synthetic_until, self.clock() + self.SYNTHETIC_CLICK_S)
        self.n_clicks += 1
        log.info("Eye mouse: %s on '%s' (%s) at (%d, %d)", "double click" if button == "double"
                 else f"{button} click", target.name, target.control_type, cx, cy)

    def _guard(self) -> str:
        """'' when the gesture may click, else why not."""
        if self.latched is None:
            return "not latched"
        if self._closure_gaze is None:
            return "no gaze before the closure"
        _, x, y = self._closure_gaze
        d = distance_to_rect(x, y, self.latched_rect)
        if d > self.radius_px:
            return f"gaze before the closure {d:.0f} px from '{self.latched.name}', R={self.radius_px:.0f}"
        return ""


__all__ = ["EyeMouseController", "distance_to_rect", "rect_ltrb", "GESTURE_BUTTONS"]
