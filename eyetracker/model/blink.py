"""Blink guard: keep the circle still through natural blinks.

Around a blink the gaze prediction is thrown 10-40° off (the eyelid covers the pupil, L2CS reads it as looking down) from
~1-2 frames before the eyes visibly close until ~3-4 frames after they reopen. The old freeze only acted
below the profile's absolute EAR threshold (0.6 × open median); the measured openness often doesn't dip
that low in a blink, so most blink frames reached the circle, pulled the
smoothing filter, and could even flip the on/off-screen gate (a blink "looked" far below the screen).

Here, relative to a rolling median of eye openness (3 s, adapts to glasses, posture and light):
* blink starts when openness < CLOSING_REL × median (0.75; looking at the bottom row of the screen lowers
  the lids much less than that),
* the circle goes back to where it was ROLLBACK_FRAMES frames earlier (the frames just before the lids
  visibly drop are already off) and stays there,
* it moves again once openness has been ≥ REOPEN_REL × median for REOPEN_FRAMES frames in a row,
* a "blink" longer than MAX_HOLD_S isn't one (squinting, eyes closed): the hold is released and the
  normal eyes-closed / gaze logic takes over.
"""
from __future__ import annotations

from collections import deque

import numpy as np

CLOSING_REL = 0.75
REOPEN_REL = 0.85
REOPEN_FRAMES = 4
ROLLBACK_FRAMES = 4
MAX_HOLD_S = 0.6
MEDIAN_WINDOW = 90       # frames (~3 s at 30 fps)
MIN_HISTORY = 15         # frames before the guard is active


class BlinkGuard:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._ear: deque[float] = deque(maxlen=MEDIAN_WINDOW)
        self.blinking = False
        self._since: float | None = None
        self._open_run = 0
        self._expired = False        # held too long: not a blink; wait for the eyes to open before re-arming
        self.blinks = 0              # blinks seen (diagnostics)

    def median(self) -> float | None:
        return float(np.median(self._ear)) if len(self._ear) >= MIN_HISTORY else None

    def update(self, eye_openness: float | None, t: float) -> tuple[bool, bool]:
        """One frame. Returns (blinking, just_started). No face (None): ends any blink."""
        if eye_openness is None or not np.isfinite(eye_openness):
            self.blinking, self._since, self._open_run = False, None, 0
            return False, False
        med = self.median()
        self._ear.append(float(eye_openness))
        if med is None or med <= 0:
            return False, False
        rel = eye_openness / med
        if not self.blinking:
            if self._expired:
                self._expired = rel < REOPEN_REL
                return False, False
            if rel < CLOSING_REL:
                self.blinking, self._since, self._open_run = True, t, 0
                self.blinks += 1
                return True, True
            return False, False
        if t - (self._since or t) > MAX_HOLD_S:              # too long for a blink
            self.blinking, self._since, self._expired = False, None, rel < REOPEN_REL
            return False, False
        self._open_run = self._open_run + 1 if rel >= REOPEN_REL else 0
        if self._open_run >= REOPEN_FRAMES:
            self.blinking, self._since = False, None
            return False, False
        return True, False
