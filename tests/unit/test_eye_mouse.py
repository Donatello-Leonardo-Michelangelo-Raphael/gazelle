"""TC-EYM-*: EyeMouseController (control/eye_mouse.py): dwell → latch, gestures → guarded clicks, unlatch.

Every collaborator is faked (finder, OS input, recogniser, dwell detector, clock): nothing here moves
the real cursor or clicks. Spec: the eye-mouse plan's Design rules.
"""
import logging
import math
from types import SimpleNamespace as NS

import pytest

from eyetracker.control.eye_mouse import EyeMouseController, distance_to_rect
from eyetracker.model.onscreen import GazeState

FPS = 30.0
R = 50.0


class FakeDwell:
    """Like control/dwell.DwellDetector: fires once when the gaze has stayed within radius of where it
    settled for dwell_s, then re-arms only after the gaze moves more than radius away."""

    def __init__(self, radius, dwell_s):
        self.radius, self.dwell_s = radius, dwell_s
        self.reset()

    def reset(self):
        self.anchor, self.t0, self.fired = None, None, False

    def update(self, x, y, t):
        if self.anchor is None or math.hypot(x - self.anchor[0], y - self.anchor[1]) > self.radius:
            self.anchor, self.t0, self.fired = (x, y), t, False
        if self.fired:
            return 0.0, None
        p = min(1.0, (t - self.t0) / self.dwell_s)
        if p >= 1.0 - 1e-9:
            self.fired = True
            return 1.0, self.anchor
        return p, None


def _real_dwell(radius, dwell_s):
    dwell = pytest.importorskip("eyetracker.control.dwell", reason="control/dwell.py not built yet")
    return dwell.DwellDetector(radius, dwell_s)


class FakeRecogniser:
    def __init__(self):
        self.busy = False
        self.next = None
        self.calls = 0

    def update(self, eyes, t):
        self.calls += 1
        g, self.next = self.next, None
        return g


class FakeFinder:
    def __init__(self, targets=()):
        self.targets = list(targets)
        self.calls = []                     # (x, y, radius, callback)
        self.auto = True
        self.closed = False

    def find_async(self, x, y, radius, callback):
        self.calls.append((x, y, radius, callback))
        if self.auto:
            callback(self.lookup(x, y, radius))

    def lookup(self, x, y, radius):
        best = None
        for tg in self.targets:
            d = distance_to_rect(x, y, tg.rect)
            if d <= radius and (best is None or d < best[0]):
                best = (d, tg)
        return best[1] if best else None

    def close(self):
        self.closed = True


class FakeInput:
    def __init__(self):
        self.calls = []

    def move_cursor(self, x, y):
        self.calls.append(("move", x, y))

    def click(self, button="left"):
        self.calls.append(("click", button))

    def double_click(self):
        self.calls.append(("double",))

    def clicks(self):
        return [c for c in self.calls if c[0] != "move"]


def target(name, rect):
    l, t, r, b = rect
    return NS(rect=rect, center=((l + r) // 2, (t + b) // 2), name=name, control_type="ListItem")


FOLDER = target("Folder", (400, 300, 480, 380))      # centre (440, 340)
OTHER = target("Other", (800, 300, 880, 380))        # centre (840, 340)


class Gesture:                                        # stands in for control.gestures.Gesture
    LEFT_CLICK = NS(name="LEFT_CLICK")
    RIGHT_CLICK = NS(name="RIGHT_CLICK")
    DOUBLE_CLICK = NS(name="DOUBLE_CLICK")


class Rig:
    def __init__(self, targets=(FOLDER, OTHER), dwell_factory=FakeDwell):
        self.now = [1000.0]
        self.finder = FakeFinder(targets)
        self.input = FakeInput()
        self.rec = FakeRecogniser()
        self.t = 1000.0
        self.c = EyeMouseController(finder=self.finder, input=self.input, recogniser_factory=lambda: self.rec,
                                    radius_px=R, dwell_s=0.5, unlatch_s=1.0, unlatch_mult=2.0,
                                    dwell_factory=dwell_factory, clock=lambda: self.now[0])

    def step(self, x=None, y=None, state=GazeState.ON_SCREEN, blink=False, busy=None, gesture=None):
        if busy is not None:
            self.rec.busy = busy
        self.rec.next = gesture
        self.t += 1 / FPS
        self.now[0] = self.t
        self.c.on_sample(NS(t=self.t, state=state, x=x, y=y, blink=blink, eyes=NS()))

    def gaze(self, x, y, seconds, **kw):
        for _ in range(round(seconds * FPS)):
            self.step(x, y, **kw)

    def latch_folder(self):
        self.gaze(440, 340, 0.6)
        assert self.c.latched is FOLDER

    def wink(self, gesture, closed_frames=6, eye_state=GazeState.ON_SCREEN, gaze=(440, 340)):
        for _ in range(closed_frames):                    # an eye shut: recogniser busy, gaze unreliable
            self.step(gaze[0] + 200, gaze[1] + 200, state=eye_state, busy=True)
        self.step(*gaze, busy=False, gesture=gesture)     # reopen → the recogniser reports the gesture


@pytest.fixture(params=["fake_dwell", "real_dwell"])
def rig(request):
    """Each test runs with the fake dwell detector and, once it exists, the real DwellDetector."""
    return Rig(dwell_factory=FakeDwell if request.param == "fake_dwell" else _real_dwell)


# ------------------------------------------------------------------ latching
def test_tc_eym_01_dwell_latches_and_moves_cursor(rig, caplog):
    """TC-EYM-01: 0.5 s of gaze near an object → search within R → cursor to its centre, latched."""
    caplog.set_level(logging.INFO, "eyetracker.eye_mouse")
    rig.gaze(430, 330, 0.3)
    assert rig.c.latched is None and 0.4 < rig.c.dwell_progress < 0.8 and rig.c.dwell_point is not None
    rig.gaze(430, 330, 0.3)
    assert rig.c.latched is FOLDER and rig.c.latched_rect == (400, 300, 480, 380)
    assert ("move", 440, 340) in rig.input.calls
    assert rig.finder.calls[0][2] == R
    assert rig.c.dwell_progress == 0.0                      # ring hidden once latched
    assert any("latched 'Folder'" in r.message for r in caplog.records)


def test_tc_eym_02_empty_space_does_nothing(rig, caplog):
    """TC-EYM-02: dwelling over empty space: the finder returns None, nothing moves, no repeated searches."""
    caplog.set_level(logging.INFO, "eyetracker.eye_mouse")
    rig.gaze(1500, 900, 2.0)
    assert rig.c.latched is None and not rig.input.calls
    assert len(rig.finder.calls) == 1                       # the spot is remembered as empty
    assert any("nothing clickable" in r.message for r in caplog.records)


def test_tc_eym_03_dwell_frozen_by_blink_and_busy(rig):
    """TC-EYM-03: blinks and closures freeze the dwell (no progress, no reset)."""
    rig.gaze(440, 340, 0.3)
    p = rig.c.dwell_progress
    rig.gaze(900, 900, 0.3, blink=True)
    assert rig.c.dwell_progress == p and rig.c.latched is None
    rig.gaze(900, 900, 0.3, busy=True)
    assert rig.c.dwell_progress == p
    rig.gaze(440, 340, 0.3, busy=False)
    assert rig.c.latched is FOLDER


def test_tc_eym_04_off_screen_resets_dwell(rig):
    """TC-EYM-04: looking off screen resets the dwell (ring gone)."""
    rig.gaze(440, 340, 0.3)
    rig.step(state=GazeState.OFF_SCREEN)
    assert rig.c.dwell_progress == 0.0 and rig.c.dwell_point is None


def test_tc_eym_05_relatch_on_another_object(rig):
    """TC-EYM-05: dwelling on another object latches it straight away."""
    rig.latch_folder()
    rig.gaze(840, 340, 0.6)
    assert rig.c.latched is OTHER and rig.input.calls[-1] == ("move", 840, 340)


def test_tc_eym_06_stale_async_result_ignored(rig):
    """TC-EYM-06: a finder result that arrives after the search was superseded / cancelled is dropped."""
    rig.finder.auto = False
    rig.gaze(440, 340, 0.6)
    assert len(rig.finder.calls) == 1 and rig.c.latched is None
    old_cb = rig.finder.calls[0][3]
    rig.c.on_real_mouse_moved()                             # cancels the search and pauses latching
    old_cb(FOLDER)
    rig.c.poll()
    assert rig.c.latched is None and not rig.input.calls


def test_tc_eym_07_async_result_applied_on_next_sample(rig):
    """TC-EYM-07: results from the finder's thread are applied on the main thread at the next sample."""
    rig.finder.auto = False
    rig.gaze(440, 340, 0.6)
    rig.finder.calls[0][3](FOLDER)
    assert rig.c.latched is None                            # not yet: only queued
    rig.step(440, 340)
    assert rig.c.latched is FOLDER


def test_tc_eym_08_result_dropped_when_gaze_moved_on(rig):
    """TC-EYM-08: a target found after the gaze has moved far away (> 2R) is not latched."""
    rig.finder.auto = False
    rig.gaze(440, 340, 0.6)
    rig.gaze(1500, 900, 0.2)
    rig.finder.calls[0][3](FOLDER)
    rig.step(1500, 900)
    assert rig.c.latched is None


# ------------------------------------------------------------------ gestures
@pytest.mark.parametrize("gesture,expected", [(Gesture.LEFT_CLICK, ("click", "left")),
                                              (Gesture.RIGHT_CLICK, ("click", "right")),
                                              (Gesture.DOUBLE_CLICK, ("double",))])
def test_tc_eym_10_gesture_clicks_when_guarded_in(rig, gesture, expected, caplog):
    """TC-EYM-10: left wink → left click, right wink → right click, double blink → double click, at the
    latched object, even though the gaze was off while the eye was shut."""
    caplog.set_level(logging.INFO, "eyetracker.eye_mouse")
    rig.latch_folder()
    rig.input.calls.clear()
    rig.wink(gesture)
    assert rig.input.clicks() == [expected]
    assert rig.input.calls[0] == ("move", 440, 340)       # click lands on the latched centre
    assert rig.c.synthetic_recent()
    assert any("click on 'Folder'" in r.message for r in caplog.records)


def test_tc_eym_11_double_blink_uses_gaze_before_first_blink(rig):
    """TC-EYM-11: the double-click guard uses the gaze from before the FIRST blink (the gap between the blinks is unreliable)."""
    rig.latch_folder()
    rig.input.calls.clear()
    for _ in range(4):
        rig.step(440, 600, state=GazeState.EYES_CLOSED, busy=True)
    for _ in range(3):                                      # the short gap: gaze still dragged down
        rig.step(440, 600, busy=False)
    for _ in range(4):
        rig.step(440, 600, state=GazeState.EYES_CLOSED, busy=True)
    rig.step(440, 340, busy=False, gesture=Gesture.DOUBLE_CLICK)
    assert rig.input.clicks() == [("double",)]


def test_tc_eym_12_ignored_when_not_latched(rig, caplog):
    """TC-EYM-12: a wink with nothing latched does nothing (logged)."""
    caplog.set_level(logging.INFO, "eyetracker.eye_mouse")
    rig.gaze(1500, 900, 0.2)
    rig.wink(Gesture.LEFT_CLICK, gaze=(1500, 900))
    assert not rig.input.clicks()
    assert any("ignored (not latched)" in r.message for r in caplog.records)


def test_tc_eym_13_ignored_when_gaze_left_before_closure(rig, caplog):
    """TC-EYM-13: latched, but you were looking > R away from the object just before winking → no click."""
    caplog.set_level(logging.INFO, "eyetracker.eye_mouse")
    rig.latch_folder()
    rig.gaze(640, 340, 0.3)                                 # 160 px right of the rect (> R, < 1 s)
    assert rig.c.latched is FOLDER
    rig.wink(Gesture.RIGHT_CLICK, gaze=(640, 340))
    assert not rig.input.clicks()
    assert any("ignored (gaze before the closure" in r.message for r in caplog.records)


def test_tc_eym_15_ignored_when_looking_away_before_closure(rig, caplog):
    """TC-EYM-15: latched, then a glance off screen (< 1 s, still latched): a 'wink' that starts while you
    look away never clicks, even though the last on-screen gaze was on the object (head turned to a wall,
    the per-eye signals get lopsided and fake winks). Back on screen, winks click again."""
    caplog.set_level(logging.INFO, "eyetracker.eye_mouse")
    rig.latch_folder()
    rig.gaze(None, None, 0.3, state=GazeState.OFF_SCREEN)
    assert rig.c.latched is FOLDER
    rig.wink(Gesture.LEFT_CLICK, eye_state=GazeState.OFF_SCREEN)
    assert not rig.input.clicks()
    assert any("ignored (no gaze before the closure)" in r.message for r in caplog.records)
    rig.gaze(440, 340, 0.3)
    rig.wink(Gesture.LEFT_CLICK)
    assert rig.input.clicks() == [("click", "left")]


def test_tc_eym_14_recogniser_fed_every_sample_including_closed(rig):
    """TC-EYM-14: the recogniser sees every sample, EYES_CLOSED and NO_FACE included."""
    rig.step(state=GazeState.EYES_CLOSED)
    rig.step(state=GazeState.NO_FACE)
    rig.step(440, 340)
    assert rig.rec.calls == 3


# ------------------------------------------------------------------ unlatch
def test_tc_eym_20_unlatch_after_one_second_beyond_2r(rig, caplog):
    """TC-EYM-20: gaze > 2R outside the latched rect: still latched at 0.8 s, released at 1.0 s; the
    cursor doesn't move and winks no longer click."""
    caplog.set_level(logging.INFO, "eyetracker.eye_mouse")
    rig.latch_folder()
    rig.input.calls.clear()
    far = (480 + 2 * R + 40, 340)                           # 140 px right of the rect
    rig.gaze(*far, 0.8)
    assert rig.c.latched is FOLDER
    rig.gaze(*far, 0.25)
    assert rig.c.latched is None and rig.c.latched_rect is None
    assert not rig.input.calls
    assert any("unlatched 'Folder'" in r.message for r in caplog.records)
    rig.wink(Gesture.LEFT_CLICK, gaze=(440, 340))
    assert not rig.input.clicks()


def test_tc_eym_21_glance_within_2r_or_short_does_not_unlatch(rig):
    """TC-EYM-21: gaze 1.5R away for 2 s, or far away for 0.7 s twice with a look back between, keeps the latch."""
    rig.latch_folder()
    rig.gaze(480 + 1.5 * R, 340, 2.0)                       # 1.5R away: not "significant"
    assert rig.c.latched is FOLDER
    rig.gaze(1500, 900, 0.7)                                # far, but short
    rig.gaze(440, 340, 0.1)                                 # back: timer resets
    rig.gaze(1500, 900, 0.7)
    assert rig.c.latched is FOLDER


def test_tc_eym_22_blinks_neither_count_nor_reset(rig):
    """TC-EYM-22: 0.6 s away + a 0.5 s blink + 0.3 s away → still latched (0.9 s); 0.2 s more → released."""
    rig.latch_folder()
    far = (1500, 900)
    rig.gaze(*far, 0.6)
    rig.gaze(*far, 0.5, blink=True)
    rig.gaze(*far, 0.3)
    assert rig.c.latched is FOLDER
    rig.gaze(*far, 0.2)
    assert rig.c.latched is None


def test_tc_eym_23_off_screen_counts_as_away(rig):
    """TC-EYM-23: 1.1 s OFF_SCREEN counts as away: unlatched."""
    rig.latch_folder()
    rig.gaze(None, None, 1.1, state=GazeState.OFF_SCREEN)
    assert rig.c.latched is None


# ------------------------------------------------------------------ real mouse
def test_tc_eym_30_real_mouse_clears_latch_and_pauses(rig, caplog):
    """TC-EYM-30: real mouse movement drops the latch and pauses latching for 2 s."""
    caplog.set_level(logging.INFO, "eyetracker.eye_mouse")
    rig.latch_folder()
    rig.now[0] += 1.0                                       # well after our own cursor move
    rig.t = rig.now[0]
    rig.c.on_real_mouse_moved(10.0, 10.0, rig.now[0])
    assert rig.c.latched is None and rig.c.paused
    rig.gaze(840, 340, 1.5)                                 # dwell during the pause: nothing
    assert rig.c.latched is None and rig.c.dwell_progress == 0.0
    rig.gaze(840, 340, 1.2)                                 # pause over (0.5 s) → 0.5 s dwell latches
    assert rig.c.latched is OTHER
    assert any("real mouse" in r.message for r in caplog.records)


def test_tc_eym_31_own_cursor_move_echo_ignored(rig):
    """TC-EYM-31: the 'mouse moved' echo of the controller's own move right after latching is ignored."""
    rig.latch_folder()
    rig.c.on_real_mouse_moved()
    assert rig.c.latched is FOLDER and not rig.c.paused


def test_tc_eym_32_close_drops_everything_and_closes_finder(rig):
    """TC-EYM-32: close() closes the finder, ignores a late result and never moves the cursor afterwards."""
    rig.finder.auto = False
    rig.gaze(440, 340, 0.6)
    cb = rig.finder.calls[0][3]
    rig.c.close()
    cb(FOLDER)
    rig.step(440, 340)
    assert rig.c.latched is None and rig.finder.closed and not rig.input.calls
