"""TC-E2E-EYM-*: eye-mouse mode end to end, through the REAL parts.

A scripted backend produces the synthetic person's gaze features plus per-eye ``EyeSignals`` (with
MediaPipe's measured blendshape leak, tests/helpers/leaky_winks.py). Everything downstream is real: the
GazeEngine (regressor, gate, blink guard, filter), the app state machine (EyeTrackerApp, Esc ladder,
click learning), ``EyeMouseController``, ``DwellDetector``, ``GestureRecognizer`` with thresholds from
``fit_thresholds`` on a simulated calibration wink step, ``os_input`` (only user32 is fake: it records
SendInput batches) and ``GlobalInputListener`` (pynput callbacks called directly). The UIA finder is a
fake with two icons that answers on its own thread, like the real one. Never moves the real cursor.

"""
import dataclasses
import threading

import numpy as np
import pytest

pytest.importorskip("pytestqt", reason="pytest-qt not installed")
from PySide6.QtCore import QObject, Signal  # noqa: E402

import eyetracker.app as appmod  # noqa: E402
from eyetracker.backends.base import BackendChoice  # noqa: E402
from eyetracker.camera import CameraInfo  # noqa: E402
from eyetracker.config import Settings, save_settings  # noqa: E402
from eyetracker.control import os_input, targets  # noqa: E402
from eyetracker.control.gestures import fit_thresholds  # noqa: E402

from helpers.leaky_winks import LeakyFace, calibration_step  # noqa: E402

pytestmark = pytest.mark.ui
CAM = CameraInfo(0, "Synthetic Cam")
DT = 1 / 30
FOLDER = targets.Target(rect=(100, 100, 160, 160), center=(130, 130), name="Folder", control_type="ListItem")
BIN = targets.Target(rect=(400, 100, 460, 160), center=(430, 130), name="Recycle Bin", control_type="ListItem")
L_DOWN, L_UP = os_input.MOUSEEVENTF_LEFTDOWN, os_input.MOUSEEVENTF_LEFTUP
R_DOWN, R_UP = os_input.MOUSEEVENTF_RIGHTDOWN, os_input.MOUSEEVENTF_RIGHTUP


class FakeUser32:
    """Records SendInput batches as [(flags, dx, dy, extra)]; virtual desktop 800x800 at 0,0."""

    def __init__(self):
        self.batches: list[list[tuple]] = []

    def SendInput(self, n, arr, size):
        self.batches.append([(arr[i].mi.dwFlags, arr[i].mi.dx, arr[i].mi.dy, arr[i].mi.dwExtraInfo)
                             for i in range(n)])
        return n

    def GetSystemMetrics(self, idx):
        return {76: 0, 77: 0, 78: 800, 79: 800}[idx]

    def GetDoubleClickTime(self):
        return 500

    def __getattr__(self, name):
        raise AssertionError(f"unexpected user32.{name}")

    def clicks(self):
        """Button batches only, as tuples of flags (moves dropped)."""
        return [tuple(e[0] for e in b) for b in self.batches if not b[0][0] & os_input.MOUSEEVENTF_MOVE]

    def moves(self):
        return [b[0] for b in self.batches if b[0][0] & os_input.MOUSEEVENTF_MOVE]


class FakeFinder:
    """Two icons; answers like TargetFinder: on its own worker thread, nearest icon within the radius."""

    def __init__(self, *a, **kw):
        self.queries, self.threads, self.closed = [], set(), False

    def find_async(self, x, y, radius, callback):
        self.queries.append((x, y, radius))

        def work():
            self.threads.add(threading.get_ident())
            best = min((FOLDER, BIN), key=lambda tg: targets.rect_distance(tg.rect, x, y))
            callback(best if targets.rect_distance(best.rect, x, y) <= radius else None)
        th = threading.Thread(target=work)
        th.start()
        th.join()

    def close(self):
        self.closed = True


class Scene:
    """What the synthetic person does right now: where they look and how shut each eye is (0..1)."""

    def __init__(self, subject, face):
        self.subject, self.face = subject, face
        self.x, self.y, self.cl, self.cr = 300.0, 300.0, 0.0, 0.0
        self.away = None                                              # a look-away label, e.g. "off_left"

    def extract(self, frame):  # the GazeBackend interface
        avg_ear = 0.30 * (1 - 0.8 * (self.cl + self.cr) / 2)          # the synthetic person's combined EAR
        if self.cl > 0.5 and self.cr > 0.5:
            r = self.subject.closed()
        elif self.away:
            r = self.subject.look_away(self.away)
        else:
            r = self.subject.result(self.x, self.y, ear=avg_ear)
        return dataclasses.replace(r, eyes=self.face.signals(self.cl, self.cr))


class Backend:
    name = "mediapipe"

    def __init__(self, scene, n):
        self.scene, self.feature_names, self.closed = scene, [f"f{i}" for i in range(n)], False

    def extract(self, frame):
        return self.scene.extract(frame)

    def close(self):
        self.closed = True


class FakeWorker(QObject):
    sample = Signal(object)
    debug_frame = Signal(object, object, object)
    error = Signal(str)
    backend_failed = Signal(str)
    backend_ready = Signal(object)

    def __init__(self, camera_index, engine, parent=None, camera_options=None, exposure_mode="off", **kw):
        super().__init__(parent)
        self.engine, self.debug_enabled = engine, False

    def start(self):
        pass

    def stop(self):
        pass


class Rig:
    def __init__(self, app, scene, user32):
        self.app, self.scene, self.user32 = app, scene, user32
        self.t = 1000.0

    def clock(self):
        return self.t

    def step(self, seconds, x=None, y=None, cl=0.0, cr=0.0):
        sc = self.scene
        if x is not None:
            sc.x, sc.y = float(x), float(y)
        sc.cl, sc.cr = cl, cr
        for _ in range(int(round(seconds / DT))):
            self.t += DT
            self.app._on_sample(self.app.worker.engine.process(None, self.t))

    def look(self, seconds, x, y):
        self.step(seconds, x, y)

    def wink(self, side, dur=0.3):
        self.step(dur, cl=1.0 if side == "left" else 0.0, cr=1.0 if side == "right" else 0.0)
        self.step(0.5)

    def blink(self, dur=0.15):
        self.step(dur, cl=1.0, cr=1.0)

    @property
    def ctrl(self):
        return self.app._eye_mouse


@pytest.fixture
def rig(qtbot, monkeypatch, trained_profile, subject):
    face = LeakyFace(ear_open_l=0.30, ear_open_r=0.30, seed=3)
    th, report = fit_thresholds(calibration_step(LeakyFace(ear_open_l=0.30, ear_open_r=0.30, seed=4), seed=5))
    assert report["ok"], report["tips"]
    prof = trained_profile
    prof.gesture_thresholds, prof.gesture_report = th.to_dict(), report
    prof.noise_px = (15.0, 15.0)                                         # R = 3 × 15 = 45 px
    scene = Scene(subject, face)
    user32 = FakeUser32()
    monkeypatch.setattr(os_input, "user32", user32)
    monkeypatch.setattr(os_input, "_screen", (0.0, 0.0, 1.0))
    monkeypatch.setattr(targets, "TargetFinder", FakeFinder)
    monkeypatch.setattr(appmod, "create_backend", lambda name, **kw: Backend(scene, len(prof.feature_names)))
    monkeypatch.setattr(appmod, "PipelineWorker", FakeWorker)
    monkeypatch.setattr(appmod, "list_cameras", lambda: [CAM])
    monkeypatch.setattr(appmod, "gpu_info", lambda refresh=False: None)
    monkeypatch.setattr(appmod, "torch_installed", lambda: False)
    monkeypatch.setattr(appmod, "load_profile", lambda cam, engine: prof)
    monkeypatch.setattr(appmod.GlobalInputListener, "start", lambda self: None)
    monkeypatch.setattr(appmod.GlobalInputListener, "stop", lambda self: None)
    save_settings(Settings(camera_name=CAM.name, camera_index=0, first_run_complete=True))
    app = appmod.EyeTrackerApp(appmod.QApplication.instance())
    monkeypatch.setattr(app, "_notify", lambda *a, **kw: None)
    monkeypatch.setattr(app, "_needs_calibration", lambda *a: False)
    monkeypatch.setattr(app, "_session_choice", lambda: BackendChoice("mediapipe", None))
    r = Rig(app, scene, user32)
    app.start_tracking()
    assert app.state == "tracking"
    r.look(1.0, 300, 300)
    app.toggle_eye_mouse()                         # Ctrl+Shift+A
    assert app.state == "eye_mouse"
    r.ctrl.clock = r.clock                         # the controller's pause / echo clock = the sample clock
    yield r
    app.quit()


def latch_folder(r):
    r.look(1.0, *FOLDER.center)
    assert r.ctrl.latched is not None and r.ctrl.latched.name == "Folder"


def test_tc_e2e_eym_01_dwell_latches_and_moves_the_cursor(rig):
    """TC-E2E-EYM-01: 0.5 s of gaze near the folder → one UIA search (on the finder's thread), the cursor
    is moved to its centre with one tagged SendInput, and the overlay shows the box; empty space → nothing."""
    r = rig
    r.look(1.0, 300, 450)                          # empty space
    assert r.ctrl.latched is None and not r.user32.moves()
    latch_folder(r)
    flags, dx, dy, extra = r.user32.moves()[-1]
    assert extra == os_input.INJECT_TAG
    assert (dx, dy) == os_input._normalised(130, 130)                     # DPR 1: logical = physical
    assert r.app.overlay.latched_rect == (100.0, 100.0, 160.0, 160.0)
    assert threading.get_ident() not in r.ctrl.finder.threads             # callback came from another thread
    assert r.ctrl.finder.queries[-1][2] == pytest.approx(45.0)


@pytest.mark.parametrize("gesture, expected", [
    ("left", [(L_DOWN, L_UP)]),
    ("right", [(R_DOWN, R_UP)]),
    ("double", [(L_DOWN, L_UP, L_DOWN, L_UP)]),
])
def test_tc_e2e_eym_02_gestures_click_the_latched_object(rig, gesture, expected):
    """TC-E2E-EYM-02: left wink → left click, right wink → right click, two quick blinks → one atomic double
    click, each on the latched object's centre."""
    r = rig
    latch_folder(r)
    n_moves = len(r.user32.moves())
    if gesture == "double":
        r.blink(0.15)
        r.step(0.15)
        r.blink(0.15)
        r.step(0.5)
    else:
        r.wink(gesture)
    assert r.user32.clicks() == expected
    assert len(r.user32.moves()) == n_moves + 1                           # re-centred just before the click
    assert r.ctrl.n_clicks == 1


def test_tc_e2e_eym_03_natural_blinks_and_unlatched_winks_do_nothing(rig):
    """TC-E2E-EYM-03: a natural single blink, and two blinks 0.6 s apart, never click; a wink while not
    latched is ignored."""
    r = rig
    r.look(0.3, 300, 450)
    r.wink("left")                                 # nothing latched yet
    assert r.user32.clicks() == [] and r.ctrl.n_ignored == 1
    latch_folder(r)
    r.blink(0.15)
    r.step(1.0)
    r.blink(0.12)
    r.step(0.6)
    r.blink(0.12)
    r.step(1.0)
    assert r.user32.clicks() == []


def test_tc_e2e_eym_04_unlatch_after_one_second_beyond_2r(rig):
    """TC-E2E-EYM-04: gaze more than 2R outside the folder for 0.8 s keeps the latch; 1.2 s drops it (box
    gone, cursor not moved, winks ignored until the next latch)."""
    r = rig
    latch_folder(r)
    r.look(0.8, 300, 450)                          # > 2R = 90 px from the rect
    assert r.ctrl.latched is not None
    r.look(0.5, *FOLDER.center)
    r.look(1.3, 300, 450)
    assert r.ctrl.latched is None and r.app.overlay.latched_rect is None
    n_moves, n_ignored = len(r.user32.moves()), r.ctrl.n_ignored
    r.look(0.2, *FOLDER.center)                    # back, but not dwelt long enough to latch again
    r.step(0.3, cl=1.0)                            # left wink
    r.step(0.1)
    assert r.user32.clicks() == [] and r.ctrl.n_ignored == n_ignored + 1
    assert len(r.user32.moves()) == n_moves        # the cursor stayed where it was


def test_tc_e2e_eym_05_real_mouse_pauses_latching(rig):
    """TC-E2E-EYM-05: a real (non-injected) mouse move clears the latch and pauses latching for 2 s; an
    injected move (our own) changes nothing."""
    r = rig
    latch_folder(r)
    r.step(0.7)                                    # past the echo window of our own move
    r.app.listener._on_move(500, 500, injected=True)
    assert r.ctrl.latched is not None
    r.app.listener._on_move(500, 500, injected=False)
    assert r.ctrl.latched is None and r.ctrl.paused
    r.look(1.5, *BIN.center)
    assert r.ctrl.latched is None
    r.look(1.2, *BIN.center)                       # pause over: dwelling on the bin latches it
    assert r.ctrl.latched is not None and r.ctrl.latched.name == "Recycle Bin"


def test_tc_e2e_eym_06_eye_mouse_clicks_never_reach_click_learning(rig):
    """TC-E2E-EYM-06: the injected click's hook echo is dropped by the listener; a non-injected echo inside
    the echo window is dropped by the app; neither reaches the corrector or the ClickLog. A real click later
    is learned."""
    from pynput import mouse
    r = rig
    app = r.app
    seen = []
    app.listener.clicked.connect(lambda *a: seen.append(a))
    latch_folder(r)
    r.wink("left")
    assert r.user32.clicks() == [(L_DOWN, L_UP)]
    n0 = app._corrector.n_accepted
    app.listener._on_click(130, 130, mouse.Button.left, True, injected=True)
    assert seen == []
    app._on_global_click(130.0, 130.0, r.ctrl.synthetic_until - 0.1)      # echo inside the window
    assert app._corrector.n_accepted == n0 and app._click_log._rows == []
    r.look(1.0, 300, 300)
    app._on_global_click(300.0, 300.0, r.t)                               # a real click, much later
    assert len(app._click_log._rows) == 1


def test_tc_e2e_eym_07_esc_ladder(rig):
    """TC-E2E-EYM-07: Esc in eye-mouse mode → tracking (finder closed, box cleared, engine running);
    gestures no longer click; Esc again → idle."""
    r = rig
    latch_folder(r)
    finder = r.ctrl.finder
    r.app._on_escape()
    assert r.app.state == "tracking" and finder.closed and r.app._eye_mouse is None
    assert r.app.overlay.latched_rect is None and r.app.worker is not None
    r.wink("left")
    assert r.user32.clicks() == []
    r.app._on_escape()
    assert r.app.state == "idle" and r.app.worker is None


def test_tc_e2e_eym_08_wink_while_looking_away_never_clicks(rig):
    """TC-E2E-EYM-08: latched, then the head turns to the left wall (OFF_SCREEN, < 1 s so still latched): a
    'wink' there is ignored (MediaPipe can fake winks when the head is turned); back on the folder a
    wink clicks."""
    from eyetracker.model.onscreen import GazeState
    r = rig
    latch_folder(r)
    r.scene.away = "off_left"
    states = []
    for _ in range(9):
        r.step(1 / 30)
        states.append(r.app._eye_mouse._open_states[-1][1])
    assert states[-1] == GazeState.OFF_SCREEN.name and r.ctrl.latched is not None
    r.step(0.25, cl=1.0)
    r.step(0.1)
    assert r.user32.clicks() == [] and r.ctrl.latched is not None
    r.scene.away = None
    r.look(0.5, *FOLDER.center)
    r.wink("left")
    assert r.user32.clicks() == [(L_DOWN, L_UP)]
