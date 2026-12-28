"""TC-CFT-*: end of calibration: the model is fitted off the GUI thread and the result screen shows the
new scores (eyetracker/calibration/window.py).

"""
import threading
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("pytestqt", reason="pytest-qt not installed")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

import eyetracker.calibration.window as winmod  # noqa: E402
from eyetracker.calibration.window import CalibrationWindow  # noqa: E402

pytestmark = pytest.mark.ui


def _profile():
    return NS(validation_error_deg=1.2, validation_error_px=56.0, validation_dots=9, cv_error_deg=1.4,
              precision_deg=0.6, data_loss_pct=3.0, posture_error_deg=2.5, posture_errors={},
              posture_trained=True, click_error_px=None, click_error_corrected_px=None)


@pytest.fixture
def win(qtbot, screen):
    w = CalibrationWindow(screen, "fake", "Synthetic Cam", [f"f{i}" for i in range(19)], 46.8)
    qtbot.addWidget(w)
    w.open()                     # starts the window's tick timer, which collects the background result
    return w


def test_tc_cft_01_fit_runs_in_the_background_and_shows_scores(win, qtbot, monkeypatch):
    """TC-CFT-01: train_profile runs on another thread; meanwhile the window shows 'Fitting…' and ENTER
    does nothing; then the result lists accuracy over 9 dots, the cross-check and the posture check."""
    gate, threads = threading.Event(), []

    def slow_fit(*a, **kw):
        threads.append(threading.current_thread())
        gate.wait(5)
        return _profile()
    monkeypatch.setattr(winmod, "train_profile", slow_fit)
    win._finish()
    assert win.fitting and "Fitting" in win.result_text
    QTest.keyClick(win, Qt.Key_Return)                     # ignored while fitting
    assert win.isVisible() and win.profile is None
    gate.set()
    qtbot.waitUntil(lambda: not win.fitting, timeout=5000)
    assert threads and threads[0] is not threading.main_thread()
    assert win.profile is not None
    t = win.result_text
    assert "1.2°" in t and "9 dots" in t and "cross-check 1.4°" in t and "After you moved: 2.5°" in t
    with qtbot.waitSignal(win.finished):
        QTest.keyClick(win, Qt.Key_Return)


def test_tc_cft_02_fit_errors_reach_the_result_screen(win, qtbot, monkeypatch):
    """TC-CFT-02: a ValueError (too little data) or any other failure in the background fit becomes a
    'redo' message instead of a hang or crash."""
    def bad_fit(*a, **kw):
        raise ValueError("Not enough calibration data")
    monkeypatch.setattr(winmod, "train_profile", bad_fit)
    win._finish()
    qtbot.waitUntil(lambda: not win.fitting, timeout=5000)
    assert win.profile is None and "Not enough calibration data" in win.result_text and "R = redo" in win.result_text

    def broken(*a, **kw):
        raise RuntimeError("solver exploded")
    monkeypatch.setattr(winmod, "train_profile", broken)
    win._finish()
    qtbot.waitUntil(lambda: not win.fitting, timeout=5000)
    assert win.profile is None and "Fitting failed" in win.result_text


def test_tc_cft_03_hard_light_during_calibration(win, qtbot, monkeypatch):
    """TC-CFT-03: while the app reports hard light, every calibration screen shows the amber banner
    (painted, not just stored); the share of timed-phase samples under it lands on the profile, and at
    ≥ 25 % the result drops 'Looks good!' and says to fix the light and redo."""
    from eyetracker.lighting import WARNING_SHORT
    from eyetracker.model.onscreen import GazeState
    from eyetracker.pipeline import GazeSample
    win.set_light_warning(WARNING_SHORT)
    assert win.light_warning == WARNING_SHORT and not win.grab().isNull()      # intro screen with banner
    win.mode = "run"
    win.clock.start()
    s = GazeSample(t=0.0, state=GazeState.ON_SCREEN, x=1.0, y=1.0, direction=None, raw=None,
                   features=None, eye_openness=0.3, fps=30.0)
    for i in range(10):
        win.set_light_warning(WARNING_SHORT if i < 6 else None)
        win.on_sample(s)
    assert win.light_hard_pct() == pytest.approx(60.0)
    monkeypatch.setattr(winmod, "train_profile", lambda *a, **kw: _profile())
    win.fit_in_background = False
    win._finish()
    assert win.profile.light_hard_pct == pytest.approx(60.0)
    assert "Looks good" not in win.result_text and "Get the sun off your face" in win.result_text


def test_tc_cft_04_looks_good_only_up_to_2_5_degrees(win, monkeypatch):
    """TC-CFT-04: 'Looks good!' only up to 2.5°; above, the
    result says accuracy is low and how to fix it."""
    win.fit_in_background = False
    for deg, good in ((2.4, True), (3.6, False)):
        prof = _profile()
        prof.validation_error_deg = deg
        monkeypatch.setattr(winmod, "train_profile", lambda *a, prof=prof, **kw: prof)
        win._finish()
        assert ("Looks good!" in win.result_text) is good
        assert ("Accuracy is low" in win.result_text) is (not good)



L2CS_NAMES = ["gaze_pitch", "gaze_yaw", "face_cx", "face_cy", "face_size", "head_yaw", "head_pitch", "head_roll", "ear"]


@pytest.fixture
def win9(qtbot, screen):
    w = CalibrationWindow(screen, "l2cs", "Synthetic Cam", L2CS_NAMES, 46.8)
    qtbot.addWidget(w)
    w.open()
    return w


def _live(win, size=0.33, cx=0.5):
    import numpy as np
    from eyetracker.model.onscreen import GazeState
    from eyetracker.pipeline import GazeSample
    win.on_sample(GazeSample(t=0.0, state=GazeState.ON_SCREEN, x=1.0, y=1.0, direction=None, raw=None,
                             features=np.array([0, 0, cx, 0.45, size, 0, 0, 0, 0.3]), eye_openness=0.3, fps=30.0))


def test_tc_cft_05_every_step_waits_for_space(win9, qtbot):
    win = win9
    """TC-CFT-05: no step starts by itself: each instruction screen ('Step N of 10') waits for SPACE, then
    a 1 s unrecorded lead-in shows where to look, then the timed part runs; the click step waits too."""
    from eyetracker.calibration.window import LEAD_IN_MS, step_blocks
    assert step_blocks(win.schedule) == ["dots", "dots2", "dots3", "pursuit", "head", "look_away", "gesture",
                                         "posture_back", "posture_in", "click"]
    _live(win)
    QTest.keyClick(win, Qt.Key_Space)
    assert win.mode == "phase_intro" and win._page[0] == "Step 1 of 10:  Look at the dots"
    qtbot.wait(3000)
    assert win.mode == "phase_intro" and not win.clock.running          # no auto-advance
    QTest.keyClick(win, Qt.Key_Space)
    assert win.mode == "lead_in" and win.record_label(__import__("time").monotonic()) is None
    qtbot.waitUntil(lambda: win.mode == "run" and win._last_seg is not None, timeout=LEAD_IN_MS + 1500)
    second = next(x for x in win.schedule.segments if x.label == "on2")
    win.clock._elapsed = second.start + 0.01                          # jump to the second pass
    qtbot.waitUntil(lambda: win.mode == "phase_intro", timeout=2000)
    assert win._page[0] == "Step 2 of 10:  Look at the dots again"
    win._enter_click_step()
    qtbot.wait(3000)
    assert win.mode == "click_intro"
    QTest.keyClick(win, Qt.Key_Space)
    assert win.mode == "click"


def test_tc_cft_06_start_screen_live_checks(win9):
    win = win9
    """TC-CFT-06: the start screen checks live: face found, light, face centred and at a normal distance."""
    from eyetracker.lighting import WARNING_SHORT
    assert win.live_checks() == [(False, "No face found: face the camera")]
    _live(win)
    assert all(ok for ok, _ in win.live_checks())
    _live(win, size=0.18)
    assert (False, "You're quite far from the camera: sit a little closer") in win.live_checks()
    _live(win, size=0.55)
    assert any("very close" in t for ok, t in win.live_checks() if not ok)
    _live(win, cx=0.85)
    assert any("edge of the camera picture" in t for ok, t in win.live_checks() if not ok)
    _live(win)
    win.set_light_warning(WARNING_SHORT)
    assert any("Hard light" in t for ok, t in win.live_checks() if not ok)


def test_tc_cft_07_space_needs_a_face_and_dark_room_tip(win9, monkeypatch):
    """TC-CFT-07 (regressions): SPACE on the start screen does nothing until the face is found (as the
    footer says); the smart-exposure level the app pushes reaches the profile before the result screen,
    so the 'add light' tip can show."""
    from eyetracker.model.onscreen import GazeState
    from eyetracker.pipeline import GazeSample
    win = win9
    win.on_sample(GazeSample(t=0.0, state=GazeState.NO_FACE, x=None, y=None, direction=None, raw=None,
                             features=None, eye_openness=None, fps=30.0))
    QTest.keyClick(win, Qt.Key_Space)
    assert win.mode == "intro"
    _live(win)
    QTest.keyClick(win, Qt.Key_Space)
    assert win.mode == "phase_intro"
    win.exposure_level = -1.0                     # gain 179: dark room
    prof = _profile()
    prof.exposure_ref = None
    monkeypatch.setattr(winmod, "train_profile", lambda *a, **kw: prof)
    win.fit_in_background = False
    win._finish()
    assert prof.exposure_ref == -1.0 and "Add light in front of you" in win.result_text


def _live_pose(win, turn=0.0, nod=0.0, size=0.33, cy=0.45):
    import numpy as np
    from eyetracker.model.onscreen import GazeState
    from eyetracker.pipeline import GazeSample
    win.on_sample(GazeSample(t=0.0, state=GazeState.ON_SCREEN, x=1.0, y=1.0, direction=None, raw=None,
                             features=np.array([0, 0, 0.5, cy, size, turn / 45, nod / 45, 0, 0.3]),
                             eye_openness=0.3, fps=30.0))


def test_tc_cft_08_head_telemetry_chips(win9, qtbot):
    """TC-CFT-08: head telemetry on screen: grey chips on the start screen; SPACE makes the current posture
    home; the step screens show green/amber vs home; during the dots the chips appear only when you drift;
    the head step shows the move's coverage bar; posture screens show the distance target."""
    from eyetracker.calibration.routine import Phase
    win = win9
    for _ in range(10):
        _live_pose(win, turn=4)
    assert [c.state for c in win.telemetry_chips()] == ["info"] * 3
    QTest.keyClick(win, Qt.Key_Space)
    assert win.telemetry.home.turn == pytest.approx(4)
    assert {c.state for c in win.telemetry_chips()} == {"ok"}               # step screen, sitting as at SPACE
    QTest.keyClick(win, Qt.Key_Space)
    qtbot.waitUntil(lambda: win.mode == "run" and win._last_seg is not None, timeout=3000)
    _live_pose(win, turn=4)
    assert win.telemetry_chips() == []                                       # still: nothing drawn
    _live_pose(win, turn=14)
    assert any(c.state == "warn" for c in win.telemetry_chips())             # drifted: chips appear
    head = next(s for s in win.schedule.segments if s.phase is Phase.HEAD)
    win.clock._elapsed = head.start + 0.01
    qtbot.waitUntil(lambda: win.mode == "phase_intro", timeout=2000)
    QTest.keyClick(win, Qt.Key_Space)
    qtbot.waitUntil(lambda: win.mode == "run" and win._last_seg is head, timeout=3000)
    for cy in (0.42, 0.47):                                                  # first move: sit taller / slump
        _live_pose(win, turn=4, cy=cy)
    chips = win.telemetry_chips()
    assert chips[-1].progress == pytest.approx(0.625) and "of 8%" in chips[-1].text
    win.grab()                                                               # paints without errors
    back = next(s for s in win.schedule.segments if s.label == "posture_back")
    win.clock._elapsed = back.start + 0.01
    qtbot.waitUntil(lambda: win.mode == "phase_intro", timeout=2000)
    _live_pose(win, turn=4, size=0.28)
    assert "aim ≥ 112%" in win.telemetry_chips()[0].text and win.telemetry_chips()[0].state == "ok"
    win.grab()


def test_tc_cft_09_head_slide_step(win9, qtbot):
    """TC-CFT-09: the head step's page lists the slide move (sit up taller, then slump down) instead of
    the old left/right turn; during the slide dot the prompt is drawn and the coverage chip fills from the face
    height (face_cy) in the live features."""
    import numpy as np
    from eyetracker.calibration.routine import Phase
    from eyetracker.calibration.window import STEP_TEXTS
    from eyetracker.model.onscreen import GazeState
    from eyetracker.pipeline import GazeSample
    assert "Sit up taller, then slump down" in STEP_TEXTS["head"] and "Turn left" not in STEP_TEXTS["head"]
    win = win9
    for _ in range(10):
        _live_pose(win)
    QTest.keyClick(win, Qt.Key_Space)
    QTest.keyClick(win, Qt.Key_Space)
    qtbot.waitUntil(lambda: win.mode == "run" and win._last_seg is not None, timeout=3000)
    head = [s for s in win.schedule.segments if s.phase is Phase.HEAD]
    slide = next(s for s in head if s.label == "head_slide")
    win.clock._elapsed = head[0].start + 0.01
    qtbot.waitUntil(lambda: win.mode == "phase_intro", timeout=2000)
    assert "Sit up taller, then slump down" in win._page[1]
    QTest.keyClick(win, Qt.Key_Space)
    qtbot.waitUntil(lambda: win.mode == "run" and win._last_seg is head[0], timeout=3000)
    win.clock._elapsed = slide.start + 0.01
    qtbot.waitUntil(lambda: win._last_seg is slide, timeout=3000)
    for cy in (0.45, 0.41, 0.50):                               # taller (face up), then slumped (face down)
        win.on_sample(GazeSample(t=0.0, state=GazeState.ON_SCREEN, x=1.0, y=1.0, direction=None, raw=None,
                                 features=np.array([0, 0, 0.5, cy, 0.33, 0, 0, 0, 0.3]), eye_openness=0.3,
                                 fps=30.0))
    chip = win.telemetry_chips()[-1]
    assert chip.state == "ok" and chip.text.startswith("✓ up/down 9% of 8%") and chip.progress == 1.0
    assert not win.grab().isNull()                              # paints "Eyes on the dot.  Sit up …"
