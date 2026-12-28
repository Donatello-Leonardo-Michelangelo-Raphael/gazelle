"""TC-CGW-*: the wink-training step in the calibration window (step screen, cues, result line).

"""
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("pytestqt", reason="pytest-qt not installed")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

import eyetracker.calibration.window as winmod  # noqa: E402
from eyetracker.calibration.routine import Phase  # noqa: E402
from eyetracker.calibration.window import CalibrationWindow, gesture_line  # noqa: E402
from eyetracker.model.onscreen import GazeState  # noqa: E402

pytestmark = pytest.mark.ui

L2CS_NAMES = ["gaze_pitch", "gaze_yaw", "face_cx", "face_cy", "face_size", "head_yaw", "head_pitch", "head_roll", "ear"]


def _eyes(ear_l=0.3, ear_r=0.3):
    return NS(ear_l=ear_l, ear_r=ear_r, blink_l=0.0, blink_r=0.0, squint_l=0.0, squint_r=0.0)


def _sample(t=0.0, eyes=None):
    return NS(t=t, state=GazeState.ON_SCREEN, features=np.array([0, 0, 0.5, 0.45, 0.33, 0, 0, 0, 0.3]),
              eye_openness=0.3, eyes=eyes)


@pytest.fixture
def win(qtbot, screen):
    w = CalibrationWindow(screen, "l2cs", "Synthetic Cam", L2CS_NAMES, 46.8)
    qtbot.addWidget(w)
    w.open()
    return w


def _goto_gesture_step(win, qtbot):
    for _ in range(10):
        win.on_sample(_sample())
    QTest.keyClick(win, Qt.Key_Space)                     # start screen -> step 1
    QTest.keyClick(win, Qt.Key_Space)                     # step 1 -> lead-in -> run
    qtbot.waitUntil(lambda: win.mode == "run" and win._last_seg is not None, timeout=3000)
    first = next(s for s in win.schedule.segments if s.phase is Phase.GESTURE)
    win.clock._elapsed = first.start + 0.01
    qtbot.waitUntil(lambda: win.mode == "phase_intro", timeout=2000)
    return first


def test_tc_cgw_01_step_screen_and_cues(win, qtbot):
    """TC-CGW-01: the wink step is step 7 of 10 with its own screen (why: tell a deliberate wink from a
    normal blink; LEFT = your left side); SPACE → lead-in → the cues: no dot, no head chips, frames recorded
    as phase "gesture" without a target; eye signals land in the collector under the cue's label."""
    first = _goto_gesture_step(win, qtbot)
    title, body = win._page
    assert title == "Step 7 of 10:  Wink and blink"
    assert "deliberate wink from a normal blink" in body and "left side" in body and "TWICE" in body
    assert "About 21 seconds" in body
    assert not win.grab().isNull()
    QTest.keyClick(win, Qt.Key_Space)
    assert win.mode == "lead_in" and not win.grab().isNull()          # shows the first "get ready" prompt
    qtbot.waitUntil(lambda: win.mode == "run", timeout=3000)
    cue = next(s for s in win.schedule.segments if s.label == "wink_left")
    win.clock._elapsed = cue.start + 0.3
    qtbot.waitUntil(lambda: win._last_seg is cue, timeout=2000)
    assert win.telemetry_chips() == []
    phase, seg_id, target = win.record_label(time.monotonic())
    assert phase == "gesture" and target is None and seg_id == win.schedule.segments.index(cue)
    assert not win.grab().isNull()                                     # paints "NOW  wink your LEFT eye"
    win.on_sample(_sample(eyes=_eyes(ear_l=0.05)))
    win.on_sample(_sample(eyes=None))                                  # no per-eye signals: skipped
    data = win.collector.build()
    assert [(lb, e.ear_l) for lb, _, e in data.gesture_samples] == [("wink_left", 0.05)]
    assert len(data.X_on) == 0 and len(data.X_val) == 0 and len(data.X_off) == 0
    assert {s["label"] for s in win.recording_segments() if s["phase"] == "gesture"} == \
        {"open", "wink_left", "wink_right", "double_blink"}
    assert first.label == "open"


def test_tc_cgw_02_capture_time_labels_wink_samples(win, qtbot):
    """TC-CGW-02: in the wink step a sample is placed by its capture time (GazeSample.t), not its arrival:
    a frame captured 0.4 s ago, just before the cue began, is labelled as the rest before it."""
    _goto_gesture_step(win, qtbot)
    QTest.keyClick(win, Qt.Key_Space)
    qtbot.waitUntil(lambda: win.mode == "run", timeout=3000)
    cue = next(s for s in win.schedule.segments if s.label == "wink_left")
    win.clock.pause()
    win.clock._elapsed = cue.start + 0.1
    win.on_sample(_sample(t=time.monotonic() - 0.4, eyes=_eyes()))
    win.on_sample(_sample(t=time.monotonic(), eyes=_eyes(ear_l=0.05)))
    assert [lb for lb, _, _ in win.collector.build().gesture_samples] == ["open", "wink_left"]


def test_tc_cgw_03_result_screen_wink_line(win, monkeypatch):
    """TC-CGW-03: the result screen says which gestures were learned ("Winks: left ✓  right ✗  double ✓")
    with the fit's tip for a failed one; no line for objects without the fields; a profile without wink
    data says so."""
    rep = {"ok": False, "gestures": {"wink_left": {"ok": True, "tips": []},
                                     "wink_right": {"ok": False, "tips": ["Your right eye barely closed."]},
                                     "double_blink": {"ok": True, "tips": []}}}
    prof = NS(validation_error_deg=1.2, validation_error_px=56.0, validation_dots=9, cv_error_deg=1.4,
              precision_deg=0.6, data_loss_pct=3.0, posture_error_deg=None, posture_errors={},
              posture_trained=False, click_error_px=None, click_error_corrected_px=None,
              gesture_thresholds={"closed_l": 0.6}, gesture_report=rep)
    monkeypatch.setattr(winmod, "train_profile", lambda *a, **kw: prof)
    win.fit_in_background = False
    win._finish()
    assert "Winks: left ✓  right ✗  double ✓" in win.result_text
    assert "right: Your right eye barely closed." in win.result_text
    assert win.result_text.endswith("ENTER = keep · R = redo · Esc = cancel")
    assert not win.grab().isNull()
    ok = {"gestures": {k: {"ok": True, "tips": []} for k in ("wink_left", "wink_right", "double_blink")}}
    assert gesture_line(NS(gesture_thresholds={}, gesture_report=ok)) == "Winks: left ✓  right ✓  double ✓"
    assert gesture_line(NS()) == ""
    assert "not learned" in gesture_line(NS(gesture_thresholds=None, gesture_report=None))
