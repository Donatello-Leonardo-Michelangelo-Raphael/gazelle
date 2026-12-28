"""TC-ARA-*: accuracy test → quick re-anchor (eyetracker/ui/accuracy_test.py + calibration/quick.py).

"""
import numpy as np
import pytest

pytest.importorskip("pytestqt", reason="pytest-qt not installed")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from eyetracker.calibration.quick import QuickProposal  # noqa: E402
from eyetracker.ui.accuracy_test import TARGET_S, AccuracyTestWindow  # noqa: E402

pytestmark = pytest.mark.ui


def _finish(win, qtbot):
    qtbot.addWidget(win)
    win.show()
    win.mode = "run"
    win.clock.now = lambda: TARGET_S * len(win.targets) + 0.1        # the 9 dots are over
    win._tick()


def test_tc_ara_01_quick_reanchor_applies_a_helpful_proposal(qtbot, screen):
    """TC-ARA-01: quick re-anchor mode calls the proposer with the dots + samples and applies a proposal
    that helps; the result text says so."""
    seen = []
    pr = QuickProposal("refit", 6.0, 2.5, 9)
    win = AccuracyTestWindow(screen, 46.8, reanchor=True,
                             propose=lambda t, s: seen.append((len(t), len(s))) or pr)
    _finish(win, qtbot)
    assert seen == [(9, 9)] and win.mode == "result"
    assert win.applied_anchor is pr and "Re-anchored" in win._anchor_text()


def test_tc_ara_02_accuracy_test_offers_and_A_applies(qtbot, screen):
    """TC-ARA-02: the normal accuracy test only offers the proposal (estimate shown); A applies it;
    ENTER then closes with the report."""
    pr = QuickProposal("anchor", 4.0, 1.5, 9, anchor=np.eye(2))
    win = AccuracyTestWindow(screen, 46.8, propose=lambda t, s: pr)
    _finish(win, qtbot)
    assert win.applied_anchor is None and "Press A" in win._anchor_text()
    QTest.keyClick(win, Qt.Key_A)
    assert win.applied_anchor is pr
    with qtbot.waitSignal(win.finished):
        QTest.keyClick(win, Qt.Key_Return)


def test_tc_ara_03_unhelpful_or_failing_proposals_change_nothing(qtbot, screen):
    """TC-ARA-03: a proposal that doesn't beat today's mapping is never applied (not even with A); a
    proposer that raises just leaves the plain test result."""
    pr = QuickProposal("anchor", 2.0, 1.9, 9, anchor=np.eye(2))
    win = AccuracyTestWindow(screen, 46.8, reanchor=True, propose=lambda t, s: pr)
    _finish(win, qtbot)
    QTest.keyClick(win, Qt.Key_A)
    assert win.applied_anchor is None and "wouldn't help" in win._anchor_text()

    def boom(t, s):
        raise RuntimeError("solver failed")
    win2 = AccuracyTestWindow(screen, 46.8, reanchor=True, propose=boom)
    _finish(win2, qtbot)
    assert win2.proposal is None and win2.applied_anchor is None and win2.mode == "result"


def test_tc_ara_04_start_screen_shows_the_way_back_to_the_calibration_posture(qtbot, screen):
    """TC-ARA-04: with the profile's posture_ref, the accuracy test / re-anchor start screen draws the
    'return' head chips (green when you sit as you did when calibrating); without it, no panel."""
    from eyetracker.model.onscreen import GazeState
    from eyetracker.pipeline import GazeSample
    names = ["gaze_pitch", "gaze_yaw", "face_cx", "face_cy", "face_size", "head_yaw", "head_pitch", "head_roll", "ear"]
    ref = {"head_yaw": 0.0, "head_pitch": 0.1, "head_roll": 0.0, "face_size": 0.36, "face_cx": 0.5, "face_cy": 0.34}
    win = AccuracyTestWindow(screen, 46.8, reanchor=True, feature_names=names, home_ref=ref)
    qtbot.addWidget(win)
    win.show()
    feats = np.array([0, 0, 0.5, 0.34, 0.36, 0.0, 0.1, 0.0, 0.3])
    win.on_sample(GazeSample(t=0.0, state=GazeState.ON_SCREEN, x=1.0, y=1.0, direction=None, raw=None,
                             features=feats, eye_openness=0.3, fps=30.0))
    assert win.telemetry.at_home()
    drawn = []
    win.draw_chips = lambda p, chips: drawn.append(chips)
    win.grab()
    assert drawn and all(c.state == "ok" for c in drawn[-1])
    plain = AccuracyTestWindow(screen, 46.8)
    qtbot.addWidget(plain)
    assert plain.telemetry.home is None
