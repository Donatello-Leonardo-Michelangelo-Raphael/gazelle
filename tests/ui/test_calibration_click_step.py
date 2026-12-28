"""TC-CLS-*: the 'click the dots' step in the calibration window.

"""
import numpy as np
import pytest

pytest.importorskip("pytestqt", reason="pytest-qt not installed")
pytest.importorskip("eyetracker.calibration.window", reason="calibration window not implemented yet")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from eyetracker.calibration.window import CalibrationWindow  # noqa: E402
from eyetracker.model.onscreen import GazeState  # noqa: E402
from eyetracker.pipeline import GazeSample  # noqa: E402

pytestmark = pytest.mark.ui


@pytest.fixture
def win(qtbot, screen):
    w = CalibrationWindow(screen, "fake", "Synthetic Cam", [f"f{i}" for i in range(19)], 58.3)
    qtbot.addWidget(w)
    w.show()
    w.mode = "click_intro"
    w._start_click_step()
    return w


def feed(win, n=15):
    import time
    for _ in range(n):
        win.on_sample(GazeSample(time.monotonic(), GazeState.ON_SCREEN, None, None, None, None,
                                 np.zeros(19), 0.3, 30.0))
        QTest.qWait(20)


def local(win, x, y):
    return QPoint(int(x - win.screen_rect.x), int(y - win.screen_rect.y))


def test_tc_cls_01_cursor_only_in_click_step(win):
    """TC-CLS-01: the cursor is hidden during the timed phases and visible (cross) in the click step."""
    assert win.cursor().shape() == Qt.CrossCursor
    win._new_run()
    assert win.cursor().shape() == Qt.BlankCursor


def test_tc_cls_02_near_click_advances_and_records(win):
    """TC-CLS-02: a click on the target advances to the next one and records a labelled sample."""
    feed(win)
    tx, ty = win._click_targets[0]
    QTest.mouseClick(win, Qt.LeftButton, pos=local(win, tx + 10, ty - 10))
    assert win._click_i == 1 and len(win._click_X) == 1 and win._click_Y[0] == (tx, ty)


def test_tc_cls_03_far_click_is_ignored(win):
    """TC-CLS-03: a click > 60 px from the target doesn't count (shake feedback instead)."""
    feed(win)
    tx, ty = win._click_targets[0]
    QTest.mouseClick(win, Qt.LeftButton, pos=local(win, tx + 200, ty))
    assert win._click_i == 0 and not win._click_X


def feed_t(win, n, lag=0.0, ear=0.3, value=0.0):
    """Samples stamped `lag` s before they arrive (capture time vs GUI arrival), ~50 fps."""
    import time
    for _ in range(n):
        win.on_sample(GazeSample(time.monotonic() - lag, GazeState.ON_SCREEN, None, None, None, None,
                                 np.full(19, value), ear, 30.0))
        QTest.qWait(20)


def test_tc_cls_04_blink_frames_never_label_a_click(win):
    """TC-CLS-04 (regression, calibration click 1 had median eye openness 0.11): when the eyes are closed
    for most of the 300–50 ms window the click still advances but records no label; open-eye frames do."""
    feed_t(win, 25)                                   # eyes open
    feed_t(win, 15, ear=0.05, value=1.0)              # a long blink right before the click
    tx, ty = win._click_targets[0]
    QTest.mouseClick(win, Qt.LeftButton, pos=local(win, tx, ty))
    assert win._click_i == 1 and win._click_X == []
    feed_t(win, 20)
    tx, ty = win._click_targets[1]
    QTest.mouseClick(win, Qt.LeftButton, pos=local(win, tx, ty))
    assert win._click_i == 2 and len(win._click_X) == 1 and np.all(win._click_X[0] == 0)


def test_tc_cls_05_window_uses_sample_capture_time(win):
    """TC-CLS-05 (regression): samples are placed in the 300–50 ms window by their capture time
    (GazeSample.t, the click's monotonic clock), not by when they reached the GUI."""
    feed_t(win, 20, lag=0.6, value=1.0)               # captured 600 ms before arrival: outside the window
    tx, ty = win._click_targets[0]
    QTest.mouseClick(win, Qt.LeftButton, pos=local(win, tx, ty))
    assert win._click_i == 1 and win._click_X == []
