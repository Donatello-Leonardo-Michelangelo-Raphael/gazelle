"""TC-MWN-*: the mirror measurement window (eyetracker/ui/mirror_window.py).

"""
import numpy as np
import pytest

pytest.importorskip("pytestqt", reason="pytest-qt not installed")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from eyetracker.calibration import mirror as M  # noqa: E402
from eyetracker.geometry import ScreenRect  # noqa: E402
from eyetracker.ui.mirror_window import MirrorCalibrationWindow  # noqa: E402
from helpers.mirror_scene import FRAME, SCREEN_MM, SCREEN_PX, TILTS, board_image, render_view, true_pose  # noqa: E402

pytestmark = pytest.mark.ui
SCREEN = ScreenRect(0, 0, *SCREEN_PX)


def _window(qtbot):
    win = MirrorCalibrationWindow(SCREEN, SCREEN_MM, FRAME)        # no camera: frames are fed by the test
    win.solve_synchronously = True
    qtbot.addWidget(win)
    win.show()
    return win


def test_tc_mwn_01_full_run_saves_a_good_pose(qtbot):
    """TC-MWN-01: SPACE → board; 6 steady mirror tilts (rendered camera frames) are taken automatically;
    the result page shows the measured position; S emits the pose."""
    win = _window(qtbot)
    win.grab()                                                     # intro paints
    QTest.keyClick(win, Qt.Key_Space)
    assert win.page == "board"
    R, t = true_pose()
    f = M.default_focal(FRAME)
    board = board_image(win.markers)
    for dist, tx, ty in TILTS:
        img = render_view(R, t, f, dist, tx, ty, board)
        for _ in range(M.STABLE_FRAMES):
            win.feed_frame(img)
        win.grab()                                                 # board + green frames + panel paint
    assert win.page == "result" and win.pose is not None and win.pose.good
    assert np.linalg.norm(win.pose.t - t) < 3.0
    assert "right of the screen centre" in win.result_text()
    win.grab()
    with qtbot.waitSignal(win.finished, timeout=1000) as sig:
        QTest.keyClick(win, Qt.Key_S)
    assert sig.args[0] is win.pose


def test_tc_mwn_02_backspace_enter_and_failure(qtbot):
    """TC-MWN-02: Backspace drops the last position; Enter is ignored below MIN_VIEWS; a failed solve
    shows the error page and R starts over."""
    win = _window(qtbot)
    QTest.keyClick(win, Qt.Key_Space)
    R, t = true_pose()
    f = M.default_focal(FRAME)
    board = board_image(win.markers)
    for dist, tx, ty in TILTS[:2]:
        img = render_view(R, t, f, dist, tx, ty, board)
        for _ in range(M.STABLE_FRAMES):
            win.feed_frame(img)
    assert len(win.collector.views) == 2
    QTest.keyClick(win, Qt.Key_Backspace)
    assert len(win.collector.views) == 1
    QTest.keyClick(win, Qt.Key_Return)
    assert win.page == "board"                                    # < MIN_VIEWS: Enter does nothing
    win.finish_views()                                            # force a solve with 1 view → fails
    assert win.page == "error" and win.error_text
    win.grab()
    QTest.keyClick(win, Qt.Key_R)
    assert win.page == "board" and not win.collector.views


def test_tc_mwn_03_escape_cancels(qtbot):
    """TC-MWN-03: Esc cancels from any page."""
    win = _window(qtbot)
    QTest.keyClick(win, Qt.Key_Space)
    with qtbot.waitSignal(win.cancelled, timeout=1000):
        QTest.keyClick(win, Qt.Key_Escape)
