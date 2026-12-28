"""TC-OVL-*: the transparent, click-through gaze overlay.

Runs headless (QT_QPA_PLATFORM=offscreen, set in conftest.py).
"""
import sys

import pytest

pytest.importorskip("pytestqt", reason="pytest-qt not installed")
pytest.importorskip("PySide6", reason="PySide6 not installed")
pytest.importorskip("eyetracker.ui.overlay", reason="overlay not implemented yet")
from PySide6.QtCore import Qt  # noqa: E402

from eyetracker.config import OverlaySettings  # noqa: E402
from eyetracker.model.onscreen import GazeState  # noqa: E402
from eyetracker.pipeline import GazeSample  # noqa: E402
from eyetracker.ui.overlay import GazeOverlay, apply_click_through  # noqa: E402

pytestmark = pytest.mark.ui


def sample(state, x=None, y=None, direction=None):
    return GazeSample(t=0.0, state=state, x=x, y=y, direction=direction, raw=None,
                      features=None, eye_openness=0.3, fps=30.0)


@pytest.fixture
def overlay(qtbot, screen):
    w = GazeOverlay(screen, OverlaySettings())
    qtbot.addWidget(w)
    w.show()
    return w


def test_tc_ovl_01_window_flags(overlay):
    """TC-OVL-01: frameless, always-on-top, tool window (no taskbar entry), never takes focus."""
    flags = overlay.windowFlags()
    for f in (Qt.FramelessWindowHint, Qt.WindowStaysOnTopHint, Qt.Tool, Qt.WindowDoesNotAcceptFocus):
        assert flags & f, f"missing {f}"


def test_tc_ovl_02_transparent_and_click_through(overlay):
    """TC-OVL-02: translucent background and mouse events pass through to apps underneath."""
    assert overlay.testAttribute(Qt.WA_TranslucentBackground)
    assert overlay.testAttribute(Qt.WA_TransparentForMouseEvents)
    assert overlay.testAttribute(Qt.WA_ShowWithoutActivating)


def test_tc_ovl_03_covers_primary_screen(overlay, screen):
    """TC-OVL-03: overlay geometry == primary screen rect."""
    g = overlay.geometry()
    assert (g.x(), g.y(), g.width(), g.height()) == (screen.x, screen.y, screen.width, screen.height)


def test_tc_ovl_04_on_screen_draws_circle(overlay):
    """TC-OVL-04: ON_SCREEN -> circle visible at (x, y), no arrow."""
    overlay.update_sample(sample(GazeState.ON_SCREEN, 812, 401))
    assert overlay.circle_visible
    assert overlay.circle_pos == pytest.approx((812, 401), abs=1)
    assert overlay.arrow is None


def test_tc_ovl_05_circle_follows_samples(overlay):
    """TC-OVL-05: consecutive samples move the circle."""
    overlay.update_sample(sample(GazeState.ON_SCREEN, 100, 100))
    overlay.update_sample(sample(GazeState.ON_SCREEN, 1500, 900))
    assert overlay.circle_pos == pytest.approx((1500, 900), abs=1)


def test_tc_ovl_06_off_screen_draws_edge_arrow(overlay, screen):
    """TC-OVL-06: OFF_SCREEN to the right -> no circle, arrow 24 px inside the right edge."""
    overlay.update_sample(sample(GazeState.OFF_SCREEN, direction=(1.0, 0.0)))
    assert not overlay.circle_visible
    x, y, angle = overlay.arrow
    assert x == pytest.approx(screen.width - 24, abs=1) and y == pytest.approx(screen.height / 2, abs=1)
    assert angle == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("state", [GazeState.EYES_CLOSED, GazeState.NO_FACE])
def test_tc_ovl_07_nothing_drawn_when_eyes_closed_or_no_face(overlay, state):
    """TC-OVL-07: EYES_CLOSED / NO_FACE -> neither circle nor arrow."""
    overlay.update_sample(sample(GazeState.ON_SCREEN, 500, 500))
    overlay.update_sample(sample(state))
    assert not overlay.circle_visible and overlay.arrow is None


def test_tc_ovl_08_edge_hint_can_be_disabled(qtbot, screen):
    """TC-OVL-08: show_edge_hint=False -> looking away shows nothing at all."""
    w = GazeOverlay(screen, OverlaySettings(show_edge_hint=False))
    qtbot.addWidget(w)
    w.update_sample(sample(GazeState.OFF_SCREEN, direction=(-1.0, 0.0)))
    assert w.arrow is None and not w.circle_visible


def test_tc_ovl_09_apply_settings_live(overlay):
    """TC-OVL-09: changing radius/colour in Settings updates the running overlay."""
    overlay.apply_settings(OverlaySettings(circle_radius=30, color="#FF0000", opacity=0.5))
    assert overlay.settings.circle_radius == 30
    assert overlay.settings.color == "#FF0000"


def test_tc_ovl_10_paint_does_not_crash(overlay, qtbot):
    """TC-OVL-10: repainting in every state works (smoke test of paintEvent)."""
    for s in (sample(GazeState.ON_SCREEN, 10, 10), sample(GazeState.OFF_SCREEN, direction=(0, 1)),
              sample(GazeState.NO_FACE)):
        overlay.update_sample(s)
        overlay.repaint()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only extended window styles")
def test_tc_ovl_11_windows_click_through_styles(overlay):
    """TC-OVL-11: on Windows WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW are set."""
    import ctypes
    if not apply_click_through(overlay):
        pytest.skip("no native window handle on the offscreen platform")
    GWL_EXSTYLE = -20
    style = ctypes.windll.user32.GetWindowLongW(int(overlay.winId()), GWL_EXSTYLE)
    for bit in (0x00080000, 0x00000020, 0x00000080):   # LAYERED, TRANSPARENT, TOOLWINDOW
        assert style & bit


def test_tc_ovl_12_drift_turns_circle_amber(overlay):
    """TC-OVL-12: while drift is flagged the circle is drawn amber; otherwise the configured colour."""
    from eyetracker.pipeline import GazeSample as GS
    overlay.update_sample(GS(0.0, GazeState.ON_SCREEN, 500, 500, None, None, None, 0.3, 30.0, True))
    assert overlay.current_color().name().upper() == "#FFB000"
    overlay.update_sample(sample(GazeState.ON_SCREEN, 500, 500))
    assert overlay.current_color().name().upper() == "#FF00FF"
    overlay.repaint()


def test_tc_ovl_13_hard_light_banner(overlay):
    """TC-OVL-13: set_warning shows a small banner at the top centre (painted without error, still
    click-through); None removes it."""
    overlay.set_warning("⚠ Hard light on your face")
    assert overlay.warning
    overlay.update_sample(sample(GazeState.ON_SCREEN, 812, 401))
    img = overlay.grab()
    assert not img.isNull()
    overlay.set_warning(None)
    assert overlay.warning is None
    assert overlay.testAttribute(Qt.WA_TransparentForMouseEvents)


def test_tc_ovl_14_eye_mouse_ring_and_box(overlay):
    """TC-OVL-14: in eye-mouse mode the overlay draws a dwell ring filled to the progress and a box around
    the latched object (both click-through, painted without error); clear_eye_mouse hides both."""
    assert not overlay.eye_mouse_active and overlay.latched_rect is None
    overlay.update_sample(sample(GazeState.ON_SCREEN, 812, 401))
    overlay.set_eye_mouse(0.6, (812, 401), (780, 380, 860, 430))
    assert overlay.eye_mouse_active and overlay.dwell_progress == pytest.approx(0.6)
    assert overlay.dwell_point == (812.0, 401.0) and overlay.latched_rect == (780.0, 380.0, 860.0, 430.0)
    assert not overlay.grab().isNull()
    overlay.set_eye_mouse(1.7, None, None)                  # clamped; no ring point, no box
    assert overlay.dwell_progress == 1.0 and overlay.latched_rect is None
    overlay.repaint()
    overlay.clear_eye_mouse()
    assert not overlay.eye_mouse_active and overlay.dwell_point is None and overlay.latched_rect is None
    assert overlay.testAttribute(Qt.WA_TransparentForMouseEvents)
