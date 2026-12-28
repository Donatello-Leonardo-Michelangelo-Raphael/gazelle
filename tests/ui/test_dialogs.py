"""TC-DLG-*: settings dialog and tray icon.

"""
import pytest

pytest.importorskip("pytestqt", reason="pytest-qt not installed")
pytest.importorskip("PySide6", reason="PySide6 not installed")
pytest.importorskip("eyetracker.ui.settings_dialog", reason="settings dialog not implemented yet")
from eyetracker.camera import CameraInfo  # noqa: E402
from eyetracker.config import Settings  # noqa: E402
from eyetracker.ui.settings_dialog import SettingsDialog  # noqa: E402

pytestmark = pytest.mark.ui

CAMS = [CameraInfo(0, "Example HD WebCam"), CameraInfo(1, "Integrated Camera")]


@pytest.fixture
def dialog(qtbot):
    s = Settings(camera_name="Example HD WebCam", camera_index=0)
    d = SettingsDialog(s, CAMS, preview=False)
    qtbot.addWidget(d)
    return d


def test_tc_dlg_01_unchanged_dialog_returns_same_settings(dialog):
    """TC-DLG-01: open + OK without edits -> identical Settings."""
    assert dialog.result_settings() == Settings(camera_name="Example HD WebCam", camera_index=0)


def test_tc_dlg_02_camera_list_shows_names(dialog):
    """TC-DLG-02: the camera dropdown lists real device names, current one selected."""
    items = [dialog.camera_combo.itemText(i) for i in range(dialog.camera_combo.count())]
    assert items == ["Example HD WebCam", "Integrated Camera"]
    assert dialog.camera_combo.currentText() == "Example HD WebCam"


def test_tc_dlg_03_changing_camera_and_backend(dialog):
    """TC-DLG-03: picking another camera/backend is reflected in result_settings()."""
    dialog.camera_combo.setCurrentIndex(1)
    dialog.backend_combo.setCurrentIndex(dialog.backend_combo.findData("l2cs"))
    out = dialog.result_settings()
    assert out.camera_name == "Integrated Camera" and out.camera_index == 1
    assert out.backend == "l2cs"


def test_tc_dlg_04_circle_and_smoothing_controls(dialog):
    """TC-DLG-04: radius spin box and smoothing slider map to the right fields."""
    dialog.radius_spin.setValue(25)
    dialog.smoothing_slider.setValue(80)          # slider 0..100 -> strength 0..1
    out = dialog.result_settings()
    assert out.overlay.circle_radius == 25
    assert out.smoothing_strength == pytest.approx(0.8)


def test_tc_dlg_05_calibration_needed_hint(qtbot, isolated_home):
    """TC-DLG-05: choosing a camera/backend with no saved profile shows 'Calibration needed'."""
    d = SettingsDialog(Settings(camera_name="Example HD WebCam"), CAMS, preview=False)
    qtbot.addWidget(d)
    d.camera_combo.setCurrentIndex(1)
    assert "calibration needed" in d.profile_status_label.text().lower()


def test_tc_dlg_06_tray_menu_and_states(qtbot):
    """TC-DLG-06: tray menu has every documented action; tooltip reflects the state."""
    tray_mod = pytest.importorskip("eyetracker.ui.tray", reason="tray not implemented yet")
    tray = tray_mod.TrayIcon()
    texts = [t.replace("&", "") for t in tray.menu_action_texts()]
    for expected in ("Start tracking", "Recalibrate…", "Quick re-anchor…", "Train winks…", "Accuracy test…", "Show heatmap…",
                     "Measure webcam position (mirror)…", "Debug view…", "Settings…", "Quit"):
        assert expected in texts
    tray.set_state("tracking", "Example · MediaPipe · 29 fps")
    assert "Tracking" in tray.toolTip() and "29 fps" in tray.toolTip()
    assert "Stop tracking" in [t.replace("&", "") for t in tray.menu_action_texts()]


def test_tc_dlg_07_fits_a_1536x864_screen(dialog):
    """TC-DLG-07: the dialog is short enough for a 1536x864 (125 % scaled 1080p) screen."""
    assert dialog.sizeHint().height() <= 0.85 * 864
    assert dialog.height() <= 0.85 * 864


def test_tc_dlg_08_four_tabs(dialog):
    """TC-DLG-08: settings are split into four tabs."""
    texts = [dialog.tabs.tabText(i).replace("&&", "&") for i in range(dialog.tabs.count())]
    assert texts == ["Camera", "Engine & accuracy", "Circle", "Activation & logging"]


def test_tc_dlg_09_colour_presets(dialog):
    """TC-DLG-09: high-contrast colour presets; picking one changes the circle colour."""
    i = dialog.color_preset_combo.findData("#39FF14")
    assert dialog.color_preset_combo.currentData() == "#FF00FF"
    dialog.color_preset_combo.setCurrentIndex(i)
    dialog._on_color_preset()
    assert dialog.result_settings().overlay.color == "#39FF14"


def test_tc_dlg_10_fast_start_toggle(dialog):
    """TC-DLG-10: the fast-start (standby) checkbox maps to engine_standby."""
    assert dialog.standby_check.isChecked()
    dialog.standby_check.setChecked(False)
    assert dialog.result_settings().engine_standby is False


def test_tc_dlg_11_learn_from_clicks_toggle(dialog):
    """TC-DLG-11: 'Learn from my clicks' is on by default and can be switched off."""
    assert dialog.learn_clicks_check.isChecked()
    dialog.learn_clicks_check.setChecked(False)
    assert dialog.result_settings().learn_from_clicks is False


def test_tc_dlg_12_gaze_model_choice(dialog):
    """TC-DLG-12: Engine tab offers the gaze model; default geometric+res; a change reaches the settings."""
    assert dialog.model_combo.currentData() == "geometric+res"
    dialog.model_combo.setCurrentIndex(dialog.model_combo.findData("ridge"))
    assert dialog.result_settings().gaze_model == "ridge"


def test_tc_dlg_13_wizard_engine_page_keeps_unigaze(qtbot, monkeypatch):
    """TC-DLG-13: the setup wizard offers UniGaze and re-running it keeps a UniGaze choice (it used to fall
    back to Auto, i.e. silently switch to L2CS)."""
    from eyetracker.backends.base import GpuInfo
    from eyetracker.config import Settings
    from eyetracker.ui import setup_wizard as sw
    monkeypatch.setattr(sw, "gpu_info", lambda *a, **k: GpuInfo("NVIDIA GeForce RTX 4060 Laptop GPU", 4096, "592.27"))
    monkeypatch.setattr(sw, "torch_installed", lambda: True)
    s = Settings(backend="unigaze")
    page = sw.BackendPage(s)
    qtbot.addWidget(page)
    assert page.unigaze_radio.isEnabled() and page.unigaze_radio.isChecked()
    assert page.validatePage() and s.backend == "unigaze"
    page.l2cs_radio.setChecked(True)
    page.validatePage()
    assert s.backend == "l2cs"


def test_tc_dlg_14_tray_eye_mouse_item_and_state(qtbot):
    """TC-DLG-14: the tray has a checkable 'Eye mouse (Ctrl+Shift+A)' item, enabled only while tracking;
    the eye_mouse state has its own icon colour and tooltip, and clicking the item asks the app."""
    from eyetracker.ui import tray as tray_mod
    tray = tray_mod.TrayIcon()
    act = tray.eye_mouse_action
    assert "Eye mouse (Ctrl+Shift+A)" in tray.menu_action_texts() and act.isCheckable()
    assert not act.isEnabled()
    tray.set_state("tracking")
    assert act.isEnabled() and not act.isChecked()
    with qtbot.waitSignal(tray.eye_mouse_requested, timeout=1000):
        act.trigger()
    assert not act.isChecked()                              # only the app's set_state ticks it
    tray.set_state("eye_mouse", "Example · 29 fps")
    assert act.isChecked() and "Eye mouse on — Esc to leave" in tray.toolTip()
    assert tray_mod.STATE_COLORS["eye_mouse"] not in (tray_mod.STATE_COLORS["tracking"], tray_mod.STATE_COLORS["idle"])
    assert "Stop tracking" in [t.replace("&", "") for t in tray.menu_action_texts()]
    with qtbot.waitSignal(tray.stop_requested, timeout=1000):
        tray._on_toggle()
    tray.set_state("idle")
    assert not act.isEnabled() and not act.isChecked()


def test_tc_dlg_15_eye_mouse_settings_round_trip(qtbot):
    """TC-DLG-15: the Eye mouse group shows the current values and returns edits."""
    s = Settings(camera_name="Example HD WebCam", camera_index=0, eye_mouse_dwell_s=0.8)
    d = SettingsDialog(s, CAMS, preview=False)
    qtbot.addWidget(d)
    assert d.em_dwell_spin.value() == pytest.approx(0.8) and d.em_gap_spin.value() == pytest.approx(0.3)
    d.em_radius_spin.setValue(4.0)
    d.em_unlatch_s_spin.setValue(1.5)
    d.em_unlatch_mult_spin.setValue(2.5)
    d.em_gap_spin.setValue(0.4)
    r = d.result_settings()
    assert (r.eye_mouse_dwell_s, r.eye_mouse_radius_mult, r.eye_mouse_unlatch_s, r.eye_mouse_unlatch_mult,
            r.double_blink_gap_s) == pytest.approx((0.8, 4.0, 1.5, 2.5, 0.4))
