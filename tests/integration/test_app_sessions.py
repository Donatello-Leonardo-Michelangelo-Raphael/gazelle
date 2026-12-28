"""TC-SES-*: gaze engines are session-scoped, so the GPU is released on every return to idle.

Drives the real EyeTrackerApp with the camera worker and engines faked out.
"""
import pytest

pytest.importorskip("pytestqt", reason="pytest-qt not installed")
pytest.importorskip("eyetracker.app", reason="app not implemented yet")
from PySide6.QtCore import QObject, Signal  # noqa: E402

import eyetracker.app as appmod  # noqa: E402
from eyetracker.backends.base import BackendChoice, GpuInfo  # noqa: E402
from eyetracker.camera import CameraInfo  # noqa: E402
from eyetracker.config import Settings, save_settings  # noqa: E402

pytestmark = pytest.mark.ui
CAM = CameraInfo(0, "Example HD WebCam")
RTX = GpuInfo("NVIDIA GeForce RTX 4060 Laptop GPU", 4096, "592.27")


class FakeEngine:
    def __init__(self, name):
        self.name = name
        self.feature_names = [f"f{i}" for i in range(19 if name == "mediapipe" else 9)]
        self.closed = False

    def extract(self, frame):  # never called: the worker is fake
        raise AssertionError

    def close(self):
        self.closed = True


class FakeWorker(QObject):
    sample = Signal(object)
    debug_frame = Signal(object, object, object)
    error = Signal(str)
    backend_failed = Signal(str)
    backend_ready = Signal(object)

    def __init__(self, camera_index, engine, parent=None, camera_options=None, exposure_mode="off"):
        super().__init__(parent)
        self.camera_options = camera_options
        self.exposure_mode = exposure_mode
        self.engine = engine
        self.debug_enabled = False
        self.running = False

    def start(self):
        self.running = True

    def stop(self):
        self.running = False


@pytest.fixture
def app(qtbot, monkeypatch, isolated_home):
    engines = []

    def fake_create(name, device="cuda", **kw):
        e = FakeEngine(name)
        e.device = device
        engines.append(e)
        return e

    monkeypatch.setattr(appmod, "create_backend", fake_create)

    class FakeStandby(FakeEngine):
        def __init__(self, engine="l2cs"):
            super().__init__(engine)
            self.activated_with = None
            self.device = "cuda"

        def activate(self, kwargs):
            self.activated_with = kwargs

        def is_alive(self):
            return not self.closed

        def is_standby_ready(self):
            return True

    standbys = []
    monkeypatch.setattr(appmod, "create_standby_engine",
                        lambda engine="l2cs", **kw: standbys.append(FakeStandby(engine)) or standbys[-1])
    monkeypatch.setattr(appmod, "PipelineWorker", FakeWorker)
    monkeypatch.setattr(appmod, "list_cameras", lambda: [CAM])
    monkeypatch.setattr(appmod, "gpu_info", lambda refresh=False: RTX)
    monkeypatch.setattr(appmod, "torch_installed", lambda: True)
    monkeypatch.setattr(appmod.GlobalInputListener, "start", lambda self: None)
    monkeypatch.setattr(appmod.GlobalInputListener, "stop", lambda self: None)
    # every engine has a profile, so tracking starts without calibration
    monkeypatch.setattr(appmod, "load_profile", lambda cam, engine: _profile(engine))
    save_settings(Settings(camera_name=CAM.name, camera_index=0, first_run_complete=True))
    a = appmod.EyeTrackerApp(appmod.QApplication.instance())
    notices = []
    monkeypatch.setattr(a, "_notify", lambda text, *args, **kw: notices.append(text))
    a.engines, a.notices, a.standbys = engines, notices, standbys
    yield a
    a.quit()


class _Prof:
    def __init__(self, engine, screen):
        self.engine, self.screen = engine, screen
        self.ear_threshold, self.classifier, self.off_direction_centroids = 0.18, None, {}

    def matches(self, backend, camera_name, screen, preprocess=None):
        return backend == self.engine


def _profile(engine):
    from eyetracker.geometry import primary_screen_rect
    return _Prof(engine, primary_screen_rect())


def test_tc_ses_01_auto_uses_nvidia_and_esc_frees_it(app):
    """TC-SES-01: Auto + RTX → L2CS on CUDA; Esc closes the engine (GPU child exits)."""
    app.start_tracking()
    assert app.state == "tracking"
    eng = app.engines[-1]
    assert eng.name == "l2cs" and eng.device == "cuda" and not eng.closed
    app._on_escape()
    assert app.state == "idle" and eng.closed and app._backend is None and app.worker is None


@pytest.mark.parametrize("route", ["tray_stop", "calibration_cancel", "calibration_done", "test_done", "debug_close", "quit"])
def test_tc_ses_02_every_route_back_to_idle_closes_the_engine(app, route):
    """TC-SES-02: no matter how a session ends, its engine is closed."""
    if route == "tray_stop":
        app.start_tracking()
        app.stop_tracking()
    elif route in ("calibration_cancel", "calibration_done"):
        app.start_calibration()
        assert app.state == "calibrating"
        if route == "calibration_cancel":
            app.calib_window.cancel()
        else:
            app.calib_window.close_stage()
            app._on_calibrated(None)
    elif route == "test_done":
        app.start_accuracy_test()
        assert app.state == "testing"
        app.test_window.close_stage()
        app._on_test_done(None)
    elif route == "debug_close":
        app.open_debug()
        assert app.worker is not None
        app.debug_view.close()
    elif route == "quit":
        app.start_tracking()
        app.quit()
    assert app.engines and all(e.closed for e in app.engines)
    assert app._backend is None


def test_tc_ses_03_gpu_failure_mid_session_falls_back_and_notifies(app, qtbot):
    """TC-SES-03: the GPU engine dies while tracking → MediaPipe takes over, user is told why."""
    app.start_tracking()
    gpu_engine = app.engines[-1]
    app.worker.backend_failed.emit("The GPU ran out of memory")
    qtbot.waitUntil(lambda: app.state == "tracking" and app.engines[-1].name == "mediapipe", timeout=3000)
    assert gpu_engine.closed
    assert any("NVIDIA engine unavailable" in n and "MediaPipe" in n for n in app.notices)
    # stays on the CPU engine for the rest of the run (no repeated slow GPU retries)
    app._on_escape()
    app.start_tracking()
    assert app.engines[-1].name == "mediapipe"


def test_tc_ses_04_settings_change_allows_gpu_retry(app):
    """TC-SES-04: after a GPU failure, changing the engine setting re-enables the GPU attempt."""
    app._gpu_failed = "boom"
    assert app._session_choice() == BackendChoice("mediapipe", None)
    app._gpu_failed = None
    assert app._session_choice() == BackendChoice("l2cs", "cuda")


def test_tc_ses_05_stale_worker_signals_ignored(app):
    """TC-SES-05: a late failure signal from an already-replaced worker doesn't trigger a fallback."""
    app.start_tracking()
    old = app.worker
    app._on_escape()
    app.start_tracking()
    app._on_backend_failed(old, "late signal")
    assert app.engines[-1].name == "l2cs" and not app.notices


def test_tc_ses_06_tray_shows_engine(app):
    """TC-SES-06: tooltip names the real engine and GPU while it starts."""
    app.start_tracking()
    app._refresh_tray()
    tip = app.tray.toolTip()
    assert "L2CS-Net on RTX 4060 Laptop GPU" in tip and "starting NVIDIA engine" in tip


def test_tc_ses_07_standby_engine_gives_fast_start_and_is_replaced(app, qtbot):
    """TC-SES-07: with a warm standby, a session takes it over (no cold start); after the session the
    used engine is closed (GPU freed) and a fresh standby is prepared."""
    app._ensure_standby()
    assert len(app.standbys) == 1
    first = app.standbys[0]
    app.start_tracking()
    assert app._backend is first and first.activated_with == {"device": "cuda"}
    assert not [e for e in app.engines if e.name == "l2cs"]          # no cold start happened
    app._on_escape()
    assert first.closed
    qtbot.waitUntil(lambda: app._standby is not None, timeout=4000)
    assert app._standby is not first and not app._standby.closed


def test_tc_ses_08_standby_respects_setting_and_cpu_engine(app):
    """TC-SES-08: no standby when it's switched off or when the CPU engine is selected."""
    app.settings.engine_standby = False
    app._ensure_standby()
    assert app._standby is None
    app.settings.engine_standby = True
    app.settings.backend = "mediapipe"
    app._ensure_standby()
    assert app._standby is None
    app.settings.backend = "auto"
    app._ensure_standby()
    assert app._standby is not None
    app.settings.engine_standby = False
    app._ensure_standby()
    assert app._standby is None and app.standbys[-1].closed


def _feed_samples(app, n=12, raw0=(700.0, 300.0)):
    import numpy as np

    from eyetracker.model.onscreen import GazeState
    from eyetracker.pipeline import GazeSample
    t0 = 100.0
    for i in range(n):
        app._on_sample(GazeSample(t0 + i / 30, GazeState.ON_SCREEN, 700, 300, None, raw0, np.zeros(9), 0.3, 30.0,
                                  False, raw0))
    return t0 + n / 30


def test_tc_ses_09_clicks_while_tracking_update_the_corrector(app, monkeypatch):
    """TC-SES-09: an everyday click while tracking teaches the live corrector; while idle it's ignored."""
    from eyetracker.ui import overlay  # noqa: F401
    app._on_global_click(500, 500, 0.0)                     # idle → ignored
    app.start_tracking()
    assert app._corrector is not None and app._click_collector is not None
    dpr = appmod.QApplication.primaryScreen().devicePixelRatio()
    for _ in range(6):                                       # predicted (700, 300) each time; clicked (700, 440)
        t = _feed_samples(app)
        app._on_global_click(700 * dpr, 440 * dpr, t)
    assert app._corrector.n_accepted == 6
    assert app._corrector.offset[1] == pytest.approx(140, abs=5)   # clicks outweigh the calibration prior


def test_tc_ses_10_toggle_off_stops_learning_and_reverts(app):
    """TC-SES-10: switching 'Learn from my clicks' off mid-session stops learning and drops the learned
    correction back to the calibration one; nothing more is recorded."""
    app.start_tracking()
    t = _feed_samples(app)
    dpr = appmod.QApplication.primaryScreen().devicePixelRatio()
    app._on_global_click(700 * dpr, 440 * dpr, t)
    assert app._corrector.n_accepted == 1
    app.set_click_learning(False)
    assert app._click_collector is None and app._click_log is None
    assert app._corrector.n_accepted == 0 and tuple(app._corrector.offset) == tuple(app._corrector.base_offset)
    t = _feed_samples(app)
    app._on_global_click(700 * dpr, 440 * dpr, t)
    assert app._corrector.n_accepted == 0
    app.set_click_learning(True)
    assert app._click_collector is not None


def test_tc_ses_11_setting_off_means_no_learning_at_start(app):
    """TC-SES-11: with the setting off, a new tracking session never records or learns clicks."""
    app.settings.learn_from_clicks = False
    app.start_tracking()
    assert app._click_collector is None and app._click_log is None


def test_tc_ses_12_low_light_notice_once_after_five_seconds(app, monkeypatch):
    """TC-SES-12: when smart exposure sits at a high-gain level (≥ LOW_LIGHT_LEVEL) for 5 s the app suggests
    adding light, once per run; brief dips or normal levels say nothing."""
    from eyetracker.exposure import LOW_LIGHT_LEVEL
    app.start_tracking()
    now = [1000.0]
    monkeypatch.setattr(appmod.time, "monotonic", lambda: now[0])
    app.worker.current_exposure = LOW_LIGHT_LEVEL
    app._check_low_light()
    now[0] += 3.0
    app.worker.current_exposure = LOW_LIGHT_LEVEL - 2                   # light came back: timer resets
    app._check_low_light()
    app.worker.current_exposure = LOW_LIGHT_LEVEL
    app._check_low_light()
    now[0] += 4.0
    app._check_low_light()
    assert not any("dark" in n for n in app.notices)
    now[0] += 1.5
    app._check_low_light()
    now[0] += 60.0
    app._check_low_light()
    assert sum("dark" in n for n in app.notices) == 1


def test_tc_ses_13_quick_reanchor_saves_into_the_profile(app, monkeypatch, screen):
    """TC-SES-13: an applied anchor proposal goes into the profile's corrector (calibration offset dropped,
    posture reference moved); a refit replaces the gaze model and records today's preprocessing."""
    from types import SimpleNamespace as NS
    import numpy as np
    from eyetracker.calibration.quick import QuickProposal
    from eyetracker.model.geometric import GeometricGazeModel
    saved = []
    app.start_tracking()                                    # (with the fixture's profile)
    prof = NS(corrector=None, regressor="old", model_kind="ridge", posture_ref={"face_cy": 0.4}, preprocess="")
    monkeypatch.setattr(appmod, "load_profile", lambda cam, engine: prof)
    monkeypatch.setattr("eyetracker.model.profile.save_profile", lambda p: saved.append(p))
    A = np.array([[1.2, -10.0], [0.9, 30.0]])
    app._save_anchor(QuickProposal("anchor", 5.0, 2.0, 9, anchor=A, posture_ref={"face_cy": 0.55}))
    assert saved and prof.corrector.apply(100.0, 100.0) == (110.0, 120.0)
    assert prof.posture_ref == {"face_cy": 0.55} and prof.corrector.anchor_info["after_deg"] == 2.0
    model = GeometricGazeModel(residual=True)
    app._save_anchor(QuickProposal("refit", 5.0, 2.5, 9, model=model))
    assert prof.regressor is model and prof.model_kind == "geometric+res" and prof.corrector.anchor is None
    from eyetracker.backends.base import backend_preprocess
    assert prof.preprocess == backend_preprocess(app._choice.backend)
    assert any("Re-anchored" in n for n in app.notices)


def test_tc_ses_14_light_change_suggests_a_quick_reanchor(app, monkeypatch):
    """TC-SES-14: the calibration's exposure level is remembered; when tracking settles ≥ 2 levels away
    from it for 8 s the app suggests a quick re-anchor, once per session; similar light says nothing."""
    app.start_tracking()
    app._light_ref = -6.0
    now = [500.0]
    monkeypatch.setattr(appmod.time, "monotonic", lambda: now[0])
    app.worker.current_exposure = -5.0                    # 1 level: fine
    for _ in range(3):
        app._check_light_change()
        now[0] += 5.0
    assert not any("light is quite different" in n for n in app.notices)
    app.worker.current_exposure = -2.0                    # 4 levels brighter-needed (darker room)
    app._check_light_change()
    now[0] += 9.0
    app._check_light_change()
    now[0] += 30.0
    app._check_light_change()
    assert sum("light is quite different" in n for n in app.notices) == 1


def test_tc_ses_15_hard_light_banner_and_popup(app, monkeypatch):
    """TC-SES-15: the worker's hard-light flag drives the overlay banner while tracking, and after 8 s a
    one-time pop-up explaining it; when the light is fixed the banner goes away."""
    app.start_tracking()
    now = [100.0]
    monkeypatch.setattr(appmod.time, "monotonic", lambda: now[0])
    app.worker.hard_light = True
    app._check_hard_light()
    assert app.overlay.warning and "Hard light" in app.overlay.warning
    assert not any("Hard light on your face" in n for n in app.notices)
    for _ in range(3):
        now[0] += 5.0
        app._check_hard_light()
    assert sum("Hard light on your face" in n for n in app.notices) == 1
    app.worker.hard_light = False
    app._check_hard_light()
    assert app.overlay.warning is None


def test_tc_ses_16_hard_light_banner_on_calibration_screen(app):
    """TC-SES-16: during calibration the banner goes to the calibration window (not the overlay)."""
    app.start_calibration()
    app.worker.hard_light = True
    app._check_hard_light()
    assert app.calib_window.light_warning and app.overlay.warning is None
    app.worker.hard_light = False
    app._check_hard_light()
    assert app.calib_window.light_warning is None


def test_tc_ses_17_mirror_measurement_frees_the_camera_and_is_used(app, monkeypatch):
    """TC-SES-17: tray → Measure webcam position stops tracking (camera freed: worker + engine closed),
    opens the mirror window; a saved measurement is stored per camera and handed to the next calibration
    when it matches the camera mode and screen."""
    import numpy as np

    from eyetracker.model.screen_pose import ScreenPose, load_pose, nominal_rotation
    app.start_tracking()
    eng = app.engines[-1]
    monkeypatch.setattr("eyetracker.ui.mirror_window.MirrorCalibrationWindow._open_camera", lambda self: None)
    app.start_mirror_calibration()
    assert app.state == "calibrating" and app.mirror_window is not None
    assert app.worker is None and eng.closed
    s = app.settings
    pose = ScreenPose(nominal_rotation(10), np.array([app._screen_width_mm() / 2, 20.0, 0.0]), 1400.0,
                      (s.camera_width, s.camera_height), app._screen_width_mm(), (app.screen.width, app.screen.height),
                      rms_px=0.5, n_views=6, std_t_mm=1.0, std_rot_deg=0.1)
    win = app.mirror_window
    win.close_stage()
    app._on_mirror_done(pose)
    assert app.state == "idle" and app.mirror_window is None
    assert load_pose(CAM.name) is not None
    assert app._screen_pose(CAM.name) is not None
    assert any("Webcam position saved" in n for n in app.notices)
    s.camera_width, s.camera_height = 640, 480                    # another camera mode: not used
    assert app._screen_pose(CAM.name) is None


def test_tc_ses_18_unigaze_engine_sessions_and_standby(app, qtbot):
    """TC-SES-18: Settings → UniGaze: the standby child is pre-warmed for UniGaze (an L2CS standby is
    replaced), a session takes it over, the tray names the engine, and the profile is UniGaze's own."""
    app._ensure_standby()
    assert app.standbys[-1].name == "l2cs"
    l2cs_sb = app.standbys[-1]
    app.settings.backend = "unigaze"
    app._ensure_standby()
    assert l2cs_sb.closed and app._standby is not None and app._standby.name == "unigaze"
    sb = app._standby
    app.start_tracking()
    assert app._backend is sb and sb.activated_with == {"device": "cuda"}
    assert app._choice.backend == "unigaze"
    assert appmod.engine_label(app._choice, {"gpu": "NVIDIA GeForce RTX 4060 Laptop GPU"}) == "UniGaze on RTX 4060 Laptop GPU"
    app._on_escape()
    assert sb.closed


# ------------------------------------------------------------------ eye-mouse mode (TC-SES-2x)
class FakeEyeMouse:
    """Stands in for control/eye_mouse.EyeMouseController (its real parts are tested in test_eye_mouse.py)."""

    def __init__(self):
        self.radius_px = 45.0
        self.dwell_progress, self.dwell_point = 0.4, (700.0, 300.0)
        self.latched_rect = (650.0, 260.0, 750.0, 340.0)
        self.synthetic_until = -1.0
        self.samples, self.mouse_moves, self.closed = [], 0, False

    def on_sample(self, sample):
        self.samples.append(sample)

    def on_real_mouse_moved(self, *args):
        self.mouse_moves += 1

    def close(self):
        self.closed = True


@pytest.fixture
def em_app(app, monkeypatch):
    """The app with a fake eye-mouse controller; tracking started with wink thresholds in the profile."""
    made = []

    def fake_create(thresholds):
        made.append(FakeEyeMouse())
        made[-1].thresholds = thresholds
        return made[-1]

    monkeypatch.setattr(app, "_create_eye_mouse", fake_create)
    app.made = made
    return app


def _track_with_winks(app):
    app.start_tracking()
    assert app.state == "tracking"
    app._profile.gesture_thresholds = {"closed_l": 0.1, "closed_r": 0.1, "open_l": 0.3, "open_r": 0.3}


def test_tc_ses_20_eye_mouse_toggle_only_while_tracking(em_app):
    """TC-SES-20: Ctrl+Shift+A does nothing while idle; while tracking it enters eye-mouse mode (tray
    tinted, item ticked) and a second Ctrl+Shift+A returns to tracking."""
    app = em_app
    app.toggle_eye_mouse()
    assert app.state == "idle" and not app.made
    assert not app.tray.eye_mouse_action.isEnabled()
    _track_with_winks(app)
    assert app.tray.eye_mouse_action.isEnabled() and not app.tray.eye_mouse_action.isChecked()
    app.toggle_eye_mouse()
    assert app.state == "eye_mouse" and app._eye_mouse is app.made[-1]
    assert app.made[-1].thresholds["closed_l"] == 0.1
    assert app.tray.eye_mouse_action.isChecked() and "Eye mouse on" in app.tray.toolTip()
    assert app.listener.controller.active
    app.toggle_eye_mouse()
    assert app.state == "tracking" and app.made[-1].closed and app._eye_mouse is None
    assert not app.tray.eye_mouse_action.isChecked()


def test_tc_ses_21_esc_ladder(em_app):
    """TC-SES-21: Esc in eye-mouse mode → tracking (camera and engine keep running); Esc again → idle."""
    app = em_app
    _track_with_winks(app)
    eng = app.engines[-1]
    app.toggle_eye_mouse()
    ctrl = app._eye_mouse
    app._on_escape()
    assert app.state == "tracking" and ctrl.closed and not eng.closed and app.worker is not None
    assert app.overlay.latched_rect is None and not app.overlay.eye_mouse_active
    app._on_escape()
    assert app.state == "idle" and eng.closed


def test_tc_ses_22_missing_wink_thresholds_shows_notice(em_app):
    """TC-SES-22: a profile calibrated before the wink step → notice to recalibrate, stays in tracking."""
    app = em_app
    app.start_tracking()
    app.toggle_eye_mouse()
    assert app.state == "tracking" and not app.made
    assert any("Recalibrate to learn your winks" in n for n in app.notices)
    assert not app.tray.eye_mouse_action.isChecked()


def test_tc_ses_23_missing_parts_keep_eye_mouse_unavailable(em_app, monkeypatch):
    """TC-SES-23: if the controller can't be built (a control/ module missing), tracking carries on."""
    app = em_app
    _track_with_winks(app)

    def broken(thresholds):
        raise ImportError("No module named 'eyetracker.control.targets'")

    monkeypatch.setattr(app, "_create_eye_mouse", broken)
    app.toggle_eye_mouse()
    assert app.state == "tracking" and any("isn't available" in n for n in app.notices)


@pytest.mark.parametrize("route", ["tray_stop", "recalibrate", "accuracy_test", "error", "quit"])
def test_tc_ses_24_stopping_clears_eye_mouse(em_app, route):
    """TC-SES-24: however tracking ends, eye-mouse mode ends with it and the finder is closed."""
    app = em_app
    _track_with_winks(app)
    app.toggle_eye_mouse()
    ctrl = app._eye_mouse
    if route == "tray_stop":
        app.stop_tracking()
        assert app.state == "idle"
    elif route == "recalibrate":
        app.start_calibration()
        assert app.state == "calibrating"
    elif route == "accuracy_test":
        app.start_accuracy_test()
        assert app.state == "testing" and app._resume_after_test
    elif route == "error":
        app._error("Camera lost")
    else:
        app.quit()
    assert ctrl.closed and app._eye_mouse is None and app.overlay.latched_rect is None


def test_tc_ses_25_samples_drive_controller_and_overlay(em_app):
    """TC-SES-25: in eye-mouse mode every sample reaches the controller, the gaze circle stays, and the
    overlay shows the dwell ring and the latched box; the drift notice still works."""
    import numpy as np

    from eyetracker.model.onscreen import GazeState
    from eyetracker.pipeline import GazeSample
    app = em_app
    _track_with_winks(app)
    app.toggle_eye_mouse()
    ctrl = app._eye_mouse
    app._on_sample(GazeSample(100.0, GazeState.ON_SCREEN, 700, 300, None, (700.0, 300.0), np.zeros(9), 0.3,
                              30.0, True, (700.0, 300.0)))
    assert len(ctrl.samples) == 1
    assert app.overlay.circle_visible and app.overlay.circle_pos == (700.0, 300.0)
    assert app.overlay.dwell_progress == pytest.approx(0.4) and app.overlay.dwell_point == (700.0, 300.0)
    assert app.overlay.latched_rect == (650.0, 260.0, 750.0, 340.0)
    assert any("You've moved since calibrating" in n for n in app.notices)


def test_tc_ses_26_eye_mouse_clicks_never_feed_click_learning(em_app):
    """TC-SES-26: a click arriving while an injected click may still be echoing is not learned or logged;
    a real click later is."""
    app = em_app
    _track_with_winks(app)
    app.toggle_eye_mouse()
    dpr = appmod.QApplication.primaryScreen().devicePixelRatio()
    t = _feed_samples(app)
    app._eye_mouse.synthetic_until = t + 0.5
    app._on_global_click(700 * dpr, 440 * dpr, t)
    assert app._corrector.n_accepted == 0
    app._eye_mouse.synthetic_until = t - 1.0                # the echo window has passed: a real click
    t = _feed_samples(app)
    app._on_global_click(700 * dpr, 440 * dpr, t)
    assert app._corrector.n_accepted == 1


def test_tc_ses_27_real_mouse_reaches_controller(em_app):
    """TC-SES-27: a real mouse movement reaches the controller in eye-mouse mode only."""
    app = em_app
    _track_with_winks(app)
    app._on_real_mouse_moved(1.0, 2.0, 3.0)                 # tracking only: nothing to do
    app.toggle_eye_mouse()
    app._on_real_mouse_moved(1.0, 2.0, 3.0)
    assert app._eye_mouse.mouse_moves == 1


def test_tc_ses_28_real_eye_mouse_parts_wire_up(app, monkeypatch):
    """TC-SES-28: _create_eye_mouse builds the real controller from control/* (UIA finder faked): the
    profile's wink thresholds + the double-blink setting reach the recogniser, R comes from noise_px."""
    targets = pytest.importorskip("eyetracker.control.targets", reason="control/targets.py not built yet")
    pytest.importorskip("eyetracker.control.gestures", reason="control/gestures.py not built yet")
    pytest.importorskip("eyetracker.control.dwell", reason="control/dwell.py not built yet")

    class NoUIA:
        def __init__(self, *a, **kw):
            self.closed = False

        def find_async(self, x, y, radius, callback):
            callback(None)

        def close(self):
            self.closed = True

    monkeypatch.setattr(targets, "TargetFinder", NoUIA)
    _track_with_winks(app)
    app._profile.noise_px = (12.0, 18.0)
    app.settings.double_blink_gap_s = 0.25
    app.toggle_eye_mouse()
    assert app.state == "eye_mouse"
    ctrl = app._eye_mouse
    from eyetracker.control import os_input
    assert ctrl.input is os_input and isinstance(ctrl.finder, NoUIA)
    assert ctrl.radius_px == pytest.approx(45.0)                 # 3 × mean(12, 18)
    assert ctrl.recogniser.th.double_gap_s == pytest.approx(0.25) and ctrl.recogniser.th.closed_l == 0.1
    finder = ctrl.finder
    app._on_escape()
    assert finder.closed and app.state == "tracking"


def test_tc_ses_29_wink_training_alone_saves_thresholds(app, monkeypatch):
    """TC-SES-29: Tray → Train winks… runs only the wink step (state testing, camera held), then saves the
    new thresholds into the profile and resumes tracking if it was on; cancel saves nothing."""
    from types import SimpleNamespace as NS
    from eyetracker.ui.wink_trainer import WinkTrainerWindow
    prof, saved = NS(gesture_thresholds=None, gesture_report=None), []
    monkeypatch.setattr(appmod, "load_profile", lambda cam, engine: prof)
    monkeypatch.setattr(appmod, "save_profile", lambda p: saved.append(p))
    app.tray.wink_training_requested.emit()
    assert app.state == "testing" and isinstance(app.test_window, WinkTrainerWindow)
    app.test_window.cancel()
    assert app.state == "idle" and not saved
    app.start_wink_training()
    app.test_window.finished.emit({"closed_l": 0.5}, {"ok": True})
    assert saved and prof.gesture_thresholds == {"closed_l": 0.5} and prof.gesture_report == {"ok": True}
    assert app.state == "idle" and app.test_window is None
