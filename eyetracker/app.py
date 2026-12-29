"""Application wiring: tray, global hotkeys, pipeline thread, overlay and the state machine.

States: idle ⇄ tracking ⇄ eye_mouse, calibrating, testing.
eye_mouse = tracking + the cursor latches onto what you dwell on and winks click (control/eye_mouse.py);
Ctrl+Shift+A enters it from tracking, Esc (or Ctrl+Shift+A) returns to tracking, a second Esc stops.

Gaze engines are SESSION-SCOPED: one is created when tracking / calibration / the accuracy
test / the debug view starts, and closed on every return to idle. The NVIDIA engine runs in
a child process (backends/remote.py), so closing it frees all GPU memory.
"""
from __future__ import annotations

import logging
import math
import os
import signal
import sys
import time
from datetime import datetime
from logging.handlers import RotatingFileHandler

from PySide6.QtCore import QLockFile, QObject, Qt, QTimer, Slot
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox, QSystemTrayIcon

from eyetracker import __version__
from eyetracker.activation import GlobalInputListener, WiggleDetector
from eyetracker.backends.base import (
    DEEP_BACKENDS, ENGINE_TITLES, BackendChoice, create_backend, create_standby_engine, gpu_info, resolve_backend,
    torch_installed,
)
from eyetracker.camera import CameraInfo, CameraNotFoundError, list_cameras, resolve_camera
from eyetracker.config import Settings, app_data_dir, load_settings, save_settings
from eyetracker.geometry import (
    other_screen_direction, primary_screen_rect, primary_screen_width_cm, px_per_degree,
)
from eyetracker.model.filters import make_filter
from eyetracker.model.onscreen import LABEL_DIRECTIONS
from eyetracker.model.profile import load_profile, save_profile
from eyetracker.pipeline import GazeEngine, PipelineWorker
from eyetracker.recording.gaze_log import GazeLogger, latest_log, load_log, new_log_path
from eyetracker.ui.overlay import GazeOverlay
from eyetracker.ui.tray import TrayIcon

log = logging.getLogger("eyetracker")

TRACKING_STATES = ("tracking", "eye_mouse")     # the camera runs and the gaze circle is shown
EYE_MOUSE_NEEDS_WINKS = ("Recalibrate to learn your winks — the eye mouse needs the new wink step "
                         "(tray → Recalibrate).")


def setup_logging() -> None:
    logs = app_data_dir() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(logs / "app.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    root.addHandler(logging.StreamHandler(sys.stderr))


def engine_label(choice: BackendChoice | None, info: dict | None = None) -> str:
    if choice is None:
        return ""
    if choice.backend == "mediapipe":
        return "MediaPipe (CPU)"
    title = ENGINE_TITLES.get(choice.backend, choice.backend)
    if choice.device == "cuda":
        gpu = (info or {}).get("gpu") or (gpu_info().short_name if gpu_info() else "NVIDIA GPU")
        return f"{title} on {gpu.replace('NVIDIA ', '').replace('GeForce ', '')}"
    return f"{title} (CPU)"


class EyeTrackerApp(QObject):
    def __init__(self, qapp: QApplication):
        super().__init__()
        self.qapp = qapp
        self.settings: Settings = load_settings()
        save_settings(self.settings)            # persists one-time config upgrades (e.g. v1 → v2)
        self.screen = primary_screen_rect()
        self.state = "idle"

        self.tray = TrayIcon()
        self.tray.start_requested.connect(self.start_tracking)
        self.tray.eye_mouse_requested.connect(self.toggle_eye_mouse)
        self.tray.stop_requested.connect(self.stop_tracking)
        self.tray.recalibrate_requested.connect(lambda: self.start_calibration(then_track=False))
        self.tray.accuracy_test_requested.connect(self.start_accuracy_test)
        self.tray.reanchor_requested.connect(lambda: self.start_accuracy_test(reanchor=True))
        self.tray.mirror_requested.connect(self.start_mirror_calibration)
        self.tray.wink_training_requested.connect(self.start_wink_training)
        self.tray.heatmap_requested.connect(self.show_heatmap)
        self.tray.debug_requested.connect(self.open_debug)
        self.tray.settings_requested.connect(self.open_settings)
        self.tray.quit_requested.connect(self.quit)

        self.overlay = GazeOverlay(self.screen, self.settings.overlay)
        self.listener = GlobalInputListener(self._make_detector())
        self.listener.activated.connect(self._on_wiggle)
        self.listener.escape_pressed.connect(self._on_escape)
        self.listener.clicked.connect(self._on_global_click)
        # eye-mouse hooks of the listener (activation.py); tolerated missing until that part lands
        for name, slot in (("eye_mouse_toggle", self.toggle_eye_mouse),
                           ("real_mouse_moved", self._on_real_mouse_moved)):
            sig = getattr(self.listener, name, None)
            if sig is not None and hasattr(sig, "connect"):
                sig.connect(slot)
            else:
                log.info("Input listener has no %s signal: eye-mouse hook not connected", name)

        self.worker: PipelineWorker | None = None
        self._recorder = None                      # SessionRecorder while a calibration / test is recorded
        self._backend = None                       # session-scoped gaze engine
        self._standby = None                       # pre-warmed NVIDIA engine child (CPU only, no GPU memory)
        self._choice: BackendChoice | None = None  # what is actually running
        self._engine_info: dict | None = None      # handshake info from the GPU child
        self._gpu_failed: str | None = None        # once the GPU fails, use MediaPipe until settings change
        self._last_notice: str | None = None
        self.logger: GazeLogger | None = None
        self.calib_window = None
        self.test_window = None
        self.mirror_window = None
        self.debug_view = None
        self._track_after_calibration = False
        self._resume_after_test = False
        self._fps = 0.0
        self._drift_notified = False
        self._dark_since: float | None = None      # low-light notice (camera gain high for a while)
        self._dark_notified = False
        self._light_ref: float | None = None       # profile.exposure_ref of the running tracking session
        self._light_off_since: float | None = None
        self._light_notified = False
        self._hard_since: float | None = None      # hard-light pop-up (direct sun) while tracking
        self._hard_notified = False
        self._camera: CameraInfo | None = None
        self._click_collector = None             # ClickCollector while tracking
        self._click_log = None                   # ClickLog while tracking
        self._corrector = None                   # live GazeCorrector of the current tracking session
        self._profile = None                     # profile of the running tracking session
        self._eye_mouse = None                   # EyeMouseController while state == "eye_mouse"
        self._synthetic_until = -math.inf        # monotonic time until which pointer events may be our own

        self._status_timer = QTimer(self)
        self._status_timer.setInterval(1000)
        self._status_timer.timeout.connect(self._refresh_tray)

    # ================================================================== lifecycle
    def start(self) -> None:
        self.tray.show()
        self.listener.start()
        self._status_timer.start()
        QTimer.singleShot(1500, self._ensure_standby)
        if not self.settings.first_run_complete or not self.settings.camera_name:
            QTimer.singleShot(200, self.run_wizard)
        else:
            self.tray.showMessage("Gazelle", "Hold Ctrl and wiggle the mouse to start tracking. Esc stops.",
                                  QSystemTrayIcon.Information, 4000)

    def quit(self) -> None:
        self._close_eye_mouse()
        self._stop_click_learning()
        self._quitting = True                 # pending timers must not start a new standby engine
        self._end_session()
        self._drop_standby()
        self._close_logger()
        for w in (self.calib_window, self.test_window, self.mirror_window, self.debug_view):
            if w is not None:
                w.close()
        self.overlay.hide()
        self.listener.stop()
        self.tray.hide()
        self.qapp.quit()

    # ================================================================== helpers
    def _make_detector(self) -> WiggleDetector:
        a = self.settings.activation
        return WiggleDetector(a.min_reversals, a.min_px, a.window_ms, a.cooldown_ms)

    def _px_per_deg(self) -> float:
        width_cm = self.settings.screen_width_cm or primary_screen_width_cm()
        return px_per_degree(self.screen.width, width_cm, self.settings.viewing_distance_cm)

    def _screen_width_mm(self) -> float:
        return 10.0 * (self.settings.screen_width_cm or primary_screen_width_cm())

    def _notify(self, text: str, icon=QSystemTrayIcon.Information, ms: int = 5000) -> None:
        log.info("Notice: %s", text)
        self.tray.showMessage("Gazelle", text, icon, ms)

    def _is_tracking_state(self) -> bool:
        """Tracking with or without the eye mouse: camera on, gaze circle shown, checks running."""
        return self.state in TRACKING_STATES

    def _set_state(self, state: str, detail: str = "") -> None:
        if state != "eye_mouse":
            self._close_eye_mouse()
        self.state = state
        self.listener.set_active(state != "idle")
        self._refresh_tray(detail)

    def _refresh_tray(self, detail: str = "") -> None:
        if not detail and self._is_tracking_state() and self._camera is not None:
            if self._fps > 0:
                status = f"{self._fps:.0f} fps"
            elif self._choice is not None and self._choice.device == "cuda" and self._engine_info is None:
                status = "starting NVIDIA engine…"
            else:
                status = "starting camera…"
            detail = f"{self._camera.name} · {engine_label(self._choice, self._engine_info)} · {status}"
            if self._corrector is not None and self._click_collector is not None and self._corrector.n_accepted:
                detail += f" · {self._corrector.n_accepted} clicks learned"
        if self.state != "error" or detail:
            self.tray.set_state(self.state, detail)

    def _error(self, message: str) -> None:
        log.error(message)
        self._close_eye_mouse()
        self._end_session()
        for w in (self.calib_window, self.test_window):
            if w is not None:
                w.close_stage()
        self.calib_window = self.test_window = None
        self.overlay.hide()
        self._close_logger()
        self.state = "idle"
        self.listener.set_active(False)
        self.tray.set_state("error", message.splitlines()[0][:100])
        self.tray.showMessage("Gazelle: problem", message, QSystemTrayIcon.Critical, 8000)

    def _resolve_camera(self) -> CameraInfo | None:
        try:
            cam = resolve_camera(list_cameras(), self.settings.camera_name, self.settings.camera_index)
        except CameraNotFoundError as exc:
            self._error(f"{exc}\nChoose a camera in Settings.")
            return None
        if cam.index != self.settings.camera_index or cam.name != self.settings.camera_name:
            self.settings.camera_index, self.settings.camera_name = cam.index, cam.name
            save_settings(self.settings)
        self._camera = cam
        return cam

    def _label_directions(self) -> dict:
        dirs = dict(LABEL_DIRECTIONS)
        other = other_screen_direction()
        if other is not None:
            dirs["off_monitor"] = other
        return dirs

    # ------------------------------------------------------------------ engine (session-scoped)
    def _session_choice(self) -> BackendChoice:
        """Which engine this session will use (Auto/explicit + fallback rules)."""
        choice = resolve_backend(self.settings.backend, self.settings.device, gpu_info(), torch_installed())
        if choice.backend in DEEP_BACKENDS and choice.device == "cuda" and self._gpu_failed:
            return BackendChoice("mediapipe", None)
        if choice.notice and choice.notice != self._last_notice:
            self._last_notice = choice.notice
            self._notify(choice.notice, QSystemTrayIcon.Warning)
        return choice

    # ------------------------------------------------------------------ standby (fast NVIDIA start)
    def _standby_engine(self) -> str | None:
        """The deep engine a standby child should pre-warm for the current settings, or None."""
        if not self.settings.engine_standby or self._gpu_failed:
            return None
        choice = resolve_backend(self.settings.backend, self.settings.device, gpu_info(), torch_installed())
        return choice.backend if choice.backend in DEEP_BACKENDS and choice.device == "cuda" else None

    def _wants_standby(self) -> bool:
        return self._standby_engine() is not None

    def _ensure_standby(self) -> None:
        """Keep one pre-warmed engine child ready while idle (torch + MediaPipe loaded, GPU untouched)."""
        if getattr(self, "_quitting", False):
            return
        engine = self._standby_engine()
        if self._standby is not None and (not self._standby.is_alive()
                                          or getattr(self._standby, "name", "l2cs") != engine):
            self._drop_standby()                       # dead, or warmed for the other engine
        if self._standby is None and self._backend is None and engine is not None:
            try:
                self._standby = create_standby_engine(engine=engine)
                log.info("Standby NVIDIA engine starting (CPU only, no GPU memory)")
            except Exception as exc:  # noqa: BLE001 - standby is only an optimisation
                log.warning("Could not start the standby engine: %s", exc)
                self._standby = None
        elif self._standby is not None and not self._wants_standby():
            self._drop_standby()

    def _drop_standby(self) -> None:
        if self._standby is not None:
            self._standby.close()
            self._standby = None

    def _take_standby(self, choice: BackendChoice):
        """Hand the warm child to this session; it now loads the model onto the GPU (~1 s)."""
        sb, self._standby = self._standby, None
        if (sb is None or choice.backend not in DEEP_BACKENDS or choice.device != "cuda" or not sb.is_alive()
                or getattr(sb, "name", "l2cs") != choice.backend):
            if sb is not None:
                sb.close()
            return None
        sb.activate({"device": "cuda"})
        log.info("Using the standby NVIDIA engine (%s)", "warm" if sb.is_standby_ready() else "still warming up")
        return sb

    def _open_backend(self, choice: BackendChoice):
        """Start a fresh engine for this session (ending any previous session first)."""
        self._end_session()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self._backend = self._take_standby(choice) or create_backend(choice.backend,
                                                                          device=choice.device or "cuda")
        except Exception as exc:  # noqa: BLE001 - surface any failure
            self._backend = None
            if choice.backend in DEEP_BACKENDS:
                return self._fall_back_to_cpu(str(exc), restart=False)
            self._error(f"The {choice.backend} gaze engine could not start:\n{exc}")
            return None
        finally:
            QApplication.restoreOverrideCursor()
        self._choice, self._engine_info = choice, None
        log.info("Session engine: %s", engine_label(choice))
        return self._backend

    def _fall_back_to_cpu(self, reason: str, restart: bool):
        self._gpu_failed = reason
        self._drop_standby()
        self._notify(f"NVIDIA engine unavailable ({reason.splitlines()[0]}). Switched to MediaPipe (CPU).",
                     QSystemTrayIcon.Warning, 7000)
        if restart:
            return None
        return self._open_backend(BackendChoice("mediapipe", None))

    def _remember_exposure(self, worker) -> None:
        """Smart exposure: start the next session from the exposure that suited this one's lighting."""
        value = getattr(worker, "current_exposure", None)
        if self.settings.camera_smart_exposure and value is not None and value != self.settings.camera_exposure:
            self.settings.camera_exposure = float(value)
            save_settings(self.settings)

    # ------------------------------------------------------------------ session recordings (local only)
    def _start_recording(self, kind: str, cam, labeler) -> None:
        """Record this calibration / accuracy test (face crops + labels) if the setting is on. Never blocks."""
        self._stop_recording(keep=False)
        if not self.settings.record_sessions or self.worker is None:
            return
        try:
            from eyetracker import __version__
            from eyetracker.recording.recorder import SessionRecorder
            from eyetracker.recording.session import SessionMeta, new_session_dir
            dpr = QApplication.primaryScreen().devicePixelRatio() if QApplication.primaryScreen() else 1.0
            backend = self._backend
            meta = SessionMeta(
                kind=kind, app_version=__version__, camera_name=cam.name,
                requested_resolution=(self.settings.camera_width, self.settings.camera_height),
                exposure={"smart": self.settings.camera_smart_exposure, "start": self.settings.camera_exposure},
                screen={"x": self.screen.x, "y": self.screen.y, "width": self.screen.width,
                        "height": self.screen.height},
                dpr=float(dpr), backend=self._choice.backend if self._choice else "",
                extra={"px_per_deg": self._px_per_deg(),
                       "screen_width_cm": self.settings.screen_width_cm or primary_screen_width_cm(),
                       "viewing_distance_cm": self.settings.viewing_distance_cm,
                       "feature_names": list(getattr(backend, "feature_names", []) or [])})
            self._recorder = SessionRecorder(new_session_dir(kind), meta, labeler=labeler)
            self.worker.recorder = self._recorder
        except Exception as exc:  # noqa: BLE001 - recording is optional; never break calibration
            log.warning("Session recording not started: %s", exc)
            self._recorder = None

    def _stop_recording(self, keep: bool = True, segments: list | None = None) -> None:
        rec, self._recorder = getattr(self, "_recorder", None), None
        if rec is None:
            return
        if self.worker is not None and getattr(self.worker, "recorder", None) is rec:
            self.worker.recorder = None
        if segments:
            rec.meta.extra = {**(rec.meta.extra or {}), "segments": segments}
        try:
            rec.close(keep=keep)
        except Exception as exc:  # noqa: BLE001
            log.warning("Session recording could not be finished: %s", exc)

    def _end_session(self) -> None:
        """Stop the worker, then close the engine: the GPU child process exits → GPU memory freed."""
        self._stop_recording(keep=True)
        if self.worker is not None:
            self._remember_exposure(self.worker)
            self.worker.stop()
            self.worker.deleteLater()
            self.worker = None
        if self._backend is not None:
            self._backend.close()
            self._backend = None
            log.info("Session engine closed")
            QTimer.singleShot(2000, self._ensure_standby)   # get the next fast start ready, GPU stays empty
        self._engine_info = None

    def _end_session_if_unused(self) -> None:
        if self.debug_view is None and self.state in ("idle", "error"):
            self._end_session()

    def _start_worker(self, camera_index: int, engine: GazeEngine, exposure_mode: str = "continuous",
                      background_ref=None) -> None:
        """exposure_mode: smart exposure behaviour (eyetracker/exposure.py). "settle" = adjust for the first
        few seconds, then hold still (calibration, accuracy test); "continuous" = keep following the light."""
        if self.worker is not None:
            self._remember_exposure(self.worker)
            self.worker.stop()
            self.worker.deleteLater()
        self._fps = 0.0
        from eyetracker.camera import camera_kwargs
        w = PipelineWorker(camera_index, engine, camera_options=camera_kwargs(self.settings),
                           exposure_mode=exposure_mode if self.settings.camera_smart_exposure else "off")
        # Bound slots of this QObject (lives in the UI thread) → queued, run on the UI thread.
        # (Lambdas could run directly in the worker thread.) sender() identifies stale workers.
        w.background_ref = background_ref               # camera-moved check while tracking (camera_motion.py)
        w.sample.connect(self._on_sample)
        w.error.connect(self._on_worker_error)
        w.backend_failed.connect(self._on_worker_backend_failed)
        w.backend_ready.connect(self._on_worker_backend_ready)
        if self.debug_view is not None:
            w.debug_enabled = True
            w.debug_frame.connect(self.debug_view.on_frame)
        w.start()
        self.worker = w

    @Slot(str)
    def _on_worker_error(self, message: str) -> None:
        if self.sender() is self.worker:
            self._error(message)

    @Slot(str)
    def _on_worker_backend_failed(self, message: str) -> None:
        self._on_backend_failed(self.sender(), message)

    @Slot(object)
    def _on_worker_backend_ready(self, info) -> None:
        self._on_backend_ready(self.sender(), info)

    def _on_backend_ready(self, worker, info: dict) -> None:
        if worker is self.worker:
            self._engine_info = info
            self._refresh_tray()

    def _on_backend_failed(self, worker, message: str) -> None:
        """The engine died mid-session (GPU error, OOM, crash): fall back and restart the same activity."""
        if worker is not self.worker:
            return
        if self._choice is None or self._choice.backend not in DEEP_BACKENDS:
            self._error(f"The gaze engine failed:\n{message}")
            return
        activity = self.state
        debug_open = self.debug_view is not None
        self._end_session()
        for w in (self.calib_window, self.test_window):
            if w is not None:
                w.close_stage()
        self.calib_window = self.test_window = None
        self.overlay.hide()
        self._close_logger()
        self._set_state("idle")
        self._fall_back_to_cpu(message, restart=True)
        if activity in TRACKING_STATES:
            QTimer.singleShot(200, self.start_tracking)
        elif activity == "calibrating":
            QTimer.singleShot(200, lambda: self.start_calibration(self._track_after_calibration))
        elif activity == "testing":
            QTimer.singleShot(200, self.start_accuracy_test)
        elif debug_open:
            self.debug_view.close()
            QTimer.singleShot(200, self.open_debug)

    def _close_logger(self) -> None:
        if self.logger is not None:
            self.logger.close()
            self.logger = None

    def _on_sample(self, sample) -> None:
        self._fps = sample.fps
        self._check_low_light()
        self._check_light_change()
        self._check_hard_light()
        self._check_camera_moved()
        if self._click_collector is not None:
            self._feed_click_learning(sample)
        if self._is_tracking_state():
            if sample.drift and not self._drift_notified:
                self._drift_notified = True
                self._notify("You've moved since calibrating (the circle turns amber). Tray → Quick re-anchor: "
                             "its start screen shows how to sit as you did when calibrating (all green), then "
                             "15 s of dots fix the rest.", QSystemTrayIcon.Warning, 8000)
            if self._eye_mouse is not None:
                self._eye_mouse_sample(sample)
            self.overlay.update_sample(sample)
            if self.logger is not None:
                self.logger.write(sample)
        if self.calib_window is not None:
            self.calib_window.on_sample(sample)
        if self.test_window is not None:
            self.test_window.on_sample(sample)

    def _check_light_change(self) -> None:
        """Once per tracking session: if smart exposure has settled ≥ LIGHT_CHANGE_LEVELS away from the
        level the profile was calibrated at (each level ≈ 1.5-2× the light), suggest a quick re-anchor:
        a calibration made in different light can be several degrees off."""
        from eyetracker.exposure import LIGHT_CHANGE_LEVELS
        ref = self._light_ref
        level = getattr(self.worker, "current_exposure", None) if self.worker is not None else None
        if self._light_notified or not self._is_tracking_state() or ref is None or level is None:
            return
        if abs(level - ref) < LIGHT_CHANGE_LEVELS:
            self._light_off_since = None
            return
        now = time.monotonic()
        if self._light_off_since is None:
            self._light_off_since = now
        elif now - self._light_off_since >= 8.0:
            self._light_notified = True
            self._notify("The light is quite different from when you calibrated. If the circle is off, "
                         "use tray → Quick re-anchor (15 s).", QSystemTrayIcon.Information, 8000)

    def _check_hard_light(self) -> None:
        """Direct sun / hard shadows on the face (lighting.py): a live amber banner on the calibration and
        accuracy-test screens and on the tracking overlay while it lasts, plus one pop-up per tracking
        session once it has lasted 8 s. Hard light can cost several degrees."""
        from eyetracker.lighting import WARNING_LONG, WARNING_SHORT
        hard = bool(getattr(self.worker, "hard_light", False)) if self.worker is not None else False
        text = WARNING_SHORT if hard else None
        level = getattr(self.worker, "current_exposure", None) if self.worker is not None else None
        for w in (self.calib_window, self.test_window):
            if w is not None:
                w.set_light_warning(text)
                w.exposure_level = level
        self.overlay.set_warning(text if self._is_tracking_state() else None)
        if not hard or not self._is_tracking_state():
            self._hard_since = None
            return
        now = time.monotonic()
        if self._hard_since is None:
            self._hard_since = now
        elif not self._hard_notified and now - self._hard_since >= 8.0:
            self._hard_notified = True
            self._notify(WARNING_LONG, QSystemTrayIcon.Warning, 9000)

    def _check_camera_moved(self) -> None:
        """Once per tracking session: the room behind you has shifted in the picture since calibrating, so
        the laptop / webcam moved (camera_motion.py). Your head-to-camera position is what the calibration
        knows: getting back into it (the accuracy test / re-anchor screens show how) or re-anchoring fixes it."""
        if not self._is_tracking_state() or getattr(self, "_camera_notified", True) or self.worker is None:
            return
        if not getattr(self.worker, "camera_moved", False):
            return
        self._camera_notified = True
        self._notify("The camera seems to have moved since you calibrated (the room behind you shifted). "
                     "Tray → Quick re-anchor: its start screen shows how to sit as you did when calibrating, "
                     "then 15 s of dots fix the rest.", QSystemTrayIcon.Warning, 9000)

    def _check_click_misses(self) -> None:
        """Once per tracking session: recent clicks keep missing in the same direction (corrector)."""
        if getattr(self, "_miss_notified", True) or self._corrector is None:
            return
        miss = self._corrector.move_suspected()
        if miss is None:
            return
        self._miss_notified = True
        deg = math.hypot(float(miss[0]), float(miss[1])) / self._px_per_deg()
        log.info("Clicks keep missing the same way: %.1f° (%+.0f, %+.0f px)", deg, miss[0], miss[1])
        self._notify(f"Your last clicks were about {deg:.0f}° from where the tracker thought you looked, all "
                     "in the same direction: you or the camera have probably moved. Tray → Quick re-anchor (15 s).",
                     QSystemTrayIcon.Warning, 9000)

    def _check_low_light(self) -> None:
        """Once per app run: tell the user to add light when smart exposure has had to use a lot of gain
        for a while. Gain amplifies sensor noise, which makes the gaze estimate less accurate."""
        from eyetracker.exposure import LOW_LIGHT_LEVEL
        level = getattr(self.worker, "current_exposure", None) if self.worker is not None else None
        if self._dark_notified or level is None or level < LOW_LIGHT_LEVEL:
            self._dark_since = None
            return
        now = time.monotonic()
        if self._dark_since is None:
            self._dark_since = now
        elif now - self._dark_since >= 5.0:
            self._dark_notified = True
            self._notify("It's quite dark: the camera is boosting its gain, which adds noise and costs "
                         "accuracy. A light in front of you (not behind) helps most.", QSystemTrayIcon.Warning, 8000)

    # ================================================================== activation
    def _on_wiggle(self) -> None:
        if self.state == "idle":
            self.start_tracking()

    def _on_escape(self) -> None:
        if self.state == "eye_mouse":
            self.leave_eye_mouse()                # one Esc: back to the plain gaze circle
        elif self.state == "tracking":
            self.stop_tracking()
        elif self.state == "calibrating" and self.calib_window is not None:
            self.calib_window.cancel()
        elif self.state == "testing" and self.test_window is not None:
            self.test_window.cancel()
        elif self.state == "calibrating" and self.mirror_window is not None:
            self.mirror_window.cancel()

    # ================================================================== tracking
    def start_tracking(self) -> None:
        if self.state not in ("idle", "error"):
            return
        self.state = "idle"
        cam = self._resolve_camera()
        if cam is None:
            return
        choice = self._session_choice()
        if self._needs_calibration(cam, choice.backend):
            return
        backend = self._open_backend(choice)
        if backend is None:
            return
        engine_name = self._choice.backend               # may differ if the GPU failed to start
        if self._needs_calibration(cam, engine_name):
            self._end_session()
            return
        profile = load_profile(cam.name, engine_name)
        self._profile = profile
        self._corrector = self._session_corrector(profile)
        self._light_ref = getattr(profile, "exposure_ref", None)
        self._light_off_since, self._light_notified = None, False
        self._hard_since, self._hard_notified = None, False
        engine = GazeEngine(backend, profile, self.screen,
                            point_filter=make_filter(self.settings.smoothing, self.settings.smoothing_strength,
                                                   noise_px=getattr(profile, "noise_px", None)),
                            label_directions=self._label_directions(), corrector=self._corrector)
        self._start_worker(cam.index, engine, background_ref=getattr(profile, "background_ref", None))
        self._camera_notified = False
        self._miss_notified = False
        self._drift_notified = False
        self._start_click_learning(cam.name, engine_name)
        self.overlay.apply_settings(self.settings.overlay)
        self.overlay.show()
        if self.settings.logging_enabled:
            self.logger = GazeLogger(new_log_path(), engine_name)
        self._set_state("tracking")
        log.info("Tracking started (%s, %s)", cam.name, engine_label(self._choice))

    # ------------------------------------------------------------------ learning from clicks
    def _session_corrector(self, profile):
        """Each session starts from the calibration click step's correction (a fresh copy)."""
        import copy
        from eyetracker.model.corrector import GazeCorrector
        base = getattr(profile, "corrector", None)
        c = copy.deepcopy(base) if base is not None else GazeCorrector(self.screen.width, self.screen.height,
                                                                       self._px_per_deg())
        c.pairs = []
        c.offset = c.base_offset.copy()
        c.affine = None
        return c

    def _start_click_learning(self, camera_name: str, engine_name: str) -> None:
        if not self.settings.learn_from_clicks:
            self._click_collector = self._click_log = None
            return
        from eyetracker.model.profile import clicks_path
        from eyetracker.recording.click_log import ClickLog
        from eyetracker.recording.pointer_labels import PointerLabeler
        gate = self._corrector.would_accept if self._corrector is not None else None
        self._click_collector = PointerLabeler(gate=gate, bounds=(self.screen.x, self.screen.y,
                                                                  self.screen.width, self.screen.height))
        self._click_log = ClickLog(clicks_path(camera_name, engine_name), session=int(datetime.now().timestamp()))
        self._wire_pointer_feed()
        self._pointer_geo = None
        self.listener.pointer_events_enabled = True

    def _wire_pointer_feed(self) -> None:
        """Connect the listener's pointer feed once (it only emits while pointer_events_enabled)."""
        if getattr(self, "_pointer_wired", False):
            return
        self.listener.pointer_moved.connect(self._on_pointer_move)
        self.listener.left_button.connect(self._on_pointer_button)
        self.listener.key_activity.connect(self._on_key_activity)
        self._pointer_wired = True

    def _feed_click_learning(self, sample) -> None:
        """Every gaze sample goes to the pointer labeler; weak labels (movement ends, slow motion, drags)
        are only LOGGED for now, never learned from."""
        from eyetracker.model.onscreen import GazeState
        usable = (sample.state not in (GazeState.NO_FACE, GazeState.EYES_CLOSED) and sample.raw0 is not None
                  and not getattr(sample, "blink", False))          # blink frames: gaze numbers are off
        lab = self._click_collector
        lab.add(sample.t, sample.features, sample.raw0, usable, ear=sample.eye_openness,
                on_screen=sample.state is GazeState.ON_SCREEN)
        if not self._is_tracking_state():
            return
        for w in lab.poll(sample.t):
            if self._click_log is not None:
                self._click_log.add(w, w.accepted)

    def _to_logical(self, x_phys: float, y_phys: float) -> tuple[float, float]:
        from eyetracker.recording.click_log import physical_to_logical
        if getattr(self, "_pointer_geo", None) is None:       # cached per session (moves arrive at mouse rate)
            scr = QApplication.primaryScreen()
            g = scr.geometry()
            self._pointer_geo = (g.x(), g.y(), scr.devicePixelRatio())
        return physical_to_logical(x_phys, y_phys, *self._pointer_geo)

    def _on_pointer_move(self, x_phys: float, y_phys: float, t: float) -> None:
        if self._is_tracking_state() and self._click_collector is not None and not self._synthetic_recent(t):
            self._click_collector.on_move(t, *self._to_logical(x_phys, y_phys))

    def _on_pointer_button(self, pressed: bool, t: float) -> None:
        if self._is_tracking_state() and self._click_collector is not None and not self._synthetic_recent(t):
            self._click_collector.on_button(t, pressed)

    def _on_key_activity(self, t: float) -> None:
        """Typing flag only: the time of a key press, never which key."""
        if self._click_collector is not None:
            self._click_collector.on_key(t)

    def set_click_learning(self, enabled: bool) -> None:
        """Settings toggle while tracking: on → start learning now; off → stop learning and drop back
        to the calibration-only correction (nothing more is recorded)."""
        self.settings.learn_from_clicks = enabled
        if not self._is_tracking_state() or self._camera is None or self._choice is None:
            return
        if enabled:
            self._start_click_learning(self._camera.name, self._choice.backend)
        else:
            self._stop_click_learning()
            if self._corrector is not None:
                self._corrector.pairs = []
                self._corrector.offset = self._corrector.base_offset.copy()
                self._corrector.affine = None

    def _stop_click_learning(self) -> None:
        if self._click_log is not None:
            self._click_log.flush()
        self._click_collector = self._click_log = None
        self.listener.pointer_events_enabled = False

    def _on_global_click(self, x_phys: float, y_phys: float, t: float) -> None:
        """Everyday click while tracking: you're almost always looking at what you click."""
        if not self._is_tracking_state() or self._click_collector is None or self._corrector is None:
            return
        if self._synthetic_recent(t):
            log.debug("Click ignored for learning: the eye mouse just clicked")
            return                                   # belt and braces: the listener drops injected clicks too
        self._pointer_geo = None                     # re-read the screen geometry / DPR at every click
        x, y = self._to_logical(x_phys, y_phys)
        if not self.screen.contains(x, y):
            return                                   # click on another monitor
        lab = self._click_collector
        s = lab.label_click(t, (x, y)) if hasattr(lab, "label_click") else lab.label(t, (x, y))
        if s is None or s.pred[0] != s.pred[0]:      # no usable gaze just before the click (or NaN)
            return
        accepted = self._corrector.add(s.pred, s.click, t)
        if self._click_log is not None:
            self._click_log.add(s, accepted)
        if not accepted:
            self._check_click_misses()

    def _needs_calibration(self, cam: CameraInfo, engine_name: str) -> bool:
        from eyetracker.backends.base import backend_preprocess
        profile = load_profile(cam.name, engine_name)
        prep = backend_preprocess(engine_name)
        if profile is not None and profile.matches(engine_name, cam.name, self.screen, prep):
            return False
        label = "MediaPipe" if engine_name == "mediapipe" else "the NVIDIA engine"
        if profile is not None and profile.matches(engine_name, cam.name, self.screen):
            self._notify(f"The image processing of {label} was improved (sharper, steadier gaze). "
                         "Please calibrate once more (about 3½ minutes).")
        else:
            self._notify(f"No calibration for this camera with {label} yet. Let's calibrate first.")
        QTimer.singleShot(0, lambda: self.start_calibration(then_track=True))
        return True

    def stop_tracking(self) -> None:
        if not self._is_tracking_state():
            return
        self._close_eye_mouse()
        self._stop_click_learning()
        self.overlay.hide()
        self._close_logger()
        self._set_state("idle")
        self._end_session_if_unused()
        self._profile = None
        log.info("Tracking stopped")

    # ================================================================== eye mouse
    def toggle_eye_mouse(self) -> None:
        """Ctrl+Shift+A / tray: tracking → eye mouse → tracking. Ignored in any other state."""
        if self.state == "tracking":
            self.enter_eye_mouse()
        elif self.state == "eye_mouse":
            self.leave_eye_mouse()

    def enter_eye_mouse(self) -> None:
        if self.state != "tracking":
            return
        thresholds = getattr(self._profile, "gesture_thresholds", None)
        if not thresholds:
            self._notify(EYE_MOUSE_NEEDS_WINKS, QSystemTrayIcon.Warning, 7000)
            self._refresh_tray()                      # un-tick the tray item
            return
        try:
            ctrl = self._create_eye_mouse(thresholds)
        except Exception as exc:  # noqa: BLE001 - missing parts / UIA failure: stay in plain tracking
            log.warning("Eye mouse unavailable: %s", exc, exc_info=not isinstance(exc, ImportError))
            self._notify(f"The eye mouse isn't available: {exc}", QSystemTrayIcon.Warning, 7000)
            self._refresh_tray()
            return
        self._eye_mouse = ctrl
        self._set_state("eye_mouse")
        log.info("Eye mouse on (vicinity R = %.0f px, latch after %.2f s)", getattr(ctrl, "radius_px", 0.0),
                 self.settings.eye_mouse_dwell_s)

    def leave_eye_mouse(self) -> None:
        if self.state == "eye_mouse":
            self._set_state("tracking")               # _set_state closes the controller
            log.info("Eye mouse off: back to tracking")

    def _close_eye_mouse(self) -> None:
        ctrl, self._eye_mouse = self._eye_mouse, None
        if ctrl is None:
            return
        self._synthetic_until = max(self._synthetic_until, getattr(ctrl, "synthetic_until", -math.inf))
        try:
            ctrl.close()
        finally:
            self.overlay.clear_eye_mouse()

    def _eye_mouse_radius(self) -> float:
        """Vicinity R = clamp(radius_mult × the calibration's fixation noise, 25, 120) logical px."""
        from eyetracker.control.dwell import latch_radius_px
        return float(latch_radius_px(getattr(self._profile, "noise_px", None), self.settings.eye_mouse_radius_mult))

    def _create_eye_mouse(self, thresholds: dict):
        """Build the controller from the real parts (control/*). Raises ImportError while a part is missing.
        Tests replace this method to inject fakes."""
        import dataclasses
        from eyetracker.control import os_input
        from eyetracker.control.dwell import DwellDetector
        from eyetracker.control.eye_mouse import EyeMouseController
        from eyetracker.control.gestures import GestureRecognizer, GestureThresholds
        from eyetracker.control.targets import TargetFinder
        scr = QApplication.primaryScreen()
        if scr is not None and hasattr(os_input, "set_screen"):     # logical → physical px for SendInput
            g = scr.geometry()
            os_input.set_screen(g.x(), g.y(), scr.devicePixelRatio())
        th = GestureThresholds.from_dict(thresholds)
        if hasattr(th, "double_gap_s"):
            th = dataclasses.replace(th, double_gap_s=self.settings.double_blink_gap_s)
        return EyeMouseController(finder=TargetFinder(), input=os_input,
                                  recogniser_factory=lambda: GestureRecognizer(th),
                                  radius_px=self._eye_mouse_radius(),
                                  dwell_s=self.settings.eye_mouse_dwell_s,
                                  unlatch_s=self.settings.eye_mouse_unlatch_s,
                                  unlatch_mult=self.settings.eye_mouse_unlatch_mult,
                                  double_gap_s=self.settings.double_blink_gap_s,
                                  dwell_factory=DwellDetector)

    def _eye_mouse_sample(self, sample) -> None:
        ctrl = self._eye_mouse
        try:
            ctrl.on_sample(sample)
        except Exception:  # noqa: BLE001 - never let the eye mouse take tracking down
            log.exception("Eye mouse failed; back to tracking")
            self.leave_eye_mouse()
            return
        self.overlay.set_eye_mouse(ctrl.dwell_progress, ctrl.dwell_point, ctrl.latched_rect)

    def _on_real_mouse_moved(self, *args) -> None:
        if self._eye_mouse is not None:
            self._eye_mouse.on_real_mouse_moved(*args)

    def _synthetic_recent(self, t: float) -> bool:
        """True while a cursor move / click the eye mouse injected may still be echoing back."""
        until = self._synthetic_until
        if self._eye_mouse is not None:
            until = max(until, getattr(self._eye_mouse, "synthetic_until", -math.inf))
        return t <= until

    # ================================================================== calibration
    def start_calibration(self, then_track: bool = False) -> None:
        if self.state in ("calibrating", "testing"):
            return
        if self._is_tracking_state():
            self.stop_tracking()
        self.state = "idle"
        cam = self._resolve_camera()
        if cam is None:
            return
        backend = self._open_backend(self._session_choice())
        if backend is None:
            return
        from eyetracker.calibration.window import CalibrationWindow
        self._track_after_calibration = then_track
        self._start_worker(cam.index, GazeEngine(backend, None, self.screen), exposure_mode="settle")
        self.calib_window = CalibrationWindow(self.screen, self._choice.backend, cam.name,
                                              list(backend.feature_names), self._px_per_deg(),
                                              other_monitor_direction=other_screen_direction(),
                                              model=self.settings.gaze_model,
                                              screen_width_mm=self._screen_width_mm(),
                                              frame=(self.settings.camera_width, self.settings.camera_height),
                                              screen_pose=self._screen_pose(cam.name))
        self.calib_window.finished.connect(self._on_calibrated)
        self.calib_window.cancelled.connect(self._on_calibration_cancelled)
        self._start_recording("calibration", cam, self.calib_window.record_label)
        self.calib_window.recorder = getattr(self, "_recorder", None)
        self._set_state("calibrating")
        self.calib_window.open()

    def _on_calibrated(self, profile) -> None:
        win = self.calib_window
        level = getattr(self.worker, "current_exposure", None) if self.worker is not None else None
        bg = getattr(self.worker, "latest_background", None) if self.worker is not None else None
        self._stop_recording(keep=profile is not None,
                             segments=win.recording_segments() if win is not None else None)
        self.calib_window = None
        self._set_state("idle")
        self._end_session_if_unused()
        if profile is None:
            return
        if level is not None:
            profile.exposure_ref = float(level)       # light at calibration: later sessions compare to it
        if bg is not None:
            profile.background_ref = bg               # the room behind you now: later sessions spot a moved camera
        save_profile(profile)
        acc = (f" Accuracy ≈ {profile.validation_error_deg:.1f}°."
               if profile.validation_error_deg is not None else "")
        self._notify(f"Calibration saved.{acc} Hold Ctrl and wiggle the mouse to start.")
        if self._track_after_calibration:
            QTimer.singleShot(300, self.start_tracking)

    def _on_calibration_cancelled(self) -> None:
        self._stop_recording(keep=False)
        self.calib_window = None
        self._set_state("idle")
        self._end_session_if_unused()

    # ================================================================== mirror measurement
    def _screen_pose(self, camera_name: str):
        """The webcam's mirror-measured position, if it is usable for this camera mode and screen."""
        from eyetracker.model.geometric import usable_pose
        from eyetracker.model.screen_pose import load_pose
        pose = load_pose(camera_name)
        if pose is None:
            return None
        frame = (self.settings.camera_width, self.settings.camera_height)
        usable = usable_pose(pose, frame, self._screen_width_mm())
        if usable is None:
            log.info("Mirror measurement of %s not used (measured at %s, %.0f mm screen, good=%s; now %s, %.0f mm)",
                     camera_name, pose.frame, pose.screen_width_mm, pose.good, frame, self._screen_width_mm())
        else:
            log.info("Using the mirror measurement of the webcam from %s", pose.when)
        return usable

    def start_mirror_calibration(self) -> None:
        """Measure where the webcam sits relative to the screen (ui/mirror_window.py). Needs the camera to
        itself, so a running tracking session is stopped first."""
        if self.state in ("calibrating", "testing"):
            return
        if self._is_tracking_state():
            self.stop_tracking()
        self._end_session()                       # frees the camera (the worker holds it)
        self.state = "idle"
        cam = self._resolve_camera()
        if cam is None:
            return
        from eyetracker.camera import camera_kwargs
        from eyetracker.ui.mirror_window import MirrorCalibrationWindow
        self._camera = cam
        self.mirror_window = MirrorCalibrationWindow(self.screen, self._screen_width_mm(),
                                                     (self.settings.camera_width, self.settings.camera_height),
                                                     camera_index=cam.index,
                                                     camera_options=camera_kwargs(self.settings))
        self.mirror_window.finished.connect(self._on_mirror_done)
        self.mirror_window.cancelled.connect(self._on_mirror_done)
        self._set_state("calibrating")
        self.mirror_window.open()

    def _on_mirror_done(self, pose=None) -> None:
        from eyetracker.model.screen_pose import save_pose
        cam = self._camera
        self.mirror_window = None
        self._set_state("idle")
        if pose is None or cam is None:
            return
        path = save_pose(cam.name, pose)
        log.info("Saved the webcam's mirror measurement to %s", path)
        self._notify("Webcam position saved. Recalibrate once (tray → Recalibrate) so the gaze model uses it.")

    # ================================================================== accuracy test
    def start_accuracy_test(self, reanchor: bool = False) -> None:
        """Accuracy test (reanchor=False: shows the re-anchor estimate, A applies it) or quick re-anchor
        (applies it automatically when it helps)."""
        if self.state in ("calibrating", "testing"):
            return
        self._resume_after_test = self._is_tracking_state()
        if self._is_tracking_state():
            self.stop_tracking()
        cam = self._resolve_camera()
        if cam is None:
            return
        choice = self._session_choice()
        if load_profile(cam.name, choice.backend) is None:
            self._notify("Calibrate first (tray → Recalibrate).", QSystemTrayIcon.Warning)
            return
        backend = self._open_backend(choice)
        if backend is None:
            return
        profile = load_profile(cam.name, self._choice.backend)
        if profile is None:
            self._end_session()
            self._notify("Calibrate first (tray → Recalibrate).", QSystemTrayIcon.Warning)
            return
        from eyetracker.ui.accuracy_test import AccuracyTestWindow
        corrector = self._session_corrector(profile)    # today's re-anchor + calibration click offset:
        engine = GazeEngine(backend, profile, self.screen,  # the test scores what tracking would show
                            point_filter=make_filter(self.settings.smoothing, self.settings.smoothing_strength,
                                                   noise_px=getattr(profile, "noise_px", None)),
                            label_directions=self._label_directions(), corrector=corrector)
        self._start_worker(cam.index, engine, exposure_mode="settle")
        from functools import partial
        from eyetracker.calibration.quick import propose
        propose_fn = partial(propose, screen=self.screen, px_per_deg=self._px_per_deg(),
                             feature_names=list(getattr(profile, "feature_names", None) or []),
                             current=corrector.apply,
                             screen_width_mm=self._screen_width_mm(),
                             frame=(self.settings.camera_width, self.settings.camera_height),
                             allow_refit=self.settings.gaze_model != "ridge",
                             base_model=getattr(profile, "regressor", None),
                             engine=getattr(profile, "backend", None))
        self.test_window = AccuracyTestWindow(self.screen, self._px_per_deg(),
                                              engine_label(self._choice), cam.name,
                                              reanchor=reanchor, propose=propose_fn,
                                              feature_names=list(getattr(profile, "feature_names", None) or []),
                                              home_ref=getattr(profile, "posture_ref", None))
        self.test_window.finished.connect(self._on_test_done)
        self.test_window.cancelled.connect(self._on_test_done)
        self._start_recording("accuracy", cam, self.test_window.record_label)
        self._set_state("testing")
        self.test_window.open()

    def _on_test_done(self, report=None) -> None:
        self._stop_recording(keep=report is not None)
        applied = getattr(self.test_window, "applied_anchor", None) if report is not None else None
        if applied is not None:
            self._save_anchor(applied)
        self.test_window = None
        self._set_state("idle")
        self._end_session_if_unused()
        if report is not None and report.mean_error_px == report.mean_error_px:
            self.tray.showMessage("Gazelle: accuracy test",
                                  f"Accuracy {report.mean_error_deg:.1f}° · precision {report.precision_rms_px:.0f} px"
                                  f" · data loss {report.data_loss_pct:.0f}%", QSystemTrayIcon.Information, 6000)
        if self._resume_after_test:
            QTimer.singleShot(300, self.start_tracking)

    def start_wink_training(self) -> None:
        """Tray → "Train winks…": only the calibration's wink step (~21 s, ui/wink_trainer.py). Saves new
        wink / double-blink thresholds into the current profile; the gaze model is untouched."""
        if self.state in ("calibrating", "testing"):
            return
        self._resume_after_test = self._is_tracking_state()
        if self._is_tracking_state():
            self.stop_tracking()
        cam = self._resolve_camera()
        if cam is None:
            return
        choice = self._session_choice()
        if load_profile(cam.name, choice.backend) is None:
            self._notify("Calibrate first (tray → Recalibrate).", QSystemTrayIcon.Warning)
            return
        backend = self._open_backend(choice)
        if backend is None:
            return
        from eyetracker.ui.wink_trainer import WinkTrainerWindow
        self._wink_camera = cam.name
        self._start_worker(cam.index, GazeEngine(backend, None, self.screen), exposure_mode="settle")
        self.test_window = WinkTrainerWindow(self.screen)
        self.test_window.finished.connect(self._on_wink_training_done)
        self.test_window.cancelled.connect(lambda: self._on_wink_training_done(None, None))
        self._set_state("testing")
        self.test_window.open()

    def _on_wink_training_done(self, thresholds, report) -> None:
        self.test_window = None
        self._set_state("idle")
        self._end_session_if_unused()
        if thresholds is not None:
            profile = load_profile(self._wink_camera, self._choice.backend)
            if profile is not None:
                profile.gesture_thresholds, profile.gesture_report = thresholds, report
                save_profile(profile)
                self._notify("Wink training saved.")
        if self._resume_after_test:
            QTimer.singleShot(300, self.start_tracking)

    def _save_anchor(self, proposal) -> None:
        """Store a quick re-anchor (calibration/quick.py) in the profile so later sessions start from it:
        a refit replaces the gaze model, an anchor goes into the corrector. Either way the calibration's
        click offset is dropped (it belonged to the old mapping) and the posture reference moves to now."""
        from datetime import datetime
        from eyetracker.model.corrector import GazeCorrector
        from eyetracker.model.geometric import model_kind
        from eyetracker.model.profile import save_profile
        cam, choice = self._camera, self._choice
        if cam is None or choice is None:
            return
        profile = load_profile(cam.name, choice.backend)
        if profile is None:
            return
        if getattr(profile, "corrector", None) is None:
            profile.corrector = GazeCorrector(self.screen.width, self.screen.height, self._px_per_deg())
        info = {"when": datetime.now().isoformat(timespec="seconds"), "kind": proposal.kind,
                "dots": proposal.n_dots, "before_deg": round(proposal.current_deg, 2),
                "after_deg": round(proposal.new_deg, 2)}
        if proposal.kind in ("refit", "geometry") and proposal.model is not None:
            from eyetracker.backends.base import backend_preprocess
            profile.regressor = proposal.model
            profile.model_kind = model_kind(proposal.model)
            profile.preprocess = backend_preprocess(choice.backend)   # fitted on today's features
            profile.corrector.set_anchor(None, info)
        else:
            profile.corrector.set_anchor(proposal.anchor, info)
        if proposal.posture_ref:
            profile.posture_ref = dict(proposal.posture_ref)
        level = getattr(self.worker, "current_exposure", None) if self.worker is not None else None
        if level is not None:
            profile.exposure_ref = float(level)       # the re-anchor is for today's light
        bg = getattr(self.worker, "latest_background", None) if self.worker is not None else None
        if bg is not None:
            profile.background_ref = bg               # … and for where the camera is now
        save_profile(profile)
        log.info("Re-anchored (%s): %.2f° → ≈%.2f° (%d dots)", proposal.kind, proposal.current_deg,
                 proposal.new_deg, proposal.n_dots)
        self._notify(f"Re-anchored for this posture: {proposal.current_deg:.1f}° → ≈{proposal.new_deg:.1f}°.")

    # ================================================================== heatmap / debug / settings
    def show_heatmap(self) -> None:
        from eyetracker.recording.heatmap import render_heatmap, screenshot_primary
        path = latest_log()
        if path is None:
            QMessageBox.information(None, "Gazelle", "No gaze recordings yet.\n\n"
                                    "Turn on 'Record gaze to CSV' in Settings, track for a while, then try again.")
            return
        data = load_log(path)
        on = data["state"] == "ON_SCREEN"
        import numpy as np
        pts = np.column_stack([data["x"][on], data["y"][on]])
        bg = screenshot_primary(self.screen.width, self.screen.height)
        pts = pts - np.array([self.screen.x, self.screen.y])
        out = app_data_dir() / "heatmaps" / f"heatmap_{datetime.now():%Y%m%d_%H%M%S}.png"
        render_heatmap(pts, bg, out)
        log.info("Heatmap written to %s (%d points from %s)", out, len(pts), path.name)
        if sys.platform == "win32":
            os.startfile(str(out))  # noqa: S606 - opens the PNG in the default viewer
        else:  # pragma: no cover
            self.tray.showMessage("Gazelle", f"Heatmap saved to {out}")

    def open_debug(self) -> None:
        from eyetracker.ui.debug_view import DebugView
        if self.debug_view is not None:
            self.debug_view.raise_()
            return
        cam = self._resolve_camera()
        if cam is None:
            return
        if self.worker is not None and self._backend is not None:      # piggy-back on the running session
            backend = self._backend
        else:
            backend = self._open_backend(self._session_choice())
            if backend is None:
                return
        profile = load_profile(cam.name, self._choice.backend)
        self.debug_view = DebugView(profile.ear_threshold if profile else None, list(backend.feature_names))
        self.debug_view.setWindowTitle(f"Gazelle — Debug view ({engine_label(self._choice)})")
        self.debug_view.closed.connect(self._on_debug_closed)
        self.debug_view.show()
        if self.worker is not None:
            self.worker.debug_enabled = True
            self.worker.debug_frame.connect(self.debug_view.on_frame)
        else:
            self._start_worker(cam.index, GazeEngine(backend, profile, self.screen,
                                                     label_directions=self._label_directions()))

    def _on_debug_closed(self) -> None:
        self.debug_view = None
        if self.worker is not None:
            self.worker.debug_enabled = False
        self._end_session_if_unused()

    def open_settings(self) -> None:
        from eyetracker.ui.settings_dialog import SettingsDialog
        dlg = SettingsDialog(self.settings, list_cameras())
        if dlg.exec() != QDialog.Accepted:
            return
        old, new = self.settings, dlg.result_settings()
        self.settings = new
        save_settings(new)
        self.overlay.apply_settings(new.overlay)
        d = self.listener.controller.detector
        d.min_reversals, d.min_px = new.activation.min_reversals, new.activation.min_px
        d.window_ms, d.cooldown_ms = new.activation.window_ms, new.activation.cooldown_ms
        if (old.backend, old.device) != (new.backend, new.device):
            self._gpu_failed = None               # let the user retry the GPU after changing engine settings
            self._last_notice = None
        if (old.backend, old.device, old.engine_standby) != (new.backend, new.device, new.engine_standby):
            QTimer.singleShot(500, self._ensure_standby)
        def _eye_mouse_key(s: Settings):
            return (s.eye_mouse_dwell_s, s.eye_mouse_radius_mult, s.eye_mouse_unlatch_s,
                    s.eye_mouse_unlatch_mult, s.double_blink_gap_s)

        def _key(s: Settings):
            return (s.camera_name, s.camera_width, s.camera_height, s.camera_smart_exposure,
                    None if s.camera_smart_exposure else s.camera_exposure,
                    s.backend, s.device, s.smoothing, s.smoothing_strength)
        restart = _key(old) != _key(new)
        if self.state == "eye_mouse" and not restart and _eye_mouse_key(old) != _eye_mouse_key(new):
            self.leave_eye_mouse()                # rebuild with the new dwell / vicinity / gap settings
            self.enter_eye_mouse()
        if self._is_tracking_state():
            if restart:
                self.stop_tracking()
                QTimer.singleShot(300, self.start_tracking)
            elif new.logging_enabled and self.logger is None:
                self.logger = GazeLogger(new_log_path(), self._choice.backend if self._choice else new.backend)
            elif not new.logging_enabled:
                self._close_logger()
            if not restart and old.learn_from_clicks != new.learn_from_clicks:
                self.set_click_learning(new.learn_from_clicks)
        if self.state == "error":
            self._set_state("idle")

    # ================================================================== first run
    def run_wizard(self) -> None:
        from eyetracker.ui.setup_wizard import SetupWizard
        wiz = SetupWizard(self.settings)
        if wiz.exec() == QDialog.Accepted:
            self.settings = wiz.result_settings()
            save_settings(self.settings)
            QTimer.singleShot(300, lambda: self.start_calibration(then_track=False))
        elif not self.settings.first_run_complete:
            self.tray.showMessage("Gazelle", "Setup cancelled. Right-click the tray icon → Settings to set up.",
                                  QSystemTrayIcon.Warning, 5000)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    setup_logging()
    log.info("Gazelle %s starting", __version__)
    try:  # many BLAS threads only add overhead for this app's small matrices (and steal CPU from MediaPipe)
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=2, user_api="blas")
    except Exception:  # pragma: no cover
        pass
    qapp = QApplication(argv)
    qapp.setApplicationName("Gazelle")
    from PySide6.QtGui import QIcon
    qapp.setWindowIcon(QIcon(os.path.join(os.path.dirname(__file__), "assets", "gazelle.png")))
    qapp.setQuitOnLastWindowClosed(False)

    lock = QLockFile(str(app_data_dir() / "app.lock"))
    if not lock.tryLock(100):
        QMessageBox.information(None, "Gazelle", "Gazelle is already running (see the system tray).")
        return 0

    app = EyeTrackerApp(qapp)

    # Ctrl+C (and Ctrl+Break on Windows) in the terminal quits cleanly. Python only runs signal
    # handlers between bytecodes, so a short no-op timer hands control back to Python regularly.
    def _quit_from_terminal(*_):
        log.info("Quit requested from the terminal")
        app.quit()
    signal.signal(signal.SIGINT, _quit_from_terminal)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _quit_from_terminal)
    wake = QTimer()
    wake.timeout.connect(lambda: None)
    wake.start(200)

    app.start()
    if "--calibrate" in argv[1:] and app.settings.first_run_complete:
        QTimer.singleShot(500, app.start_calibration)     # `python -m eyetracker --calibrate`
    code = qapp.exec()
    lock.unlock()
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
