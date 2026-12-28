"""Frame → GazeSample processing (GazeEngine, pure) and its camera loop thread (PipelineWorker).

"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from eyetracker.backends.base import EyeSignals, FeatureResult, GazeBackend
from eyetracker.geometry import ScreenRect
from eyetracker.model.filters import OutlierRejector, PointFilter, make_filter
from eyetracker.model.onscreen import GazeGate, GazeState
from eyetracker.model.profile import GazeProfile

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GazeSample:
    t: float
    state: GazeState
    x: float | None
    y: float | None
    direction: tuple[float, float] | None
    raw: tuple[float, float] | None
    features: np.ndarray | None
    eye_openness: float | None
    fps: float
    drift: bool = False            # True while the user sits very differently from calibration
    raw0: tuple[float, float] | None = None   # regressor output BEFORE click correction (for learning)
    blink: bool = False            # inside a blink (model/blink.py): the circle is held, gaze numbers unreliable
    eyes: EyeSignals | None = None  # raw per-eye signals whenever a face was found (also EYES_CLOSED / blinks)


class PostureMonitor:
    """Flags 'you've moved since calibrating' from a rolling median of head/face features.

    Thresholds (drift ON): face size ±20 %, head yaw/pitch ±10°, face centre ±0.10 of the frame.
    It switches OFF again below 75 % of those (hysteresis), and needs ≥ 15 samples (~1 s).
    """

    SCALE_REL, ANGLE_DEG, CENTER = 0.20, 10.0, 0.10
    CLEAR = 0.75
    MIN_SAMPLES = 15

    def __init__(self, feature_names: list[str], reference: dict[str, float], window: int = 30):
        from collections import deque
        self.idx = {n: i for i, n in enumerate(feature_names) if n in reference}
        self.ref = reference
        self.buf = deque(maxlen=window)
        self.drift = False
        self.details: dict[str, float] = {}

    def _ratio(self, name: str, value: float) -> float:
        """How far past its threshold a feature is (1.0 = exactly at the threshold)."""
        ref = self.ref[name]
        if "scale" in name or "size" in name:
            return abs(value / ref - 1.0) / self.SCALE_REL if ref else 0.0
        if name in ("head_yaw", "head_pitch"):
            return abs(value - ref) * 45.0 / self.ANGLE_DEG
        if name in ("face_cx", "face_cy"):
            return abs(value - ref) / self.CENTER
        return 0.0

    def update(self, features: np.ndarray | None) -> bool:
        if features is None or not self.idx:
            return self.drift
        self.buf.append([features[i] for i in self.idx.values()])
        if len(self.buf) < self.MIN_SAMPLES:
            return self.drift
        med = np.median(np.asarray(self.buf), axis=0)
        self.details = {n: self._ratio(n, float(m)) for n, m in zip(self.idx, med)}
        worst = max(self.details.values(), default=0.0)
        self.drift = worst > (self.CLEAR if self.drift else 1.0)
        return self.drift

    def reset(self) -> None:
        self.buf.clear()
        self.drift = False


class GazeEngine:
    """Backend → regressor → gate → outlier rejection → smoothing. No Qt, no camera."""

    def __init__(self, backend: GazeBackend, profile: GazeProfile | None, screen: ScreenRect,
                 point_filter: PointFilter | None = None, gate: GazeGate | None = None,
                 label_directions: dict[str, tuple[float, float]] | None = None, corrector=None):
        self.backend = backend
        self.profile = profile
        self.screen = screen
        self.filter = point_filter or make_filter("one_euro")
        if gate is None and profile is not None:
            gate = GazeGate(screen, classifier=profile.classifier, ear_threshold=profile.ear_threshold,
                            off_direction_centroids=profile.off_direction_centroids,
                            label_directions=label_directions)
        self.gate = gate
        self.rejector = OutlierRejector()
        from collections import deque
        from eyetracker.model.blink import ROLLBACK_FRAMES, BlinkGuard
        self.blink = BlinkGuard()
        self._recent_xy: deque = deque(maxlen=ROLLBACK_FRAMES + 1)   # last outputs, for the blink rollback
        self.corrector = corrector          # GazeCorrector (calibration click step + everyday clicks) or None
        self.posture = (PostureMonitor(profile.feature_names, profile.posture_ref)
                        if profile is not None and getattr(profile, "posture_ref", None) else None)
        self.last_result: FeatureResult | None = None
        self._fps = 0.0
        self._last_t: float | None = None
        self.reset()

    def reset(self) -> None:
        if getattr(self, "posture", None) is not None:
            self.posture.reset()
        self.filter.reset()
        self.rejector.reset()
        if self.gate is not None:
            self.gate.reset()
        self.blink.reset()
        self._recent_xy.clear()
        self._was_blinking = False
        self._last_state: GazeState | None = None
        self._last_xy: tuple[float, float] | None = None

    def _update_fps(self, t: float) -> None:
        if self._last_t is not None and t > self._last_t:
            inst = 1.0 / (t - self._last_t)
            self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
        self._last_t = t

    def process(self, frame: np.ndarray | None, t: float) -> GazeSample:
        result = self.backend.extract(frame)
        self.last_result = result
        self._update_fps(t)
        has_feats = result.face_found and result.features is not None
        eyes = getattr(result, "eyes", None) if result.face_found else None   # gestures need them every frame

        # features-only mode (calibration): no model yet
        if self.profile is None or self.gate is None:
            state = GazeState.ON_SCREEN if has_feats else GazeState.NO_FACE
            return GazeSample(t, state, None, None, None, None,
                              result.features if has_feats else None, result.eye_openness, self._fps,
                              eyes=eyes)

        raw0 = self.profile.regressor.predict_one(result.features) if has_feats else None
        raw = self.corrector.apply(*raw0) if (raw0 is not None and self.corrector is not None) else raw0
        blinking, started = self.blink.update(result.eye_openness if result.face_found else None, t)
        d = self.gate.hold(result, t * 1000.0) if blinking else None
        if d is None:
            d = self.gate.update(result, raw, t * 1000.0)
        if started and len(self._recent_xy) > 1:
            self._last_xy = self._recent_xy[0]       # the frames just before the lids drop are already off
        reopened = self._was_blinking and not blinking
        self._was_blinking = blinking

        if d.state is not self._last_state:
            self.filter.reset()
            self.rejector.reset()

        x = y = None
        if d.state is GazeState.ON_SCREEN and d.point is not None:
            if (d.held or blinking) and self._last_xy is not None:
                x, y = self._last_xy                              # blink: hold the circle
            else:
                if reopened and self._last_xy is not None:        # blink over: restart smoothing from the held
                    self.filter.reset()                           # point, without the blink frames in it
                    self.rejector.reset()
                    self.filter.filter(self._last_xy[0], self._last_xy[1], t - 1e-3)
                    self.rejector.accept(*self._last_xy)
                use, reset = self.rejector.accept(*d.point)
                if reset:
                    self.filter.reset()
                if use or self._last_xy is None:
                    x, y = self.filter.filter(d.point[0], d.point[1], t)
                else:
                    x, y = self._last_xy                          # 1-frame glitch: hold
            self._last_xy = (x, y)
            if not blinking:
                self._recent_xy.append((x, y))
        self._last_state = d.state

        direction = d.direction if d.state is GazeState.OFF_SCREEN else None
        drift = self.posture.update(result.features if has_feats else None) if self.posture else False
        return GazeSample(t, d.state, x, y, direction, raw,
                          result.features if has_feats else None, result.eye_openness, self._fps, drift, raw0,
                          blinking, eyes)


# --------------------------------------------------------------------------- camera loop
try:
    from PySide6.QtCore import QThread, Signal
except ImportError:  # pragma: no cover
    QThread = object  # type: ignore[assignment,misc]
    Signal = None  # type: ignore[assignment]


class PipelineWorker(QThread):  # type: ignore[misc]
    """Runs CameraStream + GazeEngine in a loop; emits every GazeSample as a queued Qt signal."""

    if Signal is not None:
        sample = Signal(object)
        debug_frame = Signal(object, object, object)     # frame, GazeSample, FeatureResult
        error = Signal(str)                              # camera / unexpected failure
        backend_failed = Signal(str)                     # gaze engine unusable (e.g. GPU) -> app falls back
        backend_ready = Signal(object)                   # info dict from a remote (GPU) engine

    def __init__(self, camera_index: int, engine: GazeEngine, parent=None, camera_options: dict | None = None,
                 exposure_mode: str = "off"):
        super().__init__(parent)
        self.camera_index = camera_index
        self.camera_options = dict(camera_options or {})   # CameraStream kwargs: size, fourcc, exposure
        self.exposure_mode = exposure_mode                 # smart exposure: continuous | settle | off
        self.current_exposure: float | None = None         # last exposure the smart controller set
        self.hard_light = False                            # direct sun / hard shadows on the face (lighting.py)
        self.light_stats = None                            # last LightStats (for logs and the debug view)
        self.engine = engine
        self.debug_enabled = False
        self.recorder = None        # recording.recorder.SessionRecorder (calibration / accuracy test) or None
        self.background_ref = None  # camera_motion.BackgroundRef from the profile: enables the camera-moved check
        self.latest_background = None   # newest snapshot of the room (the app stores it at calibration / re-anchor)
        self.camera_moved = False   # the background has shifted since the reference (camera / laptop moved)
        self.camera_shift = None    # last camera_motion.Shift
        self._stop = False

    def stop(self) -> None:
        self._stop = True
        self.wait(3000)

    def run(self) -> None:
        from eyetracker.backends.base import BackendUnavailableError
        from eyetracker.camera import CameraNotFoundError, CameraStream
        stream = CameraStream(self.camera_index, **self.camera_options)
        try:
            stream.start()           # ~2 s; a remote GPU engine is starting up in parallel meanwhile
        except CameraNotFoundError as exc:
            self.error.emit(str(exc))
            return
        misses = 0
        exposure = None
        if self.exposure_mode != "off":
            from eyetracker.exposure import ExposureController, measure
            start = stream.exposure if stream.exposure is not None else -6.0
            exposure = ExposureController(start, self.exposure_mode)
            self.current_exposure = exposure.exposure
            if exposure.exposure != stream.exposure:
                stream.set_exposure(exposure.exposure)
        n_frames = 0
        from eyetracker.lighting import MEASURE_EVERY, LightMonitor, measure_light
        light = LightMonitor()
        self.hard_light = False
        from eyetracker import camera_motion
        cam_monitor = None
        if self.background_ref is not None:
            try:
                cam_monitor = camera_motion.CameraMoveMonitor(self.background_ref)
                log.info("Camera-move check %s", cam_monitor.describe())
            except Exception as exc:  # noqa: BLE001 - a diagnostic must never stop tracking
                log.debug("Camera-move check unavailable: %s", exc)
        self.camera_moved = False
        try:
            wait_ready = getattr(self.engine.backend, "wait_ready", None)
            if wait_ready is not None:
                self.backend_ready.emit(wait_ready(cancelled=lambda: self._stop))
            while not self._stop:
                got = stream.read_latest(timeout=1.0)
                if got is None:
                    misses += 1
                    if misses >= 5:
                        self.error.emit("The camera stopped delivering frames (unplugged or in use?).")
                        return
                    continue
                misses = 0
                frame, t_capture = got
                sample = self.engine.process(frame, time.monotonic())
                self.sample.emit(sample)
                recorder = self.recorder
                if recorder is not None:
                    recorder.add(frame, t_capture, self.engine.last_result, sample,
                                 exposure=self.current_exposure if self.current_exposure is not None
                                 else stream.exposure)
                n_frames += 1
                if exposure is not None and not exposure.frozen() and n_frames % 2 == 0:
                    res = self.engine.last_result
                    lm = res.landmarks if res is not None and res.face_found else None
                    new = exposure.update(measure(frame, lm), sample.t)
                    if new is not None:
                        stream.set_exposure(new)
                        self.current_exposure = new
                        log.info("Smart exposure -> %g", new)
                if n_frames % MEASURE_EVERY == 0:
                    res = self.engine.last_result
                    lm = res.landmarks if res is not None and res.face_found else None
                    try:
                        was = light.hard
                        self.hard_light = light.update(measure_light(frame, lm))
                        self.light_stats = light.last
                        if self.hard_light != was:
                            st = light.last
                            log.info("Hard light on the face: %s (edge %.2f, blotch %.2f)", self.hard_light,
                                     st.edge if st else float("nan"), st.blotch if st else float("nan"))
                    except Exception as exc:  # noqa: BLE001 - a diagnostic must never stop tracking
                        log.debug("Light check failed: %s", exc)
                if n_frames % camera_motion.MEASURE_EVERY == 0:
                    res = self.engine.last_result
                    if res is not None and res.face_found and res.landmarks is not None:
                        try:
                            snap = camera_motion.snapshot(frame, res.landmarks)
                            self.latest_background = snap
                            if cam_monitor is not None:
                                was = cam_monitor.moved
                                self.camera_moved = cam_monitor.update(snap)
                                self.camera_shift = cam_monitor.last
                                if self.camera_moved != was:
                                    s = cam_monitor.last
                                    log.info("Camera moved since calibration: %s (background shift %.1f %% of the "
                                             "picture)", self.camera_moved, 100 * s.frac if s else float("nan"))
                        except Exception as exc:  # noqa: BLE001 - a diagnostic must never stop tracking
                            log.debug("Camera-move check failed: %s", exc)
                if self.debug_enabled:
                    self.debug_frame.emit(frame, sample, self.engine.last_result)
        except BackendUnavailableError as exc:
            if self._stop:                 # we're being shut down: not a failure
                return
            log.warning("Gaze engine failed: %s", exc)
            self.backend_failed.emit(str(exc))
        except Exception as exc:  # pragma: no cover - surfaced to the user via the tray
            if self._stop:
                return
            log.exception("Pipeline crashed")
            self.error.emit(f"Gaze pipeline error: {exc}")
        finally:
            stream.stop()
