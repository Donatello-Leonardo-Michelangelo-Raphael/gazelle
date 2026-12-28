"""Camera discovery (with real device names) and a threaded latest-frame stream.

"""
from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraInfo:
    index: int
    name: str


class CameraNotFoundError(RuntimeError):
    """The requested camera is missing or can't be opened."""


def _device_names() -> list[str]:
    """DirectShow device names in index order (matches cv2.CAP_DSHOW indices)."""
    if sys.platform == "win32":
        try:
            from pygrabber.dshow_graph import FilterGraph
            return list(FilterGraph().get_input_devices())
        except Exception as exc:  # pragma: no cover - depends on system COM state
            log.warning("pygrabber enumeration failed (%s); probing indices", exc)
    names = []
    for i in range(5):  # pragma: no cover - fallback path
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            names.append(f"Camera {i}")
        cap.release()
    return names


def list_cameras() -> list[CameraInfo]:
    return [CameraInfo(i, n) for i, n in enumerate(_device_names())]


def resolve_camera(cameras: list[CameraInfo], name: str | None, index: int | None) -> CameraInfo:
    """Find the saved camera: by name first (indices shift), else by index if no name was saved."""
    if name:
        for cam in cameras:
            if cam.name.lower() == name.lower():
                return cam
    elif index is not None:
        for cam in cameras:
            if cam.index == index:
                return cam
    available = ", ".join(f"'{c.name}'" for c in cameras) or "none"
    wanted = f"'{name}'" if name else f"index {index}"
    raise CameraNotFoundError(f"Camera {wanted} not found. Available cameras: {available}.")


def _default_api() -> int:
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def _fourcc_str(value: float) -> str:
    v = int(value)
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4)) if v > 0 else ""


# DirectShow exposure values are log2 seconds: -6 ≈ 1/64 s, which still allows 30 fps.
AUTO_EXPOSURE_ON, AUTO_EXPOSURE_OFF = 0.75, 0.25   # OpenCV's DirectShow convention


def _set_manual_exposure(cap, level: float) -> None:
    """Manual exposure + gain for a smart-exposure level (gain 0 up to -5, so a bright session never inherits
    the high gain a dark one left in the driver)."""
    from eyetracker.exposure import split_level
    exposure, gain = split_level(level)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, AUTO_EXPOSURE_OFF)
    cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
    cap.set(cv2.CAP_PROP_GAIN, float(gain))


def camera_kwargs(settings) -> dict[str, Any]:
    """CameraStream keyword arguments from Settings (resolution, codec, exposure)."""
    return {
        "width": settings.camera_width, "height": settings.camera_height, "fps": 30,
        "fourcc": "MJPG" if settings.camera_width * settings.camera_height > 640 * 480 else None,
        "exposure": settings.camera_exposure,
    }


class CameraStream:
    """Reads frames on a background thread and keeps only the newest one.

    Opening order matters with DirectShow (measured on a Logi C270):
      size → fps → FOURCC → exposure.
    Setting the FPS *after* MJPG silently falls back to uncompressed YUY2, and uncompressed 720p doesn't fit
    through USB 2 (10 fps). Auto-exposure also lowers the frame rate indoors (~19 fps at 720p), so a fixed
    `exposure` (DirectShow log2 seconds, e.g. -6) gives a steady 30 fps. `exposure=None` = auto.
    """

    def __init__(self, index: int, width: int = 640, height: int = 480, fps: int = 30,
                 capture_factory: Callable[..., Any] | None = None,
                 fourcc: str | None = None, exposure: float | None = None):
        self.index = index
        self.width, self.height, self.req_fps = width, height, fps
        self.fourcc = fourcc
        self.exposure = exposure
        self.actual_size: tuple[int, int] | None = None
        self.actual_fourcc: str = ""
        self._pending_exposure: float | None = None
        self._factory = capture_factory or cv2.VideoCapture
        self._cap: Any = None
        self._thread: threading.Thread | None = None
        self._running = threading.Event()
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._stamp = 0.0
        self._seq = 0
        self._read_seq = 0
        self._fps = 0.0

    # -------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._thread is not None:
            return
        cap = self._factory(self.index, _default_api())
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.req_fps)
        if self.fourcc:                                  # AFTER size + fps, or DirectShow drops it
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        if self.exposure is None:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, AUTO_EXPOSURE_ON)
        else:
            _set_manual_exposure(cap, self.exposure)
        if not cap.isOpened():
            cap.release()
            raise CameraNotFoundError(
                f"Camera {self.index} could not be opened (is another app such as Teams/Zoom using it?)")
        get = getattr(cap, "get", None)
        if get is not None:
            self.actual_size = (int(get(cv2.CAP_PROP_FRAME_WIDTH)), int(get(cv2.CAP_PROP_FRAME_HEIGHT)))
            self.actual_fourcc = _fourcc_str(get(cv2.CAP_PROP_FOURCC))
            log.info("Camera %d opened: requested %dx%d %s, got %dx%d %s, exposure %s", self.index,
                     self.width, self.height, self.fourcc or "default", *self.actual_size,
                     self.actual_fourcc or "?", "auto" if self.exposure is None else self.exposure)
        self._cap = cap
        self._running.set()
        self._thread = threading.Thread(target=self._loop, name=f"camera-{self.index}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._cond:
            self._cond.notify_all()

    def __enter__(self) -> "CameraStream":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # -------------------------------------------------------------- reading
    def _loop(self) -> None:
        last = None
        started = time.monotonic()
        warmed_up = False
        while self._running.is_set():
            if self._pending_exposure is not None:
                self._apply_pending_exposure()
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            now = time.monotonic()
            if not warmed_up:
                # Many webcams (e.g. the Logi C270 via DirectShow) emit pure-black frames for
                # ~1 s while auto-exposure settles. Skip them so the tracker doesn't see "no face".
                if frame.max() == 0 and now - started < 3.0:
                    continue
                warmed_up = True
            with self._cond:
                self._frame, self._stamp = frame, now
                self._seq += 1
                self._cond.notify_all()
            if last is not None:
                dt = now - last
                if dt > 0:
                    inst = 1.0 / dt
                    self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
            last = now
            time.sleep(0)  # yield the GIL

    def set_exposure(self, value: float) -> None:
        """Switch to a fixed exposure level (DirectShow log2 s; above -5 = -5 plus camera gain, see
        exposure.split_level). Thread-safe: the capture thread applies it between reads."""
        self._pending_exposure = float(value)

    def _apply_pending_exposure(self) -> None:
        value, self._pending_exposure = self._pending_exposure, None
        if value is None or self._cap is None:
            return
        _set_manual_exposure(self._cap, value)
        self.exposure = value
        log.debug("Camera %d exposure -> %s", self.index, value)

    def read_latest(self, timeout: float = 1.0) -> tuple[np.ndarray, float] | None:
        """Newest frame not yet returned, waiting up to `timeout` seconds; None if none arrives."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._seq == self._read_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._running.is_set():
                    return None
                self._cond.wait(remaining)
            self._read_seq = self._seq
            return self._frame, self._stamp

    @property
    def fps(self) -> float:
        return self._fps
