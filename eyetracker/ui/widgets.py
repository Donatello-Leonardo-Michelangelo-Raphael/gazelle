"""Shared widgets: live camera preview with an optional face-detected badge."""
from __future__ import annotations

import logging
import time
from collections import deque

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel

log = logging.getLogger(__name__)


def frame_to_pixmap(frame: np.ndarray, max_w: int = 320) -> QPixmap:
    h, w = frame.shape[:2]
    if w > max_w:
        frame = cv2.resize(frame, (max_w, int(h * max_w / w)))
        h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(img)


class CameraPreview(QLabel):
    """Shows frames from one camera; optionally runs a backend to report 'face detected'."""

    def __init__(self, parent=None, detector=None):
        super().__init__(parent)
        self.setFixedSize(320, 240)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background:#111827;color:#9CA3AF;border-radius:6px;")
        self.setText("No preview")
        self._stream = None
        self._detector = detector          # GazeBackend or None
        self.face_found = False
        self.on_face = None                # callback(bool), called when the (debounced) state changes
        self._recent: deque[bool] = deque(maxlen=10)   # ~0.7 s of detections
        self._timer = QTimer(self)
        self._timer.setInterval(66)
        self._timer.timeout.connect(self._poll)

    def set_detector(self, detector) -> None:
        self._detector = detector

    def start(self, index: int, smart_exposure: bool = False, **camera_options) -> None:
        from eyetracker.camera import CameraNotFoundError, CameraStream
        self.stop()
        try:
            self._stream = CameraStream(index, **camera_options)
            self._stream.start()
            self._exposure = None
            if smart_exposure:
                from eyetracker.exposure import ExposureController
                start = self._stream.exposure if self._stream.exposure is not None else -6.0
                self._exposure = ExposureController(start, "continuous")
                if self._exposure.exposure != self._stream.exposure:
                    self._stream.set_exposure(self._exposure.exposure)
            self.setText("Starting camera…")
            self._timer.start()
        except CameraNotFoundError as exc:
            self._stream = None
            self.setText(str(exc))

    def stop(self) -> None:
        self._timer.stop()
        if self._stream is not None:
            self._stream.stop()
            self._stream = None

    def _poll(self) -> None:
        if self._stream is None:
            return
        got = self._stream.read_latest(timeout=0.0)
        if got is None:
            return
        frame = got[0]
        result = None
        if self._detector is not None:
            try:
                result = self._detector.extract(frame)
                found = result.face_found
            except Exception as exc:  # pragma: no cover
                log.debug("preview detector failed: %s", exc)
                found = False
            self._recent.append(found)
            debounced = any(self._recent)          # one missed frame doesn't flip the badge
            if debounced != self.face_found:
                self.face_found = debounced
                if self.on_face:
                    self.on_face(debounced)
        if getattr(self, "_exposure", None) is not None:
            from eyetracker.exposure import measure
            lm = result.landmarks if result is not None and result.face_found else None
            new = self._exposure.update(measure(frame, lm), time.monotonic())
            if new is not None:
                self._stream.set_exposure(new)
        self.setPixmap(frame_to_pixmap(frame, self.width()))

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stop()
        super().closeEvent(event)
