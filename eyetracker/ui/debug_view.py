"""Debug view: live camera with eye landmarks, features, EAR vs threshold, state and FPS."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from eyetracker.backends.mediapipe_backend import LEFT_EYE, RIGHT_EYE
from eyetracker.ui.widgets import frame_to_pixmap


class DebugView(QWidget):
    closed = Signal()

    def __init__(self, ear_threshold: float | None = None, feature_names: list[str] | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Eye Tracker — Debug view")
        self.ear_threshold = ear_threshold
        self.feature_names = feature_names or []
        self.image = QLabel("Waiting for camera…")
        self.image.setFixedSize(640, 480)
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setStyleSheet("background:#111827;color:#9CA3AF;")
        self.info = QLabel()
        self.info.setTextFormat(Qt.RichText)
        self.info.setMinimumWidth(260)
        self.info.setAlignment(Qt.AlignTop)
        self.info.setStyleSheet("font-family:Consolas,monospace;font-size:12px;")
        lay = QHBoxLayout(self)
        lay.addWidget(self.image)
        col = QVBoxLayout()
        col.addWidget(self.info)
        lay.addLayout(col)

    def on_frame(self, frame: np.ndarray, sample, result) -> None:
        img = frame.copy()
        h, w = img.shape[:2]
        if result is not None and result.landmarks is not None:
            lm = result.landmarks
            for eye in (LEFT_EYE, RIGHT_EYE):
                for i in eye.ear:
                    cv2.circle(img, (int(lm[i, 0] * w), int(lm[i, 1] * h)), 2, (0, 255, 255), -1)
                cv2.circle(img, (int(lm[eye.iris, 0] * w), int(lm[eye.iris, 1] * h)), 3, (0, 0, 255), -1)
        self.image.setPixmap(frame_to_pixmap(img, 640))

        rows = [f"<b>State</b>: {sample.state.value}", f"<b>FPS</b>: {sample.fps:.1f}",
                "<b>Posture</b>: " + ("<span style='color:#d97706'>moved since calibrating</span>"
                                      if getattr(sample, "drift", False) else "as calibrated")]
        if sample.eye_openness is not None:
            thr = f" (threshold {self.ear_threshold:.3f})" if self.ear_threshold else ""
            rows.append(f"<b>EAR</b>: {sample.eye_openness:.3f}{thr}")
        if result is not None and result.head_pose:
            y, p, r = result.head_pose
            rows.append(f"<b>Head</b>: yaw {y:+.0f}° pitch {p:+.0f}° roll {r:+.0f}°")
        if sample.raw:
            rows.append(f"<b>Raw gaze</b>: ({sample.raw[0]:.0f}, {sample.raw[1]:.0f})")
        if sample.x is not None:
            rows.append(f"<b>Circle</b>: ({sample.x:.0f}, {sample.y:.0f})")
        if sample.direction:
            rows.append(f"<b>Look-away dir</b>: ({sample.direction[0]:+.2f}, {sample.direction[1]:+.2f})")
        if sample.features is not None:
            names = self.feature_names or [f"f{i}" for i in range(len(sample.features))]
            rows.append("<br><b>Features</b>")
            rows += [f"{n:<16} {v:+.3f}" for n, v in zip(names, sample.features)]
        self.info.setText("<br>".join(rows).replace("  ", "&nbsp;&nbsp;"))

    def closeEvent(self, event) -> None:  # noqa: N802
        self.closed.emit()
        super().closeEvent(event)
