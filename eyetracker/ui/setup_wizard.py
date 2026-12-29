"""First-run wizard: welcome → camera (live preview + face check) → backend → ready to calibrate."""
from __future__ import annotations

import copy
import logging

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QComboBox, QLabel, QRadioButton, QVBoxLayout, QWizard, QWizardPage,
)

from eyetracker.backends.base import available_backends, gpu_info, torch_installed
from eyetracker.camera import list_cameras
from eyetracker.config import Settings
from eyetracker.ui.widgets import CameraPreview

log = logging.getLogger(__name__)


class WelcomePage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Welcome to Gazelle")
        lbl = QLabel(
            "This app uses your webcam to estimate where on the screen you're looking and shows a small "
            "circle there.<br><br>"
            "• <b>Hold Ctrl and wiggle the mouse</b> to start tracking.<br>"
            "• <b>Press Esc</b> to stop.<br>"
            "• When you look away (keyboard, other monitor, eyes closed) the circle hides.<br><br>"
            "<i>Privacy: everything runs on this computer and nothing is sent anywhere. Kept only on this "
            "computer: your calibration numbers and a small grey "
            "picture of the room behind you, with you blanked out, used to notice if the camera moved. "
            "Pictures of your face are saved only if you turn on recordings in Settings.</i>")
        lbl.setWordWrap(True)
        QVBoxLayout(self).addWidget(lbl)


class CameraPage(QWizardPage):
    def __init__(self, settings: Settings):
        super().__init__()
        self.setTitle("Choose your camera")
        self.setSubTitle("Pick the webcam that sits on top of your main screen.")
        self.settings = settings
        self.combo = QComboBox()
        self.preview = CameraPreview(self)
        self.status = QLabel("")
        self._detector = None
        lay = QVBoxLayout(self)
        lay.addWidget(self.combo)
        lay.addWidget(self.preview, alignment=Qt.AlignCenter)
        lay.addWidget(self.status)
        self.combo.currentIndexChanged.connect(self._start_preview)
        self.preview.on_face = self._on_face

    def initializePage(self) -> None:  # noqa: N802
        self.cameras = list_cameras()
        self.combo.blockSignals(True)
        self.combo.clear()
        for cam in self.cameras:
            self.combo.addItem(cam.name, cam.index)
        if self.settings.camera_name:
            i = self.combo.findText(self.settings.camera_name)
            if i >= 0:
                self.combo.setCurrentIndex(i)
        self.combo.blockSignals(False)
        if not self.cameras:
            self.status.setText("⚠ No camera found. Plug in a webcam (or enable the built-in one) and press Back/Next.")
            return
        QTimer.singleShot(50, self._load_detector)
        self._start_preview()

    def _load_detector(self) -> None:
        if self._detector is not None or not available_backends()["mediapipe"]:
            return
        self.status.setText("Loading face detector (first run downloads a 4 MB model)…")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            from eyetracker.backends.base import create_backend
            self._detector = create_backend("mediapipe")
            self.preview.set_detector(self._detector)
            self.status.setText("Looking for your face…")
        except Exception as exc:
            self.status.setText(f"Face detector unavailable: {exc}")
        finally:
            QApplication.restoreOverrideCursor()

    def _start_preview(self) -> None:
        idx = self.combo.currentData()
        if idx is not None:
            from eyetracker.camera import camera_kwargs
            self.preview.start(int(idx), smart_exposure=self.settings.camera_smart_exposure,
                               **camera_kwargs(self.settings))
        self.completeChanged.emit()

    def _on_face(self, found: bool) -> None:
        self.status.setText("✓ Face detected — this camera works." if found
                            else "No face detected yet: face the camera, check the lighting.")

    def isComplete(self) -> bool:  # noqa: N802
        return self.combo.count() > 0

    def validatePage(self) -> bool:  # noqa: N802
        self.settings.camera_name = self.combo.currentText()
        self.settings.camera_index = int(self.combo.currentData())
        self.preview.stop()
        return True

    def cleanupPage(self) -> None:  # noqa: N802
        self.preview.stop()

    def shutdown(self) -> None:
        self.preview.stop()
        if self._detector is not None:
            self._detector.close()
            self._detector = None


class BackendPage(QWizardPage):
    def __init__(self, settings: Settings):
        super().__init__()
        self.setTitle("Choose the gaze engine")
        self.settings = settings
        gpu, has_torch = gpu_info(), torch_installed()
        nvidia_ok = gpu is not None and has_torch
        gpu_name = gpu.name if gpu else "no NVIDIA GPU detected"
        self.auto_radio = QRadioButton(f"Auto (recommended): NVIDIA GPU when available, otherwise CPU  [{gpu_name}]")
        self.l2cs_radio = QRadioButton("NVIDIA GPU: L2CS-Net deep model (copes better with head movement)")
        self.unigaze_radio = QRadioButton("NVIDIA GPU: UniGaze (newer; steadier when you move, non-commercial licence)")
        self.mp_radio = QRadioButton("CPU: MediaPipe (light, works everywhere)")
        self.group = QButtonGroup(self)
        for r in (self.auto_radio, self.l2cs_radio, self.unigaze_radio, self.mp_radio):
            self.group.addButton(r)
        if nvidia_ok:
            text = (f"✓ {gpu.name} with {gpu.memory_mb / 1024:.0f} GB is ready. The GPU is only used while tracking; "
                    "its memory is released when you press Esc.")
        elif gpu:
            text = "Your NVIDIA GPU needs PyTorch: run <code>pip install -e .[deep]</code>, then pick the engine in Settings."
        else:
            text = "No NVIDIA GPU found, so the CPU engine will be used."
        note = QLabel(text)
        note.setWordWrap(True)
        self.l2cs_radio.setEnabled(nvidia_ok)
        self.unigaze_radio.setEnabled(nvidia_ok)
        {"l2cs": self.l2cs_radio if nvidia_ok else self.auto_radio,
         "unigaze": self.unigaze_radio if nvidia_ok else self.auto_radio,
         "mediapipe": self.mp_radio}.get(settings.backend, self.auto_radio).setChecked(True)
        lay = QVBoxLayout(self)
        for r in (self.auto_radio, self.l2cs_radio, self.unigaze_radio, self.mp_radio):
            lay.addWidget(r)
        lay.addWidget(note)
        lay.addStretch(1)

    def validatePage(self) -> bool:  # noqa: N802
        self.settings.backend = ("l2cs" if self.l2cs_radio.isChecked()
                                 else "unigaze" if self.unigaze_radio.isChecked()
                                 else "mediapipe" if self.mp_radio.isChecked() else "auto")
        return True


class ReadyPage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Calibrate")
        lbl = QLabel(
            "Next comes a ~3-minute calibration that teaches the tracker how <b>your</b> eyes map to "
            "<b>your</b> screen:<br><br>"
            "1. Look at each dot until it disappears.<br>"
            "2. Follow a moving dot with your eyes.<br>"
            "3. Follow on-screen prompts to look away (left, right, up, keyboard, eyes closed).<br>"
            "4. Look at a few more dots to check accuracy.<br><br>"
            "<b>Tips:</b> sit as you normally do (50–70 cm away), light on your face, keep your head "
            "fairly still. Press <b>Esc</b> any time to cancel.<br><br>"
            "Click <b>Finish</b> to start calibrating.")
        lbl.setWordWrap(True)
        QVBoxLayout(self).addWidget(lbl)


class SetupWizard(QWizard):
    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Gazelle — Setup")
        self.setWizardStyle(QWizard.ModernStyle)
        self.settings = copy.deepcopy(settings)
        self.camera_page = CameraPage(self.settings)
        self.addPage(WelcomePage())
        self.addPage(self.camera_page)
        self.addPage(BackendPage(self.settings))
        self.addPage(ReadyPage())
        self.resize(560, 520)

    def result_settings(self) -> Settings:
        s = copy.deepcopy(self.settings)
        s.first_run_complete = True
        return s

    def done(self, r: int) -> None:
        self.camera_page.shutdown()
        super().done(r)
