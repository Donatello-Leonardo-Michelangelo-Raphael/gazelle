"""Settings dialog, organised in four short tabs so it fits small / high-DPI screens.

Tabs: Camera · Engine & accuracy · Circle · Activation & logging
"""
from __future__ import annotations

import copy

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QFrame, QGroupBox, QLabel, QPushButton, QScrollArea, QSlider, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from eyetracker.backends.base import DEEP_BACKENDS, ENGINE_TITLES, gpu_info, resolve_backend, torch_installed
from eyetracker.camera import CameraInfo, camera_kwargs
from eyetracker.config import EYE_MOUSE_RANGES, Settings
from eyetracker.model.profile import profile_path

BACKEND_ITEMS = [("Auto: NVIDIA GPU when available (recommended)", "auto"),
                 ("NVIDIA GPU: L2CS-Net deep model", "l2cs"),
                 ("NVIDIA GPU: UniGaze (newer; steadier when you move, non-commercial licence)", "unigaze"),
                 ("CPU: MediaPipe", "mediapipe")]
DEVICE_ITEMS = [("Auto", "auto"), ("NVIDIA GPU (CUDA)", "cuda"), ("CPU (slow)", "cpu")]
RESOLUTION_ITEMS = [("1280 × 720 (sharper eyes, recommended)", (1280, 720)), ("640 × 480", (640, 480))]
EXPOSURE_ITEMS = [("Smart: follows your light (recommended)", "smart"), ("Camera auto", None), ("−5 (brighter)", -5.0), ("−6 (steady 30 fps)", -6.0),
                  ("−7 (darker)", -7.0), ("−8 (darkest)", -8.0)]

GAZE_MODEL_ITEMS = [("Geometric + correction (recommended)", "geometric+res"),
                    ("Geometric", "geometric"), ("Ridge (classic)", "ridge")]
SMOOTHING_ITEMS = [("Fixation-aware (recommended)", "fixation"), ("One-Euro", "one_euro"), ("Kalman", "kalman"), ("None (debug)", "none")]
COLOR_PRESETS = [("Neon magenta (default)", "#FF00FF"), ("Neon green", "#39FF14"),
                 ("Bright yellow", "#FFEA00"), ("Cyan", "#00E5FF"), ("Red", "#FF1744")]


def gpu_status_text() -> str:
    gpu, has_torch = gpu_info(), torch_installed()
    if gpu and has_torch:
        return f"✓ {gpu.name} · {gpu.memory_mb / 1024:.0f} GB · ready"
    if gpu:
        return f"{gpu.name} found, but PyTorch isn't installed (pip install -e .[deep])"
    return "No NVIDIA GPU detected: the CPU engine (MediaPipe) will be used"


def _slider(lo: int, hi: int, value: int) -> QSlider:
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    return s


def _scroll_tab(content: QWidget) -> QScrollArea:
    """Wrap a tab's content so it can scroll on very small screens."""
    area = QScrollArea()
    area.setWidget(content)
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    return area


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, cameras: list[CameraInfo], preview: bool = True, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Eye Tracker — Settings")
        self._orig = copy.deepcopy(settings)
        self._cameras = list(cameras)
        self._color = settings.overlay.color
        self.tabs = QTabWidget()

        # ================================================================ Camera
        cam = QWidget()
        cam_l = QVBoxLayout(cam)
        self.camera_combo = QComboBox()
        for c in self._cameras:
            self.camera_combo.addItem(c.name, c.index)
        names = [c.name.lower() for c in self._cameras]
        if settings.camera_name and settings.camera_name.lower() in names:
            self.camera_combo.setCurrentIndex(names.index(settings.camera_name.lower()))
        elif settings.camera_name:
            self.camera_combo.insertItem(0, f"{settings.camera_name} (not connected)", None)
            self.camera_combo.setCurrentIndex(0)
        cam_l.addWidget(QLabel("Webcam on top of your main screen:"))
        cam_l.addWidget(self.camera_combo)
        self.resolution_combo = QComboBox()
        for text, res in RESOLUTION_ITEMS:
            self.resolution_combo.addItem(text, res)
        cur_res = (settings.camera_width, settings.camera_height)
        self.resolution_combo.setCurrentIndex(next((i for i, (_, r) in enumerate(RESOLUTION_ITEMS) if r == cur_res), 0))
        self.exposure_combo = QComboBox()
        for text, ex in EXPOSURE_ITEMS:
            self.exposure_combo.addItem(text, ex)
        known = [ex for _, ex in EXPOSURE_ITEMS]
        current = "smart" if settings.camera_smart_exposure else settings.camera_exposure
        if current not in known:
            self.exposure_combo.addItem(f"{current:g}", current)
            known.append(current)
        self.exposure_combo.setCurrentIndex(known.index(current))
        row = QHBoxLayout()
        row.addWidget(QLabel("Resolution"))
        row.addWidget(self.resolution_combo, 1)
        row.addWidget(QLabel("Exposure"))
        row.addWidget(self.exposure_combo)
        cam_l.addLayout(row)
        hint = QLabel("Smart exposure keeps your face and eyes well lit as the light changes, without losing "
                      "frame rate (camera auto drops to ~19 fps indoors at 720p). Changing resolution means "
                      "recalibrating.")
        hint.setWordWrap(True)
        cam_l.addWidget(hint)
        self.preview = None
        if preview:
            from eyetracker.ui.widgets import CameraPreview
            self.preview = CameraPreview(self)
            self.preview.setFixedSize(320, 240)
            cam_l.addWidget(self.preview, alignment=Qt.AlignCenter)
        cam_l.addStretch(1)
        self.tabs.addTab(_scroll_tab(cam), "Camera")

        # ================================================================ Engine & accuracy
        eng = QWidget()
        f = QFormLayout(eng)
        self.backend_combo = QComboBox()
        for text, key in BACKEND_ITEMS:
            self.backend_combo.addItem(text, key)
        self.backend_combo.setCurrentIndex(max(0, self.backend_combo.findData(settings.backend)))
        f.addRow("Engine", self.backend_combo)
        self.device_combo = QComboBox()
        for text, key in DEVICE_ITEMS:
            self.device_combo.addItem(text, key)
        self.device_combo.setCurrentIndex(max(0, self.device_combo.findData(settings.device)))
        f.addRow("GPU engine device", self.device_combo)
        self.gpu_status_label = QLabel(gpu_status_text())
        self.gpu_status_label.setWordWrap(True)
        f.addRow("NVIDIA GPU", self.gpu_status_label)
        self.standby_check = QCheckBox("Fast start: keep the NVIDIA engine pre-loaded\n(~600 MB RAM while idle, no GPU memory)")
        self.standby_check.setChecked(settings.engine_standby)
        f.addRow("", self.standby_check)
        self.profile_status_label = QLabel()
        f.addRow("Calibration", self.profile_status_label)
        self.model_combo = QComboBox()
        for text, key in GAZE_MODEL_ITEMS:
            self.model_combo.addItem(text, key)
        self.model_combo.setCurrentIndex(max(0, self.model_combo.findData(settings.gaze_model)))
        self.model_combo.setToolTip("How calibration maps the NVIDIA engine's gaze angles to the screen.\n"
                                    "Geometric models follow you when you lean or move; takes effect at the\n"
                                    "next calibration or quick re-anchor. MediaPipe always uses Ridge.")
        f.addRow("Gaze model", self.model_combo)
        self.smoothing_combo = QComboBox()
        for text, key in SMOOTHING_ITEMS:
            self.smoothing_combo.addItem(text, key)
        self.smoothing_combo.setCurrentIndex(max(0, self.smoothing_combo.findData(settings.smoothing)))
        f.addRow("Smoothing", self.smoothing_combo)
        self.smoothing_slider = _slider(0, 100, round(settings.smoothing_strength * 100))
        f.addRow("Smoothing strength", self.smoothing_slider)
        self.distance_spin = QDoubleSpinBox()
        self.distance_spin.setRange(30, 150)
        self.distance_spin.setSuffix(" cm")
        self.distance_spin.setValue(settings.viewing_distance_cm)
        f.addRow("Viewing distance", self.distance_spin)
        self.screen_cm_spin = QDoubleSpinBox()
        self.screen_cm_spin.setRange(0, 300)
        self.screen_cm_spin.setSpecialValueText("auto (from Windows)")
        self.screen_cm_spin.setSuffix(" cm")
        self.screen_cm_spin.setValue(settings.screen_width_cm or 0)
        f.addRow("Screen width", self.screen_cm_spin)
        self.tabs.addTab(_scroll_tab(eng), "Engine && accuracy")

        # ================================================================ Circle
        circ = QWidget()
        cf = QFormLayout(circ)
        self.color_preset_combo = QComboBox()
        for text, hexcol in COLOR_PRESETS:
            self.color_preset_combo.addItem(text, hexcol)
        self.color_preset_combo.addItem("Custom…", None)
        i = self.color_preset_combo.findData(self._color.upper())
        self.color_preset_combo.setCurrentIndex(i if i >= 0 else self.color_preset_combo.count() - 1)
        self.color_preset_combo.activated.connect(self._on_color_preset)
        cf.addRow("Colour", self.color_preset_combo)
        self.color_button = QPushButton()
        self.color_button.clicked.connect(self._pick_color)
        self._update_color_button()
        cf.addRow("", self.color_button)
        self.radius_spin = QSpinBox()
        self.radius_spin.setRange(4, 80)
        self.radius_spin.setSuffix(" px")
        self.radius_spin.setValue(settings.overlay.circle_radius)
        cf.addRow("Radius", self.radius_spin)
        self.opacity_slider = _slider(10, 100, round(settings.overlay.opacity * 100))
        cf.addRow("Opacity", self.opacity_slider)
        self.edge_hint_check = QCheckBox("Arrow at the screen edge when looking away")
        self.edge_hint_check.setChecked(settings.overlay.show_edge_hint)
        cf.addRow(self.edge_hint_check)
        hint = QLabel("The circle always has a black and white outline, so it stays visible on any "
                      "background. It turns amber when you've moved since calibrating.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#6B7280;")
        cf.addRow(hint)
        self.tabs.addTab(_scroll_tab(circ), "Circle")

        # ================================================================ Activation & logging
        act = QWidget()
        af = QFormLayout(act)
        af.addRow(QLabel("Hold <b>Ctrl</b> and wiggle the mouse to start. <b>Esc</b> stops.<br>"
                         "While tracking, <b>Ctrl+Shift+A</b> turns the eye mouse on; <b>Esc</b> leaves it."))
        self.reversals_spin = QSpinBox()
        self.reversals_spin.setRange(1, 10)
        self.reversals_spin.setValue(settings.activation.min_reversals)
        af.addRow("Direction changes needed", self.reversals_spin)
        self.minpx_spin = QSpinBox()
        self.minpx_spin.setRange(5, 400)
        self.minpx_spin.setSuffix(" px")
        self.minpx_spin.setValue(settings.activation.min_px)
        af.addRow("Minimum swing", self.minpx_spin)
        self.window_spin = QSpinBox()
        self.window_spin.setRange(200, 3000)
        self.window_spin.setSuffix(" ms")
        self.window_spin.setValue(settings.activation.window_ms)
        af.addRow("Within", self.window_spin)
        af.addRow(self._eye_mouse_group(settings))
        self.learn_clicks_check = QCheckBox("Learn from my clicks: live accuracy correction\n"
                                            "(click positions + gaze numbers stored locally; no screenshots)")
        self.learn_clicks_check.setChecked(settings.learn_from_clicks)
        af.addRow(self.learn_clicks_check)
        self.logging_check = QCheckBox("Record gaze to CSV while tracking (for heatmaps)")
        self.logging_check.setChecked(settings.logging_enabled)
        af.addRow(self.logging_check)
        self.record_check = QCheckBox("Save calibration && accuracy-test recordings (face crops, stays on\n"
                                      "this PC) to measure and improve accuracy offline")
        self.record_check.setChecked(settings.record_sessions)
        af.addRow(self.record_check)
        self.recordings_label = QLabel()
        self.delete_recordings_button = QPushButton("Delete all recordings")
        self.delete_recordings_button.clicked.connect(self._delete_recordings)
        row = QHBoxLayout()
        row.addWidget(self.recordings_label, 1)
        row.addWidget(self.delete_recordings_button)
        af.addRow(row)
        self._update_recordings_label()
        self.tabs.addTab(_scroll_tab(act), "Activation && logging")

        # ================================================================ buttons + sizing
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root = QVBoxLayout(self)
        root.addWidget(self.tabs)
        root.addWidget(buttons)
        self._fit_to_screen()

        self.camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        self.resolution_combo.currentIndexChanged.connect(self._on_camera_changed)
        self.exposure_combo.currentIndexChanged.connect(self._on_camera_changed)
        self.backend_combo.currentIndexChanged.connect(self._update_profile_status)
        self.backend_combo.currentIndexChanged.connect(self._update_device_enabled)
        self.device_combo.currentIndexChanged.connect(self._update_profile_status)
        self._update_device_enabled()
        self._update_profile_status()
        self._on_camera_changed()

    # ------------------------------------------------------------------ helpers
    def _eye_mouse_group(self, settings: Settings) -> QGroupBox:
        """Eye mouse (Ctrl+Shift+A while tracking): dwell to latch the cursor, wink to click."""
        box = QGroupBox("Eye mouse")
        ef = QFormLayout(box)

        def spin(key: str, value: float, suffix: str, step: float, tip: str) -> QDoubleSpinBox:
            lo, hi = EYE_MOUSE_RANGES[key]
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2 if step < 0.1 else 1)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(value)
            sp.setToolTip(tip)
            return sp

        self.em_dwell_spin = spin("eye_mouse_dwell_s", settings.eye_mouse_dwell_s, " s", 0.05,
                                  "How long to hold your gaze near an object before the cursor latches onto it.")
        ef.addRow("Latch after", self.em_dwell_spin)
        self.em_radius_spin = spin("eye_mouse_radius_mult", settings.eye_mouse_radius_mult, " × jitter", 0.5,
                                   "Vicinity: how far from an object your gaze may be, in multiples of the gaze\n"
                                   "jitter your calibration measured (always 25-120 px).")
        ef.addRow("Vicinity", self.em_radius_spin)
        self.em_unlatch_s_spin = spin("eye_mouse_unlatch_s", settings.eye_mouse_unlatch_s, " s", 0.1,
                                      "Looking well away from the latched object this long releases it.")
        ef.addRow("Release after", self.em_unlatch_s_spin)
        self.em_unlatch_mult_spin = spin("eye_mouse_unlatch_mult", settings.eye_mouse_unlatch_mult, " × vicinity",
                                         0.5, "'Well away' = further than this from the latched object's edge.")
        ef.addRow("Release distance", self.em_unlatch_mult_spin)
        self.em_gap_spin = spin("double_blink_gap_s", settings.double_blink_gap_s, " s", 0.05,
                                "Double click: blink twice, the second blink starting within this time.")
        ef.addRow("Double-blink gap", self.em_gap_spin)
        hint = QLabel("Wink left = click · wink right = right-click · blink twice quickly = double-click. "
                      "Clicks only happen while the cursor is latched and you're still looking at it.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#6B7280;")
        ef.addRow(hint)
        return box

    def _fit_to_screen(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            self.setMaximumHeight(int(avail.height() * 0.85))
        self.resize(min(self.sizeHint().width(), 560), min(self.sizeHint().height(), self.maximumHeight()))

    def _selected_camera(self) -> tuple[str | None, int | None]:
        idx = self.camera_combo.currentData()
        if idx is None:   # "(not connected)" placeholder or no cameras
            return self._orig.camera_name, self._orig.camera_index
        return self.camera_combo.currentText(), int(idx)

    def _on_camera_changed(self) -> None:
        self._update_profile_status()
        if self.preview is not None:
            idx = self.camera_combo.currentData()
            if idx is None:
                self.preview.stop()
                self.preview.setText("Camera not connected")
            else:
                cs = self._camera_settings()
                self.preview.start(int(idx), smart_exposure=cs.camera_smart_exposure, **camera_kwargs(cs))

    def _camera_settings(self) -> Settings:
        s = copy.deepcopy(self._orig)
        s.camera_width, s.camera_height = self.resolution_combo.currentData()
        ex = self.exposure_combo.currentData()
        s.camera_smart_exposure = ex == "smart"
        if ex != "smart":
            s.camera_exposure = ex
        elif s.camera_exposure is None:
            s.camera_exposure = -6.0             # smart needs a numeric starting point
        return s

    def _update_device_enabled(self) -> None:
        self.device_combo.setEnabled(self.backend_combo.currentData() in DEEP_BACKENDS)

    def _update_profile_status(self) -> None:
        name, _ = self._selected_camera()
        choice = resolve_backend(self.backend_combo.currentData(), self.device_combo.currentData(),
                                 gpu_info(), torch_installed())
        engine = f"{ENGINE_TITLES[choice.backend]}, NVIDIA engine" if choice.backend in DEEP_BACKENDS else "MediaPipe"
        if name and profile_path(name, choice.backend).exists():
            self.profile_status_label.setText(f"✓ Calibrated ({engine})")
        else:
            self.profile_status_label.setText(f"⚠ Calibration needed ({engine})")

    def _on_color_preset(self) -> None:
        hexcol = self.color_preset_combo.currentData()
        if hexcol is None:
            self._pick_color()
        else:
            self._color = hexcol
            self._update_color_button()

    def _pick_color(self) -> None:
        c = QColorDialog.getColor(QColor(self._color), self, "Circle colour")
        if c.isValid():
            self._color = c.name().upper()
            self._update_color_button()

    def _update_color_button(self) -> None:
        self.color_button.setText(f"{self._color}  (click for a custom colour)")
        self.color_button.setStyleSheet(f"background:{self._color};color:black;font-weight:bold;")

    # ------------------------------------------------------------------ result
    def result_settings(self) -> Settings:
        s = copy.deepcopy(self._orig)
        s.camera_name, s.camera_index = self._selected_camera()
        cam = self._camera_settings()
        s.camera_width, s.camera_height = cam.camera_width, cam.camera_height
        s.camera_smart_exposure, s.camera_exposure = cam.camera_smart_exposure, cam.camera_exposure
        s.backend = self.backend_combo.currentData()
        s.device = self.device_combo.currentData()
        s.gaze_model = self.model_combo.currentData()
        s.smoothing = self.smoothing_combo.currentData()
        s.smoothing_strength = self.smoothing_slider.value() / 100.0
        s.viewing_distance_cm = float(self.distance_spin.value())
        s.screen_width_cm = float(self.screen_cm_spin.value()) or None
        s.overlay.circle_radius = self.radius_spin.value()
        s.overlay.color = self._color
        s.overlay.opacity = self.opacity_slider.value() / 100.0
        s.overlay.show_edge_hint = self.edge_hint_check.isChecked()
        s.activation.min_reversals = self.reversals_spin.value()
        s.activation.min_px = self.minpx_spin.value()
        s.activation.window_ms = self.window_spin.value()
        s.logging_enabled = self.logging_check.isChecked()
        s.engine_standby = self.standby_check.isChecked()
        s.learn_from_clicks = self.learn_clicks_check.isChecked()
        s.record_sessions = self.record_check.isChecked()
        s.eye_mouse_dwell_s = float(self.em_dwell_spin.value())
        s.eye_mouse_radius_mult = float(self.em_radius_spin.value())
        s.eye_mouse_unlatch_s = float(self.em_unlatch_s_spin.value())
        s.eye_mouse_unlatch_mult = float(self.em_unlatch_mult_spin.value())
        s.double_blink_gap_s = float(self.em_gap_spin.value())
        return s

    # ------------------------------------------------------------------ recordings
    def _update_recordings_label(self) -> None:
        from eyetracker.recording.session import list_sessions, sessions_root
        paths = list_sessions()
        size = sum(f.stat().st_size for f in sessions_root().rglob("*") if f.is_file()) if paths else 0
        self.recordings_label.setText(f"{len(paths)} recording(s), {size / 1e6:.0f} MB")
        self.delete_recordings_button.setEnabled(bool(paths))

    def _delete_recordings(self) -> None:
        from PySide6.QtWidgets import QMessageBox
        from eyetracker.recording.session import delete_all_sessions
        if QMessageBox.question(self, "Delete recordings", "Delete all saved calibration and accuracy-test "
                                "recordings? Your calibration itself is kept.") == QMessageBox.Yes:
            delete_all_sessions()
            self._update_recordings_label()

    def done(self, r: int) -> None:
        if self.preview is not None:
            self.preview.stop()
        super().done(r)
