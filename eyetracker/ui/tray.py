"""System-tray icon and menu (the app has no main window)."""
from __future__ import annotations

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

STATE_COLORS = {
    "idle": "#9CA3AF", "tracking": "#22C55E", "calibrating": "#F59E0B",
    "testing": "#F59E0B", "error": "#EF4444", "eye_mouse": "#8B5CF6",
}
TRACKING_STATES = ("tracking", "eye_mouse")
STATE_LABELS = {
    "idle": "Idle — hold Ctrl and wiggle the mouse to start",
    "tracking": "Tracking", "calibrating": "Calibrating", "testing": "Accuracy test",
    "error": "Error", "eye_mouse": "Eye mouse on — Esc to leave",
}
EYE_MOUSE_TEXT = "Eye mouse (Ctrl+Shift+A)"


def make_icon(color: str) -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor("#111827"), 4))
    p.setBrush(QBrush(QColor("white")))
    p.drawEllipse(QPointF(32, 32), 28, 18)              # eye outline
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(QColor(color)))
    p.drawEllipse(QPointF(32, 32), 12, 12)              # iris = state colour
    p.setBrush(QBrush(QColor("#111827")))
    p.drawEllipse(QPointF(32, 32), 5, 5)
    p.end()
    return QIcon(pm)


class TrayIcon(QSystemTrayIcon):
    start_requested = Signal()
    eye_mouse_requested = Signal()          # toggle eye-mouse mode (only offered while tracking)
    stop_requested = Signal()
    recalibrate_requested = Signal()
    accuracy_test_requested = Signal()
    reanchor_requested = Signal()
    mirror_requested = Signal()
    wink_training_requested = Signal()
    heatmap_requested = Signal()
    debug_requested = Signal()
    settings_requested = Signal()
    quit_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._state = "idle"
        self._menu = QMenu()
        self._toggle = QAction("Start tracking", self._menu)
        self._toggle.triggered.connect(self._on_toggle)
        self._menu.addAction(self._toggle)
        self._eye_mouse = QAction(EYE_MOUSE_TEXT, self._menu)
        self._eye_mouse.setCheckable(True)
        self._eye_mouse.triggered.connect(self._on_eye_mouse)
        self._menu.addAction(self._eye_mouse)
        self._menu.addSeparator()
        for text, sig in (("Recalibrate…", self.recalibrate_requested),
                          ("Quick re-anchor…", self.reanchor_requested),
                          ("Train winks…", self.wink_training_requested),
                          ("Accuracy test…", self.accuracy_test_requested),
                          ("Measure webcam position (mirror)…", self.mirror_requested),
                          ("Show heatmap…", self.heatmap_requested),
                          ("Debug view…", self.debug_requested),
                          ("Settings…", self.settings_requested)):
            act = QAction(text, self._menu)
            act.triggered.connect(sig.emit)
            self._menu.addAction(act)
        self._menu.addSeparator()
        quit_act = QAction("Quit", self._menu)
        quit_act.triggered.connect(self.quit_requested.emit)
        self._menu.addAction(quit_act)
        self.setContextMenu(self._menu)
        self.activated.connect(self._on_activated)
        self.set_state("idle")

    def _on_toggle(self) -> None:
        (self.stop_requested if self._state in TRACKING_STATES else self.start_requested).emit()

    def _on_eye_mouse(self) -> None:
        self._eye_mouse.setChecked(self._state == "eye_mouse")     # the app's next set_state decides
        self.eye_mouse_requested.emit()

    def _on_activated(self, reason) -> None:
        if reason == QSystemTrayIcon.DoubleClick:
            self.settings_requested.emit()

    def set_state(self, state: str, detail: str = "") -> None:
        self._state = state
        self.setIcon(make_icon(STATE_COLORS.get(state, STATE_COLORS["idle"])))
        label = STATE_LABELS.get(state, state.title())
        self.setToolTip(f"Eye Tracker — {label}" + (f": {detail}" if detail else ""))
        self._toggle.setText("Stop tracking" if state in TRACKING_STATES else "Start tracking")
        self._eye_mouse.setEnabled(state in TRACKING_STATES)
        self._eye_mouse.setChecked(state == "eye_mouse")

    @property
    def eye_mouse_action(self) -> QAction:
        return self._eye_mouse

    def menu_action_texts(self) -> list[str]:
        return [a.text() for a in self._menu.actions() if not a.isSeparator()]
