"""Transparent, click-through, always-on-top window that draws the gaze circle / edge arrow, and in
eye-mouse mode the dwell ring (fills while you hold your gaze) and a box around the latched object.

"""
from __future__ import annotations

import math
import sys

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtCore import QRectF
from PySide6.QtGui import QBrush, QColor, QFont, QGuiApplication, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from eyetracker.config import OverlaySettings
from eyetracker.geometry import ScreenRect, edge_point
from eyetracker.model.onscreen import GazeState

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000


def apply_click_through(widget: QWidget) -> bool:
    """Set the Win32 extended styles that make the window ignore the mouse. False elsewhere."""
    if sys.platform != "win32" or QGuiApplication.platformName() != "windows":
        return False
    import ctypes
    user32 = ctypes.windll.user32
    hwnd = int(widget.winId())
    style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    style |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
    return True


DRIFT_COLOR = "#FFB000"      # amber: "you've moved since calibrating"
OUTLINE_DARK = QColor(0, 0, 0, 235)
OUTLINE_LIGHT = QColor(255, 255, 255, 245)
EYE_MOUSE_COLOR = "#8B5CF6"  # violet: the tray colour of eye-mouse mode


class GazeOverlay(QWidget):
    EASE = 0.55          # fraction of the remaining distance covered per repaint tick (~60 Hz)
    RING = 3.5           # width of the coloured ring (px)
    DWELL_GAP = 9.0      # the dwell ring sits this far outside the gaze circle
    BOX_PAD = 3.0        # the latched box sits this far outside the object's rectangle

    def __init__(self, screen: ScreenRect, settings: OverlaySettings, parent=None):
        super().__init__(parent)
        self.screen_rect = screen
        self.settings = settings
        self.circle_visible = False
        self.drift = False
        self.warning: str | None = None     # small amber banner at the top centre (hard light)
        self.circle_pos: tuple[float, float] | None = None
        self.arrow: tuple[float, float, float] | None = None
        self._display: tuple[float, float] | None = None
        # eye-mouse mode (set_eye_mouse): None / 0 = nothing drawn
        self.eye_mouse_active = False
        self.dwell_progress = 0.0
        self.dwell_point: tuple[float, float] | None = None
        self.latched_rect: tuple[float, float, float, float] | None = None   # left, top, right, bottom

        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                            | Qt.WindowDoesNotAcceptFocus | Qt.WindowTransparentForInput)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setGeometry(screen.x, screen.y, screen.width, screen.height)

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    # ------------------------------------------------------------------ public API
    def update_sample(self, sample) -> None:
        self.drift = bool(getattr(sample, "drift", False))
        if sample.state is GazeState.ON_SCREEN and sample.x is not None:
            self.circle_visible = True
            self.circle_pos = (float(sample.x), float(sample.y))
            self.arrow = None
            if self._display is None:
                self._display = self.circle_pos
        elif sample.state is GazeState.OFF_SCREEN and sample.direction is not None and self.settings.show_edge_hint:
            self.circle_visible = False
            self.arrow = edge_point(self.screen_rect, sample.direction, inset=24)
            self._display = None
        else:
            self.circle_visible = False
            self.arrow = None
            self._display = None
        self.update()

    def set_eye_mouse(self, progress: float, dwell_point: tuple[float, float] | None,
                      latched_rect: tuple[float, float, float, float] | None) -> None:
        """Eye-mouse feedback in screen (logical) px: a ring around dwell_point filled to `progress`
        (0..1) and a thin box around latched_rect (left, top, right, bottom)."""
        progress = max(0.0, min(1.0, float(progress or 0.0)))
        point = (float(dwell_point[0]), float(dwell_point[1])) if dwell_point is not None else None
        rect = tuple(float(v) for v in latched_rect) if latched_rect is not None else None
        state = (True, progress, point, rect)
        if state != (self.eye_mouse_active, self.dwell_progress, self.dwell_point, self.latched_rect):
            self.eye_mouse_active, self.dwell_progress, self.dwell_point, self.latched_rect = state
            self.update()

    def clear_eye_mouse(self) -> None:
        """Leave eye-mouse mode: no ring, no box."""
        if self.eye_mouse_active or self.dwell_point is not None or self.latched_rect is not None:
            self.eye_mouse_active, self.dwell_progress, self.dwell_point, self.latched_rect = False, 0.0, None, None
            self.update()

    def set_warning(self, text: str | None) -> None:
        if text != self.warning:
            self.warning = text
            self.update()

    def apply_settings(self, settings: OverlaySettings) -> None:
        self.settings = settings
        self.update()

    def set_screen(self, screen: ScreenRect) -> None:
        self.screen_rect = screen
        self.setGeometry(screen.x, screen.y, screen.width, screen.height)

    # ------------------------------------------------------------------ Qt events
    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        apply_click_through(self)
        self._timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    def _tick(self) -> None:
        if self.circle_visible and self.circle_pos and self._display:
            dx = self.circle_pos[0] - self._display[0]
            dy = self.circle_pos[1] - self._display[1]
            if abs(dx) > 0.3 or abs(dy) > 0.3:
                self._display = (self._display[0] + self.EASE * dx, self._display[1] + self.EASE * dy)
                self.update()

    def _draw_warning(self, p: QPainter, text: str) -> None:
        f = QFont("Segoe UI", 10)
        f.setBold(True)
        p.setFont(f)
        w = min(self.width() * 0.7, p.fontMetrics().horizontalAdvance(text) + 28)
        rect = QRectF((self.width() - w) / 2, 4, w, 26)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(180, 83, 9, 220))
        p.drawRoundedRect(rect, 8, 8)
        p.setPen(QPen(QColor("#FFFFFF")))
        p.drawText(rect, Qt.AlignCenter, text)

    def _draw_eye_mouse(self, p: QPainter, ox: float, oy: float) -> None:
        violet = QColor(EYE_MOUSE_COLOR)
        if self.latched_rect is not None:
            left, top, right, bottom = self.latched_rect
            pad = self.BOX_PAD
            box = QRectF(left - ox - pad, top - oy - pad, right - left + 2 * pad, bottom - top + 2 * pad)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(OUTLINE_DARK, 4.0))
            p.drawRoundedRect(box, 4, 4)
            p.setPen(QPen(violet, 2.0))
            p.drawRoundedRect(box, 4, 4)
        if self.dwell_point is not None and self.dwell_progress > 0.0:
            x, y = self.dwell_point
            r = float(self.settings.circle_radius) + self.DWELL_GAP
            arc = QRectF(x - ox - r, y - oy - r, 2 * r, 2 * r)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(0, 0, 0, 110), 4.0))
            p.drawEllipse(arc)                                   # faint track
            span = -int(round(self.dwell_progress * 360 * 16))   # clockwise from 12 o'clock (1/16 degrees)
            p.setPen(QPen(OUTLINE_DARK, 6.0, Qt.SolidLine, Qt.FlatCap))
            p.drawArc(arc, 90 * 16, span)
            p.setPen(QPen(violet, 3.5, Qt.SolidLine, Qt.FlatCap))
            p.drawArc(arc, 90 * 16, span)

    def current_color(self) -> QColor:
        return QColor(DRIFT_COLOR if self.drift else self.settings.color)

    def paintEvent(self, event) -> None:  # noqa: N802
        """High-contrast pointer: black outline + white band + bright coloured ring + centre dot.

        The dark/light double outline keeps it visible on white pages, dark themes and photos alike.
        """
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.warning:
            self._draw_warning(p, self.warning)
        p.setOpacity(self.settings.opacity)
        color = self.current_color()
        ox, oy = self.screen_rect.x, self.screen_rect.y
        if self.eye_mouse_active:
            self._draw_eye_mouse(p, ox, oy)
        if self.circle_visible and (self._display or self.circle_pos):
            x, y = self._display or self.circle_pos
            c = QPointF(x - ox, y - oy)
            r = float(self.settings.circle_radius)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(OUTLINE_DARK, self.RING + 5))
            p.drawEllipse(c, r, r)
            p.setPen(QPen(OUTLINE_LIGHT, self.RING + 2.5))
            p.drawEllipse(c, r, r)
            p.setPen(QPen(color, self.RING))
            p.drawEllipse(c, r, r)
            p.setPen(QPen(OUTLINE_DARK, 1.5))
            p.setBrush(QBrush(color))
            p.drawEllipse(c, 4.0, 4.0)
        elif self.arrow is not None:
            x, y, angle = self.arrow
            size = 20.0
            pts = [(size, 0.0), (-size * 0.7, -size * 0.65), (-size * 0.35, 0.0), (-size * 0.7, size * 0.65)]
            ca, sa = math.cos(angle), math.sin(angle)
            poly = QPolygonF([QPointF(x - ox + px * ca - py * sa, y - oy + px * sa + py * ca) for px, py in pts])
            p.setOpacity(self.settings.opacity * 0.85)
            p.setPen(QPen(OUTLINE_DARK, 4.0))
            p.setBrush(QBrush(color))
            p.drawPolygon(poly)
            p.setPen(QPen(OUTLINE_LIGHT, 1.5))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(poly)
        p.end()
