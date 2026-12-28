"""Base class for full-screen, frameless, always-on-top windows on the primary monitor."""
from __future__ import annotations

import sys
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from eyetracker.geometry import ScreenRect

BG = QColor("#1F2937")
WARN_BG = QColor(180, 83, 9, 235)       # amber banner for live warnings (hard light)
FG = QColor("#F9FAFB")
DOT = QColor("#F59E0B")


def chime() -> None:
    if sys.platform == "win32":
        try:
            import winsound
            winsound.MessageBeep(winsound.MB_OK)
            return
        except Exception:  # pragma: no cover
            pass
    QApplication.beep()


class PausableClock:
    """Seconds since start, excluding paused intervals."""

    def __init__(self):
        self._elapsed = 0.0
        self._started_at: float | None = None

    def start(self) -> None:
        if self._started_at is None:
            self._started_at = time.monotonic()

    def pause(self) -> None:
        if self._started_at is not None:
            self._elapsed += time.monotonic() - self._started_at
            self._started_at = None

    @property
    def running(self) -> bool:
        return self._started_at is not None

    def now(self) -> float:
        extra = time.monotonic() - self._started_at if self._started_at is not None else 0.0
        return self._elapsed + extra


class FullScreenStage(QWidget):
    cancelled = Signal()

    def __init__(self, screen: ScreenRect, parent=None):
        super().__init__(parent)
        self.screen_rect = screen
        self.light_warning: str | None = None     # set by the app while the light on the face is bad
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setGeometry(screen.x, screen.y, screen.width, screen.height)
        self.setCursor(Qt.BlankCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self._repaint = QTimer(self)
        self._repaint.setInterval(16)
        self._repaint.timeout.connect(self._tick)

    def open(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus()
        self._repaint.start()

    def close_stage(self) -> None:
        self._repaint.stop()
        self.close()

    def _tick(self) -> None:  # override for per-frame logic
        self.update()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Escape:
            self.cancel()
        else:
            super().keyPressEvent(event)

    def cancel(self) -> None:
        self.close_stage()
        self.cancelled.emit()

    # ------------------------------------------------------------- drawing helpers
    def local(self, x: float, y: float) -> QPointF:
        return QPointF(x - self.screen_rect.x, y - self.screen_rect.y)

    def draw_background(self, p: QPainter) -> None:
        p.fillRect(self.rect(), BG)

    def draw_dot(self, p: QPainter, x: float, y: float, radius: float = 14.0) -> None:
        c = self.local(x, y)
        p.setPen(Qt.NoPen)
        p.setBrush(DOT)
        p.drawEllipse(c, radius, radius)
        p.setBrush(QColor("#111827"))
        p.drawEllipse(c, 3, 3)

    def set_light_warning(self, text: str | None) -> None:
        if text != self.light_warning:
            self.light_warning = text
            self.update()

    def draw_warning_banner(self, p: QPainter, text: str | None = None) -> None:
        """Amber banner across the top centre (above the top row of dots, which sit ≥ 8 % down)."""
        text = text if text is not None else self.light_warning
        if not text:
            return
        f = QFont("Segoe UI", 13)
        f.setBold(True)
        p.setFont(f)
        w = min(self.width() * 0.8, p.fontMetrics().horizontalAdvance(text) + 40)
        rect = QRectF((self.width() - w) / 2, 6, w, 36)
        p.setPen(Qt.NoPen)
        p.setBrush(WARN_BG)
        p.drawRoundedRect(rect, 10, 10)
        p.setPen(QPen(FG))
        p.drawText(rect, Qt.AlignCenter | Qt.TextWordWrap, text)

    def draw_chips(self, p, chips) -> None:
        """Chips in a row along the bottom edge (below the lowest dots): green ok, amber warn, grey info."""
        if not chips:
            return
        colors = {"ok": QColor(6, 95, 70, 235), "warn": QColor(180, 83, 9, 235), "info": QColor(55, 65, 81, 235)}
        f = QFont("Segoe UI", 12)
        f.setBold(True)
        p.setFont(f)
        fm = p.fontMetrics()
        widths = [fm.horizontalAdvance(c.text) + 28 for c in chips]
        gap, hgt = 10, 30
        x = (self.width() - sum(widths) - gap * (len(chips) - 1)) / 2
        y = self.height() - hgt - 8
        for c, w in zip(chips, widths):
            rect = QRectF(x, y, w, hgt)
            p.setPen(Qt.NoPen)
            p.setBrush(colors.get(c.state, colors["info"]))
            p.drawRoundedRect(rect, 9, 9)
            if c.progress is not None:
                p.setBrush(QColor(249, 250, 251, 200))
                p.drawRoundedRect(QRectF(x + 6, y + hgt - 6, (w - 12) * max(0.0, min(c.progress, 1.0)), 3), 1.5, 1.5)
            p.setPen(QPen(QColor("#F9FAFB")))
            p.drawText(rect, Qt.AlignCenter, c.text)
            x += w + gap

    def draw_text(self, p: QPainter, text: str, size: int = 28, y_frac: float = 0.5,
                  height_frac: float = 0.5) -> None:
        p.setPen(QPen(FG))
        f = QFont("Segoe UI", size)
        p.setFont(f)
        h = self.height()
        rect = QRectF(self.width() * 0.08, h * y_frac - h * height_frac / 2, self.width() * 0.84, h * height_frac)
        p.drawText(rect, Qt.AlignCenter | Qt.TextWordWrap, text)

    def draw_page(self, p: QPainter, title: str, body: str, footer: str = "", body_size: int = 19) -> None:
        """Instruction page: centred title, left-aligned body in a centred column, centred footer."""
        w, h = self.width(), self.height()
        p.setPen(QPen(FG))
        f = QFont("Segoe UI", 30)
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRectF(w * 0.08, h * 0.06, w * 0.84, h * 0.12), Qt.AlignCenter | Qt.TextWordWrap, title)
        p.setFont(QFont("Segoe UI", body_size))
        p.drawText(QRectF(w * 0.17, h * 0.20, w * 0.66, h * 0.66), Qt.AlignLeft | Qt.AlignVCenter | Qt.TextWordWrap,
                   body)
        if footer:
            f = QFont("Segoe UI", 17)
            f.setBold(True)
            p.setFont(f)
            p.drawText(QRectF(w * 0.08, h * 0.87, w * 0.84, h * 0.1), Qt.AlignCenter | Qt.TextWordWrap, footer)
