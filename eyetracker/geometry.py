"""Screen rectangle maths, visual angle conversions and edge-arrow placement.

"""
from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_SCREEN_WIDTH_CM = 34.5   # 15.6" 16:9 laptop panel, used if Windows can't tell us


@dataclass(frozen=True)
class ScreenRect:
    x: int
    y: int
    width: int
    height: int

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    def contains(self, px: float, py: float, margin: float = 0.0) -> bool:
        return (self.x - margin <= px <= self.x + self.width + margin
                and self.y - margin <= py <= self.y + self.height + margin)

    def normalize(self, px: float, py: float) -> tuple[float, float]:
        return ((px - self.x) / self.width, (py - self.y) / self.height)

    def outside_distance(self, px: float, py: float) -> float:
        dx = max(self.x - px, 0.0, px - (self.x + self.width))
        dy = max(self.y - py, 0.0, py - (self.y + self.height))
        return math.hypot(dx, dy)


def px_per_degree(screen_width_px: int, screen_width_cm: float, distance_cm: float) -> float:
    px_per_cm = screen_width_px / screen_width_cm
    return px_per_cm * 2.0 * distance_cm * math.tan(math.radians(0.5))


def px_to_degrees(px: float, screen_width_px: int, screen_width_cm: float, distance_cm: float) -> float:
    px_per_cm = screen_width_px / screen_width_cm
    return math.degrees(2.0 * math.atan((px / px_per_cm) / (2.0 * distance_cm)))


def edge_point(screen: ScreenRect, direction: tuple[float, float],
               inset: float = 24.0) -> tuple[float, float, float]:
    """Where a ray from the screen centre along `direction` meets the edge (moved `inset` inward).

    Returns (x, y, angle_radians).
    """
    dx, dy = float(direction[0]), float(direction[1])
    norm = math.hypot(dx, dy)
    cx, cy = screen.center
    if norm < 1e-12:
        return cx, cy, 0.0
    dx, dy = dx / norm, dy / norm
    half_w = max(screen.width / 2.0 - inset, 0.0)
    half_h = max(screen.height / 2.0 - inset, 0.0)
    tx = half_w / abs(dx) if abs(dx) > 1e-12 else math.inf
    ty = half_h / abs(dy) if abs(dy) > 1e-12 else math.inf
    t = min(tx, ty)
    return cx + t * dx, cy + t * dy, math.atan2(dy, dx)


# --------------------------------------------------------------------------- Qt helpers
def primary_screen_rect() -> ScreenRect:
    """Primary monitor in Qt logical pixels (needs a QGuiApplication)."""
    from PySide6.QtGui import QGuiApplication
    g = QGuiApplication.primaryScreen().geometry()
    return ScreenRect(g.x(), g.y(), g.width(), g.height())


def primary_screen_width_cm() -> float:
    """Physical width reported by Windows (EDID); falls back to a 15.6" panel."""
    try:
        from PySide6.QtGui import QGuiApplication
        mm = QGuiApplication.primaryScreen().physicalSize().width()
        if 15.0 < mm < 2000.0:
            return mm / 10.0
    except Exception:  # pragma: no cover - depends on the display driver
        pass
    return DEFAULT_SCREEN_WIDTH_CM


def other_screen_direction() -> tuple[float, float] | None:
    """Unit vector from the primary screen's centre to the nearest other monitor, or None."""
    from PySide6.QtGui import QGuiApplication
    primary = QGuiApplication.primaryScreen()
    others = [s for s in QGuiApplication.screens() if s is not primary]
    if not others:
        return None
    pc = primary.geometry().center()
    best = min(others, key=lambda s: (s.geometry().center() - pc).manhattanLength())
    oc = best.geometry().center()
    dx, dy = oc.x() - pc.x(), oc.y() - pc.y()
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if n > 0 else None
