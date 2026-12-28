"""Mirror measurement window: board of markers on the screen, the user shows it to the webcam in a mirror.

Pages: intro (SPACE) → board (views are taken automatically; Backspace drops the last, Enter solves early
once MIN_VIEWS are in) → result (S saves, R redoes) or error (R retries). Esc cancels at any time.
The window opens the camera itself (the app stops tracking first); frames stay in memory.
"""
from __future__ import annotations

import logging

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap

from eyetracker.calibration import mirror
from eyetracker.geometry import ScreenRect
from eyetracker.ui.fullscreen import FG, FullScreenStage, chime

log = logging.getLogger(__name__)

PANEL_BG = QColor(31, 41, 55, 245)
SEEN = QColor("#10B981")
OUTLINE_GAP = 18          # px between a marker and its "seen" outline (keeps a white quiet zone)

INTRO_TITLE = "Measure where the webcam sits"
INTRO_BODY = (
    "This measures the webcam's exact position and angle relative to the screen, once. After that the gaze "
    "model doesn't have to guess them. About 2 minutes.\n\n"
    "You need a flat mirror: a hand or make-up mirror, at least about 10 cm across.\n\n"
    "1. The screen fills with black-and-white squares.\n"
    "2. Hold the mirror 15–30 cm in front of the webcam, facing it and tilted down, so the webcam sees this "
    "screen in the mirror. Squares the webcam can see get a green frame.\n"
    "3. Hold still for a moment: a chime means that position was taken.\n"
    "4. Tilt the mirror a different way (up, down, left, right, diagonal) and hold again. 6 positions.\n\n"
    "Tip: first tighten or tape the webcam's hinge, so its angle doesn't change later.")


class MirrorCalibrationWindow(FullScreenStage):
    finished = Signal(object)            # ScreenPose

    def __init__(self, screen: ScreenRect, screen_width_mm: float, frame: tuple[int, int],
                 camera_index: int | None = None, camera_options: dict | None = None, parent=None,
                 target: int = mirror.TARGET_VIEWS):
        super().__init__(screen, parent)
        self.screen_width_mm = float(screen_width_mm)
        self.frame = (int(frame[0]), int(frame[1]))
        self.camera_index = camera_index
        self.camera_options = dict(camera_options or {})
        self.markers = mirror.board_layout(screen.width, screen.height)
        self.valid_ids = {m.id for m in self.markers}
        self.collector = mirror.ViewCollector(self.markers, (screen.width, screen.height), self.screen_width_mm,
                                              self.frame, target=target)
        self.page = "intro"
        self.pose = None
        self.error_text = ""
        self.camera_error = ""
        self._stream = None
        self._board: QPixmap | None = None
        self.solve_synchronously = False    # tests: solve inside finish_views() instead of on a timer

    # ------------------------------------------------------------------ camera
    def open(self) -> None:
        super().open()
        self._open_camera()

    def _open_camera(self) -> None:
        if self.camera_index is None or self._stream is not None:
            return
        from eyetracker.camera import CameraNotFoundError, CameraStream
        try:
            self._stream = CameraStream(self.camera_index, **self.camera_options)
            self._stream.start()
        except CameraNotFoundError as exc:
            self._stream = None
            self.camera_error = str(exc)

    def _close_camera(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream = None

    def close_stage(self) -> None:
        self._close_camera()
        super().close_stage()

    def _tick(self) -> None:
        if self.page == "board" and self._stream is not None:
            got = self._stream.read_latest(timeout=0.0)
            if got is not None:
                self.feed_frame(got[0])
        self.update()

    # ------------------------------------------------------------------ logic (also driven by tests)
    def feed_frame(self, frame: np.ndarray) -> str:
        return self.feed_detections(mirror.detect_markers(frame, self.valid_ids))

    def feed_detections(self, det: dict) -> str:
        if self.page != "board":
            return "ignored"
        status = self.collector.feed(det)
        if status == "captured":
            chime()
            log.info("Mirror view %d taken (%d markers)", len(self.collector.views), len(self.collector.views[-1]))
            if self.collector.done:
                self.finish_views()
        return status

    def start_board(self) -> None:
        self.page = "board"
        self.collector.reset()
        self.update()

    def finish_views(self) -> None:
        self.page = "solving"
        self.update()
        if self.solve_synchronously:
            self._solve()
        else:
            QTimer.singleShot(60, self._solve)        # paint "Calculating…" first

    def _solve(self) -> None:
        try:
            self.pose = mirror.solve(self.collector.views, self.markers, (self.screen_rect.width,
                                     self.screen_rect.height), self.screen_width_mm, self.frame)
            log.info("Mirror measurement: %s | rms %.2f px, ±%.1f mm, ±%.2f°, good=%s",
                     " ".join(self.pose.summary_lines()), self.pose.rms_px, self.pose.std_t_mm,
                     self.pose.std_rot_deg, self.pose.good)
            self.page = "result"
        except Exception as exc:  # noqa: BLE001 - shown to the user, who can retry
            log.warning("Mirror measurement failed: %s", exc)
            self.pose = None
            self.error_text = str(exc)
            self.page = "error"
        self.update()

    def save(self) -> None:
        if self.pose is None or not self.pose.good:
            return
        pose = self.pose
        self.close_stage()
        self.finished.emit(pose)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        k = event.key()
        if k == Qt.Key_Escape:
            self.cancel()
        elif self.page == "intro" and k == Qt.Key_Space:
            self.start_board()
        elif self.page == "board" and k == Qt.Key_Backspace:
            self.collector.drop_last()
        elif self.page == "board" and k in (Qt.Key_Return, Qt.Key_Enter) \
                and len(self.collector.views) >= mirror.MIN_VIEWS:
            self.finish_views()
        elif self.page == "result" and k == Qt.Key_S:
            self.save()
        elif self.page in ("result", "error") and k == Qt.Key_R:
            self.start_board()
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------ text
    def status_text(self) -> str:
        c = self.collector
        n, target = len(c.views), c.target
        head = f"Mirror position {min(n + 1, target)} of {target}"
        msg = {
            "none": "The webcam doesn't see the squares yet. " + c.hint() + ".",
            "few": f"Only {len(c.seen)} squares visible: move or tilt the mirror so more get a green frame.",
            "moving": "Hold the mirror still…",
            "holding": "Hold still…",
            "same": "Already have this one. " + c.hint() + ".",
            "captured": "Got it. " + c.hint() + ".",
            "done": "Done.",
        }.get(c.status, c.hint() + ".")
        if c.status in ("captured",) or (c.status in ("none", "few") and n > 0 and not c.seen):
            msg = f"Got {n}. " + c.hint() + "."
        extra = "   Enter: finish now" if n >= mirror.MIN_VIEWS else ""
        return f"{head}\n{msg}\nBackspace: drop the last position{extra}   ·   Esc: cancel"

    def result_text(self) -> str:
        p = self.pose
        if p is None:
            return ""
        lines = p.summary_lines()
        if p.good:
            verdict = (f"Precise to about ±{max(p.std_t_mm, 0.1):.1f} mm and ±{max(p.std_rot_deg, 0.01):.2f}°.\n\n"
                       "Press S to save. Then recalibrate once (tray → Recalibrate) so the gaze model uses it.\n"
                       "R: measure again   ·   Esc: cancel")
        else:
            verdict = (f"Not precise enough to use (fit error {p.rms_px:.1f} px, ±{p.std_t_mm:.0f} mm, "
                       f"±{p.std_rot_deg:.1f}°).\nPress R to measure again, tilting the mirror more in different "
                       "directions (up/down and left/right). Esc: cancel")
        return "\n".join(lines) + "\n\n" + verdict

    # ------------------------------------------------------------------ drawing
    def _board_pixmap(self) -> QPixmap:
        dpr = self.devicePixelRatioF() or 1.0
        w, h = self.width(), self.height()
        if self._board is not None and self._board.size().width() == int(w * dpr):
            return self._board
        pm = QPixmap(int(w * dpr), int(h * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.white)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing, False)
        p.setRenderHint(QPainter.SmoothPixmapTransform, False)   # nearest-neighbour: crisp cells, no seams
        for m in self.markers:
            cells = np.ascontiguousarray(np.where(mirror.marker_cells(m.id), 0, 255).astype(np.uint8))
            img = QImage(cells.data, 6, 6, 6, QImage.Format_Grayscale8).copy()
            p.drawImage(QRectF(m.x, m.y, m.size, m.size), img)
        p.end()
        self._board = pm
        return pm

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        try:
            if self.page == "intro":
                self.draw_background(p)
                foot = "Press SPACE to start · Esc to cancel"
                if self.camera_error:
                    foot = f"⚠ {self.camera_error}"
                self.draw_page(p, INTRO_TITLE, INTRO_BODY, foot, body_size=16)
                return
            if self.page in ("board", "solving"):
                p.drawPixmap(0, 0, self._board_pixmap())
                p.setRenderHint(QPainter.Antialiasing)
                p.setPen(QPen(SEEN, 4))
                p.setBrush(Qt.NoBrush)
                by_id = {m.id: m for m in self.markers}
                for i in self.collector.seen:
                    m = by_id.get(i)
                    if m is not None:
                        g = OUTLINE_GAP
                        p.drawRect(QRectF(m.x - g, m.y - g, m.size + 2 * g, m.size + 2 * g))
                text = "Calculating…" if self.page == "solving" else self.status_text()
                if self.camera_error:
                    text = f"⚠ {self.camera_error}\nEsc: cancel"
                self._draw_panel(p, text, progress=self.collector.hold_progress
                                 if self.collector.status == "holding" else None)
                return
            self.draw_background(p)
            if self.page == "result":
                title = "Webcam position measured" if self.pose and self.pose.good else "Measurement not precise"
                self.draw_page(p, title, self.result_text(), "", body_size=17)
            else:
                self.draw_page(p, "Measurement failed", f"{self.error_text}\n\nPress R to try again · Esc to cancel",
                               "", body_size=18)
        finally:
            p.end()

    def _draw_panel(self, p: QPainter, text: str, progress: float | None = None) -> None:
        x, y, w, h = mirror.panel_rect(self.width(), self.height())
        rect = QRectF(x + 10, y + 10, w - 20, h - 20)
        p.setPen(Qt.NoPen)
        p.setBrush(PANEL_BG)
        p.drawRoundedRect(rect, 14, 14)
        p.setPen(QPen(FG))
        p.setFont(QFont("Segoe UI", 14))
        p.drawText(rect.adjusted(18, 12, -18, -22), Qt.AlignCenter | Qt.TextWordWrap, text)
        n, target = len(self.collector.views), self.collector.target
        for i in range(target):                              # one pip per mirror position
            cx = rect.center().x() + (i - (target - 1) / 2) * 22
            p.setBrush(SEEN if i < n else QColor(75, 85, 99))
            p.setPen(Qt.NoPen)
            p.drawEllipse(QRectF(cx - 6, rect.bottom() - 20, 12, 12))
        if progress is not None:
            p.setBrush(QColor(249, 250, 251, 210))
            p.drawRoundedRect(QRectF(rect.left() + 20, rect.bottom() - 4, (rect.width() - 40) * min(progress, 1.0), 3),
                              1.5, 1.5)
