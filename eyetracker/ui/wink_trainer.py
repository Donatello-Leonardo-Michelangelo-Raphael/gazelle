"""Tray → "Train winks…": the calibration's wink step on its own (~21 s). Refits only the wink / double-blink
thresholds of the current profile (profile.gesture_thresholds / gesture_report); the gaze model is untouched."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPainter

from eyetracker.calibration.routine import fit_gesture_thresholds, gesture_segments
from eyetracker.calibration.window import STEP_TEXTS, gesture_line
from eyetracker.geometry import ScreenRect
from eyetracker.ui.fullscreen import FullScreenStage, PausableClock, chime


class WinkTrainerWindow(FullScreenStage):
    finished = Signal(object, object)          # (thresholds dict, report dict) — thresholds None = not learned

    def __init__(self, screen: ScreenRect, parent=None):
        super().__init__(screen, parent)
        self.segments, self.total = gesture_segments()
        self.clock = PausableClock()
        self.mode = "intro"                    # intro → run → result
        self.samples: list = []
        self._last_idx = -1
        self.thresholds = self.report = None

    def _segment(self, t: float):
        for i, s in enumerate(self.segments):
            if s.start <= t < s.start + s.duration:
                return i, s
        return -1, None

    def on_sample(self, sample) -> None:
        if self.mode != "run" or getattr(sample, "eyes", None) is None:
            return
        t = self.clock.now()
        i, seg = self._segment(t)
        if seg is None:
            return
        label = seg.label
        if t - seg.start < seg.settle and i > 0:   # settle holds the tail of the previous cue (as in calibration)
            label = self.segments[i - 1].label
        self.samples.append((label, float(t), sample.eyes))

    def _tick(self) -> None:
        if self.mode == "run":
            t = self.clock.now()
            i, seg = self._segment(t)
            if i != self._last_idx and seg is not None and seg.label != "open":
                chime()
            self._last_idx = i
            if t >= self.total:
                self.clock.pause()
                self.thresholds, self.report = fit_gesture_thresholds(self.samples)
                self.mode = "result"
        self.update()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        k = event.key()
        if self.mode == "intro" and k == Qt.Key_Space:
            self.mode, self.samples, self._last_idx = "run", [], -1
            self.clock = PausableClock()
            self.clock.start()
        elif self.mode == "result" and k == Qt.Key_R:
            self.mode = "intro"
        elif self.mode == "result" and k in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self.close_stage()
            self.finished.emit(self.thresholds, self.report)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        self.draw_background(p)
        if self.mode == "intro":
            self.draw_page(p, "Wink training", STEP_TEXTS["gesture"], "SPACE = start    Esc = cancel")
        elif self.mode == "run":
            _, seg = self._segment(self.clock.now())
            if seg is not None and seg.prompt:
                self.draw_text(p, seg.prompt, size=34 if seg.label != "open" else 26)
        else:
            line = gesture_line(self) or "Winks: not learned (no eye data — is your face visible?)"
            footer = ("SPACE = save    R = redo    Esc = cancel" if self.thresholds is not None
                      else "R = redo    Esc = cancel")
            self.draw_page(p, "Wink training done", line, footer)
        p.end()

    @property
    def gesture_thresholds(self):
        return self.thresholds

    @property
    def gesture_report(self):
        return self.report
