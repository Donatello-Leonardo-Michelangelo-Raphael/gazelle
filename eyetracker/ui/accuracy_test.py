"""Accuracy test: 9 random targets, then a results screen with per-target error arrows.

Doubles as a re-anchor (calibration/quick.py): the 9 dots are enough to refit the gaze model (or a
per-axis scale + offset) for today's posture and light. The result screen shows the leave-one-dot-out
accuracy that would give; A applies it. "Quick re-anchor" (tray) is the same test that applies it
automatically when it helps.

Before SPACE, the head panel (calibration/telemetry.py, context "return") shows how you sit compared
with the calibration posture: all green = the same position relative to the camera and screen.

"""
from __future__ import annotations

import csv
import logging
import random
import time
from datetime import datetime

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen

from eyetracker.geometry import ScreenRect
from eyetracker.metrics import AccuracyReport, compute_accuracy
from eyetracker.ui.fullscreen import FullScreenStage, PausableClock

N_TARGETS = 9
TARGET_S = 1.5
SETTLE_S = 0.5

log = logging.getLogger(__name__)
def random_targets(screen: ScreenRect, n: int = N_TARGETS, seed: int | None = None) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    pts = []
    for row in range(3):
        for col in range(3):   # one target per cell of a 3×3 grid, jittered inside the cell
            fx = 0.1 + (col + rng.uniform(0.15, 0.85)) * 0.8 / 3
            fy = 0.1 + (row + rng.uniform(0.15, 0.85)) * 0.8 / 3
            pts.append((screen.x + fx * screen.width, screen.y + fy * screen.height))
    rng.shuffle(pts)
    return pts[:n]


def append_history(report: AccuracyReport, backend: str, camera: str) -> None:
    from eyetracker.config import app_data_dir
    path = app_data_dir() / "accuracy_history.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["when", "backend", "camera", "accuracy_deg", "accuracy_px", "precision_px", "data_loss_pct"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), backend, camera,
                    f"{report.mean_error_deg:.2f}", f"{report.mean_error_px:.1f}",
                    f"{report.precision_rms_px:.1f}", f"{report.data_loss_pct:.1f}"])


class AccuracyTestWindow(FullScreenStage):
    finished = Signal(object)    # AccuracyReport

    def __init__(self, screen: ScreenRect, px_per_deg: float, backend: str = "", camera: str = "", parent=None,
                 reanchor: bool = False, propose=None, feature_names: list[str] | None = None,
                 home_ref: dict | None = None):
        super().__init__(screen, parent)
        self.px_per_deg = px_per_deg
        self.backend, self.camera = backend, camera
        self.reanchor = reanchor                    # quick re-anchor: apply automatically when it helps
        self.propose = propose                      # (targets, samples) -> calibration.quick.QuickProposal | None
        self.proposal = None
        self.applied_anchor = None                  # the proposal to apply; read by the app after `finished`
        self.targets = random_targets(screen)
        self.samples: list[list] = [[] for _ in self.targets]
        self.clock = PausableClock()
        self.mode = "intro"
        self._engine_live = False
        self.report: AccuracyReport | None = None
        self._fitting = False
        from eyetracker.calibration.telemetry import HeadTelemetry, pose_from_reference
        self.feature_names = list(feature_names or [])
        self.telemetry = HeadTelemetry()
        self.telemetry.home = pose_from_reference(home_ref)   # the calibration posture (None: no panel)

    def on_sample(self, sample) -> None:
        self._engine_live = True
        from eyetracker.calibration.telemetry import head_pose
        from eyetracker.model.onscreen import GazeState
        face = sample.state is not GazeState.NO_FACE
        self.telemetry.update(head_pose(sample.features, self.feature_names) if face else None)
        if self.mode != "run":
            return
        t = self.clock.now()
        i = int(t // TARGET_S)
        if i < len(self.targets) and t - i * TARGET_S >= SETTLE_S:
            self.samples[i].append(sample)

    def record_label(self, t_capture: float):
        """Recorder labeler (camera thread): ("accuracy", target index, target) while a target is shown."""
        if self.mode != "run":
            return None
        t = self.clock.now() - max(time.monotonic() - t_capture, 0.0)
        i = int(t // TARGET_S) if t >= 0 else -1
        if 0 <= i < len(self.targets):
            return "accuracy", i, self.targets[i]
        return None

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if self.mode == "intro" and event.key() == Qt.Key_Space and self._engine_live:
            self.mode = "run"
            self.clock.start()
        elif (self.mode == "result" and event.key() == Qt.Key_A and self.proposal is not None
              and self.proposal.helps and self.applied_anchor is None):
            self.applied_anchor = self.proposal
            self.update()
        elif self.mode == "result" and event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.close_stage()
            self.finished.emit(self.report)
        else:
            super().keyPressEvent(event)

    def _tick(self) -> None:
        if self.mode == "run" and self.clock.now() >= TARGET_S * len(self.targets):
            self.clock.pause()
            self.report = compute_accuracy(self.targets, self.samples, self.px_per_deg)
            if self.report.mean_error_px == self.report.mean_error_px:   # not NaN
                append_history(self.report, self.backend, self.camera)
            self.mode = "result"
            self.proposal = None
            if self.propose is not None:
                self._fitting = True
                self.repaint()                      # "Fitting…" while the refit runs (a few seconds)
                try:
                    self.proposal = self.propose(self.targets, self.samples)
                except Exception as exc:  # noqa: BLE001 - the test result matters more than the proposal
                    log.warning("Re-anchor proposal failed: %s", exc)
                self._fitting = False
            if self.proposal is not None:
                log.info("Re-anchor proposal: %s %.2f° → %.2f° (options %s)", self.proposal.kind,
                         self.proposal.current_deg, self.proposal.new_deg, self.proposal.alternatives)
            if self.reanchor and self.proposal is not None and self.proposal.helps:
                self.applied_anchor = self.proposal
            self.mode = "result"
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        self.draw_background(p)
        if self.mode == "intro":
            title = ("Quick re-anchor\n\nLook at each dot until it moves on (9 dots, ~15 s)." if self.reanchor else
                     "Accuracy test\n\nLook at each dot until it moves on.")
            if self.telemetry.home is not None and self._engine_live:
                title += ("\n\nThe panel below compares how you sit with your calibration.\n"
                          "All green = same position: tracking should be as good as when you calibrated.")
                if self.reanchor:
                    title += "\n(Or stay as you are: the re-anchor adapts to it.)"
            self.draw_text(p, title + "\n\nPress SPACE to start · Esc to cancel", 24)
            if not self._engine_live:
                self.draw_text(p, "Starting the camera and gaze engine…", 18, 0.85)
        elif self.mode == "run":
            t = self.clock.now()
            i = int(t // TARGET_S)
            if i < len(self.targets):
                frac = (t - i * TARGET_S) / TARGET_S
                self.draw_dot(p, *self.targets[i], radius=20 - 12 * frac)
        elif self.mode == "result" and self._fitting:
            self.draw_text(p, "Fitting today's correction…", 24)
        elif self.mode == "result" and self.report is not None:
            r = self.report
            for tr in r.targets:
                self.draw_dot(p, *tr.target, radius=6)
                if tr.mean_gaze is not None:
                    p.setPen(QPen(QColor("#38BDF8"), 2))
                    p.drawLine(self.local(*tr.target), self.local(*tr.mean_gaze))
                    p.setBrush(QColor("#38BDF8"))
                    p.drawEllipse(self.local(*tr.mean_gaze), 4, 4)
            if r.mean_error_px == r.mean_error_px:
                verdict = "good" if r.mean_error_deg <= 5 else "could be better: recalibrate?"
                text = (f"Accuracy {r.mean_error_deg:.1f}° ({r.mean_error_px:.0f} px), {verdict}\n"
                        f"Precision {r.precision_rms_px:.0f} px RMS · Data loss {r.data_loss_pct:.0f}%\n\n"
                        f"{self._anchor_text()}"
                        "Blue lines: where you looked vs. each target\nENTER to close")
            else:
                text = "No gaze data was recorded (face not visible?).\nENTER to close"
            self.draw_text(p, text, 20, 0.85)
        if self._engine_live and self.mode == "intro" and self.telemetry.home is not None:
            self.draw_chips(p, self.telemetry.chips("return"))
        elif self._engine_live and self.mode == "run" and self.telemetry.pose is None:
            self.draw_chips(p, self.telemetry.chips("still"))      # face lost
        self.draw_warning_banner(p)
        p.end()

    def _anchor_text(self) -> str:
        pr = self.proposal
        if pr is None:
            return ""
        if self.applied_anchor is not None:
            return (f"Re-anchored for this posture: {pr.current_deg:.1f}° → ≈{pr.new_deg:.1f}° "
                    "(saved; used from now on)\n\n")
        if not pr.helps:
            return (f"Re-anchoring wouldn't help ({pr.current_deg:.1f}° → ≈{pr.new_deg:.1f}°); "
                    "nothing changed.\n\n")
        return (f"Re-anchor for this posture: {pr.current_deg:.1f}° → ≈{pr.new_deg:.1f}°"
                f" (estimated). Press A to apply.\n\n")

    def local(self, x: float, y: float) -> QPointF:  # re-exported for clarity
        return super().local(x, y)
