"""Full-screen calibration UI: intro → dots (warm-up + 3 rounds of grid + validation) → pursuit → guided
head moves → look-away → wink training (eye mouse) → posture check (sit back, lean in) → click step →
background fit → result.
Live head telemetry (turn / nod / tilt / distance vs the posture you calibrate in) is drawn as chips at
the bottom: always on the start, step, head and posture screens; during the dots only when you drift.

The window owns a pausable clock (instruction screens pause it) and feeds every GazeSample
into a SampleCollector at the current schedule time.
"""
from __future__ import annotations

import logging

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QPainter

from eyetracker.backends.base import FeatureResult
import math
import time
from functools import partial

from eyetracker.calibration.routine import (
    CalibrationSchedule, Phase, SampleCollector, click_targets, train_profile,
)
from eyetracker.calibration.telemetry import POSTURE_TARGETS, Chip, HeadTelemetry, head_pose
from eyetracker.recording.click_log import ClickCollector
from eyetracker.geometry import ScreenRect
from eyetracker.model.onscreen import GazeState
from eyetracker.ui.fullscreen import FullScreenStage, PausableClock, chime

log = logging.getLogger(__name__)

_EXECUTOR = None


def _fit_executor():
    """One background thread for calibration fits (numpy/sklearn release the GIL for the heavy parts)."""
    global _EXECUTOR
    if _EXECUTOR is None:
        from concurrent.futures import ThreadPoolExecutor
        _EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="calib-fit")
    return _EXECUTOR

# One screen per step; the user presses SPACE to begin each one (no timed intros: 2 s wasn't enough to read
# and act on them). Keyed by _block(): "dots", phase values, the posture labels, and "click".
STEP_TITLES = {
    "dots": "Look at the dots",
    "dots2": "Look at the dots again",
    "dots3": "Look at the dots, last round",
    "pursuit": "Follow the moving dot",
    "head": "Keep looking, move your head",
    "look_away": "Look away from the screen",
    "gesture": "Wink and blink",
    "posture_back": "Sit back",
    "posture_in": "Lean in",
    "click": "Click the dots",
}
STEP_TEXTS = {
    "dots": ("1. A dot appears somewhere on the screen. Look at its CENTRE until it shrinks away.\n"
             "2. Keep your head still. Move only your eyes.\n"
             "3. Blink between dots if you need to, not while a dot is shrinking.\n\n"
             "The first 4 dots are practice to settle in; they don't count.\n"
             "If your head drifts, a panel at the bottom turns amber: move back until it's green.\n"
             "23 dots, about 28 seconds."),
    "dots2": ("Same as before: the same places in a new order. Seeing every place several times helps\n"
              "average out the moments when the tracker misreads your eyes.\n\n"
              "1. Look at the CENTRE of each dot until it shrinks away.\n"
              "2. Keep your head still. Move only your eyes.\n"
              "Check the panel below: all green means you're sitting as before.\n\n"
              "19 dots, about 23 seconds."),
    "dots3": ("The last round of the same dots, in a new order.\n\n"
              "1. Look at the CENTRE of each dot until it shrinks away.\n"
              "2. Keep your head still. Move only your eyes.\n"
              "Check the panel below: all green means you're sitting as before.\n\n"
              "19 dots, about 23 seconds."),
    "pursuit": ("1. One dot glides slowly around the screen.\n"
                "2. Follow it smoothly with your eyes. Keep your head still.\n\n"
                "About 16 seconds."),
    "head": ("Now the opposite of before: keep your eyes fixed on the dot while your head moves.\n"
             "This teaches the tracker that moving your head is not moving your eyes.\n\n"
             "4 dots, 6 seconds each, one movement per dot (the dot tells you which):\n"
             "   1. Sit up taller, then slump down    2. Nod up and down\n"
             "   3. Closer to the screen and back    4. A slow circle\n"
             "(Sitting taller or lower is what a new seat height or lid angle looks like to the camera.)\n\n"
             "Move slowly. The panel at the bottom shows how far you've moved: fill the bar until it\n"
             "turns green, then keep moving gently until the next dot.\n\n"
             "About 24 seconds."),
    "look_away": ("You'll look at 4 places off the screen, in this order:\n"
                  "LEFT wall  →  RIGHT wall  →  CEILING  →  KEYBOARD  →  then CLOSE your eyes.\n\n"
                  "1. Turn your head and eyes the way you naturally would.\n"
                  "2. A chime means: move on to the next one. You don't need to read the screen in between.\n"
                  "3. After closing your eyes, open them at the last chime.\n\n"
                  "About 15 seconds."),
    "look_away_monitor": ("You'll look at 5 places off the screen, in this order:\n"
                          "LEFT wall  →  RIGHT wall  →  CEILING  →  KEYBOARD  →  OTHER monitor  →  then CLOSE "
                          "your eyes.\n\n"
                          "1. Turn your head and eyes the way you naturally would.\n"
                          "2. A chime means: move on to the next one. You don't need to read the screen in "
                          "between.\n"
                          "3. After closing your eyes, open them at the last chime.\n\n"
                          "About 18 seconds."),
    "gesture": ("This teaches the eye mouse your winks, so it can tell a deliberate wink from a normal blink.\n\n"
                "Text in the middle of the screen tells you what to do, 3 times each, in this order:\n"
                "   1. Wink your LEFT eye (the one on your left side), keep the right one open\n"
                "   2. Wink your RIGHT eye (the one on your right side), keep the left one open\n"
                "   3. Blink TWICE quickly with both eyes, like a double-click\n\n"
                "1. \"Get ready\" says what comes next: keep both eyes open and relaxed.\n"
                "2. At \"NOW\" (with a chime) do it once, clearly, then open your eyes again.\n"
                "Keep looking at the middle of the screen; your head can stay as it is.\n\n"
                "About 21 seconds."),
    "posture_back": ("This checks how well tracking holds up when you change how you sit.\n\n"
                     "1. Lean back in your chair the way you sit when relaxed. Do it now:\n"
                     "   the Distance panel below turns green at 112% or more.\n"
                     "2. Stay like that, then press SPACE.\n"
                     "3. Look at the 5 dots with your eyes only.\n\n"
                     "About 8 seconds."),
    "posture_in": ("1. Lean a little closer to the screen, as when reading small text. Do it now:\n"
                   "   the Distance panel below turns green at 92% or less.\n"
                   "   Keep your head level: don't tip it down.\n"
                   "2. Stay like that, then press SPACE.\n"
                   "3. Look at the 5 dots with your eyes only.\n\n"
                   "About 8 seconds."),
    "click": ("First sit the way you normally do again (the panel below turns green).\n\n"
              "1. A dot appears. Look at it, then click on it with the mouse.\n"
              "2. The next dot appears right away. 9 dots, at your own pace.\n"
              "This measures any offset that's left and corrects it."),
}
CONTINUE_HINT = "Press SPACE when you're ready  ·  Esc = cancel"
LEAD_IN_MS = 1000            # after SPACE: show the first dot 1 s before recording (eyes back from the keyboard)
# live pre-start checks (L2CS features: face box centre / width as a fraction of the frame)
FACE_CENTRE_RANGE = (0.30, 0.70)
FACE_SIZE_RANGE = (0.24, 0.48)          # normal sitting is well inside this range
MAX_GOOD_ERROR_DEG = 2.5     # 'Looks good!' only up to here
HARD_LIGHT_WARN_PCT = 25.0   # result screen warns when the light was hard for more of the timed phases
CLICK_RADIUS_PX = 60          # clicks farther than this from the target are ignored


INTRO_TITLE = "Calibration"
INTRO_TEXT = ("Before you start, for the best score:\n"
              "•  Light: even and from the front. No direct sun on your face (close the curtain).\n"
              "•  Glasses: clean, worn the way you usually wear them.\n"
              "•  Sit the way you normally work, about an arm's length from the screen.\n"
              "•  For the dots: move only your eyes, and blink between dots.\n"
              "•  The panel at the bottom shows your head position live (turn, nod, tilt, distance).\n"
              "   When you press SPACE, the way you sit now becomes the position to hold.\n\n"
              "10 short steps, about 3½ minutes. Each step explains itself and waits for you to press SPACE.")


def _block(seg):
    """Grid and (interleaved) validation dots are one block: no intro screen between them. Each posture
    block (sit back / lean in) gets its own intro."""
    if seg.phase is Phase.WARMUP:
        return "dots"
    if seg.phase in (Phase.GRID, Phase.VALIDATION):
        n = seg.label[-1]                       # "on"/"val" = round 1, "on2"/"val2" = round 2, …
        return f"dots{n}" if n.isdigit() and n != "1" else "dots"
    if seg.phase is Phase.POSTURE:
        return seg.label
    return seg.phase


def step_blocks(schedule) -> list[str]:
    """The step order of a calibration: one entry per block of the schedule, then the click step."""
    out: list[str] = []
    for seg in schedule.segments:
        b = _block(seg)
        b = b.value if isinstance(b, Phase) else b
        if not out or out[-1] != b:
            out.append(b)
    return out + ["click"]


def step_parts(block: str, index: int, total: int, other_monitor: bool = False) -> tuple[str, str]:
    key = "look_away_monitor" if block == "look_away" and other_monitor else block
    return f"Step {index} of {total}:  {STEP_TITLES.get(block, block)}", STEP_TEXTS.get(key, "")


def step_screen(block: str, index: int, total: int, other_monitor: bool = False) -> str:
    title, body = step_parts(block, index, total, other_monitor)
    return f"{title}\n\n{body}\n\n{CONTINUE_HINT}"


def calibration_tips(p) -> list[str]:
    """What to change to get a better score next time, from what this calibration measured (most useful
    first, at most 3). Empty when there's nothing obvious to fix."""
    from eyetracker.exposure import LOW_LIGHT_LEVEL
    tips: list[str] = []
    g = lambda name: getattr(p, name, None)   # noqa: E731
    val, cv = g("validation_error_deg"), g("cv_error_deg")
    hard = g("light_hard_pct")
    if hard is not None and hard >= HARD_LIGHT_WARN_PCT:
        tips.append("Get the sun off your face: close the curtain or face the window. Hard light was on your "
                    f"face for {hard:.0f}% of the calibration (it can cost several degrees).")
    exp = g("exposure_ref")
    if exp is not None and exp >= LOW_LIGHT_LEVEL:
        tips.append("Add light in front of you (a lamp behind the screen or a window you face): the room was "
                    "dark and the camera had to boost its gain, which makes the readings noisy.")
    loss = g("data_loss_pct")
    if loss is not None and loss >= 10:
        tips.append(f"Keep your whole face in view and blink between dots: {loss:.0f}% of frames were lost "
                    "(face not found, or eyes closed).")
    if val is not None and cv is not None and val > MAX_GOOD_ERROR_DEG and val - cv >= 0.8:
        tips.append("Stay in the same position for the whole calibration: the check dots (shown in between) "
                    f"scored {val:.1f}° against {cv:.1f}° for the training dots, so something changed meanwhile.")
    elif val is not None and val > MAX_GOOD_ERROR_DEG:
        tips.append("During the dots keep your head still and look right at the centre of each dot until it "
                    "has shrunk away. Turning your head toward the corners throws the fit off.")
    prec = g("precision_deg")
    if prec is not None and prec >= 1.0:
        tips.append(f"The readings were jittery ({prec:.1f}°): even light, clean glasses and sitting at your "
                    "normal distance help.")
    post = g("posture_error_deg")
    if post is not None and post >= 4.0:
        tips.append(f"Moving in your seat costs about {post:.0f}°. Calibrate in the position you use most, and "
                    "after you change how you sit use tray → Quick re-anchor (15 s).")
    return tips[:3]


def gesture_line(p) -> str:
    """The result screen's wink-training line: "Winks: left ✓  right ✓  double ✓", with ✗ and the fit's
    tip for a gesture that wasn't learned. Empty for objects without the gesture fields (older profiles)."""
    from eyetracker.calibration.routine import GESTURE_REPORT_KEYS, gesture_status
    if not hasattr(p, "gesture_report") and not hasattr(p, "gesture_thresholds"):
        return ""
    report = getattr(p, "gesture_report", None)
    if report is None and getattr(p, "gesture_thresholds", None) is None:
        return "Winks: not learned this time (no eye data). The eye mouse needs them: R = redo."
    marks, tips = [], []
    for label, short in GESTURE_REPORT_KEYS.items():
        ok, tip = gesture_status(report, label)
        if ok is None:                       # the report doesn't say: thresholds exist, so count it as learned
            ok = getattr(p, "gesture_thresholds", None) is not None
        marks.append(f"{short} {'✓' if ok else '✗'}")
        if not ok:
            tips.append(f"   {short}: {tip}" if tip else f"   {short}: not clear enough, try it more firmly (R = redo)")
    if isinstance(report, dict) and report.get("open_false"):
        tips.append("   A wink or blink was seen while your eyes should have been open: relax your face.")
    return "Winks: " + "  ".join(marks) + "".join("\n" + t for t in tips)


def result_details(p) -> str:
    """Extra lines for the result screen: cross-check, jitter, lost frames, the posture check."""
    lines = []
    bits = []
    if getattr(p, "cv_error_deg", None) is not None:
        bits.append(f"cross-check {p.cv_error_deg:.1f}° (16 grid dots, each held out)")
    if getattr(p, "precision_deg", None) is not None:
        bits.append(f"jitter {p.precision_deg:.1f}°")
    if getattr(p, "data_loss_pct", None) is not None:
        bits.append(f"lost frames {p.data_loss_pct:.0f}%")
    if bits:
        lines.append(" · ".join(bits))
    pe = getattr(p, "posture_error_deg", None)
    if pe is not None:
        names = {"posture_back": "sitting back", "posture_in": "leaning in"}
        per = ", ".join(f"{names.get(k, k)} {v:.1f}°" for k, v in (p.posture_errors or {}).items())
        line = f"After you moved: {pe:.1f}°" + (f" ({per})" if per else "")
        used = list(getattr(p, "posture_blocks", None) or [])
        if p.posture_trained and not used:
            used = list((p.posture_errors or {}).keys())
        left = [k for k in (p.posture_errors or {}) if k not in used]
        if p.posture_trained and not left:
            line += " → now included in the calibration, so it covers both postures"
        elif p.posture_trained:
            line += (f" → {', '.join(names.get(k, k) for k in used)} added to the calibration; "
                     f"{', '.join(names.get(k, k) for k in left)} left out (adding both made the main accuracy worse)")
        else:
            line += " (not used for training: it made the main accuracy worse)"
        lines.append(line)
    return "".join("\n" + ln for ln in lines)


class CalibrationWindow(FullScreenStage):
    finished = Signal(object)          # GazeProfile

    def __init__(self, screen: ScreenRect, backend_name: str, camera_name: str,
                 feature_names: list[str], px_per_deg: float,
                 other_monitor_direction: tuple[float, float] | None = None, parent=None,
                 model: str | None = None, screen_width_mm: float | None = None,
                 frame: tuple[int, int] | None = None, screen_pose=None):
        super().__init__(screen, parent)
        self.model, self.screen_width_mm, self.frame = model, screen_width_mm, frame
        self.screen_pose = screen_pose      # mirror measurement of the webcam (model/screen_pose.py) or None
        self.fit_in_background = True       # tests set False to fit synchronously
        self.exposure_level: float | None = None   # smart-exposure level, kept current by the app
        self.backend_name, self.camera_name = backend_name, camera_name
        self.feature_names, self.px_per_deg = feature_names, px_per_deg
        self.other_monitor_direction = other_monitor_direction
        self._run = -1                      # redo counter: recorded segment ids are run*1000 + index
        self.recorder = None                # SessionRecorder (set by the app) for click events
        self._new_run()

    def _new_run(self) -> None:
        self._run += 1
        self.schedule = CalibrationSchedule(self.screen_rect,
                                            other_monitor_direction=self.other_monitor_direction)
        self._seg_index = {id(s): i for i, s in enumerate(self.schedule.segments)}
        self._schedules = getattr(self, "_schedules", []) + [(self._run, self.schedule)]
        self.collector = SampleCollector(self.schedule)
        self.clock = PausableClock()
        self.mode = "intro"                 # intro | phase_intro | run | result
        self.intro_text = INTRO_TEXT
        self._steps = step_blocks(self.schedule)
        self._face_pos: tuple[float, float, float] | None = None     # face cx, cy, size (live check)
        self._phase: Phase | None = None
        self._last_seg = None
        self._face_ok = False
        self._engine_live = False          # becomes True with the first frame from the gaze engine
        self._opened_at = None
        self.profile = None
        self.result_text = ""
        self._clicks = ClickCollector()
        self._click_targets = click_targets(self.screen_rect)
        self._click_i = 0
        self._click_X: list = []
        self._light_frames = 0              # run-mode samples, and how many of them had the hard-light warning
        self._light_hard_frames = 0
        self._click_Y: list = []
        self._shake_until = 0.0
        self._fit_future = None             # background train_profile (see _finish)
        self.telemetry = HeadTelemetry()    # live turn / nod / tilt / distance chips
        self.setCursor(Qt.BlankCursor)

    # ------------------------------------------------------------- sample input
    def on_sample(self, sample) -> None:
        self._engine_live = True
        self._face_ok = sample.state is not GazeState.NO_FACE
        seg = self._last_seg if self.mode == "run" else None
        self.telemetry.update(head_pose(sample.features, self.feature_names) if self._face_ok else None,
                              dots=seg is not None and seg.phase is Phase.GRID)
        if self.mode == "intro":
            self._face_pos = self._face_position(sample.features) if self._face_ok else None
        if self.mode == "click":
            usable = sample.state is not GazeState.NO_FACE and sample.features is not None
            # capture time (same monotonic clock as the click), not GUI arrival time, which lags it by the
            # inference latency; eye openness lets blink frames be dropped from the click's label
            now = time.monotonic()
            t = sample.t if 0.0 <= now - sample.t < 1.0 else now
            self._clicks.add(t, sample.features, None, usable, ear=sample.eye_openness)
            return
        if self.mode != "run":
            return
        self._light_frames += 1
        if self.light_warning:
            self._light_hard_frames += 1
        result = FeatureResult(features=sample.features, face_found=sample.state is not GazeState.NO_FACE,
                               eye_openness=sample.eye_openness or 0.0)
        t = self.clock.now()
        eyes = getattr(sample, "eyes", None)
        seg_now = self.schedule.segment_at(t)
        if seg_now is not None and seg_now.phase is Phase.GESTURE:
            # winks last 0.1-0.8 s: label them by capture time (GazeSample.t, monotonic), not GUI arrival,
            # which lags by the inference latency
            lag = time.monotonic() - sample.t
            if 0.0 <= lag < 1.0:
                t -= lag
        self.collector.add(t, result, eyes=eyes)

    # ------------------------------------------------------------- session recording
    def record_label(self, t_capture: float):
        """Recorder labeler (called from the camera thread): what was on screen when the frame was captured,
        as (phase, segment id, target) — None on instruction screens, so those frames aren't stored."""
        mode = self.mode
        if mode == "run":
            t = self.clock.now() - max(time.monotonic() - t_capture, 0.0)   # schedule time at capture
            seg = self.schedule.segment_at(t)
            if seg is None:
                return None
            target = None if seg.phase in (Phase.LOOK_AWAY, Phase.GESTURE) else self.schedule.target_at(t)
            return seg.phase.value, self._run * 1000 + self._seg_index[id(seg)], target
        if mode == "click" and self._click_i < len(self._click_targets):
            return "click", self._run * 1000 + 900 + self._click_i, self._click_targets[self._click_i]
        return None

    def recording_segments(self) -> list[dict]:
        """Every run's schedule (segment id, phase, look-away label, point, timing) for meta.json."""
        return [{"segment": run * 1000 + i, "phase": s.phase.value, "label": s.label,
                 "point": list(s.point) if s.point else None, "start": s.start, "duration": s.duration,
                 "settle": s.settle} for run, sched in self._schedules for i, s in enumerate(sched.segments)]

    # ------------------------------------------------------------- flow
    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if self.mode == "intro" and key == Qt.Key_Space:
            if self._engine_live and self._face_ok:     # frames are flowing and the face is found
                self.telemetry.set_home_from_recent()   # the way you sit now = the posture to hold
                self._enter_phase(Phase.GRID)
        elif self.mode in ("phase_intro", "click_intro") and key in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self._continue()
        elif self.mode == "result" and self.fitting:
            if key == Qt.Key_Escape:                    # the fit finishes in the background and is dropped
                self._fit_future = None
                self.cancel()
        elif self.mode == "result":
            if key in (Qt.Key_R,):
                self._new_run()
            elif key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space, Qt.Key_K):
                self.close_stage()
                self.finished.emit(self.profile)
            elif key == Qt.Key_Escape:
                self.cancel()
        else:
            super().keyPressEvent(event)

    def _enter_phase(self, phase: Phase, block: str | None = None) -> None:
        """Show the step's instruction screen; the user starts it with SPACE (see keyPressEvent)."""
        self._phase = phase
        block = block or (phase.value if phase not in (Phase.GRID, Phase.VALIDATION, Phase.WARMUP) else "dots")
        self._block_name = block
        idx = self._steps.index(block) + 1 if block in self._steps else 1
        self._intro_override = step_screen(block, idx, len(self._steps),
                                           other_monitor=self.other_monitor_direction is not None)
        self._page = step_parts(block, idx, len(self._steps), other_monitor=self.other_monitor_direction is not None)
        self.clock.pause()
        self.mode = "phase_intro"

    def _continue(self) -> None:
        """SPACE on a step screen: a 1 s lead-in showing where to look, then the timed part starts."""
        if self.mode == "phase_intro":
            self.mode = "lead_in"
            QTimer.singleShot(LEAD_IN_MS, self._start_running)
        elif self.mode == "click_intro":
            self._start_click_step()

    def _face_position(self, features) -> tuple[float, float, float] | None:
        if features is None:
            return None
        names = self.feature_names
        if "face_cx" not in names or "face_cy" not in names:
            return None
        f = list(features)
        size = f[names.index("face_size")] if "face_size" in names else 0.0
        return float(f[names.index("face_cx")]), float(f[names.index("face_cy")]), float(size)

    def live_checks(self) -> list[tuple[bool, str]]:
        """(ok, text) lines for the start screen, from the live samples."""
        out = [(self._face_ok, "Face found" if self._face_ok else "No face found: face the camera")]
        if self._face_ok:
            out.append((not self.light_warning, "Light looks even" if not self.light_warning else
                        "Hard light on your face (direct sun?): close the curtain or face the light"))
            if self._face_pos is not None:
                cx, cy, size = self._face_pos
                lo, hi = FACE_CENTRE_RANGE
                if not (lo <= cx <= hi and lo <= cy <= hi):
                    out.append((False, "Face is near the edge of the camera picture: sit in front of the camera"))
                elif size and size < FACE_SIZE_RANGE[0]:
                    out.append((False, "You're quite far from the camera: sit a little closer"))
                elif size and size > FACE_SIZE_RANGE[1]:
                    out.append((False, "You're very close to the camera: sit back a little"))
                else:
                    out.append((True, "Face centred, normal distance"))
        return out

    # ------------------------------------------------------------- click step
    def _enter_click_step(self) -> None:
        self.clock.pause()
        self.mode = "click_intro"                 # waits for SPACE (keyPressEvent → _continue)
        self._block_name = "click"

    def _start_click_step(self) -> None:
        if self.mode != "click_intro":
            return
        self.mode = "click"
        self.setCursor(Qt.CrossCursor)          # the cursor is visible only in this step

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self.mode != "click" or event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)
        tx, ty = self._click_targets[self._click_i]
        px = event.position().x() + self.screen_rect.x
        py = event.position().y() + self.screen_rect.y
        if math.hypot(px - tx, py - ty) > CLICK_RADIUS_PX:
            self._shake_until = time.monotonic() + 0.3       # too far: ignore, give feedback
            return
        if self.recorder is not None:
            self.recorder.add_event("click", time.monotonic(), x=px, y=py, target_x=tx, target_y=ty)
        s = self._clicks.label(time.monotonic(), (tx, ty))
        if s is not None:                                     # label = target; gaze from 300–50 ms before
            self._click_X.append(s.features)
            self._click_Y.append((tx, ty))
        self._click_i += 1
        if self._click_i >= len(self._click_targets):
            self.setCursor(Qt.BlankCursor)
            self._finish()

    def _start_running(self) -> None:
        if self.mode != "lead_in":
            return
        self.mode = "run"
        self.clock.start()
        if self._phase is Phase.LOOK_AWAY:
            chime()
        elif self._phase is Phase.GESTURE:
            seg = self.schedule.segment_at(self.clock.now())
            if seg is not None and seg.label != "open":
                chime()

    def _tick(self) -> None:
        if self._fit_future is not None:
            self._poll_fit()
        if self.mode == "run":
            t = self.clock.now()
            seg = self.schedule.segment_at(t)
            if seg is None:
                self._enter_click_step()
            elif seg is not self._last_seg:
                prev, self._last_seg = self._last_seg, seg
                self.telemetry.start_move(seg.label if seg.phase is Phase.HEAD else None)
                phase_change = prev is not None and _block(seg) != _block(prev)
                # chime on every new look-away prompt, and when the last one ("eyes closed") ends
                if (prev is not None and prev.phase is Phase.LOOK_AWAY) or (
                        seg.phase is Phase.LOOK_AWAY and not phase_change):
                    chime()
                elif seg.phase is Phase.GESTURE and seg.label != "open" and not phase_change:
                    chime()                                 # wink step: a chime marks every "NOW"
                if phase_change:
                    b = _block(seg)
                    self._enter_phase(seg.phase, b if isinstance(b, str) else None)
                    return
        self.update()

    def _finish(self) -> None:
        self.clock.pause()
        self.mode = "result"
        self.profile = None
        self.result_text = "Fitting your gaze model… (a few seconds)"
        self.repaint()
        try:
            data = self.collector.build()
        except ValueError as exc:
            self._show_fit_result(None, exc)
            return
        if self._click_X:
            import numpy as np
            data.X_click = np.vstack(self._click_X)
            data.Y_click = np.array(self._click_Y, float)
        try:   # keep the raw numbers (no images) so a poor calibration can be diagnosed offline
            from eyetracker.calibration.routine import save_calibration_data
            from eyetracker.model.profile import calibration_data_path
            path = save_calibration_data(data, calibration_data_path(self.camera_name, self.backend_name),
                                         self.feature_names)
            import shutil
            from datetime import datetime
            hist = path.parent / "history" / f"{datetime.now():%Y%m%d-%H%M%S}__{path.name}"
            hist.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, hist)            # old calibrations are kept for offline comparisons
        except Exception as exc:  # noqa: BLE001 - never block calibration on this
            log.warning("Could not save calibration data: %s", exc)
        job = partial(train_profile, data, self.backend_name, self.camera_name, self.screen_rect,
                      self.feature_names, px_per_deg=self.px_per_deg, model=self.model,
                      screen_width_mm=self.screen_width_mm, frame=self.frame, screen_pose=self.screen_pose)
        if not self.fit_in_background:
            try:
                self._show_fit_result(job(), None)
            except ValueError as exc:
                self._show_fit_result(None, exc)
            return
        # The fit (model + cross-check + posture check) takes 5-10 s: off the GUI thread, so the window
        # keeps painting; _tick picks up the result.
        self._fit_future = _fit_executor().submit(job)

    def _poll_fit(self) -> None:
        fut = self._fit_future
        if fut is None or not fut.done():
            return
        self._fit_future = None
        if fut.cancelled():
            return
        exc = fut.exception()
        if exc is not None and not isinstance(exc, ValueError):
            log.exception("Calibration fit failed", exc_info=exc)
            exc = ValueError(f"Fitting failed ({exc}).")
        self._show_fit_result(None if exc else fut.result(), exc)

    def _show_fit_result(self, profile, exc) -> None:
        if exc is not None:
            self.profile = None
            self.result_text = f"{exc}\n\nR = redo · Esc = cancel"
        else:
            self.profile = profile
            profile.light_hard_pct = self.light_hard_pct()
            if getattr(profile, "exposure_ref", None) is None and self.exposure_level is not None:
                profile.exposure_ref = self.exposure_level      # for the "dark room" tip (the app sets it again)
            deg = profile.validation_error_deg
            px = profile.validation_error_px
            n = profile.validation_dots or ""
            tips = calibration_tips(profile)
            if deg is None:
                quality = "Calibration finished."
            elif deg <= MAX_GOOD_ERROR_DEG:
                good = not tips
                quality = (f"Accuracy ≈ {deg:.1f}° ({px:.0f} px, {n} dots)."
                           + (" Looks good!" if good else ""))
            else:
                quality = (f"Accuracy is low: ≈ {deg:.1f}° ({px:.0f} px, {n} dots). "
                           + ("See below what to change, then press R to redo." if tips else
                              "Even light on your face and moving only your eyes help most. R = redo."))
            quality += result_details(profile)
            winks = gesture_line(profile)
            if winks:
                quality += "\n" + winks
            if profile.click_error_px is not None and profile.click_error_corrected_px is not None:
                quality += (f"\nClick test: {profile.click_error_px / self.px_per_deg:.1f}° → "
                            f"{profile.click_error_corrected_px / self.px_per_deg:.1f}° after click correction.")
            if tips:
                quality += "\n\nTo improve the score next time:" + "".join(f"\n•  {t}" for t in tips)
            self.result_text = f"{quality}\n\nENTER = keep · R = redo · Esc = cancel"
        log.info("Calibration result: %s", self.result_text.splitlines()[0])
        self.update()

    def light_hard_pct(self) -> float | None:
        """Share of the timed-phase samples that arrived while the hard-light warning was on."""
        return None if not self._light_frames else 100.0 * self._light_hard_frames / self._light_frames

    @property
    def fitting(self) -> bool:
        return self._fit_future is not None

    # ------------------------------------------------------------- painting
    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        self.draw_background(p)
        if self.mode == "intro":
            body = self.intro_text
            if self._engine_live:
                body += "\n\nRight now:\n" + "\n".join(("✓  " if ok else "⚠  ") + text
                                                         for ok, text in self.live_checks())
            self.draw_page(p, INTRO_TITLE, body, body_size=18)
            if not self._engine_live:
                import time as _t
                if self._opened_at is None:
                    self._opened_at = _t.monotonic()
                secs = int(_t.monotonic() - self._opened_at)
                self.draw_text(p, f"Starting the camera and gaze engine… {secs} s\n"
                                  "(the first NVIDIA start can take ~15 s; SPACE works once it's ready)", 17, 0.91, 0.12)
            elif not self._face_ok:
                self.draw_text(p, "SPACE works once your face is found  ·  Esc = cancel", 17, 0.92, 0.1)
            elif not all(ok for ok, _ in self.live_checks()):
                self.draw_text(p, "Fix the ⚠ items for the best score, or press SPACE to start anyway  ·  "
                                  "Esc = cancel", 17, 0.92, 0.1)
            else:
                self.draw_text(p, "All set: press SPACE to start  ·  Esc = cancel", 17, 0.92, 0.1)
        elif self.mode == "click_intro":
            n = len(self._steps)
            self.draw_page(p, *step_parts("click", n, n), CONTINUE_HINT)
        elif self.mode == "click":
            tx, ty = self._click_targets[self._click_i]
            shake = 6 * math.sin(time.monotonic() * 60) if time.monotonic() < self._shake_until else 0
            self.draw_dot(p, tx + shake, ty, 12)
            self.draw_text(p, f"Click the dot  ({self._click_i + 1}/{len(self._click_targets)})", 18, 0.95)
        elif self.mode == "phase_intro":
            self.draw_page(p, *getattr(self, "_page", ("", "")), CONTINUE_HINT)
        elif self.mode == "lead_in":
            seg = self.schedule.segment_at(self.clock.now())
            target = self.schedule.target_at(self.clock.now()) if seg is not None else None
            if seg is not None and seg.phase is Phase.LOOK_AWAY:
                self.draw_text(p, seg.prompt or "", 40)
            elif seg is not None and seg.phase is Phase.GESTURE:
                self.draw_gesture_prompt(p, seg)
            elif target:
                self.draw_dot(p, target[0], target[1], 20.0)
            else:
                self.draw_text(p, "Get ready…", 28)
        elif self.mode == "run":
            t = self.clock.now()
            seg = self.schedule.segment_at(t)
            if seg is not None:
                if seg.phase is Phase.LOOK_AWAY:
                    self.draw_text(p, seg.prompt or "", 40)
                elif seg.phase is Phase.GESTURE:
                    self.draw_gesture_prompt(p, seg)
                else:
                    if seg.phase is Phase.HEAD:
                        self.draw_text(p, f"Eyes on the dot.  {seg.prompt or ''}", 20, 0.12)
                    target = self.schedule.target_at(t)
                    if target:
                        radius = 14.0
                        if seg.phase in (Phase.GRID, Phase.VALIDATION, Phase.WARMUP):
                            frac = min(max((t - seg.start) / seg.duration, 0.0), 1.0)
                            radius = 20.0 - 12.0 * frac
                        self.draw_dot(p, target[0], target[1], radius)
        elif self.mode == "result":
            ok = self.profile is not None and (self.profile.validation_error_deg or 0) <= MAX_GOOD_ERROR_DEG
            if ok and self.profile is not None:
                from eyetracker.calibration.routine import validation_points
                for vx, vy in validation_points(self.screen_rect):
                    self.draw_dot(p, vx, vy, 6)
            if self.fitting or "\n\n" not in self.result_text:
                self.draw_text(p, self.result_text, 24)
            else:
                body, footer = self.result_text.rsplit("\n\n", 1)
                self.draw_page(p, "Calibration result", body, footer, body_size=16 if "\n•" in body else 19)
        if self.mode != "result":
            self.draw_chips(p, self.telemetry_chips())
            self.draw_warning_banner(p)
        p.end()

    def draw_gesture_prompt(self, p: QPainter, seg) -> None:
        """Wink step: "get ready" text at a normal size, the "NOW" cue large; no dot."""
        if seg.label == "open":
            self.draw_text(p, seg.prompt or "", 30)
        else:
            self.draw_text(p, seg.prompt or "", 54)

    # ------------------------------------------------------------- head telemetry
    def telemetry_chips(self) -> list[Chip]:
        """The head-pose chips for what's on screen now (empty = draw nothing)."""
        if not self._engine_live:
            return []
        t = self.telemetry
        if self.mode == "intro":
            return t.chips("intro") if self._face_ok else []
        if self.mode in ("phase_intro", "click_intro"):
            block = getattr(self, "_block_name", "")
            return t.chips(block if block in POSTURE_TARGETS else "page")
        if self.mode in ("lead_in", "run"):
            seg = self.schedule.segment_at(self.clock.now())
            if seg is None or seg.phase in (Phase.LOOK_AWAY, Phase.GESTURE):
                return []
            if seg.phase is Phase.HEAD:
                return t.chips("head")
            if seg.phase is Phase.POSTURE:
                return t.chips(seg.label)
            if t.pose is None:                  # dots / moving dot: speak up only when something's wrong
                return t.chips("still")
            return t.chips("still") if t.drifted() else []
        return []

