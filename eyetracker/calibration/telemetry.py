"""Live head-pose telemetry for the calibration window: turn / nod / tilt / distance relative to the
posture you calibrate in ("home"), plus how much of a guided head movement has been covered.

Pure logic (no Qt); the window draws the chips.

Sign conventions: head_yaw is positive when the head turns to the user's LEFT and head_pitch is positive when
the head tips DOWN. Distance comes from the face size in the camera picture: home size / current size, so
sitting back reads > 100 % and leaning in < 100 %. Position comes from the face centre in the
(non-mirrored) camera picture: moving to your LEFT moves the face to the picture's RIGHT (face_cx up),
sitting taller moves it up (face_cy down).

Outside calibration the same chips guide you back to the calibration posture (`profile.posture_ref`,
context "return"): the webcam rides on the lid, so the head-to-camera position fully describes where your
head is relative to the screen, and getting it back makes the calibration valid again.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

STILL_DEG = 5.0              # dots / moving dot: amber when turn, nod or tilt drift further than this from home
STILL_DIST = 0.07            # … or distance more than ±7 %
HOME_INTRO_SAMPLES = 45      # home at SPACE = median of the last ~1.5 s on the start screen …
HOME_GRID_SAMPLES = 60       # … replaced by the median of the first ~2 s of recorded dots
POSTURE_TARGETS = {"posture_back": 1.12, "posture_in": 0.92}   # distance to reach (≥ for back, ≤ for in)
RETURN_DEG = 4.0             # "return to the calibration posture": turn / nod / tilt within 4°,
RETURN_DIST = 0.06           # distance within ±6 %,
RETURN_POS = 0.03            # face centre within 3 % of the picture (≈ 2 cm at arm's length)

# guided head step: label → (what to do, measure, range to cover). Measures: turn/nod in degrees, slide as
# the range of the face centre's height (face_cy) as a fraction of the picture height.
# A vertical slide is what a different seat height or lid angle looks like to the lid-mounted camera. Old
# recordings may carry a "head_turn" label: it is no longer a guided move (start_move → no coverage), and the
# benchmark keys on the phase, not the label.
HEAD_MOVES: dict[str, tuple[str, str, float]] = {
    "head_slide": ("Sit up slowly TALLER, then slump DOWN", "slide", 0.08),
    "head_nod": ("Nod slowly UP and DOWN", "nod", 12.0),
    "head_distance": ("Move your head slowly CLOSER to the screen and BACK", "distance", 0.15),
    "head_circle": ("Move your head in a slow CIRCLE", "circle", 0.0),   # turn ≥ 12° and nod ≥ 8°
}
CIRCLE_TARGET = (12.0, 8.0)
# Slide: 0.08 of the picture height ≈ 2.5 cm of head height at 60 cm (C270, f ≈ 1410 px, 720 px tall),
# a bit more than the posture check's sit back vs lean in moves it. face_cy is
# in picture heights for L2CS / UniGaze (MediaPipe's is in picture widths: the same target asks ~1.8× more
# there). Nodding also moves the face box (~0.005 of the picture per degree), so past SLIDE_LEVEL_DEG of
# nod the chip asks for a level head.
SLIDE_LEVEL_DEG = 12.0


@dataclass(frozen=True)
class HeadPose:
    turn: float       # degrees, + = turned to the user's left
    nod: float        # degrees, + = tipped down
    tilt: float       # degrees
    size: float       # face width as a fraction of the frame (0 if unknown)
    cx: float = float("nan")    # face centre in the picture (0..1), NaN if unknown
    cy: float = float("nan")


def head_pose(features, names: Sequence[str]) -> HeadPose | None:
    """Head pose from a feature vector (L2CS or MediaPipe names), None if the needed columns are missing."""
    if features is None or not names or len(features) != len(names):
        return None
    if not all(n in names for n in ("head_yaw", "head_pitch", "head_roll")):
        return None
    f = np.asarray(features, float)
    size_name = "face_size" if "face_size" in names else ("face_scale" if "face_scale" in names else None)
    size = float(f[names.index(size_name)]) if size_name else 0.0
    cx = float(f[names.index("face_cx")]) if "face_cx" in names else float("nan")
    cy = float(f[names.index("face_cy")]) if "face_cy" in names else float("nan")
    return HeadPose(45.0 * f[names.index("head_yaw")], 45.0 * f[names.index("head_pitch")],
                    45.0 * f[names.index("head_roll")], size, cx, cy)


def pose_from_reference(ref: dict | None) -> HeadPose | None:
    """The calibration posture stored in a profile (`posture_ref`: head/face feature medians)."""
    if not ref or not all(k in ref for k in ("head_yaw", "head_pitch")):
        return None
    size = ref.get("face_size", ref.get("face_scale", 0.0))
    return HeadPose(45.0 * ref["head_yaw"], 45.0 * ref["head_pitch"], 45.0 * ref.get("head_roll", 0.0),
                    float(size or 0.0), float(ref.get("face_cx", float("nan"))), float(ref.get("face_cy", float("nan"))))


def median_pose(poses: Sequence[HeadPose]) -> HeadPose | None:
    if not poses:
        return None
    a = np.array([[p.turn, p.nod, p.tilt, p.size, p.cx, p.cy] for p in poses], float)
    return HeadPose(*map(float, np.median(a, axis=0)))


def distance_ratio(pose: HeadPose, home: HeadPose | None) -> float | None:
    """home size / current size: > 1 = farther than home (sat back), < 1 = closer."""
    if home is None or pose.size <= 0 or home.size <= 0:
        return None
    return home.size / pose.size


@dataclass(frozen=True)
class Chip:
    text: str
    state: str        # "ok" (green) | "warn" (amber) | "info" (grey)
    progress: float | None = None     # 0..1 bar under the chip (head-move coverage)


def _side(value: float, pos: str, neg: str) -> str:
    v = round(value)
    return "0°" if v == 0 else f"{abs(v)}° {pos if v > 0 else neg}"


class HeadTelemetry:
    """Keeps the latest pose, the home pose and the range covered during the current guided head move."""

    def __init__(self):
        self.pose: HeadPose | None = None
        self.home: HeadPose | None = None
        self.home_from_dots = False
        self._recent: deque[HeadPose] = deque(maxlen=HOME_INTRO_SAMPLES)
        self._dots: list[HeadPose] = []
        self.move: str | None = None
        self._move_poses: list[HeadPose] = []

    # ------------------------------------------------------------------ input
    def update(self, pose: HeadPose | None, *, dots: bool = False) -> None:
        """Feed every live pose (None = no face). dots=True while recorded grid dots are on screen."""
        self.pose = pose
        if pose is None:
            return
        self._recent.append(pose)
        if dots and not self.home_from_dots:
            self._dots.append(pose)
            if len(self._dots) >= HOME_GRID_SAMPLES:
                self.home, self.home_from_dots = median_pose(self._dots), True
        if self.move is not None:
            self._move_poses.append(pose)

    def set_home_from_recent(self) -> None:
        """SPACE on the start screen: the way you sit now is home (refined by the first dots)."""
        if self._recent and not self.home_from_dots:
            self.home = median_pose(list(self._recent))

    def start_move(self, label: str | None) -> None:
        self.move = label if label in HEAD_MOVES else None
        self._move_poses = []

    # ------------------------------------------------------------------ derived
    def relative(self) -> tuple[float, float, float, float | None] | None:
        """(turn, nod, tilt, distance ratio) relative to home (absolute angles before home exists)."""
        if self.pose is None:
            return None
        h = self.home
        p = self.pose
        if h is None:
            return p.turn, p.nod, p.tilt, None
        return p.turn - h.turn, p.nod - h.nod, p.tilt - h.tilt, distance_ratio(p, h)

    def position_hint(self) -> tuple[str, bool] | None:
        """("Position ✓" | "Move left / right, sit taller / lower", ok) vs home, None if unknown."""
        p, h = self.pose, self.home
        if p is None or h is None or any(math.isnan(v) for v in (p.cx, p.cy, h.cx, h.cy)):
            return None
        dx, dy = p.cx - h.cx, p.cy - h.cy
        parts = []
        if dx < -RETURN_POS:
            parts.append("move left")        # face too far to the picture's left = you're to your right
        elif dx > RETURN_POS:
            parts.append("move right")
        if dy > RETURN_POS:
            parts.append("sit taller")
        elif dy < -RETURN_POS:
            parts.append("sit lower")
        if not parts:
            return "Position ✓", True
        return "Position: " + ", ".join(parts), False

    def at_home(self) -> bool:
        """Back in the home posture (the "return" chips are all green)."""
        return bool(self.chips("return")) and all(c.state == "ok" for c in self.chips("return"))

    def drifted(self) -> bool:
        r = self.relative()
        if r is None or self.home is None:
            return False
        turn, nod, tilt, dist = r
        return (max(abs(turn), abs(nod), abs(tilt)) > STILL_DEG
                or (dist is not None and abs(dist - 1.0) > STILL_DIST))

    def coverage(self) -> tuple[float, bool]:
        """(progress 0..1, done) of the current guided head move."""
        if self.move is None or not self._move_poses:
            return 0.0, False
        _, measure, target = HEAD_MOVES[self.move]
        turn_r, nod_r, slide_r = self._ranges()
        if measure == "turn":
            prog = turn_r / target
        elif measure == "nod":
            prog = nod_r / target
        elif measure == "slide":
            prog = slide_r / target
        elif measure == "distance":
            prog = self._distance_range() / target
        else:
            prog = min(turn_r / CIRCLE_TARGET[0], nod_r / CIRCLE_TARGET[1])
        return min(prog, 1.0), prog >= 1.0

    def _distance_range(self) -> float:
        """Range of (home face size / face size) over the current move: 0.15 = moved 15 % closer and back."""
        sizes = np.array([p.size for p in self._move_poses], float)
        sizes = sizes[sizes > 0]
        home = self.home.size if self.home is not None and self.home.size > 0 else (
            float(np.median(sizes)) if len(sizes) else 0.0)
        return float(np.ptp(home / sizes)) if len(sizes) and home > 0 else 0.0

    def _ranges(self) -> tuple[float, float, float]:
        """(turn range °, nod range °, face-height range as a fraction of the picture) of the current move;
        poses without a face centre (NaN cy) don't count towards the slide."""
        if not self._move_poses:
            return 0.0, 0.0, 0.0
        a = np.array([[p.turn, p.nod, p.cy] for p in self._move_poses], float)
        cy = a[:, 2][np.isfinite(a[:, 2])]
        return float(np.ptp(a[:, 0])), float(np.ptp(a[:, 1])), float(np.ptp(cy)) if len(cy) else 0.0

    def coverage_text(self) -> str:
        if self.move is None:
            return ""
        _, measure, target = HEAD_MOVES[self.move]
        turn_r, nod_r, slide_r = self._ranges()
        if measure == "turn":
            return f"turned {turn_r:.0f}° of {target:.0f}°"
        if measure == "nod":
            return f"nodded {nod_r:.0f}° of {target:.0f}°"
        if measure == "slide":
            text = f"up/down {slide_r * 100:.0f}% of {target * 100:.0f}%"
            return text + ("  · keep your head level" if nod_r > SLIDE_LEVEL_DEG else "")
        if measure == "distance":
            return f"moved {self._distance_range() * 100:.0f}% of {target * 100:.0f}%"
        return f"turn {turn_r:.0f}°/{CIRCLE_TARGET[0]:.0f}°, nod {nod_r:.0f}°/{CIRCLE_TARGET[1]:.0f}°"

    # ------------------------------------------------------------------ display
    def chips(self, context: str) -> list[Chip]:
        """Chips to draw. context: "intro" (grey, absolute), "still" (dots / moving dot: green or amber vs
        home), "head" (live values + coverage of the current move), "posture_back" / "posture_in"
        (distance target), "page" (step screens: like still, so you can settle back before SPACE)."""
        r = self.relative()
        if r is None:
            return [Chip("⚠ Face lost: face the camera", "warn")]
        turn, nod, tilt, dist = r
        if context == "return" and self.home is not None:
            # instructions (what to do to get back), or ✓
            def fix(ok: bool, good: str, todo: str) -> Chip:
                return Chip(good if ok else todo, "ok" if ok else "warn")
            out = [fix(abs(turn) <= RETURN_DEG, "Turn ✓", f"Turn head {abs(round(turn))}° {'right' if turn > 0 else 'left'}"),
                   fix(abs(nod) <= RETURN_DEG, "Tip ✓", f"Tip head {abs(round(nod))}° {'up' if nod > 0 else 'down'}"),
                   fix(abs(tilt) <= RETURN_DEG, "Tilt ✓", f"Straighten head ({abs(round(tilt))}° tilted)")]
            if dist is not None:
                ok = abs(dist - 1.0) <= RETURN_DIST
                out.append(fix(ok, "Distance ✓", f"{'Lean in' if dist > 1.0 else 'Sit back'} (distance {dist * 100:.0f}%)"))
            pos = self.position_hint()
            if pos is not None:
                out.append(Chip(pos[0], "ok" if pos[1] else "warn"))
            return out
        if context == "intro" or self.home is None:
            return [Chip(f"Turned {_side(turn, 'left', 'right')}", "info"), Chip(f"Tipped {_side(nod, 'down', 'up')}", "info"),
                    Chip(f"Tilted {abs(round(tilt))}°", "info")]

        def st(ok: bool) -> str:
            return "ok" if ok else "warn"

        if context in POSTURE_TARGETS:
            goal = POSTURE_TARGETS[context]
            reached = dist is not None and (dist >= goal if context == "posture_back" else dist <= goal)
            aim = f"aim ≥ {goal * 100:.0f}%" if context == "posture_back" else f"aim ≤ {goal * 100:.0f}%"
            d = "?" if dist is None else f"{dist * 100:.0f}%"
            return [Chip(f"Distance {d}  ({aim})", st(reached)),
                    Chip(f"Tipped {_side(nod, 'down', 'up')}", st(abs(nod) <= 2 * STILL_DEG))]
        if context == "head":
            prog, done = self.coverage()
            out = [Chip(f"Turned {_side(turn, 'left', 'right')}", "info"), Chip(f"Tipped {_side(nod, 'down', 'up')}", "info"),
                   Chip(f"Tilted {abs(round(tilt))}°", "info")]
            if dist is not None:
                out.append(Chip(f"Distance {dist * 100:.0f}%", "info"))
            if self.move is not None:
                out.append(Chip(("✓ " if done else "") + self.coverage_text(), st(done), prog))
            return out
        d_ok = dist is None or abs(dist - 1.0) <= STILL_DIST
        out = [Chip(f"Turned {_side(turn, 'left', 'right')}", st(abs(turn) <= STILL_DEG)),
               Chip(f"Tipped {_side(nod, 'down', 'up')}", st(abs(nod) <= STILL_DEG)),
               Chip(f"Tilted {abs(round(tilt))}°", st(abs(tilt) <= STILL_DEG))]
        if dist is not None:
            out.append(Chip(f"Distance {dist * 100:.0f}%", st(d_ok)))
        return out
