"""TC-TEL-*: live head telemetry for the calibration window (eyetracker/calibration/telemetry.py)."""
import numpy as np
import pytest

from eyetracker.calibration.telemetry import (
    HOME_GRID_SAMPLES, HeadPose, HeadTelemetry, distance_ratio, head_pose,
)

L2CS = ["gaze_pitch", "gaze_yaw", "face_cx", "face_cy", "face_size", "head_yaw", "head_pitch", "head_roll", "ear"]


def _f(turn=0.0, nod=0.0, tilt=0.0, size=0.37):
    return np.array([0, 0, 0.5, 0.4, size, turn / 45, nod / 45, tilt / 45, 0.3])


def _pose(turn=0.0, nod=0.0, tilt=0.0, size=0.37, cy=float("nan")):
    return HeadPose(turn, nod, tilt, size, 0.5, cy)


def test_tc_tel_01_head_pose_from_l2cs_and_mediapipe_features():
    """TC-TEL-01: degrees from the /45-scaled columns; face_size (L2CS) or face_scale (MediaPipe) for
    distance; None without the head columns or with a length mismatch."""
    p = head_pose(_f(turn=9, nod=-4.5, tilt=2.25, size=0.3), L2CS)
    assert (p.turn, p.nod, p.tilt, p.size) == pytest.approx((9, -4.5, 2.25, 0.3))
    mp = ["head_yaw", "head_pitch", "head_roll", "face_scale"]
    assert head_pose([0.2, 0.0, 0.0, 0.5], mp).size == 0.5 and head_pose([0.2, 0, 0, 0.5], mp).turn == pytest.approx(9)
    assert head_pose(_f(), L2CS[:-1]) is None and head_pose([0.1], ["gaze_yaw"]) is None and head_pose(None, L2CS) is None


def test_tc_tel_02_home_relative_values_and_drift():
    """TC-TEL-02: home = the start-screen posture at SPACE, replaced by the median of the first recorded
    dots; values are relative to it; sitting back reads > 100 %; drift beyond 5° / 7 % is flagged."""
    t = HeadTelemetry()
    for _ in range(30):
        t.update(_pose(turn=10, nod=5))
    t.set_home_from_recent()
    assert t.home.turn == pytest.approx(10) and not t.home_from_dots
    for _ in range(HOME_GRID_SAMPLES):
        t.update(_pose(turn=2, nod=6, size=0.37), dots=True)
    assert t.home_from_dots and t.home.turn == pytest.approx(2)
    t.set_home_from_recent()                                   # (a redo of SPACE doesn't undo the dots home)
    assert t.home.turn == pytest.approx(2)
    t.update(_pose(turn=5, nod=6, size=0.37))
    assert not t.drifted()
    t.update(_pose(turn=8.5, nod=6, size=0.37))
    assert t.drifted()
    t.update(_pose(turn=2, nod=6, size=0.31))                  # sat back: face smaller
    assert t.relative()[3] == pytest.approx(0.37 / 0.31) and t.drifted()
    assert distance_ratio(_pose(size=0.0), t.home) is None


def test_tc_tel_03_guided_head_move_coverage():
    """TC-TEL-03: each guided move fills its own bar: nod 12°, closer/back 15 % of home distance, slide (face
    height) 8 % of the picture, circle turn 12° and nod 8°; a new move starts from zero."""
    t = HeadTelemetry()
    t.home = _pose()
    t.start_move("head_distance")
    t.update(_pose(size=t.home.size))
    t.update(_pose(size=t.home.size / 1.075))                  # ~7.5 % farther
    assert t.coverage() == (pytest.approx(0.5, abs=0.02), False)
    t.update(_pose(size=t.home.size / 0.92))                   # then 8 % closer
    assert t.coverage()[1] and "of 15%" in t.coverage_text()
    t.start_move("head_nod")
    assert t.coverage() == (0.0, False)
    for a in (-6, 6):
        t.update(_pose(nod=a))
    assert t.coverage()[1]
    t.start_move("head_slide")
    for cy in (0.50, 0.46):                                    # sat up taller: face higher in the picture
        t.update(_pose(cy=cy))
    assert t.coverage() == (pytest.approx(0.5), False)
    t.update(_pose(cy=0.55))                                   # slumped down
    assert t.coverage() == (1.0, True)
    t.start_move("head_circle")
    for a, b in ((-6, -4), (6, 0)):
        t.update(_pose(turn=a, nod=b))
    assert not t.coverage()[1]
    t.update(_pose(turn=0, nod=4))
    assert t.coverage()[1]
    t.start_move("on")                                         # not a guided move
    assert t.move is None and t.coverage() == (0.0, False)


def test_tc_tel_04_chips_per_context():
    """TC-TEL-04: grey absolute chips on the start screen; green/amber vs home for the dots; the posture
    distance target; a coverage chip with a bar in the head step; a face-lost chip without a face."""
    t = HeadTelemetry()
    t.update(_pose(turn=12, nod=-3))
    intro = t.chips("intro")
    assert [c.state for c in intro] == ["info"] * 3 and intro[0].text == "Turned 12° left" and intro[1].text == "Tipped 3° up"
    t.home = _pose()
    t.update(_pose(turn=-2, nod=7))
    still = {c.text.split()[0]: c.state for c in t.chips("still")}
    assert still == {"Turned": "ok", "Tipped": "warn", "Tilted": "ok", "Distance": "ok"}
    t.update(_pose(size=0.31))                                  # 119 %
    back = t.chips("posture_back")
    assert back[0].state == "ok" and "119%" in back[0].text and "aim ≥ 112%" in back[0].text
    assert t.chips("posture_in")[0].state == "warn"
    t.start_move("head_nod")
    t.update(_pose(nod=6))
    head = t.chips("head")
    assert head[-1].progress is not None and head[-1].state == "warn" and "of 12°" in head[-1].text
    t.update(None)
    assert [c.text for c in t.chips("still")] == ["⚠ Face lost: face the camera"]


def test_tc_tel_05_return_to_the_calibration_posture():
    """TC-TEL-05: outside calibration, home = the profile's posture_ref; the 'return' chips go green within
    4° / 6 % / 3 % of the picture and say what to do (turn back, lean in, move left …; non-mirrored camera:
    your left = the picture's right)."""
    from eyetracker.calibration.telemetry import pose_from_reference
    ref = {"head_yaw": 2 / 45, "head_pitch": 6 / 45, "head_roll": 0.0, "face_size": 0.36, "face_cx": 0.5, "face_cy": 0.34}
    home = pose_from_reference(ref)
    assert (home.turn, home.nod, home.size, home.cx, home.cy) == pytest.approx((2, 6, 0.36, 0.5, 0.34))
    assert pose_from_reference({}) is None and pose_from_reference(None) is None
    t = HeadTelemetry()
    t.home = home
    t.update(HeadPose(3, 7, 1, 0.37, 0.51, 0.35))
    assert t.at_home() and t.position_hint() == ("Position ✓", True)
    t.update(HeadPose(2, 6, 0, 0.30, 0.44, 0.39))          # sat back, face to the picture's left and lower
    chips = {c.text.split()[0]: c for c in t.chips("return")}
    assert not t.at_home() and chips["Lean"].text == "Lean in (distance 120%)" and chips["Lean"].state == "warn"
    assert chips["Position:"].text == "Position: move left, sit taller" and chips["Position:"].state == "warn"
    t.update(HeadPose(12, 6, 0, 0.36, 0.5, 0.34))                 # turned 10° to the left of home
    assert t.chips("return")[0].text == "Turn head 10° right" and t.chips("return")[0].state == "warn"
    t.update(HeadPose(2, 6, 0, 0.36, 0.5, 0.34))
    assert [c.text for c in t.chips("return")][:4] == ["Turn ✓", "Tip ✓", "Tilt ✓", "Distance ✓"]


def test_tc_tel_06_head_slide_measure():
    """TC-TEL-06: the slide move (sit up taller, slump down) is measured as the range of the face centre's
    height in the picture (face_cy), target 0.08; frames without a face centre don't count; the chip asks
    for a level head when the nod range passes 12° (nodding moves the face box too); turning and moving
    closer don't fill it. Recordings with the old 'head_turn' label are not a guided move any more."""
    from eyetracker.calibration.telemetry import HEAD_MOVES, SLIDE_LEVEL_DEG
    assert HEAD_MOVES["head_slide"][1:] == ("slide", 0.08) and "head_turn" not in HEAD_MOVES
    assert list(HEAD_MOVES) == ["head_slide", "head_nod", "head_distance", "head_circle"]
    assert "TALLER" in HEAD_MOVES["head_slide"][0] and "DOWN" in HEAD_MOVES["head_slide"][0]
    t = HeadTelemetry()
    t.home = _pose(cy=0.50)
    t.start_move("head_slide")
    assert t.coverage() == (0.0, False) and t.coverage_text() == "up/down 0% of 8%"
    for turn, size in ((-15, 0.37), (15, 0.30), (0, 0.45)):    # turning / distance alone: no slide
        t.update(_pose(turn=turn, size=size, cy=0.50))
    t.update(_pose(cy=float("nan")))                           # (MediaPipe without a face centre, etc.)
    assert t.coverage() == (0.0, False)
    for cy in (0.48, 0.47, 0.49, 0.52):                        # a slow 5 % of the picture
        t.update(_pose(cy=cy))
    prog, done = t.coverage()
    assert prog == pytest.approx(0.05 / 0.08) and not done and t.coverage_text() == "up/down 5% of 8%"
    chip = t.chips("head")[-1]
    assert chip.state == "warn" and chip.progress == pytest.approx(0.625)
    t.update(_pose(cy=0.56, nod=SLIDE_LEVEL_DEG + 1))          # done, but nodded a lot on the way
    assert t.coverage() == (1.0, True)
    chip = t.chips("head")[-1]
    assert chip.state == "ok" and chip.text == "✓ up/down 9% of 8%  · keep your head level"
    t.start_move("head_turn")                                  # old label from earlier recordings
    assert t.move is None and t.coverage() == (0.0, False) and t.coverage_text() == ""
    assert all(c.progress is None for c in t.chips("head"))


def test_tc_tel_07_slide_from_live_features():
    """TC-TEL-07: the slide reads face_cy straight from the engine's feature vector (L2CS / UniGaze
    names), so a synthetic sit-up / slump sequence of feature vectors fills the bar."""
    names = L2CS
    t = HeadTelemetry()
    t.start_move("head_slide")
    for cy in np.linspace(0.40, 0.49, 10):                     # 0.09 of the picture height
        f = _f()
        f[names.index("face_cy")] = cy
        t.update(head_pose(f, names))
    assert t.coverage()[1] and t.coverage_text().startswith("up/down 9%")
