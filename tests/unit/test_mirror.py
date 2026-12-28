"""TC-MIR-*: mirror measurement of where the webcam sits relative to the screen.

"""
import math

import numpy as np
import pytest

from eyetracker.calibration import mirror as M
from eyetracker.model.screen_pose import ScreenPose, load_pose, nominal_rotation, save_pose
from helpers.mirror_scene import (FRAME, MM_PER_PX, SCREEN_MM, SCREEN_PX, TILTS, mirror_plane, render_view,
                                  synthetic_views, true_pose)


def rot_err_deg(A, B):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(A.T @ B) - 1) / 2))))


def test_board_layout_leaves_panel_free():
    """TC-MIR-01: ≥ 30 markers, unique ids, all on screen, none under the instruction panel."""
    markers = M.board_layout(*SCREEN_PX)
    assert len(markers) >= 30
    assert len({m.id for m in markers}) == len(markers)
    px, py, pw, ph = M.panel_rect(*SCREEN_PX)
    for m in markers:
        assert 0 <= m.x and m.x + m.size <= SCREEN_PX[0] and 0 <= m.y and m.y + m.size <= SCREEN_PX[1]
        assert m.x >= px + pw or m.x + m.size <= px or m.y >= py + ph or m.y + m.size <= py


def test_detects_markers_through_a_mirror():
    """TC-MIR-02: a mirrored board is read by flipping the image; corners come back in real-image pixels
    within 1 px. Without the flip almost nothing is read."""
    import cv2
    R, t = true_pose()
    f = M.default_focal(FRAME)
    img = render_view(R, t, f, 240, 0, 0)
    markers = {m.id: m for m in M.board_layout(*SCREEN_PX)}
    det = M.detect_markers(img, set(markers))
    assert len(det) >= 30
    n, d = mirror_plane(240, 0, 0)
    for i, pts in det.items():
        X = np.column_stack([markers[i].corners() * MM_PER_PX, np.zeros(4)])
        expect = M.project(M.reflect(X @ R.T + t, n, d), f, 0.0, FRAME)
        assert np.abs(pts - expect).max() < 1.0
    _, ids, _ = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(M.ARUCO_DICT)).detectMarkers(img)
    assert ids is None or len(ids) < 0.2 * len(det)


def test_solves_the_screen_pose():
    """TC-MIR-03: 6 mirror tilts, 0.3 px noise, focal length 4 % off the spec, mild barrel distortion →
    corner within 1.5 mm, orientation within 0.2°, focal length within 1 %, marked good."""
    R, t = true_pose()
    f = M.default_focal(FRAME) * 1.04
    views = synthetic_views(R, t, f, k1=-0.05)
    pose = M.solve(views, M.board_layout(*SCREEN_PX), SCREEN_PX, SCREEN_MM, FRAME)
    assert np.linalg.norm(pose.t - t) < 1.5
    assert rot_err_deg(pose.R, R) < 0.2
    assert abs(pose.f_px / f - 1) < 0.01
    assert pose.rms_px < 0.6 and pose.good and pose.n_views == 6


def test_drops_a_bad_view():
    """TC-MIR-04: one mirror position with corrupted corners (8 px off) is dropped; the rest still solve."""
    R, t = true_pose()
    f = M.default_focal(FRAME)
    views = synthetic_views(R, t, f)
    rng = np.random.default_rng(3)
    views[2] = {i: c + rng.normal(0, 8, c.shape) for i, c in views[2].items()}
    pose = M.solve(views, M.board_layout(*SCREEN_PX), SCREEN_PX, SCREEN_MM, FRAME)
    assert pose.n_views == 5
    assert np.linalg.norm(pose.t - t) < 2.0 and rot_err_deg(pose.R, R) < 0.3


def test_too_few_views():
    """TC-MIR-05: two mirror positions can't fix the pose → MirrorSolveError (never a silent guess)."""
    R, t = true_pose()
    views = synthetic_views(R, t, M.default_focal(FRAME), tilts=TILTS[:2])
    with pytest.raises(M.MirrorSolveError):
        M.solve(views, M.board_layout(*SCREEN_PX), SCREEN_PX, SCREEN_MM, FRAME)


def test_view_collector():
    """TC-MIR-06: a view is taken after STABLE_FRAMES steady frames; the same tilt again is refused
    ("same"); a moving mirror resets; too few markers → "few"."""
    R, t = true_pose()
    f = M.default_focal(FRAME)
    markers = M.board_layout(*SCREEN_PX)
    a, b = synthetic_views(R, t, f, tilts=TILTS[:2], noise=0.05)
    col = M.ViewCollector(markers, SCREEN_PX, SCREEN_MM, FRAME, target=2)
    few = dict(list(a.items())[:3])
    assert col.feed(few) == "few"
    statuses = [col.feed(a) for _ in range(M.STABLE_FRAMES)]
    assert statuses[-1] == "captured" and statuses[:-1] == ["holding"] * (M.STABLE_FRAMES - 1)
    assert [col.feed(a) for _ in range(M.STABLE_FRAMES)][-1] == "same"
    moved = {i: c + 5.0 for i, c in a.items()}
    assert col.feed(moved) == "moving"
    for _ in range(M.STABLE_FRAMES):
        s = col.feed(b)
    assert s == "captured" and col.done and len(col.views) == 2


def test_pose_storage_and_description(isolated_home):
    """TC-MIR-07: JSON round trip; describe() reads the lens 2 cm right of centre, 2.3 cm above the top
    edge, tipped 14° down for the synthetic rig."""
    R, t = true_pose(tilt=14.0, turn=0.0, roll=0.0, offset=(20.0, 15.0, 4.0))
    pose = ScreenPose(R, t, 1400.0, FRAME, SCREEN_MM, SCREEN_PX, rms_px=0.4, n_views=6, std_t_mm=1.0,
                      std_rot_deg=0.1, when="2025-01-01T12:00:00")
    save_pose("Example HD WebCam", pose)
    back = load_pose("Example HD WebCam")
    assert np.allclose(back.R, pose.R) and np.allclose(back.t, pose.t) and back.f_px == 1400.0 and back.good
    d = back.describe()
    assert d["offset_mm"] == pytest.approx(20.0, abs=0.5)
    assert d["tip_deg"] == pytest.approx(14.0, abs=0.1)
    assert d["above_mm"] > 10                       # the lens sits above the picture's top edge
    assert abs(d["turn_deg"]) < 0.1 and abs(d["roll_deg"]) < 0.1
    assert "right of the screen centre" in back.summary_lines()[0]
    assert load_pose("another camera") is None


def _geo_data(n=400, seed=0, size_scale=1.0):
    from eyetracker.model.geometric import REQUIRED
    rng = np.random.default_rng(seed)
    names = list(REQUIRED) + ["head_yaw", "ear"]
    X = np.zeros((n, len(names)))
    X[:, 0] = rng.uniform(-0.35, 0.35, n)        # gaze_yaw /45
    X[:, 1] = rng.uniform(-0.45, -0.05, n)       # gaze_pitch /45 (looking down at the screen)
    X[:, 2] = rng.normal(0.5, 0.03, n)           # face_cx
    X[:, 3] = rng.normal(0.5, 0.03, n)           # face_cy
    X[:, 4] = rng.normal(0.34, 0.01, n) * size_scale
    X[:, 6] = 0.3
    return X, names


def test_geometric_model_uses_the_pose():
    """TC-MIR-08: (a) a pose equal to the default parametrisation gives the same projection;
    (b) usable_pose ignores a measurement from another resolution or a poor one."""
    from types import SimpleNamespace

    from eyetracker.model.geometric import GeometricGazeModel, usable_pose
    X, names = _geo_data()
    screen = SimpleNamespace(x=0, y=0, width=SCREEN_PX[0], height=SCREEN_PX[1])
    base = GeometricGazeModel(screen_width_mm=SCREEN_MM, frame=FRAME)
    p = np.array([-1.2, 2.0, -1.1, 3.0, 0.0, 0.0, 15.0, 20.0, 12.0, 190.0])
    base._idx = {n: i for i, n in enumerate(names)}
    base.screen_ = (0.0, 0.0, float(SCREEN_PX[0]), float(SCREEN_PX[1]))
    f = base._focal_over_width() * FRAME[0]
    pose = ScreenPose(nominal_rotation(12.0), [SCREEN_MM / 2 + 15.0, 20.0, 0.0], f, FRAME, SCREEN_MM, SCREEN_PX,
                      rms_px=0.4, std_t_mm=1.0, std_rot_deg=0.1)
    posed = GeometricGazeModel(screen_width_mm=SCREEN_MM, frame=FRAME, screen_pose=pose)
    posed._idx, posed.screen_ = base._idx, base.screen_
    q = p.copy()
    q[6:9] = 0.0                                  # corrections on top of the measured pose
    assert np.allclose(base._project(X, p), posed._project(X, q), atol=1e-6)
    assert usable_pose(pose, FRAME, SCREEN_MM) is pose
    assert usable_pose(pose, (640, 480), SCREEN_MM) is None
    poor = ScreenPose(pose.R, pose.t, f, FRAME, SCREEN_MM, SCREEN_PX, rms_px=4.0)
    assert usable_pose(poor, FRAME, SCREEN_MM) is None


def test_pose_helps_when_the_webcam_is_turned_and_you_lean_in():
    """TC-MIR-09: a webcam turned 6° and rolled 3° on its clip, 25 mm off-centre. Fitted on the normal
    posture, scored on a 20 % lean-in: with the true pose the error stays near zero; without it the
    model's guessed geometry costs clearly more."""
    from types import SimpleNamespace

    from eyetracker.model.geometric import GeometricGazeModel
    screen = SimpleNamespace(x=0, y=0, width=SCREEN_PX[0], height=SCREEN_PX[1])
    R, t = true_pose(tilt=10.0, turn=6.0, roll=3.0, offset=(25.0, 18.0, 2.0))
    truth_pose = ScreenPose(R, t, M.default_focal(FRAME), FRAME, SCREEN_MM, SCREEN_PX, rms_px=0.4,
                            std_t_mm=1.0, std_rot_deg=0.1)
    gen = GeometricGazeModel(screen_width_mm=SCREEN_MM, frame=FRAME, screen_pose=truth_pose)
    X, names = _geo_data(600, seed=1)
    gen._idx = {n: i for i, n in enumerate(names)}
    gen.screen_ = (0.0, 0.0, float(SCREEN_PX[0]), float(SCREEN_PX[1]))
    p_true = np.array([-1.0, 1.0, -1.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 170.0])
    Y = gen._project(X, p_true)
    keep = (Y[:, 0] > 0) & (Y[:, 0] < SCREEN_PX[0]) & (Y[:, 1] > 0) & (Y[:, 1] < SCREEN_PX[1])
    X, Y = X[keep], Y[keep]
    Xl, _ = _geo_data(600, seed=2, size_scale=1.2)
    Yl = gen._project(Xl, p_true)
    kl = (Yl[:, 0] > 0) & (Yl[:, 0] < SCREEN_PX[0]) & (Yl[:, 1] > 0) & (Yl[:, 1] < SCREEN_PX[1])
    Xl, Yl = Xl[kl], Yl[kl]
    groups = np.arange(len(X)) // 20

    def lean_error(pose):
        m = GeometricGazeModel(screen_width_mm=SCREEN_MM, frame=FRAME, cv=False, screen_pose=pose)
        m.fit(X, Y, groups, names, screen)
        return float(np.mean(np.linalg.norm(m.predict(Xl) - Yl, axis=1)))

    with_pose, without = lean_error(truth_pose), lean_error(None)
    assert with_pose < 5.0                        # px
    assert without > 2 * with_pose + 5.0
