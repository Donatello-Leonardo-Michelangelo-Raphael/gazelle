"""TC-CAL-*: calibration schedule, sample labelling, and profile training.

"""
import math

import numpy as np
import pytest

pytest.importorskip("eyetracker.calibration.routine", reason="calibration routine not implemented yet")
from eyetracker.calibration.routine import (  # noqa: E402
    LOOK_AWAY_PROMPTS, CalibrationSchedule, Phase, SampleCollector, grid_points, lissajous,
    train_profile, validation_points,
)

from helpers.synthetic import EAR_CLOSED, EAR_OPEN, SCREEN_H, SCREEN_W, simulate_calibration  # noqa: E402


def _min_dist(p, pts):
    return min(math.dist(p, q) for q in pts)


# ----------------------------------------------------------------------------- target layout
def test_tc_cal_01_grid_is_4x4_covering_corners(screen):
    """TC-CAL-01: 16 dots (4×4: four rows for better vertical coverage) incl. the 4 corners, all on screen."""
    pts = grid_points(screen)
    assert len(pts) == 16 == len(set(pts))
    assert len({round(y) for _, y in pts}) == 4
    m = 0.08
    for corner in [(m * SCREEN_W, m * SCREEN_H), ((1 - m) * SCREEN_W, m * SCREEN_H),
                   (m * SCREEN_W, (1 - m) * SCREEN_H), ((1 - m) * SCREEN_W, (1 - m) * SCREEN_H)]:
        assert _min_dist(corner, pts) < 1
    assert all(screen.contains(x, y) for x, y in pts)


def test_tc_cal_02_validation_points_are_fresh(screen):
    """TC-CAL-02: 9 validation dots on a 3×3 layout incl. the corners, each ≥ 100 px from every grid dot."""
    val = validation_points(screen)
    grid = grid_points(screen)
    assert len(val) == 9 and len(set(val)) == 9
    assert all(_min_dist(v, grid) >= 100 for v in val)
    xs, ys = sorted({x for x, _ in val}), sorted({y for _, y in val})
    assert len(xs) == 3 and len(ys) == 3                               # full 3×3: corners included
    assert xs[0] < 0.2 * SCREEN_W and xs[-1] > 0.8 * SCREEN_W and ys[0] < 0.2 * SCREEN_H


def test_tc_cal_03_lissajous_stays_on_screen_and_is_followable(screen):
    """TC-CAL-03: pursuit path never leaves the screen and peaks < 1000 px/s (≈ 17°/s)."""
    ts = np.linspace(0, 20, 2001)
    pts = np.array([lissajous(t, screen) for t in ts])
    assert pts[:, 0].min() > 0 and pts[:, 0].max() < SCREEN_W
    assert pts[:, 1].min() > 0 and pts[:, 1].max() < SCREEN_H
    speed = np.linalg.norm(np.diff(pts, axis=0), axis=1) / np.diff(ts)
    assert speed.max() < 1000
    # covers most of the screen
    assert np.ptp(pts[:, 0]) > 0.7 * SCREEN_W and np.ptp(pts[:, 1]) > 0.7 * SCREEN_H


# ----------------------------------------------------------------------------- schedule
def test_tc_cal_04_phases_in_order_and_durations(screen):
    """TC-CAL-04: 4 warm-up dots → three passes over the 16 grid points (each reshuffled, never the same
    point twice in a row) with the 9 validation dots interleaved over all three → PURSUIT → HEAD (4 guided
    moves × 6 s) → LOOK_AWAY → GESTURE (wink training, 21.3 s) → POSTURE (2 blocks × 5 dots), back-to-back,
    162.0 s of timed phases."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    phases = [seg.phase for seg in s.segments]
    assert phases[:4] == [Phase.WARMUP] * 4
    assert phases.count(Phase.GRID) == 48 and phases.count(Phase.VALIDATION) == 9
    grid = [seg for seg in s.segments if seg.phase is Phase.GRID]
    assert [g.label for g in grid] == ["on"] * 16 + ["on2"] * 16 + ["on3"] * 16
    for k in range(3):
        assert sorted(g.point for g in grid[16 * k:16 * (k + 1)]) == sorted(grid_points(screen))
    assert grid[15].point != grid[16].point and grid[31].point != grid[32].point
    val = [seg for seg in s.segments if seg.phase is Phase.VALIDATION]
    assert [v.label for v in val] == ["val"] * 3 + ["val2"] * 3 + ["val3"] * 3     # spread over all passes
    val_idx = [i for i, p in enumerate(phases) if p is Phase.VALIDATION]
    assert val_idx[-1] < phases.index(Phase.PURSUIT) and val_idx[0] > 4 and np.diff(val_idx).min() > 1
    last_dot = max(i for i, p in enumerate(phases) if p in (Phase.GRID, Phase.VALIDATION))
    tail = [p for i, p in enumerate(phases) if i > last_dot and p != phases[i - 1]]
    assert tail == [Phase.PURSUIT, Phase.HEAD, Phase.LOOK_AWAY, Phase.GESTURE, Phase.POSTURE]
    for a, b in zip(s.segments, s.segments[1:]):
        assert b.start == pytest.approx(a.start + a.duration)
    assert s.total_duration == pytest.approx(162.0)
    post = [seg for seg in s.segments if seg.phase is Phase.POSTURE]
    assert [seg.label for seg in post] == ["posture_back"] * 5 + ["posture_in"] * 5
    assert all(seg.prompt for seg in post)
    assert CalibrationSchedule(screen, posture=False).total_duration == pytest.approx(147.0)
    assert CalibrationSchedule(screen, gestures=False).total_duration == pytest.approx(140.7)
    assert CalibrationSchedule(screen, grid_passes=1, warmup=False, head_s=3.0,
                               gestures=False).total_duration == pytest.approx(85.5)


def test_tc_cal_05_look_away_prompts_present(screen):
    """TC-CAL-05: left/right/up/down/eyes-closed prompts always; 'other monitor' only if one exists."""
    labels = {seg.label for seg in CalibrationSchedule(screen).segments if seg.phase is Phase.LOOK_AWAY}
    assert labels == {"off_left", "off_right", "off_up", "off_down", "eyes_closed"}
    with_monitor = CalibrationSchedule(screen, other_monitor_direction=(1.0, 0.0))
    labels2 = {seg.label for seg in with_monitor.segments if seg.phase is Phase.LOOK_AWAY}
    assert "off_monitor" in labels2
    assert with_monitor.total_duration == pytest.approx(164.5)
    assert all(text for _, text, _ in LOOK_AWAY_PROMPTS)


def test_tc_cal_06_shuffle_is_deterministic_with_seed(screen):
    """TC-CAL-06: same seed -> same order; each pass is a shuffle of grid_points()."""
    a = [seg.point for seg in CalibrationSchedule(screen, shuffle_seed=7).segments if seg.phase is Phase.GRID]
    b = [seg.point for seg in CalibrationSchedule(screen, shuffle_seed=7).segments if seg.phase is Phase.GRID]
    assert a == b
    assert sorted(a) == sorted(grid_points(screen) * 3)


def test_tc_cal_07_segment_and_target_lookup(screen):
    """TC-CAL-07: segment_at / target_at at boundaries, inside pursuit, look-away and after the end."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    first = s.segments[0]
    assert s.segment_at(0.0) is first
    assert s.target_at(0.0) == first.point
    assert s.segment_at(first.duration) is s.segments[1]          # boundary belongs to next
    pursuit = next(seg for seg in s.segments if seg.phase is Phase.PURSUIT)
    assert s.target_at(pursuit.start + 4.0) == pytest.approx(lissajous(4.0, screen, s.pursuit_s))
    look = next(seg for seg in s.segments if seg.phase is Phase.LOOK_AWAY)
    assert s.target_at(look.start + 1.0) is None
    assert s.segment_at(s.total_duration + 0.01) is None


# ----------------------------------------------------------------------------- sample collector
def test_tc_cal_08_settle_window_samples_dropped(screen, subject):
    """TC-CAL-08: samples in the first 0.5 s of a dot are discarded; later ones are kept."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    dot = next(x for x in s.segments if x.phase is Phase.GRID)     # (the first 4 are warm-up)
    c.add(dot.start + 0.2, subject.result(*dot.point))
    for k in range(12):
        c.add(dot.start + 0.6 + 0.05 * k, subject.result(*dot.point))
    data = c.build()
    assert len(data.X_on) == 12
    np.testing.assert_allclose(data.Y_on, np.tile(dot.point, (12, 1)))


def test_tc_cal_09_pursuit_labels_compensate_eye_lag(screen, subject):
    """TC-CAL-09: a pursuit sample at time t is labelled with the dot position at t − 0.1 s."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s, pursuit_lag_s=0.1)
    p = next(seg for seg in s.segments if seg.phase is Phase.PURSUIT)
    for k in range(12):
        c.add(p.start + 5.0 + 0.033 * k, subject.result(500, 500))
    data = c.build()
    assert tuple(data.Y_on[0]) == pytest.approx(lissajous(5.0 - 0.1, screen, s.pursuit_s))


def test_tc_cal_10_no_face_and_blinks_dropped(screen, subject):
    """TC-CAL-10: no-face frames and blink frames inside a dot don't become training samples."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    dot = next(x for x in s.segments if x.phase is Phase.GRID)     # (the first 4 are warm-up)
    t = dot.start + 0.6
    for k in range(20):
        r = subject.result(*dot.point)
        if k in (3, 4):
            r = subject.no_face()
        if k in (10, 11, 12):
            r = subject.closed()
        c.add(t + 0.025 * k, r)
    assert len(c.build().X_on) == 15


def test_tc_cal_11_outlier_samples_removed_per_dot(screen, subject):
    """TC-CAL-11: a glance away during a dot (features far from the dot's cluster) is removed."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    dot = next(x for x in s.segments if x.phase is Phase.GRID)     # (the first 4 are warm-up)
    for k in range(20):
        r = subject.result(*dot.point) if k != 7 else subject.look_away("off_left")
        c.add(dot.start + 0.6 + 0.025 * k, r)
    assert len(c.build().X_on) == 19


def test_tc_cal_12_look_away_and_closed_routed_correctly(screen, subject):
    """TC-CAL-12: look-away samples go to X_off with labels; eyes-closed EARs go to ear_closed."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    for seg in (x for x in s.segments if x.phase is Phase.LOOK_AWAY):
        for k in range(10):
            t = seg.start + seg.settle + 0.1 + 0.15 * k
            r = subject.closed() if seg.label == "eyes_closed" else subject.look_away(seg.label)
            c.add(t, r)
    data = c.build()
    assert set(data.off_labels) == {"off_left", "off_right", "off_up", "off_down"}
    assert len(data.X_off) == len(data.off_labels) == 40
    assert len(data.ear_closed) == 10
    assert np.allclose(data.ear_closed, EAR_CLOSED)


# ----------------------------------------------------------------------------- full simulated session
@pytest.fixture
def session(screen, subject):
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    simulate_calibration(s, subject, c)
    return s, c.build()


def test_tc_cal_13_simulated_session_yields_enough_data(session):
    """TC-CAL-13: a full 77 s session at 30 fps gives ≥ 800 ON, ≥ 200 OFF, ≥ 100 validation samples."""
    _, data = session
    assert len(data.X_on) >= 800
    assert len(data.X_off) >= 200
    assert len(data.X_val) >= 100
    assert data.X_on.shape[1] == data.X_off.shape[1] == data.X_val.shape[1] == 19
    assert len(data.ear_open) > 0 and len(data.ear_closed) > 0


def test_tc_cal_14_train_profile_end_to_end(session, screen):
    """TC-CAL-14: training produces a usable profile: validation error < 60 px, sane blink threshold."""
    _, data = session
    prof = train_profile(data, backend="fake", camera_name="Synthetic Cam", screen=screen,
                         feature_names=[f"f{i}" for i in range(19)], px_per_deg=58.3)
    assert prof.regressor.is_fitted and prof.classifier is not None
    assert prof.validation_error_px is not None and prof.validation_error_px < 60
    assert prof.validation_error_deg == pytest.approx(prof.validation_error_px / 58.3, rel=0.05)
    assert EAR_CLOSED < prof.ear_threshold < EAR_OPEN
    assert 0.12 <= prof.ear_threshold <= 0.25
    assert set(prof.off_direction_centroids) >= {"off_left", "off_right", "off_up", "off_down"}
    assert prof.created_at


def test_tc_cal_15_train_fails_cleanly_without_data(screen):
    """TC-CAL-15: e.g. camera covered the whole time -> ValueError with a helpful message."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    data = SampleCollector(s).build()
    with pytest.raises(ValueError, match="(?i)not enough"):
        train_profile(data, backend="fake", camera_name="x", screen=screen, feature_names=[])


# ----------------------------------------------------------------------------- v2: head-move phase etc.
def test_tc_cal_16_head_phase_uses_training_points(screen):
    """TC-CAL-16: 4 guided head-move dots (6 s each: sit up taller / slump down, nod, closer / back, circle) at
    training-grid points, each with its own prompt."""
    from eyetracker.calibration.telemetry import HEAD_MOVES
    s = CalibrationSchedule(screen, shuffle_seed=0)
    head = [seg for seg in s.segments if seg.phase is Phase.HEAD]
    assert [seg.label for seg in head] == ["head_slide", "head_nod", "head_distance", "head_circle"]
    assert "TALLER" in head[0].prompt and "slump DOWN" in head[0].prompt
    assert all(seg.duration == 6.0 and seg.prompt == HEAD_MOVES[seg.label][0] for seg in head)
    grid = grid_points(screen)
    assert all(_min_dist(seg.point, grid) < 1 for seg in head)
    assert all(_min_dist(v, [seg.point for seg in head]) >= 100 for v in validation_points(screen))


def test_tc_cal_17_groups_phases_and_posture(screen):
    """TC-CAL-17: build() labels every ON row with a CV group and phase; training stores a posture reference."""
    from helpers.synthetic import SyntheticSubject
    subj = SyntheticSubject(n_context=5, seed=7)
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    simulate_calibration(s, subj, c)
    data = c.build()
    assert len(data.groups_on) == len(data.phase_on) == len(data.X_on)
    assert set(data.phase_on) == {"grid", "pursuit", "head"}
    assert len(np.unique(data.groups_on)) >= 16 + 14 + 4
    prof = train_profile(data, "fake", "Synthetic Cam", screen, subj.feature_names, px_per_deg=58.3)
    assert set(prof.posture_ref) == {"head_yaw", "head_pitch", "face_cx", "face_cy", "face_scale"}
    assert prof.posture_ref["face_scale"] == pytest.approx(0.25, abs=0.01)
    assert prof.regressor.bounds_ is not None


def test_tc_cal_18_calibration_data_saved(screen, subject, tmp_path):
    """TC-CAL-18: the numeric calibration samples are saved (no images) for offline diagnosis."""
    from eyetracker.calibration.routine import save_calibration_data
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    simulate_calibration(s, subject, c)
    data = c.build()
    path = save_calibration_data(data, tmp_path / "cal.npz", [f"f{i}" for i in range(19)])
    z = np.load(path)
    assert z["X_on"].shape == data.X_on.shape and len(z["groups_on"]) == len(data.X_on)
    assert list(z["feature_names"])[:2] == ["f0", "f1"]
    assert set(z.files) >= {"X_on", "Y_on", "X_off", "off_labels", "X_val", "Y_val", "phase_on"}


# ----------------------------------------------------------------------------- click step (v2.1)
def test_tc_cal_19_click_targets(screen):
    """TC-CAL-19: 9 click targets spread over a 3×3 layout, on screen, shuffled deterministically by seed."""
    from eyetracker.calibration.routine import click_targets
    a, b = click_targets(screen, seed=1), click_targets(screen, seed=1)
    assert a == b and len(a) == 9 and all(screen.contains(*p) for p in a)
    rows = {int((y - screen.y) / screen.height * 3) for _, y in a}
    cols = {int((x - screen.x) / screen.width * 3) for x, _ in a}
    assert rows == cols == {0, 1, 2}


def test_tc_cal_20_click_step_corrects_offset_but_never_trains(screen, subject):
    """TC-CAL-20: the click step's samples are NOT training data, but they initialise the corrector and
    the leave-one-out score shows the gain on an end-of-calibration offset."""
    from eyetracker.calibration.routine import click_targets
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    simulate_calibration(s, subject, c)
    data = c.build()
    n_on = len(data.X_on)
    offset = np.array([0.0, 150.0])           # the user's eyes "land" 150 px lower than the regressor thinks
    tg = click_targets(screen, seed=3)
    data.X_click = np.vstack([subject.features(x - offset[0], y - offset[1]) for x, y in tg])
    data.Y_click = np.array(tg, float)
    prof = train_profile(data, "fake", "Synthetic Cam", screen, [f"f{i}" for i in range(19)], px_per_deg=58.3)
    assert len(data.X_on) == n_on
    assert prof.corrector is not None
    assert prof.corrector.base_offset == pytest.approx(offset, abs=25)
    assert prof.click_error_px > 120 and prof.click_error_corrected_px < 0.5 * prof.click_error_px


# ----------------------------------------------------------------------------- fixation noise -> smoothing (v2.2)
def test_tc_cal_21_train_profile_measures_fixation_noise(session, screen):
    """TC-CAL-21: training stores the per-axis fixation noise (px) of the regressor output on the grid dots
    -- each dot's SD around its own mean, first samples after the settle skipped, pooled over dots."""
    from eyetracker.calibration.routine import NOISE_SKIP, fixation_noise_px
    _, data = session
    prof = train_profile(data, "fake", "Synthetic Cam", screen, [f"f{i}" for i in range(19)], px_per_deg=58.3)
    assert prof.noise_px is not None and len(prof.noise_px) == 2
    assert all(0 < v < 200 for v in prof.noise_px)
    grid = data.phase_on == "grid"
    pred = prof.regressor.predict(data.X_on[grid])
    groups = data.groups_on[grid]
    sds = np.array([pred[groups == g][NOISE_SKIP:].std(axis=0, ddof=1) for g in np.unique(groups)])
    np.testing.assert_allclose(prof.noise_px, np.sqrt((sds ** 2).mean(axis=0)), rtol=1e-6)
    assert fixation_noise_px(pred, groups) == pytest.approx(prof.noise_px)


def test_tc_cal_22_fixation_noise_is_robust():
    """TC-CAL-22: fixation_noise_px recovers the true per-axis SD from short noisy dots, ignores a dot
    where the user looked away (SD > 3x median), skips the first samples of each dot, and returns None
    without enough dots."""
    from eyetracker.calibration.routine import fixation_noise_px
    rng = np.random.default_rng(0)
    preds, groups = [], []
    for g in range(16):
        rows = np.array([300.0 + 50 * g, 400.0]) + rng.normal(0, [40.0, 25.0], (12, 2))
        rows[:3] += 400.0                                   # still landing: must be skipped
        preds.append(rows)
        groups += [g] * 12
    preds.append(np.array([800.0, 400.0]) + rng.normal(0, 400.0, (12, 2)))   # a glance away
    groups += [99] * 12
    sx, sy = fixation_noise_px(np.vstack(preds), np.array(groups))
    assert sx == pytest.approx(40.0, rel=0.15) and sy == pytest.approx(25.0, rel=0.15)
    assert fixation_noise_px(np.vstack(preds[:2]), np.array(groups[:24])) is None
    assert fixation_noise_px(np.zeros((5, 2)), np.zeros(4)) is None


def test_tc_cal_23_no_grid_phase_info_means_no_noise(session, screen):
    """TC-CAL-23: calibration data without phase labels (older saved data) trains fine with noise_px None,
    and the app then falls back to the default noise model."""
    _, data = session
    data.phase_on = np.empty(0, str)
    prof = train_profile(data, "fake", "Synthetic Cam", screen, [f"f{i}" for i in range(19)], px_per_deg=58.3)
    assert prof.noise_px is None


def test_tc_cal_24_model_choice_geometric_default_and_fallback():
    """TC-CAL-24: with L2CS-style features the profile model is geometric+res by default (model_kind,
    validation scores of every kind, backend preprocessing recorded); 'ridge' can be chosen; a backend
    without the gaze angles (MediaPipe) falls back to Ridge."""
    from eyetracker.calibration.routine import CalibrationData
    from eyetracker.model.geometric import GeometricGazeModel
    from eyetracker.model.regressor import GazeRegressor
    from helpers.synthetic_rays import NAMES, SCREEN, SCREEN_MM, features
    rng = np.random.default_rng(4)
    grid = [(x, y) for y in np.linspace(80, 780, 4) for x in np.linspace(120, 1410, 4)]
    T = np.repeat(np.array(grid), 15, axis=0)
    face = np.column_stack([0.5 + rng.normal(0, 0.01, len(T)), 0.45 + rng.normal(0, 0.01, len(T)),
                            0.32 + rng.normal(0, 0.003, len(T))])
    X = features(T, face)
    X[:, :2] += rng.normal(0, 0.2 / 45, (len(X), 2))
    val = np.repeat(np.array([[768.0, 172.0], [1229.0, 432.0], [768.0, 691.0], [307.0, 432.0], [768.0, 432.0]]),
                    15, axis=0)
    Xv = features(val, [(0.5, 0.45, 0.32)] * len(val))
    data = CalibrationData(X_on=X, Y_on=T, X_off=np.empty((0, 9)), off_labels=[], X_val=Xv, Y_val=val,
                           ear_open=np.full(10, 0.3), ear_closed=np.full(10, 0.08),
                           groups_on=np.repeat(np.arange(16), 15), phase_on=np.full(len(T), "grid"))
    prof = train_profile(data, "l2cs", "Cam", SCREEN, NAMES, px_per_deg=46.8, screen_width_mm=SCREEN_MM,
                         frame=(1280, 720))
    assert isinstance(prof.regressor, GeometricGazeModel) and prof.regressor.residual
    assert prof.model_kind == "geometric+res"
    assert set(prof.model_scores) == {"geometric+res", "geometric", "ridge"}
    assert prof.validation_error_deg < 1.0
    from eyetracker.backends.l2cs_backend import PREPROCESS
    assert prof.preprocess == PREPROCESS
    ridge = train_profile(data, "l2cs", "Cam", SCREEN, NAMES, px_per_deg=46.8, model="ridge")
    assert isinstance(ridge.regressor, GazeRegressor) and ridge.model_kind == "ridge"
    mp = train_profile(data, "mediapipe", "Cam", SCREEN, [f"f{i}" for i in range(9)], px_per_deg=46.8)
    assert mp.model_kind == "ridge" and mp.preprocess == ""


# ----------------------------------------------------------------------------- better-calibrated scores
def test_tc_cal_25_posture_check_collected_separately(session):
    """TC-CAL-25: the two posture blocks (5 dots each) land in X_post with their block labels, never in
    the training rows; validation frames are counted for the data-loss figure."""
    _, data = session
    assert len(data.X_post) >= 100 and len(data.X_post) == len(data.Y_post) == len(data.groups_post)
    assert set(data.post_labels) == {"posture_back", "posture_in"}
    assert len(np.unique(data.groups_post)) == 10
    assert set(data.phase_on) == {"grid", "pursuit", "head"}
    assert data.val_frames >= data.val_face_frames > 0


def test_tc_cal_26_score_maths():
    """TC-CAL-26: per-dot error = distance of the mean prediction; precision = RMS sample-to-sample
    within each dot (pooled); validation_error averages per dot."""
    from eyetracker.calibration.routine import per_dot_errors, precision_s2s_px
    Y = np.array([[0, 0]] * 4 + [[100, 0]] * 4, float)
    P = Y + np.array([[3, 4], [3, 4], [3, 4], [3, 4], [0, 0], [2, 0], [0, 0], [2, 0]], float)
    assert per_dot_errors(P, Y) == pytest.approx([5.0, 1.0])
    assert per_dot_errors(P, Y, groups=np.array([7] * 4 + [8] * 4)) == pytest.approx([5.0, 1.0])
    assert precision_s2s_px(P, Y) == pytest.approx(math.sqrt((0 * 3 + 4 * 3) / 6))
    assert precision_s2s_px(P[:1], Y[:1]) is None


def _ray_calibration(scramble_posture=False, seed=5, scramble_blocks=()):
    """CalibrationData from exact gaze rays. The true camera/screen geometry (face height, screen offsets,
    lid tilt) is far from the model's priors; from one posture that is barely identifiable (the fit puts
    it into offsets), so the main-posture model is off once the user sits back / leans in. 9 validation
    dots, two posture blocks of 5 dots."""
    from eyetracker.calibration.routine import CalibrationData
    from helpers.synthetic_rays import TRUE, features
    p = dict(TRUE, S=235.0, o_y=28.0, theta=-14.0, o_x=-20.0)
    rng = np.random.default_rng(seed)
    grid = [(x, y) for y in np.linspace(80, 780, 4) for x in np.linspace(120, 1410, 4)]
    T = np.repeat(np.array(grid), 15, axis=0)
    main = (0.5, 0.45, 0.32)
    X = features(T, [main] * len(T), p)
    X[:, :2] += rng.normal(0, 0.2 / 45, (len(X), 2))
    vt = [(x, y) for y in (130.0, 432.0, 734.0) for x in (230.0, 768.0, 1306.0)]
    V = np.repeat(np.array(vt), 15, axis=0)
    Xv = features(V, [main] * len(V), p)
    Xv[:, :2] += rng.normal(0, 0.2 / 45, (len(Xv), 2))
    pt = [(230.0, 130.0), (1306.0, 130.0), (768.0, 432.0), (230.0, 734.0), (1306.0, 734.0)]
    Xp, Yp, Gp, Lp = [], [], [], []
    for b, (label, face) in enumerate((("posture_back", (0.42, 0.36, 0.25)), ("posture_in", (0.58, 0.56, 0.40)))):
        P = np.repeat(np.array(pt), 15, axis=0)
        F = features(P, [face] * len(P), p)
        F[:, :2] += rng.normal(0, 0.2 / 45, (len(F), 2))
        if scramble_posture or label in scramble_blocks:
            P = P[rng.permutation(len(P))]
        Xp.append(F)
        Yp.append(P)
        Lp += [label] * len(P)
        Gp += list(np.repeat(np.arange(5) + 10 * b, 15))
    return CalibrationData(X_on=X, Y_on=T, X_off=np.empty((0, 9)), off_labels=[], X_val=Xv, Y_val=V,
                           ear_open=np.full(10, 0.3), ear_closed=np.full(10, 0.08),
                           groups_on=np.repeat(np.arange(16), 15), phase_on=np.full(len(T), "grid"),
                           X_post=np.vstack(Xp), Y_post=np.vstack(Yp), groups_post=np.array(Gp),
                           post_labels=np.array(Lp), val_frames=150, val_face_frames=135)


def test_tc_cal_27_posture_check_scored_then_trained():
    """TC-CAL-27: the posture check is scored with the model that never saw it (per block too), then
    joins the training because main accuracy holds; the final model is right in the moved postures.
    Also reported: 9 validation dots, a 16-dot cross-check, jitter, 10 % lost frames."""
    from helpers.synthetic_rays import NAMES, SCREEN, SCREEN_MM
    data = _ray_calibration()
    p = train_profile(data, "l2cs", "Cam", SCREEN, NAMES, px_per_deg=46.8, screen_width_mm=SCREEN_MM,
                      frame=(1280, 720))
    assert p.validation_dots == 9 and p.validation_error_deg < 1.0
    assert p.cv_error_deg is not None and p.cv_error_deg < 1.5
    assert p.precision_deg is not None and p.precision_deg < 1.0
    assert p.data_loss_pct == pytest.approx(10.0)
    assert p.posture_error_deg > 1.0 and set(p.posture_errors) == {"posture_back", "posture_in"}
    assert p.posture_trained
    moved = np.mean([np.linalg.norm(p.regressor.predict(data.X_post[data.groups_post == g]).mean(axis=0)
                                    - data.Y_post[data.groups_post == g][0]) for g in np.unique(data.groups_post)])
    assert moved / 46.8 < 0.4 * p.posture_error_deg


def test_tc_cal_28_harmful_posture_data_is_not_trained_on():
    """TC-CAL-28: posture dots with nonsense labels (user didn't look at them) would wreck the main
    accuracy, so they're scored but not added to the training."""
    from helpers.synthetic_rays import NAMES, SCREEN, SCREEN_MM
    data = _ray_calibration(scramble_posture=True)
    p = train_profile(data, "l2cs", "Cam", SCREEN, NAMES, px_per_deg=46.8, screen_width_mm=SCREEN_MM,
                      frame=(1280, 720))
    assert not p.posture_trained and p.posture_blocks == [] and p.posture_error_deg is not None
    assert p.validation_error_deg < 1.0


def test_tc_cal_30_posture_check_keeps_the_good_block_only():
    """TC-CAL-30: when adding both posture blocks would hurt the main accuracy but one block on its own
    doesn't, that block is kept."""
    from helpers.synthetic_rays import NAMES, SCREEN, SCREEN_MM
    data = _ray_calibration(scramble_blocks=("posture_in",))
    p = train_profile(data, "l2cs", "Cam", SCREEN, NAMES, px_per_deg=46.8, screen_width_mm=SCREEN_MM,
                      frame=(1280, 720))
    assert p.posture_trained and p.posture_blocks == ["posture_back"]
    assert p.validation_error_deg < 1.0


def test_tc_cal_29_result_screen_text():
    """TC-CAL-29: the result screen lists the cross-check, jitter, lost frames and the posture check
    (per block, and whether it was trained on); missing figures are left out."""
    from types import SimpleNamespace as NS
    from eyetracker.calibration.window import result_details
    p = NS(cv_error_deg=1.3, precision_deg=0.6, data_loss_pct=4.0, posture_error_deg=3.2,
           posture_errors={"posture_back": 2.9, "posture_in": 3.5}, posture_trained=True)
    text = result_details(p)
    assert "cross-check 1.3°" in text and "jitter 0.6°" in text and "lost frames 4%" in text
    assert "After you moved: 3.2° (sitting back 2.9°, leaning in 3.5°)" in text and "covers both" in text
    p.posture_trained = False
    assert "not used for training" in result_details(p)
    p.posture_trained, p.posture_blocks = True, ["posture_back"]
    assert "sitting back added to the calibration; leaning in left out" in result_details(p)
    assert result_details(NS()) == ""


def test_tc_cal_31_tips_to_improve_the_score():
    """TC-CAL-31: the result screen's tips come from what the calibration measured: hard light, a dark room
    (gain), lost frames, drift during the session vs a generally poor fit, jitter, posture; at most 3, most
    important first; a good calibration gets none."""
    from types import SimpleNamespace as NS
    from eyetracker.calibration.window import calibration_tips
    good = NS(validation_error_deg=1.4, cv_error_deg=1.8, light_hard_pct=0.0, exposure_ref=-6.0, data_loss_pct=0.0,
              precision_deg=0.7, posture_error_deg=3.0)
    assert calibration_tips(good) == []
    sunny = NS(**{**vars(good), "light_hard_pct": 97.0, "validation_error_deg": 3.6, "cv_error_deg": 5.1})
    tips = calibration_tips(sunny)
    assert tips[0].startswith("Get the sun off your face") and "97%" in tips[0]
    assert any("keep your head still" in t for t in tips)
    drift = NS(**{**vars(good), "validation_error_deg": 3.0, "cv_error_deg": 1.5})
    assert any("same position" in t for t in calibration_tips(drift))
    dark = NS(**{**vars(good), "exposure_ref": -1.0})
    assert any("Add light in front of you" in t for t in calibration_tips(dark))
    many = NS(validation_error_deg=4.0, cv_error_deg=4.2, light_hard_pct=50.0, exposure_ref=0.0, data_loss_pct=20.0,
              precision_deg=1.5, posture_error_deg=9.0)
    assert len(calibration_tips(many)) == 3
    assert calibration_tips(NS()) == []


def test_tc_cal_32_warmup_is_never_used(screen, subject):
    """TC-CAL-32: samples from the 4 warm-up dots don't reach the training, validation or look-away data."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    for dot in s.segments[:4]:
        assert dot.phase is Phase.WARMUP
        for k in range(10):
            c.add(dot.start + 0.6 + 0.05 * k, subject.result(*dot.point))
    g = next(x for x in s.segments if x.phase is Phase.GRID)
    for k in range(10):
        c.add(g.start + 0.6 + 0.05 * k, subject.result(*g.point))
    data = c.build()
    assert len(data.X_on) == 10 and len(data.X_val) == 0 and len(data.X_off) == 0


def test_tc_cal_33_cross_check_groups_both_visits_of_a_point():
    """TC-CAL-33: with two passes, the cross-check holds out a grid *location* (both visits together), so
    a point is never predicted by a model that saw its other visit."""
    from eyetracker.calibration.routine import location_groups
    Y = np.array([[10, 10], [10, 10], [50, 50], [10, 10], [50, 50], [99, 1]], float)
    groups = np.array([1, 1, 2, 7, 8, 1000])
    grid = np.array([True, True, True, True, True, False])
    g = location_groups(groups, Y, grid)
    assert g[0] == g[1] == g[3] and g[2] == g[4] and g[0] != g[2] and g[5] == 1000
