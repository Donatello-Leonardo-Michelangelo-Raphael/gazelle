"""TC-E2E-*: the whole learning loop without a camera.

    simulated person does the full calibration  ->  SampleCollector  ->  train_profile
    ->  save/load profile  ->  GazeEngine tracks NEW gaze points and look-aways

This is the closest automated proxy for "does the eye tracker work?".
"""
import numpy as np
import pytest

pytest.importorskip("eyetracker.calibration.routine", reason="calibration routine not implemented yet")
pytest.importorskip("eyetracker.pipeline", reason="pipeline not implemented yet")
from eyetracker.calibration.routine import CalibrationSchedule, SampleCollector, train_profile  # noqa: E402
from eyetracker.model.filters import make_filter  # noqa: E402
from eyetracker.model.onscreen import GazeState  # noqa: E402
from eyetracker.model.profile import load_profile, save_profile  # noqa: E402
from eyetracker.pipeline import GazeEngine  # noqa: E402

from helpers.fake_backend import FakeBackend  # noqa: E402
from helpers.synthetic import LOOK_AWAY_TARGETS, SyntheticSubject, simulate_calibration  # noqa: E402

DT = 1 / 30


@pytest.fixture(scope="module")
def calibrated():
    """Run one simulated calibration for the whole module (it's the slow part)."""
    from eyetracker.geometry import ScreenRect
    screen = ScreenRect(0, 0, 1920, 1080)
    person = SyntheticSubject(seed=42)
    schedule = CalibrationSchedule(screen, shuffle_seed=1)
    collector = SampleCollector(schedule)
    simulate_calibration(schedule, person, collector)
    profile = train_profile(collector.build(), backend="fake", camera_name="Synthetic Cam",
                            screen=screen, feature_names=[f"f{i}" for i in range(19)], px_per_deg=58.3)
    return screen, person, profile


def track(profile, screen, script, frame=None):
    eng = GazeEngine(FakeBackend(script), profile, screen, point_filter=make_filter("one_euro"))
    return [eng.process(frame, i * DT) for i in range(len(script))]


def test_tc_e2e_01_accuracy_on_unseen_points(calibrated):
    """TC-E2E-01: 30 random never-seen fixations (20 frames each): mean error < 60 px, worst < 150 px."""
    screen, person, profile = calibrated
    rng = np.random.default_rng(7)
    errors = []
    for x, y in zip(rng.uniform(100, 1820, 30), rng.uniform(100, 980, 30)):
        out = track(profile, screen, [person.result(x, y) for _ in range(20)])
        pts = np.array([(s.x, s.y) for s in out[8:] if s.state is GazeState.ON_SCREEN])
        assert len(pts) >= 10, f"lost tracking at ({x:.0f}, {y:.0f})"
        errors.append(np.hypot(*(pts.mean(axis=0) - (x, y))))
    assert np.mean(errors) < 60
    assert np.max(errors) < 150


def test_tc_e2e_02_look_aways_detected(calibrated):
    """TC-E2E-02: every look-away direction is reported OFF_SCREEN in ≥ 90% of settled frames."""
    screen, person, profile = calibrated
    for label in ("off_left", "off_right", "off_up", "off_down"):
        out = track(profile, screen, [person.result(960, 540)] * 5 + [person.look_away(label)] * 30)
        settled = out[5 + 3:]
        frac = np.mean([s.state is GazeState.OFF_SCREEN for s in settled])
        assert frac >= 0.9, f"{label}: only {frac:.0%} detected as off-screen"


def test_tc_e2e_03_no_false_off_screen_at_edges(calibrated):
    """TC-E2E-03: fixating near the screen edges must stay ON (≤ 10% false OFF)."""
    screen, person, profile = calibrated
    edges = [(60, 540), (1860, 540), (960, 60), (960, 1020), (80, 80), (1840, 1000)]
    for x, y in edges:
        out = track(profile, screen, [person.result(x, y) for _ in range(30)])
        frac_on = np.mean([s.state is GazeState.ON_SCREEN for s in out[3:]])
        assert frac_on >= 0.9, f"edge point ({x}, {y}) only {frac_on:.0%} on-screen"


def test_tc_e2e_04_eyes_closed_hidden(calibrated):
    """TC-E2E-04: closing the eyes for 1 s hides the circle (EYES_CLOSED) using the learned threshold."""
    screen, person, profile = calibrated
    out = track(profile, screen, [person.result(960, 540)] * 5 + [person.closed()] * 30)
    assert all(s.state is GazeState.EYES_CLOSED for s in out[5 + 11:])


def test_tc_e2e_05_profile_survives_save_and_load(calibrated):
    """TC-E2E-05: the saved profile tracks exactly like the in-memory one (restart the app safely)."""
    screen, person, profile = calibrated
    save_profile(profile)
    loaded = load_profile("Synthetic Cam", "fake")
    script = [person.result(700, 300, noisy=False)] * 10
    a = track(profile, screen, script)[-1]
    b = track(loaded, screen, script)[-1]
    assert (a.x, a.y) == pytest.approx((b.x, b.y))


def test_tc_e2e_06_validation_error_reported(calibrated):
    """TC-E2E-06: calibration's own validation step reports a realistic, small error."""
    _, _, profile = calibrated
    assert 0 < profile.validation_error_px < 60
    assert profile.validation_error_deg < 1.1


def test_tc_e2e_07_all_synthetic_look_away_labels_known(calibrated):
    """TC-E2E-07: the profile stores a direction centroid for every trained look-away label."""
    _, _, profile = calibrated
    trained = set(profile.off_direction_centroids)
    assert trained >= set(LOOK_AWAY_TARGETS) - {"off_monitor"}


def test_tc_e2e_08_tracking_survives_sitting_differently():
    """TC-E2E-08: the reported failure end-to-end. Calibrate (incl. the head-move phase), then sit
    closer with the head tilted: still ON with mean error < 150 px, and the drift hint is raised."""
    from eyetracker.geometry import ScreenRect
    from helpers.synthetic import POSTURE_SHIFT
    screen = ScreenRect(0, 0, 1920, 1080)
    person = SyntheticSubject(n_context=5, seed=11, noise=0.02)
    schedule = CalibrationSchedule(screen, shuffle_seed=2)
    collector = SampleCollector(schedule)
    simulate_calibration(schedule, person, collector)
    profile = train_profile(collector.build(), backend="fake", camera_name="Synthetic Cam", screen=screen,
                            feature_names=person.feature_names, px_per_deg=58.3)
    rng = np.random.default_rng(3)
    on, errors, drift = [], [], []
    for x, y in zip(rng.uniform(150, 1770, 12), rng.uniform(150, 930, 12)):
        script = [person.result(x, y, context=person.context(POSTURE_SHIFT)) for _ in range(40)]
        out = track(profile, screen, script)[10:]
        on += [s.state is GazeState.ON_SCREEN for s in out]
        drift += [s.drift for s in out[20:]]
        pts = np.array([(s.x, s.y) for s in out if s.x is not None])
        if len(pts):
            errors.append(np.hypot(*(pts.mean(axis=0) - (x, y))))
    assert np.mean(on) >= 0.9, f"only {np.mean(on):.0%} on-screen after sitting differently"
    assert np.mean(errors) < 150
    assert np.mean(drift) > 0.9
