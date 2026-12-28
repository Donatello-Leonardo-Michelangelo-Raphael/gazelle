"""TC-PIP-*: a scripted gaze path through the REAL GazeEngine (regressor + gate + filters).

Scenario timeline used by the main test (30 fps):

    frames   0-19   look at (600, 400)                -> ON_SCREEN, circle near (600, 400)
    frames  20-27   look at the left wall             -> OFF_SCREEN, direction ← (after ≤ 3 frames)
    frames  28-37   look at (1400, 700)               -> ON_SCREEN, circle near (1400, 700)
    frames  38-56   eyes close (≈ 630 ms in total):
                      38-41  first 130 ms = blink window -> still ON_SCREEN, circle frozen
                      ≥ 300 ms closed                    -> EYES_CLOSED
    frames  57-61   no face                           -> NO_FACE
    frames  62-75   back at (960, 540)                -> ON_SCREEN again
"""
import numpy as np
import pytest

pytest.importorskip("eyetracker.pipeline", reason="pipeline not implemented yet")
from eyetracker.model.filters import make_filter  # noqa: E402
from eyetracker.model.onscreen import GazeState  # noqa: E402
from eyetracker.pipeline import GazeEngine, GazeSample  # noqa: E402

from helpers.fake_backend import FakeBackend  # noqa: E402

DT = 1 / 30


def replay(engine, n, frame):
    return [engine.process(frame, i * DT) for i in range(n)]


@pytest.fixture
def scenario(subject):
    script = (
        [subject.result(600, 400) for _ in range(20)]
        + [subject.look_away("off_left") for _ in range(8)]
        + [subject.result(1400, 700) for _ in range(10)]
        + [subject.closed() for _ in range(19)]
        + [subject.no_face() for _ in range(5)]
        + [subject.result(960, 540) for _ in range(14)]
    )
    return script


@pytest.fixture
def samples(scenario, trained_profile, screen, frame):
    engine = GazeEngine(FakeBackend(scenario), trained_profile, screen, point_filter=make_filter("one_euro"))
    return replay(engine, len(scenario), frame)


def near(sample, x, y, tol):
    return sample.x is not None and np.hypot(sample.x - x, sample.y - y) < tol


def test_tc_pip_01_tracks_fixation(samples):
    """TC-PIP-01: fixating (600, 400) -> ON_SCREEN within 50 px once the filter has settled."""
    for s in samples[5:20]:
        assert s.state is GazeState.ON_SCREEN
        assert near(s, 600, 400, 50)


def test_tc_pip_02_look_away_gives_left_arrow(samples):
    """TC-PIP-02: looking at the left wall -> OFF_SCREEN with direction pointing left, no circle."""
    off = samples[23:28]
    assert all(s.state is GazeState.OFF_SCREEN for s in off)
    assert all(s.x is None and s.direction[0] < -0.7 for s in off)


def test_tc_pip_03_saccade_back_is_fast(samples):
    """TC-PIP-03: returning to the screen at a new spot: circle within 80 px after ≤ 6 frames (no slide-in)."""
    assert near(samples[28 + 6], 1400, 700, 80)


def test_tc_pip_04_blink_freezes_circle(samples):
    """TC-PIP-04: during a short blink the circle stays ON and doesn't move."""
    before = samples[37]
    for s in samples[38:42]:
        assert s.state is GazeState.ON_SCREEN
        assert (s.x, s.y) == pytest.approx((before.x, before.y), abs=1.0)


def test_tc_pip_05_long_closure_hides(samples):
    """TC-PIP-05: eyes closed 500 ms -> EYES_CLOSED by the end of the closure, no coordinates."""
    assert samples[56].state is GazeState.EYES_CLOSED
    assert samples[56].x is None and samples[56].direction is None


def test_tc_pip_06_no_face(samples):
    """TC-PIP-06: face lost -> NO_FACE immediately."""
    assert all(s.state is GazeState.NO_FACE for s in samples[57:62])


def test_tc_pip_07_recovers(samples):
    """TC-PIP-07: face back, looking at the centre -> ON_SCREEN near (960, 540)."""
    assert samples[-1].state is GazeState.ON_SCREEN
    assert near(samples[-1], 960, 540, 60)


def test_tc_pip_08_sample_contract(samples):
    """TC-PIP-08: every sample obeys the GazeSample contract."""
    for s in samples:
        assert isinstance(s, GazeSample)
        if s.state is GazeState.ON_SCREEN:
            assert s.x is not None and s.y is not None and s.direction is None
        elif s.state is GazeState.OFF_SCREEN:
            assert s.x is None and s.direction is not None
            assert np.hypot(*s.direction) == pytest.approx(1.0)
        else:
            assert s.x is None and s.direction is None
    ts = [s.t for s in samples]
    assert ts == sorted(ts)


def test_tc_pip_09_smoothing_reduces_jitter(subject, trained_profile, screen, frame):
    """TC-PIP-09: with smoothing, circle jitter on a fixation is < 60% of the raw prediction jitter."""
    script = [subject.result(960, 540) for _ in range(120)]
    eng = GazeEngine(FakeBackend(script), trained_profile, screen, point_filter=make_filter("one_euro"))
    out = replay(eng, 120, frame)[20:]
    smooth = np.array([(s.x, s.y) for s in out])
    raw = np.array([s.raw for s in out])
    assert smooth.std(axis=0).sum() < 0.6 * raw.std(axis=0).sum()


def test_tc_pip_10_features_only_mode_for_calibration(subject, screen, frame):
    """TC-PIP-10: profile=None (during calibration): features + eye openness are reported, no x/y."""
    script = [subject.result(500, 500), subject.closed(), subject.no_face()]
    eng = GazeEngine(FakeBackend(script), None, screen)
    a, b, c = replay(eng, 3, frame)
    assert a.features is not None and a.x is None and a.eye_openness == pytest.approx(0.30)
    assert b.eye_openness < 0.1
    assert c.state is GazeState.NO_FACE and c.features is None


def test_tc_pip_11_reset_clears_filter_and_gate(subject, trained_profile, screen, frame):
    """TC-PIP-11: after reset() (stop/start tracking) the first sample isn't smoothed toward old data."""
    script = [subject.result(200, 200) for _ in range(30)] + [subject.result(1700, 900)]
    eng = GazeEngine(FakeBackend(script), trained_profile, screen, point_filter=make_filter("one_euro"))
    replay(eng, 30, frame)
    eng.reset()
    s = eng.process(frame, 10.0)
    assert near(s, 1700, 900, 80)


def test_tc_pip_12_drift_flag(screen, frame):
    """TC-PIP-12: sitting much closer / tilting the head raises drift after ~1 s; it clears when you sit back."""
    from eyetracker.model.profile import GazeProfile
    from eyetracker.model.regressor import GazeRegressor
    from helpers.synthetic import POSTURE_SHIFT, SyntheticSubject
    s = SyntheticSubject(n_context=5, seed=3)
    X, Y = s.on_screen_dataset(400, seed=1)
    prof = GazeProfile("fake", "Synthetic Cam", screen, s.feature_names, GazeRegressor().fit(X, Y), None, 0.18,
                       posture_ref={"head_yaw": 0.0, "head_pitch": 0.0, "face_cx": 0.5, "face_cy": 0.5,
                                    "face_scale": 0.25})
    still = [s.result(900, 500) for _ in range(40)]
    moved = [s.result(900, 500, context=s.context(POSTURE_SHIFT)) for _ in range(60)]
    eng = GazeEngine(FakeBackend(still + moved + still * 2), prof, screen)
    out = replay(eng, 180, frame)
    assert not any(x.drift for x in out[:40])
    assert all(x.drift for x in out[40 + 30:100])          # flagged within ~1 s of moving
    assert not out[-1].drift                               # cleared after sitting back


def test_tc_pip_13_correction_applied_before_gate(subject, trained_profile, screen, frame):
    """TC-PIP-13: a click-learned correction moves the point and is applied before the on/off gate:
    gaze the regressor puts just past the bottom edge is corrected back on-screen and stays ON."""
    from eyetracker.model.corrector import GazeCorrector
    c = GazeCorrector(screen.width, screen.height, 58.3)
    c.set_base((0.0, -200.0))
    script = [subject.result(960, 1050) for _ in range(20)]
    eng = GazeEngine(FakeBackend(script), trained_profile, screen, corrector=c)
    out = replay(eng, 20, frame)
    assert all(s.state is GazeState.ON_SCREEN for s in out[5:])
    assert out[-1].y == pytest.approx(850, abs=60)
    assert out[-1].raw0[1] == pytest.approx(1050, abs=60)     # uncorrected point kept for learning


def test_tc_pip_10_natural_blink_doesnt_move_the_circle(subject, trained_profile, screen, frame):
    """TC-PIP-10: a natural blink as a webcam sees it (eye openness only dips to ~0.5 × normal, above the
    profile's absolute eyes-closed threshold; the gaze read is thrown far below the screen from one frame
    before the dip until frames after it): at most one frame leaks, then the circle is rolled back to where it
    was before the lids dropped and held, stays ON_SCREEN, and is back on the fixation right after."""
    from helpers.synthetic import EAR_OPEN
    blink = [(1.0, 0), (0.95, 260), (0.7, 600), (0.5, 900), (0.55, 900), (0.65, 700), (0.8, 500), (0.9, 300),
             (1.0, 200), (1.0, 120)]                           # (openness × normal, how far down the gaze reads px)
    script = [subject.result(700, 350) for _ in range(40)]
    script += [subject.result(700, min(350 + dy, 1400), ear=EAR_OPEN * r) for r, dy in blink]
    script += [subject.result(700, 350) for _ in range(20)]
    eng = GazeEngine(FakeBackend(script), trained_profile, screen, point_filter=make_filter("one_euro"))
    out = replay(eng, len(script), frame)
    assert eng.blink.blinks == 1
    # frame 41: the gaze read is already off but the lids haven't visibly dropped: one frame can leak;
    # the next frame (lids dropping) rolls the circle back to before the blink and holds it
    for s in out[42:40 + len(blink) + 3]:
        assert s.state is GazeState.ON_SCREEN
        assert near(s, 700, 350, 60), (s.x, s.y)
    assert all(s.state is GazeState.ON_SCREEN for s in out[40:42])
    assert any(s.blink for s in out) and not out[-1].blink
    assert near(out[-1], 700, 350, 50)


def test_tc_pip_11_looking_down_is_not_a_blink(subject, trained_profile, screen, frame):
    """TC-PIP-11: looking at the bottom of the screen lowers the lids a little (~0.93 × normal): no blink
    hold, the circle follows."""
    from helpers.synthetic import EAR_OPEN
    script = [subject.result(700, 300) for _ in range(40)] + [subject.result(700, 800, ear=EAR_OPEN * 0.9)
                                                              for _ in range(30)]
    eng = GazeEngine(FakeBackend(script), trained_profile, screen, point_filter=make_filter("one_euro"))
    out = replay(eng, len(script), frame)
    assert eng.blink.blinks == 0 and near(out[-1], 700, 800, 60)


def test_tc_pip_12_closing_the_eyes_still_hides_after_300_ms(subject, trained_profile, screen, frame):
    """TC-PIP-12: the blink guard doesn't delay a real eye closure: EYES_CLOSED within ~300 ms (+1 frame)."""
    script = [subject.result(700, 350) for _ in range(40)] + [subject.closed() for _ in range(20)]
    eng = GazeEngine(FakeBackend(script), trained_profile, screen, point_filter=make_filter("one_euro"))
    out = replay(eng, len(script), frame)
    first = next(i for i, s in enumerate(out) if s.state is GazeState.EYES_CLOSED)
    assert (first - 40) * DT <= 0.30 + 2 * DT
