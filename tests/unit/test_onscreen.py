"""TC-OFF-*: on/off-screen classification, blink & eyes-closed handling, hysteresis.

"""
import numpy as np
import pytest

pytest.importorskip("eyetracker.model.onscreen", reason="onscreen gate not implemented yet")
pytest.importorskip("eyetracker.model.regressor", reason="regressor not implemented yet")
from eyetracker.backends.base import FeatureResult  # noqa: E402
from eyetracker.model.onscreen import GateDecision, GazeGate, GazeState, OnScreenClassifier  # noqa: E402
from eyetracker.model.regressor import GazeRegressor  # noqa: E402

from helpers.synthetic import EAR_CLOSED, EAR_OPEN, LOOK_AWAY_TARGETS, SCREEN_H, SCREEN_W  # noqa: E402

FRAME_MS = 33.3


# ----------------------------------------------------------------------------- fixtures
@pytest.fixture
def fitted(subject, on_off_data, screen):
    """Regressor + classifier trained on the synthetic subject."""
    reg = GazeRegressor().fit(on_off_data["X_on"], on_off_data["Y_on"])
    feats = np.vstack([on_off_data["X_on"], on_off_data["X_off"]])
    raw = np.vstack([reg.predict(on_off_data["X_on"]), reg.predict(on_off_data["X_off"])])
    labels = np.r_[np.ones(len(on_off_data["X_on"]), bool), np.zeros(len(on_off_data["X_off"]), bool)]
    clf = OnScreenClassifier().fit(feats, raw, labels, screen)
    return reg, clf


@pytest.fixture
def gate(screen, fitted):
    _, clf = fitted
    return GazeGate(screen, classifier=clf, ear_threshold=(EAR_OPEN + EAR_CLOSED) / 2)


def run(gate, reg, results, t0=0.0):
    """Feed FeatureResults one frame apart; return the list of decisions."""
    out = []
    for i, r in enumerate(results):
        raw = reg.predict_one(r.features) if r.face_found and r.features is not None else None
        out.append(gate.update(r, raw, t0 + i * FRAME_MS))
    return out


# ----------------------------------------------------------------------------- classifier
def test_tc_off_01_classifier_accuracy_on_held_out(subject, fitted, screen):
    """TC-OFF-01: ≥ 95% correct on fresh ON and OFF samples (incl. the tricky keyboard case)."""
    reg, clf = fitted
    X_on, _ = subject.on_screen_dataset(n=400, seed=99)
    X_off, _ = subject.off_screen_dataset(per_label=40)
    correct = sum(clf.predict_proba(x, reg.predict_one(x)) >= 0.5 for x in X_on)
    correct += sum(clf.predict_proba(x, reg.predict_one(x)) < 0.5 for x in X_off)
    assert correct / (len(X_on) + len(X_off)) >= 0.95


def test_tc_off_02_keyboard_detected_although_prediction_is_near_screen(subject, fitted, screen):
    """TC-OFF-02: looking at the keyboard predicts 'just below the screen' — classifier still says OFF."""
    reg, clf = fitted
    r = subject.look_away("off_down")
    raw = reg.predict_one(r.features)
    assert screen.outside_distance(*raw) < 0.15 * SCREEN_H     # the hard rule alone can't catch it
    assert clf.predict_proba(r.features, raw) < 0.5


def test_tc_off_03_probability_is_a_probability(subject, fitted):
    """TC-OFF-03: predict_proba returns a float in [0, 1]."""
    reg, clf = fitted
    x = subject.features(500, 500)
    p = clf.predict_proba(x, reg.predict_one(x))
    assert isinstance(p, float) and 0.0 <= p <= 1.0


# ----------------------------------------------------------------------------- rule layer
def test_tc_off_04_no_face_immediately(gate, fitted):
    """TC-OFF-04: no face -> NO_FACE on the very first frame, no point, no direction."""
    reg, _ = fitted
    d = run(gate, reg, [FeatureResult.no_face()])[0]
    assert d == GateDecision(GazeState.NO_FACE, None, None)


def test_tc_off_05_first_decision_is_immediate(gate, fitted, subject):
    """TC-OFF-05: start-up skips hysteresis: first open-eyes on-screen frame is already ON."""
    reg, _ = fitted
    d = run(gate, reg, [subject.result(900, 500)])[0]
    assert d.state is GazeState.ON_SCREEN
    assert d.point is not None and abs(d.point[0] - 900) < 80


def test_tc_off_06_long_closure_is_eyes_closed(gate, fitted, subject):
    """TC-OFF-06: eyes closed ≥ 300 ms -> EYES_CLOSED (≈ 10 frames at 30 fps)."""
    reg, _ = fitted
    decisions = run(gate, reg, [subject.result(900, 500)] * 3 + [subject.closed()] * 15)
    closed_idx = [i for i, d in enumerate(decisions) if d.state is GazeState.EYES_CLOSED]
    assert closed_idx, "never reported EYES_CLOSED"
    first = closed_idx[0] - 3                      # frames since closure began
    assert 8 <= first <= 11                        # 300 ms / 33 ms ≈ 9 frames
    assert decisions[-1].state is GazeState.EYES_CLOSED
    assert decisions[-1].point is None


def test_tc_off_07_blink_holds_last_point(gate, fitted, subject):
    """TC-OFF-07: a 150 ms blink keeps ON with the *same* point (circle freezes, doesn't jump/vanish)."""
    reg, _ = fitted
    decisions = run(gate, reg, [subject.result(900, 500, noisy=False)] * 5
                    + [subject.closed()] * 4 + [subject.result(900, 500, noisy=False)] * 3)
    before = decisions[4]
    for d in decisions[5:9]:
        assert d.state is GazeState.ON_SCREEN
        assert d.point == before.point
    assert all(d.state is GazeState.ON_SCREEN for d in decisions)


def test_tc_off_08_far_outside_is_off_with_direction(gate, fitted, subject):
    """TC-OFF-08: looking at the left wall -> OFF_SCREEN with a left-pointing unit direction."""
    reg, _ = fitted
    decisions = run(gate, reg, [subject.result(900, 500)] * 3 + [subject.look_away("off_left")] * 6)
    d = decisions[-1]
    assert d.state is GazeState.OFF_SCREEN
    assert d.point is None
    dx, dy = d.direction
    assert dx < -0.8 and abs(np.hypot(dx, dy) - 1) < 1e-6


@pytest.mark.parametrize("label,check", [
    ("off_left", lambda dx, dy: dx < -0.7),
    ("off_right", lambda dx, dy: dx > 0.7),
    ("off_up", lambda dx, dy: dy < -0.7),
    ("off_down", lambda dx, dy: dy > 0.7),
])
def test_tc_off_09_direction_matches_where_you_look(gate, fitted, subject, label, check):
    """TC-OFF-09: each look-away direction yields an arrow on the matching edge."""
    reg, _ = fitted
    d = run(gate, reg, [subject.result(900, 500)] * 3 + [subject.look_away(label)] * 6)[-1]
    assert d.state is GazeState.OFF_SCREEN
    assert check(*d.direction)


# ----------------------------------------------------------------------------- hysteresis
def test_tc_off_10_single_glitch_frame_does_not_flip_state(gate, fitted, subject):
    """TC-OFF-10: one OFF-looking frame among ON frames is ignored (no flicker)."""
    reg, _ = fitted
    seq = [subject.result(900, 500)] * 5 + [subject.look_away("off_left")] + [subject.result(900, 500)] * 5
    assert all(d.state is GazeState.ON_SCREEN for d in run(gate, reg, seq))


def test_tc_off_11_switch_needs_n_consecutive_frames(screen, fitted, subject):
    """TC-OFF-11: with hysteresis_frames=3 the switch happens on exactly the 3rd OFF frame."""
    reg, clf = fitted
    g = GazeGate(screen, classifier=clf, ear_threshold=0.18, hysteresis_frames=3)
    seq = [subject.result(900, 500)] * 3 + [subject.look_away("off_left")] * 5
    states = [d.state for d in run(g, reg, seq)]
    assert states[3:5] == [GazeState.ON_SCREEN, GazeState.ON_SCREEN]
    assert states[5] is GazeState.OFF_SCREEN


def test_tc_off_12_recovers_after_eyes_reopen(gate, fitted, subject):
    """TC-OFF-12: after EYES_CLOSED / NO_FACE, ON returns within hysteresis_frames frames."""
    reg, _ = fitted
    seq = ([subject.closed()] * 15 + [subject.result(900, 500)] * 4
           + [FeatureResult.no_face()] * 3 + [subject.result(900, 500)] * 4)
    states = [d.state for d in run(gate, reg, seq)]
    assert GazeState.ON_SCREEN in states[15:19]
    assert states[18] is GazeState.ON_SCREEN
    assert states[19:22] == [GazeState.NO_FACE] * 3
    assert states[-1] is GazeState.ON_SCREEN


def test_tc_off_13_gate_without_classifier_uses_rules_only(screen, fitted, subject):
    """TC-OFF-13: no classifier (e.g. old profile) -> still works using the hard rules."""
    reg, _ = fitted
    g = GazeGate(screen, classifier=None, ear_threshold=0.18)
    on = run(g, reg, [subject.result(900, 500)])[-1]
    assert on.state is GazeState.ON_SCREEN
    off = run(g, reg, [subject.look_away("off_right")] * 5, t0=1000)[-1]
    assert off.state is GazeState.OFF_SCREEN


def test_tc_off_14_reset_clears_history(gate, fitted, subject):
    """TC-OFF-14: reset() (on stop/start) forgets the previous state and blink timers."""
    reg, _ = fitted
    run(gate, reg, [subject.closed()] * 15)
    gate.reset()
    assert run(gate, reg, [subject.result(900, 500)], t0=5000)[0].state is GazeState.ON_SCREEN


def test_tc_off_15_all_look_away_labels_are_covered():
    """TC-OFF-15: the synthetic subject exercises every look-away prompt used in calibration."""
    routine = pytest.importorskip("eyetracker.calibration.routine", reason="routine not implemented yet")
    LOOK_AWAY_PROMPTS = routine.LOOK_AWAY_PROMPTS
    prompt_labels = {label for label, _, _ in LOOK_AWAY_PROMPTS} - {"eyes_closed"}
    assert prompt_labels <= set(LOOK_AWAY_TARGETS)


def test_tc_off_16_shifted_posture_is_still_on_screen(screen):
    """TC-OFF-16: sitting differently doesn't flip ordinary on-screen gaze to OFF (the real failure)."""
    from helpers.synthetic import LOOK_AWAY_TARGETS, POSTURE_SHIFT, SyntheticSubject
    s = SyntheticSubject(n_context=5, seed=3, noise=0.02)
    X, Y = s.on_screen_dataset(1200, seed=1, head_follow=0.03)
    Xoff = np.vstack([s.features(*LOOK_AWAY_TARGETS[k], context=s.context(np.array([0.3, 0, 0, 0, 0]) * (i % 2)))
                      for k in ("off_left", "off_right", "off_up") for i in range(80)])
    reg = GazeRegressor().fit(X, Y, feature_names=s.feature_names, screen=screen)
    clf = OnScreenClassifier().fit(np.vstack([X, Xoff]), np.vstack([reg.predict(X), reg.predict(Xoff)]),
                                   np.r_[np.ones(len(X), bool), np.zeros(len(Xoff), bool)], screen,
                                   feature_names=s.feature_names)
    Xs, _ = s.on_screen_dataset(200, seed=2, context_offset=POSTURE_SHIFT, head_follow=0.03)
    p_on = [clf.predict_proba(x, reg.predict_one(x)) for x in Xs]
    assert np.mean(np.array(p_on) >= 0.5) >= 0.8
