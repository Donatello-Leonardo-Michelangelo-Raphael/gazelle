"""TC-GSL-*: winks on MediaPipe's LEAKY blendshapes (control/gestures.py + tests/helpers/leaky_winks.py).

MediaPipe's eyeBlink has cross-talk: during a wink the closed eye's eyeBlink stays moderate while the open
eye's rises; the EARs separate cleanly.
fit_thresholds must still learn left / right / double from the calibration wink step, pick a closure-score
blend that leans on the EAR when the blendshapes leak, and natural behaviour must stay (nearly) silent.
"""
import numpy as np
import pytest

from eyetracker.control.gestures import (
    W_BLINK,
    Gesture,
    GestureRecognizer,
    GestureThresholds,
    closure_scores,
    fit_thresholds,
)

from helpers.leaky_winks import LeakyFace, blink, calibration_step, double_blink, natural_events, wink

FACES = {
    "typical": {},
    "strong_leak": dict(leak=0.45, blink_gain=0.48),
    "uneven_eyes": dict(ear_open_l=0.28, ear_open_r=0.21, leak=0.4),
    "noisy": dict(blink_noise=0.05, ear_noise=0.012, leak=0.4),
}


def run(frames, th):
    rec = GestureRecognizer(th)
    return [g for t, e in frames if (g := rec.update(e, t)) is not None]


def held_out(face, th, kind, n=30, seed=0):
    rng = np.random.default_rng(seed)
    ev, t = [], 1.0
    for _ in range(n):
        if kind == "double":
            ev += double_blink(t, gap=rng.uniform(0.08, 0.25), dur=rng.uniform(0.12, 0.22))
        else:
            ev.append(wink(kind, t, rng.uniform(0.2, 0.6)))
        t += 2.5
    return run(face.frames(t, ev), th)


@pytest.mark.parametrize("name", list(FACES))
def test_tc_gsl_01_fit_learns_all_three_gestures_despite_the_leak(name):
    """TC-GSL-01: on leaky signals the wink step is learned (report ok) and held-out gestures are
    recognised: ≥ 90 % of left winks, right winks and double blinks, never as another gesture."""
    kw = FACES[name]
    th, rep = fit_thresholds(calibration_step(LeakyFace(seed=10, **kw), seed=20))
    assert rep["ok"], rep["tips"]
    face = LeakyFace(seed=30, **kw)
    for kind, want in (("left", Gesture.LEFT_CLICK), ("right", Gesture.RIGHT_CLICK),
                       ("double", Gesture.DOUBLE_CLICK)):
        got = held_out(face, th, kind)
        assert got.count(want) >= 27 and len(got) == got.count(want), (kind, got)


def test_tc_gsl_02_blend_leans_on_the_ear_when_blendshapes_leak():
    """TC-GSL-02: with the measured leak the fit picks a lower blendshape weight than the default 0.7, which
    widens the gap between the winking eye and the open eye's sympathetic rise; the weight is stored."""
    samples = calibration_step(LeakyFace(seed=10), seed=20)
    th, rep = fit_thresholds(samples)
    assert th.w_blink < W_BLINK and rep["w_blink"] == th.w_blink and rep["separation"] > 0.3
    assert GestureThresholds.from_dict(th.to_dict()).w_blink == th.w_blink
    face = LeakyFace(seed=1)
    closed_eye, open_eye = face.signals(1.0, 0.0), face.signals(1.0, 0.0)

    def gap(t):
        a, b = closure_scores(closed_eye, t), closure_scores(open_eye, t)
        return a[0] - b[1]
    assert gap(th) > gap(GestureThresholds(ear_open_l=th.ear_open_l, ear_open_r=th.ear_open_r)) + 0.1


def test_tc_gsl_03_old_threshold_dicts_keep_the_default_blend():
    """TC-GSL-03: profiles saved before the learnable blend load with w_blink = 0.7 (unchanged behaviour)."""
    old = {"closed_l": 0.5, "closed_r": 0.5, "open_l": 0.3, "open_r": 0.3, "swap_lr": False}
    assert GestureThresholds.from_dict(old).w_blink == W_BLINK == 0.7


def test_tc_gsl_04_clean_signals_keep_the_default_blend():
    """TC-GSL-04: when the blendshapes don't leak, another weight must clearly beat 0.7 to be chosen."""
    face = LeakyFace(seed=10, leak=0.0, blink_gain=0.85, ear_noise=0.012)
    th, rep = fit_thresholds(calibration_step(face, seed=20))
    assert rep["ok"] and th.w_blink == W_BLINK


@pytest.mark.parametrize("name", ["typical", "noisy"])
def test_tc_gsl_05_natural_behaviour_is_nearly_silent(name):
    """TC-GSL-05: 10 minutes of natural behaviour (18 blinks/min, 30 % incomplete, 15 % asymmetric, no quick
    pairs; squints; glances down at the keyboard) give at most 0.2 false winks per minute, and single blinks
    never a double click."""
    kw = FACES[name]
    th, _ = fit_thresholds(calibration_step(LeakyFace(seed=10, **kw), seed=20))
    dur = 600.0
    ev = natural_events(dur, seed=41, pair_frac=0.0)
    # no two blinks closer than 0.6 s (a natural refractory gap; quick pairs are TC-GSL-06's subject)
    blinks = sorted((e for e in ev if e.kind == "close"), key=lambda e: e.start)
    keep, last_end = [], -9.0
    for e in blinks:
        if e.start - last_end >= 0.6:
            keep.append(e)
            last_end = e.end
    ev = keep + [e for e in ev if e.kind != "close"]
    got = run(LeakyFace(seed=31, **kw).frames(dur, ev), th)
    winks = sum(g in (Gesture.LEFT_CLICK, Gesture.RIGHT_CLICK) for g in got)
    assert winks / (dur / 60) <= 0.2, got
    assert Gesture.DOUBLE_CLICK not in got


def test_tc_gsl_06_blink_pairs_wider_than_the_gap_are_not_doubles():
    """TC-GSL-06: two natural blinks 0.35-1.0 s apart never make a double click; 0.15 s apart they do (the
    rule is about the gap, the leak doesn't blur it)."""
    th, _ = fit_thresholds(calibration_step(LeakyFace(seed=10), seed=20))
    face = LeakyFace(seed=7)
    ev, t = [], 1.0
    for gap in np.linspace(0.35, 1.0, 20):
        ev += [blink(t, 0.15), blink(t + 0.15 + gap, 0.15)]
        t += 3.0
    assert run(face.frames(t, ev), th) == []
    assert run(face.frames(3.0, double_blink(1.0, gap=0.15)), th) == [Gesture.DOUBLE_CLICK]
