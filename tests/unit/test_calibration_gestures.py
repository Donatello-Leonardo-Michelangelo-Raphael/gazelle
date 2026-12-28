"""TC-CGS-*: the calibration's wink-training step (eye mouse): schedule, collection, persistence and fit.

"""
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

from eyetracker.calibration.routine import (
    GESTURE_CUES, GESTURE_EYE_FIELDS, CalibrationSchedule, Phase, SampleCollector, fit_gesture_thresholds,
    gesture_status, load_gesture_samples, save_calibration_data, train_profile,
)

from helpers.synthetic import simulate_calibration


def _eyes(ear_l=0.3, ear_r=0.3, blink_l=0.05, blink_r=0.05):
    try:
        from eyetracker.backends.base import EyeSignals
        return EyeSignals(ear_l=ear_l, ear_r=ear_r, blink_l=blink_l, blink_r=blink_r)
    except ImportError:                                   # before the backends carry per-eye signals
        return NS(ear_l=ear_l, ear_r=ear_r, blink_l=blink_l, blink_r=blink_r, squint_l=0.0, squint_r=0.0)


def _gesture_segments(s):
    return [seg for seg in s.segments if seg.phase is Phase.GESTURE]


def _feed_gestures(s, c, subject, fps=30.0, eyes_for=None):
    """Feed every wink-step segment at `fps`: the left eye closes in wink_left cues etc."""
    for seg in _gesture_segments(s):
        n = int(seg.duration * fps)
        for k in range(n):
            t = seg.start + k / fps
            if eyes_for is not None:
                e = eyes_for(seg.label)
            elif seg.label == "wink_left":
                e = _eyes(ear_l=0.05, blink_l=0.9)
            elif seg.label == "wink_right":
                e = _eyes(ear_r=0.05, blink_r=0.9)
            elif seg.label == "double_blink":
                e = _eyes(0.05, 0.05, 0.9, 0.9)
            else:
                e = _eyes()
            c.add(t, subject.result(960, 540), eyes=e)


# ----------------------------------------------------------------------------- schedule
def test_tc_cgs_01_schedule_has_the_wink_step_after_look_away(screen):
    """TC-CGS-01: the wink step comes right after look-away (before the posture check): a "get ready" rest
    (label open) before each of 3 left winks, 3 right winks and 3 double blinks, then a last rest; no dots;
    21.3 s; every segment has its prompt, LEFT is spelled out as the user's own left eye."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    phases = [seg.phase for seg in s.segments]
    g = _gesture_segments(s)
    first = phases.index(Phase.GESTURE)
    assert phases[first - 1] is Phase.LOOK_AWAY and phases[first + len(g)] is Phase.POSTURE
    labels = [seg.label for seg in g]
    cues = [lb for lb in labels if lb != "open"]
    assert cues == ["wink_left"] * GESTURE_CUES + ["wink_right"] * GESTURE_CUES + ["double_blink"] * GESTURE_CUES
    assert labels[::2] == ["open"] * 10 and labels[-1] == "open"            # a rest before every cue + at the end
    assert all(seg.point is None for seg in g)
    assert sum(seg.duration for seg in g) == pytest.approx(21.3)
    assert all(seg.prompt for seg in g)
    left = next(seg for seg in g if seg.label == "wink_left")
    ready_left = g[labels.index("wink_left") - 1]
    assert "LEFT" in left.prompt and "NOW" in left.prompt and "left side" in ready_left.prompt
    assert all(seg.settle == 0.0 for seg in g if seg.label != "open")          # the gesture is inside the cue
    assert s.target_at(left.start + 0.5) == screen.center                       # prompt in the centre, no dot
    assert not _gesture_segments(CalibrationSchedule(screen, gestures=False))


# ----------------------------------------------------------------------------- collector
def test_tc_cgs_02_collector_keeps_eye_signals_out_of_gaze_data(screen, subject):
    """TC-CGS-02: wink-step samples go to gesture_samples as (label, t, eyes), in time order; a rest's settle
    keeps the tail of the previous cue's gesture under that cue's label (the first rest's settle, after
    look-away, is dropped); none reaches training, validation, look-away or posture."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    _feed_gestures(s, c, subject)
    data = c.build()
    gs = data.gesture_samples
    assert len(data.X_on) == len(data.X_val) == len(data.X_off) == len(data.X_post) == 0
    assert len(data.ear_open) == len(data.ear_closed) == 0
    assert {lb for lb, _, _ in gs} == {"open", "wink_left", "wink_right", "double_blink"}
    ts = [t for _, t, _ in gs]
    assert ts == sorted(ts)
    segs = _gesture_segments(s)
    for lb, t, e in gs:
        seg = s.segment_at(t)
        assert seg.phase is Phase.GESTURE
        if t - seg.start >= seg.settle:
            assert seg.label == lb
        else:                                     # settle of a rest: the previous cue's label
            prev = s.segments[s.segments.index(seg) - 1]
            assert prev.phase is Phase.GESTURE and prev.label == lb
    settle_n = {seg.start: sum(1 for k in range(int(seg.duration * 30)) if k / 30 < seg.settle)
                for seg in segs if seg.label == "open"}
    wl = [e for lb, _, e in gs if lb == "wink_left"]
    assert len(wl) == 3 * 39 + 3 * settle_n[segs[0].start]                    # 3 cues + the 3 rests after them
    n_open = sum(1 for lb, _, _ in gs if lb == "open")
    assert n_open == sum(int(seg.duration * 30) - settle_n[seg.start] for seg in segs if seg.label == "open")


def test_tc_cgs_10_wink_running_past_its_cue_is_not_lost(screen):
    """TC-CGS-10: a wink that starts late in its cue and ends in the next rest's settle still reaches
    fit_thresholds as one unbroken episode (no > 0.25 s hole that would make the recogniser abort it)."""
    gestures = pytest.importorskip("eyetracker.control.gestures")
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    segs = _gesture_segments(s)
    cue = next(seg for seg in segs if seg.label == "wink_left")
    for seg in segs:
        for k in range(int(seg.duration * 30)):
            t = seg.start + k / 30
            shut = cue.start + cue.duration - 0.3 <= t < cue.start + cue.duration + 0.2   # 0.5 s wink
            c.add(t, NS(face_found=True, features=None, eyes=_eyes(ear_l=0.08, blink_l=0.9) if shut else _eyes()))
    gs = c.build().gesture_samples
    ts = [t for _, t, _ in gs if cue.start <= t < cue.start + cue.duration + 0.9]
    assert max(np.diff(ts)) < 0.05
    rec = gestures.GestureRecognizer()
    fired = [(lb, g) for lb, t, e in gs if (g := rec.update(e, t)) is not None]
    assert fired == [("wink_left", gestures.Gesture.LEFT_CLICK)]


def test_tc_cgs_03_eyes_from_the_result_and_missing_eyes(screen, subject):
    """TC-CGS-03: eyes can come on the result itself (FeatureResult.eyes); samples without eye signals are
    skipped; a whole simulated session without eye signals gives no gesture samples and the same gaze data."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    cue = next(seg for seg in _gesture_segments(s) if seg.label == "wink_right")
    c = SampleCollector(s)
    r = NS(**{**vars(subject.result(960, 540)), "eyes": _eyes(ear_r=0.04)})
    c.add(cue.start + 0.1, r)
    c.add(cue.start + 0.2, subject.result(960, 540))                       # no eyes: nothing to learn from
    assert [(lb, e.ear_r) for lb, _, e in c.build().gesture_samples] == [("wink_right", 0.04)]
    c2 = SampleCollector(s)
    simulate_calibration(s, subject, c2)
    data = c2.build()
    assert data.gesture_samples == [] and len(data.X_on) >= 800 and set(data.phase_on) == {"grid", "pursuit", "head"}


# ----------------------------------------------------------------------------- persistence
def test_tc_cgs_04_npz_round_trip_and_old_files(screen, subject, tmp_path):
    """TC-CGS-04: the wink samples are saved in the calibration npz as plain arrays (labels, t, 6 eye
    channels; loads without pickle) and come back as (label, t, EyeSignals); an older npz gives []."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    _feed_gestures(s, c, subject)
    data = c.build()
    path = save_calibration_data(data, tmp_path / "cal.npz", ["f0"])
    with np.load(path, allow_pickle=False) as z:
        assert z["gesture_eyes"].shape == (len(data.gesture_samples), len(GESTURE_EYE_FIELDS))
        assert len(z["gesture_labels"]) == len(z["gesture_t"]) == len(data.gesture_samples)
    back = load_gesture_samples(path)
    assert [(lb, t) for lb, t, _ in back] == [(lb, pytest.approx(t)) for lb, t, _ in data.gesture_samples]
    assert all(b[2].ear_l == pytest.approx(a[2].ear_l) and b[2].blink_r == pytest.approx(a[2].blink_r)
               for a, b in zip(data.gesture_samples, back))
    old = tmp_path / "old.npz"
    np.savez_compressed(old, X_on=np.zeros((3, 2)))
    assert load_gesture_samples(old) == []
    empty = save_calibration_data(SampleCollector(s).build(), tmp_path / "empty.npz")
    assert load_gesture_samples(empty) == []


def test_tc_cgs_05_old_profiles_load_without_gesture_fields(trained_profile):
    """TC-CGS-05: gesture_thresholds / gesture_report round-trip with the profile; older pickles load as None."""
    from eyetracker.model.profile import load_profile, save_profile
    assert trained_profile.gesture_thresholds is None and trained_profile.gesture_report is None
    trained_profile.gesture_thresholds = {"closed_l": 0.6, "swap_lr": False}
    trained_profile.gesture_report = {"ok": True}
    save_profile(trained_profile)
    p = load_profile("Synthetic Cam", "fake")
    assert p.gesture_thresholds == {"closed_l": 0.6, "swap_lr": False} and p.gesture_report == {"ok": True}
    for k in ("gesture_thresholds", "gesture_report"):
        del trained_profile.__dict__[k]
    save_profile(trained_profile)
    old = load_profile("Synthetic Cam", "fake")
    assert old is not None and old.gesture_thresholds is None and old.gesture_report is None


# ----------------------------------------------------------------------------- training
class _FakeThresholds:
    def __init__(self, n):
        self.n = n

    def to_dict(self):
        return {"closed_l": 0.6, "closed_r": 0.55, "n": self.n}


@pytest.fixture
def fake_gestures(monkeypatch):
    """A stand-in eyetracker.control.gestures whose fit_thresholds records its input."""
    calls = []

    def fit_thresholds(samples):
        calls.append(samples)
        return _FakeThresholds(len(samples)), {
            "ok": False, "gestures": {"wink_left": {"ok": True, "tips": []},
                                      "wink_right": {"ok": False, "tips": ["close it fully"]},
                                      "double_blink": {"ok": True, "tips": []}}}
    mod = types.ModuleType("eyetracker.control.gestures")
    mod.fit_thresholds = fit_thresholds
    monkeypatch.setitem(sys.modules, "eyetracker.control.gestures", mod)
    return calls


def test_tc_cgs_06_train_profile_fits_gesture_thresholds(screen, subject, fake_gestures):
    """TC-CGS-06: train_profile hands the wink samples to fit_thresholds and stores to_dict() and the report
    on the profile; the gaze model is trained as before."""
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    simulate_calibration(s, subject, c)
    _feed_gestures(s, c, subject)
    data = c.build()
    prof = train_profile(data, "fake", "Synthetic Cam", screen, [f"f{i}" for i in range(19)], px_per_deg=58.3)
    assert len(fake_gestures) == 1 and fake_gestures[0] == data.gesture_samples
    assert prof.gesture_thresholds == {"closed_l": 0.6, "closed_r": 0.55, "n": len(data.gesture_samples)}
    assert prof.gesture_report["gestures"]["wink_right"]["ok"] is False
    assert prof.regressor.is_fitted and prof.validation_error_px < 60


def test_tc_cgs_07_wink_training_never_fails_the_calibration(monkeypatch, fake_gestures):
    """TC-CGS-07: no eye samples, no gestures module, or a crashing fit -> (None, None), never an exception."""
    samples = [("open", 0.0, _eyes()), ("wink_left", 0.1, _eyes(ear_l=0.05))]
    assert fit_gesture_thresholds([]) == (None, None) and not fake_gestures
    th, rep = fit_gesture_thresholds(samples)
    assert th["n"] == 2 and rep["gestures"]["wink_left"]["ok"]

    def boom(_):
        raise RuntimeError("bad data")
    sys.modules["eyetracker.control.gestures"].fit_thresholds = boom
    assert fit_gesture_thresholds(samples) == (None, None)
    monkeypatch.setitem(sys.modules, "eyetracker.control.gestures", None)      # import fails
    assert fit_gesture_thresholds(samples) == (None, None)


def test_tc_cgs_08_report_parsing():
    """TC-CGS-08: gesture_status reads fit_thresholds' report (report["gestures"][label]: ok + tips), and
    tolerates flatter shapes; an unknown report says nothing."""
    rep = {"ok": False, "tips": ["x"], "gestures": {"wink_left": {"ok": True, "tips": []},
                                                    "wink_right": {"ok": False, "tips": ["close it", "y"]}}}
    assert gesture_status(rep, "wink_left") == (True, None)
    assert gesture_status(rep, "wink_right") == (False, "close it")
    assert gesture_status(rep, "double_blink") == (None, None)
    assert gesture_status({"double": False, "tips": {"double": "faster"}}, "double_blink") == (False, "faster")
    assert gesture_status(None, "wink_left") == (None, None)


def test_tc_cgs_09_real_fit_thresholds_if_available(screen, subject):
    """TC-CGS-09: with the real gestures module, clear synthetic winks give thresholds that serialise."""
    gestures = pytest.importorskip("eyetracker.control.gestures")
    if not hasattr(gestures, "fit_thresholds"):
        pytest.skip("fit_thresholds not built yet")
    s = CalibrationSchedule(screen, shuffle_seed=0)
    c = SampleCollector(s)
    _feed_gestures(s, c, subject)
    th, rep = fit_gesture_thresholds(c.build().gesture_samples)
    assert isinstance(th, dict) and isinstance(rep, dict)
    assert gestures.GestureThresholds.from_dict(th) is not None
