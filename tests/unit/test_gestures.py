"""Wink / double-blink recogniser and threshold fitting (eyetracker/control/gestures.py)."""
from __future__ import annotations

import pytest

from eyetracker.backends.base import EyeSignals
from eyetracker.control.gestures import (
    Gesture,
    GestureRecognizer,
    GestureThresholds,
    closure_score,
    fit_thresholds,
)

FPS = 30.0
DT = 1.0 / FPS


# ---------------------------------------------------------------------------
# Synthetic signals
# ---------------------------------------------------------------------------
class Eye:
    """How one channel's blendshape / EAR respond to a physical closure 0..1."""

    def __init__(self, blink_open=0.05, blink_closed=0.9, ear_open=0.28):
        self.blink_open, self.blink_closed, self.ear_open = blink_open, blink_closed, ear_open

    def signals(self, c):
        return (self.blink_open + (self.blink_closed - self.blink_open) * c,
                self.ear_open * (1.0 - 0.65 * c))


def closure_at(t, events, ch):
    """events: (start, end, depth_l, depth_r). Closure is depth inside [start, end),
    40 % of it on the frame just before and just after (a one-frame ramp)."""
    c = 0.0
    for start, end, dl, dr in events:
        d = dl if ch == 0 else dr
        if start <= t < end:
            c = max(c, d)
        elif start - DT <= t < start or end <= t < end + DT:
            c = max(c, 0.4 * d)
    return c


def make_frames(duration, events, left=None, right=None, drop=()):
    """[(t, EyeSignals)] at 30 fps; frame indices in ``drop`` are skipped."""
    left, right = left or Eye(), right or Eye()
    out = []
    n = int(round(duration * FPS))
    for k in range(n):
        if k in drop:
            continue
        t = k * DT + 1e-6
        bl, el = left.signals(closure_at(t, events, 0))
        br, er = right.signals(closure_at(t, events, 1))
        out.append((t, EyeSignals(ear_l=el, ear_r=er, blink_l=bl, blink_r=br)))
    return out


def run(frames, th=None):
    rec = GestureRecognizer(th)
    fired = []
    for t, eyes in frames:
        g = rec.update(eyes, t)
        if g is not None:
            fired.append((t, g))
    return fired, rec


def wink_l(start, dur=0.3):
    return (start, start + dur, 1.0, 0.0)


def wink_r(start, dur=0.3):
    return (start, start + dur, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Closure score
# ---------------------------------------------------------------------------
def test_closure_score_range_and_fallbacks():
    assert closure_score(0.05, 0.28) < 0.1
    assert closure_score(0.9, 0.28 * 0.35) > 0.9
    assert closure_score(0.6, float("nan")) == pytest.approx(0.6)     # EAR missing -> blink only
    assert closure_score(float("nan"), 0.28 * 0.35) == pytest.approx(1.0)
    assert closure_score(float("nan"), 0.0) == 0.0
    assert 0.0 <= closure_score(2.0, -1.0) <= 1.0


# ---------------------------------------------------------------------------
# Recogniser: each gesture
# ---------------------------------------------------------------------------
def test_left_wink_fires_once_on_reopen():
    fired, _ = run(make_frames(2.0, [wink_l(0.5, 0.3)]))
    assert [g for _, g in fired] == [Gesture.LEFT_CLICK]
    t = fired[0][0]
    assert 0.8 <= t <= 0.8 + 2 * DT          # on the reopen frame, not while shut


def test_right_wink_fires_once_on_reopen():
    fired, _ = run(make_frames(2.0, [wink_r(0.5, 0.4)]))
    assert [g for _, g in fired] == [Gesture.RIGHT_CLICK]
    assert 0.9 <= fired[0][0] <= 0.9 + 2 * DT


def test_double_blink_fires_on_second_reopen():
    ev = [(0.5, 0.65, 1, 1), (0.85, 1.0, 1, 1)]     # gap 0.2 s
    fired, _ = run(make_frames(2.0, ev))
    assert [g for _, g in fired] == [Gesture.DOUBLE_CLICK]
    assert 1.0 <= fired[0][0] <= 1.0 + 2 * DT


def test_fast_two_frame_blinks_still_make_a_double():
    ev = [(0.5, 0.5 + 2 * DT, 1, 1), (0.5 + 6 * DT, 0.5 + 8 * DT, 1, 1)]
    fired, _ = run(make_frames(2.0, ev))
    assert [g for _, g in fired] == [Gesture.DOUBLE_CLICK]


def test_triple_blink_gives_one_double():
    ev = [(0.5, 0.65, 1, 1), (0.85, 1.0, 1, 1), (1.2, 1.35, 1, 1)]
    fired, _ = run(make_frames(2.5, ev))
    assert [g for _, g in fired] == [Gesture.DOUBLE_CLICK]


# ---------------------------------------------------------------------------
# Recogniser: things that must fire nothing
# ---------------------------------------------------------------------------
def test_single_blink_fires_nothing():
    fired, rec = run(make_frames(2.0, [(0.5, 0.7, 1, 1)]))
    assert fired == []
    assert rec.last_episode["reason"] == "single_blink"


def test_two_blinks_0_6s_apart_fire_nothing():
    fired, _ = run(make_frames(3.0, [(0.5, 0.65, 1, 1), (1.25, 1.4, 1, 1)]))
    assert fired == []


def test_squint_fires_nothing_and_stops_being_busy():
    fired, rec = run(make_frames(2.5, [(0.3, 2.5, 0.4, 0.4)]))   # both half shut, held
    assert fired == []
    assert rec.busy is False                       # a held squint doesn't freeze dwell


def test_heavy_held_squint_fires_nothing():
    fired, rec = run(make_frames(2.0, [(0.3, 1.0, 0.8, 0.8)]))
    assert fired == []
    assert rec.last_episode["reason"] == "blink_too_long"


def test_asymmetric_blink_fires_nothing():
    # left leads by two frames, right trails by one frame
    ev = [(0.5, 0.7, 1, 0), (0.5 + 2 * DT, 0.7 + DT, 0, 1)]
    fired, _ = run(make_frames(2.0, ev))
    assert fired == []


def test_too_long_wink_fires_nothing():
    fired, rec = run(make_frames(2.5, [wink_l(0.3, 1.2)]))
    assert fired == []
    assert rec.last_episode["reason"] == "wink_too_long"


def test_too_short_wink_fires_nothing():
    fired, rec = run(make_frames(1.5, [wink_l(0.5, DT)]))      # a one-frame twitch
    assert fired == []
    assert rec.last_episode["reason"] == "wink_too_short"


def test_too_long_blink_pair_fires_nothing():
    fired, _ = run(make_frames(3.0, [(0.5, 1.1, 1, 1), (1.3, 1.9, 1, 1)]))
    assert fired == []


def test_wink_with_other_eye_half_shut_fires_nothing():
    fired, rec = run(make_frames(2.0, [(0.5, 0.8, 1.0, 0.5)]))
    assert fired == []
    assert rec.last_episode["reason"] == "other_eye_closing"


def test_wink_with_slight_sympathetic_closure_still_fires():
    fired, _ = run(make_frames(2.0, [(0.5, 0.8, 1.0, 0.3)]))
    assert [g for _, g in fired] == [Gesture.LEFT_CLICK]


def test_no_face_mid_gesture_aborts():
    frames = make_frames(2.0, [wink_l(0.5, 0.3)])
    frames = [(t, None if 0.6 < t < 0.6 + DT else e) for t, e in frames]
    fired, _ = run(frames)
    assert fired == []


def test_no_face_between_double_blinks_aborts_the_double():
    frames = make_frames(2.0, [(0.5, 0.65, 1, 1), (0.85, 1.0, 1, 1)])
    frames = [(t, None if 0.7 < t < 0.7 + DT else e) for t, e in frames]
    fired, _ = run(frames)
    assert fired == []


def test_closure_in_progress_when_face_appears_is_ignored():
    frames = make_frames(2.0, [wink_l(0.0, 0.3)])
    fired, _ = run(frames)
    assert fired == []


# ---------------------------------------------------------------------------
# Robustness, busy, swap
# ---------------------------------------------------------------------------
def test_dropped_frame_inside_wink_and_double_survives():
    fired, _ = run(make_frames(2.0, [wink_l(0.5, 0.3)], drop={19}))       # frame at 0.633 s
    assert [g for _, g in fired] == [Gesture.LEFT_CLICK]
    ev = [(0.5, 0.65, 1, 1), (0.85, 1.0, 1, 1)]
    fired, _ = run(make_frames(2.0, ev, drop={22, 27}))                   # in the gap + second blink
    assert [g for _, g in fired] == [Gesture.DOUBLE_CLICK]


def test_busy_while_closed_and_while_double_pending():
    frames = make_frames(2.0, [(0.5, 0.65, 1, 1)])
    rec = GestureRecognizer()
    busy = {}
    for t, e in frames:
        rec.update(e, t)
        busy[round(t, 3)] = rec.busy
    assert not any(v for k, v in busy.items() if k < 0.4)                  # open
    assert any(v for k, v in busy.items() if 0.5 <= k < 0.65)              # shut
    assert any(v for k, v in busy.items() if 0.7 <= k < 0.65 + 0.3)        # double pending
    assert all(not v for k, v in busy.items() if k > 0.65 + 0.3 + 2 * DT)  # pending expired


def test_busy_during_wink_then_clear():
    rec = GestureRecognizer()
    states = []
    for t, e in make_frames(1.5, [wink_l(0.5, 0.3)]):
        rec.update(e, t)
        states.append((t, rec.busy))
    assert any(b for t, b in states if 0.5 <= t < 0.8)
    assert not any(b for t, b in states if t > 0.9)


def test_swap_lr_swaps_sides():
    th = GestureThresholds(swap_lr=True)
    fired, _ = run(make_frames(2.0, [wink_l(0.5)]), th)
    assert [g for _, g in fired] == [Gesture.RIGHT_CLICK]
    fired, _ = run(make_frames(2.0, [wink_r(0.5)]), th)
    assert [g for _, g in fired] == [Gesture.LEFT_CLICK]


# ---------------------------------------------------------------------------
# Thresholds dict
# ---------------------------------------------------------------------------
def test_thresholds_dict_round_trip_and_back_compat():
    th = GestureThresholds(closed_l=0.6, closed_r=0.55, open_l=0.35, open_r=0.3, swap_lr=True,
                           ear_open_l=0.31)
    assert GestureThresholds.from_dict(th.to_dict()) == th
    d = {"closed_l": 0.7, "future_field": 123, "open_r": "bad"}
    th2 = GestureThresholds.from_dict(d)
    assert th2.closed_l == 0.7
    assert th2.open_r == GestureThresholds.default().open_r
    assert th2.max_wink_s == 0.8 and th2.double_gap_s == 0.3 and th2.swap_lr is False
    assert GestureThresholds.from_dict(None) == GestureThresholds.default()


def test_reopen_threshold_kept_below_closed():
    th = GestureThresholds(closed_l=0.4, open_l=0.6)
    assert th.opened(0) < th.closed(0)


# ---------------------------------------------------------------------------
# fit_thresholds
# ---------------------------------------------------------------------------
def training(left=None, right=None, wl_depths=(1.0, 0.25), wr_depths=(0.25, 1.0),
             swap_channels=False, double_gap=0.15):
    """Labelled wink-step data: open 3 s, 3 left winks, 3 right winks, 3 doubles.
    ``wl_depths`` = (left-channel, right-channel) closure during a LEFT wink.
    ``swap_channels`` puts the person's left eye on the r channel."""
    samples = []
    t0 = 0.0

    def seg(label, duration, events):
        nonlocal t0
        frames = make_frames(duration, events, left, right)
        for t, e in frames:
            if swap_channels:
                e = EyeSignals(ear_l=e.ear_r, ear_r=e.ear_l, blink_l=e.blink_r, blink_r=e.blink_l)
            samples.append((label, t0 + t, e))
        t0 += duration

    seg("open", 3.0, [(1.5, 1.65, 1, 1)])           # one natural blink while "open"
    seg("wink_left", 4.0, [(0.5 + 1.2 * k, 0.85 + 1.2 * k, *wl_depths) for k in range(3)])
    seg("wink_right", 4.0, [(0.5 + 1.2 * k, 0.85 + 1.2 * k, *wr_depths) for k in range(3)])
    ev = []
    for k in range(3):
        s = 0.5 + 1.2 * k
        ev += [(s, s + 0.15, 1, 1), (s + 0.15 + double_gap, s + 0.3 + double_gap, 1, 1)]
    seg("double_blink", 4.0, ev)
    return samples


def test_fit_learns_per_eye_thresholds():
    left = Eye(blink_open=0.2, blink_closed=0.65, ear_open=0.30)    # weak blendshape on the left
    right = Eye(blink_open=0.03, blink_closed=0.95, ear_open=0.24)
    samples = training(left, right)
    th, rep = fit_thresholds(samples)
    assert rep["ok"], rep["tips"]
    assert rep["swap_lr"] is False
    for k in ("wink_left", "wink_right", "double_blink"):
        assert rep["gestures"][k]["ok"] and rep["gestures"][k]["count"] == 3
        assert rep["gestures"][k]["margin"] > 0
    assert rep["gestures"]["wink_left"]["other_eye_margin"] > 0
    assert th.ear_open_l == pytest.approx(0.30, abs=1e-3)
    assert th.ear_open_r == pytest.approx(0.24, abs=1e-3)
    ol, orr = rep["eyes"]["l"]["open_level"], rep["eyes"]["r"]["open_level"]
    assert ol > orr                                               # left rests higher
    for c, o in (("l", ol), ("r", orr)):
        e = rep["eyes"][c]
        assert o < e["open"] < e["closed"] < min(e["wink_level"], e["blink_level"])
    assert th.closed_l == rep["eyes"]["l"]["closed"] and th.open_r == rep["eyes"]["r"]["open"]
    assert rep["tips"] == []


def test_fit_auto_detects_swapped_channels():
    samples = training(swap_channels=True)
    th, rep = fit_thresholds(samples)
    assert th.swap_lr is True and rep["swap_lr"] is True
    assert rep["ok"], rep["tips"]
    # and the fitted recogniser maps the person's left wink to a left click
    fired, _ = run([(t, e) for lab, t, e in samples if lab == "wink_left"], th)
    assert [g for _, g in fired] == [Gesture.LEFT_CLICK] * 3


def test_fit_raises_threshold_for_strong_sympathetic_closure():
    # the right eye closes 45 % during a left wink: still learnable
    samples = training(wl_depths=(1.0, 0.45))
    th, rep = fit_thresholds(samples)
    assert rep["gestures"]["wink_left"]["ok"], rep["tips"]
    assert rep["ok"]


def test_fit_bad_right_wink_reports_tip():
    # the user can't wink the right eye: both eyes shut every time
    samples = training(wr_depths=(0.9, 1.0))
    th, rep = fit_thresholds(samples)
    g = rep["gestures"]["wink_right"]
    assert g["ok"] is False and g["count"] == 0
    assert rep["ok"] is False
    assert any("right wink also closed your left eye" in s for s in rep["tips"])
    assert rep["gestures"]["wink_left"]["ok"] and rep["gestures"]["double_blink"]["ok"]


def test_fit_slow_double_blinks_report_tip():
    samples = training(double_gap=0.5)
    _th, rep = fit_thresholds(samples)
    assert rep["gestures"]["double_blink"]["ok"] is False
    assert any("Blink twice faster" in s for s in rep["tips"])


def test_fit_flat_data_falls_back_to_defaults():
    flat = [(lab, i * DT, EyeSignals(0.28, 0.28, 0.05, 0.05))
            for i, lab in enumerate(["open"] * 60 + ["wink_left"] * 60 + ["wink_right"] * 60
                                    + ["double_blink"] * 60)]
    th, rep = fit_thresholds(flat)
    d = GestureThresholds.default()
    assert (th.closed_l, th.closed_r, th.open_l, th.open_r) == (d.closed_l, d.closed_r, d.open_l, d.open_r)
    assert rep["ok"] is False and rep["eyes"]["l"]["fallback"] and rep["eyes"]["r"]["fallback"]
    assert len(rep["tips"]) >= 3


def test_fit_empty_returns_defaults():
    th, rep = fit_thresholds([])
    assert th == GestureThresholds.default()
    assert rep["ok"] is False and rep["tips"]
