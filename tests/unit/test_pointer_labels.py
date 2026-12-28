"""TC-PTR-*: weak gaze labels from the mouse pointer (clicks, movement ends, slow motion / drags).

All streams are synthetic and deterministic: gaze samples at 30 Hz, pointer moves at 125 Hz.
"""
import math

import numpy as np
import pytest

pytest.importorskip("eyetracker.recording.pointer_labels", reason="pointer labels not implemented yet")
from eyetracker.model.corrector import GazeCorrector  # noqa: E402
from eyetracker.recording import pointer_labels as pl  # noqa: E402
from eyetracker.recording.pointer_labels import PointerLabeler  # noqa: E402

W, H, PPD = 1536, 864, 46.8
FPS, MOUSE_HZ = 30.0, 125.0


def min_jerk(t0, dur, p0, p1):
    """Pointer path of a natural pointing movement (minimum-jerk profile), as (t, x, y) events."""
    out = []
    n = int(dur * MOUSE_HZ)
    for i in range(1, n + 1):
        s = i / n
        f = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        out.append((t0 + s * dur, p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1])))
    return out


def line(t0, dur, p0, p1):
    """Constant-speed motion (drag / tracing)."""
    n = int(dur * MOUSE_HZ)
    return [(t0 + i / MOUSE_HZ, p0[0] + (p1[0] - p0[0]) * i / n, p0[1] + (p1[1] - p0[1]) * i / n)
            for i in range(1, n + 1)]


def simulate(lab, t_end, moves=(), keys=(), buttons=(), clicks=(), gaze=lambda t: (500.0, 400.0),
             ear=lambda t: 0.3, on_screen=lambda t: True, usable=lambda t: True):
    """Feed one merged, time-ordered event stream; return (weak labels, click labels).

    Gaze samples carry features [t, gx, gy] and raw0 = the gaze point, so tests can see which
    samples formed a label and where the 'true' gaze was."""
    ev = [(t, 1, ("move", x, y)) for t, x, y in moves]
    ev += [(t, 1, ("key",)) for t in keys]
    ev += [(t, 1, ("button", p)) for t, p in buttons]
    ev += [(t, 2, ("click", x, y)) for t, x, y in clicks]
    ev += [(i / FPS, 0, ("sample",)) for i in range(int(t_end * FPS))]
    ev.sort(key=lambda e: (e[0], e[1]))
    weak, clicked = [], []
    for t, _, e in ev:
        if e[0] == "move":
            lab.on_move(t, e[1], e[2])
        elif e[0] == "key":
            lab.on_key(t)
        elif e[0] == "button":
            lab.on_button(t, e[1])
        elif e[0] == "click":
            c = lab.label_click(t, (e[1], e[2]))
            if c is not None:
                clicked.append(c)
        else:
            g = gaze(t)
            lab.add(t, np.array([t, g[0], g[1]]), g, usable(t), ear=ear(t), on_screen=on_screen(t))
            weak.extend(lab.poll(t))
    return weak, clicked


def pointing(t0=1.0, p0=(200.0, 400.0), p1=(900.0, 300.0), dur=0.40):
    """A pointing movement p0 → p1 starting at t0; the eyes jump to the target 150 ms after t0."""
    moves = [(t0 - 0.5, *p0)] + min_jerk(t0, dur, p0, p1)
    gaze = (lambda t: p0 if t < t0 + 0.15 else p1)
    return moves, gaze, t0 + dur


def test_tc_ptr_01_pointing_movement_end_is_labelled_with_the_final_cursor():
    """TC-PTR-01: a pointing movement that stops gives ONE move_end label at the stop position, from the
    gaze in the last 250 ms of the movement through 200 ms of dwell; the idle dwell after it gives none."""
    moves, gaze, t_stop = pointing()
    weak, _ = simulate(PointerLabeler(), 4.0, moves=moves, gaze=gaze)
    assert [w.kind for w in weak] == ["move_end"]
    w = weak[0]
    assert w.target == pytest.approx((900.0, 300.0))
    assert w.t == pytest.approx(t_stop, abs=0.01) and w.weight == pl.WEIGHTS["move_end"]
    t_used = w.features[0]                                  # median sample time of the window
    assert t_stop - pl.MOVE_END_PRE_S <= t_used <= t_stop + pl.MOVE_END_DWELL_S
    assert 10 <= w.n <= 15                                   # ≈ 0.45 s × 30 fps
    assert w.pred == pytest.approx((900.0, 300.0))           # the eyes were already on the target


def test_tc_ptr_02_fast_mid_movement_and_small_moves_are_not_labelled():
    """TC-PTR-02: no labels from the fast middle of a movement (no stop), from short nudges (< 100 px)
    or from slow-peaked moves that are not pointing movements."""
    # a long, fast sweep that never stops inside the run
    moves = [(0.5, 100.0, 400.0)] + line(1.0, 2.0, (100.0, 400.0), (1500.0, 400.0))    # 700 px/s, still moving
    weak, _ = simulate(PointerLabeler(), 2.9, moves=moves)
    assert weak == []
    # a 60-px nudge
    moves = [(0.5, 500.0, 400.0)] + min_jerk(1.0, 0.15, (500.0, 400.0), (560.0, 400.0))
    weak, _ = simulate(PointerLabeler(), 3.0, moves=moves)
    assert not [w for w in weak if w.kind == "move_end"]


def test_tc_ptr_03_slow_drag_labels_follow_the_cursor_with_lag():
    """TC-PTR-03: a slow drag (button held, 150 px/s) gives a drag label per 150 ms window whose target is
    the cursor SLOW_CURSOR_OFFSET_S after each gaze sample; the same motion without a button is 'slow'."""
    p0, p1 = (300.0, 500.0), (600.0, 500.0)
    moves = [(0.5, *p0)] + line(1.0, 2.0, p0, p1)                         # 150 px/s for 2 s
    cursor = lambda t: (p0[0] + 150.0 * min(max(t - 1.0, 0), 2.0), 500.0)   # noqa: E731
    weak, _ = simulate(PointerLabeler(), 4.0, moves=moves, buttons=[(0.9, True), (3.1, False)], gaze=cursor)
    drags = [w for w in weak if w.kind == "drag"]
    assert len(drags) >= 8 and all(w.weight == pl.WEIGHTS["drag"] for w in drags)
    for w in drags:
        t_mid = w.features[0]
        assert w.target[0] == pytest.approx(cursor(t_mid + pl.SLOW_CURSOR_OFFSET_S)[0], abs=12)
        assert math.dist(w.target, w.pred) < 20                  # gaze follows the cursor
    assert all(abs(b.t - a.t) >= pl.SLOW_WINDOW_S - 1e-9 for a, b in zip(drags, drags[1:]))   # no overlap
    weak, _ = simulate(PointerLabeler(), 4.0, moves=moves, gaze=cursor)
    assert {w.kind for w in weak} == {"slow"}


def test_tc_ptr_04_typing_suppresses_weak_labels():
    """TC-PTR-04: key activity within KEY_QUIET_S of a window → no weak label; earlier typing is fine.
    Only the key TIME is ever passed in."""
    moves, gaze, t_stop = pointing(t0=2.0)
    weak, _ = simulate(PointerLabeler(), 5.0, moves=moves, gaze=gaze, keys=[t_stop - 0.4])
    assert weak == []
    weak, _ = simulate(PointerLabeler(), 5.0, moves=moves, gaze=gaze, keys=[0.2])
    assert [w.kind for w in weak] == ["move_end"]


def test_tc_ptr_05_off_screen_blink_and_no_face_samples_are_excluded():
    """TC-PTR-05: weak labels use only on-screen, usable, non-blink samples; a window that is mostly
    unusable gives no label."""
    moves, gaze, t_stop = pointing()
    weak, _ = simulate(PointerLabeler(), 4.0, moves=moves, gaze=gaze, on_screen=lambda t: False)
    assert weak == []
    weak, _ = simulate(PointerLabeler(), 4.0, moves=moves, gaze=gaze, usable=lambda t: t < t_stop - 0.3)
    assert weak == []
    blink = lambda t: 0.05 if t_stop - 0.1 <= t <= t_stop + 0.05 else 0.3    # noqa: E731 - a 150 ms blink
    weak, _ = simulate(PointerLabeler(), 4.0, moves=moves, gaze=gaze, ear=blink)
    assert len(weak) == 1 and weak[0].n <= 10                               # blink frames dropped
    t_samples = np.arange(0, 4.0, 1 / FPS)
    n_blink = int(np.sum((t_samples >= t_stop - 0.1) & (t_samples <= t_stop + 0.05)))
    assert n_blink >= 4


def test_tc_ptr_06_corrector_gate_marks_implausible_labels():
    """TC-PTR-06: weak labels farther from the prediction than the GazeCorrector's gate are flagged
    accepted=False (same gate as clicks: 10° from raw while warming up)."""
    c = GazeCorrector(W, H, PPD)
    moves, _, _ = pointing()
    near = lambda t: (880.0, 320.0)                                       # noqa: E731
    far = lambda t: (200.0, 800.0)                                        # noqa: E731 - ≈ 17° away
    weak, _ = simulate(PointerLabeler(gate=c.would_accept), 4.0, moves=moves, gaze=near)
    assert len(weak) == 1 and weak[0].accepted
    weak, _ = simulate(PointerLabeler(gate=c.would_accept), 4.0, moves=moves, gaze=far)
    assert len(weak) == 1 and not weak[0].accepted
    assert c.n_accepted == 0                                              # gating never trains the corrector


def test_tc_ptr_07_click_supersedes_movement_end():
    """TC-PTR-07: a click right after a pointing movement gives a click label (weight 1) and no
    duplicate move_end label."""
    moves, gaze, t_stop = pointing()
    weak, clicks = simulate(PointerLabeler(), 4.0, moves=moves, gaze=gaze, clicks=[(t_stop + 0.12, 900.0, 300.0)])
    assert weak == []
    assert len(clicks) == 1 and clicks[0].kind == "click" and clicks[0].weight == 1.0
    assert clicks[0].click == clicks[0].target == (900.0, 300.0)


def test_tc_ptr_08_idle_pointer_and_off_bounds_give_nothing():
    """TC-PTR-08: a resting pointer (long dwell) never labels; a stop outside the tracked screen is dropped."""
    weak, _ = simulate(PointerLabeler(), 5.0, moves=[(0.2, 700.0, 400.0)])
    assert weak == []
    moves, gaze, _ = pointing(p1=(1800.0, 300.0))                       # ends on another monitor
    weak, _ = simulate(PointerLabeler(bounds=(0, 0, W, H)), 4.0, moves=moves, gaze=gaze)
    assert weak == []


def test_tc_ptr_09_dwell_must_last():
    """TC-PTR-09: if the pointer leaves the stop position before MIN_DWELL_S, there's no move_end label."""
    moves, gaze, t_stop = pointing()
    moves = moves + [(t_stop + 0.06, 960.0, 300.0)]                     # moves on 60 ms after stopping
    weak, _ = simulate(PointerLabeler(), 4.0, moves=moves, gaze=gaze)
    assert not [w for w in weak if w.kind == "move_end" and w.target == pytest.approx((900.0, 300.0))]


def test_tc_ptr_10_keeps_click_collector_api():
    """TC-PTR-10: PointerLabeler is a drop-in ClickCollector (add / label / clear, 300–50 ms window)."""
    c = PointerLabeler()
    for i in range(40):
        t = i / 30
        in_window = 1.30 - 0.300 <= t <= 1.30 - 0.050
        c.add(t, np.array([t]), (1000.0 if in_window else 0.0, 500.0), True)
    s = c.label(1.30, (1000.0, 500.0))
    assert s is not None and s.pred == pytest.approx((1000.0, 500.0)) and 6 <= s.n <= 9
    c.clear()
    assert c.label(1.30, (1000.0, 500.0)) is None


def test_tc_ptr_11_deterministic_and_constants_documented():
    """TC-PTR-11: the same stream gives identical labels; weights rank click > move_end > drag > slow."""
    moves, gaze, _ = pointing()
    a, _ = simulate(PointerLabeler(), 4.0, moves=moves, gaze=gaze)
    b, _ = simulate(PointerLabeler(), 4.0, moves=moves, gaze=gaze)
    assert [(x.t, x.target, x.n) for x in a] == [(x.t, x.target, x.n) for x in b]
    w = pl.WEIGHTS
    assert w["click"] > w["move_end"] > w["drag"] > w["slow"] > 0
    assert pl.SLOW_MAX_SPEED_PX_S < pl.POINTING_PEAK_SPEED_PX_S
