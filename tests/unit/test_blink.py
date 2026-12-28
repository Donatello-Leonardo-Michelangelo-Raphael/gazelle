"""TC-BLK-*: blink guard (eyetracker/model/blink.py)."""
import pytest

from eyetracker.model.blink import MAX_HOLD_S, MIN_HISTORY, REOPEN_FRAMES, BlinkGuard

DT = 1 / 30


def _feed(g, values, t0=0.0):
    return [g.update(v, t0 + i * DT) for i, v in enumerate(values)]


def test_tc_blk_01_relative_dip_starts_and_reopening_ends_a_blink():
    """TC-BLK-01: openness < 0.75 × the rolling median starts a blink (just_started once); it ends after
    REOPEN_FRAMES frames ≥ 0.85 × median; nothing happens before MIN_HISTORY frames."""
    g = BlinkGuard()
    assert not any(b for b, _ in _feed(g, [0.10] * (MIN_HISTORY - 1)))     # too little history: inactive
    g.reset()
    _feed(g, [0.26] * 30)
    out = _feed(g, [0.18, 0.13, 0.14, 0.20] + [0.25] * (REOPEN_FRAMES + 1), t0=1.0)
    assert out[0] == (True, True) and all(b and not s for b, s in out[1:4 + REOPEN_FRAMES - 1])
    assert out[-1] == (False, False) and g.blinks == 1


def test_tc_blk_02_small_lid_drop_and_noise_are_not_blinks():
    """TC-BLK-02: looking down (0.9 × median) and frame noise never trigger."""
    g = BlinkGuard()
    _feed(g, [0.26, 0.25, 0.27] * 10)
    assert not any(b for b, _ in _feed(g, [0.235, 0.24, 0.23] * 20, t0=1.0)) and g.blinks == 0


def test_tc_blk_03_long_closure_is_released_and_no_face_ends_it():
    """TC-BLK-03: held longer than MAX_HOLD_S → released (not a blink: squint / eyes closed) and not
    re-armed until the eyes open; losing the face ends a blink at once."""
    g = BlinkGuard()
    _feed(g, [0.26] * 30)
    n = int(MAX_HOLD_S / DT) + 3
    out = _feed(g, [0.12] * n, t0=1.0)
    assert out[0][0] and not out[-1][0]
    assert not g.update(0.12, 1.0 + n * DT)[0]                          # still closed: no new blink
    g2 = BlinkGuard()
    _feed(g2, [0.26] * 30)
    assert g2.update(0.1, 1.0)[0] and g2.update(None, 1.03) == (False, False)
