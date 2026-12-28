"""DwellDetector + latch_radius_px (control/dwell.py)."""
import math

import numpy as np
import pytest

from eyetracker.control.dwell import DwellDetector, latch_radius_px
from eyetracker.model.filters import DEFAULT_NOISE_PX

FPS = 30.0


def feed(d, pts, t0=0.0, fps=FPS):
    """Feed points at `fps`; return [(t, progress, fired)]."""
    out = []
    for i, (x, y) in enumerate(pts):
        t = t0 + i / fps
        p, f = d.update(x, y, t)
        out.append((t, p, f))
    return out


def fire_times(out):
    return [t for t, _, f in out if f is not None]


# ------------------------------------------------------------------ latch_radius_px
@pytest.mark.parametrize("noise, expected", [(10, 30), (20, 60), (5, 25), (50, 120), (1, 25), (400, 120)])
def test_radius_is_3_sigma_clamped(noise, expected):
    assert latch_radius_px(noise) == pytest.approx(expected)


def test_radius_pair_uses_mean_and_custom_params():
    assert latch_radius_px((10, 20)) == pytest.approx(45)
    assert latch_radius_px(10, mult=2.0, lo=5, hi=200) == pytest.approx(20)


@pytest.mark.parametrize("bad", [None, float("nan"), 0.0, -3.0, (float("nan"), float("inf"))])
def test_radius_falls_back_to_default_noise(bad):
    assert latch_radius_px(bad) == pytest.approx(min(max(3 * DEFAULT_NOISE_PX, 25), 120))


# ------------------------------------------------------------------ dwell
def test_fires_at_half_a_second_at_centroid():
    d = DwellDetector(40, dwell_s=0.5)
    out = feed(d, [(500, 300)] * 30)
    ft = fire_times(out)
    assert len(ft) == 1
    assert ft[0] == pytest.approx(0.5, abs=1.5 / FPS)
    fired = next(f for _, _, f in out if f is not None)
    assert fired == pytest.approx((500, 300))


def test_progress_rises_monotonically_then_zero_after_fire():
    d = DwellDetector(40)
    out = feed(d, [(100, 100)] * 25)
    prog_before = [p for t, p, f in out if t < 0.5 - 1e-6]
    assert prog_before == sorted(prog_before)
    assert prog_before[0] == 0.0 and prog_before[-1] > 0.9
    i = next(k for k, (_, _, f) in enumerate(out) if f is not None)
    assert out[i][1] == 1.0
    assert all(p == 0.0 for _, p, _ in out[i + 1:])


def test_jitter_within_radius_still_fires():
    rng = np.random.default_rng(0)
    d = DwellDetector(40)
    pts = [(800 + dx, 400 + dy) for dx, dy in rng.normal(0, 8, size=(30, 2))]
    out = feed(d, pts)
    ft = fire_times(out)
    assert len(ft) == 1 and ft[0] <= 0.5 + 2 / FPS
    fx, fy = next(f for _, _, f in out if f is not None)
    assert math.hypot(fx - 800, fy - 400) < 10           # the running centroid, not the last sample


def test_jump_restarts_dwell():
    d = DwellDetector(40)
    pts = [(100, 100)] * 9 + [(300, 100)] * 30            # jump at 0.3 s
    out = feed(d, pts)
    ft = fire_times(out)
    assert len(ft) == 1
    assert ft[0] == pytest.approx(9 / FPS + 0.5, abs=1.5 / FPS)
    assert next(f for _, _, f in out if f is not None) == pytest.approx((300, 100))


def test_no_double_fire_while_staying():
    d = DwellDetector(40)
    assert len(fire_times(feed(d, [(100, 100)] * 90))) == 1   # 3 s on the same spot → one fire


def test_rearms_after_moving_away_and_back():
    d = DwellDetector(40)
    pts = [(100, 100)] * 20 + [(400, 400)] * 20 + [(100, 100)] * 20
    assert len(fire_times(feed(d, pts))) == 3


def test_small_drift_after_fire_does_not_refire():
    d = DwellDetector(40)
    pts = [(100, 100)] * 20 + [(100 + 30, 100)] * 40      # within R of the fire point
    assert len(fire_times(feed(d, pts))) == 1


def test_gaps_are_not_counted():
    d = DwellDetector(40, dwell_s=0.5, max_gap_s=0.2)
    d.update(100, 100, 0.0)
    d.update(100, 100, 0.1)
    p, f = d.update(100, 100, 0.9)                         # 0.8 s gap (e.g. a blink hold): not counted
    assert f is None and p == pytest.approx(0.2)


def test_freeze_ignores_updates_and_paused_time():
    d = DwellDetector(40)
    feed(d, [(100, 100)] * 9)                              # ≈0.27 s
    p0 = d.progress
    d.freeze()
    assert d.update(900, 900, 0.30) == (p0, None)          # ignored: no restart
    assert d.update(100, 100, 0.31) == (p0, None)
    d.unfreeze()
    p, f = d.update(100, 100, 0.40)                        # first sample after unfreeze adds no time
    assert p == pytest.approx(p0) and f is None
    out = feed(d, [(100, 100)] * 20, t0=0.40 + 1 / FPS)
    assert len(fire_times(out)) == 1
    assert d.anchor == pytest.approx((100, 100))


def test_reset_and_set_radius():
    d = DwellDetector(20)
    d.update(100, 100, 0.0)
    d.set_radius(60)                                      # no restart
    assert d.radius_px == 60
    d.update(140, 100, 0.03)                               # 40 px: inside the new radius
    assert d.anchor == pytest.approx((120, 100))
    d.reset()
    assert d.anchor is None and d.progress == 0.0 and not d.fired


def test_non_finite_samples_are_ignored():
    d = DwellDetector(40)
    d.update(100, 100, 0.0)
    assert d.update(float("nan"), 100, 0.03)[1] is None
    assert d.anchor == pytest.approx((100, 100))
