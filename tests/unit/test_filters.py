"""TC-FIL-*: smoothing (One-Euro, Kalman) and outlier rejection.

"""
import numpy as np
import pytest

pytest.importorskip("eyetracker.model.filters", reason="filters not implemented yet")
from eyetracker.model.filters import (  # noqa: E402
    KalmanPointFilter, NullFilter, OneEuroFilter, OneEuroPointFilter, OutlierRejector, make_filter,
)

FPS = 30.0


def stationary(n=600, sigma=20.0, seed=0):
    rng = np.random.default_rng(seed)
    return 500 + rng.normal(0, sigma, n)


def run_1d(f, xs):
    return np.array([f(x, i / FPS) for i, x in enumerate(xs)])


def run_2d(f, pts):
    return np.array([f.filter(x, y, i / FPS) for i, (x, y) in enumerate(pts)])


# ----------------------------------------------------------------------------- One-Euro
def test_tc_fil_01_one_euro_reduces_jitter():
    """TC-FIL-01: default One-Euro cuts jitter variance on a fixated gaze by > 70%."""
    xs = stationary()
    out = run_1d(OneEuroFilter(), xs)
    assert 1 - out[30:].var() / xs[30:].var() > 0.70


def test_tc_fil_02_one_euro_follows_saccade_quickly():
    """TC-FIL-02: a 500 px jump is followed to 90% within 6 frames (≈ 200 ms)."""
    f = OneEuroFilter()
    for i in range(30):
        f(500.0, i / FPS)
    outs = [f(1000.0, (30 + k) / FPS) for k in range(10)]
    frames = next(k + 1 for k, y in enumerate(outs) if y >= 950)
    assert frames <= 6


def test_tc_fil_03_first_sample_passes_through():
    """TC-FIL-03: no history -> output == input (no slide-in from 0)."""
    assert OneEuroFilter()(1234.0, 0.0) == 1234.0


def test_tc_fil_04_reset_forgets_history():
    """TC-FIL-04: after reset the next sample passes through unchanged."""
    f = OneEuroFilter()
    run_1d(f, stationary(50))
    f.reset()
    assert f(42.0, 10.0) == 42.0


def test_tc_fil_05_handles_irregular_and_duplicate_timestamps():
    """TC-FIL-05: dropped frames / identical timestamps never produce NaN or inf."""
    f = OneEuroFilter()
    ts = [0, 0.033, 0.033, 0.2, 0.21, 1.5]
    outs = [f(500 + 10 * i, t) for i, t in enumerate(ts)]
    assert np.all(np.isfinite(outs))


def test_tc_fil_06_stronger_smoothing_means_less_jitter():
    """TC-FIL-06: make_filter strength 0.9 smooths more than 0.1 (slider works as labelled)."""
    pts = np.column_stack([stationary(seed=1), stationary(seed=2)])
    weak = run_2d(make_filter("one_euro", 0.1), pts)[30:, 0].var()
    strong = run_2d(make_filter("one_euro", 0.9), pts)[30:, 0].var()
    assert strong < weak


# ----------------------------------------------------------------------------- 2-D filters
def test_tc_fil_07_point_filter_filters_both_axes():
    """TC-FIL-07: OneEuroPointFilter smooths x and y independently."""
    pts = np.column_stack([stationary(seed=3), 300 + stationary(seed=4) - 500])
    out = run_2d(OneEuroPointFilter(), pts)
    assert out[30:, 0].var() < 0.3 * pts[30:, 0].var()
    assert out[30:, 1].var() < 0.3 * pts[30:, 1].var()


def test_tc_fil_08_kalman_reduces_jitter_and_tracks():
    """TC-FIL-08: Kalman option: > 50% jitter reduction and converges after a jump."""
    pts = np.column_stack([stationary(seed=5), stationary(seed=6)])
    k = KalmanPointFilter()
    out = run_2d(k, pts)
    assert out[30:, 0].var() < 0.5 * pts[30:, 0].var()
    jump = [k.filter(1200.0, 700.0, (600 + i) / FPS) for i in range(30)]
    assert abs(jump[-1][0] - 1200) < 30 and abs(jump[-1][1] - 700) < 30


def test_tc_fil_09_null_filter_is_identity():
    """TC-FIL-09: 'none' smoothing returns inputs unchanged (debug mode)."""
    f = NullFilter()
    assert f.filter(12.5, 99.0, 0.0) == (12.5, 99.0)


@pytest.mark.parametrize("kind,cls", [("one_euro", OneEuroPointFilter), ("kalman", KalmanPointFilter),
                                      ("none", NullFilter)])
def test_tc_fil_10_make_filter_factory(kind, cls):
    """TC-FIL-10: make_filter returns the right type for each config value."""
    assert isinstance(make_filter(kind), cls)


def test_tc_fil_11_make_filter_rejects_unknown():
    """TC-FIL-11: unknown smoothing kind -> ValueError."""
    with pytest.raises(ValueError):
        make_filter("butterworth")


# ----------------------------------------------------------------------------- outlier rejection
def test_tc_fil_12_single_spike_is_rejected():
    """TC-FIL-12: one wild frame (> max_jump_px away) is dropped; the next normal frame is used."""
    r = OutlierRejector(max_jump_px=300, confirm_frames=2)
    assert r.accept(500, 500) == (True, False)
    assert r.accept(510, 505) == (True, False)
    assert r.accept(1700, 900) == (False, False)      # spike
    assert r.accept(512, 503) == (True, False)        # back to normal


def test_tc_fil_13_sustained_jump_is_a_saccade():
    """TC-FIL-13: a big jump that persists for confirm_frames is accepted and resets the filter."""
    r = OutlierRejector(max_jump_px=300, confirm_frames=2)
    r.accept(500, 500)
    assert r.accept(1500, 600) == (False, False)      # 1st frame at the new place: wait
    assert r.accept(1505, 598) == (True, True)        # confirmed -> accept + reset smoothing
    assert r.accept(1510, 602) == (True, False)


def test_tc_fil_14_rejector_reset():
    """TC-FIL-14: after reset the first point is always accepted."""
    r = OutlierRejector()
    r.accept(0, 0)
    r.reset()
    assert r.accept(1900, 1000) == (True, False)


# ----------------------------------------------------------------------------- fixation-aware filter (v2.2)
from eyetracker.model.filters import FixationFilter, fixation_params  # noqa: E402
from eyetracker.tools import filter_eval as fe  # noqa: E402

PPD = fe.PX_PER_DEG                      # 46.8 px/deg
SIG = 0.9 * PPD                          # real per-axis fixation noise : ~42 px
NOISE = (SIG, SIG)
FPS15 = 15.0


def fix_factory(strength=0.5, **kw):
    return lambda nz: FixationFilter(noise_px=nz, **{**fixation_params(strength), **kw})


def feed(f, pts, fps=FPS15, t0=0.0):
    return np.array([f.filter(x, y, t0 + i / fps) for i, (x, y) in enumerate(pts)])


def test_tc_fil_15_fixation_first_sample_and_reset():
    """TC-FIL-15: FixationFilter passes the first sample through; reset() forgets the position
    (next sample passes through) but keeps the learned noise level."""
    f = FixationFilter(noise_px=NOISE)
    assert f.filter(321.0, 123.0, 0.0) == (321.0, 123.0)
    rng = np.random.default_rng(0)
    feed(f, 500 + rng.normal(0, 2 * SIG, (300, 2)), t0=0.1)        # noisier than the prior
    learned = f.noise.copy()
    assert np.all(learned > 1.3 * SIG)
    f.reset()
    assert f.filter(42.0, 24.0, 100.0) == (42.0, 24.0)
    np.testing.assert_array_equal(f.noise, learned)


def test_tc_fil_16_fixation_cuts_jitter_far_more_than_kalman_and_one_euro():
    """TC-FIL-16: steady fixation, σ = 0.9°/axis at 15 fps: jitter < 35% of raw and clearly below
    Kalman and One-Euro at the same strength (0.5)."""
    raw = fe.fixation_jitter(lambda nz: make_filter("none"))
    fix = fe.fixation_jitter(fix_factory(0.5))
    kal = fe.fixation_jitter(lambda nz: make_filter("kalman", 0.5, noise_px=nz))
    eur = fe.fixation_jitter(lambda nz: make_filter("one_euro", 0.5))
    assert fix < 0.35 * raw
    assert fix < 0.75 * kal and fix < 0.6 * eur


@pytest.mark.parametrize("amp", [3.0, 10.0])
def test_tc_fil_17_saccades_followed_within_two_frames(amp):
    """TC-FIL-17: 3° and 10° saccades (noisy, trial-averaged, through the OutlierRejector like the app):
    within 1° of the new target by frame 2 and within 0.5° by frame 3, no overshoot > 0.2°."""
    r = fe.step_response(fix_factory(0.5), amp, trials=120)
    assert r.latency_1deg is not None and r.latency_1deg <= 2
    assert r.latency_half is not None and r.latency_half <= 3
    assert r.overshoot_deg < 0.2


def test_tc_fil_18_small_shift_followed_within_four_frames():
    """TC-FIL-18: a 1° shift (≈ 1 σ of the noise) is within 0.5° by frame 4 at the default strength."""
    r = fe.step_response(fix_factory(0.5), 1.0, trials=200)
    assert r.latency_half is not None and r.latency_half <= 4
    assert r.overshoot_deg < 0.2


def test_tc_fil_19_big_jump_snaps_noise_free():
    """TC-FIL-19: an unmistakable jump (> jump_sigma σ) is taken as soon as `confirm_frames` samples
    agree (default 2: the 2nd sample at the new place is the output; with 1: the very first);
    a 1.5 σ step is instead approached gradually."""
    far = (500.0 + 10 * SIG, 500.0)
    f = FixationFilter(noise_px=NOISE)
    feed(f, [(500.0, 500.0)] * 20)
    assert f.filter(*far, 20 / FPS15)[0] < 500.0 + 3 * SIG          # 1st frame: could be a glitch
    assert f.filter(*far, 21 / FPS15) == pytest.approx(far)
    f1 = FixationFilter(noise_px=NOISE, confirm_frames=1)
    feed(f1, [(500.0, 500.0)] * 20)
    assert f1.filter(*far, 20 / FPS15) == pytest.approx(far)
    g = FixationFilter(noise_px=NOISE)
    feed(g, [(500.0, 500.0)] * 20)
    x, _ = g.filter(500.0 + 1.5 * SIG, 500.0, 20 / FPS15)
    assert 500.0 < x < 500.0 + 0.5 * SIG


def test_tc_fil_20_single_wild_sample_does_not_switch():
    """TC-FIL-20: one wild sample (4 σ, or even 10 σ -- a glitch) neither triggers a saccade nor drags the
    estimate more than one EMA step; the next normal sample pulls it back."""
    f = FixationFilter(noise_px=NOISE)
    feed(f, [(500.0, 500.0)] * 30)
    x1, _ = f.filter(500.0 + 4 * SIG, 500.0, 30 / FPS15)
    x2, _ = f.filter(500.0, 500.0, 31 / FPS15)
    assert f.switches == 0
    assert x1 - 500.0 < 4 * SIG / 5 and x2 < x1
    y1 = f.filter(500.0, 500.0 + 10 * SIG, 32 / FPS15)[1]
    f.filter(500.0, 500.0, 33 / FPS15)
    assert f.switches == 0 and y1 - 500.0 < 10 * SIG / 5


def test_tc_fil_21_per_axis_noise_model():
    """TC-FIL-21: thresholds use σx and σy separately: a 100 px move is a saccade along the quiet axis
    (σy = 15 px) but just noise along the noisy one (σx = 60 px)."""
    f = FixationFilter(noise_px=(60.0, 15.0))
    feed(f, [(500.0, 500.0)] * 20)
    f.filter(500.0, 600.0, 20 / FPS15)
    assert f.filter(500.0, 600.0, 21 / FPS15)[1] == pytest.approx(600.0)
    g = FixationFilter(noise_px=(60.0, 15.0))
    feed(g, [(500.0, 500.0)] * 20)
    g.filter(600.0, 500.0, 20 / FPS15)
    assert g.filter(600.0, 500.0, 21 / FPS15)[0] < 560.0 and g.switches == 0


def test_tc_fil_22_smooth_pursuit_is_followed():
    """TC-FIL-22: a target moving at 10 and 20 °/s is tracked within 0.8° on average (raw noise ≈ 1.15°),
    comparable to the constant-velocity Kalman, and much better than without the trend detector."""
    for v in (10.0, 20.0):
        fix = fe.pursuit_error(fix_factory(0.5), v)
        kal = fe.pursuit_error(lambda nz: make_filter("kalman", 0.5, noise_px=nz), v)
        no_trend = fe.pursuit_error(fix_factory(0.5, trend_window=0), v)
        assert fix < 0.8 and fix < 1.25 * kal and fix < 0.75 * no_trend


def test_tc_fil_23_few_false_saccades_in_a_still_fixation():
    """TC-FIL-23: pure noise at the modelled σ yields < 2 false saccade detections per minute."""
    assert fe.false_switch_rate(0.5, seconds=300.0) < 2.0


def test_tc_fil_24_strength_slider_trades_jitter_for_latency():
    """TC-FIL-24: higher strength -> less jitter but slower to follow a 1° shift (the slider works as labelled)."""
    jit = [fe.fixation_jitter(fix_factory(s), trials=20) for s in (0.0, 0.5, 1.0)]
    assert jit[0] > jit[1] > jit[2]
    lat = [fe.step_response(fix_factory(s), 1.0, trials=100).latency_half for s in (0.0, 1.0)]
    assert lat[0] < lat[1]
    assert fixation_params(0.0)["window_s"] < fixation_params(1.0)["window_s"]


def test_tc_fil_25_fixation_handles_gaps_and_odd_timestamps():
    """TC-FIL-25: duplicate / backwards / irregular timestamps never give NaN; after a > 0.5 s gap the old
    mean is trusted less, so a moderate shift seen after the gap is reached faster."""
    f = FixationFilter(noise_px=NOISE)
    ts = [0, 0.066, 0.066, 0.05, 0.2, 0.21, 1.5, 1.5]
    outs = [f.filter(500 + 10 * i, 400 - 5 * i, t) for i, t in enumerate(ts)]
    assert np.all(np.isfinite(outs))

    def after(gap):
        g = FixationFilter(noise_px=NOISE)
        feed(g, [(500.0, 500.0)] * 30)
        return g.filter(500.0 + 2 * SIG, 500.0, 29 / FPS15 + gap)[0]
    assert after(1.0) > after(1 / FPS15) + 0.2 * SIG


def test_tc_fil_26_make_filter_fixation_and_noise():
    """TC-FIL-26: make_filter('fixation', s, noise_px) builds a FixationFilter with that noise; the old
    (kind, strength) call still works for every kind; Kalman uses the measured noise as R (default (40 px)²)."""
    f = make_filter("fixation", 0.5, noise_px=(30.0, 20.0))
    assert isinstance(f, FixationFilter)
    np.testing.assert_allclose(f.noise0, [30.0, 20.0])
    np.testing.assert_allclose(make_filter("fixation").noise0, [40.0, 40.0])
    for kind in ("fixation", "one_euro", "kalman", "none"):
        make_filter(kind, 0.3).filter(1.0, 2.0, 0.0)
    assert KalmanPointFilter().r == pytest.approx(1600.0)
    k = make_filter("kalman", 0.5, noise_px=(30.0, 50.0))
    np.testing.assert_allclose(k.r, (900.0, 2500.0))
    bad = make_filter("fixation", 0.5, noise_px=(float("nan"), 0.0))
    assert np.all(np.isfinite(bad.noise0)) and np.all(bad.noise0 > 0)


def test_tc_fil_27_kalman_with_measured_noise_smooths_more():
    """TC-FIL-27: with R matched to the real ~40 px noise, Kalman jitters less than the old 20 px tuning."""
    old = fe.fixation_jitter(lambda nz: KalmanPointFilter(3000.0 * 10 ** -0.5, 400.0), trials=20)
    new = fe.fixation_jitter(lambda nz: make_filter("kalman", 0.5, noise_px=nz), trials=20)
    assert new < 0.9 * old
