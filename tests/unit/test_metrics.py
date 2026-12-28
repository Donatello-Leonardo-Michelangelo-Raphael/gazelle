"""TC-MET-*: accuracy / precision / data-loss maths used by the accuracy test and validation.

"""
import math

import pytest

pytest.importorskip("eyetracker.metrics", reason="metrics not implemented yet")
from eyetracker.metrics import compute_accuracy  # noqa: E402
from eyetracker.model.onscreen import GazeState  # noqa: E402
from eyetracker.pipeline import GazeSample  # noqa: E402

PPD = 58.3


def s(x, y, state=GazeState.ON_SCREEN, t=0.0):
    on = state is GazeState.ON_SCREEN
    return GazeSample(t=t, state=state, x=x if on else None, y=y if on else None,
                      direction=None, raw=(x, y) if on else None, features=None,
                      eye_openness=0.3, fps=30.0)


def test_tc_met_01_constant_offset_gives_exact_error():
    """TC-MET-01: every sample 30 px right & 40 px down -> accuracy 50 px, precision 0."""
    targets = [(500, 500), (1500, 800)]
    samples = [[s(530, 540)] * 10, [s(1530, 840)] * 10]
    r = compute_accuracy(targets, samples, PPD)
    assert r.mean_error_px == pytest.approx(50)
    assert r.mean_error_deg == pytest.approx(50 / PPD, rel=1e-3)
    assert r.precision_rms_px == pytest.approx(0)
    assert r.data_loss_pct == 0


def test_tc_met_02_precision_is_rms_spread():
    """TC-MET-02: samples at ±10 px around their mean -> RMS precision 10 px, accuracy 0."""
    r = compute_accuracy([(500, 500)], [[s(490, 500), s(510, 500), s(500, 490), s(500, 510)]], PPD)
    assert r.mean_error_px == pytest.approx(0, abs=1e-9)
    assert r.precision_rms_px == pytest.approx(10)


def test_tc_met_03_data_loss_counts_non_on_screen():
    """TC-MET-03: 2 of 10 samples off-screen / eyes closed -> 20% data loss, ignored for accuracy."""
    samples = [[s(500, 500)] * 8 + [s(0, 0, GazeState.EYES_CLOSED), s(0, 0, GazeState.OFF_SCREEN)]]
    r = compute_accuracy([(500, 500)], samples, PPD)
    assert r.data_loss_pct == pytest.approx(20)
    assert r.mean_error_px == pytest.approx(0)


def test_tc_met_04_target_without_valid_samples_is_excluded():
    """TC-MET-04: a target where you blinked throughout -> error None, not counted in the mean."""
    targets = [(500, 500), (1000, 500)]
    samples = [[s(510, 500)] * 5, [s(0, 0, GazeState.NO_FACE)] * 5]
    r = compute_accuracy(targets, samples, PPD)
    assert r.targets[1].error_px is None and r.targets[1].n_samples == 0
    assert r.mean_error_px == pytest.approx(10)
    assert r.data_loss_pct == pytest.approx(50)


def test_tc_met_05_per_target_details():
    """TC-MET-05: per-target mean gaze and error are reported (drawn as arrows on the results screen)."""
    r = compute_accuracy([(100, 100)], [[s(103, 104), s(103, 104)]], PPD)
    t = r.targets[0]
    assert t.mean_gaze == pytest.approx((103, 104))
    assert t.error_px == pytest.approx(5)
    assert t.n_samples == 2


def test_tc_met_06_mismatched_inputs_rejected():
    """TC-MET-06: targets and sample lists must have the same length."""
    with pytest.raises(ValueError):
        compute_accuracy([(1, 1), (2, 2)], [[s(1, 1)]], PPD)


def test_tc_met_07_degrees_use_visual_angle():
    """TC-MET-07: degree figure equals error_px / px_per_degree for small angles."""
    r = compute_accuracy([(0, 0)], [[s(3 * PPD, 0)]], PPD)
    assert r.mean_error_deg == pytest.approx(3.0, rel=1e-2)
    assert not math.isnan(r.mean_error_deg)
