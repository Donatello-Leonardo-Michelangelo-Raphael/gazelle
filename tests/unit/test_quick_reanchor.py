"""TC-QRA-*: quick re-anchor from the 9 accuracy-test dots (eyetracker/calibration/quick.py).

"""
from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
import pytest

from eyetracker.calibration.quick import MIN_DOTS, collect_dots, propose
from eyetracker.model.geometric import GeometricGazeModel
from eyetracker.model.onscreen import GazeState
from helpers.synthetic_rays import NAMES, SCREEN, SCREEN_MM, TRUE, features

PPD = 46.8
DOTS = [(x, y) for y in (150.0, 430.0, 710.0) for x in (230.0, 770.0, 1300.0)]


def _sample(feat, raw0, ear=0.25, state=GazeState.ON_SCREEN):
    return NS(state=state, features=np.asarray(feat, float), raw0=tuple(raw0), eye_openness=ear)


def _dot_samples(targets, face, raw_fn, rng, n=20, p=TRUE, noise_deg=0.15):
    out = []
    for t in targets:
        X = features([t] * n, [face] * n, p)
        X[:, :2] += rng.normal(0, noise_deg / 45, (n, 2))            # L2CS-like angle noise
        out.append([_sample(x, raw_fn(t)) for x in X])
    return out


def test_tc_qra_01_collect_dots_drops_blinks_faceless_and_thin_dots():
    """TC-QRA-01: per dot only frames with features + raw output, blinks (< 0.6 × median EAR) removed;
    dots left with < 3 frames are skipped."""
    f = np.zeros(9)
    good = [_sample(f, (1, 2)) for _ in range(6)]
    blink = [_sample(f, (1, 2), ear=0.05)]
    noface = [NS(state=GazeState.NO_FACE, features=None, raw0=None, eye_openness=0.0)]
    dots = collect_dots([(10, 10), (20, 20)], [good + blink + noface, good[:2]])
    assert len(dots) == 1 and dots[0].X.shape == (6, 9) and dots[0].target == (10.0, 10.0)


def test_tc_qra_02_too_few_dots_gives_no_proposal():
    """TC-QRA-02: fewer than MIN_DOTS dots with gaze data → None (the test result stands alone)."""
    rng = np.random.default_rng(0)
    samples = _dot_samples(DOTS[:MIN_DOTS - 1], (0.5, 0.45, 0.32), lambda t: t, rng)
    assert propose(DOTS[:MIN_DOTS - 1], samples, SCREEN, PPD, NAMES) is None


def test_tc_qra_03_ridge_backend_gets_a_per_axis_anchor():
    """TC-QRA-03: without the L2CS angles (or allow_refit=False) the proposal is an anchor that undoes a
    per-axis gain + offset error; its leave-one-out score is far below today's error, so it 'helps'."""
    rng = np.random.default_rng(1)
    distort = lambda t: ((t[0] - 80.0) / 1.4, t[1] * 0.8 + 120.0)            # what today's mapping outputs
    samples = _dot_samples(DOTS, (0.5, 0.45, 0.32), distort, rng)
    pr = propose(DOTS, samples, SCREEN, PPD, [f"f{i}" for i in range(9)])
    assert pr is not None and pr.kind == "anchor" and pr.n_dots == 9
    assert pr.current_deg > 3.0 and pr.new_deg < 0.5 and pr.helps
    assert pr.anchor[0, 0] == pytest.approx(1.4, abs=0.05) and pr.anchor[1, 0] == pytest.approx(1.25, abs=0.05)
    assert propose(DOTS, samples, SCREEN, PPD, NAMES, allow_refit=False).kind == "anchor"


def test_tc_qra_04_geometric_refit_fixes_a_posture_change():
    """TC-QRA-04: calibrated in one posture; now the user sits lower, nearer and to the side, the lid is
    tilted differently and L2CS's pitch gain / yaw offset changed (new light). The old geometric model is
    several degrees off and no per-axis anchor fits the change well; the 9-dot refit wins (< 1°
    leave-one-dot-out), is right on fresh points, and posture_ref moves to the new face box."""
    rng = np.random.default_rng(2)
    grid = [(x, y) for y in np.linspace(80, 780, 5) for x in np.linspace(120, 1410, 5)]
    Tc = np.repeat(np.array(grid), 12, axis=0)
    Xc = features(Tc, [(0.5, 0.45, 0.32)] * len(Tc))
    old = GeometricGazeModel(residual=True, cv=False).fit(Xc, Tc, np.repeat(np.arange(25), 12), NAMES, SCREEN)
    today = dict(TRUE, b_y=4.0, a_p=-1.35, theta=-10.0)                       # light + lid changed
    face = (0.40, 0.60, 0.40)                                                 # lower, nearer, to the side
    samples = _dot_samples(DOTS, face, lambda t: (0, 0), rng, p=today)
    for ss in samples:                                                        # raw0 = the old model's output
        for s in ss:
            s.raw0 = tuple(old.predict(s.features[None])[0])
    pr = propose(DOTS, samples, SCREEN, PPD, NAMES, screen_width_mm=SCREEN_MM, frame=(1280, 720))
    assert pr.kind == "refit" and pr.model is not None and pr.helps
    assert pr.current_deg > 2.0 and pr.new_deg < 1.0
    assert set(pr.alternatives) == {"anchor", "refit"} and pr.alternatives["refit"] < pr.alternatives["anchor"]
    fresh = np.array([[400.0, 300.0], [1100.0, 600.0], [768.0, 432.0]])
    err = np.linalg.norm(pr.model.predict(features(fresh, [face] * 3, today)) - fresh, axis=1).mean()
    assert err < 1.0 * PPD
    assert pr.posture_ref["face_cy"] == pytest.approx(0.60, abs=1e-6)


def test_tc_qra_05_no_gain_means_not_helpful():
    """TC-QRA-05: when today's mapping is already right the proposal doesn't 'help' (nothing applied)."""
    rng = np.random.default_rng(3)
    samples = _dot_samples(DOTS, (0.5, 0.45, 0.32), lambda t: (t[0] + rng.normal(0, 5), t[1] + rng.normal(0, 5)),
                           rng)
    pr = propose(DOTS, samples, SCREEN, PPD, [f"f{i}" for i in range(9)])
    assert pr is not None and not pr.helps


def test_tc_qra_06_camera_move_gets_a_geometry_only_option():
    """TC-QRA-06: same person, same posture, but the webcam clip slid on the lid (camera lower, tilted
    against the screen, rotated a little). With the calibrated model passed in, the proposal also scores a
    geometry-only refit (camera placement only, everything learned about the person kept); it is far below
    today's error and at least as good as the per-axis anchor."""
    rng = np.random.default_rng(6)
    grid = [(x, y) for y in np.linspace(80, 780, 5) for x in np.linspace(120, 1410, 5)]
    Tc = np.repeat(np.array(grid), 12, axis=0)
    face_c = [(0.5 + rng.normal(0, 0.02), 0.45 + rng.normal(0, 0.02), 0.32 + rng.normal(0, 0.01)) for _ in Tc]
    Xc = features(Tc, face_c)
    old = GeometricGazeModel(residual=True, cv=False).fit(Xc, Tc, np.repeat(np.arange(25), 12), NAMES, SCREEN,)
    moved = dict(TRUE, o_x=TRUE["o_x"] - 40.0, o_y=TRUE["o_y"] + 30.0, b_y=TRUE["b_y"] - 4.0,
                 b_p=TRUE["b_p"] - 4.0)                                    # ~7.6° off as it stands
    samples = _dot_samples(DOTS, (0.5, 0.45, 0.32), lambda t: (0, 0), rng, p=moved)
    for ss in samples:
        for s in ss:
            s.raw0 = tuple(old.predict(s.features[None])[0])
    pr = propose(DOTS, samples, SCREEN, PPD, NAMES, screen_width_mm=SCREEN_MM, frame=(1280, 720), base_model=old)
    alt = pr.alternatives
    assert "geometry" in alt and pr.current_deg > 2.0 and pr.helps and pr.new_deg < 1.0
    assert alt["geometry"] < 1.0 and alt["geometry"] <= alt["anchor"]
    assert propose(DOTS, samples, SCREEN, PPD, NAMES, screen_width_mm=SCREEN_MM, frame=(1280, 720)).alternatives.keys() \
        == {"anchor", "refit"}                                     # no calibrated model: no geometry option
