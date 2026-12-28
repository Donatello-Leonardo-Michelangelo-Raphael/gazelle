"""TC-REG-*: features -> screen (x, y) regression.

"""
import numpy as np
import pytest

pytest.importorskip("eyetracker.model.regressor", reason="regressor not implemented yet")
from sklearn.exceptions import NotFittedError  # noqa: E402

from eyetracker.model.regressor import GazeRegressor  # noqa: E402

from helpers.synthetic import SCREEN_H, SCREEN_W  # noqa: E402


def _err(pred, true):
    return np.linalg.norm(pred - true, axis=1)


def test_tc_reg_01_accurate_on_held_out_points(subject):
    """TC-REG-01: trained on 1500 synthetic samples, held-out mean error < 40 px."""
    X, Y = subject.on_screen_dataset(n=1500, seed=1)
    Xt, Yt = subject.on_screen_dataset(n=400, seed=2)
    reg = GazeRegressor().fit(X, Y)
    err = _err(reg.predict(Xt), Yt)
    assert err.mean() < 40
    assert np.percentile(err, 95) < 100


def test_tc_reg_02_corners_are_accurate(subject):
    """TC-REG-02: the four corners (hardest region) are within 80 px."""
    X, Y = subject.on_screen_dataset(n=1500, seed=1)
    reg = GazeRegressor().fit(X, Y)
    corners = np.array([[0, 0], [SCREEN_W, 0], [0, SCREEN_H], [SCREEN_W, SCREEN_H]], float)
    Xc = np.vstack([subject.features(x, y, noisy=False) for x, y in corners])
    assert _err(reg.predict(Xc), corners).max() < 80


def test_tc_reg_03_extrapolates_off_screen_in_right_direction(subject):
    """TC-REG-03: gaze well left of the screen predicts x < 0 (needed for the off-screen rule)."""
    X, Y = subject.on_screen_dataset(n=1500, seed=1)
    reg = GazeRegressor().fit(X, Y)
    x, y = reg.predict_one(subject.features(-0.5 * SCREEN_W, SCREEN_H / 2, noisy=False))
    assert x < -0.2 * SCREEN_W
    assert 0 < y < SCREEN_H


def test_tc_reg_04_predict_one_matches_predict(subject):
    """TC-REG-04: predict_one is a thin wrapper returning a (float, float) tuple."""
    X, Y = subject.on_screen_dataset(n=300, seed=1)
    reg = GazeRegressor().fit(X, Y)
    one = reg.predict_one(X[0])
    assert isinstance(one, tuple) and len(one) == 2
    assert one == pytest.approx(tuple(reg.predict(X[:1])[0]))


def test_tc_reg_05_not_fitted_raises():
    """TC-REG-05: predicting before calibration is a programming error -> NotFittedError."""
    reg = GazeRegressor()
    assert reg.is_fitted is False
    with pytest.raises(NotFittedError):
        reg.predict(np.zeros((1, 19)))


def test_tc_reg_06_too_few_samples_rejected():
    """TC-REG-06: < 10 samples (e.g. camera lost during calibration) -> ValueError."""
    with pytest.raises(ValueError):
        GazeRegressor().fit(np.zeros((5, 19)), np.zeros((5, 2)))


def test_tc_reg_07_shape_mismatch_rejected():
    """TC-REG-07: X and Y with different lengths -> ValueError."""
    with pytest.raises(ValueError):
        GazeRegressor().fit(np.zeros((50, 19)), np.zeros((40, 2)))


def test_tc_reg_08_robust_to_noisy_subject():
    """TC-REG-08: 5× more feature noise -> still usable (< 120 px), regularisation prevents blow-up."""
    from helpers.synthetic import SyntheticSubject
    noisy = SyntheticSubject(noise=0.05, seed=3)
    X, Y = noisy.on_screen_dataset(n=1500, seed=1)
    Xt, Yt = noisy.on_screen_dataset(n=400, seed=2)
    reg = GazeRegressor().fit(X, Y)
    assert _err(reg.predict(Xt), Yt).mean() < 120


def test_tc_reg_09_deterministic(subject):
    """TC-REG-09: same data -> identical model (reproducible calibrations)."""
    X, Y = subject.on_screen_dataset(n=500, seed=1)
    a = GazeRegressor().fit(X, Y).predict(X[:20])
    b = GazeRegressor().fit(X, Y).predict(X[:20])
    np.testing.assert_allclose(a, b)


def test_tc_reg_10_works_with_l2cs_sized_features():
    """TC-REG-10: backend-agnostic: 9-feature (L2CS) vectors train fine too."""
    from helpers.synthetic import SyntheticSubject
    s9 = SyntheticSubject(n_features=9, seed=4)
    X, Y = s9.on_screen_dataset(n=1000, seed=1)
    Xt, Yt = s9.on_screen_dataset(n=200, seed=2)
    assert _err(GazeRegressor().fit(X, Y).predict(Xt), Yt).mean() < 40


# ----------------------------------------------------------------------------- robustness (v2)
def _posture_data(seed=3, follow=0.03):
    from helpers.synthetic import POSTURE_SHIFT, SyntheticSubject
    s = SyntheticSubject(n_context=5, seed=seed, noise=0.02)
    X, Y = s.on_screen_dataset(1500, seed=1, head_follow=follow)                       # head still
    Xs, Ys = s.on_screen_dataset(300, seed=2, context_offset=POSTURE_SHIFT, head_follow=follow)
    Xh, Yh = s.on_screen_dataset(400, seed=4, head_motion=0.08, head_follow=follow)    # head-move phase
    return s, (X, Y), (Xs, Ys), (Xh, Yh)


def test_tc_reg_11_posture_shift_stays_sane():
    """TC-REG-11: after sitting closer with the head tilted (the real failure), the v2 model stays
    on-screen and accurate-ish, while the v1 recipe (poly-2 on everything, RidgeCV) degrades far more."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    from eyetracker.geometry import ScreenRect
    s, (X, Y), (Xs, Ys), _ = _posture_data()
    scr = ScreenRect(0, 0, SCREEN_W, SCREEN_H)
    v1 = Pipeline([("s", StandardScaler()), ("p", PolynomialFeatures(2)),
                   ("r", RidgeCV(alphas=np.logspace(-3, 3, 13)))]).fit(X, Y)
    v2 = GazeRegressor().fit(X, Y, feature_names=s.feature_names, screen=scr)
    e1, e2 = _err(v1.predict(Xs), Ys), _err(v2.predict(Xs), Ys)
    P = v2.predict(Xs)
    on = np.mean((P[:, 0] > -0.15 * SCREEN_W) & (P[:, 0] < 1.15 * SCREEN_W)
                 & (P[:, 1] > -0.15 * SCREEN_H) & (P[:, 1] < 1.15 * SCREEN_H))
    assert np.median(e2) < 150 and on >= 0.95
    assert np.median(e1) > 2 * np.median(e2)


def test_tc_reg_12_head_move_data_makes_it_posture_tolerant():
    """TC-REG-12: adding head-move calibration samples cuts the shifted-posture error to < 50 px."""
    from eyetracker.geometry import ScreenRect
    s, (X, Y), (Xs, Ys), (Xh, Yh) = _posture_data()
    reg = GazeRegressor().fit(np.vstack([X, Xh]), np.vstack([Y, Yh]), feature_names=s.feature_names,
                              screen=ScreenRect(0, 0, SCREEN_W, SCREEN_H))
    assert np.median(_err(reg.predict(Xs), Ys)) < 50


def test_tc_reg_13_outputs_are_clamped():
    """TC-REG-13: absurd inputs can never produce predictions beyond [-1, 2] x the screen."""
    from eyetracker.geometry import ScreenRect
    from helpers.synthetic import SyntheticSubject
    s = SyntheticSubject(seed=5)
    X, Y = s.on_screen_dataset(500, seed=1)
    reg = GazeRegressor().fit(X, Y, screen=ScreenRect(0, 0, SCREEN_W, SCREEN_H))
    P = reg.predict(X[:20] * 1e4)
    assert P[:, 0].min() >= -SCREEN_W and P[:, 0].max() <= 2 * SCREEN_W
    assert P[:, 1].min() >= -SCREEN_H and P[:, 1].max() <= 2 * SCREEN_H


def test_tc_reg_14_context_features_are_linear_only():
    """TC-REG-14: head/face features get no squared/cross terms (they caused the blow-up)."""
    from eyetracker.model.regressor import split_feature_groups
    names = ["iris_a", "iris_b", "eyeLookUpLeft", "ear", "head_yaw", "head_pitch", "face_scale"]
    gaze, ctx = split_feature_groups(names, len(names))
    assert gaze == [0, 1, 2, 3] and ctx == [4, 5, 6]
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 7))
    Y = rng.normal(size=(200, 2)) * 100
    reg = GazeRegressor().fit(X, Y, feature_names=names)
    n_out = reg._model.named_steps["features"].transform(X[:1]).shape[1]
    assert n_out == (4 + 4 * 5 // 2) + 3          # poly2 of 4 gaze (no bias) + 3 linear context


def test_tc_reg_15_cv_error_is_honest_with_near_duplicates():
    """TC-REG-15: grouped CV isn't fooled by near-duplicate consecutive samples (pursuit-like data)."""
    from helpers.synthetic import SyntheticSubject
    s = SyntheticSubject(noise=0.03, seed=6)
    X0, Y0 = s.on_screen_dataset(150, seed=1)
    X = np.repeat(X0, 10, axis=0) + np.random.default_rng(1).normal(0, 0.003, size=(1500, X0.shape[1]))
    Y = np.repeat(Y0, 10, axis=0)
    Xt, Yt = s.on_screen_dataset(400, seed=2)
    reg = GazeRegressor().fit(X, Y)
    true_err = float(np.mean(_err(reg.predict(Xt), Yt)))
    assert reg.cv_error_px_ > 0.5 * true_err       # a leaky CV would report a fraction of the real error
