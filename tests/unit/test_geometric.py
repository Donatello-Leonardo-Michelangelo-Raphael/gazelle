"""TC-GM: geometric gaze model (eyetracker/model/geometric.py) on synthetic rays from a known screen."""
from __future__ import annotations

import math

import joblib
import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from eyetracker.geometry import ScreenRect
from eyetracker.model.geometric import GeometricGazeModel, focal_over_width
from eyetracker.model.regressor import GazeRegressor

NAMES = ["gaze_pitch", "gaze_yaw", "face_cx", "face_cy", "face_size", "head_yaw", "head_pitch", "head_roll", "ear"]
SCREEN = ScreenRect(0, 0, 1536, 864)
TRUE = dict(a_y=-1.25, b_y=-3.0, a_p=-1.1, b_p=4.0, o_x=5.0, o_y=10.0, theta=4.0, S=195.0)


def _screen_point(u, v, p=TRUE, mm=345.0):
    mmpx = mm / SCREEN.width
    th = math.radians(p["theta"])
    C0 = np.array([mm / 2 + p["o_x"], p["o_y"], 0.0])
    return C0 + mmpx * u * np.array([-1.0, 0, 0]) + mmpx * v * np.array([0, math.cos(th), math.sin(th)])


def _features(targets, face, p=TRUE):
    """L2CS-like features for an eye at `face` (cx, cy, size per row) looking at each target."""
    fw = focal_over_width()
    rows = []
    for (u, v), (cx, cy, size) in zip(targets, face):
        Z = fw * p["S"] / size
        E = np.array([(cx - 0.5) * Z / fw, (cy - 0.5) * (720 / 1280) * Z / fw - 0.10 * p["S"], Z])
        d = _screen_point(u, v, p) - E
        d /= np.linalg.norm(d)
        pitch_c, yaw_c = math.degrees(math.asin(d[1])), math.degrees(math.atan2(d[0], -d[2]))
        yaw = (yaw_c - p["b_y"]) / p["a_y"]
        pitch = (pitch_c - p["b_p"]) / p["a_p"]
        rows.append([pitch / 45, yaw / 45, cx, cy, size, 0.0, 0.0, 0.0, 0.25])
    return np.array(rows)


def _grid(n=5, rng=None, jitter=0.0):
    us, vs = np.meshgrid(np.linspace(120, 1410, n), np.linspace(70, 790, n))
    T = np.column_stack([us.ravel(), vs.ravel()])
    T = np.repeat(T, 12, axis=0)
    groups = np.repeat(np.arange(n * n), 12)
    return T, groups


def test_tc_gm_01_recovers_the_screen_mapping_from_clean_rays():
    rng = np.random.default_rng(0)
    T, g = _grid()
    face = np.column_stack([0.5 + rng.normal(0, 0.01, len(T)), 0.45 + rng.normal(0, 0.01, len(T)),
                            0.32 + rng.normal(0, 0.005, len(T))])
    X = _features(T, face)
    m = GeometricGazeModel(cv=False).fit(X, T, g, NAMES, SCREEN)
    Tt = np.array([[300.0, 200.0], [768.0, 432.0], [1300.0, 700.0]])
    Xt = _features(Tt, [(0.5, 0.45, 0.32)] * 3)
    assert np.abs(m.predict(Xt) - Tt).max() < 15.0
    p = m.params_dict()
    assert abs(p["a_y"] - TRUE["a_y"]) < 0.1 and abs(p["a_p"] - TRUE["a_p"]) < 0.1


def test_tc_gm_02_a_lean_moves_ridge_but_not_the_geometric_model():
    """Training posture drifts with the target (as in real data); then the user leans: same targets,
    eye 2 cm lower and 10 % nearer. Ridge has learned face_cy/face_size as gaze proxies and shifts."""
    rng = np.random.default_rng(1)
    T, g = _grid()
    yf = (T[:, 1] - 432) / 864
    face = np.column_stack([0.5 + rng.normal(0, 0.003, len(T)), 0.45 + 0.02 * yf + rng.normal(0, 0.002, len(T)),
                            0.32 - 0.006 * yf + rng.normal(0, 0.001, len(T))])
    X = _features(T, face)
    geo = GeometricGazeModel(cv=False).fit(X, T, g, NAMES, SCREEN)
    ridge = GazeRegressor().fit(X, T, g, NAMES, SCREEN)
    Tt = np.array([[300.0, 200.0], [768.0, 432.0], [1300.0, 700.0], [500.0, 650.0]])
    Xt = _features(Tt, [(0.5, 0.49, 0.352)] * len(Tt))          # leaned: lower in the frame and nearer
    err_geo = np.linalg.norm(geo.predict(Xt) - Tt, axis=1).mean()
    err_ridge = np.linalg.norm(ridge.predict(Xt) - Tt, axis=1).mean()
    assert err_geo < 30.0
    assert err_ridge > 2 * err_geo


def test_tc_gm_03_priors_keep_one_posture_fits_sane():
    """With no posture variation at all, the eye-position terms are unidentifiable: priors keep them near
    their prior means instead of running away."""
    T, g = _grid()
    X = _features(T, [(0.5, 0.45, 0.32)] * len(T))
    p = GeometricGazeModel(cv=False).fit(X, T, g, NAMES, SCREEN).params_dict()
    assert abs(p["theta"]) < 25 and abs(p["o_x"]) < 90 and 100 < p["S"] < 300


def test_tc_gm_04_interface_errors_cv_and_pickle(tmp_path):
    T, g = _grid(4)
    X = _features(T, [(0.5, 0.45, 0.32)] * len(T))
    m = GeometricGazeModel(residual=True)
    with pytest.raises(NotFittedError):
        m.predict(X[:1])
    with pytest.raises(ValueError):
        GeometricGazeModel().fit(X[:, :2], T, g, NAMES[:2], SCREEN)
    m.fit(X, T, g, NAMES, SCREEN)
    assert m.is_fitted and m.cv_error_px_ is not None and m.residual_ is not None
    x, y = m.predict_one(X[0])
    path = tmp_path / "m.joblib"
    joblib.dump(m, path)
    assert np.allclose(joblib.load(path).predict(X[:3]), m.predict(X[:3]))
    assert isinstance(x, float) and isinstance(y, float)


def test_tc_gm_05_model_factory_and_fallback():
    """TC-GM-05: build_gaze_model gives the geometric model (with/without residual) when the L2CS angles +
    face box are present, Ridge otherwise or for unknown kinds; model_kind names what was built."""
    from eyetracker.model.geometric import build_gaze_model, model_kind, supports_geometric
    assert supports_geometric(NAMES) and not supports_geometric(["gaze_u", "gaze_v"]) and not supports_geometric(None)
    m = build_gaze_model("geometric+res", NAMES, 300.0, (640, 480))
    assert isinstance(m, GeometricGazeModel) and m.residual and m.screen_width_mm == 300.0 and m.frame == (640, 480)
    assert model_kind(m) == "geometric+res"
    assert model_kind(build_gaze_model("geometric", NAMES)) == "geometric"
    assert isinstance(build_gaze_model("geometric", ["f0", "f1"]), GazeRegressor)
    assert isinstance(build_gaze_model("ridge", NAMES), GazeRegressor)
    assert isinstance(build_gaze_model("nonsense", NAMES), GazeRegressor)


def test_tc_gm_06_iris_columns_feed_the_residual_and_a_blend():
    """TC-GM-06: with the 12 iris columns present, geometric+res puts them in the residual and blends a
    Ridge on iris + ear at IRIS_BLEND. When the L2CS angles squash the left of the screen (a typical
    weakness) and the iris signal doesn't, the fused model is clearly better there. Without
    the iris columns the model is unchanged (no blend)."""
    from eyetracker.backends.l2cs_backend import FEATURE_NAMES, IRIS_FEATURES
    from eyetracker.model.geometric import IRIS_BLEND
    rng = np.random.default_rng(3)
    T, g = _grid(6)
    seen = T.copy()
    left = T[:, 0] < 768
    seen[left, 0] = 768 - (768 - T[left, 0]) * 0.55 + np.sin(T[left, 1] / 90.0) * 40   # squashed + wobbly
    face = np.column_stack([np.full(len(T), 0.5), np.full(len(T), 0.45), np.full(len(T), 0.32)])
    X9 = _features(seen, face)
    X9[:, :2] += rng.normal(0, 0.003, (len(T), 2))
    iris = np.column_stack([(T[:, 0] - 768) / 768, (T[:, 1] - 432) / 432] * 2 +
                           [rng.normal(0, 0.02, len(T)) for _ in range(8)]) + rng.normal(0, 0.01, (len(T), 12))
    X21 = np.hstack([X9, iris])
    plain = GeometricGazeModel(residual=True, cv=False).fit(X9, T, g, NAMES, SCREEN)
    assert plain.iris_ is None and plain.res_names_ == ["gaze_pitch", "gaze_yaw", "ear"]
    fused = GeometricGazeModel(residual=True, cv=False).fit(X21, T, g, FEATURE_NAMES, SCREEN)
    assert fused.iris_ is not None and fused.res_names_[3:] == list(IRIS_FEATURES)
    res_cols = [FEATURE_NAMES.index(n) for n in fused.res_names_]
    raw = fused._project(X21, fused.params_) + fused.residual_.predict(X21[:, res_cols])
    blend = fused.iris_.predict(X21[:, [FEATURE_NAMES.index(n) for n in (*IRIS_FEATURES, "ear")]])
    np.testing.assert_allclose(fused.predict(X21), (1 - IRIS_BLEND) * raw + IRIS_BLEND * blend, atol=1e-6)
    err_plain = np.linalg.norm(plain.predict(X9) - T, axis=1)[left].mean()
    err_fused = np.linalg.norm(fused.predict(X21) - T, axis=1)[left].mean()
    assert err_fused < 0.5 * err_plain


def test_tc_gm_07_refit_geometry_moves_only_the_camera_placement():
    """TC-GM-07: refit_geometry changes only b_y, b_p, o_x, o_y, theta (eye gains and face scale stay),
    and fixes a camera that slid on the lid: from several degrees off to under half a degree."""
    from eyetracker.model.geometric import GEOMETRY_PARAMS, PARAM_NAMES
    rng = np.random.default_rng(7)
    T, g = _grid()
    face = np.column_stack([0.5 + rng.normal(0, 0.02, len(T)), 0.45 + rng.normal(0, 0.02, len(T)),
                            0.32 + rng.normal(0, 0.01, len(T))])
    m = GeometricGazeModel(residual=True, cv=False).fit(_features(T, face), T, g, NAMES, SCREEN)
    moved = dict(TRUE, o_x=TRUE["o_x"] - 40.0, o_y=TRUE["o_y"] + 30.0, b_y=TRUE["b_y"] - 4.0, b_p=TRUE["b_p"] - 4.0)
    Tn, gn = _grid(3)
    Xn = _features(Tn, [(0.5, 0.45, 0.32)] * len(Tn), moved)
    before = np.linalg.norm(m.predict(Xn) - Tn, axis=1).mean()
    r = m.refit_geometry(Xn, Tn, gn)
    after = np.linalg.norm(r.predict(Xn) - Tn, axis=1).mean()
    assert before > 4 * 46.8 and after < 0.5 * 46.8
    fixed = [i for i, n in enumerate(PARAM_NAMES) if n not in GEOMETRY_PARAMS]
    np.testing.assert_allclose(r.params_[fixed], m.params_[fixed])
    assert m.params_ is not r.params_ and np.abs(m.predict(Xn) - Tn).mean() > 0     # original untouched
