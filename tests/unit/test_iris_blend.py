"""TC-IB-*: per-engine iris-blend weight of the geometric+res model (eyetracker/model/geometric.py).

The iris Ridge (MediaPipe iris offsets + EAR) is blended into the geometric+res prediction at a weight that
now depends on the gaze engine (IRIS_BLEND_BY_ENGINE: UniGaze 0.15, everything else IRIS_BLEND = 0.3) and is
stored on each fitted model, so a saved profile keeps the weight it was trained with. Profiles pickled before
the weight was stored have no attribute and keep 0.3.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import joblib
import numpy as np
import pytest

from eyetracker.backends.l2cs_backend import FEATURE_NAMES
from eyetracker.model import geometric as geo
from eyetracker.model.geometric import (IRIS_BLEND, IRIS_BLEND_BY_ENGINE, GeometricGazeModel, build_gaze_model,
                                        iris_blend_for)
from eyetracker.model.onscreen import GazeState
from eyetracker.model.regressor import GazeRegressor
from helpers.synthetic_rays import NAMES, SCREEN, SCREEN_MM, features

DOTS = [(x, y) for y in (150.0, 430.0, 710.0) for x in (230.0, 770.0, 1300.0)]


def _grid_data(seed=3, n=6, reps=12):
    """21-column (L2CS/UniGaze layout) features with a usable iris signal, so the iris Ridge is fitted."""
    rng = np.random.default_rng(seed)
    us, vs = np.meshgrid(np.linspace(120, 1410, n), np.linspace(70, 790, n))
    T = np.repeat(np.column_stack([us.ravel(), vs.ravel()]), reps, axis=0)
    g = np.repeat(np.arange(n * n), reps)
    face = np.column_stack([0.5 + rng.normal(0, 0.01, len(T)), 0.45 + rng.normal(0, 0.01, len(T)),
                            0.32 + rng.normal(0, 0.004, len(T))])
    X9 = features(T, face)
    X9[:, :2] += rng.normal(0, 0.004, (len(T), 2))
    iris = np.column_stack([(T[:, 0] - 768) / 768, (T[:, 1] - 432) / 432] * 2 +
                           [rng.normal(0, 0.02, len(T)) for _ in range(8)]) + rng.normal(0, 0.03, (len(T), 12))
    return np.hstack([X9, iris]), T, g


def _parts(m, X):
    """(geometry + residual, iris Ridge) predictions, before blending."""
    raw = m._project(X, m.params_) + m.residual_.predict(X[:, [FEATURE_NAMES.index(n) for n in m.res_names_]])
    iris = m.iris_.predict(X[:, [FEATURE_NAMES.index(n) for n in m.iris_.feature_names_]])
    return raw, iris


def _fit(engine=None, iris_blend=None):
    X, T, g = _grid_data()
    m = build_gaze_model("geometric+res", FEATURE_NAMES, SCREEN_MM, (1280, 720), engine=engine,
                         iris_blend=iris_blend)
    m.cv = False
    return m.fit(X, T, g, FEATURE_NAMES, SCREEN), X, T, g


def test_tc_ib_01_blend_weight_per_engine():
    """TC-IB-01: UniGaze blends at 0.15, L2CS / MediaPipe / unknown / no engine at IRIS_BLEND (0.3); an
    explicit iris_blend wins over the engine; the Ridge fallback is unaffected."""
    assert IRIS_BLEND == 0.3 and IRIS_BLEND_BY_ENGINE == {"unigaze": 0.15}
    assert iris_blend_for("unigaze") == 0.15
    for engine in ("l2cs", "mediapipe", "fake", None, ""):
        assert iris_blend_for(engine) == IRIS_BLEND
    assert build_gaze_model("geometric+res", NAMES, engine="unigaze").iris_blend == 0.15
    assert build_gaze_model("geometric+res", NAMES, engine="l2cs").iris_blend == 0.3
    assert build_gaze_model("geometric", NAMES).iris_blend == 0.3
    assert build_gaze_model("geometric+res", NAMES, engine="unigaze", iris_blend=0.0).iris_blend == 0.0
    assert isinstance(build_gaze_model("ridge", NAMES, engine="unigaze"), GazeRegressor)


@pytest.mark.parametrize("engine,w", [("unigaze", 0.15), ("l2cs", 0.3)])
def test_tc_ib_02_model_predicts_with_its_own_weight(engine, w, monkeypatch):
    """TC-IB-02: prediction = (1 - w)·(geometry + residual) + w·iris Ridge with the model's own w, in the
    inner CV fold models too; changing the module constant later doesn't change a model that stores w."""
    m, X, T, g = _fit(engine)
    assert m.iris_ is not None and m.blend_weight() == w
    raw, iris = _parts(m, X)
    np.testing.assert_allclose(m.predict(X), (1 - w) * raw + w * iris, atol=1e-6)
    monkeypatch.setattr(geo, "IRIS_BLEND", 0.9)
    np.testing.assert_allclose(m.predict(X), (1 - w) * raw + w * iris, atol=1e-6)
    sub = m._fit_all(X, T, g)                                        # inner-CV / full-fit helper keeps w
    assert sub.iris_blend == w


def test_tc_ib_03_profiles_pickled_before_the_change_keep_0_3(tmp_path):
    """TC-IB-03: a model pickled before the weight was stored (no `iris_blend` attribute) loads and
    predicts at IRIS_BLEND = 0.3, and its geometry-only refit keeps 0.3."""
    m, X, _, _ = _fit("unigaze")
    del m.__dict__["iris_blend"]                                     # what an old pickle looks like
    joblib.dump(m, tmp_path / "old.joblib")
    old = joblib.load(tmp_path / "old.joblib")
    assert not hasattr(old, "iris_blend") or old.__dict__.get("iris_blend") is None
    assert old.blend_weight() == 0.3
    raw, iris = _parts(old, X)
    np.testing.assert_allclose(old.predict(X), 0.7 * raw + 0.3 * iris, atol=1e-6)
    Xs = X[::12]
    moved = old.refit_geometry(Xs, old.predict(Xs) + 20.0)
    assert moved.blend_weight() == 0.3


def test_tc_ib_04_new_profiles_keep_their_weight_through_pickling(tmp_path):
    """TC-IB-04: a UniGaze model saved and loaded still blends at 0.15 (the profile keeps its blend)."""
    m, X, _, _ = _fit("unigaze")
    joblib.dump(m, tmp_path / "new.joblib")
    back = joblib.load(tmp_path / "new.joblib")
    assert back.iris_blend == 0.15
    np.testing.assert_allclose(back.predict(X), m.predict(X))


def test_tc_ib_05_train_profile_uses_the_backend_weight():
    """TC-IB-05: train_profile passes its backend to the model builder: UniGaze profiles blend at 0.15,
    L2CS profiles at 0.3."""
    from eyetracker.calibration.routine import CalibrationData, train_profile
    X, T, g = _grid_data(seed=5, n=4, reps=15)
    val = np.repeat(np.array([[768.0, 172.0], [1229.0, 432.0], [768.0, 691.0], [307.0, 432.0], [768.0, 432.0]]),
                    10, axis=0)
    Xv, _, _ = _grid_data(seed=6, n=4, reps=15)
    Xv = Xv[: len(val)]
    data = CalibrationData(X_on=X, Y_on=T, X_off=np.empty((0, 21)), off_labels=[], X_val=Xv, Y_val=val,
                           ear_open=np.full(10, 0.3), ear_closed=np.full(10, 0.08),
                           groups_on=g, phase_on=np.full(len(T), "grid"))
    for backend, w in (("unigaze", 0.15), ("l2cs", 0.3)):
        prof = train_profile(data, backend, "Cam", SCREEN, list(FEATURE_NAMES), px_per_deg=46.8,
                             screen_width_mm=SCREEN_MM, frame=(1280, 720))
        assert isinstance(prof.regressor, GeometricGazeModel)
        assert prof.regressor.iris_blend == w


def _sample(feat, raw0):
    return NS(state=GazeState.ON_SCREEN, features=np.asarray(feat, float), raw0=tuple(raw0), eye_openness=0.25)


def test_tc_ib_06_quick_reanchor_refit_keeps_the_profile_blend(monkeypatch):
    """TC-IB-06: the quick re-anchor's from-scratch refit (and its leave-one-out score) is built with the
    calibrated model's weight: 0.15 for a UniGaze profile, 0.3 for a profile pickled before the weight was
    stored; with no geometric base model the profile's engine decides. The geometry refit keeps it too."""
    from eyetracker.calibration import quick
    rng = np.random.default_rng(11)
    samples = []
    for t in DOTS:
        Xd = features([t] * 15, [(0.5, 0.45, 0.32)] * 15)
        Xd[:, :2] += rng.normal(0, 0.15 / 45, Xd[:, :2].shape)
        samples.append([_sample(x, (t[0] + 90.0, t[1] - 60.0)) for x in Xd])
    Xb = features(np.repeat(np.array(DOTS), 12, axis=0), [(0.5, 0.45, 0.32)] * 108)
    base = build_gaze_model("geometric+res", NAMES, SCREEN_MM, (1280, 720), engine="unigaze")
    base.cv = False
    base.fit(Xb, np.repeat(np.array(DOTS), 12, axis=0), np.repeat(np.arange(9), 12), NAMES, SCREEN)

    seen = []
    real = geo.build_gaze_model

    def spy(*a, **k):
        m = real(*a, **k)
        seen.append(getattr(m, "iris_blend", None))
        return m

    monkeypatch.setattr(geo, "build_gaze_model", spy)
    kw = dict(screen=SCREEN, px_per_deg=46.8, feature_names=NAMES, screen_width_mm=SCREEN_MM, frame=(1280, 720))
    pr = quick.propose(DOTS, samples, base_model=base, **kw)
    assert pr is not None and "refit" in pr.alternatives and "geometry" in pr.alternatives
    assert seen and set(seen) == {0.15}
    if pr.model is not None:
        assert pr.model.blend_weight() == 0.15

    del base.__dict__["iris_blend"]                                  # profile from before the change
    seen.clear()
    quick.propose(DOTS, samples, base_model=base, engine="unigaze", **kw)
    assert seen and set(seen) == {0.3}
    assert quick.geometry_refit(quick.collect_dots(DOTS, samples), base).blend_weight() == 0.3

    seen.clear()                                                     # no geometric base: the engine decides
    quick.propose(DOTS, samples, base_model=None, engine="unigaze", **kw)
    assert seen and set(seen) == {0.15}
    assert quick.base_blend(None) is None and quick.base_blend(GazeRegressor()) is None
