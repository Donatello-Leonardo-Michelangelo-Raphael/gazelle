"""Geometric gaze model: eye position + L2CS gaze direction → a 3D ray → where it meets the screen plane.

Why: the Ridge regressor (model/regressor.py) is free to use face position / size / head angles as gaze
proxies, because during calibration they move together with the target. After a lean those features shift and the prediction jumps. Here face position only
enters physically: moving the eye 1 cm moves the ray's hit point ~1 cm, never more.

Camera frame (mm): x = image right, y = image down, z = out of the lens towards the user.

    eye E      depth Z = f·S / (face_size·W)    (S = face-box height in mm, fitted with a prior)
               X = (face_cx − ½)·Z / f_w,  Y = (face_cy − ½)·(H/W)·Z / f_w + EYE_DY·S
    direction  yaw′ = a_y·yaw + b_y + c_y·pitch,  pitch′ = a_p·pitch + b_p + c_p·yaw   (degrees)
               d = (cos p′·sin y′, sin p′, −cos p′·cos y′)
    screen     top-left corner C0 = (W_mm/2 + o_x, o_y, 0); +u = −x (the user's right is the camera's
               left), +v = (0, cos θ, sin θ)  (θ = lid/camera tilt);  mm → logical px from the panel width

Ten numbers are fitted (a, b, c per axis; o_x, o_y, θ, S) by robust least squares, with weak priors on
the geometry because one calibration posture barely separates the eye-position terms from the offsets.

With a mirror measurement of the webcam (model/screen_pose.py, calibration/mirror.py) the screen's corner,
axes and the lens focal length come from it instead: o_x, o_y and θ then become small corrections on top of
the measured pose (tight priors, loosened again by the quick re-anchor's geometry refit if the camera moves).
An optional residual Ridge (gaze features only: yaw, pitch, ear, degree 2) mops up what's left, without
any face/head input, so it can't re-learn the posture shortcut.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GroupKFold

from eyetracker.model.regressor import MIN_SAMPLES, GazeRegressor, default_groups

C270_DIAG_FOV_DEG = 55.0              # Logitech spec (diagonal field of view)
DEFAULT_FRAME = (1280, 720)
DEFAULT_SCREEN_WIDTH_MM = 345.0
EYE_DY = -0.10                        # eyes sit ~10 % of the face-box height above its centre
NOISE_PX = 50.0                       # residual scale: per-sample px error that counts as "one sigma"
REQUIRED = ("gaze_yaw", "gaze_pitch", "face_cx", "face_cy", "face_size")
RESIDUAL_FEATURES = ("gaze_pitch", "gaze_yaw", "ear")
# With the L2CS backend's MediaPipe iris columns present, "geometric+res" also (1) feeds them to the
# residual and (2) blends in a Ridge on iris + ear alone at IRIS_BLEND. An inner-CV weight per session was no
# better than the fixed 0.3.
from eyetracker.backends.l2cs_backend import IRIS_FEATURES  # noqa: E402  (numpy-only module)
IRIS_BLEND = 0.3
# The 0.3 above was tuned on L2CS, whose angles are weak at the screen's left edge, so the iris Ridge helped.
# UniGaze's angles are better and the iris Ridge (MediaPipe iris offsets + EAR) carries the face-in-frame
# shortcut that breaks when leaning in, so UniGaze blends less (see build_gaze_model).
# Every fitted model stores its own weight (`iris_blend`), so a profile keeps the blend it was trained with;
# profiles pickled before this have no attribute and keep IRIS_BLEND.
IRIS_BLEND_BY_ENGINE = {"unigaze": 0.15}


def iris_blend_for(engine: str | None) -> float:
    """The iris-Ridge weight for a gaze engine ("l2cs", "unigaze", ...); IRIS_BLEND when not listed."""
    return float(IRIS_BLEND_BY_ENGINE.get(engine or "", IRIS_BLEND))

# parameter vector:   a_y   b_y  a_p   b_p  c_y  c_p   o_x  o_y  theta   S
PARAM_NAMES = ("a_y", "b_y", "a_p", "b_p", "c_y", "c_p", "o_x", "o_y", "theta", "S")
# What changes when the camera moves relative to the screen (clip slid, webcam re-mounted): its position
# (o_x, o_y), its tilt against the screen (theta) and the angle offsets (b_y, b_p, the camera's own
# rotation). The person's eye gains (a_*, c_*), face scale S, the residual and the iris blend stay.
GEOMETRY_PARAMS = ("b_y", "b_p", "o_x", "o_y", "theta")
PRIOR_MEAN = np.array([-1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 190.0])
PRIOR_SD = np.array([1.0, 20.0, 1.0, 20.0, 0.3, 0.3, 30.0, 15.0, 10.0, 38.0])
# With a measured screen pose, o_x / o_y (mm) and θ (deg) are corrections to it: trusted to about this much.
POSE_PRIOR_SD = (3.0, 3.0, 1.5)
_POSE_IDX = (6, 7, 8)


def focal_over_width(frame: tuple[int, int] = DEFAULT_FRAME, diag_fov_deg: float = C270_DIAG_FOV_DEG) -> float:
    """Focal length in units of the frame width, from the diagonal field of view."""
    w, h = frame
    diag = math.hypot(w, h)
    return (diag / 2.0) / math.tan(math.radians(diag_fov_deg) / 2.0) / w


def gaze_vectors(yaw_deg: np.ndarray, pitch_deg: np.ndarray) -> np.ndarray:
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    return np.stack([np.cos(p) * np.sin(y), np.sin(p), -np.cos(p) * np.cos(y)], axis=1)


class GeometricGazeModel:
    """Drop-in for GazeRegressor (fit / predict / predict_one / is_fitted / bounds_ / cv_error_px_)."""

    def __init__(self, residual: bool = False, screen_width_mm: float = DEFAULT_SCREEN_WIDTH_MM,
                 frame: tuple[int, int] = DEFAULT_FRAME, diag_fov_deg: float = C270_DIAG_FOV_DEG,
                 cv: bool = True, screen_pose=None, iris_blend: float | None = None):
        self.residual = residual
        # weight of the iris Ridge in the final prediction; None = the module's IRIS_BLEND at prediction time
        # (build_gaze_model always sets it per engine; older pickles lack the field and read as None too)
        self.iris_blend = None if iris_blend is None else float(iris_blend)
        self.screen_pose = screen_pose       # model.screen_pose.ScreenPose (mirror measurement) or None
        self.screen_width_mm = float(screen_width_mm)
        self.frame = tuple(frame)
        self.diag_fov_deg = diag_fov_deg
        self.cv = cv
        self.params_: np.ndarray | None = None
        self.residual_: GazeRegressor | None = None
        self.res_names_: list[str] = []            # residual columns used at fit time
        self.iris_: GazeRegressor | None = None    # Ridge on iris + ear, blended at blend_weight()
        self.cv_error_px_: float | None = None
        self.alpha_: float | None = None
        self.bounds_: tuple[float, float, float, float] | None = None
        self.feature_names_: list[str] | None = None
        self.screen_ = None           # (x, y, width, height)
        self._idx: dict[str, int] = {}

    @property
    def is_fitted(self) -> bool:
        return self.params_ is not None

    def blend_weight(self) -> float:
        """The iris-Ridge weight this model predicts with (its own `iris_blend`, else IRIS_BLEND)."""
        w = getattr(self, "iris_blend", None)               # older pickles lack the field
        return IRIS_BLEND if w is None else float(w)

    # ------------------------------------------------------------------ geometry
    def _pose(self):
        return getattr(self, "screen_pose", None)          # older pickles lack the field

    def _prior(self) -> tuple[np.ndarray, np.ndarray]:
        mean, sd = PRIOR_MEAN.copy(), PRIOR_SD.copy()
        if self._pose() is not None:
            mean[list(_POSE_IDX)] = 0.0
            sd[list(_POSE_IDX)] = POSE_PRIOR_SD
        return mean, sd

    def _focal_over_width(self) -> float:
        pose = self._pose()
        return pose.focal_over_width() if pose is not None else focal_over_width(self.frame, self.diag_fov_deg)

    def _screen_frame(self, o_x: float, o_y: float, theta: float):
        """Screen top-left corner C0 and unit axes (eu, ev, n) in camera mm."""
        th = math.radians(theta)
        pose = self._pose()
        if pose is None:
            eu = np.array([-1.0, 0.0, 0.0])
            ev = np.array([0.0, math.cos(th), math.sin(th)])
            C0 = np.array([self.screen_width_mm / 2.0 + o_x, o_y, 0.0])
        else:                                  # measured pose, tipped by θ about its own u axis, shifted by o
            eu, ev0, n0 = pose.R[:, 0], pose.R[:, 1], pose.R[:, 2]
            ev = math.cos(th) * ev0 - math.sin(th) * n0
            C0 = pose.t + np.array([o_x, o_y, 0.0])
        return C0, eu, ev, np.cross(eu, ev)

    def _eye_positions(self, X: np.ndarray, S: float) -> np.ndarray:
        fw = self._focal_over_width()
        aspect = self.frame[1] / self.frame[0]
        i = self._idx
        size = np.maximum(X[:, i["face_size"]], 1e-3)
        Z = fw * S / size
        Xc = (X[:, i["face_cx"]] - 0.5) * Z / fw
        Yc = (X[:, i["face_cy"]] - 0.5) * aspect * Z / fw + EYE_DY * S
        return np.stack([Xc, Yc, Z], axis=1)

    def _project(self, X: np.ndarray, p: np.ndarray, eye_shift_mm: np.ndarray | None = None) -> np.ndarray:
        a_y, b_y, a_p, b_p, c_y, c_p, o_x, o_y, theta, S = p
        i = self._idx
        yaw = X[:, i["gaze_yaw"]] * 45.0
        pitch = X[:, i["gaze_pitch"]] * 45.0
        d = gaze_vectors(a_y * yaw + b_y + c_y * pitch, a_p * pitch + b_p + c_p * yaw)
        E = self._eye_positions(X, S)
        if eye_shift_mm is not None:
            E = E + eye_shift_mm
        sx, sy, sw, sh = self.screen_
        mm_per_px = self.screen_width_mm / sw
        C0, eu, ev, n = self._screen_frame(o_x, o_y, theta)
        denom = d @ n
        denom = np.where(np.abs(denom) < 1e-6, np.copysign(1e-6, denom + 1e-12), denom)
        t = ((C0 - E) @ n) / denom
        P = E + t[:, None] * d
        rel = P - C0
        u = rel @ eu / mm_per_px + sx
        v = rel @ ev / mm_per_px + sy
        return np.stack([u, v], axis=1)

    # ------------------------------------------------------------------ fitting
    def _fit_params(self, X: np.ndarray, Y: np.ndarray, groups: np.ndarray) -> np.ndarray:
        from scipy.optimize import least_squares
        _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
        w = 1.0 / np.sqrt(counts[inv])           # every calibration dot / pursuit block counts the same
        w = w * math.sqrt(len(counts) / float(np.sum(w * w)))

        prior_mean, prior_sd = self._prior()

        def residuals(p):
            r = (self._project(X, p) - Y) * (w[:, None] / NOISE_PX)
            return np.concatenate([r.ravel(), (p - prior_mean) / prior_sd])

        p0 = prior_mean.copy()
        # start the offsets where the mean prediction lands on the mean target (keeps the solver local)
        best = None
        for b_y in (-10.0, 0.0, 10.0):
            for b_p in (-10.0, 0.0, 10.0):
                p0[1], p0[3] = b_y, b_p
                cost = float(np.sum(residuals(p0) ** 2))
                if best is None or cost < best[0]:
                    best = (cost, p0.copy())
        sol = least_squares(residuals, best[1], loss="soft_l1", f_scale=2.0, x_scale=prior_sd, max_nfev=2000)
        return sol.x

    def fit(self, X: np.ndarray, Y: np.ndarray, groups: np.ndarray | None = None,
            feature_names: Sequence[str] | None = None, screen=None) -> "GeometricGazeModel":
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        if X.ndim != 2 or Y.shape != (len(X), 2):
            raise ValueError(f"expected X (n, f) and Y (n, 2); got {X.shape} and {Y.shape}")
        if len(X) < MIN_SAMPLES:
            raise ValueError(f"need at least {MIN_SAMPLES} samples to fit, got {len(X)}")
        names = list(feature_names or [])
        missing = [n for n in REQUIRED if n not in names]
        if missing:
            raise ValueError(f"the geometric model needs features {missing}")
        self._idx = {n: names.index(n) for n in names}
        self.feature_names_ = names
        if screen is None:
            raise ValueError("the geometric model needs the screen rectangle")
        self.screen_ = (float(screen.x), float(screen.y), float(screen.width), float(screen.height))
        groups = default_groups(len(X)) if groups is None else np.asarray(groups)

        if self.cv and len(np.unique(groups)) >= 3:
            err, n = 0.0, 0
            for tr, te in GroupKFold(n_splits=min(5, len(np.unique(groups)))).split(X, Y, groups):
                part = self._fit_all(X[tr], Y[tr], groups[tr])
                err += float(np.linalg.norm(part._predict_raw(X[te]) - Y[te], axis=1).sum())
                n += len(te)
            self.cv_error_px_ = err / n
        full = self._fit_all(X, Y, groups)
        self.params_, self.residual_ = full.params_, full.residual_
        self.res_names_, self.iris_, self.alpha_ = full.res_names_, full.iris_, full.alpha_
        self.bounds_ = (screen.x - screen.width, screen.x + 2 * screen.width,
                        screen.y - screen.height, screen.y + 2 * screen.height)
        return self

    def _fit_all(self, X, Y, groups) -> "GeometricGazeModel":
        m = GeometricGazeModel(self.residual, self.screen_width_mm, self.frame, self.diag_fov_deg, cv=False,
                               screen_pose=self._pose(), iris_blend=getattr(self, "iris_blend", None))
        m._idx, m.screen_, m.feature_names_ = self._idx, self.screen_, self.feature_names_
        m.params_ = self._fit_params(X, Y, groups)
        if self.residual:
            has_iris = all(n in self._idx for n in IRIS_FEATURES)
            m.res_names_ = [n for n in (*RESIDUAL_FEATURES, *(IRIS_FEATURES if has_iris else ())) if n in self._idx]
            cols = [self._idx[n] for n in m.res_names_]
            m.residual_ = GazeRegressor().fit(X[:, cols], Y - m._project(X, m.params_), groups=groups,
                                              feature_names=m.res_names_)
            m.alpha_ = m.residual_.alpha_
            if has_iris:
                names = [*IRIS_FEATURES, *(["ear"] if "ear" in self._idx else [])]
                m.iris_ = GazeRegressor().fit(X[:, [self._idx[n] for n in names]], Y, groups=groups,
                                              feature_names=names)
        return m

    # ------------------------------------------------------------------ prediction
    def _predict_raw(self, X: np.ndarray, eye_shift_mm: np.ndarray | None = None) -> np.ndarray:
        pred = self._project(X, self.params_, eye_shift_mm)
        if self.residual_ is not None:
            names = getattr(self, "res_names_", None) or [n for n in RESIDUAL_FEATURES if n in self._idx]
            pred = pred + self.residual_.predict(X[:, [self._idx[n] for n in names]])
        iris = getattr(self, "iris_", None)                 # older pickles lack the field
        if iris is not None:
            cols = [self._idx[n] for n in iris.feature_names_] if getattr(iris, "feature_names_", None) else \
                [self._idx[n] for n in (*IRIS_FEATURES, "ear") if n in self._idx]
            w = self.blend_weight()
            pred = (1.0 - w) * pred + w * iris.predict(X[:, cols])
        return pred

    def predict(self, X: np.ndarray, eye_shift_mm: Sequence[float] | None = None) -> np.ndarray:
        """Screen points (logical px). `eye_shift_mm` moves the eye in camera mm (posture-sensitivity probe)."""
        if self.params_ is None:
            raise NotFittedError("GeometricGazeModel.predict called before fit (calibrate first)")
        shift = None if eye_shift_mm is None else np.asarray(eye_shift_mm, float)
        pred = self._predict_raw(np.atleast_2d(np.asarray(X, float)), shift)
        if self.bounds_ is not None:
            x0, x1, y0, y1 = self.bounds_
            pred[:, 0] = np.clip(pred[:, 0], x0, x1)
            pred[:, 1] = np.clip(pred[:, 1], y0, y1)
        return pred

    def refit_geometry(self, X: np.ndarray, Y: np.ndarray, groups: np.ndarray | None = None,
                       free: Sequence[str] = GEOMETRY_PARAMS) -> "GeometricGazeModel":
        """A copy with only the camera-placement parameters refitted to (X, Y) (a few re-anchor dots);
        everything learned about the person is kept. Priors pull toward the current values, so 9 dots
        are plenty for 5 parameters."""
        import copy
        from scipy.optimize import least_squares
        if self.params_ is None:
            raise NotFittedError("refit_geometry needs a fitted model")
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        base = self.params_.copy()
        k = [PARAM_NAMES.index(n) for n in free]
        w_blend = self.blend_weight() if getattr(self, "iris_", None) is not None else 0.0
        # prediction = (1 - w)·project(p) + C, with C (residual + iris part) independent of the geometry
        C = self._predict_raw(X) - (1.0 - w_blend) * self._project(X, base)
        groups = default_groups(len(X)) if groups is None else np.asarray(groups)
        _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
        w = 1.0 / np.sqrt(counts[inv])
        w = w * math.sqrt(len(counts) / float(np.sum(w * w)))

        def residuals(q):
            p = base.copy()
            p[k] = q
            r = ((1.0 - w_blend) * self._project(X, p) + C - Y) * (w[:, None] / NOISE_PX)
            return np.concatenate([r.ravel(), (q - base[k]) / PRIOR_SD[k]])

        sol = least_squares(residuals, base[k], loss="soft_l1", f_scale=2.0, x_scale=PRIOR_SD[k], max_nfev=500)
        m = copy.deepcopy(self)
        m.params_ = base.copy()
        m.params_[k] = sol.x
        return m

    def predict_one(self, x: np.ndarray) -> tuple[float, float]:
        p = self.predict(np.asarray(x, float).reshape(1, -1))[0]
        return float(p[0]), float(p[1])

    def params_dict(self) -> dict[str, float]:
        return {} if self.params_ is None else dict(zip(PARAM_NAMES, map(float, self.params_)))

    def eye_position_mm(self, X: np.ndarray) -> np.ndarray:
        """Estimated eye position(s) in camera mm (for reports and the sensitivity probe)."""
        return self._eye_positions(np.atleast_2d(np.asarray(X, float)), float(self.params_[-1]))


# --------------------------------------------------------------------------- model choice
# "geometric+res" is the default: it matches Ridge in the posture it was fitted in, and holds up better when
# the head moves and in later sessions.
MODEL_KINDS = ("geometric+res", "geometric", "ridge")
DEFAULT_MODEL = "geometric+res"


def supports_geometric(feature_names: Sequence[str] | None) -> bool:
    return bool(feature_names) and all(n in feature_names for n in REQUIRED)


def usable_pose(screen_pose, frame: tuple[int, int] | None, screen_width_mm: float | None):
    """The mirror measurement if it is good and was made at this camera resolution and screen width."""
    if screen_pose is None:
        return None
    if not getattr(screen_pose, "good", False):
        return None
    if not screen_pose.matches(tuple(frame) if frame else DEFAULT_FRAME, screen_width_mm or DEFAULT_SCREEN_WIDTH_MM):
        return None
    return screen_pose


def build_gaze_model(kind: str, feature_names: Sequence[str] | None = None,
                     screen_width_mm: float | None = None, frame: tuple[int, int] | None = None,
                     screen_pose=None, engine: str | None = None, iris_blend: float | None = None):
    """A fresh, unfitted gaze model of `kind`. Falls back to Ridge when the backend lacks the L2CS gaze
    angles + face box (e.g. MediaPipe) or the kind is unknown. `screen_pose` (a mirror measurement) pins
    the camera placement when it matches (usable_pose). The iris-Ridge weight is `iris_blend` if given, else
    the engine's (IRIS_BLEND_BY_ENGINE, default IRIS_BLEND); it is stored on the model."""
    if kind in ("geometric", "geometric+res") and supports_geometric(feature_names):
        return GeometricGazeModel(residual=(kind == "geometric+res"),
                                  screen_width_mm=screen_width_mm or DEFAULT_SCREEN_WIDTH_MM,
                                  frame=tuple(frame) if frame else DEFAULT_FRAME,
                                  screen_pose=usable_pose(screen_pose, frame, screen_width_mm),
                                  iris_blend=iris_blend_for(engine) if iris_blend is None else iris_blend)
    return GazeRegressor()


def model_kind(model) -> str:
    if isinstance(model, GeometricGazeModel):
        return "geometric+res" if model.residual else "geometric"
    return "ridge"
