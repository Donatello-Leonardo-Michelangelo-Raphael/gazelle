"""Feature vector → screen (x, y) regression, built to stay sane when you move.

    gaze features    (iris*, eyeLook*, gaze_*, ear)  → standardise → clip ±4σ → degree-2 polynomial
    context features (head_*, face_*)                → standardise (min spread) → clip ±4σ → linear only
                                                     → Ridge, α chosen by GroupKFold over calibration targets
    output                                           → clamped to [−1, 2] × screen size

Why: squared head/face terms + tiny calibration variance + near-duplicate samples (α → 0.001)
made the old model explode to ±30 000 px as soon as the user sat a little closer.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from threadpoolctl import threadpool_limits

MIN_SAMPLES = 10
CLIP_SIGMA = 4.0
CONTEXT_MIN_SCALE = 0.02      # head angles are /45, face pos/scale are frame fractions: 0.02 ≈ 1° / 2 % of frame
CONTEXT_PREFIXES = ("head_", "face_")


def split_feature_groups(feature_names: Sequence[str] | None, n_features: int) -> tuple[list[int], list[int]]:
    """(gaze indices, context indices). Without names every feature counts as gaze."""
    if not feature_names or len(feature_names) != n_features:
        return list(range(n_features)), []
    ctx = [i for i, n in enumerate(feature_names) if n.lower().startswith(CONTEXT_PREFIXES)]
    gaze = [i for i in range(n_features) if i not in ctx]
    return gaze, ctx


class ClipScaler(BaseEstimator, TransformerMixin):
    """Standardise with a floor on the spread, then clip to ±clip σ (bounds out-of-range inputs)."""

    def __init__(self, clip: float = CLIP_SIGMA, min_scale: float = 1e-6):
        self.clip = clip
        self.min_scale = min_scale

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = np.maximum(X.std(axis=0), self.min_scale)
        return self

    def transform(self, X):
        z = (np.asarray(X, float) - self.mean_) / self.scale_
        return np.clip(z, -self.clip, self.clip)


def build_feature_transform(gaze_idx: list[int], ctx_idx: list[int], degree: int = 2) -> ColumnTransformer:
    parts = [("gaze", Pipeline([("scale", ClipScaler()),
                                ("poly", PolynomialFeatures(degree=degree, include_bias=False))]), gaze_idx)]
    if ctx_idx:
        parts.append(("context", ClipScaler(min_scale=CONTEXT_MIN_SCALE), ctx_idx))
    return ColumnTransformer(parts)


def default_groups(n: int, n_blocks: int = 20) -> np.ndarray:
    """Contiguous blocks, so near-duplicate consecutive samples never sit on both sides of a CV split."""
    return np.minimum(np.arange(n) * n_blocks // max(n, 1), n_blocks - 1)


class GazeRegressor:
    def __init__(self, degree: int = 2, alphas: Sequence[float] | None = None):
        self.degree = degree
        self.alphas = np.asarray(alphas if alphas is not None else np.logspace(-2, 4, 13), float)
        self._model: Pipeline | None = None
        self.alpha_: float | None = None
        self.cv_error_px_: float | None = None
        self.bounds_: tuple[float, float, float, float] | None = None   # x_min, x_max, y_min, y_max
        self.feature_names_: list[str] | None = None

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------ fitting
    @staticmethod
    def _ridge_path_errors(Xtr, Ytr, Xte, Yte, alphas) -> np.ndarray:
        """Summed test error for every α from ONE SVD (identical to Ridge(fit_intercept=True) per α)."""
        xm, ym = Xtr.mean(axis=0), Ytr.mean(axis=0)
        U, s, Vt = np.linalg.svd(Xtr - xm, full_matrices=False)
        uty = U.T @ (Ytr - ym)
        xte = (Xte - xm) @ Vt.T
        out = np.empty(len(alphas))
        for k, a in enumerate(alphas):
            pred = xte @ ((s / (s * s + a))[:, None] * uty) + ym
            out[k] = np.linalg.norm(pred - Yte, axis=1).sum()
        return out

    def _select_alpha(self, X, Y, groups, gaze_idx, ctx_idx) -> tuple[float, float]:
        n_groups = len(np.unique(groups))
        if n_groups < 3:
            return float(np.median(self.alphas)), float("nan")
        errors = np.zeros(len(self.alphas))
        for train, test in GroupKFold(n_splits=min(5, n_groups)).split(X, Y, groups):
            ft = build_feature_transform(gaze_idx, ctx_idx, self.degree).fit(X[train])
            errors += self._ridge_path_errors(ft.transform(X[train]), Y[train], ft.transform(X[test]),
                                              Y[test], self.alphas)
        errors /= len(X)
        best = int(np.argmin(errors))
        return float(self.alphas[best]), float(errors[best])

    def fit(self, X: np.ndarray, Y: np.ndarray, groups: np.ndarray | None = None,
            feature_names: Sequence[str] | None = None, screen=None) -> "GazeRegressor":
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        if X.ndim != 2 or Y.ndim != 2 or Y.shape[1] != 2:
            raise ValueError(f"expected X (n, f) and Y (n, 2); got {X.shape} and {Y.shape}")
        if len(X) != len(Y):
            raise ValueError(f"X has {len(X)} rows but Y has {len(Y)}")
        if len(X) < MIN_SAMPLES:
            raise ValueError(f"need at least {MIN_SAMPLES} samples to fit, got {len(X)}")
        groups = default_groups(len(X)) if groups is None else np.asarray(groups)
        gaze_idx, ctx_idx = split_feature_groups(feature_names, X.shape[1])
        # OpenBLAS's default 12 threads make these small SVDs ~8x SLOWER on a 12-thread laptop CPU
        with threadpool_limits(limits=1, user_api="blas"):
            self.alpha_, self.cv_error_px_ = self._select_alpha(X, Y, groups, gaze_idx, ctx_idx)
            self._model = Pipeline([("features", build_feature_transform(gaze_idx, ctx_idx, self.degree)),
                                    ("ridge", Ridge(alpha=self.alpha_))]).fit(X, Y)
        self.feature_names_ = list(feature_names) if feature_names else None
        if screen is not None:
            self.bounds_ = (screen.x - screen.width, screen.x + 2 * screen.width,
                            screen.y - screen.height, screen.y + 2 * screen.height)
        return self

    # ------------------------------------------------------------------ prediction
    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise NotFittedError("GazeRegressor.predict called before fit (calibrate first)")
        pred = self._model.predict(np.atleast_2d(np.asarray(X, float)))
        if self.bounds_ is not None:
            x0, x1, y0, y1 = self.bounds_
            pred[:, 0] = np.clip(pred[:, 0], x0, x1)
            pred[:, 1] = np.clip(pred[:, 1], y0, y1)
        return pred

    def predict_one(self, x: np.ndarray) -> tuple[float, float]:
        p = self.predict(np.asarray(x, float).reshape(1, -1))[0]
        return float(p[0]), float(p[1])
