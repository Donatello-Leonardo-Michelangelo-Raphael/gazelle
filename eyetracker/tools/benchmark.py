"""Offline benchmark: score a gaze pipeline (extractor → regressor → filter) on recorded sessions.

    python -m eyetracker.tools.benchmark --train <calib session> [...] [--test <session> ...]
                                         [--extractor mediapipe|l2cs|unigaze|cached:<key>]
                                         [--filter none|one_euro|kalman|...] [--strength 0.5] [--json out.json]
                                         [--model ridge|geometric|geometric+res] [--reanchor K]

* Features are extracted from the recorded LOSSLESS face crops and cached per session
  (<session>/cache/<extractor key>.npz), so trying a new filter or regressor is instant.
* Position features (face_cx/face_cy/face_scale/face_size) are mapped from crop coordinates back to
  full-frame coordinates, so they match what the live app computes on whole frames.
* Every test session is labelled "same" (it was also used for training: only its held-out validation dots
  are scored) or "cross" (never seen in training: all fixation targets are scored). Cross-session numbers
  are the honest ones: most webcam error is posture-dependent bias that only shows up after re-seating.
* --model picks the gaze model (model/geometric.py MODEL_KINDS; default ridge, the historical baseline).
* --grid-pass 1 [2 …] trains on only those passes over the grid (calibrations record every grid point 3×).
* --reanchor K also scores cross sessions after a K-dot re-anchor (model/corrector.py fit_anchor): the
  per-axis scale + offset is fitted on K of the session's fixation targets and scored on the rest,
  averaged over REANCHOR_DRAWS random choices of the K dots (column re°).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from eyetracker.backends.base import FeatureResult
from eyetracker.recording.session import Session, load_session

DEFAULT_PX_PER_DEG = 46.8
SETTLE_S = {"grid": 0.4, "validation": 0.4, "accuracy": 0.4, "pursuit": 1.0, "head": 0.5, "posture": 0.6}
TRAIN_PHASES = ("grid", "pursuit", "head")
FIXATION_PHASES = ("grid", "validation", "accuracy", "posture")
HELD_OUT_PHASES = ("validation", "accuracy", "posture")      # posture = the calibration's "after you moved" dots
PURSUIT_LAG_S = 0.1
BLINK_REL_EAR = 0.6           # same rule as calibration: frame dropped if EAR < 0.6 × segment median
CACHE_DIR = "cache"
CACHE_VERSION = 1
REANCHOR_DRAWS = 50
LATENCY_TOL_DEG = 1.0


# =========================================================================== extractors
class Extractor(Protocol):
    """Turns one recorded face crop into a FeatureResult whose features match the live app's."""
    key: str                      # cache key, e.g. "mediapipe-v1"
    feature_names: list[str]

    def extract(self, crop_bgr: np.ndarray, row, session: Session) -> FeatureResult: ...

    def close(self) -> None: ...


def crop_to_frame_features(features: np.ndarray, names: Sequence[str], crop_box: tuple[int, int, int, int],
                           crop_shape: tuple[int, int], frame_wh: tuple[int, int], y_units: str) -> np.ndarray:
    """Map position features computed on a crop back to full-frame coordinates.

    crop_box = (x1, y1, x2, y2) of the crop in the full frame (native px); crop_shape = (h, w) of the crop
    image; frame_wh = full-frame (W, H). y_units says how the backend expresses vertical positions:

    * "width"  (MediaPipe): x and y are both in units of the image WIDTH (aspect-correct landmarks):
        face_cx = mean x / w,  face_cy = mean y / w,  face_scale = eye-corner distance / w
    * "height" (L2CS): face_cx = box cx / w, face_cy = box cy / h, face_size = box width / w

    With crop width cw and height ch, a crop coordinate c maps to the frame by x = x1 + c·cw, y = y1 + c'·ch.
    Gaze features (iris position, blendshapes, gaze angles, EAR, head pose) are translation/scale
    invariant and are left untouched.
    """
    f = np.array(features, float, copy=True)
    x1, y1, _, _ = crop_box
    ch, cw = crop_shape
    W, H = frame_wh
    for i, n in enumerate(names):
        if n == "face_cx":
            f[i] = (x1 + f[i] * cw) / W
        elif n == "face_cy":
            if y_units == "width":           # value = y_px_crop / cw
                f[i] = (y1 + f[i] * cw) / W
            else:                            # value = y_px_crop / ch
                f[i] = (y1 + f[i] * ch) / H
        elif n in ("face_scale", "face_size"):
            f[i] = f[i] * cw / W
    return f


class BackendCropExtractor:
    """Runs a live GazeBackend (MediaPipe, in-process L2CS) on recorded crops."""

    def __init__(self, backend, key: str, y_units: str):
        self.backend = backend
        self.key = key
        self.y_units = y_units
        self.feature_names = list(backend.feature_names)

    def extract(self, crop_bgr: np.ndarray, row, session: Session) -> FeatureResult:
        W, H = session.meta.actual_resolution or (crop_bgr.shape[1], crop_bgr.shape[0])
        if getattr(self.backend, "accepts_origin", False) and row.crop_box is not None:
            # engines that model the camera geometry (UniGaze's normalisation) need the crop's place in the frame
            res = self.backend.extract(crop_bgr, origin=row.crop_box[:2], frame_wh=(W, H))
        else:
            res = self.backend.extract(crop_bgr)
        if res.features is None or row.crop_box is None:
            return res
        res.features = crop_to_frame_features(res.features, self.feature_names, row.crop_box,
                                              crop_bgr.shape[:2], (W, H), self.y_units)
        return res

    def close(self) -> None:
        self.backend.close()


UNIGAZE_SPECS = ("unigaze", "unigaze-cpu", "unigaze-flip", "unigaze-flip-cpu", "unigaze-noflip", "unigaze-noflip-cpu")


def unigaze_extractor_key(spec: str) -> tuple[str, bool]:
    """(cache key, flip_tta) for a UniGaze extractor spec. 'unigaze' follows the app default
    (unigaze_backend.FLIP_TTA, off); '-flip' / '-noflip' force it. Flip averaging caches under v2; no flip
    keeps the v1 key, so caches extracted before flip averaging are reused."""
    from eyetracker.backends.unigaze_backend import FLIP_TTA, preprocess_tag    # numpy-only import, no torch
    flip = True if "-flip" in spec else False if "-noflip" in spec else FLIP_TTA
    return f"unigaze-{'v2' if flip else 'v1'}-{preprocess_tag(flip)}", flip


def make_extractor(spec: str) -> Extractor:
    """'mediapipe' | 'l2cs' | 'l2cs-cpu' | 'unigaze[-flip|-noflip][-cpu]'.
    Raises BackendUnavailableError when the engine can't run here."""
    if spec == "mediapipe":
        from eyetracker.backends.mediapipe_backend import MediaPipeBackend
        return BackendCropExtractor(MediaPipeBackend(), "mediapipe-v1", "width")
    if spec in ("l2cs", "l2cs-cpu"):
        from eyetracker.backends.l2cs_backend import PREPROCESS, L2CSBackend    # in-process: fine offline
        key = f"l2cs-v1-{PREPROCESS}" if PREPROCESS else "l2cs-v1"            # preprocessing changes features
        return BackendCropExtractor(L2CSBackend(device="cpu" if spec == "l2cs-cpu" else "cuda"), key, "height")
    if spec in UNIGAZE_SPECS:
        from eyetracker.backends.unigaze_backend import UniGazeBackend
        key, flip = unigaze_extractor_key(spec)
        return BackendCropExtractor(UniGazeBackend(device="cpu" if spec.endswith("-cpu") else "cuda", flip_tta=flip),
                                    key, "height")
    raise ValueError(f"unknown extractor {spec!r}; expected mediapipe, l2cs(-cpu), unigaze(-noflip)(-cpu) or "
                     "cached:<key>")


# =========================================================================== per-session features
@dataclass
class SessionFeatures:
    key: str
    names: list[str]
    X: np.ndarray                 # (n_frames, n_features), NaN rows where no face
    face_found: np.ndarray        # (n_frames,) bool
    ear: np.ndarray               # (n_frames,) float

    def result(self, i: int) -> FeatureResult:
        if not self.face_found[i]:
            return FeatureResult.no_face()
        return FeatureResult(features=self.X[i], face_found=True, eye_openness=float(self.ear[i]))


def cache_path(session: Session, key: str) -> Path:
    return session.path / CACHE_DIR / f"{key}.npz"


def save_features(session: Session, feats: SessionFeatures) -> Path:
    path = cache_path(session, feats.key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, X=feats.X, face_found=feats.face_found, ear=feats.ear,
                        names=np.array(feats.names, dtype=str), version=CACHE_VERSION,
                        idx=np.array([f.idx for f in session.frames], int))
    tmp.replace(path)
    return path


def load_features(session: Session, key: str) -> SessionFeatures | None:
    """Cached features, or None if missing / stale (frame count or version changed)."""
    path = cache_path(session, key)
    if not path.exists():
        return None
    with np.load(path) as z:
        if int(z["version"]) != CACHE_VERSION or len(z["idx"]) != len(session.frames):
            return None
        return SessionFeatures(key, [str(n) for n in z["names"]], z["X"].astype(float),
                               z["face_found"].astype(bool), z["ear"].astype(float))


def extract_session(session: Session, extractor: Extractor, use_cache: bool = True) -> SessionFeatures:
    if use_cache:
        cached = load_features(session, extractor.key)
        if cached is not None:
            return cached
    n, nf = len(session.frames), len(extractor.feature_names)
    X = np.full((n, nf), np.nan)
    found = np.zeros(n, bool)
    ear = np.zeros(n)
    for i, row in enumerate(session.frames):
        crop = session.crop(i)
        if crop is None:
            continue
        res = extractor.extract(crop, row, session)
        if res.face_found and res.features is not None:
            X[i], found[i], ear[i] = res.features, True, res.eye_openness
    feats = SessionFeatures(extractor.key, list(extractor.feature_names), X, found, ear)
    if use_cache:
        save_features(session, feats)
    return feats


# =========================================================================== geometry helpers
def px_per_deg_for(session: Session) -> float:
    """meta.extra['px_per_deg'], else from screen width (cm) + viewing distance, else 46.8."""
    extra = session.meta.extra or {}
    if extra.get("px_per_deg"):
        return float(extra["px_per_deg"])
    width_px = (session.meta.screen or {}).get("width")
    if width_px and extra.get("screen_width_cm") and extra.get("viewing_distance_cm"):
        from eyetracker.geometry import px_per_degree
        return px_per_degree(int(width_px), float(extra["screen_width_cm"]), float(extra["viewing_distance_cm"]))
    return DEFAULT_PX_PER_DEG


def screen_rect_for(session: Session):
    s = session.meta.screen or {}
    if not s.get("width"):
        return None
    from eyetracker.geometry import ScreenRect
    return ScreenRect(int(s.get("x", 0)), int(s.get("y", 0)), int(s["width"]), int(s["height"]))


@dataclass
class TargetSegment:
    phase: str
    segment: int
    target: tuple[float, float]
    idx: np.ndarray               # all frame indices of the segment (time order)
    settled: np.ndarray           # indices after the settle time


def target_segments(session: Session, phases: Sequence[str]) -> list[TargetSegment]:
    """Contiguous runs of frames with the same (phase, segment), restricted to `phases`."""
    out: list[TargetSegment] = []
    frames = session.frames
    i = 0
    while i < len(frames):
        f = frames[i]
        j = i + 1
        while j < len(frames) and frames[j].phase == f.phase and frames[j].segment == f.segment:
            j += 1
        if f.phase in phases and f.target is not None:
            idx = np.arange(i, j)
            t0 = frames[i].t_capture
            settle = SETTLE_S.get(f.phase, 0.4)
            settled = np.array([k for k in idx if frames[k].t_capture - t0 >= settle], int)
            out.append(TargetSegment(f.phase, -1 if f.segment is None else f.segment, f.target, idx, settled))
        i = j
    return out


# =========================================================================== training
def segment_labels(session: Session) -> dict[int, str]:
    """Segment id → schedule label ("on", "on2", "val", …) from meta.json, {} for older recordings."""
    segs = (session.meta.extra or {}).get("segments") or []
    return {int(s["segment"]): str(s.get("label", "")) for s in segs if "segment" in s}


def grid_pass_of(label: str) -> int:
    """Pass number of a grid/validation label: "on"/"val" → 1, "on2" → 2, "on3" → 3."""
    return int(label[-1]) if label and label[-1].isdigit() else 1


def calibration_samples(session: Session, feats: SessionFeatures, group_offset: int = 0,
                        grid_pass: int | Sequence[int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(X, Y, groups) from a calibration session, cleaned like the live calibration (settle, blinks,
    per-dot outliers; pursuit labels lagged by PURSUIT_LAG_S). `grid_pass` keeps only those passes over the
    grid (1, or e.g. (1, 2)), to measure what more passes add; warm-up dots are never used."""
    from eyetracker.calibration.routine import SampleCollector
    X, Y, G = [], [], []
    t_all = np.array([f.t_capture for f in session.frames])
    labels = segment_labels(session) if grid_pass is not None else {}
    keep = None if grid_pass is None else ({int(grid_pass)} if np.isscalar(grid_pass) else set(map(int, grid_pass)))
    for seg in target_segments(session, TRAIN_PHASES):
        if keep is not None and seg.phase == "grid" and grid_pass_of(labels.get(seg.segment, "on")) not in keep:
            continue
        recs = [(session.frames[k].t_capture, feats.result(k)) for k in seg.settled]
        cleaned = SampleCollector._clean(recs, outliers=(seg.phase == "grid"))
        t0 = session.frames[seg.idx[0]].t_capture
        for t, r in cleaned:
            if seg.phase == "pursuit":
                target = _target_at(session, seg.idx, t_all, t - PURSUIT_LAG_S)
                group = group_offset + 100_000 + seg.segment * 1000 + int((t - t0) // 1.0)
            else:
                target = seg.target
                group = group_offset + seg.segment
            X.append(r.features)
            Y.append(target)
            G.append(group)
    nf = len(feats.names)
    return (np.vstack(X) if X else np.empty((0, nf)), np.array(Y, float).reshape(-1, 2), np.array(G, int))


def _target_at(session: Session, idx: np.ndarray, t_all: np.ndarray, t: float) -> tuple[float, float]:
    """Recorded (moving) target position at time t, linearly interpolated within the segment."""
    ts = t_all[idx]
    tx = np.array([session.frames[k].target_x for k in idx], float)
    ty = np.array([session.frames[k].target_y for k in idx], float)
    return float(np.interp(t, ts, tx)), float(np.interp(t, ts, ty))


def screen_width_mm_for(session: Session) -> float | None:
    cm = (session.meta.extra or {}).get("screen_width_cm")
    return 10.0 * float(cm) if cm else None


def extractor_engine(spec: str) -> str | None:
    """The gaze engine behind an extractor spec or cache key ('unigaze-cpu', 'cached:unigaze-v1-...' ->
    'unigaze'), for the engine's iris-blend weight; None if it can't be told (ad-hoc cache keys)."""
    head = spec.split(":", 1)[1] if spec.startswith("cached:") else spec
    head = head.split("-", 1)[0]
    return head if head in ("mediapipe", "l2cs", "unigaze") else None


def fit_regressor(sessions: Sequence[Session], feats: Sequence[SessionFeatures], model: str = "ridge",
                  grid_pass: int | Sequence[int] | None = None, engine: str | None = None,
                  iris_blend: float | None = None):
    """`iris_blend` overrides the engine's iris-Ridge weight (geometric.IRIS_BLEND_BY_ENGINE)."""
    from eyetracker.model.geometric import build_gaze_model
    parts = [calibration_samples(s, f, group_offset=k * 1_000_000, grid_pass=grid_pass)
             for k, (s, f) in enumerate(zip(sessions, feats))]
    X = np.vstack([p[0] for p in parts])
    Y = np.vstack([p[1] for p in parts])
    G = np.concatenate([p[2] for p in parts])
    if len(X) == 0:
        raise ValueError("no usable calibration samples in the training sessions")
    m = build_gaze_model(model, feats[0].names, screen_width_mm_for(sessions[0]),
                         sessions[0].meta.actual_resolution, engine=engine, iris_blend=iris_blend)
    return m.fit(X, Y, groups=G, feature_names=feats[0].names, screen=screen_rect_for(sessions[0]))


def reanchor_error_deg(pairs: list[tuple[np.ndarray, np.ndarray]], k: int, screen, ppd: float,
                       draws: int = REANCHOR_DRAWS, seed: int = 0) -> float:
    """Mean error on the remaining targets after fitting a re-anchor on k of them (random draws)."""
    from eyetracker.model.corrector import apply_anchor, fit_anchor
    if k <= 0 or len(pairs) <= k or screen is None:
        return math.nan
    T = np.array([t for t, _ in pairs], float) - [screen.x, screen.y]
    P = np.array([p for _, p in pairs], float) - [screen.x, screen.y]
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(draws):
        pick = rng.choice(len(pairs), size=k, replace=False)
        rest = np.setdiff1d(np.arange(len(pairs)), pick)
        A = fit_anchor(P[pick], T[pick], screen.width, screen.height)
        errs.append(float(np.linalg.norm(apply_anchor(A, P[rest]) - T[rest], axis=1).mean()) / ppd)
    return float(np.mean(errs))


def fixation_noise_px(sessions: Sequence[Session], feats: Sequence[SessionFeatures], regressor) -> tuple[float, float] | None:
    """Per-axis frame-to-frame noise (px) during training grid fixations: median of per-dot SDs.
    Fed to filters that take measured noise (e.g. a fixation-aware filter)."""
    sds = []
    for s, f in zip(sessions, feats):
        P = predict_session(s, f, regressor)
        for seg in target_segments(s, ("grid",)):
            good = seg.settled[np.isfinite(P[seg.settled, 0])] if len(seg.settled) else seg.settled
            if len(good) >= 3:
                sds.append(P[good].std(axis=0))
    if not sds:
        return None
    m = np.median(np.array(sds), axis=0)
    return float(m[0]), float(m[1])


# =========================================================================== prediction + filtering
def make_point_filter(kind: str | None, strength: float = 0.5, noise_px=None):
    if not kind or kind == "none":
        return None
    from eyetracker.model.filters import make_filter
    if noise_px is not None:
        try:
            return make_filter(kind, strength, noise_px=noise_px)
        except TypeError:          # older make_filter without noise support
            pass
    return make_filter(kind, strength)


def predict_session(session: Session, feats: SessionFeatures, regressor, filt=None) -> np.ndarray:
    """Per-frame (x, y) predictions, NaN where no face. The filter runs over consecutive face frames
    and is reset after every face loss (as the live engine does on a state change)."""
    n = len(session.frames)
    P = np.full((n, 2), np.nan)
    ok = feats.face_found
    if ok.any():
        P[ok] = regressor.predict(feats.X[ok])
    if filt is None:
        return P
    out = np.full_like(P, np.nan)
    prev_ok = False
    for i in range(n):
        if not ok[i]:
            prev_ok = False
            continue
        if not prev_ok:
            filt.reset()
        out[i] = filt.filter(P[i, 0], P[i, 1], session.frames[i].t_capture)
        prev_ok = True
    return out


# =========================================================================== metrics (pure)
def target_metrics(target: tuple[float, float], P_settled: np.ndarray, ppd: float) -> dict[str, float]:
    """Accuracy + precision for one fixation target. P_settled: (n, 2) predictions after settle (no NaN)."""
    t = np.asarray(target, float)
    mean = P_settled.mean(axis=0)
    dev = P_settled - mean
    s2s = np.diff(P_settled, axis=0)
    return {
        "err_deg": float(np.linalg.norm(mean - t)) / ppd,
        "err_x_deg": float(abs(mean[0] - t[0])) / ppd,
        "err_y_deg": float(abs(mean[1] - t[1])) / ppd,
        "frame_err_deg": float(np.linalg.norm(P_settled - t, axis=1).mean()) / ppd,
        "sd_deg": float(np.sqrt((dev ** 2).sum(axis=1).mean())) / ppd,
        "s2s_deg": float(np.sqrt((s2s ** 2).sum(axis=1).mean())) / ppd if len(s2s) else math.nan,
        "n": float(len(P_settled)),
    }


def latency_frames(P_segment: np.ndarray, steady: np.ndarray, ppd: float, tol_deg: float = LATENCY_TOL_DEG) -> float:
    """Frames from the segment start until the prediction first comes within tol of its own steady state
    (the settled mean). Measures filter lag independently of bias. NaN frames are skipped."""
    d = np.linalg.norm(P_segment - steady, axis=1) / ppd
    for k, v in enumerate(d):
        if np.isfinite(v) and v <= tol_deg:
            return float(k)
    return math.nan


def summarize(per_target: list[dict[str, float]]) -> dict[str, float]:
    if not per_target:
        return {}
    keys = ("err_deg", "err_x_deg", "err_y_deg", "frame_err_deg")
    out = {k: float(np.mean([m[k] for m in per_target])) for k in keys}
    w = np.array([m["n"] for m in per_target])
    for k in ("sd_deg", "s2s_deg"):      # RMS pooled over frames
        v = np.array([m[k] for m in per_target])
        good = np.isfinite(v) & (w > 0)
        out[k] = float(np.sqrt((v[good] ** 2 * w[good]).sum() / w[good].sum())) if good.any() else math.nan
    out["n_targets"] = float(len(per_target))
    return out


# =========================================================================== evaluation
@dataclass
class EvalResult:
    session: str
    kind: str
    split: str                                   # "same" | "cross"
    px_per_deg: float
    face_pct: float
    overall: dict[str, float]
    by_phase: dict[str, dict[str, float]] = field(default_factory=dict)
    latency_frames: float = math.nan


def evaluate_session(session: Session, feats: SessionFeatures, regressor, same: bool,
                     filt=None, reanchor: int = 0) -> EvalResult:
    ppd = px_per_deg_for(session)
    P = predict_session(session, feats, regressor, filt)
    phases = HELD_OUT_PHASES if same else FIXATION_PHASES
    segs = target_segments(session, phases)
    per_target, by_phase, lat, pairs = [], {}, [], []
    n_all = n_face = 0
    prev_target = None
    for seg in segs:
        n_all += len(seg.idx)
        n_face += int(feats.face_found[seg.idx].sum())
        good = seg.settled[np.isfinite(P[seg.settled, 0])] if len(seg.settled) else seg.settled
        if len(good):                                   # drop blinks like calibration does (honest otherwise)
            med_ear = float(np.median(feats.ear[good]))
            good = good[feats.ear[good] >= BLINK_REL_EAR * med_ear]
        if len(good) >= 2:
            m = target_metrics(seg.target, P[good], ppd)
            per_target.append(m)
            pairs.append((np.asarray(seg.target, float), P[good].mean(axis=0)))
            by_phase.setdefault(seg.phase, []).append(m)
            if prev_target is not None and prev_target != seg.target:
                lat.append(latency_frames(P[seg.idx], P[good].mean(axis=0), ppd))
        prev_target = seg.target
    lat_ok = [v for v in lat if np.isfinite(v)]
    overall = summarize(per_target)
    if reanchor and not same and overall:
        overall["reanchor_err_deg"] = reanchor_error_deg(pairs, reanchor, screen_rect_for(session), ppd)
    return EvalResult(
        session=session.path.name, kind=session.kind, split="same" if same else "cross", px_per_deg=ppd,
        face_pct=100.0 * n_face / n_all if n_all else math.nan, overall=overall,
        by_phase={k: summarize(v) for k, v in by_phase.items()},
        latency_frames=float(np.median(lat_ok)) if lat_ok else math.nan,
    )


def get_features(session: Session, spec: str, extractor: Extractor | None, use_cache: bool) -> SessionFeatures:
    if spec.startswith("cached:"):
        key = spec.split(":", 1)[1]
        feats = load_features(session, key)
        if feats is None:
            raise FileNotFoundError(f"no cached features '{key}' for session {session.path.name}")
        return feats
    assert extractor is not None
    return extract_session(session, extractor, use_cache=use_cache)


def run_benchmark(train: Sequence[Path | str], test: Sequence[Path | str] | None = None,
                  extractor: str = "mediapipe", filter_kind: str | None = None, strength: float = 0.5,
                  use_cache: bool = True, model: str = "ridge", reanchor: int = 0,
                  grid_pass: int | Sequence[int] | None = None,
                  iris_blend: float | None = None) -> list[EvalResult]:
    """`iris_blend` None = the extractor engine's default weight (extractor_engine, IRIS_BLEND_BY_ENGINE)."""
    train_s = [load_session(p) for p in train]
    test_s = [load_session(p) for p in (test or train)]
    ext = None if extractor.startswith("cached:") else make_extractor(extractor)
    try:
        train_f = [get_features(s, extractor, ext, use_cache) for s in train_s]
        reg = fit_regressor(train_s, train_f, model, grid_pass, engine=extractor_engine(extractor),
                            iris_blend=iris_blend)
        noise = fixation_noise_px(train_s, train_f, reg)
        train_paths = {s.path.resolve() for s in train_s}
        results = []
        for s in test_s:
            f = get_features(s, extractor, ext, use_cache)
            if f.names != train_f[0].names:
                raise ValueError(f"feature names differ between training and {s.path.name}")
            filt = make_point_filter(filter_kind, strength, noise_px=noise)
            results.append(evaluate_session(s, f, reg, s.path.resolve() in train_paths, filt, reanchor))
        return results
    finally:
        if ext is not None:
            ext.close()


# =========================================================================== output
def _fmt(v: float, nd: int = 2) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def format_table(results: Sequence[EvalResult]) -> str:
    head = (f"{'session':<34} {'split':<5} {'acc°':>5} {'x°':>5} {'y°':>5} {'frame°':>6} "
            f"{'SD°':>5} {'S2S°':>5} {'lat':>4} {'face%':>5} {'tgts':>4}")
    show_re = any("reanchor_err_deg" in r.overall for r in results)
    if show_re:
        head += f" {'re°':>5}"
    lines = [head, "-" * len(head)]
    for r in results:
        o = r.overall
        lines.append(f"{r.session[:34]:<34} {r.split:<5} {_fmt(o.get('err_deg')):>5} {_fmt(o.get('err_x_deg')):>5} "
                     f"{_fmt(o.get('err_y_deg')):>5} {_fmt(o.get('frame_err_deg')):>6} {_fmt(o.get('sd_deg')):>5} "
                     f"{_fmt(o.get('s2s_deg')):>5} {_fmt(r.latency_frames, 0):>4} {_fmt(r.face_pct, 0):>5} "
                     f"{_fmt(o.get('n_targets'), 0):>4}"
                     + (f" {_fmt(o.get('reanchor_err_deg')):>5}" if show_re else ""))
    for split in ("same", "cross"):
        rows = [r.overall for r in results if r.split == split and r.overall]
        if rows:
            lines.append(f"{'MEAN ' + split:<34} {split:<5} {_fmt(np.mean([o['err_deg'] for o in rows])):>5} "
                         f"{_fmt(np.mean([o['err_x_deg'] for o in rows])):>5} "
                         f"{_fmt(np.mean([o['err_y_deg'] for o in rows])):>5} "
                         f"{_fmt(np.mean([o['frame_err_deg'] for o in rows])):>6} "
                         f"{_fmt(np.nanmean([o['sd_deg'] for o in rows])):>5} "
                         f"{_fmt(np.nanmean([o['s2s_deg'] for o in rows])):>5}"
                         + (f" {'':>4} {'':>5} {'':>4} {_fmt(np.nanmean([o.get('reanchor_err_deg', math.nan) for o in rows])):>5}"
                            if show_re and split == "cross" else ""))
    return "\n".join(lines)


def results_to_json(results: Sequence[EvalResult]) -> list[dict[str, Any]]:
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v
    return [clean(r.__dict__.copy()) for r in results]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eyetracker.tools.benchmark", description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", nargs="+", required=True, help="calibration session folder(s) to fit on")
    ap.add_argument("--test", nargs="+", help="session folder(s) to score (default: the training sessions)")
    ap.add_argument("--extractor", default="mediapipe", help="mediapipe | l2cs | l2cs-cpu | unigaze[-cpu] (app default, no flip) | "
                    "unigaze-flip[-cpu] | unigaze-noflip[-cpu] | cached:<key>")
    ap.add_argument("--filter", default="none", help="none | one_euro | kalman | any make_filter kind")
    ap.add_argument("--strength", type=float, default=0.5)
    ap.add_argument("--no-cache", action="store_true", help="re-extract features even if cached")
    ap.add_argument("--json", type=Path, help="also write results as JSON")
    ap.add_argument("--model", default="ridge", help="ridge | geometric | geometric+res (model/geometric.py)")
    ap.add_argument("--reanchor", type=int, default=0, metavar="K",
                    help="also score cross sessions after a K-dot re-anchor (column re°)")
    ap.add_argument("--grid-pass", type=int, nargs="+", choices=(1, 2, 3), default=None,
                    help="train on only these passes over the grid, e.g. 1 or 1 2 (default: all)")
    ap.add_argument("--iris-blend", type=float, default=None, metavar="W",
                    help="iris-Ridge weight of the geometric+res model (default: the engine's, "
                         "e.g. 0.15 for UniGaze, 0.3 otherwise)")
    a = ap.parse_args(argv)
    from eyetracker.backends.base import BackendUnavailableError
    try:
        results = run_benchmark(a.train, a.test, a.extractor, a.filter, a.strength, use_cache=not a.no_cache,
                                model=a.model, reanchor=a.reanchor, grid_pass=a.grid_pass,
                                iris_blend=a.iris_blend)
    except (BackendUnavailableError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_table(results))
    if a.json:
        a.json.write_text(json.dumps(results_to_json(results), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
