"""Quick re-anchor: bring a calibration up to date from the 9 dots of an accuracy test (~15 s).

Why: a calibration doesn't carry over well to a new posture or new light. Refitting the geometric model from
scratch on the 9 dots ("refit") usually recovers more than a per-axis scale + offset ("anchor").

The geometric model's physical priors are what make 9 dots enough. So: when the profile's backend has
the L2CS angles + face box, propose a refit; otherwise (Ridge on MediaPipe) an anchor. Either way the
proposal carries an honest leave-one-dot-out score, and is only applied when it beats what tracking
shows now.

A third option, "geometry", keeps the calibrated model and refits only where the camera
sits relative to the screen (GeometricGazeModel.refit_geometry: position, tilt, angle offsets). That is
what changes when the webcam clip slides or the camera is re-mounted, and it keeps everything a full
calibration learned about the person (residual, iris blend, head-motion data). All options are scored
leave-one-dot-out and the best one is proposed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from eyetracker.geometry import ScreenRect
from eyetracker.model.onscreen import GazeState

MIN_DOTS = 5                # fewer dots with gaze data: no proposal
MIN_FRAMES = 3              # frames per dot (after the settle time and blink removal)
MIN_GAIN_DEG = 0.3          # applied (automatically, or offered) only if it beats today's mapping by this
BLINK_REL_EAR = 0.6         # same rule as calibration: frame dropped if EAR < 0.6 × the dot's median


@dataclass
class DotData:
    target: tuple[float, float]
    X: np.ndarray               # (n, f) features
    raw0: np.ndarray            # (n, 2) model output before any correction


@dataclass
class QuickProposal:
    kind: str                   # "refit" (new gaze model) | "anchor" (per-axis scale + offset)
    current_deg: float          # mean error per dot with today's mapping (what tracking shows now)
    new_deg: float              # leave-one-dot-out mean error per dot after applying it
    n_dots: int
    model: object | None = None             # kind == "refit": the fitted gaze model
    anchor: np.ndarray | None = None        # kind == "anchor": [[sx, ox], [sy, oy]]
    posture_ref: dict[str, float] = field(default_factory=dict)   # head/face medians on the dots
    alternatives: dict[str, float] = field(default_factory=dict)  # LOO ° of every option tried (log)

    @property
    def helps(self) -> bool:
        return self.new_deg <= self.current_deg - MIN_GAIN_DEG


def collect_dots(targets: Sequence[tuple[float, float]], samples: Sequence[Sequence]) -> list[DotData]:
    """Per dot: the settled frames that have features and a raw prediction, blinks removed."""
    out = []
    for target, ss in zip(targets, samples):
        rows = [s for s in ss if s.state is not GazeState.NO_FACE and getattr(s, "features", None) is not None
                and getattr(s, "raw0", None) is not None]
        if rows:
            ear = np.array([s.eye_openness or 0.0 for s in rows], float)
            med = float(np.median(ear))
            if med > 0:
                rows = [s for s, e in zip(rows, ear) if e >= BLINK_REL_EAR * med]
        if len(rows) >= MIN_FRAMES:
            out.append(DotData((float(target[0]), float(target[1])),
                               np.vstack([np.asarray(s.features, float) for s in rows]),
                               np.array([s.raw0 for s in rows], float).reshape(-1, 2)))
    return out


def _stack(dots: Sequence[DotData]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.vstack([d.X for d in dots])
    Y = np.vstack([np.repeat(np.array([d.target]), len(d.X), axis=0) for d in dots])
    G = np.concatenate([np.full(len(d.X), i) for i, d in enumerate(dots)])
    return X, Y, G


def fit_refit_model(dots: Sequence[DotData], feature_names: Sequence[str], screen: ScreenRect,
                    screen_width_mm: float | None, frame: tuple[int, int] | None, kind: str = "geometric+res",
                    screen_pose=None, iris_blend: float | None = None, engine: str | None = None):
    """`iris_blend` (the calibrated model's weight, see base_blend) wins over `engine`'s default."""
    from eyetracker.model.geometric import build_gaze_model
    X, Y, G = _stack(dots)
    m = build_gaze_model(kind, feature_names, screen_width_mm, frame, screen_pose, engine=engine,
                         iris_blend=iris_blend)
    m.cv = False                                  # no inner cross-validation: the caller does leave-one-out
    return m.fit(X, Y, groups=G, feature_names=list(feature_names), screen=screen)


def refit_loo_error(dots: Sequence[DotData], feature_names: Sequence[str], screen: ScreenRect,
                    screen_width_mm: float | None, frame: tuple[int, int] | None,
                    kind: str = "geometric+res", screen_pose=None, iris_blend: float | None = None,
                    engine: str | None = None) -> float:
    """Mean px error on each dot, the model being refitted on the other dots."""
    errs = []
    for i in range(len(dots)):
        m = fit_refit_model([d for j, d in enumerate(dots) if j != i], feature_names, screen,
                            screen_width_mm, frame, kind, screen_pose, iris_blend=iris_blend, engine=engine)
        errs.append(float(np.linalg.norm(m.predict(dots[i].X).mean(axis=0) - dots[i].target)))
    return float(np.mean(errs))


def base_blend(base_model) -> float | None:
    """The iris-blend weight of the calibrated geometric model (0.3 for profiles pickled before the weight
    was stored), or None when there is no geometric base model (then the engine's default applies)."""
    w = getattr(base_model, "blend_weight", None)
    return float(w()) if callable(w) else None


def geometry_refit(dots: Sequence[DotData], base_model):
    X, Y, G = _stack(dots)
    return base_model.refit_geometry(X, Y, G)


def geometry_loo_error(dots: Sequence[DotData], base_model) -> float:
    """Mean px error on each dot, the camera geometry being refitted on the other dots."""
    errs = []
    for i in range(len(dots)):
        m = geometry_refit([d for j, d in enumerate(dots) if j != i], base_model)
        errs.append(float(np.linalg.norm(m.predict(dots[i].X).mean(axis=0) - dots[i].target)))
    return float(np.mean(errs))


def posture_from_dots(dots: Sequence[DotData], feature_names: Sequence[str]) -> dict[str, float]:
    X = np.vstack([d.X for d in dots])
    return {n: float(np.median(X[:, i])) for i, n in enumerate(feature_names) if n.startswith(("head_", "face_"))}


def propose(targets: Sequence[tuple[float, float]], samples: Sequence[Sequence], screen: ScreenRect,
            px_per_deg: float, feature_names: Sequence[str] | None = None,
            current: Callable[[float, float], tuple[float, float]] | None = None,
            screen_width_mm: float | None = None, frame: tuple[int, int] | None = None,
            allow_refit: bool = True, base_model=None, engine: str | None = None) -> QuickProposal | None:
    """Best of {anchor, refit, geometry} by leave-one-dot-out error; None if too few dots had gaze data.
    `current(x, y)` maps raw model output to what tracking shows today (re-anchor + click offset);
    `base_model` is the calibrated gaze model (enables the geometry-only option). The refit keeps the base
    model's iris-blend weight; `engine` (the profile's backend) picks it when there is no geometric base."""
    from eyetracker.model.corrector import anchor_loo_error, fit_anchor
    from eyetracker.model.geometric import supports_geometric

    dots = collect_dots(targets, samples)
    if len(dots) < MIN_DOTS:
        return None
    T = np.array([d.target for d in dots], float)
    P0 = np.array([np.median(d.raw0, axis=0) for d in dots], float)
    cur = np.array([current(*p) if current else p for p in P0], float)
    current_deg = float(np.mean(np.linalg.norm(cur - T, axis=1))) / px_per_deg

    origin = np.array([screen.x, screen.y], float)
    A = fit_anchor(P0 - origin, T - origin, screen.width, screen.height)
    A[0, 1] += screen.x - A[0, 0] * screen.x          # back to absolute coordinates
    A[1, 1] += screen.y - A[1, 0] * screen.y
    anchor_deg = anchor_loo_error(P0 - origin, T - origin, screen.width, screen.height) / px_per_deg
    names = list(feature_names or [])
    posture = posture_from_dots(dots, names) if names and len(names) == dots[0].X.shape[1] else {}
    best = QuickProposal("anchor", current_deg, float(anchor_deg), len(dots), anchor=A, posture_ref=posture,
                         alternatives={"anchor": round(float(anchor_deg), 2)})

    if allow_refit and supports_geometric(names) and len(names) == dots[0].X.shape[1]:
        try:
            pose = getattr(base_model, "screen_pose", None)      # keep the mirror measurement, if any
            blend = base_blend(base_model)                       # ... and the calibrated iris-blend weight
            refit_deg = refit_loo_error(dots, names, screen, screen_width_mm, frame, screen_pose=pose,
                                        iris_blend=blend, engine=engine) / px_per_deg
            best.alternatives["refit"] = round(refit_deg, 2)
            if refit_deg < best.new_deg:
                model = fit_refit_model(dots, names, screen, screen_width_mm, frame, screen_pose=pose,
                                        iris_blend=blend, engine=engine)
                best = QuickProposal("refit", current_deg, float(refit_deg), len(dots), model=model,
                                     posture_ref=posture, alternatives=best.alternatives)
        except Exception:  # noqa: BLE001 - a failed refit just leaves the anchor proposal
            pass
    if (allow_refit and base_model is not None and hasattr(base_model, "refit_geometry")
            and getattr(base_model, "params_", None) is not None and len(names) == dots[0].X.shape[1]):
        try:
            geo_deg = geometry_loo_error(dots, base_model) / px_per_deg
            best.alternatives["geometry"] = round(geo_deg, 2)
            if geo_deg < best.new_deg:
                best = QuickProposal("geometry", current_deg, float(geo_deg), len(dots),
                                     model=geometry_refit(dots, base_model), posture_ref=posture,
                                     alternatives=best.alternatives)
        except Exception:  # noqa: BLE001 - a failed geometry refit leaves the other proposals
            pass
    return best
