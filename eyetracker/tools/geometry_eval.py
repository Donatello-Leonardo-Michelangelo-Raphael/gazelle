"""Compare the Ridge regressor with the geometric gaze model on saved calibration data (offline, read-only).

    python -m eyetracker.tools.geometry_eval [<..._calibration.npz> ...] [--ppd 46.8] [--screen-mm 345]

With no path it uses the L2CS calibration(s) in the profiles folder (and profiles/history/ if present).

Models
    M0 ridge            the current profile model (all 9 features)
    M1 ridge-noface     Ridge without face_cx/face_cy/face_size  (posture fix "A" from the backlog)
    M1b ridge-gaze      Ridge on gaze_pitch, gaze_yaw, ear only  (no face or head input at all)
    M2 geometric        eye position + L2CS angles → ray → screen plane   (model/geometric.py)
    M3 geometric+res    M2 plus a gaze-only residual Ridge

Test sets (errors in degrees; per-target means, so per-frame noise doesn't count)
    val     the validation dots (same posture, held out)
    click   the click step (taken last, usually in a slightly different posture: the key test)
    head    train on grid + pursuit, test on the head-movement phase (head-motion tolerance)
    lodo    leave-one-grid-dot-out

Posture sensitivity: how far each model's prediction moves (px) when the eye moves +1 cm left/right,
up/down, nearer/farther while the gaze angles stay the same. Physically that is ~1 cm on the screen.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from eyetracker.geometry import ScreenRect
from eyetracker.model.geometric import GeometricGazeModel, focal_over_width
from eyetracker.model.regressor import GazeRegressor

DEFAULT_PPD = 46.8
FACE = ("face_cx", "face_cy", "face_size")
GAZE_ONLY = ("gaze_pitch", "gaze_yaw", "ear")
S_PRIOR_MM = 190.0


class Subset:
    """A model fitted on a subset of named columns (wraps GazeRegressor)."""

    def __init__(self, keep: Callable[[str], bool]):
        self.keep = keep
        self.cols: list[int] = []
        self.model = GazeRegressor()

    def fit(self, X, Y, groups=None, feature_names=None, screen=None):
        names = list(feature_names)
        self.cols = [i for i, n in enumerate(names) if self.keep(n)]
        self.model.fit(X[:, self.cols], Y, groups=groups, feature_names=[names[i] for i in self.cols],
                       screen=screen)
        return self

    def predict(self, X):
        return self.model.predict(np.atleast_2d(X)[:, self.cols])


def model_factories(screen_mm: float, frame: tuple[int, int]) -> dict[str, Callable[[], object]]:
    return {
        "M0 ridge": GazeRegressor,
        "M1 ridge-noface": lambda: Subset(lambda n: n not in FACE),
        "M1b ridge-gaze": lambda: Subset(lambda n: n in GAZE_ONLY),
        "M2 geometric": lambda: GeometricGazeModel(residual=False, screen_width_mm=screen_mm, frame=frame, cv=False),
        "M3 geometric+res": lambda: GeometricGazeModel(residual=True, screen_width_mm=screen_mm, frame=frame,
                                                       cv=False),
    }


def per_target_errors(pred: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """(n_targets, 2) signed error of the mean prediction on each distinct target."""
    out = []
    for t in np.unique(Y, axis=0):
        m = np.all(Y == t, axis=1)
        out.append(pred[m].mean(axis=0) - t)
    return np.array(out).reshape(-1, 2)


def summarize(err_px: np.ndarray, ppd: float) -> dict[str, float]:
    if len(err_px) == 0:
        return {"deg": float("nan"), "x": float("nan"), "y": float("nan"), "bias_x": float("nan"),
                "bias_y": float("nan")}
    return {"deg": float(np.linalg.norm(err_px, axis=1).mean() / ppd),
            "x": float(np.abs(err_px[:, 0]).mean() / ppd), "y": float(np.abs(err_px[:, 1]).mean() / ppd),
            "bias_x": float(err_px[:, 0].mean() / ppd), "bias_y": float(err_px[:, 1].mean() / ppd)}


def sensitivity_px_per_cm(model, X: np.ndarray, names: list[str], frame: tuple[int, int]) -> tuple[float, float, float]:
    """Mean |Δprediction| (px) when the eye moves 1 cm along camera x, y and z, with the gaze angles fixed."""
    fw = focal_over_width(frame)
    aspect = frame[1] / frame[0]
    i = {n: k for k, n in enumerate(names)}
    base = model.predict(X)
    Z = fw * S_PRIOR_MM / np.maximum(X[:, i["face_size"]], 1e-3)
    out = []
    for axis in range(3):
        Xs = X.copy()
        if axis == 0:
            Xs[:, i["face_cx"]] += 10.0 * fw / Z
        elif axis == 1:
            Xs[:, i["face_cy"]] += 10.0 * fw / (Z * aspect)
        else:
            Xs[:, i["face_size"]] = fw * S_PRIOR_MM / (Z + 10.0)
        out.append(float(np.linalg.norm(model.predict(Xs) - base, axis=1).mean()))
    return tuple(out)  # type: ignore[return-value]


def evaluate_file(path: Path, ppd: float, screen: ScreenRect, screen_mm: float,
                  frame: tuple[int, int]) -> list[dict]:
    d = np.load(path, allow_pickle=False)
    names = [str(n) for n in d["feature_names"]]
    X, Y, g, ph = d["X_on"], d["Y_on"], d["groups_on"], d["phase_on"]
    has_click = len(d["X_click"]) > 0
    rows = []
    for label, make in model_factories(screen_mm, frame).items():
        row: dict = {"file": path.name, "model": label}
        m = make().fit(X, Y, g, names, screen)
        row["val"] = summarize(per_target_errors(m.predict(d["X_val"]), d["Y_val"]), ppd) if len(d["X_val"]) else None
        row["click"] = summarize(m.predict(d["X_click"]) - d["Y_click"], ppd) if has_click else None
        row["sens"] = sensitivity_px_per_cm(m, X[ph == "grid"], names, frame)
        tr = ph != "head"
        if (ph == "head").any():
            mh = make().fit(X[tr], Y[tr], g[tr], names, screen)
            hd = ph == "head"
            row["head"] = summarize(per_target_errors(mh.predict(X[hd]), Y[hd]), ppd)
        lodo = []
        for grp in np.unique(g[ph == "grid"]):
            te = (g == grp) & (ph == "grid")
            ml = make().fit(X[~te], Y[~te], g[~te], names, screen)
            lodo.append(ml.predict(X[te]).mean(axis=0) - Y[te][0])
        row["lodo"] = summarize(np.array(lodo).reshape(-1, 2), ppd)
        if isinstance(m, GeometricGazeModel):
            row["params"] = m.params_dict()
        rows.append(row)
    return rows


def format_rows(rows: Sequence[dict], ppd: float) -> str:
    def f(v):
        return "  -  " if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:5.2f}"
    lines = []
    for file in dict.fromkeys(r["file"] for r in rows):
        lines.append(f"\n{file}   (degrees; {ppd:.1f} px/deg)")
        lines.append(f"{'model':<18} {'val':>5} {'lodo':>5} {'head':>5} {'click':>5}  "
                     f"{'click bias x,y':>14}   {'px per cm eye move (x, y, z)':>28}")
        for r in (r for r in rows if r["file"] == file):
            c = r.get("click") or {}
            sens = ", ".join(f"{s:4.0f}" for s in r["sens"])
            bias = f"{f(c.get('bias_x'))},{f(c.get('bias_y'))}" if c else "   -   "
            lines.append(f"{r['model']:<18} {f((r.get('val') or {}).get('deg'))} {f(r['lodo']['deg'])} "
                         f"{f((r.get('head') or {}).get('deg'))} {f(c.get('deg'))}  {bias:>14}   {sens:>28}")
        geo = [r for r in rows if r["file"] == file and "params" in r]
        if geo:
            p = geo[-1]["params"]
            lines.append("geometry: " + ", ".join(f"{k}={v:.2f}" for k, v in p.items()))
    return "\n".join(lines)


def default_paths() -> list[Path]:
    from eyetracker.config import app_data_dir
    base = app_data_dir() / "profiles"
    paths = sorted(base.glob("*__l2cs_calibration.npz")) + sorted((base / "history").glob("*__l2cs_calibration*.npz"))
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("npz", nargs="*", help="calibration npz files (default: the saved L2CS calibrations)")
    ap.add_argument("--ppd", type=float, default=DEFAULT_PPD, help="logical px per degree (default 46.8)")
    ap.add_argument("--screen", default="1536x864", help="logical screen size WxH (default 1536x864)")
    ap.add_argument("--screen-mm", type=float, default=345.0, help="physical panel width in mm (default 345)")
    ap.add_argument("--frame", default="1280x720", help="camera frame size WxH the data was captured at")
    a = ap.parse_args(argv)
    sw, sh = (int(v) for v in a.screen.lower().split("x"))
    fw, fh = (int(v) for v in a.frame.lower().split("x"))
    paths = [Path(p) for p in a.npz] or default_paths()
    if not paths:
        print("No calibration npz found.")
        return 1
    rows = []
    for p in paths:
        rows += evaluate_file(p, a.ppd, ScreenRect(0, 0, sw, sh), a.screen_mm, (fw, fh))
    print(format_rows(rows, a.ppd))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
