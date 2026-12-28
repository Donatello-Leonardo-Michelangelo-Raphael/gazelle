"""Offline evaluation of the gaze smoothing filters (jitter vs latency), synthetic and on real data.

    python -m eyetracker.tools.filter_eval                       # synthetic only
    python -m eyetracker.tools.filter_eval --npz <..._calibration.npz> --profile <....joblib>

Synthetic: fixations with white noise σ, saccades of 1°/3°/10°, linear smooth pursuit, slow drift.
Real: the saved calibration samples are replayed through the profile's regressor at a uniform frame
rate, dot by dot (grid + validation in schedule order, then the head-move dots) and the pursuit phase.
Every replay goes through the same OutlierRejector -> filter chain as GazeEngine.process.

"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable

import numpy as np

from eyetracker.model.filters import (
    FixationFilter, KalmanPointFilter, OutlierRejector, PointFilter, fixation_params, make_filter,
)

PX_PER_DEG = 46.8          # 1536×864 logical px laptop at ~60 cm
FPS = 15.0
SIGMA_DEG = 0.9            # per-axis per-frame noise during fixations (typical webcam value)

Factory = Callable[[tuple[float, float] | None], PointFilter]


# --------------------------------------------------------------------------- filter set
def default_filters(strengths=(0.25, 0.5, 0.75)) -> dict[str, Factory]:
    """Label -> factory(noise_px). Includes the pre-change Kalman tuning for reference."""
    out: dict[str, Factory] = {"none": lambda nz: make_filter("none")}
    for s in strengths:
        out[f"one_euro {s:g}"] = lambda nz, s=s: make_filter("one_euro", s)
    out["kalman 0.5 (old R=400)"] = lambda nz: KalmanPointFilter(3000.0 * 10 ** -0.5, 400.0)
    for s in strengths:
        out[f"kalman {s:g}"] = lambda nz, s=s: make_filter("kalman", s, noise_px=nz)
    for s in (0.0,) + tuple(strengths) + (1.0,):
        out[f"fixation {s:g}"] = lambda nz, s=s: make_filter("fixation", s, noise_px=nz)
    return out


# --------------------------------------------------------------------------- replay helpers
def run_filter(f: PointFilter, pts: np.ndarray, ts: np.ndarray, rejector: bool = True) -> np.ndarray:
    """Feed points through (OutlierRejector ->) filter exactly like GazeEngine.process does."""
    rej = OutlierRejector() if rejector else None
    out = np.empty((len(pts), 2))
    last = None
    for i, ((x, y), t) in enumerate(zip(pts, ts)):
        use, reset = rej.accept(x, y) if rej else (True, False)
        if reset:
            f.reset()
        if use or last is None:
            last = f.filter(float(x), float(y), float(t))
        out[i] = last
    return out


def jitter(points: np.ndarray) -> float:
    """RMS distance of the points from their own mean (the precision measure; bias excluded)."""
    points = np.asarray(points, float)
    if len(points) < 2:
        return float("nan")
    return float(np.sqrt(np.mean(np.sum((points - points.mean(axis=0)) ** 2, axis=1))))


# --------------------------------------------------------------------------- synthetic scenarios
@dataclass
class StepResult:
    latency_1deg: int | None      # first post-jump frame (1 = first sample at the new place) with mean error < 1°
    latency_half: int | None      # ... < 0.5°
    overshoot_deg: float          # largest overshoot past the target of the mean trajectory
    settled_err_deg: float        # mean per-frame error 10..30 frames after the jump


def step_response(factory: Factory, amp_deg: float, sigma_deg: float = SIGMA_DEG, fps: float = FPS,
                  trials: int = 200, pre: int = 30, post: int = 30, seed: int = 0,
                  ppd: float = PX_PER_DEG, rejector: bool = True) -> StepResult:
    """Fixation at A, then a saccade of amp_deg in a random direction; trial-averaged step response."""
    rng = np.random.default_rng(seed)
    sig = sigma_deg * ppd
    along = np.zeros(post)
    perp = np.zeros(post)
    settled = []
    a = np.array([768.0, 432.0])
    ts = np.arange(pre + post) / fps
    for _ in range(trials):
        th = rng.uniform(0, 2 * np.pi)
        u = np.array([np.cos(th), np.sin(th)])
        b = a + amp_deg * ppd * u
        clean = np.vstack([np.tile(a, (pre, 1)), np.tile(b, (post, 1))])
        out = run_filter(factory((sig, sig)), clean + rng.normal(0, sig, clean.shape), ts, rejector)
        e = out[pre:] - b
        along += e @ u
        perp += e @ np.array([-u[1], u[0]])
        settled.append(np.linalg.norm(e[10:], axis=1).mean())
    along /= trials
    perp /= trials
    err = np.hypot(along, perp) / ppd

    def first_below(thr):
        idx = np.nonzero(err < thr)[0]
        return int(idx[0]) + 1 if len(idx) else None

    return StepResult(first_below(1.0), first_below(0.5), float(max(along.max(), 0.0) / ppd),
                      float(np.mean(settled) / ppd))


def fixation_jitter(factory: Factory, sigma_deg: float = SIGMA_DEG, fps: float = FPS, n: int = 120,
                    trials: int = 50, seed: int = 1, ppd: float = PX_PER_DEG, skip: int = 15) -> float:
    """Steady-state jitter (deg) during a long fixation, frames `skip`+."""
    rng = np.random.default_rng(seed)
    sig = sigma_deg * ppd
    ts = np.arange(n) / fps
    vals = []
    for _ in range(trials):
        pts = np.array([700.0, 400.0]) + rng.normal(0, sig, (n, 2))
        vals.append(jitter(run_filter(factory((sig, sig)), pts, ts)[skip:]))
    return float(np.mean(vals) / ppd)


def pursuit_error(factory: Factory, speed_deg_s: float, sigma_deg: float = SIGMA_DEG, fps: float = FPS,
                  trials: int = 50, seed: int = 2, ppd: float = PX_PER_DEG) -> float:
    """Mean per-frame error (deg) while following a target moving linearly (after a 0.5 s run-in)."""
    rng = np.random.default_rng(seed)
    sig = sigma_deg * ppd
    n_fix, n_mov = int(fps), int(3 * fps)
    ts = np.arange(n_fix + n_mov) / fps
    vals = []
    for _ in range(trials):
        th = rng.uniform(0, 2 * np.pi)
        u = np.array([np.cos(th), np.sin(th)])
        start = np.array([768.0, 432.0]) - 1.5 * speed_deg_s * ppd * u
        steps = np.r_[np.zeros(n_fix), np.arange(1, n_mov + 1)] / fps
        clean = start + np.outer(steps * speed_deg_s * ppd, u)
        out = run_filter(factory((sig, sig)), clean + rng.normal(0, sig, clean.shape), ts)
        k0 = n_fix + int(0.5 * fps)
        vals.append(np.linalg.norm(out[k0:] - clean[k0:], axis=1).mean())
    return float(np.mean(vals) / ppd)


def false_switch_rate(strength: float = 0.5, sigma_deg: float = SIGMA_DEG, fps: float = FPS,
                      seconds: float = 600.0, seed: int = 3, ppd: float = PX_PER_DEG) -> float:
    """Saccades wrongly detected per minute by FixationFilter during one long, still fixation."""
    rng = np.random.default_rng(seed)
    sig = sigma_deg * ppd
    n = int(seconds * fps)
    f = FixationFilter(noise_px=(sig, sig), **fixation_params(strength))
    for i, (x, y) in enumerate(500 + rng.normal(0, sig, (n, 2))):
        f.filter(x, y, i / fps)
    return f.switches / (seconds / 60.0)


def synthetic_table(filters: dict[str, Factory], sigma_deg: float = SIGMA_DEG, fps: float = FPS,
                    trials: int = 200) -> list[dict]:
    rows = []
    for label, fac in filters.items():
        row = {"filter": label, "jitter": fixation_jitter(fac, sigma_deg, fps)}
        for amp in (1.0, 3.0, 10.0):
            r = step_response(fac, amp, sigma_deg, fps, trials)
            row[f"lat1_{amp:g}"] = r.latency_1deg
            row[f"lat05_{amp:g}"] = r.latency_half
            row[f"over_{amp:g}"] = r.overshoot_deg
        for v in (2.0, 10.0, 20.0):
            row[f"pursuit_{v:g}"] = pursuit_error(fac, v, sigma_deg, fps)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- real-data replay
@dataclass
class Stream:
    ts: np.ndarray
    pred: np.ndarray          # regressor output (px), unfiltered
    target: np.ndarray        # dot / pursuit target (px)
    seg: np.ndarray           # segment id per row (a new dot = a new id)


def _blocks(keys: np.ndarray) -> list[np.ndarray]:
    """Row indices of consecutive runs of equal keys."""
    idx, start = [], 0
    for i in range(1, len(keys) + 1):
        if i == len(keys) or not np.array_equal(keys[i], keys[start]):
            idx.append(np.arange(start, i))
            start = i
    return idx


def real_streams(npz_path, profile_path, fps: float = FPS, point_s: float = 1.2, settle_s: float = 0.4):
    """(dots, head, pursuit) Streams from a saved calibration (read-only) and its profile's regressor.

    Grid and validation dots are put back into schedule order (validation dots fill the segment slots the
    grid groups leave free). Within a dot, samples are assumed uniformly spaced at `fps` after the settle.
    """
    import joblib
    d = np.load(npz_path)
    prof = joblib.load(profile_path)
    reg = prof.regressor
    phase, groups = d["phase_on"], d["groups_on"]
    pred_on = reg.predict(d["X_on"])
    pred_val = reg.predict(d["X_val"]) if len(d["X_val"]) else np.empty((0, 2))

    dots = []                                     # (segment index, pred rows, target)
    grid_groups = list(dict.fromkeys(groups[phase == "grid"].tolist()))
    for g in grid_groups:
        m = (groups == g) & (phase == "grid")
        dots.append((g, pred_on[m], d["Y_on"][m][0]))
    val_blocks = _blocks(d["Y_val"])
    free = sorted(set(range(len(grid_groups) + len(val_blocks))) - set(grid_groups))
    for slot, rows in zip(free, val_blocks):
        dots.append((slot, pred_val[rows], d["Y_val"][rows][0]))
    dots.sort(key=lambda r: r[0])

    def stream(items):
        ts, P, T, S = [], [], [], []
        for k, (slot, rows, tgt) in enumerate(items):
            t0 = slot * point_s + settle_s
            ts.append(t0 + np.arange(len(rows)) / fps)
            P.append(rows)
            T.append(np.tile(tgt, (len(rows), 1)))
            S.append(np.full(len(rows), k))
        return Stream(np.concatenate(ts), np.vstack(P), np.vstack(T), np.concatenate(S))

    dot_stream = stream(dots)
    head = []
    for k, g in enumerate(dict.fromkeys(groups[phase == "head"].tolist())):
        m = (groups == g) & (phase == "head")
        head.append((1000 + k * 3, pred_on[m], d["Y_on"][m][0]))      # 3 s per head dot
    head_stream = stream(head) if head else None
    m = phase == "pursuit"
    pursuit = Stream(np.arange(m.sum()) / fps, pred_on[m], d["Y_on"][m], np.zeros(m.sum(), int)) if m.any() else None
    noise = getattr(prof, "noise_px", None)
    if noise is None:
        from eyetracker.calibration.routine import fixation_noise_px
        g = phase == "grid"
        noise = fixation_noise_px(pred_on[g], groups[g])
    return dot_stream, head_stream, pursuit, noise


def dot_metrics(out: np.ndarray, s: Stream, skip: int = 3, ppd: float = PX_PER_DEG) -> dict:
    """jitter (mean over dots of frames skip+), per-frame error frames skip+, entry error frames < skip."""
    jit, err, entry = [], [], []
    for k in np.unique(s.seg):
        m = np.nonzero(s.seg == k)[0]
        e = np.linalg.norm(out[m] - s.target[m], axis=1)
        if len(m) > skip + 1:
            jit.append(jitter(out[m][skip:]))
            err.extend(e[skip:])
        entry.extend(e[:skip])
    return {"jitter": float(np.mean(jit) / ppd), "error": float(np.mean(err) / ppd),
            "entry": float(np.mean(entry) / ppd)}


def real_table(filters: dict[str, Factory], dots: Stream, head: Stream | None, pursuit: Stream | None,
               noise_px, ppd: float = PX_PER_DEG) -> list[dict]:
    rows = []
    for label, fac in filters.items():
        row = {"filter": label}
        r = dot_metrics(run_filter(fac(noise_px), dots.pred, dots.ts), dots, ppd=ppd)
        row.update({f"dots_{k}": v for k, v in r.items()})
        if head is not None:
            r = dot_metrics(run_filter(fac(noise_px), head.pred, head.ts), head, skip=5, ppd=ppd)
            row["head_jitter"], row["head_error"] = r["jitter"], r["error"]
        if pursuit is not None:
            out = run_filter(fac(noise_px), pursuit.pred, pursuit.ts)
            row["pursuit_error"] = float(np.linalg.norm(out - pursuit.target, axis=1)[15:].mean() / ppd)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- CLI
def _fmt(v) -> str:
    if v is None:
        return ">30"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def print_table(rows: list[dict]) -> None:
    cols = list(rows[0])
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz", help="saved calibration samples (<camera>__<backend>_calibration.npz)")
    ap.add_argument("--profile", help="matching profile (<camera>__<backend>.joblib)")
    ap.add_argument("--fps", type=float, default=FPS)
    ap.add_argument("--sigma-deg", type=float, default=SIGMA_DEG)
    ap.add_argument("--ppd", type=float, default=PX_PER_DEG, help="screen px per degree")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--no-synthetic", action="store_true")
    a = ap.parse_args(argv)
    filters = default_filters()
    if not a.no_synthetic:
        print(f"## Synthetic: sigma = {a.sigma_deg} deg per axis, {a.fps:g} fps (deg; latency in frames)\n")
        print_table(synthetic_table(filters, a.sigma_deg, a.fps, a.trials))
        print("\nFixationFilter false saccades per minute in a still fixation:",
              ", ".join(f"s={s:g}: {false_switch_rate(s, a.sigma_deg, a.fps):.2f}" for s in (0, .25, .5, .75, 1)))
    if a.npz and a.profile:
        dots, head, pursuit, noise = real_streams(a.npz, a.profile, a.fps)
        print(f"\n## Real replay: {len(np.unique(dots.seg))} dots, noise_px = "
              f"({noise[0]:.1f}, {noise[1]:.1f}), {a.fps:g} fps (deg)\n")
        print_table(real_table(filters, dots, head, pursuit, noise, a.ppd))


if __name__ == "__main__":
    main()
