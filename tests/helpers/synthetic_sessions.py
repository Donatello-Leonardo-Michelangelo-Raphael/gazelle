"""Synthetic recorded sessions for benchmark tests.

Each session is written with the real SessionWriter (rows only, no crops) plus a feature cache under the
key SYN_KEY, so the benchmark can run with `extractor="cached:synthetic-v1"` without MediaPipe or images.

The fake features are a near-linear function of the gaze point, so a fitted regressor recovers it almost
exactly; `offset_px` shifts the gaze the features describe (a pure bias), `noise_px` adds per-frame noise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from eyetracker.recording.session import FrameRow, SessionMeta, SessionWriter, load_session, new_session_dir
from eyetracker.tools.benchmark import SessionFeatures, save_features

SYN_KEY = "synthetic-v1"
SYN_NAMES = ["gaze_u", "gaze_v", "ear", "face_cx", "face_cy", "face_scale"]
W, H = 1920, 1080
PPD = 40.0
GRID = (0.08, 0.36, 0.64, 0.92)
VAL = [(0.50, 0.20), (0.80, 0.50), (0.50, 0.80), (0.20, 0.50), (0.50, 0.50)]


def _features(x: float, y: float, rng, noise_px: float) -> np.ndarray:
    nx, ny = (rng.normal(0, noise_px, 2) if noise_px else (0.0, 0.0))
    return np.array([(x + nx) / W, (y + ny) / H, 0.30, 0.5, 0.5, 0.25])


def write_session(kind: str = "calibration", *, base: Path | None = None, fps: float = 15.0,
                  offset_px=(0.0, 0.0), noise_px: float = 0.0, seed: int = 0, dot_s: float = 1.2,
                  blink_every: int = 0, pursuit_s: float = 0.0, now=None):
    """Write one session; returns its loaded Session. Calibration = 4×4 grid + 5 validation dots
    (+ optional pursuit); 'accuracy' = the 5 validation positions + 4 more, phase 'accuracy'."""
    rng = np.random.default_rng(seed)
    path = new_session_dir(kind, base=base, now=now)
    meta = SessionMeta(kind=kind, camera_name="Synthetic Cam", actual_resolution=(1280, 720), fps=fps,
                       screen={"x": 0, "y": 0, "width": W, "height": H}, backend="synthetic",
                       extra={"px_per_deg": PPD})
    if kind == "calibration":
        plan = [("grid", (fx * W, fy * H)) for fy in GRID for fx in GRID]
        plan += [("validation", (fx * W, fy * H)) for fx, fy in VAL]
    else:
        plan = [("accuracy", (fx * W, fy * H)) for fx, fy in VAL + [(0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8)]]
    rows, X, ear = [], [], []
    t, idx = 100.0, 0
    n_per = int(round(dot_s * fps))
    for seg, (phase, target) in enumerate(plan):
        for k in range(n_per):
            gx, gy = target[0] + offset_px[0], target[1] + offset_px[1]
            f = _features(gx, gy, rng, noise_px)
            e = 0.05 if (blink_every and k and k % blink_every == 0) else 0.30
            f[2] = e
            rows.append(FrameRow(idx, t, phase, seg, target[0], target[1], face_found=True, ear=e))
            X.append(f)
            ear.append(e)
            t, idx = t + 1.0 / fps, idx + 1
    if pursuit_s:
        seg = len(plan)
        for k in range(int(pursuit_s * fps)):
            tt = k / fps
            tx = W / 2 + 0.4 * W * np.sin(2 * np.pi * tt / 8.0)
            ty = H / 2 + 0.4 * H * np.sin(2 * np.pi * tt / 5.0)
            # the eye lags the dot by 0.1 s, as the benchmark assumes
            lx = W / 2 + 0.4 * W * np.sin(2 * np.pi * (tt - 0.1) / 8.0)
            ly = H / 2 + 0.4 * H * np.sin(2 * np.pi * (tt - 0.1) / 5.0)
            rows.append(FrameRow(idx, t, "pursuit", seg, float(tx), float(ty), face_found=True, ear=0.30))
            X.append(_features(lx + offset_px[0], ly + offset_px[1], rng, noise_px))
            ear.append(0.30)
            t, idx = t + 1.0 / fps, idx + 1
    with SessionWriter(path, meta) as w:
        for r in rows:
            w.add_frame(r)
    session = load_session(path)
    save_features(session, SessionFeatures(SYN_KEY, list(SYN_NAMES), np.vstack(X), np.ones(len(X), bool),
                                           np.array(ear)))
    return session
