"""Click-learning feasibility report:  python -m eyetracker.tools.click_report [--camera NAME] [--engine l2cs]

Answers "do corrections learned from clicks make tracking more accurate for ME?" using your own data:
  * the calibration click step  (profiles/<cam>__<engine>_calibration.npz: X_click / Y_click)
  * everyday clicks while tracking (profiles/<cam>__<engine>_clicks.npz)
  * pointer labels in the same file (move_end / drag / slow: collected, not learned from yet), summarised
    per kind so their quality can be judged against clicks
The key test replays everyday clicks in time order: the correction is learned only from EARLIER clicks
and applied to the next one, so the reported gain is honest (no peeking).
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np

from eyetracker.model.corrector import GazeCorrector


@dataclass
class ReplayResult:
    n: int
    before_px: float
    after_px: float
    accepted_frac: float
    curve: dict[int, float]           # clicks used -> mean error on the following clicks


def agreement(pred: np.ndarray, click: np.ndarray, ppd: float) -> dict[str, float]:
    err = np.linalg.norm(click - pred, axis=1) / ppd
    return {f"within_{d}deg": float(np.mean(err <= d)) for d in (2, 4, 6)} | {"median_deg": float(np.median(err))}


def replay(pred: np.ndarray, click: np.ndarray, t: np.ndarray, screen_w: float, screen_h: float,
           ppd: float, gate_deg: float = 6.0, base_offset=(0.0, 0.0), skip_first: int = 0) -> ReplayResult:
    """Online simulation: correct click i with a corrector trained on clicks < i only."""
    order = np.argsort(t)
    pred, click, t = pred[order], click[order], t[order]
    c = GazeCorrector(screen_w, screen_h, ppd, gate_deg=gate_deg)
    c.set_base(np.asarray(base_offset, float))
    before, after, acc = [], [], []
    by_n: dict[int, list[float]] = {}
    for i in range(len(t)):
        e0 = math.dist(pred[i], click[i])
        e1 = math.dist(c.apply(*pred[i]), click[i])
        if i >= skip_first and e0 <= 10 * ppd:          # score only plausible (non-blind) clicks
            before.append(e0)
            after.append(e1)
            by_n.setdefault(c.n_accepted, []).append(e1)
        acc.append(c.add(tuple(pred[i]), tuple(click[i]), float(t[i])))
    curve = {}
    for k in (0, 5, 10, 20, 50):
        vals = [v for n, vs in by_n.items() if n >= k for v in vs]
        if vals:
            curve[k] = float(np.mean(vals))
    return ReplayResult(len(before), float(np.mean(before)) if before else float("nan"),
                        float(np.mean(after)) if after else float("nan"), float(np.mean(acc)) if acc else 0.0, curve)


def label_summary(d: dict[str, np.ndarray], ppd: float) -> dict[str, dict[str, float]]:
    """Per label kind: count, share that passed the gate, mean weight and the median distance between the
    label target and the UNCORRECTED prediction (px and °). Lower median = a cleaner label source."""
    kinds = d.get("kind", np.full(len(d["t"]), "click"))
    pred = np.column_stack([d["pred_x"], d["pred_y"]])
    target = np.column_stack([d["click_x"], d["click_y"]])
    ok = np.all(np.isfinite(pred), axis=1)
    out = {}
    for k in dict.fromkeys(str(x) for x in kinds):           # first-seen order
        m = (kinds == k) & ok
        if not m.any():
            continue
        err = np.linalg.norm(target[m] - pred[m], axis=1)
        w = d.get("weight", np.ones(len(d["t"])))[m]
        out[k] = {"count": int(m.sum()), "accepted_frac": float(np.mean(d["accepted"][m])),
                  "weight": float(np.mean(w)), "median_px": float(np.median(err)),
                  "median_deg": float(np.median(err) / ppd),
                  "median_accepted_deg": float(np.median(err[d["accepted"][m] > 0]) / ppd)
                  if (d["accepted"][m] > 0).any() else float("nan")}
    return out


def region_bias(pred: np.ndarray, click: np.ndarray, screen_w: float, screen_h: float) -> np.ndarray:
    """3×3 grid of median (dx, dy) = click − prediction; NaN where no clicks."""
    out = np.full((3, 3, 2), np.nan)
    cx = np.clip((click[:, 0] / screen_w * 3).astype(int), 0, 2)
    cy = np.clip((click[:, 1] / screen_h * 3).astype(int), 0, 2)
    for r in range(3):
        for q in range(3):
            m = (cy == r) & (cx == q)
            if m.any():
                out[r, q] = np.median(click[m] - pred[m], axis=0)
    return out


def plot_arrows(pred: np.ndarray, click: np.ndarray, screen_w: float, screen_h: float, path) -> None:
    import cv2
    img = np.full((int(screen_h), int(screen_w), 3), 245, np.uint8)
    cv2.rectangle(img, (0, 0), (int(screen_w) - 1, int(screen_h) - 1), (60, 60, 60), 2)
    for (px, py), (cx, cy) in zip(pred, click):
        cv2.arrowedLine(img, (int(cx), int(cy)), (int(px), int(py)), (200, 0, 200), 1, tipLength=0.15)
        cv2.circle(img, (int(cx), int(cy)), 3, (0, 120, 0), -1)
    cv2.imwrite(str(path), img)


def main(argv=None) -> int:
    from eyetracker.config import load_settings
    from eyetracker.model.profile import calibration_data_path, clicks_path, load_profile
    from eyetracker.recording.click_log import load_clicks

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    s = load_settings()
    ap.add_argument("--camera", default=s.camera_name or "Example HD WebCam")
    ap.add_argument("--engine", default="l2cs", choices=["l2cs", "unigaze", "mediapipe"])
    args = ap.parse_args(argv)

    prof = load_profile(args.camera, args.engine)
    if prof is None:
        print(f"No {args.engine} profile for '{args.camera}'. Calibrate first.")
        return 1
    W, H = prof.screen.width, prof.screen.height
    ppd = getattr(prof.corrector, "px_per_deg", 46.8) if prof.corrector is not None else 46.8
    print(f"Click-learning report · {args.camera} · {args.engine} · screen {W}×{H} · {ppd:.1f} px/°\n")

    # --- calibration click step
    cal = calibration_data_path(args.camera, args.engine)
    if cal.exists():
        z = np.load(cal)
        if "X_click" in z.files and len(z["X_click"]):
            P = prof.regressor.predict(z["X_click"])
            T = z["Y_click"]
            _, raw, loo = GazeCorrector.from_calibration_clicks(P, T, W, H, ppd)
            print(f"Calibration click step ({len(T)} targets): {raw / ppd:.1f}° uncorrected → "
                  f"{loo / ppd:.1f}° with click correction (leave-one-out)")
        else:
            print("Calibration click step: none recorded (recalibrate to include it).")

    # --- everyday clicks
    cp = clicks_path(args.camera, args.engine)
    if not cp.exists():
        print("\nEveryday clicks: none yet. Track with 'Learn from my clicks' on and use the computer normally.")
        return 0
    d = load_clicks(cp)
    summary = label_summary(d, ppd)
    if summary:
        print("\nLabels by kind (target vs uncorrected prediction):")
        for k, v in summary.items():
            print(f"  {k:<9} {v['count']:>6}  weight {v['weight']:.1f}  accepted {v['accepted_frac']:>4.0%}  "
                  f"median {v['median_px']:>4.0f} px = {v['median_deg']:.1f}° "
                  f"(accepted only: {v['median_accepted_deg']:.1f}°)")
    pred = np.column_stack([d["pred_x"], d["pred_y"]])
    click = np.column_stack([d["click_x"], d["click_y"]])
    ok = np.all(np.isfinite(pred), axis=1) & (d["kind"] == "click")      # the replay uses real clicks only
    pred, click, t = pred[ok], click[ok], d["t"][ok] + d["session"][ok] * 1e5   # sessions in sequence
    print(f"\nEveryday clicks: {len(pred)} usable over {len(np.unique(d['session']))} session(s)")
    if not len(pred):
        return 0
    a = agreement(pred, click, ppd)
    print(f"  gaze vs click (uncorrected): median {a['median_deg']:.1f}° · within 2°: {a['within_2deg']:.0%} · "
          f"4°: {a['within_4deg']:.0%} · 6°: {a['within_6deg']:.0%}  (the rest are mostly 'blind' clicks)")
    bias = np.median(click - pred, axis=0)
    print(f"  overall bias (click − prediction): dx {bias[0]:+.0f} px, dy {bias[1]:+.0f} px")
    base = prof.corrector.base_offset if prof.corrector is not None else (0.0, 0.0)
    print("\n  time-ordered replay (correction learned only from earlier clicks):")
    best = None
    for g in (4, 6, 8, 10):
        r = replay(pred, click, t, W, H, ppd, gate_deg=g, base_offset=base)
        gain = 1 - r.after_px / r.before_px if r.before_px else 0
        print(f"    gate {g:>2}°: {r.before_px / ppd:.1f}° → {r.after_px / ppd:.1f}°  ({gain:+.0%})  "
              f"accepted {r.accepted_frac:.0%} of clicks")
        if best is None or r.after_px < best[1].after_px:
            best = (g, r)
    g, r = best
    curve = " · ".join(f"after {k} clicks: {v / ppd:.1f}°" for k, v in r.curve.items())
    print(f"  learning curve (gate {g}°): {curve}")
    rb = region_bias(pred, click, W, H)
    print("\n  bias per screen region (dx, dy px; top row first):")
    for row in rb:
        print("    " + "   ".join("     —      " if np.isnan(c[0]) else f"({c[0]:+4.0f},{c[1]:+4.0f})" for c in row))
    out = cp.with_name(cp.stem + "_report.png")
    plot_arrows(pred, click, W, H, out)
    gain = 1 - r.after_px / r.before_px if r.before_px else 0
    verdict = ("worth it: live correction clearly helps" if gain >= 0.25 else
               "modest help" if gain >= 0.10 else "no meaningful gain for you")
    print(f"\nVERDICT: {r.before_px / ppd:.1f}° → {r.after_px / ppd:.1f}° ({gain:+.0%}), {verdict}.")
    print(f"Arrow plot (click → predicted gaze): {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
