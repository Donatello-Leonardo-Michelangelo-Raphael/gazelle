"""Pairing mouse clicks with the gaze just before them, and storing those pairs locally.

The eyes land on a click target ~100–300 ms before the click, so a click's label uses the gaze
samples 300–50 ms before it. Blink frames (eye openness < 60 % of the recent median) are dropped,
and a window that is mostly unusable (blink / no face) gives no label at all.
Stored data is numbers only: no screenshots, keystrokes or window titles.

"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WINDOW_START_S = 0.300     # use samples from 300 ms …
WINDOW_END_S = 0.050       # … to 50 ms before the click
MIN_SAMPLES = 3            # fewer usable samples than this in a window → no label
BLINK_REL_EAR = 0.6        # a sample is a blink if eye openness < 0.6 × the buffer's median (as in calibration)
MIN_USABLE_FRACTION = 0.5  # at least half the samples in a window must be usable, else no label

SCHEMA_VERSION = 2         # clicks npz: v1 = clicks only (7 columns); v2 adds kind, weight, n
KINDS = ("click", "move_end", "drag", "slow")     # label kinds, stored as their index in this tuple


def physical_to_logical(x: float, y: float, geo_x: float, geo_y: float, dpr: float) -> tuple[float, float]:
    """pynput reports physical pixels; Qt (overlay, gaze) uses logical ones (physical / devicePixelRatio)."""
    dpr = dpr or 1.0
    return geo_x + (x - geo_x * dpr) / dpr, geo_y + (y - geo_y * dpr) / dpr


@dataclass
class ClickSample:
    t: float
    click: tuple[float, float]           # logical screen px
    pred: tuple[float, float]            # median UNCORRECTED prediction before the click
    features: np.ndarray                 # median feature vector before the click
    n: int                               # samples used
    kind = "click"                       # (class constants: ClickLog stores every label type)
    weight = 1.0


class ClickCollector:
    """Ring buffer of recent gaze samples; turns a click into a ClickSample (or None if unusable)."""

    def __init__(self, keep_s: float = 1.5):
        self.keep_s = keep_s
        # rows: (t, features | None, pred0 | None, usable, eye_openness | None, on_screen)
        self._buf: deque = deque()

    def add(self, t: float, features, pred0, usable: bool, ear: float | None = None,
            on_screen: bool = True) -> None:
        """features/pred0 may be None (e.g. calibration has no prediction yet). usable=False for
        no-face / eyes-closed samples, which never label a click. `ear` (eye openness) lets short
        blinks, which the gaze gate holds through, be dropped too. `on_screen` is the gate's verdict
        (only the stricter pointer labels require it)."""
        self._buf.append((t, None if features is None else np.asarray(features, float), pred0, bool(usable),
                          None if ear is None else float(ear), bool(on_screen)))
        while self._buf and t - self._buf[0][0] > self.keep_s:
            self._buf.popleft()

    def _ear_ref(self) -> float | None:
        ears = [r[4] for r in self._buf if r[3] and r[4] is not None]
        return float(np.median(ears)) if ears else None

    def window(self, t0: float, t1: float, require_on_screen: bool = False):
        """Median (features, pred, n) of the usable samples with t0 ≤ t ≤ t1, or None if too few."""
        rows = [r for r in self._buf if t0 <= r[0] <= t1]
        if not rows:
            return None
        ref = self._ear_ref()
        good = [r for r in rows
                if r[3] and r[1] is not None
                and (ref is None or r[4] is None or r[4] >= BLINK_REL_EAR * ref)
                and (r[5] or not require_on_screen)]
        if len(good) < MIN_SAMPLES or len(good) < MIN_USABLE_FRACTION * len(rows):
            return None
        feats = np.median(np.vstack([r[1] for r in good]), axis=0)
        preds = [r[2] for r in good if r[2] is not None]
        pred = tuple(np.median(np.array(preds, float), axis=0)) if preds else (float("nan"), float("nan"))
        return feats, (float(pred[0]), float(pred[1])), len(good)

    def label(self, t_click: float, click: tuple[float, float]) -> ClickSample | None:
        w = self.window(t_click - WINDOW_START_S, t_click - WINDOW_END_S)
        if w is None:
            return None
        feats, pred, n = w
        return ClickSample(t_click, (float(click[0]), float(click[1])), pred, feats, n)

    def clear(self) -> None:
        self._buf.clear()


class ClickLog:
    """Appends click / pointer labels to profiles/<camera>__<engine>_clicks.npz (buffered; flush() writes).

    Accepts ClickSample and pointer_labels.PointerLabel (anything with t, pred, features, n and
    click or target; kind/weight default to a click)."""

    LEGACY_FIELDS = ("t", "click_x", "click_y", "pred_x", "pred_y", "accepted", "session")    # schema v1
    FIELDS = LEGACY_FIELDS + ("kind", "weight", "n")                                           # schema v2

    def __init__(self, path: Path, session: int):
        self.path = Path(path)
        self.session = session
        self._rows: list[tuple] = []
        self._feats: list[np.ndarray] = []

    def add(self, s, accepted: bool) -> None:
        target = getattr(s, "target", None) or s.click
        kind = KINDS.index(getattr(s, "kind", "click"))
        self._rows.append((s.t, target[0], target[1], s.pred[0], s.pred[1], float(accepted), float(self.session),
                           float(kind), float(getattr(s, "weight", 1.0)), float(s.n)))
        self._feats.append(np.asarray(s.features, float))
        if len(self._rows) >= 20:
            self.flush()

    def flush(self) -> None:
        if not self._rows:
            return
        new = np.array(self._rows, float)
        feats = np.vstack(self._feats)
        if self.path.exists():
            try:
                old = _read(self.path)                    # read fully and CLOSE (Windows can't replace open files)
                if old["features"].shape[1] == feats.shape[1]:
                    new = np.vstack([_as_v2_rows(old), new])
                    feats = np.vstack([old["features"], feats])
            except Exception:  # noqa: BLE001 - a damaged log is simply restarted
                pass
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez_compressed(tmp, rows=new, features=feats, fields=np.array(self.FIELDS),
                            kinds=np.array(KINDS), schema=np.array(SCHEMA_VERSION))
        tmp.replace(self.path)
        self._rows, self._feats = [], []


def _read(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    if "fields" not in out:
        out["fields"] = np.array(ClickLog.LEGACY_FIELDS)
    return out


def _as_v2_rows(raw: dict[str, np.ndarray]) -> np.ndarray:
    """Old-file rows in schema-v2 column order (v1 rows become clicks with weight 1, n unknown)."""
    rows, fields = raw["rows"], [str(f) for f in raw["fields"]]
    kinds = [str(k) for k in raw.get("kinds", np.array(KINDS))]
    out = np.empty((len(rows), len(ClickLog.FIELDS)))
    for j, name in enumerate(ClickLog.FIELDS):
        if name in fields:
            col = rows[:, fields.index(name)]
            if name == "kind":     # re-map through the stored names in case KINDS ever grows
                col = np.array([KINDS.index(kinds[int(c)]) if kinds[int(c)] in KINDS else -1 for c in col], float)
            out[:, j] = col
        else:
            out[:, j] = {"kind": 0.0, "weight": 1.0}.get(name, np.nan)
    return out


def load_clicks(path: Path) -> dict[str, np.ndarray]:
    """All stored labels. Always has the v1 fields (t, click_x, click_y, pred_x, pred_y, accepted, session,
    features); also kind (str: click / move_end / drag / slow), weight and n (NaN for v1 files)."""
    raw = _read(path)
    rows = _as_v2_rows(raw)
    out = {name: rows[:, i] for i, name in enumerate(ClickLog.FIELDS)}
    out["kind"] = np.array([KINDS[int(c)] if 0 <= c < len(KINDS) else "unknown" for c in out["kind"]], dtype=str)
    out["features"] = raw["features"]
    out["schema"] = int(raw["schema"]) if "schema" in raw else 1
    return out
