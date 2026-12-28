"""CSV gaze logger.  Columns: t, state, x, y, raw_x, raw_y, backend, ear (eye openness), blink (1 = held).
Older logs lack the last two; load_log fills them with NaN."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np


def new_log_path() -> Path:
    from eyetracker.config import app_data_dir
    d = app_data_dir() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"gaze_{datetime.now():%Y%m%d_%H%M%S}.csv"


def latest_log() -> Path | None:
    from eyetracker.config import app_data_dir
    logs = sorted((app_data_dir() / "logs").glob("gaze_*.csv"))
    return logs[-1] if logs else None


def _fmt(v) -> str:
    return "" if v is None else f"{v:.1f}"


class GazeLogger:
    COLUMNS = ["t", "state", "x", "y", "raw_x", "raw_y", "backend", "ear", "blink"]

    def __init__(self, path: Path, backend: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self._fh = open(self.path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._fh)
        self._w.writerow(self.COLUMNS)
        self._rows = 0

    def write(self, sample) -> None:
        raw = sample.raw or (None, None)
        self._w.writerow([f"{sample.t:.3f}", sample.state.value, _fmt(sample.x), _fmt(sample.y),
                          _fmt(raw[0]), _fmt(raw[1]), self.backend,
                          "" if getattr(sample, "eye_openness", None) is None else f"{sample.eye_openness:.3f}",
                          int(bool(getattr(sample, "blink", False)))])
        self._rows += 1
        if self._rows % 30 == 0:
            self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()

    def __enter__(self) -> "GazeLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def load_log(path: Path) -> dict[str, np.ndarray]:
    cols: dict[str, list] = {c: [] for c in GazeLogger.COLUMNS}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for c in GazeLogger.COLUMNS:
                cols[c].append(row.get(c, ""))
    out: dict[str, np.ndarray] = {}
    for c, vals in cols.items():
        if c in ("state", "backend"):
            out[c] = np.array(vals, dtype=str)
        else:
            out[c] = np.array([float(v) if v not in ("", None) else np.nan for v in vals], float)
    return out
