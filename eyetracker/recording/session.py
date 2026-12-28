"""Recorded sessions: the on-disk contract shared by the recorder, the benchmark and later training.

Layout (one folder per session, under app_data_dir()/sessions):

    <YYYYmmdd-HHMMSS>__<kind>/          kind ∈ {"calibration", "accuracy", "tracking"}
        meta.json                       SessionMeta (app version, camera, resolution, fps, exposure, screen, DPR, …)
        frames.csv                      one row per camera frame, columns = FRAME_COLUMNS
        face/<idx:06d>.png              LOSSLESS face crop at native resolution (never re-encoded lossy)

v2: crop scale 1.6 → 1.4 (still room to de-roll the face by ±25°), PNG level 3, and per-frame
eye geometry from the landmarks (eye_x/eye_y = iris mid-point and ipd_px = iris distance, native px;
roll_deg = outer-eye-corner line tilt) plus the camera exposure. v1 sessions still load (blank columns).

Each crop's position in the full frame is (crop_x1, crop_y1, crop_x2, crop_y2) in native pixels, so landmarks
found on the crop can be mapped back. Frames without a face have no crop (crop_file empty).

SessionWriter is synchronous and has no threads; the live recorder wraps it in a writer thread.
Stored data is local only: face crops, targets, mouse position/events and a typing flag. Never keystrokes.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np

SESSION_VERSION = 2
SESSION_KINDS = ("calibration", "accuracy", "tracking")
META_FILE = "meta.json"
FRAMES_FILE = "frames.csv"
CROP_DIR = "face"
CROP_SCALE = 1.4            # crop = CROP_SCALE × the square landmark box (see face_crop_box)
PNG_LEVEL = 3
MOUSE_EVENTS = ("", "move", "down", "up")

FRAME_COLUMNS = [
    "idx", "t_capture",
    "phase", "segment", "target_x", "target_y",
    "crop_x1", "crop_y1", "crop_x2", "crop_y2", "crop_file",
    "face_found", "ear",
    "pred_raw_x", "pred_raw_y",
    "mouse_x", "mouse_y", "mouse_event", "typing",
    "eye_x", "eye_y", "ipd_px", "roll_deg", "exposure",          # v2
]


# --------------------------------------------------------------------------- records
@dataclass
class SessionMeta:
    kind: str
    created_at: str = ""
    app_version: str = ""
    session_version: int = SESSION_VERSION
    camera_name: str = ""
    requested_resolution: tuple[int, int] | None = None
    actual_resolution: tuple[int, int] | None = None
    fps: float | None = None
    exposure: dict[str, Any] = field(default_factory=dict)     # e.g. {"auto": False, "exposure": -6, "gain": 0}
    screen: dict[str, float] = field(default_factory=dict)     # {"x", "y", "width", "height"} logical px
    dpr: float = 1.0
    backend: str = ""
    profile_file: str = ""
    crop_scale: float = CROP_SCALE
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SessionMeta":
        known = {f.name for f in fields(cls)}
        m = cls(**{k: v for k, v in d.items() if k in known})
        for key in ("requested_resolution", "actual_resolution"):
            v = getattr(m, key)
            if v is not None:
                setattr(m, key, (int(v[0]), int(v[1])))
        return m


@dataclass
class FrameRow:
    idx: int
    t_capture: float
    phase: str = ""
    segment: int | None = None
    target_x: float | None = None
    target_y: float | None = None
    crop_x1: int | None = None
    crop_y1: int | None = None
    crop_x2: int | None = None
    crop_y2: int | None = None
    crop_file: str = ""
    face_found: bool = False
    ear: float | None = None
    pred_raw_x: float | None = None
    pred_raw_y: float | None = None
    mouse_x: float | None = None
    mouse_y: float | None = None
    mouse_event: str = ""
    typing: bool = False
    eye_x: float | None = None
    eye_y: float | None = None
    ipd_px: float | None = None
    roll_deg: float | None = None
    exposure: float | None = None

    @property
    def target(self) -> tuple[float, float] | None:
        if self.target_x is None or self.target_y is None:
            return None
        return self.target_x, self.target_y

    @property
    def crop_box(self) -> tuple[int, int, int, int] | None:
        b = (self.crop_x1, self.crop_y1, self.crop_x2, self.crop_y2)
        return None if any(v is None for v in b) else b  # type: ignore[return-value]


# --------------------------------------------------------------------------- csv helpers
def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return "" if math.isnan(v) else repr(v)
    return str(v)


def _opt_float(s: str) -> float | None:
    return float(s) if s not in ("", None) else None


def _opt_int(s: str) -> int | None:
    return int(float(s)) if s not in ("", None) else None


def _row_from_csv(r: dict[str, str]) -> FrameRow:
    return FrameRow(
        idx=int(r["idx"]), t_capture=float(r["t_capture"]),
        phase=r.get("phase", ""), segment=_opt_int(r.get("segment", "")),
        target_x=_opt_float(r.get("target_x", "")), target_y=_opt_float(r.get("target_y", "")),
        crop_x1=_opt_int(r.get("crop_x1", "")), crop_y1=_opt_int(r.get("crop_y1", "")),
        crop_x2=_opt_int(r.get("crop_x2", "")), crop_y2=_opt_int(r.get("crop_y2", "")),
        crop_file=r.get("crop_file", ""),
        face_found=r.get("face_found", "0") == "1", ear=_opt_float(r.get("ear", "")),
        pred_raw_x=_opt_float(r.get("pred_raw_x", "")), pred_raw_y=_opt_float(r.get("pred_raw_y", "")),
        mouse_x=_opt_float(r.get("mouse_x", "")), mouse_y=_opt_float(r.get("mouse_y", "")),
        mouse_event=r.get("mouse_event", ""), typing=r.get("typing", "0") == "1",
        eye_x=_opt_float(r.get("eye_x", "")), eye_y=_opt_float(r.get("eye_y", "")),
        ipd_px=_opt_float(r.get("ipd_px", "")), roll_deg=_opt_float(r.get("roll_deg", "")),
        exposure=_opt_float(r.get("exposure", "")),
    )


# --------------------------------------------------------------------------- paths
def sessions_root(base: Path | None = None) -> Path:
    if base is not None:
        return Path(base)
    from eyetracker.config import app_data_dir
    return app_data_dir() / "sessions"


def new_session_dir(kind: str, base: Path | None = None, now: datetime | None = None) -> Path:
    """Create a fresh, empty session folder (suffix -2, -3, … if the second already exists)."""
    if kind not in SESSION_KINDS:
        raise ValueError(f"unknown session kind {kind!r}; expected one of {SESSION_KINDS}")
    root = sessions_root(base)
    root.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    path, n = root / f"{stamp}__{kind}", 2
    while path.exists():
        path, n = root / f"{stamp}-{n}__{kind}", n + 1
    path.mkdir()
    (path / CROP_DIR).mkdir()
    return path


def face_crop_box(landmarks_px: np.ndarray, width: int, height: int,
                  scale: float = CROP_SCALE) -> tuple[int, int, int, int]:
    """Square box of `scale` × the landmark extent, centred on it, clipped to the frame (native px)."""
    xs, ys = landmarks_px[:, 0], landmarks_px[:, 1]
    cx, cy = (xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) * scale / 2.0
    x1, y1 = int(max(math.floor(cx - half), 0)), int(max(math.floor(cy - half), 0))
    x2, y2 = int(min(math.ceil(cx + half), width)), int(min(math.ceil(cy + half), height))
    return x1, y1, x2, y2


# --------------------------------------------------------------------------- writing
class SessionWriter:
    """Synchronous writer for one session folder. Use as a context manager."""

    def __init__(self, path: Path, meta: SessionMeta):
        self.path = Path(path)
        self.meta = meta
        (self.path / CROP_DIR).mkdir(parents=True, exist_ok=True)
        if not meta.created_at:
            meta.created_at = datetime.now().isoformat(timespec="seconds")
        self.write_meta()
        self._fh = open(self.path / FRAMES_FILE, "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._fh)
        self._csv.writerow(FRAME_COLUMNS)
        self.n_frames = 0
        self.bytes_written = 0

    def write_meta(self) -> None:
        tmp = self.path / (META_FILE + ".tmp")
        tmp.write_text(json.dumps(asdict(self.meta), indent=2), encoding="utf-8")
        tmp.replace(self.path / META_FILE)

    def add_frame(self, row: FrameRow, crop: np.ndarray | None = None) -> None:
        """Append one frame. `crop` (BGR uint8) is saved losslessly as PNG and row.crop_file is filled in."""
        if crop is not None and crop.size:
            import cv2
            name = f"{CROP_DIR}/{row.idx:06d}.png"
            ok, buf = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, PNG_LEVEL])
            if not ok:
                raise OSError(f"PNG encoding failed for frame {row.idx}")
            (self.path / name).write_bytes(buf.tobytes())
            self.bytes_written += len(buf)
            row.crop_file = name
        self._csv.writerow([_fmt(getattr(row, c)) for c in FRAME_COLUMNS])
        self.n_frames += 1

    def close(self) -> None:
        if self._fh is not None and not self._fh.closed:
            self._fh.close()
        self.write_meta()

    def __enter__(self) -> "SessionWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --------------------------------------------------------------------------- reading
@dataclass
class Session:
    path: Path
    meta: SessionMeta
    frames: list[FrameRow]

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self) -> Iterator[FrameRow]:
        return iter(self.frames)

    @property
    def kind(self) -> str:
        return self.meta.kind

    def crop(self, i: int) -> np.ndarray | None:
        """BGR crop for the i-th frame row (None if that frame had no face)."""
        f = self.frames[i]
        if not f.crop_file:
            return None
        import cv2
        data = np.fromfile(str(self.path / f.crop_file), dtype=np.uint8)   # unicode-safe on Windows
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def arrays(self) -> dict[str, np.ndarray]:
        """Numeric columns as float arrays (NaN where blank)."""
        def col(name):
            return np.array([np.nan if getattr(f, name) is None else float(getattr(f, name)) for f in self.frames])
        out = {n: col(n) for n in ("t_capture", "target_x", "target_y", "ear", "pred_raw_x", "pred_raw_y",
                                    "mouse_x", "mouse_y", "eye_x", "eye_y", "ipd_px", "roll_deg",
                                    "exposure")}
        out["face_found"] = np.array([f.face_found for f in self.frames], bool)
        out["segment"] = np.array([-1 if f.segment is None else f.segment for f in self.frames], int)
        out["phase"] = np.array([f.phase for f in self.frames], dtype=str)
        return out

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.path.rglob("*") if p.is_file())


def load_session(path: Path | str) -> Session:
    path = Path(path)
    meta_path = path / META_FILE
    if not meta_path.exists():
        raise FileNotFoundError(f"{path} is not a session folder (no {META_FILE})")
    meta = SessionMeta.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
    frames: list[FrameRow] = []
    fpath = path / FRAMES_FILE
    if fpath.exists():
        with open(fpath, newline="", encoding="utf-8") as fh:
            frames = [_row_from_csv(r) for r in csv.DictReader(fh)]
    return Session(path, meta, frames)


def list_sessions(base: Path | None = None, kind: str | None = None) -> list[Path]:
    root = sessions_root(base)
    if not root.exists():
        return []
    out = [p for p in sorted(root.iterdir()) if p.is_dir() and (p / META_FILE).exists()]
    return [p for p in out if kind is None or p.name.endswith(f"__{kind}")]


def delete_all_sessions(base: Path | None = None) -> int:
    """Remove every recorded session folder. Returns how many were deleted."""
    paths = list_sessions(base)
    for p in paths:
        shutil.rmtree(p, ignore_errors=True)
    return len(paths)
