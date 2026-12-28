"""Live session recorder: camera frames → lossless face crops + frames.csv, on a background writer thread.

    PipelineWorker thread ── add(frame, t_capture, result, sample) ──► bounded queue ──► writer thread
                                (crop copy + geometry only, ~1 ms)      (drops when full)   (PNG encode, csv)

* The pipeline never waits for the disk: when the queue is full the frame is dropped and counted
  (meta.extra["dropped_frames"]).
* `labeler(t_capture)` says what the user was asked to look at when the frame was captured: it returns
  (phase, segment, target) or None to skip the frame (instruction screens). The calibration window and
  the accuracy test provide one; without a labeler every frame is kept, unlabelled.
* Everything stays on this computer (app data folder). This module has no network code.
"""
from __future__ import annotations

import logging
import math
import queue
import shutil
import threading
from pathlib import Path
from typing import Callable

import numpy as np

from eyetracker.recording.session import FrameRow, SessionMeta, SessionWriter, face_crop_box

log = logging.getLogger(__name__)

QUEUE_FRAMES = 90                 # ~3 s at 30 fps of crops waiting for the disk
IRIS_R, IRIS_L = 468, 473         # iris centres (image-left = the user's right eye)
CORNER_R, CORNER_L = 33, 263      # outer eye corners: don't move when the eyes move → head roll

Label = tuple[str, "int | None", "tuple[float, float] | None"]


def eye_geometry(landmarks: np.ndarray | None, width: int, height: int) -> dict[str, float | None]:
    """Iris mid-point (eye_x, eye_y), iris distance (ipd_px) in native px and the eye-corner roll (degrees)."""
    out: dict[str, float | None] = {"eye_x": None, "eye_y": None, "ipd_px": None, "roll_deg": None}
    if landmarks is None or len(landmarks) < 468:
        return out
    lm = np.asarray(landmarks, float)[:, :2] * (width, height)
    a, b = lm[CORNER_R], lm[CORNER_L]
    out["roll_deg"] = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    if len(lm) > IRIS_L:
        r, l = lm[IRIS_R], lm[IRIS_L]
        out["eye_x"], out["eye_y"] = float((r[0] + l[0]) / 2), float((r[1] + l[1]) / 2)
        out["ipd_px"] = float(np.hypot(*(l - r)))
    return out


class SessionRecorder:
    def __init__(self, path: Path, meta: SessionMeta, labeler: Callable[[float], Label | None] | None = None,
                 max_queue: int = QUEUE_FRAMES):
        self.path = Path(path)
        self.meta = meta
        self.labeler = labeler
        self.writer = SessionWriter(self.path, meta)
        self.dropped = 0
        self.skipped = 0
        self.labelled = 0
        self.events: list[dict] = []          # clicks etc. with monotonic time (written to meta.extra)
        self._idx = 0
        self._t_first: float | None = None
        self._t_last: float | None = None
        self._n_seen = 0                      # every frame offered, kept or not (for the camera fps)
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._closed = False
        self._error: str | None = None
        self._thread = threading.Thread(target=self._run, name="session-writer", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ producer (pipeline thread)
    def add(self, frame: np.ndarray, t_capture: float, result=None, sample=None,
            exposure: float | None = None) -> bool:
        """Queue one frame. Returns False if it was skipped (no label) or dropped (queue full)."""
        if self._closed:
            return False
        self._n_seen += 1
        if self._t_first is None:
            self._t_first = float(t_capture)
        self._t_last = float(t_capture)
        label = None
        if self.labeler is not None:
            try:
                label = self.labeler(t_capture)
            except Exception:  # noqa: BLE001 - a UI glitch must not stop the camera loop
                label = None
            if label is None:
                self.skipped += 1
                return False
        phase, segment, target = label if label is not None else ("", None, None)
        h, w = frame.shape[:2]
        if self.meta.actual_resolution is None:
            self.meta.actual_resolution = (w, h)
        face = bool(result is not None and getattr(result, "face_found", False))
        lm = getattr(result, "landmarks", None) if face else None
        row = FrameRow(idx=self._idx, t_capture=float(t_capture), phase=phase, segment=segment,
                       target_x=None if target is None else float(target[0]),
                       target_y=None if target is None else float(target[1]),
                       face_found=face, exposure=exposure)
        if result is not None:
            row.ear = float(result.eye_openness) if face else None
        raw0 = getattr(sample, "raw0", None) if sample is not None else None
        if raw0 is not None:
            row.pred_raw_x, row.pred_raw_y = float(raw0[0]), float(raw0[1])
        crop = None
        if lm is not None and len(lm) >= 468:
            x1, y1, x2, y2 = face_crop_box(np.asarray(lm, float)[:, :2] * (w, h), w, h)
            if x2 - x1 >= 16 and y2 - y1 >= 16:
                row.crop_x1, row.crop_y1, row.crop_x2, row.crop_y2 = x1, y1, x2, y2
                crop = frame[y1:y2, x1:x2].copy()
            for k, v in eye_geometry(lm, w, h).items():
                setattr(row, k, v)
        try:
            self._q.put_nowait((row, crop))
        except queue.Full:
            self.dropped += 1
            return False
        self._idx += 1
        if phase:
            self.labelled += 1
        return True

    def add_event(self, kind: str, t: float, **data) -> None:
        """A user event (e.g. a click at x, y) on the same monotonic clock as t_capture."""
        self.events.append({"kind": kind, "t": float(t), **{k: float(v) for k, v in data.items()}})

    # ------------------------------------------------------------------ consumer (writer thread)
    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                break
            if self._error is not None:
                continue                          # keep draining so the producer never blocks
            row, crop = item
            try:
                self.writer.add_frame(row, crop)
            except Exception as exc:  # noqa: BLE001 - disk full etc.: stop writing, keep the app running
                self._error = str(exc)
                log.warning("Session recording stopped: %s", exc)

    # ------------------------------------------------------------------ finish
    def close(self, keep: bool = True, timeout: float = 30.0) -> Path | None:
        """Flush and finish the session. keep=False (or nothing labelled) deletes the folder."""
        if self._closed:
            return self.path if self.path.exists() else None
        self._closed = True
        try:
            self._q.put(None, timeout=timeout)
        except queue.Full:
            log.warning("Session writer did not drain in %.0f s", timeout)
        self._thread.join(timeout)
        if self._t_first is not None and self._t_last is not None and self._t_last > self._t_first:
            self.meta.fps = round((self._n_seen - 1) / (self._t_last - self._t_first), 2)
        extra = dict(self.meta.extra or {})
        extra.update({"frames": self.writer.n_frames, "labelled_frames": self.labelled,
                      "dropped_frames": self.dropped, "skipped_frames": self.skipped,
                      "crop_bytes": self.writer.bytes_written, "events": self.events})
        if self._error:
            extra["error"] = self._error
        self.meta.extra = extra
        self.writer.close()
        if not keep or (self.labeler is not None and self.labelled == 0):
            shutil.rmtree(self.path, ignore_errors=True)
            log.info("Session recording discarded (%s)", self.path.name)
            return None
        log.info("Session recorded: %s (%d frames, %d dropped, %.0f MB)", self.path.name, self.writer.n_frames,
                 self.dropped, self.writer.bytes_written / 1e6)
        return self.path
