"""TC-RREC: live session recorder (eyetracker/recording/recorder.py)."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np

from eyetracker.recording.recorder import SessionRecorder, eye_geometry
from eyetracker.recording.session import SessionMeta, load_session, new_session_dir


def _landmarks():
    rng = np.random.default_rng(0)
    lm = np.column_stack([rng.uniform(0.35, 0.65, 478), rng.uniform(0.3, 0.75, 478), np.zeros(478)])
    lm[33], lm[263] = (0.40, 0.50, 0), (0.60, 0.52, 0)          # outer eye corners
    lm[468], lm[473] = (0.43, 0.50, 0), (0.57, 0.51, 0)         # iris centres
    return lm


def _result(face=True):
    return SimpleNamespace(face_found=face, landmarks=_landmarks() if face else None, eye_openness=0.3)


FRAME = np.random.default_rng(1).integers(0, 255, (720, 1280, 3), dtype=np.uint8)


def test_tc_rrec_01_frames_labels_crops_and_geometry_round_trip(isolated_home):
    labels = iter([("grid", 0, (100.0, 200.0)), ("grid", 0, (100.0, 200.0)), None, ("look_away", 5, None)])
    rec = SessionRecorder(new_session_dir("calibration"), SessionMeta(kind="calibration"),
                          labeler=lambda t: next(labels))
    sample = SimpleNamespace(raw0=(10.0, 20.0))
    for i in range(4):
        rec.add(FRAME, 100.0 + i / 30, _result(face=i != 3), sample, exposure=-9.0)
    rec.add_event("click", 101.0, x=5, y=6)
    path = rec.close()
    s = load_session(path)
    assert len(s) == 3 and rec.skipped == 1 and rec.dropped == 0
    f0, _, f2 = s.frames
    assert f0.phase == "grid" and f0.target == (100.0, 200.0) and f0.exposure == -9.0 and f0.pred_raw_x == 10.0
    assert s.crop(0) is not None and s.crop(0).shape[0] == f0.crop_y2 - f0.crop_y1
    assert abs(f0.eye_x - 640.0) < 1e-6 and abs(f0.ipd_px - np.hypot(0.14 * 1280, 0.01 * 720)) < 1e-6
    assert abs(f0.roll_deg - np.degrees(np.arctan2(0.02 * 720, 0.2 * 1280))) < 1e-6
    assert f2.phase == "look_away" and f2.target is None and not f2.face_found and f2.crop_file == ""
    assert s.meta.actual_resolution == (1280, 720) and s.meta.extra["events"][0]["kind"] == "click"
    assert s.meta.extra["labelled_frames"] == 3 and s.meta.session_version == 2


def test_tc_rrec_02_full_queue_drops_without_blocking(isolated_home):
    rec = SessionRecorder(new_session_dir("accuracy"), SessionMeta(kind="accuracy"), max_queue=2)
    gate = threading.Event()
    real = rec.writer.add_frame
    rec.writer.add_frame = lambda row, crop=None: (gate.wait(5), real(row, crop))
    t0 = time.monotonic()
    ok = [rec.add(FRAME, float(i), _result()) for i in range(10)]
    assert time.monotonic() - t0 < 1.0                      # the camera loop never waits for the disk
    assert rec.dropped > 0 and ok.count(True) + rec.dropped == 10
    gate.set()
    path = rec.close()
    assert len(load_session(path)) == ok.count(True)
    assert load_session(path).meta.extra["dropped_frames"] == rec.dropped


def test_tc_rrec_03_nothing_labelled_or_discarded_deletes_the_folder(isolated_home):
    rec = SessionRecorder(new_session_dir("calibration"), SessionMeta(kind="calibration"), labeler=lambda t: None)
    rec.add(FRAME, 1.0, _result())
    assert rec.close() is None and not rec.path.exists()
    rec2 = SessionRecorder(new_session_dir("accuracy"), SessionMeta(kind="accuracy"))
    rec2.add(FRAME, 1.0, _result())
    assert rec2.close(keep=False) is None and not rec2.path.exists()
    assert rec2.add(FRAME, 2.0, _result()) is False           # closed: ignored


def test_tc_rrec_04_v1_sessions_still_load(isolated_home):
    path = new_session_dir("calibration")
    (path / "meta.json").write_text('{"kind": "calibration", "session_version": 1}', encoding="utf-8")
    (path / "frames.csv").write_text(
        "idx,t_capture,phase,segment,target_x,target_y,crop_x1,crop_y1,crop_x2,crop_y2,crop_file,face_found,ear,"
        "pred_raw_x,pred_raw_y,mouse_x,mouse_y,mouse_event,typing\n0,1.5,grid,3,10,20,,,,,,1,0.3,,,,,,0\n",
        encoding="utf-8")
    s = load_session(path)
    assert s.frames[0].segment == 3 and s.frames[0].eye_x is None and np.isnan(s.arrays()["ipd_px"][0])


def test_tc_rrec_05_eye_geometry_without_iris_points():
    lm = _landmarks()[:468]
    g = eye_geometry(lm, 1280, 720)
    assert g["eye_x"] is None and g["roll_deg"] is not None
    assert eye_geometry(None, 1280, 720)["roll_deg"] is None
