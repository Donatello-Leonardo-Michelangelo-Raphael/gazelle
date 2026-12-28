"""TC-RSES-*: recorded-session contract (eyetracker/recording/session.py)."""
import json

import numpy as np
import pytest

from eyetracker.recording.session import (
    FRAME_COLUMNS, FrameRow, SessionMeta, SessionWriter, delete_all_sessions, face_crop_box, list_sessions,
    load_session, new_session_dir,
)


def _meta(kind="calibration"):
    return SessionMeta(kind=kind, camera_name="Synthetic Cam", requested_resolution=(1280, 720),
                       actual_resolution=(1280, 720), fps=30.0, screen={"x": 0, "y": 0, "width": 1920, "height": 1080},
                       dpr=1.25, backend="fake")


def test_tc_rses_01_round_trip(isolated_home):
    """TC-RSES-01: rows, crops (lossless) and meta survive write → load unchanged."""
    path = new_session_dir("calibration")
    rng = np.random.default_rng(0)
    crop = rng.integers(0, 256, (120, 100, 3), dtype=np.uint8)
    with SessionWriter(path, _meta()) as w:
        w.add_frame(FrameRow(0, 1.0, "grid", 3, 100.5, 200.25, 10, 20, 110, 140, face_found=True, ear=0.3), crop)
        w.add_frame(FrameRow(1, 1.033, "grid", 3, 100.5, 200.25))                      # no face, no crop
        w.add_frame(FrameRow(2, 1.066, "", None, None, None, mouse_x=5.0, mouse_y=6.0, mouse_event="down",
                             typing=True, pred_raw_x=7.5, pred_raw_y=8.5))
    s = load_session(path)
    assert s.kind == "calibration" and len(s) == 3
    assert s.meta.actual_resolution == (1280, 720) and s.meta.dpr == 1.25
    f0, f1, f2 = s.frames
    assert f0.target == (100.5, 200.25) and f0.crop_box == (10, 20, 110, 140) and f0.face_found
    assert np.array_equal(s.crop(0), crop)                   # PNG is lossless
    assert f1.crop_file == "" and s.crop(1) is None and f1.crop_box is None
    assert f2.target is None and f2.mouse_event == "down" and f2.typing and f2.pred_raw_x == 7.5
    a = s.arrays()
    assert np.isnan(a["target_x"][2]) and a["segment"][2] == -1 and a["face_found"].tolist() == [True, False, False]


def test_tc_rses_02_csv_header_is_the_contract(isolated_home):
    path = new_session_dir("accuracy")
    with SessionWriter(path, _meta("accuracy")):
        pass
    header = (path / "frames.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header == FRAME_COLUMNS
    assert json.loads((path / "meta.json").read_text())["session_version"] == 2


def test_tc_rses_03_dirs_unique_listing_and_delete(isolated_home):
    from datetime import datetime
    now = datetime(2025, 1, 2, 10, 0, 0)
    a = new_session_dir("calibration", now=now)
    b = new_session_dir("calibration", now=now)
    c = new_session_dir("tracking", now=now)
    for p, k in ((a, "calibration"), (b, "calibration"), (c, "tracking")):
        SessionWriter(p, _meta(k)).close()
    assert a != b
    assert len(list_sessions()) == 3 and len(list_sessions(kind="calibration")) == 2
    assert delete_all_sessions() == 3 and list_sessions() == []


def test_tc_rses_04_bad_kind_and_missing_meta(isolated_home, tmp_path):
    with pytest.raises(ValueError):
        new_session_dir("bogus")
    with pytest.raises(FileNotFoundError):
        load_session(tmp_path)


def test_tc_rses_05_face_crop_box_square_scaled_and_clipped():
    lm = np.array([[100.0, 100.0], [200.0, 180.0]])           # 100 × 80 extent → side 140 at 1.4×
    x1, y1, x2, y2 = face_crop_box(lm, 1280, 720)
    assert (x2 - x1, y2 - y1) == (140, 140)
    assert face_crop_box(np.array([[0.0, 0.0], [50.0, 50.0]]), 1280, 720)[:2] == (0, 0)
