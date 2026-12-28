"""TC-REC-*: gaze CSV logging and heatmap rendering.

"""
import csv

import numpy as np
import pytest

pytest.importorskip("eyetracker.recording.gaze_log", reason="gaze logging not implemented yet")
from eyetracker.model.onscreen import GazeState  # noqa: E402
from eyetracker.pipeline import GazeSample  # noqa: E402
from eyetracker.recording.gaze_log import GazeLogger, load_log  # noqa: E402
from eyetracker.recording.heatmap import compute_heatmap, render_heatmap  # noqa: E402


def sample(t, state, x=None, y=None, raw=None):
    return GazeSample(t=t, state=state, x=x, y=y, direction=None, raw=raw,
                      features=None, eye_openness=0.3, fps=30.0)


def test_tc_rec_01_logger_writes_header_and_rows(tmp_path):
    """TC-REC-01: CSV has the documented header and one row per sample."""
    p = tmp_path / "gaze.csv"
    with GazeLogger(p, backend="mediapipe") as log:
        log.write(sample(1.0, GazeState.ON_SCREEN, 812.4, 401.9, (818.0, 397.2)))
        log.write(sample(1.033, GazeState.OFF_SCREEN, raw=(2410.5, 560.1)))
        log.write(sample(1.066, GazeState.NO_FACE))
    rows = list(csv.reader(p.open()))
    assert rows[0] == GazeLogger.COLUMNS == ["t", "state", "x", "y", "raw_x", "raw_y", "backend", "ear", "blink"]
    assert len(rows) == 4
    assert rows[1][1] == "ON_SCREEN" and float(rows[1][2]) == pytest.approx(812.4)
    assert rows[2][2] == "" and rows[2][3] == ""          # no x/y when off-screen
    assert rows[3][4] == ""                               # no raw when no face
    assert all(r[6] == "mediapipe" for r in rows[1:])


def test_tc_rec_02_load_log_round_trip(tmp_path):
    """TC-REC-02: load_log returns arrays, NaN where the CSV is blank."""
    p = tmp_path / "gaze.csv"
    with GazeLogger(p, backend="l2cs") as log:
        log.write(sample(0.0, GazeState.ON_SCREEN, 10.0, 20.0, (11.0, 21.0)))
        log.write(sample(0.1, GazeState.EYES_CLOSED))
    data = load_log(p)
    assert list(data["state"]) == ["ON_SCREEN", "EYES_CLOSED"]
    assert data["x"][0] == pytest.approx(10.0) and np.isnan(data["x"][1])


def test_tc_rec_03_logger_flushes_on_close(tmp_path):
    """TC-REC-03: data survives even without a context manager once close() is called."""
    p = tmp_path / "gaze.csv"
    log = GazeLogger(p, backend="mediapipe")
    log.write(sample(0.0, GazeState.ON_SCREEN, 1.0, 2.0, (1.0, 2.0)))
    log.close()
    assert len(p.read_text().strip().splitlines()) == 2


def test_tc_rec_04_heatmap_peak_at_hotspot():
    """TC-REC-04: 500 points clustered at (1400, 300) + background noise -> brightest cell there."""
    rng = np.random.default_rng(0)
    hot = rng.normal([1400, 300], 15, size=(500, 2))
    noise = np.column_stack([rng.uniform(0, 1920, 200), rng.uniform(0, 1080, 200)])
    hm = compute_heatmap(np.vstack([hot, noise]), 1920, 1080, sigma_px=40, bin_px=4)
    assert hm.shape == (1080 // 4, 1920 // 4)
    assert hm.max() == pytest.approx(1.0)
    iy, ix = np.unravel_index(hm.argmax(), hm.shape)
    assert abs(ix * 4 - 1400) < 30 and abs(iy * 4 - 300) < 30


def test_tc_rec_05_heatmap_ignores_off_screen_points():
    """TC-REC-05: points outside the screen (or NaN) don't crash or wrap around."""
    pts = np.array([[-500, 100], [5000, 100], [np.nan, np.nan], [960, 540]])
    hm = compute_heatmap(pts, 1920, 1080)
    iy, ix = np.unravel_index(hm.argmax(), hm.shape)
    assert abs(ix * 4 - 960) < 20 and abs(iy * 4 - 540) < 20


def test_tc_rec_06_empty_heatmap_is_zeros():
    """TC-REC-06: no points -> all-zero map (not NaN from a 0/0 normalisation)."""
    hm = compute_heatmap(np.empty((0, 2)), 1920, 1080)
    assert np.all(hm == 0)


def test_tc_rec_07_render_writes_png_same_size_as_screen(tmp_path):
    """TC-REC-07: the PNG matches the screenshot size so it overlays 1:1."""
    import cv2
    bg = np.full((1080, 1920, 3), 200, np.uint8)
    pts = np.array([[960.0, 540.0]] * 50)
    out = render_heatmap(pts, bg, tmp_path / "hm.png")
    img = cv2.imread(str(out))
    assert img is not None and img.shape == (1080, 1920, 3)
    assert not np.array_equal(img[540, 960], bg[540, 960])     # coloured at the hotspot
    assert np.array_equal(img[10, 10], bg[10, 10])             # untouched far away
