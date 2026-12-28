"""TC-BEN-*: offline benchmark (eyetracker/tools/benchmark.py)."""
import json
import math
from datetime import datetime

import numpy as np
import pytest

from eyetracker.tools import benchmark as bm
from helpers.synthetic_sessions import PPD, SYN_KEY, write_session

CACHED = f"cached:{SYN_KEY}"


def _t(sec):
    return datetime(2025, 1, 2, 10, 0, sec)


def test_tc_ben_01_target_metrics_known_values():
    """TC-BEN-01: constant offset → accuracy = offset; precision/S2S follow the injected deviations."""
    P = np.array([[110.0, 200.0], [90.0, 200.0], [110.0, 200.0], [90.0, 200.0]])   # mean (100, 200)
    m = bm.target_metrics((100.0, 160.0), P, ppd=10.0)
    assert m["err_deg"] == pytest.approx(4.0) and m["err_y_deg"] == pytest.approx(4.0) and m["err_x_deg"] == 0
    assert m["sd_deg"] == pytest.approx(1.0)                 # every frame 10 px from the mean
    assert m["s2s_deg"] == pytest.approx(2.0)                # successive frames 20 px apart
    assert m["frame_err_deg"] == pytest.approx(math.hypot(10, 40) / 10)


def test_tc_ben_02_latency_frames():
    """TC-BEN-02: frames until within 1° of the steady state; NaN if never."""
    P = np.array([[0.0, 0.0], [50.0, 0.0], [95.0, 0.0], [100.0, 0.0]])
    assert bm.latency_frames(P, np.array([100.0, 0.0]), ppd=10.0) == 2
    assert math.isnan(bm.latency_frames(P[:2], np.array([500.0, 0.0]), ppd=10.0))


def test_tc_ben_03_crop_to_frame_features_mediapipe_and_l2cs():
    """TC-BEN-03: position features computed on a crop map back to full-frame values."""
    W, H = 1280, 720
    crop_box, (cw, ch) = (400, 100, 800, 500), (400, 400)
    # a face centred at frame px (600, 300), eye-corner distance 80 px, box width 200 px
    cx_px, cy_px = 600.0, 300.0
    names = ["a_iris_h", "face_cx", "face_cy", "face_scale"]
    crop_vals = np.array([0.3, (cx_px - 400) / cw, (cy_px - 100) / cw, 80 / cw])      # MediaPipe: width units
    out = bm.crop_to_frame_features(crop_vals, names, crop_box, (ch, cw), (W, H), "width")
    assert out[0] == 0.3                                                             # gaze untouched
    assert out[1] == pytest.approx(cx_px / W) and out[2] == pytest.approx(cy_px / W)
    assert out[3] == pytest.approx(80 / W)
    names2 = ["gaze_pitch", "face_cx", "face_cy", "face_size"]
    crop2 = np.array([0.1, (cx_px - 400) / cw, (cy_px - 100) / ch, 200 / cw])        # L2CS: height fraction
    out2 = bm.crop_to_frame_features(crop2, names2, crop_box, (ch, cw), (W, H), "height")
    assert out2[1] == pytest.approx(cx_px / W) and out2[2] == pytest.approx(cy_px / H)
    assert out2[3] == pytest.approx(200 / W)


def test_tc_ben_04_cache_round_trip_and_staleness():
    """TC-BEN-04: features saved to the session cache load back; a frame-count mismatch invalidates."""
    s = write_session(now=_t(1))
    f = bm.load_features(s, SYN_KEY)
    assert f is not None and f.names[0] == "gaze_u" and f.X.shape == (len(s.frames), 6)
    s.frames.pop()
    assert bm.load_features(s, SYN_KEY) is None


def test_tc_ben_05_same_session_scores_only_validation_dots():
    """TC-BEN-05: a training session is scored on its held-out validation dots only ('same')."""
    s = write_session(noise_px=3.0, now=_t(2))
    [r] = bm.run_benchmark([s.path], extractor=CACHED)
    assert r.split == "same" and r.overall["n_targets"] == 5
    assert set(r.by_phase) == {"validation"}
    assert r.overall["err_deg"] < 0.3 and r.face_pct == 100.0


def test_tc_ben_06_cross_session_bias_and_noise_are_measured():
    """TC-BEN-06: an unseen session with a pure 80 px vertical bias → ~2° (y) accuracy;
    injected per-axis noise σ shows up as SD ≈ σ√2 and S2S ≈ 2σ."""
    train = write_session(noise_px=2.0, seed=1, now=_t(3))
    test = write_session(noise_px=8.0, offset_px=(0.0, 80.0), seed=2, now=_t(4))
    res = {r.session: r for r in bm.run_benchmark([train.path], [train.path, test.path], extractor=CACHED)}
    r = res[test.path.name]
    assert r.split == "cross" and r.overall["n_targets"] == 21              # all grid + validation dots
    assert r.overall["err_y_deg"] == pytest.approx(80 / PPD, abs=0.25)
    assert r.overall["err_x_deg"] < 0.25
    assert r.overall["sd_deg"] == pytest.approx(8 * math.sqrt(2) / PPD, rel=0.3)
    assert r.overall["s2s_deg"] == pytest.approx(2 * 8 / PPD, rel=0.3)
    assert res[train.path.name].split == "same"


def test_tc_ben_07_accuracy_session_and_filter_reduce_jitter():
    """TC-BEN-07: an 'accuracy' session is scored on its targets; a smoothing filter lowers S2S jitter
    and reports a finite latency."""
    train = write_session(noise_px=2.0, seed=3, now=_t(5))
    acc = write_session("accuracy", noise_px=10.0, seed=4, now=_t(6))
    [raw] = bm.run_benchmark([train.path], [acc.path], extractor=CACHED)
    [smooth] = bm.run_benchmark([train.path], [acc.path], extractor=CACHED, filter_kind="one_euro", strength=1.0)
    assert raw.overall["n_targets"] == 9 and set(raw.by_phase) == {"accuracy"}
    assert smooth.overall["s2s_deg"] < 0.8 * raw.overall["s2s_deg"]       # tuning-independent bound
    assert np.isfinite(smooth.latency_frames)


def test_tc_ben_08_blinks_dropped_and_pursuit_lag_labels():
    """TC-BEN-08: blink frames don't pollute training or scoring; lagged pursuit labels train cleanly."""
    s = write_session(noise_px=1.0, blink_every=4, pursuit_s=8.0, seed=5, now=_t(7))
    f = bm.load_features(s, SYN_KEY)
    X, Y, G = bm.calibration_samples(s, f)
    assert (X[:, 2] > 0.2).all()                                              # no blink rows kept
    pursuit_groups = G[G >= 100_000]
    assert len(np.unique(pursuit_groups)) >= 7                                # 1-second CV blocks
    [r] = bm.run_benchmark([s.path], extractor=CACHED)
    assert r.overall["err_deg"] < 0.3


def test_tc_ben_09_cli_end_to_end(tmp_path, capsys):
    """TC-BEN-09: the CLI prints the table and writes JSON; bad input exits with code 2."""
    train = write_session(noise_px=2.0, seed=6, now=_t(8))
    test = write_session(noise_px=2.0, offset_px=(40.0, 0.0), seed=7, now=_t(9))
    out = tmp_path / "res.json"
    code = bm.main(["--train", str(train.path), "--test", str(test.path), "--extractor", CACHED,
                    "--json", str(out)])
    assert code == 0
    text = capsys.readouterr().out
    assert "MEAN cross" in text and test.path.name[:20] in text
    data = json.loads(out.read_text())
    assert data[0]["split"] == "cross" and data[0]["overall"]["err_x_deg"] == pytest.approx(1.0, abs=0.25)
    assert bm.main(["--train", str(train.path), "--extractor", "cached:missing"]) == 2


def test_tc_ben_10_px_per_deg_from_meta():
    """TC-BEN-10: px/deg from meta.extra, from screen size + distance, else the default."""
    s = write_session(now=_t(10))
    assert bm.px_per_deg_for(s) == PPD
    s.meta.extra = {"screen_width_cm": 34.5, "viewing_distance_cm": 60.0}
    assert bm.px_per_deg_for(s) == pytest.approx(1920 / 34.5 * 2 * 60 * math.tan(math.radians(0.5)))
    s.meta.extra = {}
    assert bm.px_per_deg_for(s) == bm.DEFAULT_PX_PER_DEG


def test_tc_ben_11_model_option_and_reanchor_column(capsys):
    """TC-BEN-11: --model is passed to the factory (features without L2CS angles → Ridge); --reanchor K
    scores cross sessions after a K-dot re-anchor, which removes a gain + offset error that the plain
    cross score keeps; same-session rows have no re-anchor score."""
    train = write_session(noise_px=2.0, seed=11, now=_t(11))
    test = write_session(noise_px=2.0, offset_px=(60.0, -50.0), seed=12, now=_t(12))
    res = {r.session: r for r in bm.run_benchmark([train.path], [train.path, test.path], extractor=CACHED,
                                                  model="geometric+res", reanchor=9)}
    cross, same = res[test.path.name], res[train.path.name]
    assert cross.overall["err_deg"] > 1.5
    assert cross.overall["reanchor_err_deg"] < 0.3
    assert "reanchor_err_deg" not in same.overall
    assert bm.main(["--train", str(train.path), "--test", str(test.path), "--extractor", CACHED,
                    "--model", "ridge", "--reanchor", "5"]) == 0
    assert "re°" in capsys.readouterr().out


def test_tc_ben_12_grid_pass_filter():
    """TC-BEN-12: --grid-pass keeps only those passes over the grid (segment labels "on"/"on2"/"on3" from
    meta.json; one pass or several); recordings without labels count as pass 1."""
    s = write_session(noise_px=1.0, seed=11, now=_t(12))
    f = bm.load_features(s, SYN_KEY)
    grid_ids = sorted({seg.segment for seg in bm.target_segments(s, ("grid",))})
    third = len(grid_ids) // 3
    parts = [grid_ids[:third], grid_ids[third:2 * third], grid_ids[2 * third:]]
    labels = {g: lab for lab, ids in zip(("on", "on2", "on3"), parts) for g in ids}
    s.meta.extra = {**(s.meta.extra or {}), "segments": [{"segment": g, "label": labels[g]} for g in grid_ids]}
    gids = lambda G: set(G.tolist()) & set(grid_ids)       # noqa: E731
    assert gids(bm.calibration_samples(s, f)[2]) == set(grid_ids)
    assert gids(bm.calibration_samples(s, f, grid_pass=1)[2]) == set(parts[0])
    assert gids(bm.calibration_samples(s, f, grid_pass=3)[2]) == set(parts[2])
    assert gids(bm.calibration_samples(s, f, grid_pass=(1, 2))[2]) == set(parts[0]) | set(parts[1])
    assert bm.grid_pass_of("on") == 1 and bm.grid_pass_of("val3") == 3
    s.meta.extra = {}
    assert gids(bm.calibration_samples(s, f, grid_pass=1)[2]) == set(grid_ids)
