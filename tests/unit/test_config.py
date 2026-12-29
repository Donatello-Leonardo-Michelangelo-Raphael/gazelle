"""TC-CFG-*: settings load/save robustly.

"""
import json

import pytest

config = pytest.importorskip("eyetracker.config", reason="eyetracker.config not implemented yet")
from eyetracker.config import Settings, app_data_dir, config_path, load_settings, save_settings  # noqa: E402


def test_tc_cfg_01_defaults_when_file_missing(tmp_path):
    """TC-CFG-01: no config.json -> documented defaults."""
    s = load_settings(tmp_path / "nope.json")
    assert s == Settings()
    assert s.backend == "auto" and s.device == "auto"          # NVIDIA GPU when available
    assert s.engine_standby is True                             # fast start, no GPU memory while idle
    assert s.learn_from_clicks is True                          # live correction from clicks (can be switched off)
    assert s.smoothing == "fixation"
    assert s.camera_name is None
    assert s.overlay.circle_radius == 18 and s.overlay.color == "#FF00FF" and s.overlay.opacity == 1.0
    assert s.activation.min_reversals == 3
    assert s.first_run_complete is False


def test_tc_cfg_02_round_trip(tmp_path):
    """TC-CFG-02: save then load returns an equal Settings object."""
    s = Settings(camera_name="Example HD WebCam", camera_index=1, backend="l2cs", device="cuda",
                 smoothing="kalman", smoothing_strength=0.8, logging_enabled=True,
                 first_run_complete=True)
    s.overlay.color = "#FF0000"
    s.activation.min_px = 40
    p = tmp_path / "config.json"
    save_settings(s, p)
    assert load_settings(p) == s


def test_tc_cfg_03_unknown_keys_ignored(tmp_path):
    """TC-CFG-03: keys from a newer/older version don't crash loading."""
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"backend": "l2cs", "future_feature": 42, "overlay": {"sparkles": True}}))
    s = load_settings(p)
    assert s.backend == "l2cs"
    assert not hasattr(s, "future_feature")


def test_tc_cfg_04_missing_keys_filled_with_defaults(tmp_path):
    """TC-CFG-04: a partial file (incl. partial nested sections) keeps defaults for the rest."""
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"camera_name": "Cam X", "overlay": {"opacity": 0.5}}))
    s = load_settings(p)
    assert s.camera_name == "Cam X"
    assert s.overlay.opacity == 0.5
    assert s.overlay.circle_radius == 18          # default kept
    assert s.smoothing == "fixation"


def test_tc_cfg_05_corrupt_json_falls_back_and_backs_up(tmp_path):
    """TC-CFG-05: garbage file -> defaults, and the bad file is preserved as .bak."""
    p = tmp_path / "config.json"
    p.write_text("{ this is not json")
    s = load_settings(p)
    assert s == Settings()
    assert (tmp_path / "config.json.bak").exists()


@pytest.mark.parametrize("key,bad,expected", [
    ("backend", "tensorflow", "auto"),
    ("device", "tpu", "auto"),
    ("smoothing", "magic", "fixation"),
    ("smoothing_strength", "high", 0.5),
])
def test_tc_cfg_06_invalid_values_reset_to_default(tmp_path, key, bad, expected):
    """TC-CFG-06: wrong type / unknown enum value -> that field's default."""
    p = tmp_path / "config.json"
    p.write_text(json.dumps({key: bad}))
    assert getattr(load_settings(p), key) == expected


@pytest.mark.parametrize("data,attr,expected", [
    ({"smoothing_strength": 7}, ("smoothing_strength",), 1.0),
    ({"smoothing_strength": -1}, ("smoothing_strength",), 0.0),
    ({"viewing_distance_cm": 5}, ("viewing_distance_cm",), 30.0),
    ({"overlay": {"circle_radius": 500}}, ("overlay", "circle_radius"), 80),
    ({"overlay": {"opacity": 0}}, ("overlay", "opacity"), 0.1),
])
def test_tc_cfg_07_out_of_range_values_are_clamped(tmp_path, data, attr, expected):
    """TC-CFG-07: numeric values outside the allowed range are clamped."""
    p = tmp_path / "config.json"
    p.write_text(json.dumps(data))
    obj = load_settings(p)
    for a in attr:
        obj = getattr(obj, a)
    assert obj == pytest.approx(expected)


def test_tc_cfg_11_v2_config_keeps_explicit_engine(tmp_path):
    """TC-CFG-11: a v2 config that explicitly chose MediaPipe keeps it."""
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"backend": "mediapipe", "device": "auto", "config_version": 2}))
    s = load_settings(p)
    assert s.backend == "mediapipe" and s.device == "auto"


def test_tc_cfg_12_v1_config_upgraded_once(tmp_path):
    """TC-CFG-12: a v1 config (before NVIDIA / high-contrast pointer) → engine auto + new pointer,
    but custom pointer choices are respected."""
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"backend": "mediapipe", "camera_name": "Cam",
                             "overlay": {"circle_radius": 14, "color": "#3FA9F5", "opacity": 0.8}}))
    s = load_settings(p)
    assert s.backend == "auto" and s.config_version == 2
    assert (s.overlay.circle_radius, s.overlay.color, s.overlay.opacity) == (18, "#FF00FF", 1.0)
    p.write_text(json.dumps({"backend": "l2cs", "overlay": {"circle_radius": 30, "color": "#00FF00"}}))
    s = load_settings(p)
    assert s.backend == "l2cs" and s.overlay.circle_radius == 30 and s.overlay.color == "#00FF00"


def test_tc_cfg_08_save_is_atomic(tmp_path):
    """TC-CFG-08: no temp file left behind; result is valid JSON."""
    p = tmp_path / "config.json"
    save_settings(Settings(), p)
    assert json.loads(p.read_text())["backend"] == "auto"
    assert not list(tmp_path.glob("*.tmp"))


def test_tc_cfg_09_app_data_dir_respects_env(isolated_home):
    """TC-CFG-09: EYETRACKER_HOME overrides %APPDATA%\\EyeTracker (tests rely on this)."""
    assert app_data_dir() == isolated_home
    assert config_path() == isolated_home / "config.json"


def test_tc_cfg_10_default_path_used_when_none(isolated_home):
    """TC-CFG-10: save/load without a path use app_data_dir()/config.json."""
    save_settings(Settings(camera_name="Default Path Cam"))
    assert (isolated_home / "config.json").exists()
    assert load_settings().camera_name == "Default Path Cam"


def test_tc_cfg_13_camera_settings_validated(tmp_path):
    """TC-CFG-13: camera resolution must be a supported size; exposure is clamped; junk falls back to defaults."""
    import json
    from eyetracker.config import load_settings
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"config_version": 2, "camera_width": 999, "camera_height": 1, "camera_exposure": "x"}))
    s = load_settings(p)
    assert (s.camera_width, s.camera_height, s.camera_exposure) == (1280, 720, None)
    p.write_text(json.dumps({"config_version": 2}))
    assert load_settings(p).camera_exposure == -6.0          # key missing -> new default
    p.write_text(json.dumps({"config_version": 2, "camera_width": 640, "camera_height": 480, "camera_exposure": -40}))
    s = load_settings(p)
    assert (s.camera_width, s.camera_height, s.camera_exposure) == (640, 480, -13.0)


def test_tc_cfg_14_smart_exposure_default_and_load(tmp_path):
    """TC-CFG-14: smart exposure is on by default (old configs too); an explicit false is kept."""
    import json
    from eyetracker.config import load_settings
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"config_version": 2}))
    assert load_settings(p).camera_smart_exposure is True
    p.write_text(json.dumps({"config_version": 2, "camera_smart_exposure": False, "camera_exposure": -8}))
    s = load_settings(p)
    assert s.camera_smart_exposure is False and s.camera_exposure == -8


def test_tc_cfg_15_gaze_model_default_and_validation(tmp_path):
    """TC-CFG-15: the profile model defaults to geometric+res (old configs too); a valid choice is kept,
    junk falls back to the default."""
    import json
    from eyetracker.config import GAZE_MODELS, Settings, load_settings
    from eyetracker.model.geometric import DEFAULT_MODEL, MODEL_KINDS
    assert Settings().gaze_model == DEFAULT_MODEL == "geometric+res" and set(GAZE_MODELS) == set(MODEL_KINDS)
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"config_version": 2}))
    assert load_settings(p).gaze_model == "geometric+res"
    p.write_text(json.dumps({"config_version": 2, "gaze_model": "ridge"}))
    assert load_settings(p).gaze_model == "ridge"
    p.write_text(json.dumps({"config_version": 2, "gaze_model": "magic"}))
    assert load_settings(p).gaze_model == "geometric+res"


def test_tc_cfg_16_eye_mouse_settings_defaults_and_validation(tmp_path):
    """TC-CFG-16: eye-mouse settings default to 0.5 s / 3× / 1.0 s / 2× / 0.3 s; values are clamped into
    their ranges and junk falls back to the default."""
    s = Settings()
    assert (s.eye_mouse_dwell_s, s.eye_mouse_radius_mult, s.eye_mouse_unlatch_s, s.eye_mouse_unlatch_mult,
            s.double_blink_gap_s) == (0.5, 3.0, 1.0, 2.0, 0.3)
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"eye_mouse_dwell_s": 99, "eye_mouse_radius_mult": 0.1, "eye_mouse_unlatch_s": "x",
                             "eye_mouse_unlatch_mult": 3.5, "double_blink_gap_s": True}), encoding="utf-8")
    s = load_settings(p)
    assert s.eye_mouse_dwell_s == 3.0 and s.eye_mouse_radius_mult == 1.0
    assert s.eye_mouse_unlatch_s == 1.0 and s.eye_mouse_unlatch_mult == 3.5 and s.double_blink_gap_s == 0.3
    save_settings(s, p)
    assert load_settings(p) == s


def test_tc_cfg_recordings_are_opt_in(tmp_path):
    """TC-CFG-OPT: face recordings are off for new users and for configs without the key; an explicit choice is kept."""
    from eyetracker.config import Settings, load_settings
    assert Settings().record_sessions is False
    p = tmp_path / "config.json"
    for text, expect in (("{}", False), ('{"record_sessions": true}', True), ('{"record_sessions": false}', False)):
        p.write_text(text, encoding="utf-8")
        assert load_settings(p).record_sessions is expect
