"""TC-PRO-*: saving / loading trained gaze profiles.

"""
import numpy as np
import pytest

pytest.importorskip("eyetracker.model.profile", reason="profile storage not implemented yet")
from eyetracker.geometry import ScreenRect  # noqa: E402
from eyetracker.model.profile import load_profile, profile_path, save_profile, slugify  # noqa: E402


@pytest.mark.parametrize("name,slug", [
    ("Example HD WebCam", "example-hd-webcam"),
    ("Integrated Camera", "integrated-camera"),
    ("  USB2.0 HD UVC WebCam (#2) ", "usb2-0-hd-uvc-webcam-2"),
    ("Caméra intégrée", "camera-integree"),
])
def test_tc_pro_01_slugify(name, slug):
    """TC-PRO-01: camera names become safe, readable file names."""
    assert slugify(name) == slug


def test_tc_pro_02_path_per_camera_and_backend(isolated_home):
    """TC-PRO-02: profiles/<camera-slug>__<backend>.joblib under the app folder."""
    p = profile_path("Example HD WebCam", "mediapipe")
    assert p == isolated_home / "profiles" / "example-hd-webcam__mediapipe.joblib"
    assert profile_path("Example HD WebCam", "l2cs") != p


def test_tc_pro_03_round_trip_predicts_identically(trained_profile, subject):
    """TC-PRO-03: save → load gives a profile whose predictions are bit-identical."""
    path = save_profile(trained_profile)
    assert path.exists()
    loaded = load_profile("Synthetic Cam", "fake")
    assert loaded is not None
    X = np.vstack([subject.features(x, y) for x, y in [(100, 100), (960, 540), (1800, 1000)]])
    np.testing.assert_array_equal(loaded.regressor.predict(X), trained_profile.regressor.predict(X))
    assert loaded.ear_threshold == trained_profile.ear_threshold
    assert loaded.screen == trained_profile.screen


def test_tc_pro_04_missing_profile_returns_none():
    """TC-PRO-04: no profile yet -> None (app then starts calibration)."""
    assert load_profile("Never Calibrated Cam", "mediapipe") is None


def test_tc_pro_05_matches_checks_backend_camera_screen(trained_profile, screen):
    """TC-PRO-05: a profile is only valid for the same backend, camera and screen size."""
    assert trained_profile.matches("fake", "Synthetic Cam", screen)
    assert not trained_profile.matches("mediapipe", "Synthetic Cam", screen)
    assert not trained_profile.matches("fake", "Other Cam", screen)
    assert not trained_profile.matches("fake", "Synthetic Cam", ScreenRect(0, 0, 2560, 1440))


def test_tc_pro_06_corrupt_profile_returns_none(isolated_home):
    """TC-PRO-06: a damaged profile file doesn't crash the app; it's treated as missing."""
    p = profile_path("Broken Cam", "mediapipe")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"definitely not a joblib file")
    assert load_profile("Broken Cam", "mediapipe") is None


def test_tc_pro_07_saving_overwrites_previous(trained_profile):
    """TC-PRO-07: recalibrating replaces the old profile for that camera+backend."""
    save_profile(trained_profile)
    trained_profile.ear_threshold = 0.2
    save_profile(trained_profile)
    assert load_profile("Synthetic Cam", "fake").ear_threshold == 0.2


def test_tc_pro_08_noise_px_round_trip_and_old_profiles(trained_profile):
    """TC-PRO-08: the measured fixation noise is saved with the profile; profiles saved before the field
    existed still load, with noise_px = None (smoothing falls back to its default noise model)."""
    assert trained_profile.noise_px is None                    # default
    trained_profile.noise_px = (41.5, 33.0)
    save_profile(trained_profile)
    assert load_profile("Synthetic Cam", "fake").noise_px == (41.5, 33.0)
    del trained_profile.__dict__["noise_px"]                   # what an older pickle looks like
    save_profile(trained_profile)
    old = load_profile("Synthetic Cam", "fake")
    assert old is not None and "noise_px" in vars(old) and old.noise_px is None


def test_tc_pro_09_model_kind_preprocess_and_old_profiles(trained_profile, screen):
    """TC-PRO-09: model_kind / model_scores / preprocess round-trip; older pickles load as ridge with no
    preprocessing; matches() also checks the preprocessing when asked to."""
    trained_profile.model_kind, trained_profile.preprocess = "geometric+res", "blur3"
    trained_profile.model_scores = {"ridge": 1.5}
    save_profile(trained_profile)
    p = load_profile("Synthetic Cam", "fake")
    assert (p.model_kind, p.preprocess, p.model_scores) == ("geometric+res", "blur3", {"ridge": 1.5})
    assert p.matches("fake", "synthetic cam", screen) and p.matches("fake", "Synthetic Cam", screen, "blur3")
    assert not p.matches("fake", "Synthetic Cam", screen, "")
    for name in ("model_kind", "model_scores", "preprocess"):
        del trained_profile.__dict__[name]
    save_profile(trained_profile)
    old = load_profile("Synthetic Cam", "fake")
    assert (old.model_kind, old.model_scores, old.preprocess) == ("ridge", {}, "")


def test_tc_pro_10_calibration_scores_round_trip_and_old_profiles(trained_profile):
    """TC-PRO-10: the new calibration scores (dots, cross-check, jitter, data loss, posture check) and the
    exposure reference round-trip; older pickles load with neutral defaults."""
    names = {"validation_dots": 9, "cv_error_deg": 1.3, "precision_deg": 0.5, "data_loss_pct": 2.0,
             "posture_error_deg": 2.4, "posture_errors": {"posture_back": 2.0}, "posture_trained": True,
             "exposure_ref": -6.0}
    for k, v in names.items():
        setattr(trained_profile, k, v)
    save_profile(trained_profile)
    p = load_profile("Synthetic Cam", "fake")
    assert all(getattr(p, k) == v for k, v in names.items())
    for k in names:
        del trained_profile.__dict__[k]
    save_profile(trained_profile)
    old = load_profile("Synthetic Cam", "fake")
    assert (old.validation_dots, old.cv_error_deg, old.posture_errors, old.posture_trained, old.exposure_ref) \
        == (0, None, {}, False, None)
