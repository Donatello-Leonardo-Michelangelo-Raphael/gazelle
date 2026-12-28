"""TC-HW-04..06: real gaze backends on live camera frames.  Opt-in:  pytest -m camera -v

Look at the screen, face the camera, normal lighting.
"""
import numpy as np
import pytest

pytest.importorskip("eyetracker.backends.base", reason="backends not implemented yet")
from eyetracker.backends.base import create_backend  # noqa: E402
from eyetracker.camera import CameraStream, list_cameras  # noqa: E402

pytestmark = pytest.mark.camera


def grab_frames(n=60):
    cams = list_cameras()
    if not cams:
        pytest.fail("No camera detected")
    frames = []
    with CameraStream(cams[0].index) as stream:
        for _ in range(10):
            stream.read_latest(timeout=5.0)
        while len(frames) < n:
            got = stream.read_latest(timeout=2.0)
            assert got is not None
            frames.append(got[0])
    return frames


@pytest.fixture(scope="module")
def frames():
    return grab_frames()


def test_tc_hw_04_mediapipe_finds_face_most_of_the_time(frames):
    """TC-HW-04: MediaPipe detects your face in ≥ 80% of 60 frames."""
    be = create_backend("mediapipe")
    try:
        results = [be.extract(f) for f in frames]
    finally:
        be.close()
    rate = np.mean([r.face_found for r in results])
    print(f"\nface detected in {rate:.0%} of frames")
    assert rate >= 0.8, "face not found reliably: check lighting, distance (50–70 cm), camera choice"


def test_tc_hw_05_mediapipe_features_are_sane(frames):
    """TC-HW-05: 19 finite features; eyes open (EAR > 0.15); iris positions within [-1.5, 1.5]."""
    be = create_backend("mediapipe")
    try:
        found = [r for r in (be.extract(f) for f in frames) if r.face_found]
    finally:
        be.close()
    assert found
    feats = np.vstack([r.features for r in found])
    assert feats.shape[1] == 19 and np.all(np.isfinite(feats))
    ear = float(np.median([r.eye_openness for r in found]))
    print(f"\nmedian EAR {ear:.3f}")
    assert ear > 0.15, "eyes look closed/half-closed: look straight at the screen while this test runs"
    names = be.feature_names
    iris_cols = [i for i, n in enumerate(names) if "iris" in n]
    worst = float(np.abs(feats[:, iris_cols]).max())
    assert worst < 1.5, f"iris position {worst:.2f} out of range: landmarks unstable (lighting? distance?)"


# TC-HW-06 (L2CS on the GPU) now lives in test_gpu_live.py as TC-GPU-01..05.
