"""TC-HW-01..03: real webcam checks.  Opt-in:  pytest -m camera -v

Sit in front of the camera with normal lighting before running.
Tests the first camera found; set EYETRACKER_TEST_CAMERA="Example HD WebCam" to pick one by name.
"""
import os
import time

import pytest

pytest.importorskip("eyetracker.camera", reason="eyetracker.camera not implemented yet")
from eyetracker.camera import CameraStream, list_cameras  # noqa: E402

pytestmark = pytest.mark.camera


@pytest.fixture
def cam_index():
    cams = list_cameras()
    if not cams:
        pytest.fail("No camera detected by DirectShow. Is it plugged in / enabled in Device Manager?")
    wanted = os.environ.get("EYETRACKER_TEST_CAMERA")          # optional: name to test
    if wanted:
        match = [c for c in cams if c.name.lower() == wanted.lower()]
        assert match, f"{wanted!r} not found; available: {[c.name for c in cams]}"
        return match[0].index
    return cams[0].index


def test_tc_hw_01_cameras_are_listed_with_names():
    """TC-HW-01: at least one camera, each with a non-empty human-readable name."""
    cams = list_cameras()
    print("\nDetected cameras:", [f"{c.index}: {c.name}" for c in cams])
    assert cams and all(c.name.strip() for c in cams)


def test_tc_hw_02_camera_delivers_at_least_15_fps(cam_index):
    """TC-HW-02: over 3 s the stream delivers ≥ 15 distinct frames per second."""
    with CameraStream(cam_index) as stream:
        stream.read_latest(timeout=5.0)                        # warm-up (auto exposure)
        stamps = set()
        t_end = time.monotonic() + 3.0
        while time.monotonic() < t_end:
            got = stream.read_latest(timeout=1.0)
            assert got is not None, "camera stopped delivering frames"
            stamps.add(got[1])
        fps = len(stamps) / 3.0
    print(f"\nmeasured fps: {fps:.1f}")
    assert fps >= 15


def test_tc_hw_03_frames_are_not_black(cam_index):
    """TC-HW-03: frames have real content (lens not covered, privacy shutter open)."""
    with CameraStream(cam_index) as stream:
        for _ in range(10):
            stream.read_latest(timeout=5.0)
        frame, _ = stream.read_latest(timeout=5.0)
    assert frame.mean() > 20, "frame is almost black: privacy shutter closed or no light?"
    assert frame.std() > 5, "frame is flat: camera may be covered"
