"""TC-CAM-*: camera listing, resolution by name, threaded latest-frame stream.

"""
import pytest

camera = pytest.importorskip("eyetracker.camera", reason="eyetracker.camera not implemented yet")
from eyetracker.camera import (  # noqa: E402
    CameraInfo, CameraNotFoundError, CameraStream, list_cameras, resolve_camera,
)

from helpers.fake_backend import capture_factory  # noqa: E402


@pytest.fixture
def devices(monkeypatch):
    """Patch the DirectShow device enumeration with a controllable list."""
    names = ["Example HD WebCam", "Integrated Camera"]
    monkeypatch.setattr(camera, "_device_names", lambda: list(names))
    return names


def test_tc_cam_01_list_cameras_keeps_directshow_order(devices):
    """TC-CAM-01: index i == position in the DirectShow list (matches cv2.CAP_DSHOW)."""
    assert list_cameras() == [CameraInfo(0, "Example HD WebCam"), CameraInfo(1, "Integrated Camera")]


def test_tc_cam_02_no_cameras_gives_empty_list(monkeypatch):
    """TC-CAM-02: no devices -> [] (the wizard then shows 'No camera found')."""
    monkeypatch.setattr(camera, "_device_names", lambda: [])
    assert list_cameras() == []


def test_tc_cam_03_resolve_by_name_case_insensitive(devices):
    """TC-CAM-03: saved name matches regardless of case."""
    cams = list_cameras()
    assert resolve_camera(cams, "example hd webcam", None).index == 0


def test_tc_cam_04_name_wins_when_index_changed(devices):
    """TC-CAM-04: user plugged in another camera, indices shifted -> still finds the C270 by name."""
    devices.insert(0, "OBS Virtual Camera")
    cams = list_cameras()
    found = resolve_camera(cams, "Example HD WebCam", 0)   # saved index 0 is now OBS
    assert found == CameraInfo(1, "Example HD WebCam")


def test_tc_cam_05_missing_named_camera_raises_with_choices(devices):
    """TC-CAM-05: saved camera unplugged -> clear error listing what *is* available; no silent fallback."""
    cams = list_cameras()
    with pytest.raises(CameraNotFoundError) as exc:
        resolve_camera(cams, "Some Other Cam", 0)
    msg = str(exc.value)
    assert "Some Other Cam" in msg and "Example HD WebCam" in msg and "Integrated Camera" in msg


def test_tc_cam_06_index_used_when_no_name_saved(devices):
    """TC-CAM-06: legacy config with only an index still works."""
    assert resolve_camera(list_cameras(), None, 1).name == "Integrated Camera"


def test_tc_cam_07_bad_index_and_no_name_raises(devices):
    """TC-CAM-07: index out of range and no name -> CameraNotFoundError."""
    with pytest.raises(CameraNotFoundError):
        resolve_camera(list_cameras(), None, 7)


def test_tc_cam_08_stream_returns_latest_frame():
    """TC-CAM-08: CameraStream delivers frames with timestamps; newer frames replace older ones."""
    factory = capture_factory()
    with CameraStream(0, capture_factory=factory) as stream:
        first = stream.read_latest(timeout=2.0)
        assert first is not None
        frame1, t1 = first
        assert frame1.shape == (480, 640, 3)
        second = stream.read_latest(timeout=2.0)
        assert second is not None
        frame2, t2 = second
        assert t2 >= t1
        assert int(frame2[0, 0, 0]) != int(frame1[0, 0, 0]) or t2 > t1


def test_tc_cam_09_stream_requests_resolution():
    """TC-CAM-09: width/height/fps are requested from the capture device."""
    import cv2
    factory = capture_factory()
    with CameraStream(0, width=1280, height=720, fps=30, capture_factory=factory):
        pass
    props = factory.created[0].props
    assert props.get(cv2.CAP_PROP_FRAME_WIDTH) == 1280
    assert props.get(cv2.CAP_PROP_FRAME_HEIGHT) == 720


def test_tc_cam_10_open_failure_raises():
    """TC-CAM-10: a camera that can't be opened (in use by Teams/Zoom?) -> CameraNotFoundError."""
    factory = capture_factory(opens=False)
    stream = CameraStream(0, capture_factory=factory)
    with pytest.raises(CameraNotFoundError):
        stream.start()


def test_tc_cam_11_stop_releases_device():
    """TC-CAM-11: leaving the context releases the device (camera light goes off)."""
    factory = capture_factory()
    with CameraStream(0, capture_factory=factory) as stream:
        stream.read_latest(timeout=2.0)
    assert factory.created[0].released


def test_tc_cam_12_read_times_out_when_device_dies():
    """TC-CAM-12: device stops delivering (unplugged) -> read_latest returns None after timeout."""
    factory = capture_factory(fail_after=1)
    with CameraStream(0, capture_factory=factory) as stream:
        stream.read_latest(timeout=2.0)          # consume the one good frame
        assert stream.read_latest(timeout=0.3) is None


def test_tc_cam_13_mjpg_set_after_size_and_fps():
    """TC-CAM-13: FOURCC is set after width/height/fps (DirectShow drops MJPG if FPS is set later)."""
    import cv2
    order = []

    def factory(index, *a, **k):
        from helpers.fake_backend import FakeCapture
        cap = FakeCapture(index)
        real_set = cap.set
        cap.set = lambda prop, v: (order.append(prop), real_set(prop, v))[1]
        return cap

    with CameraStream(0, width=1280, height=720, fps=30, fourcc="MJPG", capture_factory=factory):
        pass
    i = order.index
    assert i(cv2.CAP_PROP_FOURCC) > max(i(cv2.CAP_PROP_FRAME_WIDTH), i(cv2.CAP_PROP_FRAME_HEIGHT), i(cv2.CAP_PROP_FPS))


def test_tc_cam_14_manual_and_auto_exposure():
    """TC-CAM-14: exposure=-6 turns auto-exposure off and sets it; exposure=None turns auto back on."""
    import cv2
    factory = capture_factory()
    with CameraStream(0, exposure=-6, capture_factory=factory):
        pass
    props = factory.created[0].props
    assert props[cv2.CAP_PROP_AUTO_EXPOSURE] == camera.AUTO_EXPOSURE_OFF
    assert props[cv2.CAP_PROP_EXPOSURE] == -6
    with CameraStream(0, capture_factory=factory):
        pass
    props = factory.created[1].props
    assert props[cv2.CAP_PROP_AUTO_EXPOSURE] == camera.AUTO_EXPOSURE_ON
    assert cv2.CAP_PROP_EXPOSURE not in props


def test_tc_cam_15_camera_kwargs_from_settings():
    """TC-CAM-15: 720p settings request MJPG; 640×480 keeps the default codec."""
    from eyetracker.config import Settings
    s = Settings()
    assert camera.camera_kwargs(s) == {"width": 1280, "height": 720, "fps": 30, "fourcc": "MJPG", "exposure": -6.0}
    s.camera_width, s.camera_height, s.camera_exposure = 640, 480, -6.0
    assert camera.camera_kwargs(s)["fourcc"] is None and camera.camera_kwargs(s)["exposure"] == -6.0


def test_tc_cam_16_set_exposure_applied_by_capture_thread():
    """TC-CAM-16: set_exposure() is applied between reads (manual mode + value) and recorded on the stream."""
    import time as _t
    import cv2
    factory = capture_factory()
    with CameraStream(0, capture_factory=factory) as stream:
        stream.read_latest(timeout=2.0)
        stream.set_exposure(-9)
        deadline = _t.monotonic() + 2
        while stream.exposure != -9 and _t.monotonic() < deadline:
            stream.read_latest(timeout=0.5)
    props = factory.created[0].props
    assert props[cv2.CAP_PROP_EXPOSURE] == -9 and props[cv2.CAP_PROP_AUTO_EXPOSURE] == camera.AUTO_EXPOSURE_OFF
    assert stream.exposure == -9
