"""TC-RMT-*: the out-of-process engine host that guarantees GPU memory is freed after a session.

Uses CPU-only fake backends, so no GPU is needed.
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("eyetracker.backends.remote", reason="remote backend not implemented yet")
from eyetracker.backends.base import BackendUnavailableError  # noqa: E402
from eyetracker.backends.remote import RemoteBackend  # noqa: E402

ECHO = "helpers.fake_remote:EchoBackend"


def pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes
        SYNCHRONIZE, WAIT_TIMEOUT = 0x00100000, 0x00000102
        h = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
        if not h:
            return False
        try:
            return ctypes.windll.kernel32.WaitForSingleObject(h, 0) == WAIT_TIMEOUT
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    import os
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


@pytest.fixture(scope="module")
def echo():
    rb = RemoteBackend(ECHO, {"tag": "t"}, name="echo", ready_timeout=60)
    yield rb
    rb.close()


def test_tc_rmt_01_handshake_reports_child_info(echo):
    """TC-RMT-01: the child reports ready with its pid, device info and feature names."""
    info = echo.wait_ready()
    assert info["device"] == "cpu" and info["tag"] == "t"
    assert info["pid"] == echo.pid and echo.feature_names == ["mean", "rows", "cols", "pid"]


def test_tc_rmt_02_frames_round_trip_through_shared_memory(echo):
    """TC-RMT-02: the child sees exactly the frame the parent sent and returns a full FeatureResult."""
    frame = np.full((480, 640, 3), 77, np.uint8)
    r = echo.extract(frame)
    assert r.face_found and r.features[0] == pytest.approx(77) and tuple(r.features[1:3]) == (480, 640)
    assert r.features[3] == echo.pid                     # computed in the child process
    assert r.landmarks.shape == (478, 3) and r.head_pose == (1.0, 2.0, 3.0)


def test_tc_rmt_03_frame_size_change(echo):
    """TC-RMT-03: a new resolution re-allocates the shared buffer transparently."""
    assert tuple(echo.extract(np.zeros((720, 1280, 3), np.uint8)).features[1:3]) == (720, 1280)
    assert tuple(echo.extract(np.ones((240, 320, 3), np.uint8)).features[1:3]) == (240, 320)


def test_tc_rmt_04_errors_in_extract_surface_cleanly(echo):
    """TC-RMT-04: an exception inside the child's extract → BackendUnavailableError; child keeps working."""
    with pytest.raises(BackendUnavailableError, match="bad frame"):
        echo.extract(np.full((10, 10, 3), 255, np.uint8))
    assert echo.extract(np.zeros((10, 10, 3), np.uint8)).face_found


def test_tc_rmt_05_close_terminates_child():
    """TC-RMT-05: close() makes the child process exit, which is what frees GPU memory."""
    rb = RemoteBackend(ECHO, name="echo")
    rb.wait_ready(60)
    pid = rb.pid
    assert pid_alive(pid)
    rb.close()
    assert not rb.is_alive() and not pid_alive(pid)
    rb.close()                                            # idempotent


def test_tc_rmt_06_startup_failure_reported():
    """TC-RMT-06: a backend that can't start (e.g. no CUDA) → BackendUnavailableError with the reason."""
    rb = RemoteBackend("helpers.fake_remote:FailingInitBackend", name="failing")
    with pytest.raises(BackendUnavailableError, match="CUDA is not available"):
        rb.wait_ready(60)
    assert not rb.is_alive()


def test_tc_rmt_07_child_crash_detected():
    """TC-RMT-07: if the child dies abruptly, the next extract raises instead of hanging."""
    rb = RemoteBackend(ECHO, name="echo", frame_timeout=5)
    rb.wait_ready(60)
    rb._simulate_crash()
    time.sleep(0.5)
    with pytest.raises(BackendUnavailableError):
        rb.extract(np.zeros((10, 10, 3), np.uint8))
    rb.close()


def test_tc_rmt_09_close_while_another_thread_waits_for_startup():
    """TC-RMT-09: Esc during engine start-up: close() from the UI thread makes the waiting worker bail out
    cleanly (BackendUnavailableError, never an OSError) and the child is gone afterwards."""
    import threading
    rb = RemoteBackend("helpers.fake_remote:SlowInitBackend", {"seconds": 8}, name="slow")
    errors = []

    def worker():
        try:
            rb.wait_ready(60)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    th = threading.Thread(target=worker)
    th.start()
    time.sleep(1.0)
    t = time.monotonic()
    rb.close()
    th.join(10)
    assert not th.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], BackendUnavailableError), errors
    assert not rb.is_alive()
    assert time.monotonic() - t < 7          # join 3 s + kill, never the full start-up time


def test_tc_rmt_10_startup_can_be_cancelled():
    """TC-RMT-10: wait_ready(cancelled=…) returns promptly when the session is stopped."""
    rb = RemoteBackend("helpers.fake_remote:SlowInitBackend", {"seconds": 8}, name="slow")
    flag = {"stop": False}
    t = time.monotonic()
    import threading
    threading.Timer(0.5, lambda: flag.update(stop=True)).start()
    with pytest.raises(BackendUnavailableError, match="cancelled"):
        rb.wait_ready(60, cancelled=lambda: flag["stop"])
    assert time.monotonic() - t < 2
    rb.close()
    assert not rb.is_alive()


def test_tc_rmt_08_child_exits_when_parent_dies(tmp_path):
    """TC-RMT-08: kill the app abruptly → its engine child exits on its own (no stranded GPU memory)."""
    script = tmp_path / "parent.py"
    tests_dir = Path(__file__).resolve().parents[1]
    root = tests_dir.parent
    script.write_text(
        "import sys, os\n"
        f"sys.path[:0] = [{str(root)!r}, {str(tests_dir)!r}]\n"
        "from eyetracker.backends.remote import RemoteBackend\n"
        "if __name__ == '__main__':\n"
        f"    rb = RemoteBackend({ECHO!r}, name='echo')\n"
        "    rb.wait_ready(60)\n"
        "    print(rb.pid, flush=True)\n"
        "    os._exit(0)\n", encoding="utf-8")
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=90)
    child = int(out.stdout.strip().splitlines()[-1])
    deadline = time.monotonic() + 6
    while pid_alive(child) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not pid_alive(child), "engine child outlived its parent"


def test_tc_rmt_11_standby_child_warms_up_then_activates():
    """TC-RMT-11: a standby child runs its warm-up, waits, then becomes a working engine on activate()."""
    rb = RemoteBackend(ECHO, {"tag": "sb"}, name="echo", prepare="helpers.fake_remote:prepare_echo", standby=True)
    try:
        with pytest.raises(BackendUnavailableError, match="standby"):
            rb.wait_ready(1)                                  # must be activated first
        deadline = time.monotonic() + 30
        while not rb.is_standby_ready() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert rb.is_standby_ready()
        rb.activate({"device": "cuda-fake"})
        info = rb.wait_ready(30)
        assert info["prepared"] == "warmed-up" and info["device"] == "cuda-fake" and info["tag"] == "sb"
        assert rb.extract(np.full((4, 4, 3), 9, np.uint8)).features[0] == pytest.approx(9)
    finally:
        rb.close()
    assert not rb.is_alive()


def test_tc_rmt_12_standby_closed_without_activation_exits():
    """TC-RMT-12: closing an unused standby child (settings changed / app quit) ends the process cleanly."""
    rb = RemoteBackend(ECHO, name="echo", prepare="helpers.fake_remote:prepare_echo", standby=True)
    deadline = time.monotonic() + 30
    while not rb.is_standby_ready() and time.monotonic() < deadline:
        time.sleep(0.1)
    pid = rb.pid
    rb.close()
    assert not rb.is_alive() and not pid_alive(pid)


def test_tc_rmt_13_activate_before_warmup_finished():
    """TC-RMT-13: activating while the standby warm-up is still running just waits for it."""
    rb = RemoteBackend(ECHO, name="echo", prepare="helpers.fake_remote:prepare_echo", standby=True)
    try:
        rb.activate({})
        assert rb.wait_ready(30)["prepared"] == "warmed-up"
    finally:
        rb.close()
