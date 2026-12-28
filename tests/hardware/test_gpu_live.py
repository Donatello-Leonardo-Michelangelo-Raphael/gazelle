"""TC-GPU-*: the NVIDIA engine on the real GPU.  Opt-in:  pytest -m "camera and gpu" -v -s

Needs: an NVIDIA GPU, CUDA PyTorch (pip install torch torchvision --index-url .../cu126),
the L2CS weights (auto-downloaded on first use), and you facing the webcam.
"""
import os
import time

import numpy as np
import pytest

pytest.importorskip("eyetracker.backends.remote", reason="remote backend not implemented yet")
from eyetracker.backends.base import (  # noqa: E402
    BackendUnavailableError, available_backends, create_backend, gpu_info, gpu_memory_used_mb,
)
from eyetracker.camera import CameraStream, list_cameras  # noqa: E402

pytestmark = [pytest.mark.camera, pytest.mark.gpu]


@pytest.fixture(scope="module", autouse=True)
def need_nvidia():
    if not available_backends()["nvidia"]:
        pytest.skip("needs an NVIDIA GPU + CUDA PyTorch")


@pytest.fixture(scope="module")
def models_dir():
    """Reuse the real model folder so the weights download only once."""
    return os.path.join(os.environ.get("APPDATA", ""), "EyeTracker", "models")


@pytest.fixture(scope="module")
def frames():
    cams = list_cameras()
    if not cams:
        pytest.fail("No camera detected")
    out = []
    with CameraStream(cams[0].index) as s:
        for _ in range(10):
            s.read_latest(timeout=5.0)
        while len(out) < 60:
            got = s.read_latest(timeout=2.0)
            assert got is not None
            out.append(got[0])
    return out


def test_tc_gpu_01_l2cs_runs_on_cuda(frames, models_dir):
    """TC-GPU-01: the child reports CUDA on the NVIDIA GPU and returns finite 9-D features on ≥ 80% of frames."""
    be = create_backend("l2cs", models_dir=models_dir, device="cuda")
    try:
        info = be.wait_ready(180)
        print(f"\nengine: {info}")
        assert info["device"] == "cuda" and info["gpu"], "engine did not start on the NVIDIA GPU"
        results = [be.extract(f) for f in frames]
    finally:
        be.close()
    ok = [r for r in results if r.face_found]
    assert len(ok) >= 0.8 * len(results), "face not found reliably: face the camera"
    feats = np.vstack([r.features for r in ok])
    assert feats.shape[1] == 9 and np.all(np.isfinite(feats))
    pitch, yaw = feats[:, 0] * 45, feats[:, 1] * 45
    print(f"gaze pitch median {np.median(pitch):+.1f}°, yaw median {np.median(yaw):+.1f}°")
    assert np.all(np.abs(pitch) < 90) and np.all(np.abs(yaw) < 90)


def test_tc_gpu_02_latency(frames, models_dir):
    """TC-GPU-02: median per-frame time with a face (transport + MediaPipe + L2CS on GPU) < 40 ms."""
    be = create_backend("l2cs", models_dir=models_dir, device="cuda")
    try:
        be.wait_ready(180)
        for f in frames[:5]:
            be.extract(f)                       # warm-up
        times = []
        for f in frames:
            t = time.perf_counter()
            r = be.extract(f)
            if r.face_found:                    # frames without a face skip the network
                times.append((time.perf_counter() - t) * 1000)
    finally:
        be.close()
    if len(times) < 10:
        pytest.skip("needs your face in view (well lit) to time the full pipeline")
    print(f"\nper-frame ms: median {np.median(times):.1f}, p90 {np.percentile(times, 90):.1f}")
    assert np.median(times) < 40


def test_tc_gpu_06_network_speed_on_gpu(models_dir):
    """TC-GPU-06: the L2CS network alone on the GPU (448x448 crop): median < 30 ms (30 fps). No face needed."""
    from pathlib import Path

    import torch
    from eyetracker.backends.l2cs_backend import ensure_weights
    from eyetracker.backends.l2cs_model import load_l2cs
    dev = torch.device("cuda")
    model = load_l2cs(str(ensure_weights(Path(models_dir))), dev)
    x = torch.rand(1, 3, 448, 448, device=dev)
    times = []
    with torch.inference_mode():
        for i in range(40):
            torch.cuda.synchronize()
            t = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            if i >= 5:
                times.append((time.perf_counter() - t) * 1000)
    del model
    torch.cuda.empty_cache()
    print(f"\nL2CS forward on GPU: median {np.median(times):.1f} ms")
    assert np.median(times) < 30


def test_tc_gpu_03_gpu_memory_released_after_session(models_dir):
    """TC-GPU-03: GPU memory rises while the engine runs and returns to baseline after close()."""
    def settle_read():
        time.sleep(1.0)
        return gpu_memory_used_mb()

    baseline = settle_read()
    assert baseline is not None, "nvidia-smi memory query failed"
    be = create_backend("l2cs", models_dir=models_dir, device="cuda")
    be.wait_ready(180)
    be.extract(np.zeros((480, 640, 3), np.uint8))
    during = settle_read()
    pid = be.pid
    be.close()
    deadline, after = time.monotonic() + 5, None
    while time.monotonic() < deadline:
        after = settle_read()
        if after is not None and after <= baseline + 50:
            break
    print(f"\nGPU memory: baseline {baseline} MB -> during {during} MB -> after {after} MB (child pid {pid})")
    assert during > baseline + 100, "engine didn't seem to use the GPU"
    assert after <= baseline + 50, "GPU memory was not released after the session"


def test_tc_gpu_04_simulated_cuda_failure_is_reported(models_dir, monkeypatch):
    """TC-GPU-04: with CUDA forced off, start-up fails with a clear reason (the app then falls back)."""
    monkeypatch.setenv("EYETRACKER_FORCE_NO_CUDA", "1")
    be = create_backend("l2cs", models_dir=models_dir, device="cuda")
    with pytest.raises(BackendUnavailableError, match="CUDA is not available"):
        be.wait_ready(180)
    be.close()


def test_tc_gpu_05_gpu_detected_by_name():
    """TC-GPU-05: nvidia-smi detection works on this machine."""
    g = gpu_info(refresh=True)
    print(f"\n{g}")
    assert g is not None and g.memory_mb > 0
