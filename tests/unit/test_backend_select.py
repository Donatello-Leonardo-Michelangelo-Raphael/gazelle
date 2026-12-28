"""TC-SEL-*: which engine runs (Auto / NVIDIA / CPU), fallbacks, and GPU detection.

"""
import pytest

pytest.importorskip("eyetracker.backends.base", reason="backends not implemented yet")
from eyetracker.backends import base  # noqa: E402
from eyetracker.backends.base import BackendChoice, GpuInfo, parse_gpu_query, resolve_backend  # noqa: E402

RTX = GpuInfo("NVIDIA GeForce RTX 4060 Laptop GPU", 4096, "592.27")


@pytest.mark.parametrize("setting,device,gpu,torch_ok,expected", [
    # Auto: NVIDIA when possible, otherwise MediaPipe silently
    ("auto", "auto", RTX, True, ("l2cs", "cuda", False)),
    ("auto", "cuda", RTX, True, ("l2cs", "cuda", False)),
    ("auto", "auto", None, True, ("mediapipe", None, False)),
    ("auto", "auto", RTX, False, ("mediapipe", None, False)),
    ("auto", "cpu", RTX, True, ("mediapipe", None, False)),
    # explicit NVIDIA engine
    ("l2cs", "auto", RTX, True, ("l2cs", "cuda", False)),
    ("l2cs", "cuda", RTX, True, ("l2cs", "cuda", False)),
    ("l2cs", "cpu", None, True, ("l2cs", "cpu", False)),
    ("l2cs", "auto", None, True, ("mediapipe", None, True)),
    ("l2cs", "cuda", None, True, ("mediapipe", None, True)),
    ("l2cs", "cuda", RTX, False, ("mediapipe", None, True)),
    # explicit UniGaze engine (same device / fallback rules as L2CS)
    ("unigaze", "auto", RTX, True, ("unigaze", "cuda", False)),
    ("unigaze", "cuda", RTX, True, ("unigaze", "cuda", False)),
    ("unigaze", "cpu", None, True, ("unigaze", "cpu", False)),
    ("unigaze", "cuda", None, True, ("mediapipe", None, True)),
    ("unigaze", "cuda", RTX, False, ("mediapipe", None, True)),
    # explicit CPU engine
    ("mediapipe", "cuda", RTX, True, ("mediapipe", None, False)),
])
def test_tc_sel_01_resolution_table(setting, device, gpu, torch_ok, expected):
    """TC-SEL-01: every engine/device/GPU/torch combination resolves as documented (notice only on fallback)."""
    c = resolve_backend(setting, device, gpu, torch_ok)
    assert (c.backend, c.device, c.notice is not None) == expected


def test_tc_sel_02_notices_explain_the_fallback():
    """TC-SEL-02: fallback notices say why and what's used instead."""
    no_gpu = resolve_backend("l2cs", "auto", None, True).notice
    no_torch = resolve_backend("l2cs", "auto", RTX, False).notice
    assert "No NVIDIA GPU" in no_gpu and "MediaPipe" in no_gpu
    assert "PyTorch" in no_torch and "MediaPipe" in no_torch


@pytest.mark.parametrize("text,expected", [
    ("NVIDIA GeForce RTX 4060 Laptop GPU, 4096, 592.27\n", RTX),
    ("NVIDIA A100, 40960.0, 550.1\nNVIDIA A100, 40960, 550.1\n", GpuInfo("NVIDIA A100", 40960, "550.1")),
    ("", None), (None, None), ("garbage", None), ("Name, notanumber, 1.0", None),
])
def test_tc_sel_03_parse_nvidia_smi(text, expected):
    """TC-SEL-03: nvidia-smi output parsing (first GPU; missing/malformed → None)."""
    assert parse_gpu_query(text) == expected


def test_tc_sel_04_gpu_info_parsing_and_cache(monkeypatch):
    """TC-SEL-04: gpu_info uses nvidia-smi, caches the answer, and handles a missing GPU."""
    calls = []
    monkeypatch.setattr(base, "_run_nvidia_smi", lambda args: calls.append(args) or "NVIDIA GeForce RTX 4060 Laptop GPU, 4096, 592.27")
    assert base.gpu_info(refresh=True) == RTX
    assert base.gpu_info() == RTX and len(calls) == 1          # cached
    monkeypatch.setattr(base, "_run_nvidia_smi", lambda args: None)
    assert base.gpu_info(refresh=True) is None
    assert RTX.short_name == "RTX 4060 Laptop GPU"
    base._GPU_CACHE.clear()                                    # don't leak the fake into other tests


def test_tc_sel_05_main_process_never_imports_torch():
    """TC-SEL-05: importing the app's engine-selection code doesn't pull torch into the main process."""
    import subprocess
    import sys
    code = ("import sys; import eyetracker.app, eyetracker.backends.base as b; b.available_backends(); "
            "b.create_backend; print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         env={**__import__('os').environ, "QT_QPA_PLATFORM": "offscreen"})
    assert out.stdout.strip().splitlines()[-1] == "False", out.stderr[-500:]


def test_tc_sel_06_backend_choice_is_value_object():
    """TC-SEL-06: BackendChoice compares by value (used to detect changes)."""
    assert BackendChoice("l2cs", "cuda") == BackendChoice("l2cs", "cuda", None)
