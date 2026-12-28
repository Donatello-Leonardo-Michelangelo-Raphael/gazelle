"""Backend protocol, the FeatureResult value object, GPU detection and backend selection."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class EyeSignals:
    """Per-eye openness signals for gestures (winks, double blinks), for the PERSON's own left / right eye.

    Not part of any feature vector. ear_*: eye aspect ratio (open ≈ 0.25-0.3, closed < 0.1);
    blink_* / squint_*: MediaPipe's eyeBlink / eyeSquint blendshapes, 0..1.
    """
    ear_l: float
    ear_r: float
    blink_l: float
    blink_r: float
    squint_l: float = 0.0
    squint_r: float = 0.0


@dataclass
class FeatureResult:
    features: np.ndarray | None
    face_found: bool
    eye_openness: float
    head_pose: tuple[float, float, float] | None = None   # yaw, pitch, roll (degrees)
    landmarks: np.ndarray | None = None                   # for the debug view
    eyes: EyeSignals | None = None                        # per-eye signals (gestures); None if unknown

    @classmethod
    def no_face(cls) -> "FeatureResult":
        return cls(features=None, face_found=False, eye_openness=0.0)


@runtime_checkable
class GazeBackend(Protocol):
    name: str
    feature_names: list[str]

    def extract(self, frame: np.ndarray) -> FeatureResult: ...

    def close(self) -> None: ...


class BackendUnavailableError(RuntimeError):
    """The backend can't run here (missing package, model file, GPU problem…)."""


# --------------------------------------------------------------------------- environment probes
def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def torch_installed() -> bool:
    """True if PyTorch + torchvision are importable (checked WITHOUT importing torch)."""
    return _has("torch") and _has("torchvision")


@dataclass(frozen=True)
class GpuInfo:
    name: str
    memory_mb: int
    driver: str

    @property
    def short_name(self) -> str:
        return self.name.replace("NVIDIA ", "").replace("GeForce ", "")


def _run_nvidia_smi(args: list[str]) -> str | None:
    """Run nvidia-smi without a console flash; None if it's missing or fails."""
    try:
        out = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=5,
                             creationflags=0x08000000 if sys.platform == "win32" else 0)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def parse_gpu_query(text: str | None) -> GpuInfo | None:
    """Parse `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits`."""
    if not text:
        return None
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0]:
            try:
                return GpuInfo(parts[0], int(float(parts[1])), parts[2])
            except ValueError:
                continue
    return None


_GPU_CACHE: dict[str, GpuInfo | None] = {}


def gpu_info(refresh: bool = False) -> GpuInfo | None:
    """First NVIDIA GPU, via nvidia-smi (no torch import, so no GPU memory is touched)."""
    if refresh or "gpu" not in _GPU_CACHE:
        _GPU_CACHE["gpu"] = parse_gpu_query(_run_nvidia_smi(
            ["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"]))
    return _GPU_CACHE["gpu"]


def gpu_memory_used_mb() -> int | None:
    """Total memory in use on GPU 0 (all processes), in MiB."""
    out = _run_nvidia_smi(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    try:
        return int(float(out.strip().splitlines()[0])) if out else None
    except (ValueError, IndexError):
        return None


def available_backends() -> dict[str, bool]:
    l2cs = torch_installed()
    return {"mediapipe": _has("mediapipe"), "l2cs": l2cs, "unigaze": l2cs and _has("safetensors"),
            "nvidia": l2cs and gpu_info() is not None}


# Deep engines run in a child process (backends/remote.py), normally on the NVIDIA GPU.
DEEP_BACKENDS = ("l2cs", "unigaze")
_ENGINE_CLASS = {"l2cs": "eyetracker.backends.l2cs_backend:L2CSBackend",
                 "unigaze": "eyetracker.backends.unigaze_backend:UniGazeBackend"}
_ENGINE_PREPARE = {"l2cs": "eyetracker.backends.l2cs_backend:prepare_standby",
                   "unigaze": "eyetracker.backends.unigaze_backend:prepare_standby"}
ENGINE_TITLES = {"l2cs": "L2CS-Net", "unigaze": "UniGaze"}


# --------------------------------------------------------------------------- selection
@dataclass(frozen=True)
class BackendChoice:
    backend: str               # "mediapipe" | "l2cs" | "unigaze"   (also the profile key)
    device: str | None         # "cuda" | "cpu" for the deep engines, None for mediapipe
    notice: str | None = None  # shown to the user when we had to fall back


def resolve_backend(setting: str, device: str, gpu: GpuInfo | None, has_torch: bool) -> BackendChoice:
    """Turn the user's engine/device settings into what will actually run.

    auto      → L2CS on CUDA if an NVIDIA GPU and PyTorch are present, else MediaPipe (silently)
    l2cs / unigaze → that deep engine on the requested device; falls back to MediaPipe with a notice
    mediapipe → MediaPipe
    """
    if setting == "mediapipe":
        return BackendChoice("mediapipe", None)
    if setting == "auto":
        if gpu is not None and has_torch and device != "cpu":
            return BackendChoice("l2cs", "cuda")
        return BackendChoice("mediapipe", None)
    # an explicit deep engine
    engine = setting if setting in DEEP_BACKENDS else "l2cs"
    title = ENGINE_TITLES[engine]
    if not has_torch:
        return BackendChoice("mediapipe", None,
                             f"{title} needs PyTorch (pip install -e .[deep]). Using MediaPipe (CPU) instead.")
    if device == "cpu":
        return BackendChoice(engine, "cpu")
    if gpu is None:
        return BackendChoice("mediapipe", None, "No NVIDIA GPU found. Using MediaPipe (CPU) instead.")
    return BackendChoice(engine, "cuda")


def create_standby_engine(models_dir: Path | None = None, engine: str = "l2cs"):
    """A CPU-only, pre-warmed deep-engine child (torch + MediaPipe loaded, no GPU memory). activate() it later."""
    from eyetracker.backends.l2cs_backend import FEATURE_NAMES
    from eyetracker.backends.remote import RemoteBackend
    return RemoteBackend(_ENGINE_CLASS[engine],
                         {"models_dir": str(models_dir) if models_dir else None}, name=engine,
                         feature_names=FEATURE_NAMES, prepare=_ENGINE_PREPARE[engine], standby=True)


def create_backend(name: str, models_dir: Path | None = None, device: str = "cuda", **kwargs) -> GazeBackend:
    if name == "mediapipe":
        from eyetracker.backends.mediapipe_backend import MediaPipeBackend
        return MediaPipeBackend(models_dir=models_dir, **kwargs)
    if name in DEEP_BACKENDS:
        if not torch_installed():
            raise BackendUnavailableError(
                f"{ENGINE_TITLES[name]} needs PyTorch. Install it with:\n"
                "    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126\n"
                "or switch the engine to MediaPipe in Settings.")
        from eyetracker.backends.l2cs_backend import FEATURE_NAMES
        from eyetracker.backends.remote import RemoteBackend
        return RemoteBackend(_ENGINE_CLASS[name],
                             {"models_dir": str(models_dir) if models_dir else None, "device": device},
                             name=name, feature_names=FEATURE_NAMES)
    raise ValueError(f"Unknown backend {name!r}; expected 'mediapipe', 'l2cs' or 'unigaze'")


def backend_preprocess(name: str) -> str:
    """Tag of the image preprocessing a backend applies before its network ("" = none). Stored in
    profiles: features from a different preprocessing don't fit the calibration (app asks to recalibrate)."""
    if name == "l2cs":
        from eyetracker.backends.l2cs_backend import PREPROCESS     # numpy-only import, no torch
        return PREPROCESS
    if name == "unigaze":
        from eyetracker.backends.unigaze_backend import PREPROCESS  # numpy-only import, no torch
        return PREPROCESS
    return ""
