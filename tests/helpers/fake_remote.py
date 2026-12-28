"""Tiny backends that RemoteBackend can host in a child process during tests (no GPU needed)."""
from __future__ import annotations

import os

import numpy as np

from eyetracker.backends.base import BackendUnavailableError, FeatureResult


class EchoBackend:
    """Returns facts about the frame it received, so tests can check the shared-memory transport."""

    name = "echo"
    feature_names = ["mean", "rows", "cols", "pid"]

    def __init__(self, tag: str = "", prepared: dict | None = None, device: str = "cpu"):
        self.device_info = {"device": device, "tag": tag, "prepared": (prepared or {}).get("token")}

    def extract(self, frame: np.ndarray) -> FeatureResult:
        if frame.size and int(frame.flat[0]) == 255:
            raise ValueError("bad frame")          # → ("error", …) back to the parent
        feats = np.array([frame.mean(), frame.shape[0], frame.shape[1], os.getpid()], float)
        return FeatureResult(features=feats, face_found=True, eye_openness=0.3,
                             head_pose=(1.0, 2.0, 3.0), landmarks=np.full((478, 3), 0.5))

    def close(self) -> None:
        pass


class SlowInitBackend(EchoBackend):
    """Takes a while to start, like L2CS importing torch and loading weights onto the GPU."""

    def __init__(self, seconds: float = 6.0):
        import time
        time.sleep(seconds)
        super().__init__("slow")


class FailingInitBackend:
    name = "failing"
    feature_names: list[str] = []

    def __init__(self):
        raise BackendUnavailableError("CUDA is not available (simulated)")


def prepare_echo(models_dir=None) -> dict:
    """Stand-in for l2cs_backend.prepare_standby: the slow CPU-side warm-up of a standby child."""
    import time
    time.sleep(0.3)
    return {"token": "warmed-up"}
