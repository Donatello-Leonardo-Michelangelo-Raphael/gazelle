"""L2CS-Net deep gaze backend, normally on the NVIDIA GPU.

Runs INSIDE the child process created by backends/remote.py (create_backend("l2cs")), so torch
and its CUDA context live and die with that process.

Pipeline per frame: MediaPipe (CPU) → face box, eye openness, head pose
                    → square face crop 448×448 → Gaussian blur (PRE_BLUR_SIGMA) → L2CS ResNet-50
                    → gaze yaw/pitch (degrees)
Features (9): [gaze_pitch, gaze_yaw, face_cx, face_cy, face_size, head_yaw, head_pitch, head_roll, ear]
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from eyetracker.backends.base import BackendUnavailableError, FeatureResult

log = logging.getLogger(__name__)

WEIGHTS_FILE = "L2CSNet_gaze360.pkl"                         # official checkpoint (pickle)
SAFE_WEIGHTS_FILE = "l2cs_gaze360_resnet50.safetensors"      # same weights, safetensors (no code execution)
SAFE_WEIGHTS_URL = f"https://huggingface.co/py-feat/l2cs/resolve/main/{SAFE_WEIGHTS_FILE}"
GDRIVE_FOLDER = "https://drive.google.com/drive/folders/17p6ORr-JQJcw-eYtG2WGNiuS_qVKwdWd"
# MediaPipe's eye-in-head signal (iris position between the eye corners + the 8 eyeLook* blendshapes), taken
# from the MediaPipe pass this backend already runs. Fused with L2CS it lowers the calibration and posture
# error. Appended, so the first 9 columns keep their positions.
IRIS_FEATURES = ("a_iris_h", "a_iris_v", "b_iris_h", "b_iris_v",
                 "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeLookDownLeft",
                 "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight", "eyeLookDownRight")
FEATURE_NAMES = ["gaze_pitch", "gaze_yaw", "face_cx", "face_cy", "face_size",
                 "head_yaw", "head_pitch", "head_roll", "ear", *IRIS_FEATURES]
FORCE_NO_CUDA_ENV = "EYETRACKER_FORCE_NO_CUDA"     # tests: pretend CUDA is unavailable
# Gaussian blur of the 448×448 face crop before the network. L2CS was trained on Gaze360's small, soft
# faces; our 720p face (~300 px, upscaled, with sensor noise) is sharper and noisier than anything it saw.
# Sweeping σ from 0.7 to 8 in development: noise was lowest at 3-4 and larger blurs got worse, so 3 keeps
# a margin. Bilateral and non-local-means were no better. Costs ~1 ms.
# Profiles record PREPROCESS; a change asks for a recalibration.
PRE_BLUR_SIGMA = 3.0
PREPROCESS = (f"blur{PRE_BLUR_SIGMA:g}" if PRE_BLUR_SIGMA else "") + "+iris"     # "+iris": the 12 columns above


def face_crop_box(landmarks: np.ndarray, width: int, height: int, scale: float = 1.0) -> tuple[int, int, int, int]:
    """Square crop (x1, y1, x2, y2) in pixels around normalised image landmarks, clipped to the frame."""
    xs = landmarks[:, 0] * width
    ys = landmarks[:, 1] * height
    cx, cy = (xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) * scale
    half = max(side / 2.0, 8.0)
    x1, y1 = int(max(cx - half, 0)), int(max(cy - half, 0))
    x2, y2 = int(min(cx + half, width)), int(min(cy + half, height))
    return x1, y1, x2, y2


def _download(url: str, dest: Path, min_bytes: int = 50_000_000) -> bool:
    import urllib.request
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as fh:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
        if tmp.stat().st_size < min_bytes:
            raise OSError(f"download too small ({tmp.stat().st_size} bytes)")
        tmp.replace(dest)
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("Download of %s failed: %s", url, exc)
        tmp.unlink(missing_ok=True)
        return False


def ensure_weights(models_dir: Path) -> Path:
    """Find or fetch the Gaze360 L2CS weights.

    Order: an existing safetensors/pickle file → safetensors from Hugging Face (py-feat re-host of the
    official checkpoint, unmodified) → the official Google Drive folder → manual instructions.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    for name in (SAFE_WEIGHTS_FILE, WEIGHTS_FILE):
        found = sorted(models_dir.rglob(name))
        if found:
            return found[0]
    safe = models_dir / SAFE_WEIGHTS_FILE
    log.info("Downloading L2CS-Net weights (~96 MB) from Hugging Face…")
    if _download(SAFE_WEIGHTS_URL, safe):
        return safe
    try:
        import gdown
        log.info("Trying the official Google Drive folder…")
        gdown.download_folder(GDRIVE_FOLDER, output=str(models_dir / "l2cs"), quiet=True, use_cookies=False)
        found = sorted(models_dir.rglob(WEIGHTS_FILE))
        if found:
            return found[0]
    except Exception as exc:  # noqa: BLE001
        log.warning("L2CS weight download from Google Drive failed: %s", exc)
    raise BackendUnavailableError(
        "L2CS-Net weights could not be downloaded. Get either\n"
        f"  {SAFE_WEIGHTS_URL}\n  (save as {safe})\nor 'L2CSNet_gaze360.pkl' from\n  {GDRIVE_FOLDER}\n"
        f"  (save as {models_dir / WEIGHTS_FILE})")


def prepare_standby(models_dir: str | None = None) -> dict:
    """Runs in a STANDBY child: do every slow CPU-side step now (import torch ~8 s, start MediaPipe ~2 s,
    make sure the weights are on disk) WITHOUT touching CUDA, so no GPU memory is used while waiting."""
    import torch  # noqa: F401 - the slow import is the point
    import safetensors.torch  # noqa: F401
    from eyetracker.backends import l2cs_model  # noqa: F401
    from eyetracker.backends.mediapipe_backend import MediaPipeBackend
    from eyetracker.config import app_data_dir
    mdir = Path(models_dir) if models_dir else app_data_dir() / "models"
    ensure_weights(mdir)
    return {"eyes": MediaPipeBackend(models_dir=mdir)}


class L2CSBackend:
    name = "l2cs"
    feature_names = FEATURE_NAMES

    def __init__(self, models_dir: str | Path | None = None, device: str = "cuda",
                 prepared: dict | None = None):
        try:
            import torch
            from eyetracker.backends.l2cs_model import IMAGENET_MEAN, IMAGENET_STD, load_l2cs
        except ImportError as exc:
            raise BackendUnavailableError("L2CS-Net needs PyTorch: pip install -e .[deep]") from exc
        from eyetracker.backends.mediapipe_backend import MediaPipeBackend
        from eyetracker.config import app_data_dir

        self._torch = torch
        if device in ("cuda", "auto"):
            if os.environ.get(FORCE_NO_CUDA_ENV) or not torch.cuda.is_available():
                raise BackendUnavailableError("CUDA is not available (NVIDIA driver/GPU not usable)")
            dev = torch.device("cuda")      # (cudnn.benchmark is off: it cost 2.7 s at start-up for ~1 ms/frame)
        else:
            dev = torch.device("cpu")
        self._device = dev
        models_dir = Path(models_dir) if models_dir else app_data_dir() / "models"
        weights = ensure_weights(models_dir)
        try:
            self._model = load_l2cs(str(weights), dev)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise BackendUnavailableError("The GPU ran out of memory loading L2CS-Net") from exc
            raise
        self._mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
        self._eyes = (prepared or {}).get("eyes") or MediaPipeBackend(models_dir=models_dir)
        self.device_info = {
            "device": dev.type,
            "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
        self._warmup()

    def _warmup(self) -> None:
        """First CUDA call compiles kernels (~1 s); do it now rather than on the first frame."""
        torch = self._torch
        with torch.inference_mode():
            self._model(torch.zeros(1, 3, 448, 448, device=self._device))

    def _gaze_angles(self, crop_bgr: np.ndarray) -> tuple[float, float]:
        import cv2
        torch = self._torch
        img = cv2.resize(crop_bgr, (448, 448), interpolation=cv2.INTER_LINEAR)
        if PRE_BLUR_SIGMA:
            img = cv2.GaussianBlur(img, (0, 0), PRE_BLUR_SIGMA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        from eyetracker.backends.l2cs_model import bins_to_degrees
        with torch.inference_mode():
            x = torch.from_numpy(rgb).to(self._device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            x = (x - self._mean) / self._std
            yaw_logits, pitch_logits = self._model(x)
            yaw = float(bins_to_degrees(yaw_logits)[0])
            pitch = float(bins_to_degrees(pitch_logits)[0])
        return pitch, yaw

    def _iris(self, eyes: FeatureResult) -> list[float]:
        names = list(getattr(self._eyes, "feature_names", ()) or ())
        if eyes.features is None or len(names) != len(eyes.features):
            return [0.0] * len(IRIS_FEATURES)
        return [float(eyes.features[names.index(n)]) if n in names else 0.0 for n in IRIS_FEATURES]

    def extract(self, frame: np.ndarray) -> FeatureResult:
        eyes = self._eyes.extract(frame)
        if not eyes.face_found or eyes.landmarks is None:
            return FeatureResult.no_face()
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = face_crop_box(eyes.landmarks, w, h)
        if x2 - x1 < 16 or y2 - y1 < 16:
            return FeatureResult.no_face()
        try:
            pitch, yaw = self._gaze_angles(frame[y1:y2, x1:x2])
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise BackendUnavailableError("The GPU ran out of memory") from exc
            raise
        yaw_h, pitch_h, roll_h = eyes.head_pose or (0.0, 0.0, 0.0)
        feats = np.array([pitch / 45.0, yaw / 45.0, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w,
                          yaw_h / 45.0, pitch_h / 45.0, roll_h / 45.0, eyes.eye_openness,
                          *self._iris(eyes)], dtype=np.float64)
        return FeatureResult(features=feats, face_found=True, eye_openness=eyes.eye_openness,
                             head_pose=eyes.head_pose, landmarks=eyes.landmarks,
                             eyes=getattr(eyes, "eyes", None))    # per-eye signals (gestures), not features

    def close(self) -> None:
        self._eyes.close()
        self._model = None
        if self._device.type == "cuda":
            self._torch.cuda.empty_cache()
