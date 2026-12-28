"""UniGaze deep gaze backend (ViT-B/16 on a normalised face), normally on the NVIDIA GPU.

Runs INSIDE the child process created by backends/remote.py (create_backend("unigaze")), like L2CS.

Pipeline per frame: MediaPipe (CPU) → landmarks, eye openness, head pose, iris features
                    → data normalisation (face_normalize.py: virtual camera 600 mm straight at the face,
                      224×224) → UniGaze ViT-B/16 (fp16 on CUDA)  (optional
                      flip averaging, FLIP_TTA, off by default: face + mirror as one batch of 2)
                    → (pitch, yaw) in the virtual camera → rotated back to the real camera
Features: the same 21 columns as L2CS (FEATURE_NAMES), so the gaze models, posture checks and tools work
unchanged; only gaze_pitch / gaze_yaw come from UniGaze (degrees / 45, the L2CS scale and signs).

Why: in development it held up better than L2CS when the user moved, sat differently or had glasses
reflections.
Licence: UniGaze weights are for non-commercial use only.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from eyetracker.backends.base import BackendUnavailableError, FeatureResult
from eyetracker.backends.l2cs_backend import FEATURE_NAMES, FORCE_NO_CUDA_ENV, IRIS_FEATURES, _download, face_crop_box

log = logging.getLogger(__name__)

WEIGHTS_FILE = "unigaze_b16_joint.safetensors"
WEIGHTS_URL = f"https://huggingface.co/UniGaze/UniGaze-models/resolve/main/{WEIGHTS_FILE}"
WEIGHTS_MIN_BYTES = 300_000_000
# Flip test-time averaging: the normalised face and its horizontal mirror go through the network as one
# batch of 2; the mirror's yaw is negated and the two (pitch, yaw) are averaged in the virtual camera.
# OFF by default: it lowers fixation noise a little, but did not help with reflections on glasses.
FLIP_TTA = False
PREPROCESS_NOFLIP = "norm600+iris"          # profiles calibrated before flip averaging
PREPROCESS_FLIP = "norm600+flip+iris"


def preprocess_tag(flip_tta: bool = FLIP_TTA) -> str:
    return PREPROCESS_FLIP if flip_tta else PREPROCESS_NOFLIP


# Profiles record PREPROCESS; a change asks for a recalibration.
PREPROCESS = preprocess_tag(FLIP_TTA)
MAX_HEAD_DEG = 80.0       # normalised head pose beyond this: no reliable gaze (UniGaze's own cut-off)


def ensure_weights(models_dir: Path) -> Path:
    """The UniGaze-B16 weights: an existing file, else download from Hugging Face (~346 MB, once)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    found = sorted(models_dir.rglob(WEIGHTS_FILE))
    if found and found[0].stat().st_size >= WEIGHTS_MIN_BYTES:
        return found[0]
    dest = models_dir / WEIGHTS_FILE
    log.info("Downloading UniGaze weights (~346 MB) from Hugging Face…")
    if _download(WEIGHTS_URL, dest, min_bytes=WEIGHTS_MIN_BYTES):
        return dest
    raise BackendUnavailableError(
        f"UniGaze weights could not be downloaded. Get\n  {WEIGHTS_URL}\nand save it as\n  {dest}")


def prepare_standby(models_dir: str | None = None) -> dict:
    """STANDBY child: the slow CPU-side work (import torch, start MediaPipe, weights on disk), no CUDA."""
    import torch  # noqa: F401 - the slow import is the point
    import safetensors.torch  # noqa: F401
    from eyetracker.backends import unigaze_model  # noqa: F401
    from eyetracker.backends.mediapipe_backend import MediaPipeBackend
    from eyetracker.config import app_data_dir
    mdir = Path(models_dir) if models_dir else app_data_dir() / "models"
    ensure_weights(mdir)
    return {"eyes": MediaPipeBackend(models_dir=mdir)}


def mp_points_px(landmarks: np.ndarray, width: int, height: int,
                 origin: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """The 6 normalisation landmarks in full-frame pixels (landmarks normalised to the given picture)."""
    from eyetracker.backends.face_normalize import MP6
    pts = np.asarray(landmarks, float)[list(MP6), :2] * (width, height)
    return pts + np.asarray(origin, float)


class UniGazeBackend:
    name = "unigaze"
    feature_names = FEATURE_NAMES
    accepts_origin = True          # extract(crop, origin=, frame_wh=) for offline tools (benchmark)

    def __init__(self, models_dir: str | Path | None = None, device: str = "cuda",
                 prepared: dict | None = None, focal_px: float | None = None, flip_tta: bool = FLIP_TTA):
        self.flip_tta = bool(flip_tta)
        self.preprocess = preprocess_tag(self.flip_tta)
        try:
            import torch
            from eyetracker.backends.unigaze_model import IMAGENET_MEAN, IMAGENET_STD, load_unigaze
        except ImportError as exc:
            raise BackendUnavailableError("UniGaze needs PyTorch: pip install -e .[deep]") from exc
        from eyetracker.backends.mediapipe_backend import MediaPipeBackend
        from eyetracker.config import app_data_dir

        self._torch = torch
        if device in ("cuda", "auto"):
            if os.environ.get(FORCE_NO_CUDA_ENV) or not torch.cuda.is_available():
                raise BackendUnavailableError("CUDA is not available (NVIDIA driver/GPU not usable)")
            dev = torch.device("cuda")
        else:
            dev = torch.device("cpu")
        self._device = dev
        models_dir = Path(models_dir) if models_dir else app_data_dir() / "models"
        weights = ensure_weights(models_dir)
        try:
            self._model = load_unigaze(str(weights), dev)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise BackendUnavailableError("The GPU ran out of memory loading UniGaze") from exc
            raise
        self._dtype = next(self._model.parameters()).dtype
        self._mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
        self._eyes = (prepared or {}).get("eyes") or MediaPipeBackend(models_dir=models_dir)
        self._focal = focal_px
        self._K_cache: dict[tuple[int, int], np.ndarray] = {}
        self.device_info = {
            "device": dev.type,
            "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "model": "UniGaze-B16" + (" (flip TTA)" if self.flip_tta else ""),
        }
        self._warmup()

    def _warmup(self) -> None:
        torch = self._torch
        with torch.inference_mode():
            self._model(torch.zeros(2 if self.flip_tta else 1, 3, 224, 224, device=self._device, dtype=self._dtype))

    def _K(self, width: int, height: int) -> np.ndarray:
        from eyetracker.backends.face_normalize import camera_matrix
        key = (width, height)
        if key not in self._K_cache:
            self._K_cache[key] = camera_matrix(width, height, self._focal)
        return self._K_cache[key]

    def predict_normalised(self, face_bgr: np.ndarray) -> tuple[float, float]:
        """(pitch, yaw) in RADIANS in the virtual camera for a 224×224 normalised face (BGR).
        With flip_tta the face and its horizontal mirror run as one batch of 2: a mirrored face looks the
        other way, so the mirror's yaw is negated and the two predictions are averaged."""
        import cv2
        torch = self._torch
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        flip = getattr(self, "flip_tta", FLIP_TTA)
        batch = np.stack([rgb, cv2.flip(rgb, 1)]) if flip else rgb[None]
        with torch.inference_mode():
            x = torch.from_numpy(batch).to(self._device).permute(0, 3, 1, 2).float() / 255.0
            x = ((x - self._mean) / self._std).to(self._dtype)
            out = self._model(x).float().cpu().numpy().astype(float)
        if flip:
            return float((out[0, 0] + out[1, 0]) / 2), float((out[0, 1] - out[1, 1]) / 2)
        return float(out[0, 0]), float(out[0, 1])

    def gaze_angles(self, image: np.ndarray, points_px: np.ndarray, frame_wh: tuple[int, int],
                    origin: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float] | None:
        """(pitch, yaw) in DEGREES in the real camera, or None for an implausible head pose.
        image: the whole frame (origin (0, 0)) or a crop of it whose top-left corner sits at origin."""
        import cv2
        from eyetracker.backends.face_normalize import denormalize, normalize
        K = self._K(*frame_wh)
        try:
            face, R, _ = normalize(image, points_px, K, origin)
        except (cv2.error, np.linalg.LinAlgError, FloatingPointError):
            return None
        if not np.all(np.isfinite(R)):
            return None
        p_n, y_n = self.predict_normalised(face)
        if abs(p_n) > np.radians(MAX_HEAD_DEG) or abs(y_n) > np.radians(MAX_HEAD_DEG):
            return None
        p, y = denormalize(p_n, y_n, R)
        return float(np.degrees(p)), float(np.degrees(y))

    def _iris(self, eyes: FeatureResult) -> list[float]:
        names = list(getattr(self._eyes, "feature_names", ()) or ())
        if eyes.features is None or len(names) != len(eyes.features):
            return [0.0] * len(IRIS_FEATURES)
        return [float(eyes.features[names.index(n)]) if n in names else 0.0 for n in IRIS_FEATURES]

    def extract(self, frame: np.ndarray, origin: tuple[float, float] = (0.0, 0.0),
                frame_wh: tuple[int, int] | None = None) -> FeatureResult:
        """frame: the camera frame. Offline tools may pass a crop of it with its top-left corner (origin)
        and the full frame size (frame_wh); position features are then still relative to the crop (the
        benchmark maps them back), but the normalisation uses true full-frame geometry."""
        eyes = self._eyes.extract(frame)
        if not eyes.face_found or eyes.landmarks is None:
            return FeatureResult.no_face()
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = face_crop_box(eyes.landmarks, w, h)
        if x2 - x1 < 16 or y2 - y1 < 16:
            return FeatureResult.no_face()
        try:
            angles = self.gaze_angles(frame, mp_points_px(eyes.landmarks, w, h, origin), frame_wh or (w, h), origin)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise BackendUnavailableError("The GPU ran out of memory") from exc
            raise
        if angles is None:
            return FeatureResult.no_face()
        pitch, yaw = angles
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
