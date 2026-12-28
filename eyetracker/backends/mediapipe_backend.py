"""MediaPipe FaceLandmarker backend + the pure geometry it relies on.

The pure functions (iris_position, eye_aspect_ratio, head pose, build_feature_vector)
need only NumPy so they can be unit-tested without a camera or MediaPipe.
"""
from __future__ import annotations

import logging
import math
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eyetracker.backends.base import BackendUnavailableError, EyeSignals, FeatureResult

log = logging.getLogger(__name__)

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_FILE = "face_landmarker.task"


@dataclass(frozen=True)
class EyeIndices:
    outer: int
    inner: int
    top: int
    bottom: int
    iris: int
    ear: tuple[int, int, int, int, int, int]


# "LEFT" = the eye on the image's left (the person's right eye in a non-mirrored image)
LEFT_EYE = EyeIndices(outer=33, inner=133, top=159, bottom=145, iris=468, ear=(33, 160, 158, 133, 153, 144))
RIGHT_EYE = EyeIndices(outer=263, inner=362, top=386, bottom=374, iris=473, ear=(362, 385, 387, 263, 373, 380))

BLENDSHAPE_NAMES = [
    "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeLookDownLeft",
    "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight", "eyeLookDownRight",
]
FEATURE_NAMES = [
    "a_iris_h", "a_iris_v", "b_iris_h", "b_iris_v",
    *BLENDSHAPE_NAMES,
    "head_yaw", "head_pitch", "head_roll",
    "face_cx", "face_cy", "face_scale",
    "ear",
]


# --------------------------------------------------------------------------- pure geometry
def iris_position(left_corner, right_corner, top, bottom, iris) -> tuple[float, float]:
    """Iris position normalised in the eye's own frame: h, v ∈ [-1, 1] (roll & scale invariant)."""
    lc, rc = np.asarray(left_corner, float)[:2], np.asarray(right_corner, float)[:2]
    tp, bt = np.asarray(top, float)[:2], np.asarray(bottom, float)[:2]
    ir = np.asarray(iris, float)[:2]
    axis = rc - lc
    width = float(np.linalg.norm(axis))
    if width < 1e-12:
        return 0.0, 0.0
    u = axis / width
    n = np.array([-u[1], u[0]])            # u rotated +90°: points "down" in image coordinates
    h = float(np.dot(ir - (lc + rc) / 2.0, u) / (width / 2.0))
    half_h = abs(float(np.dot(bt - tp, n))) / 2.0
    v = float(np.dot(ir - (tp + bt) / 2.0, n) / half_h) if half_h > 1e-12 else 0.0
    return h, v


def eye_aspect_ratio(pts: np.ndarray) -> float:
    """EAR = (|p2−p6| + |p3−p5|) / (2·|p1−p4|)   (Soukupová & Čech, 2016)."""
    p = np.asarray(pts, float)[:, :2]
    horiz = float(np.linalg.norm(p[0] - p[3]))
    if horiz < 1e-12:
        return 0.0
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * horiz))


def euler_to_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """R = Ry(yaw) · Rx(pitch) · Rz(roll), angles in degrees."""
    a, b, c = (math.radians(v) for v in (yaw, pitch, roll))
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return ry @ rx @ rz


def head_pose_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    """Inverse of euler_to_matrix; accepts 3×3 or 4×4 (rotation part used). Degrees."""
    r = np.asarray(m, float)[:3, :3]
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r[1, 2]))))
    yaw = math.degrees(math.atan2(r[0, 2], r[2, 2]))
    roll = math.degrees(math.atan2(r[1, 0], r[1, 1]))
    return yaw + 0.0, pitch + 0.0, roll + 0.0


def build_feature_vector(landmarks: np.ndarray, blendshapes: dict[str, float],
                         matrix: np.ndarray) -> np.ndarray:
    """(478, 3) aspect-correct landmarks (+ blendshapes + head matrix) → 19 features."""
    lm = np.asarray(landmarks, float)
    # eye "a" is on the image left: outer corner (33) is its left corner;
    # eye "b" is on the image right: inner corner (362) is its left corner.
    a_h, a_v = iris_position(lm[LEFT_EYE.outer], lm[LEFT_EYE.inner], lm[LEFT_EYE.top],
                             lm[LEFT_EYE.bottom], lm[LEFT_EYE.iris])
    b_h, b_v = iris_position(lm[RIGHT_EYE.inner], lm[RIGHT_EYE.outer], lm[RIGHT_EYE.top],
                             lm[RIGHT_EYE.bottom], lm[RIGHT_EYE.iris])
    bs = [float(blendshapes.get(n, 0.0)) for n in BLENDSHAPE_NAMES]
    yaw, pitch, roll = head_pose_from_matrix(matrix)
    cx, cy = float(lm[:, 0].mean()), float(lm[:, 1].mean())
    scale = float(np.linalg.norm(lm[LEFT_EYE.outer, :2] - lm[RIGHT_EYE.outer, :2]))
    ear = (eye_aspect_ratio(lm[list(LEFT_EYE.ear)]) + eye_aspect_ratio(lm[list(RIGHT_EYE.ear)])) / 2.0
    return np.array([a_h, a_v, b_h, b_v, *bs, yaw / 45.0, pitch / 45.0, roll / 45.0,
                     cx, cy, scale, ear], dtype=np.float64)


def eye_signals(landmarks: np.ndarray, blendshapes: dict[str, float]) -> EyeSignals:
    """Per-eye openness in the PERSON's own left/right convention (camera image not mirrored).

    Landmarks: the code's LEFT_EYE (33, 133, …) is the IMAGE-left eye = the person's RIGHT eye, so
    ear_r comes from LEFT_EYE and ear_l from RIGHT_EYE.
    Blendshapes: MediaPipe's eyeBlinkLeft / eyeSquintLeft already name the person's OWN left eye (ARKit
    convention), so they map straight through. The open eye's blendshape rises a little during a wink too
    (cross-talk); the EARs separate more cleanly.
    """
    lm = np.asarray(landmarks, float)
    bs = blendshapes or {}
    return EyeSignals(
        ear_l=eye_aspect_ratio(lm[list(RIGHT_EYE.ear)]),
        ear_r=eye_aspect_ratio(lm[list(LEFT_EYE.ear)]),
        blink_l=float(bs.get("eyeBlinkLeft", 0.0)),
        blink_r=float(bs.get("eyeBlinkRight", 0.0)),
        squint_l=float(bs.get("eyeSquintLeft", 0.0)),
        squint_r=float(bs.get("eyeSquintRight", 0.0)),
    )


# --------------------------------------------------------------------------- model download
def ensure_model(models_dir: Path | None = None) -> Path:
    from eyetracker.config import app_data_dir
    models_dir = Path(models_dir) if models_dir else app_data_dir() / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / MODEL_FILE
    if path.exists() and path.stat().st_size > 100_000:
        return path
    log.info("Downloading MediaPipe face model to %s", path)
    tmp = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as resp, open(tmp, "wb") as fh:
            fh.write(resp.read())
        tmp.replace(path)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise BackendUnavailableError(
            f"Could not download the MediaPipe face model ({exc}).\n"
            f"Download it manually from\n  {MODEL_URL}\nand save it as\n  {path}") from exc
    return path


# --------------------------------------------------------------------------- backend
class MediaPipeBackend:
    name = "mediapipe"
    feature_names = FEATURE_NAMES

    def __init__(self, models_dir: Path | None = None, model_path: Path | None = None):
        os.environ.setdefault("GLOG_minloglevel", "2")      # silence MediaPipe's C++ log spam
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:  # pragma: no cover
            raise BackendUnavailableError("mediapipe is not installed (pip install mediapipe)") from exc
        self._mp = mp
        path = Path(model_path) if model_path else ensure_model(models_dir)
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = 0

    def extract(self, frame: np.ndarray) -> FeatureResult:
        import cv2
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), self._last_ts + 1)   # must strictly increase
        self._last_ts = ts
        res = self._landmarker.detect_for_video(image, ts)
        if not res.face_landmarks:
            return FeatureResult.no_face()
        # aspect-correct coordinates: x and y both in units of the frame width
        lm = np.array([[p.x, p.y * h / w, p.z] for p in res.face_landmarks[0]], dtype=np.float64)
        if lm.shape[0] < 478:
            return FeatureResult.no_face()
        bs = {c.category_name: c.score for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
        matrix = (np.asarray(res.facial_transformation_matrixes[0])
                  if res.facial_transformation_matrixes else np.eye(4))
        feats = build_feature_vector(lm, bs, matrix)
        pose = head_pose_from_matrix(matrix)
        image_lm = lm.copy()
        image_lm[:, 1] = image_lm[:, 1] * w / h      # back to normalised image coords for drawing
        return FeatureResult(features=feats, face_found=True, eye_openness=float(feats[-1]),
                             head_pose=pose, landmarks=image_lm, eyes=eye_signals(lm, bs))

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:  # pragma: no cover
            pass
