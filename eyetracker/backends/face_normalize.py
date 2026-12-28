"""Gaze data normalisation (Zhang, Sugano & Bulling 2018; ETH-XGaze / UniGaze settings).

The face picture is re-rendered as if a virtual camera at a fixed distance (DISTANCE_MM) looked straight at
the face centre, with the head's left-right axis level. Distance, where the face sits in the frame and the
camera's viewing angle then no longer change what the network sees, which is what made L2CS's output drift
when leaning in or with a moved camera. The network's (pitch, yaw) in the virtual camera is rotated back to
the real camera with Rᵀ.

Head pose for the warp: solvePnP of 6 MediaPipe landmarks (eye corners, nostril wings) against the
ETH-XGaze generic 3D face model (mm); the face centre is the mean of the eye-corner centre and the nose
centre, as in UniGaze's code. Camera intrinsics: a pinhole with the principal point at the frame centre and
focal length from the camera's diagonal field of view (or a measured value, e.g. the mirror pose's f_px).

Conventions (ETH-XGaze): a (pitch, yaw) pair ↔ unit vector (cos p·sin y, sin p, cos p·cos y) in camera
coordinates x right, y down, z forward.
"""
from __future__ import annotations

import math

import numpy as np

FOCAL_NORM = 960.0        # virtual camera focal length (px)
DISTANCE_MM = 600.0       # virtual camera distance to the face centre
ROI = 224                 # output picture size (px)
DIAG_FOV_DEG = 55.0       # default lens (Logitech C270 spec) when no measured focal length is given

# ETH-XGaze face_model.txt rows 20, 23, 26, 29, 15, 19 (dlib 36, 39, 42, 45, 31, 35): right eye outer / inner,
# left eye inner / outer, nostril wings. mm, head coordinates.
FACE6 = np.array([
    (-46.5095, -38.3271, 36.4160),
    (-17.7607, -32.5852, 29.0762),
    (18.0439, -30.9568, 29.0630),
    (44.7376, -34.1079, 36.7324),
    (-10.6117, 12.9583, 21.6228),
    (11.2896, 13.8642, 21.8379),
], dtype=np.float64)
MP6 = (33, 133, 362, 263, 98, 327)          # the same points in MediaPipe's 478-landmark mesh


def default_focal(width: int, height: int, diag_fov_deg: float = DIAG_FOV_DEG) -> float:
    return (math.hypot(width, height) / 2.0) / math.tan(math.radians(diag_fov_deg) / 2.0)


def camera_matrix(width: int, height: int, focal: float | None = None) -> np.ndarray:
    f = focal or default_focal(width, height)
    return np.array([[f, 0.0, (width - 1) / 2.0], [0.0, f, (height - 1) / 2.0], [0.0, 0.0, 1.0]])


def head_pose(points_px: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(R_head 3×3, t_head 3) from the 6 image points (px, full frame)."""
    import cv2
    pts = np.asarray(points_px, np.float64).reshape(6, 1, 2)
    obj = FACE6.reshape(6, 1, 3)
    ok, rvec, tvec = cv2.solvePnP(obj, pts, K, None, flags=cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(obj, pts, K, None, rvec, tvec, True)
    return cv2.Rodrigues(rvec)[0], tvec.reshape(3)


def face_center(R_head: np.ndarray, t_head: np.ndarray) -> np.ndarray:
    P = R_head @ FACE6.T + t_head.reshape(3, 1)
    return (P[:, 0:4].mean(axis=1) + P[:, 4:6].mean(axis=1)) / 2.0


def normalising_rotation(center: np.ndarray, R_head: np.ndarray) -> np.ndarray:
    """Rows = the virtual camera's axes (right, down, forward) in real-camera coordinates."""
    fwd = center / np.linalg.norm(center)
    down = np.cross(fwd, R_head[:, 0])
    down /= np.linalg.norm(down)
    right = np.cross(down, fwd)
    right /= np.linalg.norm(right)
    return np.stack([right, down, fwd])


def warp_matrix(K: np.ndarray, R: np.ndarray, distance: float, origin: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Homography from the source picture to the ROI×ROI normalised picture. origin = where the source
    picture's (0, 0) sits in the full frame (a crop's top-left corner; (0, 0) for the whole frame)."""
    cam_n = np.array([[FOCAL_NORM, 0.0, ROI / 2.0], [0.0, FOCAL_NORM, ROI / 2.0], [0.0, 0.0, 1.0]])
    S = np.diag([1.0, 1.0, DISTANCE_MM / distance])
    shift = np.array([[1.0, 0.0, origin[0]], [0.0, 1.0, origin[1]], [0.0, 0.0, 1.0]])
    return cam_n @ S @ R @ np.linalg.inv(K) @ shift


def normalize(image: np.ndarray, points_px: np.ndarray, K: np.ndarray,
              origin: tuple[float, float] = (0.0, 0.0)) -> tuple[np.ndarray, np.ndarray, float]:
    """→ (normalised ROI×ROI BGR picture, R, face-centre distance in mm). points_px in full-frame px."""
    import cv2
    R_head, t_head = head_pose(points_px, K)
    c = face_center(R_head, t_head)
    d = float(np.linalg.norm(c))
    R = normalising_rotation(c, R_head)
    W = warp_matrix(K, R, d, origin)
    return cv2.warpPerspective(image, W, (ROI, ROI)), R, d


def pitchyaw_to_vector(pitch, yaw) -> np.ndarray:
    pitch, yaw = np.asarray(pitch, float), np.asarray(yaw, float)
    return np.stack([np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)], axis=-1)


def vector_to_pitchyaw(v) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.arcsin(np.clip(v[..., 1], -1.0, 1.0)), np.arctan2(v[..., 0], v[..., 2])


def denormalize(pitch: float, yaw: float, R: np.ndarray) -> tuple[float, float]:
    """(pitch, yaw) radians in the virtual camera → the real camera."""
    p, y = vector_to_pitchyaw(R.T @ pitchyaw_to_vector(pitch, yaw))
    return float(p), float(y)
