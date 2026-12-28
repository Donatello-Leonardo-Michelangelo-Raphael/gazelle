"""Synthetic mirror scenes for the mirror measurement tests (calibration/mirror.py).

A webcam at the origin (camera mm: x = image right, y = down, z = towards the user), the screen below it
with a known pose, and a hand mirror ~25 cm in front of the lens tilted so the webcam sees the screen.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from eyetracker.calibration import mirror as M
from eyetracker.model.screen_pose import nominal_rotation

FRAME = (1280, 720)
SCREEN_PX = (1536, 864)
SCREEN_MM = 344.0
MM_PER_PX = SCREEN_MM / SCREEN_PX[0]
# Mirror tilts (distance mm, tilt about x °, turn about y °): up/down, left/right and diagonals.
TILTS = [(230, 0, 0), (250, 8, 0), (220, -7, 2), (240, 1, 9), (260, -2, -9), (245, 9, -8)]


def rot(axis: str, deg: float) -> np.ndarray:
    v = np.zeros(3)
    v["xyz".index(axis)] = math.radians(deg)
    return cv2.Rodrigues(v)[0]


def true_pose(tilt=14.0, turn=3.0, roll=-1.5, offset=(20.0, 15.0, 4.0)):
    R = rot("y", turn) @ rot("z", roll) @ nominal_rotation(tilt)
    t = np.array([SCREEN_MM / 2 + offset[0], offset[1], offset[2]])
    return R, t


def mirror_plane(dist: float, tilt_x: float, turn_y: float) -> tuple[np.ndarray, float]:
    n = np.array([0.0, -0.19, 0.98])
    n = rot("x", tilt_x) @ rot("y", turn_y) @ n
    n /= np.linalg.norm(n)
    return n, float(n @ np.array([0.0, 0.0, dist]))


def synthetic_views(R, t, f, k1=0.0, tilts=TILTS, noise=0.3, seed=1, markers=None):
    """Detections (id → corners) per mirror tilt, as detect_markers would return them."""
    rng = np.random.default_rng(seed)
    markers = markers or M.board_layout(*SCREEN_PX)
    views = []
    for dist, tx, ty in tilts:
        n, d = mirror_plane(dist, tx, ty)
        v = {}
        for m in markers:
            X = np.column_stack([m.corners() * MM_PER_PX, np.zeros(4)])
            Pm = M.reflect(X @ R.T + t, n, d)
            if np.any(Pm[:, 2] <= 0):
                continue
            uv = M.project(Pm, f, k1, FRAME)
            if np.all((uv > 5) & (uv < np.array(FRAME) - 5)):
                v[m.id] = uv + rng.normal(0, noise, uv.shape)
        views.append(v)
    return views


def board_image(markers=None) -> np.ndarray:
    markers = markers or M.board_layout(*SCREEN_PX)
    board = np.full((SCREEN_PX[1], SCREEN_PX[0]), 255, np.uint8)
    for m in markers:
        cells = M.marker_cells(m.id)
        c = m.size / 6
        for r in range(6):
            for k in range(6):
                if cells[r, k]:
                    board[int(round(m.y + r * c)):int(round(m.y + (r + 1) * c)),
                          int(round(m.x + k * c)):int(round(m.x + (k + 1) * c))] = 0
    return board


def render_view(R, t, f, dist, tilt_x, turn_y, board=None) -> np.ndarray:
    """Grey camera image of the screen seen in the mirror (no lens distortion)."""
    board = board_image() if board is None else board
    n, d = mirror_plane(dist, tilt_x, turn_y)
    src = np.array([[0, 0], [SCREEN_PX[0], 0], [SCREEN_PX[0], SCREEN_PX[1]], [0, SCREEN_PX[1]]], float)
    X = np.column_stack([src * MM_PER_PX, np.zeros(4)])
    uv = M.project(M.reflect(X @ R.T + t, n, d), f, 0.0, FRAME)
    H = cv2.getPerspectiveTransform((src - 0.5).astype(np.float32), uv.astype(np.float32))
    img = cv2.warpPerspective(board, H, FRAME, flags=cv2.INTER_AREA, borderValue=90)
    return cv2.GaussianBlur(img, (3, 3), 0.8)
