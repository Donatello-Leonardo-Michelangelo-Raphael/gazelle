"""L2CS-like features from exact 3D gaze rays (eye from the face box → screen point), for tests of the
geometric model and the quick re-anchor. Mirrors eyetracker/model/geometric.py's camera conventions."""
from __future__ import annotations

import math

import numpy as np

from eyetracker.geometry import ScreenRect
from eyetracker.model.geometric import focal_over_width

NAMES = ["gaze_pitch", "gaze_yaw", "face_cx", "face_cy", "face_size", "head_yaw", "head_pitch", "head_roll", "ear"]
SCREEN = ScreenRect(0, 0, 1536, 864)
SCREEN_MM = 345.0
TRUE = dict(a_y=-1.25, b_y=-3.0, a_p=-1.1, b_p=4.0, o_x=5.0, o_y=10.0, theta=4.0, S=195.0)


def screen_point(u, v, p=TRUE, mm=SCREEN_MM):
    mmpx = mm / SCREEN.width
    th = math.radians(p["theta"])
    C0 = np.array([mm / 2 + p["o_x"], p["o_y"], 0.0])
    return C0 + mmpx * u * np.array([-1.0, 0, 0]) + mmpx * v * np.array([0, math.cos(th), math.sin(th)])


def features(targets, face, p=TRUE, ear=0.25):
    """One feature row per (target, (cx, cy, size)) pair: an eye at the face box looking at the target."""
    fw = focal_over_width()
    rows = []
    for (u, v), (cx, cy, size) in zip(targets, face):
        Z = fw * p["S"] / size
        E = np.array([(cx - 0.5) * Z / fw, (cy - 0.5) * (720 / 1280) * Z / fw - 0.10 * p["S"], Z])
        d = screen_point(u, v, p) - E
        d /= np.linalg.norm(d)
        pitch_c, yaw_c = math.degrees(math.asin(d[1])), math.degrees(math.atan2(d[0], -d[2]))
        yaw = (yaw_c - p["b_y"]) / p["a_y"]
        pitch = (pitch_c - p["b_p"]) / p["a_p"]
        rows.append([pitch / 45, yaw / 45, cx, cy, size, 0.0, 0.0, 0.0, ear])
    return np.array(rows)
