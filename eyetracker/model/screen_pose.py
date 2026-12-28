"""Where the webcam sits relative to the screen, as measured with a hand mirror (calibration/mirror.py).

Frames follow model/geometric.py: camera mm, x = image right (= the user's left), y = image down, z = out
of the lens towards the user. The screen is described by its top-left picture corner `t` and the unit
vectors of its own axes: R[:, 0] = u (towards the user's right along the picture), R[:, 1] = v (down the
picture), R[:, 2] = u × v. A webcam parallel to the screen and centred above it has
u = (−1, 0, 0), v = (0, 1, 0), t ≈ (W/2, small, 0).

The measurement is stored per camera as JSON next to the gaze profiles (it describes the hardware, so it
survives recalibration). The gaze model pins its camera-placement parameters to it (geometric.py).
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

VERSION = 1
# A measurement is trusted for the gaze model only if it was this good (camera_pose describes itself).
GOOD_RMS_PX = 2.0
GOOD_STD_MM = 5.0
GOOD_STD_DEG = 1.5


def nominal_rotation(tilt_deg: float = 0.0) -> np.ndarray:
    """Screen axes for a webcam that is level and square to the screen, tipped down by `tilt_deg`
    relative to it (the same tilt as the gaze model's theta)."""
    th = math.radians(tilt_deg)
    u = np.array([-1.0, 0.0, 0.0])
    v = np.array([0.0, math.cos(th), math.sin(th)])
    return np.column_stack([u, v, np.cross(u, v)])


def orthonormal(R: np.ndarray) -> np.ndarray:
    """Nearest rotation matrix (SVD)."""
    U, _, Vt = np.linalg.svd(np.asarray(R, float))
    M = U @ Vt
    if np.linalg.det(M) < 0:
        U[:, -1] *= -1
        M = U @ Vt
    return M


@dataclass
class ScreenPose:
    R: np.ndarray                      # 3×3, columns u, v, n of the screen in camera mm
    t: np.ndarray                      # top-left picture corner, camera mm
    f_px: float                        # measured focal length (pixels at `frame`)
    frame: tuple[int, int]             # camera resolution the measurement was made at
    screen_width_mm: float             # physical picture width used for the board
    screen_px: tuple[int, int]         # logical screen size the board was drawn at
    k1: float = 0.0                    # radial lens distortion (measured, not used by the gaze model)
    rms_px: float = float("nan")       # reprojection error of the fit
    n_views: int = 0                   # mirror positions used
    std_t_mm: float = float("nan")     # 1-sigma uncertainty of the corner position (largest axis)
    std_rot_deg: float = float("nan")  # 1-sigma uncertainty of the orientation (largest axis)
    when: str = ""
    version: int = VERSION
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.R = orthonormal(np.asarray(self.R, float).reshape(3, 3))
        self.t = np.asarray(self.t, float).reshape(3)
        self.frame = (int(self.frame[0]), int(self.frame[1]))
        self.screen_px = (int(self.screen_px[0]), int(self.screen_px[1]))

    # ---------------------------------------------------------------- use
    @property
    def good(self) -> bool:
        return (math.isfinite(self.rms_px) and self.rms_px <= GOOD_RMS_PX
                and (not math.isfinite(self.std_t_mm) or self.std_t_mm <= GOOD_STD_MM)
                and (not math.isfinite(self.std_rot_deg) or self.std_rot_deg <= GOOD_STD_DEG))

    def matches(self, frame: tuple[int, int] | None, screen_width_mm: float | None) -> bool:
        """Usable for a model at this camera resolution / screen width (another resolution changes the
        focal length in pixels; another screen width means another monitor or setting)."""
        if frame is not None and tuple(int(v) for v in frame) != self.frame:
            return False
        if screen_width_mm is not None and abs(float(screen_width_mm) - self.screen_width_mm) > 2.0:
            return False
        return True

    def focal_over_width(self) -> float:
        return self.f_px / self.frame[0]

    def diag_fov_deg(self) -> float:
        w, h = self.frame
        return math.degrees(2 * math.atan(math.hypot(w, h) / 2 / self.f_px))

    # ---------------------------------------------------------------- human-readable
    def describe(self) -> dict[str, float]:
        """Lens position in the screen's frame and the webcam's angles relative to the screen.
        offset_mm: + = right of the picture centre (as you look at it); above_mm: above the top edge;
        front_mm: in front of the screen plane (towards you); tip_deg: + = pointing further down than the
        screen faces; turn_deg: + = pointing towards your right; roll_deg: + = its left end (as you see
        it) is lower."""
        q = -self.R.T @ self.t                       # lens in screen coordinates (u, v, n) mm
        a = self.R.T @ np.array([0.0, 0.0, 1.0])     # optical axis in screen coordinates
        bx = self.R.T @ np.array([1.0, 0.0, 0.0])    # image-right axis (= your left) in screen coordinates
        return {
            "offset_mm": float(q[0] - self.screen_width_mm / 2.0),
            "above_mm": float(-q[1]),
            "front_mm": float(-q[2]),
            "tip_deg": math.degrees(math.atan2(a[1], -a[2])),
            "turn_deg": math.degrees(math.atan2(a[0], -a[2])),
            # your left = bx; nominal bx = (−1, 0, 0). Its v-component > 0 = your-left end lower.
            "roll_deg": math.degrees(math.atan2(bx[1], -bx[0])),
            "fov_deg": self.diag_fov_deg(),
        }

    def summary_lines(self) -> list[str]:
        d = self.describe()

        def side(v, pos, neg, unit="cm", scale=0.1, fmt="{:.1f}"):
            return f"{fmt.format(abs(v) * scale)} {unit} {pos if v >= 0 else neg}"

        lines = [
            f"Lens: {side(d['offset_mm'], 'right of', 'left of')} the screen centre, "
            f"{side(d['above_mm'], 'above', 'below')} the top edge of the picture, "
            f"{side(d['front_mm'], 'in front of', 'behind')} the screen.",
            f"Aim: tipped {side(d['tip_deg'], 'down', 'up', '°', 1.0, '{:.0f}').replace(' °', '°')} compared with the "
            f"screen, turned {side(d['turn_deg'], 'to your right', 'to your left', '°', 1.0, '{:.0f}').replace(' °', '°')}, "
            f"rotated {abs(d['roll_deg']):.1f}°.",
            f"Lens angle {d['fov_deg']:.0f}° (diagonal). Fit error {self.rms_px:.2f} px from {self.n_views} mirror "
            f"positions.",
        ]
        return lines

    # ---------------------------------------------------------------- storage
    def to_dict(self) -> dict:
        return {"version": self.version, "R": self.R.round(8).tolist(), "t": self.t.round(4).tolist(),
                "f_px": self.f_px, "k1": self.k1, "frame": list(self.frame),
                "screen_width_mm": self.screen_width_mm, "screen_px": list(self.screen_px),
                "rms_px": self.rms_px, "n_views": self.n_views, "std_t_mm": self.std_t_mm,
                "std_rot_deg": self.std_rot_deg, "when": self.when, "extra": self.extra}

    @classmethod
    def from_dict(cls, d: dict) -> "ScreenPose":
        return cls(R=np.array(d["R"], float), t=np.array(d["t"], float), f_px=float(d["f_px"]),
                   frame=tuple(d["frame"]), screen_width_mm=float(d["screen_width_mm"]),
                   screen_px=tuple(d["screen_px"]), k1=float(d.get("k1", 0.0)),
                   rms_px=float(d.get("rms_px", float("nan"))), n_views=int(d.get("n_views", 0)),
                   std_t_mm=float(d.get("std_t_mm", float("nan"))),
                   std_rot_deg=float(d.get("std_rot_deg", float("nan"))), when=str(d.get("when", "")),
                   version=int(d.get("version", VERSION)), extra=dict(d.get("extra", {})))


def pose_path(camera_name: str, base: Path | None = None) -> Path:
    from eyetracker.model.profile import _base, slugify
    return _base(base) / f"{slugify(camera_name)}__screen_pose.json"


def save_pose(camera_name: str, pose: ScreenPose, base: Path | None = None) -> Path:
    path = pose_path(camera_name, base)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(pose.to_dict(), indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def load_pose(camera_name: str, base: Path | None = None) -> ScreenPose | None:
    path = pose_path(camera_name, base)
    if not path.exists():
        return None
    try:
        return ScreenPose.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except Exception as exc:  # noqa: BLE001 - a damaged file just means "not measured"
        log.warning("Ignoring unreadable camera-position file %s: %s", path, exc)
        return None


def delete_pose(camera_name: str, base: Path | None = None) -> bool:
    path = pose_path(camera_name, base)
    if path.exists():
        path.unlink()
        return True
    return False
