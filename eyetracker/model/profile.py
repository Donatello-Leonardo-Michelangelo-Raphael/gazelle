"""Trained per-user gaze profiles: one file per camera + backend.

"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from eyetracker import __version__
from eyetracker.geometry import ScreenRect
from eyetracker.model.onscreen import OnScreenClassifier
from eyetracker.model.regressor import GazeRegressor

log = logging.getLogger(__name__)


@dataclass
class GazeProfile:
    backend: str
    camera_name: str
    screen: ScreenRect
    feature_names: list[str]
    regressor: GazeRegressor                  # or GeometricGazeModel (same interface); see model_kind
    classifier: OnScreenClassifier | None
    ear_threshold: float
    off_direction_centroids: dict[str, np.ndarray] = field(default_factory=dict)
    validation_error_px: float | None = None
    validation_error_deg: float | None = None
    created_at: str = ""
    app_version: str = __version__
    posture_ref: dict[str, float] = field(default_factory=dict)   # head/face medians during calibration
    corrector: object | None = None                                # GazeCorrector initialised by the click step
    click_error_px: float | None = None                            # click step, before correction
    click_error_corrected_px: float | None = None                  # click step, leave-one-out after correction
    noise_px: tuple[float, float] | None = None                    # per-axis fixation noise SD (smoothing model)
    model_kind: str = "ridge"                                      # "geometric+res" | "geometric" | "ridge"
    model_scores: dict[str, float] = field(default_factory=dict)   # validation ° of each model kind (diagnostic)
    preprocess: str = ""                                           # backend image preprocessing it was fitted with
    validation_dots: int = 0                                       # how many validation dots were scored
    cv_error_deg: float | None = None                              # grid dots, each predicted without itself
    precision_deg: float | None = None                             # RMS sample-to-sample on validation (unsmoothed)
    data_loss_pct: float | None = None                             # validation frames without a usable face
    posture_error_deg: float | None = None                         # posture check, model that never saw it
    posture_errors: dict[str, float] = field(default_factory=dict) # … per block ("posture_back"/"posture_in")
    posture_trained: bool = False                                  # posture-check dots were added to the training
    posture_blocks: list = field(default_factory=list)             # which posture blocks were (e.g. ["posture_back"])
    light_hard_pct: float | None = None                            # % of calibration with the hard-light warning on
    background_ref: object | None = None   # camera_motion.BackgroundRef: the room behind you at calibration / re-anchor
    exposure_ref: float | None = None                              # smart-exposure level while calibrating
    gesture_thresholds: dict | None = None   # eye mouse: control.gestures.GestureThresholds.to_dict() from the wink step
    gesture_report: dict | None = None       # … and fit_thresholds' report (per-gesture separation, ok flags, tips)

    def matches(self, backend: str, camera_name: str, screen: ScreenRect, preprocess: str | None = None) -> bool:
        """Same engine, camera and screen size (and, if given, the same image preprocessing)."""
        return (self.backend == backend
                and self.camera_name.lower() == camera_name.lower()
                and (self.screen.width, self.screen.height) == (screen.width, screen.height)
                and (preprocess is None or getattr(self, "preprocess", "") == preprocess))


def slugify(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", ascii_name.lower()).strip("-") or "camera"


def _base(base: Path | None) -> Path:
    from eyetracker.config import app_data_dir
    return Path(base) if base else app_data_dir() / "profiles"


def profile_path(camera_name: str, backend: str, base: Path | None = None) -> Path:
    return _base(base) / f"{slugify(camera_name)}__{backend}.joblib"


def clicks_path(camera_name: str, backend: str, base: Path | None = None) -> Path:
    return _base(base) / f"{slugify(camera_name)}__{backend}_clicks.npz"


def calibration_data_path(camera_name: str, backend: str, base: Path | None = None) -> Path:
    return _base(base) / f"{slugify(camera_name)}__{backend}_calibration.npz"


def save_profile(profile: GazeProfile, base: Path | None = None) -> Path:
    path = profile_path(profile.camera_name, profile.backend, base)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump(profile, tmp)
    tmp.replace(path)
    return path


def load_profile(camera_name: str, backend: str, base: Path | None = None) -> GazeProfile | None:
    """None if missing, unreadable, or from an incompatible app version."""
    path = profile_path(camera_name, backend, base)
    if not path.exists():
        return None
    try:
        prof = joblib.load(path)
    except Exception as exc:
        log.warning("Profile %s is unreadable (%s); recalibration needed", path, exc)
        return None
    if not isinstance(prof, GazeProfile):
        return None
    if str(prof.app_version).split(".")[0] != __version__.split(".")[0]:
        log.info("Profile %s is from app %s; recalibration needed", path, prof.app_version)
        return None
    # fields added after a profile was saved: older pickles simply lack them -> defaults
    for name, value in (("noise_px", None), ("model_kind", "ridge"), ("model_scores", {}),
                        ("preprocess", ""), ("validation_dots", 0), ("cv_error_deg", None),
                        ("precision_deg", None), ("data_loss_pct", None), ("posture_error_deg", None),
                        ("posture_errors", {}), ("posture_trained", False), ("exposure_ref", None),
                        ("posture_blocks", []), ("light_hard_pct", None), ("background_ref", None),
                        ("gesture_thresholds", None), ("gesture_report", None)):
        if name not in vars(prof):
            setattr(prof, name, value.copy() if isinstance(value, (list, dict)) else value)
    return prof
