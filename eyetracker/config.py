"""Settings dataclasses and their robust JSON persistence.

"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

BACKENDS = ("auto", "mediapipe", "l2cs", "unigaze")
DEVICES = ("auto", "cuda", "cpu")
SMOOTHING_KINDS = ("fixation", "one_euro", "kalman", "none")
GAZE_MODELS = ("geometric+res", "geometric", "ridge")      # mirrors model/geometric.py MODEL_KINDS (no import: config stays light)
CONFIG_VERSION = 2
CAMERA_RESOLUTIONS = ((640, 480), (1280, 720))
# v1 defaults (before the NVIDIA option / high-contrast pointer); upgraded once when found unchanged
_V1_OVERLAY_DEFAULTS = {"circle_radius": 14, "color": "#3FA9F5", "opacity": 0.8}
# eye-mouse settings: (lo, hi) accepted from config.json (clamped) and offered in the Settings dialog
EYE_MOUSE_RANGES = {
    "eye_mouse_dwell_s": (0.2, 3.0),
    "eye_mouse_radius_mult": (1.0, 8.0),
    "eye_mouse_unlatch_s": (0.3, 5.0),
    "eye_mouse_unlatch_mult": (1.0, 6.0),
    "double_blink_gap_s": (0.1, 1.0),
}
_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


@dataclass
class OverlaySettings:
    circle_radius: int = 18
    color: str = "#FF00FF"          # neon magenta, drawn with black + white outlines (visible on any background)
    opacity: float = 1.0
    show_edge_hint: bool = True


@dataclass
class ActivationSettings:
    min_reversals: int = 3
    min_px: int = 25
    window_ms: int = 700
    cooldown_ms: int = 1000


@dataclass
class Settings:
    camera_name: str | None = None
    camera_index: int | None = None
    camera_width: int = 1280                   # 1280×720 MJPG: ~2× the pixels on the eyes at 30 fps
    camera_height: int = 720
    camera_exposure: float | None = -6.0       # None = auto; else DirectShow log2 s. -6 → steady 30 fps at 720p
    camera_smart_exposure: bool = True         # adjust exposure to keep face + eyes well lit (eyetracker/exposure.py);
                                               # camera_exposure is then the starting point (the last value used)
    backend: str = "auto"                      # "auto" = NVIDIA GPU (L2CS-Net) when available, else MediaPipe
    device: str = "auto"                       # L2CS compute device: "auto" | "cuda" | "cpu"
    gaze_model: str = "geometric+res"          # profile model (model/geometric.py): geometric+res | geometric | ridge
    smoothing: str = "fixation"                # fixation-aware estimator; one_euro / kalman / none
    smoothing_strength: float = 0.5
    viewing_distance_cm: float = 60.0
    screen_width_cm: float | None = None
    logging_enabled: bool = False
    engine_standby: bool = True                # keep the NVIDIA engine pre-loaded (RAM only, no GPU memory)
    learn_from_clicks: bool = True             # live drift correction from everyday clicks (stored locally)
    record_sessions: bool = False              # opt-in: save calibration + accuracy-test recordings (face crops, local
                                               # only) for the offline benchmark / future training
    # eye-mouse mode (control/eye_mouse.py): Ctrl+Shift+A while tracking
    eye_mouse_dwell_s: float = 0.5             # gaze held this long near an object → the cursor latches onto it
    eye_mouse_radius_mult: float = 3.0         # vicinity R = this × the calibration's fixation noise (25-120 px)
    eye_mouse_unlatch_s: float = 1.0           # gaze far from the latched object this long → released
    eye_mouse_unlatch_mult: float = 2.0        # "far" = more than this × R outside the object's rectangle
    double_blink_gap_s: float = 0.3            # double click: the 2nd blink starts within this after the 1st
    first_run_complete: bool = False
    config_version: int = CONFIG_VERSION
    overlay: OverlaySettings = field(default_factory=OverlaySettings)
    activation: ActivationSettings = field(default_factory=ActivationSettings)


# --------------------------------------------------------------------------- paths
def app_data_dir() -> Path:
    """%APPDATA%\\EyeTracker, overridable with EYETRACKER_HOME (tests use this)."""
    override = os.environ.get("EYETRACKER_HOME")
    if override:
        p = Path(override)
    else:
        base = os.environ.get("APPDATA") or str(Path.home() / ".config")
        p = Path(base) / "EyeTracker"
    p.mkdir(parents=True, exist_ok=True)
    return p


def config_path() -> Path:
    return app_data_dir() / "config.json"


# --------------------------------------------------------------------------- validation helpers
def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _num(v: Any, default: float, lo: float | None = None, hi: float | None = None) -> float:
    if not _is_number(v):
        return default
    v = float(v)
    if lo is not None and hi is not None:
        v = _clamp(v, lo, hi)
    return v


def _int(v: Any, default: int, lo: int, hi: int) -> int:
    if not _is_number(v):
        return default
    return int(_clamp(round(v), lo, hi))


def _bool(v: Any, default: bool) -> bool:
    return v if isinstance(v, bool) else default


def _from_dict(data: dict[str, Any]) -> Settings:
    d = Settings()
    s = Settings()

    name = data.get("camera_name")
    s.camera_name = name if isinstance(name, str) and name.strip() else None
    idx = data.get("camera_index")
    s.camera_index = int(idx) if _is_number(idx) and idx >= 0 else None
    res = (data.get("camera_width"), data.get("camera_height"))
    s.camera_width, s.camera_height = res if res in CAMERA_RESOLUTIONS else (d.camera_width, d.camera_height)
    ex = data.get("camera_exposure")
    if "camera_exposure" not in data:
        s.camera_exposure = d.camera_exposure            # older configs get the new default
    else:
        s.camera_exposure = _clamp(float(ex), -13.0, 0.0) if _is_number(ex) else None   # null/junk = auto
    s.camera_smart_exposure = _bool(data.get("camera_smart_exposure"), d.camera_smart_exposure)
    s.backend = data.get("backend") if data.get("backend") in BACKENDS else d.backend
    s.device = data.get("device") if data.get("device") in DEVICES else d.device
    s.smoothing = data.get("smoothing") if data.get("smoothing") in SMOOTHING_KINDS else d.smoothing
    s.gaze_model = data.get("gaze_model") if data.get("gaze_model") in GAZE_MODELS else d.gaze_model
    s.smoothing_strength = _num(data.get("smoothing_strength"), d.smoothing_strength, 0.0, 1.0)
    s.viewing_distance_cm = _num(data.get("viewing_distance_cm"), d.viewing_distance_cm, 30.0, 150.0)
    sw = data.get("screen_width_cm")
    s.screen_width_cm = float(sw) if _is_number(sw) and sw > 0 else None
    s.logging_enabled = _bool(data.get("logging_enabled"), d.logging_enabled)
    s.engine_standby = _bool(data.get("engine_standby"), d.engine_standby)
    s.learn_from_clicks = _bool(data.get("learn_from_clicks"), d.learn_from_clicks)
    s.record_sessions = _bool(data.get("record_sessions"), d.record_sessions)
    s.first_run_complete = _bool(data.get("first_run_complete"), d.first_run_complete)
    s.eye_mouse_dwell_s = _num(data.get("eye_mouse_dwell_s"), d.eye_mouse_dwell_s, *EYE_MOUSE_RANGES["eye_mouse_dwell_s"])
    s.eye_mouse_radius_mult = _num(data.get("eye_mouse_radius_mult"), d.eye_mouse_radius_mult,
                                   *EYE_MOUSE_RANGES["eye_mouse_radius_mult"])
    s.eye_mouse_unlatch_s = _num(data.get("eye_mouse_unlatch_s"), d.eye_mouse_unlatch_s,
                                 *EYE_MOUSE_RANGES["eye_mouse_unlatch_s"])
    s.eye_mouse_unlatch_mult = _num(data.get("eye_mouse_unlatch_mult"), d.eye_mouse_unlatch_mult,
                                    *EYE_MOUSE_RANGES["eye_mouse_unlatch_mult"])
    s.double_blink_gap_s = _num(data.get("double_blink_gap_s"), d.double_blink_gap_s,
                                *EYE_MOUSE_RANGES["double_blink_gap_s"])

    ov = data.get("overlay") if isinstance(data.get("overlay"), dict) else {}
    do = OverlaySettings()
    color = ov.get("color")
    s.overlay = OverlaySettings(
        circle_radius=_int(ov.get("circle_radius"), do.circle_radius, 4, 80),
        color=color.upper() if isinstance(color, str) and _COLOR_RE.match(color) else do.color,
        opacity=_num(ov.get("opacity"), do.opacity, 0.1, 1.0),
        show_edge_hint=_bool(ov.get("show_edge_hint"), do.show_edge_hint),
    )

    ac = data.get("activation") if isinstance(data.get("activation"), dict) else {}
    da = ActivationSettings()
    s.activation = ActivationSettings(
        min_reversals=_int(ac.get("min_reversals"), da.min_reversals, 1, 20),
        min_px=_int(ac.get("min_px"), da.min_px, 1, 1000),
        window_ms=_int(ac.get("window_ms"), da.window_ms, 50, 10000),
        cooldown_ms=_int(ac.get("cooldown_ms"), da.cooldown_ms, 0, 60000),
    )

    version = data.get("config_version")
    if not (_is_number(version) and version >= CONFIG_VERSION):
        _upgrade_from_v1(data, ov, s)
    s.config_version = CONFIG_VERSION
    return s


def _upgrade_from_v1(data: dict[str, Any], ov: dict[str, Any], s: Settings) -> None:
    """One-time upgrade of configs written before v2.

    * engine: 'mediapipe' chosen when it was the only option → 'auto' (NVIDIA GPU when available)
    * pointer: untouched v1 defaults (small, light-blue, 80 % opacity) → the high-contrast v2 pointer
    """
    if "device" not in data and s.backend == "mediapipe":
        s.backend = "auto"
        log.info("Config upgraded: engine mediapipe -> auto (NVIDIA GPU when available)")
    new = OverlaySettings()
    for key, old_default in _V1_OVERLAY_DEFAULTS.items():
        if key not in ov or ov.get(key) == old_default or (key == "color" and str(ov.get(key)).upper() == old_default):
            setattr(s.overlay, key, getattr(new, key))


# --------------------------------------------------------------------------- public API
def load_settings(path: Path | None = None) -> Settings:
    """Load settings; never raises."""
    path = Path(path) if path else config_path()
    if not path.exists():
        return Settings()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("config root is not an object")
    except (OSError, ValueError) as exc:
        log.warning("Config %s unreadable (%s); using defaults", path, exc)
        try:
            path.replace(path.with_name(path.name + ".bak"))
        except OSError:
            pass
        return Settings()
    return _from_dict(data)


def save_settings(settings: Settings, path: Path | None = None) -> None:
    """Atomic write: tmp file + replace."""
    path = Path(path) if path else config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
    tmp.replace(path)


__all__ = [
    "ActivationSettings", "OverlaySettings", "Settings", "app_data_dir", "config_path",
    "load_settings", "save_settings", "BACKENDS", "DEVICES", "SMOOTHING_KINDS", "CONFIG_VERSION",
    "EYE_MOUSE_RANGES",
]
