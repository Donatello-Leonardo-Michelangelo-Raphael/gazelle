"""Gaze heatmap: 2-D histogram → Gaussian blur → colormap → alpha-blend over a screenshot."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def compute_heatmap(points: np.ndarray, width: int, height: int, sigma_px: float = 40.0,
                    bin_px: int = 4) -> np.ndarray:
    """Density map of shape (height // bin_px, width // bin_px), normalised to max 1 (all 0 if empty)."""
    hb, wb = height // bin_px, width // bin_px
    pts = np.asarray(points, float).reshape(-1, 2)
    ok = np.all(np.isfinite(pts), axis=1)
    pts = pts[ok]
    pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] < width) & (pts[:, 1] >= 0) & (pts[:, 1] < height)]
    if len(pts) == 0:
        return np.zeros((hb, wb), float)
    hist, _, _ = np.histogram2d(pts[:, 1], pts[:, 0], bins=[hb, wb], range=[[0, hb * bin_px], [0, wb * bin_px]])
    blurred = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), sigmaX=sigma_px / bin_px,
                               borderType=cv2.BORDER_CONSTANT).astype(float)
    m = blurred.max()
    return blurred / m if m > 0 else blurred


def render_heatmap(points: np.ndarray, background: np.ndarray, out_path: Path,
                   sigma_px: float = 40.0) -> Path:
    """Blend a JET heatmap over `background` (BGR, screen-sized) and write a PNG."""
    h, w = background.shape[:2]
    hm = compute_heatmap(points, w, h, sigma_px=sigma_px)
    hm_full = cv2.resize(hm.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap(np.clip(hm_full * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = np.where(hm_full > 0.02, 0.15 + 0.5 * np.sqrt(hm_full), 0.0)[..., None]
    out = (background.astype(float) * (1 - alpha) + color.astype(float) * alpha)
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)
    return out_path


def screenshot_primary(width: int, height: int) -> np.ndarray:
    """Screenshot of the primary monitor (BGR), resized to the given logical size."""
    try:
        import mss
        with mss.mss() as sct:
            mon = sct.monitors[1]
            img = np.array(sct.grab(mon))[:, :, :3]
        return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    except Exception:  # pragma: no cover - fall back to a neutral background
        return np.full((height, width, 3), 40, np.uint8)
