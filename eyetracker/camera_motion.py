"""Has the camera moved since calibrating? Compares the room behind you with a snapshot taken at the end
of calibration.

The webcam is clipped to the laptop lid, so moving the laptop, turning it or changing the lid angle moves
the camera relative to the room, and the background shifts in the picture. (Your own movements don't:
the person is masked out.) A calibration only holds for the head-to-camera relation it was made in, so
a moved camera usually means: get back into position, or re-anchor.

Method (v2): direct image alignment (masked Lucas-Kanade, translation only, 80×45 then 160×90,
started from a phase-correlation guess) of a small grey copy of the frame against the reference, after
normalising brightness / contrast, over the pixels that are background in both
(the person is masked out with a head-and-shoulders cut-out). Unlike corner matching (v1, ORB), this
works with soft structure such as a ceiling line or a door frame, which is all a plain wall offers; v1
found too few corners when the user sits close to the camera in front of a plain wall.
The aperture problem is handled explicitly: the background's structure tensor says which directions are
constrained; a shift is only trusted along those (one ceiling line → only the shift across it counts),
and a featureless background gives no verdict at all (no false alarms). Cost ≈ 14 ms (measured) every
MEASURE_EVERY frames.

Privacy: the stored snapshot is a 320×180 grey picture of the room with the person blanked out (black);
it never leaves this computer.

"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

SIG_W, SIG_H = 320, 180
last_cc = float("nan")         # diagnostics: alignment quality (normalised correlation) of the last estimate
MEASURE_EVERY = 15             # frames between checks (~0.5 s at 30 fps)
MOVE_FRAC = 0.025              # background shift ≥ 2.5 % of the picture width (≈ 1.5° of camera turn)
WINDOW, ON, OFF = 8, 6, 2      # moved when ≥ 6 of the last 8 verdicts say so; cleared at ≤ 2
EDGE_PX = 4                    # alignment ignores the 4 px next to the blanked-out person (its edge moves with you)
MIN_BACKGROUND = 0.06          # < 6 % of the picture left as background: no verdict
MIN_STRUCTURE = 1.0            # structure-tensor eigenvalue (mean squared gradient at 160×90, grey levels²)
                               # that counts as "this direction is constrained"
MIN_NCC = 0.5                  # alignment quality (normalised correlation after alignment) for a verdict


@dataclass
class BackgroundRef:
    """Snapshot of the scene behind the user: small grey image + mask (255 = background, 0 = person)."""
    image: np.ndarray          # (SIG_H, SIG_W) uint8
    mask: np.ndarray           # (SIG_H, SIG_W) uint8
    version: int = 2           # 1 = old ORB snapshots (histogram-equalised, wide cut-out): not comparable


@dataclass(frozen=True)
class Shift:
    dx: float                  # fraction of the picture width (+ = background moved right in the picture)
    dy: float                  # fraction of the picture width
    inliers: int               # v2: number of constrained directions (1 = only across a line, 2 = full)

    @property
    def frac(self) -> float:
        return math.hypot(self.dx, self.dy)


def person_mask(landmarks: np.ndarray | None, w: int = SIG_W, h: int = SIG_H) -> np.ndarray:
    """255 = background. A head-and-shoulders cut-out from the face landmarks (normalised x, y): the face box
    widened by 0.25 face width each side and 0.45 face height above (hair, ears, glasses), the neck below
    the chin, and the shoulders/body from 0.25 face heights below the chin down, 1.3 face widths each side.
    No landmarks: nothing masked."""
    mask = np.full((h, w), 255, np.uint8)
    if landmarks is None or len(landmarks) == 0:
        return mask
    lm = np.asarray(landmarks, float)
    x0, x1 = float(lm[:, 0].min()), float(lm[:, 0].max())
    y0, y1 = float(lm[:, 1].min()), float(lm[:, 1].max())
    fw, fh = x1 - x0, y1 - y0

    def box(xa, xb, ya, yb):
        mask[int(max(0.0, ya) * h):int(min(1.0, yb) * h) + 1, int(max(0.0, xa) * w):int(min(1.0, xb) * w) + 1] = 0

    box(x0 - 0.25 * fw, x1 + 0.25 * fw, y0 - 0.45 * fh, y1 + 0.05 * fh)       # head
    box(x0 + 0.1 * fw, x1 - 0.1 * fw, y1, y1 + 0.3 * fh)                      # neck
    box(x0 - 1.3 * fw, x1 + 1.3 * fw, y1 + 0.25 * fh, 1.0)                    # shoulders and body
    return mask


def snapshot(frame: np.ndarray, landmarks: np.ndarray | None) -> BackgroundRef:
    import cv2
    grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, (SIG_W, SIG_H), interpolation=cv2.INTER_AREA)
    # no histogram equalisation: on a plain wall it stretches camera noise into fake texture; the
    # alignment normalises brightness / contrast anyway
    mask = person_mask(landmarks)
    small[mask == 0] = 0      # privacy: the person is blanked out of the picture that the profile stores
    return BackgroundRef(small, mask)


def _valid(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Pixels that are background (in both masks), away from the blanked edge."""
    import cv2
    m = a if b is None else cv2.bitwise_and(a, b)
    if (m == 0).any():
        m = cv2.erode(m, np.ones((2 * EDGE_PX + 1, 2 * EDGE_PX + 1), np.uint8))
    return m


def _half(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """160×90 float image with the cut-out filled with the background's mean (so shrinking / blurring
    doesn't smear a black edge into the background), and the matching mask."""
    import cv2
    f = img.astype(np.float32)
    k = mask > 0
    if k.any() and not k.all():
        f[~k] = float(f[k].mean())
    return cv2.pyrDown(f), cv2.resize(mask, (SIG_W // 2, SIG_H // 2), interpolation=cv2.INTER_NEAREST)


def _grad(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import cv2
    g = cv2.GaussianBlur(img, (0, 0), 1.0)
    return cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0, cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0


def structure(ref: BackgroundRef) -> tuple[np.ndarray, np.ndarray, float]:
    """(eigenvalues ascending, eigenvectors as columns, background fraction) of the background's
    structure tensor at 160×90: which shift directions the background can pin down."""
    img, m = _half(ref.image, _valid(ref.mask))
    gx, gy = _grad(img)
    k = m > 0
    frac = float(k.mean())
    if k.sum() < 50:
        return np.zeros(2), np.eye(2), frac
    J = np.array([[np.mean(gx[k] ** 2), np.mean(gx[k] * gy[k])],
                  [np.mean(gx[k] * gy[k]), np.mean(gy[k] ** 2)]], float)
    vals, vecs = np.linalg.eigh(J)
    return vals, vecs, frac


def _phase_guess(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Rough translation to start from (phase correlation, mask filled with the background mean)."""
    import cv2
    k = m > 0
    if k.sum() < 50:
        return np.zeros(2)
    fa, fb = a.copy(), b.copy()
    fa[~k] = float(a[k].mean())
    fb[~k] = float(b[k].mean())
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(fa, fb, win)
    return np.array([dx, dy]) if resp > 0.1 else np.zeros(2)


def _align(a, b, ma, mb, t, P, iters=30):
    """Masked Lucas-Kanade translation: find t with b(x + t) ≈ a(x) over the background of both, after
    normalising brightness / contrast. P projects onto the constrained directions (aperture problem: no
    update along a direction the background can't pin down). Returns (t, normalised correlation)."""
    import cv2
    h, w = a.shape
    a = cv2.GaussianBlur(a, (0, 0), 1.0)          # same smoothing for the images and the gradients, or the
    b = cv2.GaussianBlur(b, (0, 0), 1.0)          # steps overshoot and oscillate
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    ncc = -1.0
    for _ in range(iters):
        M = np.float32([[1, 0, t[0]], [0, 1, t[1]]])
        bw = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        mw = cv2.warpAffine(mb, M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
        k = (ma > 0) & (mw > 0)
        if k.sum() < 50:
            return t, -1.0
        av, bv = a[k], bw[k]
        sa, sb = float(av.std()) or 1.0, float(bv.std()) or 1.0
        e = (bv - bv.mean()) / sb * sa - (av - av.mean())          # residual in a's contrast units
        ncc = float(np.mean((av - av.mean()) * (bv - bv.mean())) / (sa * sb))
        G = np.stack([gx[k], gy[k]], axis=1)
        H = G.T @ G
        step = P @ np.linalg.pinv(H) @ (G.T @ e)
        n = float(np.hypot(*step))
        if n > 1.0:
            step = step / n                                         # at most 1 px per iteration
        t = t - step                                                # b(x+t) ≈ a(x): move t against the residual
        if np.hypot(*step) < 0.01:
            break
    return t, ncc


def estimate_shift(ref: BackgroundRef, cur: BackgroundRef, struct=None) -> Shift | None:
    """Background translation (fraction of the picture width) of `cur` against `ref`, only along the
    directions the background constrains. None = no verdict (too little background / structure, or the
    alignment is poor)."""
    import cv2
    global last_cc
    vals, vecs, frac = struct if struct is not None else structure(ref)
    if frac < MIN_BACKGROUND or vals[-1] < MIN_STRUCTURE:
        return None
    ok = [i for i in range(2) if vals[i] >= MIN_STRUCTURE]
    P = sum(np.outer(vecs[:, i], vecs[:, i]) for i in ok)        # projector onto constrained directions
    a1, ma1 = _half(ref.image, _valid(ref.mask))
    b1, mb1 = _half(cur.image, _valid(cur.mask))
    if (cv2.bitwise_and(ma1, mb1) > 0).mean() < MIN_BACKGROUND:
        return None
    a0, b0 = cv2.pyrDown(a1), cv2.pyrDown(b1)                    # 80×45
    ma0 = cv2.resize(ma1, (a0.shape[1], a0.shape[0]), interpolation=cv2.INTER_NEAREST)
    mb0 = cv2.resize(mb1, (a0.shape[1], a0.shape[0]), interpolation=cv2.INTER_NEAREST)
    guess = P @ _phase_guess(a1, b1, cv2.bitwise_and(ma1, mb1))     # 160×90 px
    coarse, _ = _align(a0, b0, ma0, mb0, guess / 2.0, P)              # 80×45: wider capture range
    # refine at 160×90 from both starts; keep the better alignment (fine texture can mislead the coarse level)
    t, ncc = max((_align(a1, b1, ma1, mb1, t0, P) for t0 in (guess, coarse * 2.0)), key=lambda r: r[1])
    last_cc = ncc
    if not np.all(np.isfinite(t)) or ncc < MIN_NCC:
        return None
    d = (P @ t) * 2.0                                            # 160×90 px → 320×180 px
    return Shift(float(d[0]) / SIG_W, float(d[1]) / SIG_W, len(ok))


class CameraMoveMonitor:
    """Feeds snapshots in; `moved` turns on after a persistent background shift (hysteresis)."""

    def __init__(self, ref: BackgroundRef):
        self.ref = ref
        self._struct = structure(ref)
        vals, _, frac = self._struct
        # pickled before v2 (no "version" in the instance dict; the class default would hide that): refresh by
        # calibrating / re-anchoring
        self.outdated = vars(ref).get("version", 1) != 2
        self.directions = int(sum(vals >= MIN_STRUCTURE))
        self.background = frac
        self.usable = not self.outdated and frac >= MIN_BACKGROUND and vals[-1] >= MIN_STRUCTURE
        self._votes: deque[bool] = deque(maxlen=WINDOW)
        self.moved = False
        self.last: Shift | None = None

    def describe(self) -> str:
        if self.outdated:
            return "off: the room snapshot is from an older version (recalibrate or Quick re-anchor to refresh)"
        if not self.usable:
            return (f"off: too little background structure to compare ({self.background * 100:.0f} % of the picture "
                    "is background; a plain wall gives nothing to measure)")
        what = "left/right and up/down" if self.directions == 2 else "only across the one strong line it sees"
        return f"on: {self.background * 100:.0f} % of the picture is background, shifts measurable {what}"

    def update(self, cur: BackgroundRef) -> bool:
        if not self.usable:
            return False
        s = estimate_shift(self.ref, cur, self._struct)
        if s is None:                 # can't tell (occluded, too dark, plain wall): no vote
            return self.moved
        self.last = s
        self._votes.append(s.frac >= MOVE_FRAC)
        n = sum(self._votes)
        if not self.moved and len(self._votes) >= ON and n >= ON:
            self.moved = True
        elif self.moved and n <= OFF:
            self.moved = False
        return self.moved
