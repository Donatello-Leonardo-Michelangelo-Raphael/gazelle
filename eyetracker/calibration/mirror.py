"""Mirror measurement: where the webcam sits and how it is aimed relative to the screen.

The screen shows a board of ArUco markers at known places (board_layout). The user holds a flat mirror in
front of the webcam so it sees the screen's reflection, in 4–6 different tilts. Each mirror position gives
a *virtual* board (the screen's mirror image) whose pose solvePnP finds; the real screen pose is the one
that, reflected in every mirror, explains all the views at once.

1. Detection on the horizontally flipped image (a reflection mirrors the markers; flipping makes them
   readable again), corners mapped back to the real image (detect_markers).
2. Per view, the virtual board pose: solvePnP in the flipped camera, then flipped back (virtual_pose).
3. Closed-form start (Takahashi, Nobuhara & Matsuyama, CVPR 2012): for two mirrors i, j the axis
   n_i × n_j is orthogonal to every difference of corresponding virtual points, which gives each mirror's
   normal; the mirror distances follow linearly; then R, t (closed_form).
4. Bundle adjustment of screen pose + mirrors + focal length (+ radial k1) on the pixel reprojection
   error, with outlier-view removal and a covariance estimate for the uncertainty (solve).

Everything is local: frames are processed in memory and only the resulting numbers are stored.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime

import cv2
import numpy as np

from eyetracker.model.screen_pose import ScreenPose, nominal_rotation, orthonormal

ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_PX = 100          # marker side on screen (logical px), black border included
GAP_PX = 48              # white space between markers (also their quiet zone)
MARGIN_PX = 34
PANEL = (600, 250)       # (w, h) logical px kept free in the centre for the instructions
MIN_MARKERS = 6          # markers a view needs
STABLE_FRAMES = 8        # ≈ 0.27 s at 30 fps of a steady mirror before a view is taken
STABLE_PX = 1.5          # mean corner movement between frames that still counts as steady
NOVEL_DEG = 12.0         # a new view's virtual board must differ this much from every earlier one
TARGET_VIEWS = 6
MIN_VIEWS = 4
DIAG_FOV_DEG = 55.0      # Logitech C270 spec, the start value for the focal length


class MirrorSolveError(RuntimeError):
    pass


@dataclass(frozen=True)
class Marker:
    id: int
    x: float                 # top-left, logical px relative to the screen's top-left
    y: float
    size: float

    def corners(self) -> np.ndarray:
        """TL, TR, BR, BL (ArUco corner order), logical px."""
        x, y, s = self.x, self.y, self.size
        return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], float)


def board_layout(width: int, height: int, marker: float = MARKER_PX, gap: float = GAP_PX,
                 margin: float = MARGIN_PX, panel: tuple[float, float] = PANEL) -> list[Marker]:
    """Markers on a regular grid over the whole screen, minus a free panel in the centre."""
    step = marker + gap
    cols = int((width - 2 * margin + gap) // step)
    rows = int((height - 2 * margin + gap) // step)
    x0 = (width - (cols * step - gap)) / 2.0
    y0 = (height - (rows * step - gap)) / 2.0
    px0, py0 = (width - panel[0]) / 2.0, (height - panel[1]) / 2.0
    px1, py1 = px0 + panel[0], py0 + panel[1]
    out: list[Marker] = []
    limit = 50                                         # DICT_4X4_50
    for r in range(rows):
        for c in range(cols):
            x, y = x0 + c * step, y0 + r * step
            if x < px1 and x + marker > px0 and y < py1 and y + marker > py0:
                continue                               # overlaps the instruction panel
            if len(out) < limit:
                out.append(Marker(len(out), x, y, marker))
    return out


def panel_rect(width: int, height: int, panel: tuple[float, float] = PANEL) -> tuple[float, float, float, float]:
    return ((width - panel[0]) / 2.0, (height - panel[1]) / 2.0, float(panel[0]), float(panel[1]))


def marker_cells(marker_id: int) -> np.ndarray:
    """6×6 bool cells (True = black) of one marker, border included."""
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    img = cv2.aruco.generateImageMarker(d, int(marker_id), 6)
    return img < 128


_DETECTOR = None


def _detector():
    global _DETECTOR
    if _DETECTOR is None:
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        _DETECTOR = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), params)
    return _DETECTOR


def detect_markers(frame: np.ndarray, valid_ids=None) -> dict[int, np.ndarray]:
    """Marker id → its 4 corners (TL, TR, BR, BL of the marker as designed) in *original* image pixels,
    for markers seen through a mirror."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    w = gray.shape[1]
    corners, ids, _ = _detector().detectMarkers(cv2.flip(gray, 1))
    out: dict[int, np.ndarray] = {}
    if ids is None:
        return out
    for c, i in zip(corners, ids.ravel()):
        i = int(i)
        if valid_ids is not None and i not in valid_ids:
            continue
        pts = np.asarray(c, float).reshape(4, 2).copy()
        pts[:, 0] = (w - 1) - pts[:, 0]
        out[i] = pts
    return out


# --------------------------------------------------------------------------- geometry helpers
def default_focal(frame: tuple[int, int], diag_fov_deg: float = DIAG_FOV_DEG) -> float:
    w, h = frame
    return (math.hypot(w, h) / 2.0) / math.tan(math.radians(diag_fov_deg) / 2.0)


def camera_matrix(f: float, frame: tuple[int, int]) -> np.ndarray:
    w, h = frame
    return np.array([[f, 0, (w - 1) / 2.0], [0, f, (h - 1) / 2.0], [0, 0, 1]], float)


def correspondences(view: dict[int, np.ndarray], markers: dict[int, Marker],
                    mm_per_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Board points (screen mm, z = 0) and their image pixels for one view."""
    obj, img = [], []
    for i, pts in sorted(view.items()):
        m = markers.get(i)
        if m is None:
            continue
        c = m.corners() * mm_per_px
        obj.append(np.column_stack([c, np.zeros(4)]))
        img.append(pts)
    if not obj:
        return np.zeros((0, 3)), np.zeros((0, 2))
    return np.vstack(obj), np.vstack(img)


def project(P: np.ndarray, f: float, k1: float, frame: tuple[int, int]) -> np.ndarray:
    w, h = frame
    z = np.where(np.abs(P[:, 2]) < 1e-6, 1e-6, P[:, 2])
    x = P[:, :2] / z[:, None]
    r2 = np.sum(x * x, axis=1, keepdims=True)
    x = x * (1.0 + k1 * r2)
    return x * f + np.array([(w - 1) / 2.0, (h - 1) / 2.0])


def reflect(P: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    """Mirror points in the plane n·x = d (n unit)."""
    return P - 2.0 * ((P @ n) - d)[:, None] * n[None, :]


def virtual_pose(obj: np.ndarray, img: np.ndarray, f: float, frame: tuple[int, int],
                 k1: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Pose (R_v, t_v) of the mirrored board: P_v = R_v·X + t_v, with det(R_v) = −1.
    Solved as an ordinary pose in the horizontally flipped camera, then flipped back."""
    w = frame[0]
    imgf = img.copy()
    imgf[:, 0] = (w - 1) - imgf[:, 0]
    K = camera_matrix(f, frame)
    dist = np.array([k1, 0, 0, 0], float)
    ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), imgf.astype(np.float64), K, dist,
                                  flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise MirrorSolveError("could not find the board in one view")
    ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), imgf.astype(np.float64), K, dist, rvec, tvec,
                                  useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    R1, _ = cv2.Rodrigues(rvec)
    F = np.diag([-1.0, 1.0, 1.0])
    return F @ R1, F @ tvec.reshape(3)


def closed_form(virtuals: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray,
                                                                         list[np.ndarray], list[float]]:
    """Real board pose (R, t) and mirror planes (n_i, d_i) from ≥ 3 virtual poses."""
    k = len(virtuals)
    if k < 3:
        raise MirrorSolveError("need at least 3 mirror positions")
    scale = float(np.mean([np.linalg.norm(t) for _, t in virtuals])) or 1.0
    m = {}
    for i in range(k):
        for j in range(i + 1, k):
            (Ri, ti), (Rj, tj) = virtuals[i], virtuals[j]
            A = np.column_stack([Ri[:, 0] - Rj[:, 0], Ri[:, 1] - Rj[:, 1], (ti - tj) / scale])
            U, _, _ = np.linalg.svd(A)
            m[(i, j)] = m[(j, i)] = U[:, -1]
    normals = []
    for i in range(k):
        M = np.array([m[(i, j)] for j in range(k) if j != i])
        _, _, Vt = np.linalg.svd(M)
        normals.append(Vt[-1] / np.linalg.norm(Vt[-1]))
    H = [np.eye(3) - 2.0 * np.outer(n, n) for n in normals]
    rows, rhs = [], []
    for i in range(k):
        for j in range(i + 1, k):
            row = np.zeros((3, k))
            row[:, i] = 2.0 * normals[i]
            row[:, j] = -2.0 * normals[j]
            rows.append(row)
            rhs.append(H[j] @ virtuals[j][1] - H[i] @ virtuals[i][1])
    d, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
    for i in range(k):                                  # orient every mirror so the camera is on its − side
        if d[i] < 0:
            normals[i], d[i] = -normals[i], -d[i]
    u = np.mean([H[i] @ virtuals[i][0][:, 0] for i in range(k)], axis=0)
    v = np.mean([H[i] @ virtuals[i][0][:, 1] for i in range(k)], axis=0)
    R = orthonormal(np.column_stack([u, v, np.cross(u, v)]))
    t = np.mean([H[i] @ virtuals[i][1] + 2.0 * d[i] * normals[i] for i in range(k)], axis=0)
    return R, t, normals, [float(x) for x in d]


def _n_from_angles(a: float, b: float) -> np.ndarray:
    return np.array([math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a)])


def _angles_from_n(n: np.ndarray) -> tuple[float, float]:
    n = n / np.linalg.norm(n)
    return math.acos(max(-1.0, min(1.0, n[2]))), math.atan2(n[1], n[0])


@dataclass
class _Fit:
    R: np.ndarray
    t: np.ndarray
    f: float
    k1: float
    normals: list
    dists: list
    rms: float
    view_rms: list
    std_t: float
    std_rot: float


def _bundle(views_obj_img, R0, t0, normals0, d0, f0, frame) -> _Fit:
    from scipy.optimize import least_squares
    k = len(views_obj_img)
    rvec0, _ = cv2.Rodrigues(R0)
    p0 = [*rvec0.ravel(), *t0, f0, 0.0]
    for n, d in zip(normals0, d0):
        a, b = _angles_from_n(n)
        p0 += [a, b, d]
    p0 = np.array(p0, float)
    n_pts = sum(len(o) for o, _ in views_obj_img)

    def unpack(p):
        R, _ = cv2.Rodrigues(p[:3])
        return R, p[3:6], p[6], p[7], [(_n_from_angles(p[8 + 3 * i], p[9 + 3 * i]), p[10 + 3 * i]) for i in range(k)]

    def residuals(p):
        R, t, f, k1, mirrors = unpack(p)
        out = []
        for (obj, img), (n, d) in zip(views_obj_img, mirrors):
            P = obj @ R.T + t
            out.append((project(reflect(P, n, d), f, k1, frame) - img).ravel())
        out.append(np.array([(f - f0) / (0.15 * f0), k1 / 0.3]))
        return np.concatenate(out)

    sol = least_squares(residuals, p0, loss="soft_l1", f_scale=1.5, x_scale="jac", max_nfev=400)
    R, t, f, k1, mirrors = unpack(sol.x)
    r = residuals(sol.x)[:-2].reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum(r * r, axis=1))))
    view_rms, s = [], 0
    for obj, _ in views_obj_img:
        rr = r[s:s + len(obj)]
        view_rms.append(float(np.sqrt(np.mean(np.sum(rr * rr, axis=1)))))
        s += len(obj)
    std_t = std_rot = float("nan")
    try:
        J = sol.jac
        dof = max(1, 2 * n_pts - len(sol.x))
        s2 = float(np.sum(r * r)) / dof
        cov = np.linalg.pinv(J.T @ J) * s2
        std_rot = math.degrees(float(np.sqrt(np.max(np.diag(cov)[:3]))))
        std_t = float(np.sqrt(np.max(np.diag(cov)[3:6])))
    except Exception:  # noqa: BLE001 - the uncertainty is a diagnostic
        pass
    return _Fit(R, t, float(f), float(k1), [n for n, _ in mirrors], [float(d) for _, d in mirrors], rms,
                view_rms, std_t, std_rot)


def _check(fit: _Fit, views_obj_img, screen_width_mm: float) -> None:
    R, t = fit.R, fit.t
    q = -R.T @ t
    if not (-100 < q[1] < 200 and abs(q[0] - screen_width_mm / 2) < 400 and abs(q[2]) < 200):
        raise MirrorSolveError("the solution puts the webcam far from the screen (try again with the "
                               "mirror tilted in more different directions)")
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(nominal_rotation(0).T @ R) - 1) / 2))))
    if ang > 75:
        raise MirrorSolveError("the solution has the webcam facing away from you (try again)")
    for (obj, _), n, d in zip(views_obj_img, fit.normals, fit.dists):
        P = obj @ R.T + t
        if np.any(P @ n - d > 1.0):
            raise MirrorSolveError("a mirror position is inconsistent (try again)")


def solve(views: list[dict[int, np.ndarray]], markers: list[Marker], screen_px: tuple[int, int],
          screen_width_mm: float, frame: tuple[int, int], f0: float | None = None) -> ScreenPose:
    """Screen pose from mirror views (see module docstring). Raises MirrorSolveError when it can't."""
    mm_per_px = screen_width_mm / float(screen_px[0])
    by_id = {m.id: m for m in markers}
    f0 = f0 or default_focal(frame)
    data = []
    for v in views:
        obj, img = correspondences(v, by_id, mm_per_px)
        if len(obj) >= 16:                             # ≥ 4 markers
            data.append((obj, img))
    if len(data) < 3:
        raise MirrorSolveError("need at least 3 usable mirror positions")

    keep = list(range(len(data)))
    fit = None
    for _ in range(3):
        sub = [data[i] for i in keep]
        virtuals = [virtual_pose(o, im, f0, frame) for o, im in sub]
        R0, t0, n0, d0 = closed_form(virtuals)
        fit = _bundle(sub, R0, t0, n0, d0, f0, frame)
        worst = int(np.argmax(fit.view_rms))
        med = float(np.median(fit.view_rms))
        if fit.view_rms[worst] > max(3.0 * med, 2.0) and len(keep) - 1 >= max(3, MIN_VIEWS - 1):
            keep.pop(worst)
            continue
        break
    assert fit is not None
    _check(fit, [data[i] for i in keep], screen_width_mm)
    return ScreenPose(R=fit.R, t=fit.t, f_px=fit.f, frame=frame, screen_width_mm=screen_width_mm,
                      screen_px=screen_px, k1=fit.k1, rms_px=fit.rms, n_views=len(keep),
                      std_t_mm=fit.std_t, std_rot_deg=fit.std_rot,
                      when=datetime.now().isoformat(timespec="seconds"),
                      extra={"views_offered": len(views), "view_rms_px": [round(x, 3) for x in fit.view_rms]})


# --------------------------------------------------------------------------- live view collection
HINTS = ("Hold the mirror so the webcam sees these squares in it",
         "Now tilt the top of the mirror towards you a little",
         "Now tilt the top of the mirror away from you",
         "Now turn the mirror a little to the left",
         "Now turn the mirror a little to the right",
         "Now tilt it diagonally (top-left towards you)",
         "Now tilt it diagonally (top-right towards you)")


class ViewCollector:
    """Takes a view whenever the mirror has been steady for STABLE_FRAMES with ≥ MIN_MARKERS markers, and the
    view differs from every earlier one by ≥ NOVEL_DEG (otherwise asks for a different tilt)."""

    def __init__(self, markers: list[Marker], screen_px: tuple[int, int], screen_width_mm: float,
                 frame: tuple[int, int], target: int = TARGET_VIEWS):
        self.markers = {m.id: m for m in markers}
        self.mm_per_px = screen_width_mm / float(screen_px[0])
        self.frame = frame
        self.f0 = default_focal(frame)
        self.target = target
        self.views: list[dict[int, np.ndarray]] = []
        self._normals: list[np.ndarray] = []
        self._buf: deque[dict[int, np.ndarray]] = deque(maxlen=STABLE_FRAMES)
        self.status = "none"
        self.seen: set[int] = set()

    @property
    def done(self) -> bool:
        return len(self.views) >= self.target

    @property
    def hold_progress(self) -> float:
        return len(self._buf) / float(STABLE_FRAMES)

    def hint(self) -> str:
        return HINTS[min(len(self.views), len(HINTS) - 1)] if len(self.views) < len(HINTS) else HINTS[-1]

    def reset(self) -> None:
        self.views.clear()
        self._normals.clear()
        self._buf.clear()
        self.status = "none"

    def drop_last(self) -> None:
        if self.views:
            self.views.pop()
            self._normals.pop()

    def feed(self, det: dict[int, np.ndarray]) -> str:
        """One frame's detections → status: none | few | moving | holding | same | captured | done."""
        self.seen = set(det)
        if self.done:
            self.status = "done"
            return self.status
        if len(det) < MIN_MARKERS:
            self._buf.clear()
            self.status = "none" if not det else "few"
            return self.status
        if self._buf:
            prev = self._buf[-1]
            common = [i for i in det if i in prev]
            move = (float(np.mean([np.mean(np.linalg.norm(det[i] - prev[i], axis=1)) for i in common]))
                    if len(common) >= MIN_MARKERS else float("inf"))
            if move > STABLE_PX:
                self._buf.clear()
                self._buf.append(det)
                self.status = "moving"
                return self.status
        self._buf.append(det)
        if len(self._buf) < STABLE_FRAMES:
            self.status = "holding"
            return self.status
        ids = set.intersection(*(set(b) for b in self._buf))
        if len(ids) < MIN_MARKERS:
            self.status = "holding"
            return self.status
        view = {i: np.mean([b[i] for b in self._buf], axis=0) for i in ids}
        obj, img = correspondences(view, self.markers, self.mm_per_px)
        try:
            Rv, _ = virtual_pose(obj, img, self.f0, self.frame)
        except Exception:  # noqa: BLE001
            self.status = "holding"
            return self.status
        normal = Rv[:, 2] / np.linalg.norm(Rv[:, 2])
        if any(math.degrees(math.acos(min(1.0, abs(float(normal @ n))))) < NOVEL_DEG for n in self._normals):
            self.status = "same"
            return self.status
        self.views.append(view)
        self._normals.append(normal)
        self._buf.clear()
        self.status = "done" if self.done else "captured"
        return "captured"
