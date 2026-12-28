"""Find the clickable UI object nearest a gaze point, through Windows UI Automation (comtypes).

Coordinates in and out are Qt LOGICAL px; UIA works in PHYSICAL px (the app is per-monitor DPI aware
via Qt), so the conversion happens in here (`ScreenGeometry`).

Algorithm (`find_target`):
1. Hit-test with ElementFromPoint at the gaze point, then at 8 directions on a ring at R/2, then 8 on
   a ring at R (17 points; points off the screen are skipped).
2. From each hit element walk up to the nearest CLICKABLE ancestor: control types Button, ListItem,
   MenuItem, Hyperlink, TabItem, TreeItem, CheckBox, RadioButton, SplitButton, DataItem, or anything
   exposing the Invoke / SelectionItem / ExpandCollapse pattern. Desktop icons are ListItems in the
   "FolderView" list; Explorer items, taskbar/tray buttons, browser links and menus are covered too.
3. Never pick Pane, Window or Document, off-screen/empty rects, or anything larger than 1/4 of the
   screen. An element that is clickable ONLY via a pattern (e.g. a Chromium Group with Invoke) must
   also be at most 320×160 logical px. The walk stops at a Window or at the first element larger
   than 1/4 of the screen. Rects are clipped to the screen, so the centre is always on screen.
   Elements of our own process (the click-through overlay) end the walk with no candidate.
4. Pick the candidate whose rect is nearest the gaze point (0 if inside; ties → smaller rect).
   Candidates whose rect is farther than R from the gaze are dropped (UIA sometimes reports stale
   rects for scrolled web content; a genuine hit always lies within R).
   If the gaze-point hit itself gives a candidate containing the gaze, return it at once.
5. The whole query has a deadline (~150 ms). If it passes, the answer is None (no partial result).

Threading: COM objects live on ONE dedicated worker thread (`TargetFinder`), which initialises COM
(MTA if possible) and creates IUIAutomation there. `find()` blocks the caller until the worker
answers or the timeout passes; `find_async()` returns at once and calls `callback(Target | None)`
ON THE WORKER THREAD. To get the answer onto the Qt main thread, pass a Qt signal's `emit` as the
callback, e.g. `finder.find_async(x, y, r, self.target_found.emit)` where `target_found =
Signal(object)` lives on a main-thread QObject: Qt queues cross-thread emissions automatically.
Every callback is called exactly once (None for timeouts, stale requests, errors, or after close()).
"""
from __future__ import annotations

import logging
import math
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from eyetracker.recording.click_log import physical_to_logical

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 0.15
MAX_FRACTION_OF_SCREEN = 0.25
MAX_WALK_DEPTH = 12

CLICKABLE_TYPES = frozenset({
    "Button", "ListItem", "MenuItem", "Hyperlink", "TabItem", "TreeItem", "CheckBox", "RadioButton",
    "SplitButton", "DataItem",
})
CLICK_PATTERNS = frozenset({"Invoke", "SelectionItem", "ExpandCollapse"})
REJECT_TYPES = frozenset({"Pane", "Window", "Document"})
# Chromium/Electron give Invoke to every element with a click listener (message bubbles, page roots),
# so a candidate that qualifies ONLY by a pattern must also be small (logical px).
PATTERN_ONLY_MAX_W = 320
PATTERN_ONLY_MAX_H = 160

# UIA control type ids (UIA_<Name>ControlTypeId) → names.
CONTROL_TYPE_NAMES = {
    50000: "Button", 50001: "Calendar", 50002: "CheckBox", 50003: "ComboBox", 50004: "Edit",
    50005: "Hyperlink", 50006: "Image", 50007: "ListItem", 50008: "List", 50009: "Menu",
    50010: "MenuBar", 50011: "MenuItem", 50012: "ProgressBar", 50013: "RadioButton",
    50014: "ScrollBar", 50015: "Slider", 50016: "Spinner", 50017: "StatusBar", 50018: "Tab",
    50019: "TabItem", 50020: "Text", 50021: "ToolBar", 50022: "ToolTip", 50023: "Tree",
    50024: "TreeItem", 50025: "Custom", 50026: "Group", 50027: "Thumb", 50028: "DataGrid",
    50029: "DataItem", 50030: "Document", 50031: "SplitButton", 50032: "Window", 50033: "Pane",
    50034: "Header", 50035: "HeaderItem", 50036: "Table", 50037: "TitleBar", 50038: "Separator",
    50039: "SemanticZoom", 50040: "AppBar",
}
# UIA property ids
_PID_RUNTIME_ID, _PID_RECT, _PID_PROCESS, _PID_CONTROL_TYPE, _PID_NAME = 30000, 30001, 30002, 30003, 30005
_PID_PATTERNS = {"ExpandCollapse": 30028, "Invoke": 30031, "SelectionItem": 30036}


# ====================================================================== data
@dataclass(frozen=True)
class Target:
    rect: tuple[int, int, int, int]     # l, t, r, b in Qt logical px
    center: tuple[int, int]             # logical px
    name: str
    control_type: str


@dataclass(frozen=True)
class ElementInfo:
    """What the algorithm needs to know about one UIA element (rect in PHYSICAL px)."""
    key: Any                            # hashable identity (UIA runtime id)
    control_type: str
    name: str
    rect: tuple[float, float, float, float]
    pid: int
    patterns: frozenset = field(default_factory=frozenset)


@dataclass(frozen=True)
class ScreenGeometry:
    """The (primary) screen in Qt logical px plus its device pixel ratio."""
    x: float
    y: float
    w: float
    h: float
    dpr: float = 1.0

    def to_physical(self, x: float, y: float) -> tuple[int, int]:
        d = self.dpr or 1.0
        return (int(round(self.x * d + (x - self.x) * d)), int(round(self.y * d + (y - self.y) * d)))

    def rect_to_logical(self, rect) -> tuple[float, float, float, float]:
        l, t = physical_to_logical(rect[0], rect[1], self.x, self.y, self.dpr)
        r, b = physical_to_logical(rect[2], rect[3], self.x, self.y, self.dpr)
        return l, t, r, b

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h

    @property
    def area(self) -> float:
        return self.w * self.h


class UIAAdapter(Protocol):
    """The small slice of UI Automation the algorithm uses (real: ComUIAAdapter; tests: a fake tree)."""

    def element_at(self, px: int, py: int) -> Any | None: ...
    def parent(self, element: Any) -> Any | None: ...
    def info(self, element: Any) -> ElementInfo | None: ...


# ====================================================================== pure algorithm
def probe_points(x: float, y: float, radius: float) -> list[tuple[float, float]]:
    """The gaze point, then 8 directions at R/2, then 8 at R."""
    pts = [(x, y)]
    for frac in (0.5, 1.0):
        r = radius * frac
        for k in range(8):
            a = k * math.pi / 4
            pts.append((x + r * math.cos(a), y + r * math.sin(a)))
    return pts


def rect_distance(rect, x: float, y: float) -> float:
    """Distance from (x, y) to the rect (0 inside)."""
    dx = max(rect[0] - x, 0.0, x - rect[2])
    dy = max(rect[1] - y, 0.0, y - rect[3])
    return math.hypot(dx, dy)


def _area(rect) -> float:
    return max(0.0, rect[2] - rect[0]) * max(0.0, rect[3] - rect[1])


def is_clickable(info: ElementInfo) -> bool:
    return info.control_type in CLICKABLE_TYPES or bool(CLICK_PATTERNS & set(info.patterns))


def _too_big(logical_rect, screen: ScreenGeometry) -> bool:
    return _area(logical_rect) > MAX_FRACTION_OF_SCREEN * screen.area


def clip_to_screen(rect, screen: ScreenGeometry):
    """The visible (on-screen) part of a logical rect; may be empty."""
    return (max(rect[0], screen.x), max(rect[1], screen.y),
            min(rect[2], screen.x + screen.w), min(rect[3], screen.y + screen.h))


def is_acceptable(info: ElementInfo, logical_rect, screen: ScreenGeometry) -> bool:
    """Clickable, not a Pane/Window/Document, visible on screen, at most 1/4 of the screen; a
    candidate that is clickable only through a pattern must also be small (PATTERN_ONLY_MAX_W/H)."""
    if info.control_type in REJECT_TYPES or not is_clickable(info):
        return False
    if _area(clip_to_screen(logical_rect, screen)) <= 0 or _too_big(logical_rect, screen):
        return False
    if info.control_type not in CLICKABLE_TYPES:
        w, h = logical_rect[2] - logical_rect[0], logical_rect[3] - logical_rect[1]
        if w > PATTERN_ONLY_MAX_W or h > PATTERN_ONLY_MAX_H:
            return False
    return True


class _Timeout(Exception):
    pass


def find_target(adapter: UIAAdapter, x: float, y: float, radius: float, screen: ScreenGeometry, *,
                deadline: float | None = None, clock: Callable[[], float] = time.perf_counter,
                own_pid: int | None = None, max_depth: int = MAX_WALK_DEPTH) -> Target | None:
    """The clickable object nearest (x, y) within the probe rings, or None (also on timeout)."""
    own_pid = os.getpid() if own_pid is None else own_pid
    memo: dict[Any, tuple | None] = {}   # element key → (info, logical rect) of its clickable ancestor

    def check_time():
        if deadline is not None and clock() > deadline:
            raise _Timeout

    def resolve(el) -> tuple | None:
        path = []
        result = None
        depth = 0
        while el is not None and depth <= max_depth:
            check_time()
            info = adapter.info(el)
            if info is None:
                break
            if info.key is not None and info.key in memo:
                result = memo[info.key]
                break
            path.append(info.key)
            if info.pid == own_pid:                    # our own overlay: nothing usable on this path
                break
            lrect = screen.rect_to_logical(info.rect)
            if is_acceptable(info, lrect, screen):
                result = (info, clip_to_screen(lrect, screen))   # centre of the VISIBLE part
                break
            if info.control_type == "Window" or _too_big(lrect, screen):
                break                                  # ancestors are only bigger / top-level
            check_time()
            el = adapter.parent(el)
            depth += 1
        for k in path:
            if k is not None:
                memo[k] = result
        return result

    best = None
    best_key = None
    try:
        for i, (px, py) in enumerate(probe_points(x, y, radius)):
            if not screen.contains(px, py):
                continue
            check_time()
            el = adapter.element_at(*screen.to_physical(px, py))
            if el is None:
                continue
            cand = resolve(el)
            if cand is None:
                continue
            info, lrect = cand
            key = (rect_distance(lrect, x, y), _area(lrect))
            if key[0] > radius + 1.0:
                continue                               # bogus geometry (a probe point lies within R)
            if best is None or key < best_key:
                best, best_key = cand, key
            if i == 0 and key[0] == 0.0:
                break                                  # the gaze is on it: nothing can be nearer
    except _Timeout:
        return None
    if best is None:
        return None
    info, (l, t, r, b) = best
    rect = (int(round(l)), int(round(t)), int(round(r)), int(round(b)))
    return Target(rect=rect, center=(int(round((l + r) / 2)), int(round((t + b) / 2))),
                  name=info.name or "", control_type=info.control_type)


# ====================================================================== real UIA (comtypes)
_gen_lock = threading.Lock()


def _uia_module():
    """comtypes' generated UIAutomationClient wrapper (generated once into comtypes.gen, then cached)."""
    with _gen_lock:                                   # generation is not thread-safe
        try:
            from comtypes.gen import UIAutomationClient   # fast path: already generated
            return UIAutomationClient
        except ImportError:
            import comtypes.client
            return comtypes.client.GetModule("UIAutomationCore.dll")


class ComUIAAdapter:
    """UIAAdapter over IUIAutomation. Create, use and close it on ONE thread with COM initialised."""

    def __init__(self):
        import comtypes.client
        self._uia_mod = m = _uia_module()
        self._uia = comtypes.client.CreateObject(m.CUIAutomation, interface=m.IUIAutomation)
        cr = self._uia.CreateCacheRequest()
        for pid in (_PID_RUNTIME_ID, _PID_RECT, _PID_PROCESS, _PID_CONTROL_TYPE, _PID_NAME,
                    *_PID_PATTERNS.values()):
            cr.AddProperty(pid)
        self._cache = cr
        self._walker = self._uia.ControlViewWalker
        self._point = m.tagPOINT

    def element_at(self, px, py):
        import comtypes
        try:
            el = self._uia.ElementFromPointBuildCache(self._point(int(px), int(py)), self._cache)
        except (comtypes.COMError, OSError, ValueError):
            return None
        return el if el else None

    def parent(self, element):
        import comtypes
        try:
            p = self._walker.GetParentElementBuildCache(element, self._cache)
        except (comtypes.COMError, OSError, ValueError):
            return None
        return p if p else None

    def info(self, element):
        import comtypes
        try:
            r = element.CachedBoundingRectangle
            rid = element.GetCachedPropertyValue(_PID_RUNTIME_ID)
            patterns = frozenset(n for n, pid in _PID_PATTERNS.items()
                                 if element.GetCachedPropertyValue(pid))
            return ElementInfo(
                key=tuple(rid) if rid else None,
                control_type=CONTROL_TYPE_NAMES.get(element.CachedControlType, "Unknown"),
                name=element.CachedName or "",
                rect=(r.left, r.top, r.right, r.bottom),
                pid=int(element.CachedProcessId),
                patterns=patterns,
            )
        except (comtypes.COMError, OSError, ValueError, TypeError):
            return None

    def close(self):
        self._walker = self._cache = self._uia = None


# ====================================================================== screen detection
def detect_screen() -> ScreenGeometry:
    """Primary screen from Qt if a QGuiApplication exists (call on the main thread), else Win32."""
    try:
        from PySide6.QtGui import QGuiApplication
        app = QGuiApplication.instance()
        scr = app.primaryScreen() if app is not None else None
        if scr is not None:
            g = scr.geometry()
            return ScreenGeometry(g.x(), g.y(), g.width(), g.height(), float(scr.devicePixelRatio() or 1.0))
    except Exception:                                  # pragma: no cover - Qt missing/broken
        pass
    try:
        import ctypes
        u = ctypes.windll.user32
        with _per_monitor_dpi_thread():                # read the REAL (physical) size and DPI
            dpr = u.GetDpiForSystem() / 96.0
            w, h = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
        return ScreenGeometry(0, 0, w / dpr, h / dpr, dpr)
    except Exception:                                  # pragma: no cover - not Windows
        return ScreenGeometry(0, 0, 1920, 1080, 1.0)


class _per_monitor_dpi_thread:
    """Make the CURRENT THREAD per-monitor-v2 DPI aware (restored on exit).

    UIA virtualises coordinates inconsistently for DPI-unaware callers (ElementFromPoint takes
    logical points but BoundingRectangle comes back physical), so all UIA work runs DPI aware.
    In the app Qt already made the whole process per-monitor aware and this is a no-op."""

    def __enter__(self):
        self._old = None
        try:
            import ctypes
            f = ctypes.windll.user32.SetThreadDpiAwarenessContext
            f.restype = ctypes.c_void_p
            f.argtypes = [ctypes.c_void_p]
            self._f = f
            self._old = f(ctypes.c_void_p(-4))         # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
        except Exception:                              # pragma: no cover - pre-1607 Windows / not Windows
            pass
        return self

    def __exit__(self, *exc):
        if self._old:
            import ctypes
            self._f(ctypes.c_void_p(self._old))


# ====================================================================== worker
@dataclass
class _Job:
    x: float
    y: float
    radius: float
    callback: Callable[[Target | None], None]
    deadline: float


def _com_adapter_factory() -> ComUIAAdapter:
    return ComUIAAdapter()


class TargetFinder:
    """UIA target search on a dedicated worker thread (COM lives only there).

    `adapter_factory` is called ON the worker thread (tests pass a fake). `screen` defaults to
    `detect_screen()` evaluated in the constructor, so construct it on the Qt main thread.
    """

    def __init__(self, screen: ScreenGeometry | None = None, timeout_s: float = DEFAULT_TIMEOUT_S,
                 adapter_factory: Callable[[], UIAAdapter] | None = None, own_pid: int | None = None,
                 clock: Callable[[], float] = time.perf_counter, start: bool = True):
        self.screen = screen or detect_screen()
        self.timeout_s = float(timeout_s)
        self._factory = adapter_factory or _com_adapter_factory
        self._own_pid = os.getpid() if own_pid is None else own_pid
        self._clock = clock
        self._q: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self._closed = False
        self._lock = threading.Lock()
        self.error: BaseException | None = None
        self._thread: threading.Thread | None = None
        if self._factory is _com_adapter_factory:
            # Import comtypes HERE (the constructing thread, normally Qt's STA main thread): its import
            # CoInitializes the importing thread as STA, which would stop the worker getting an MTA.
            try:
                import comtypes  # noqa: F401
            except Exception as e:                     # pragma: no cover - not Windows
                self.error = e
        if start:
            self._ensure_thread()

    # ------------------------------------------------------------ public API
    def set_screen(self, screen: ScreenGeometry) -> None:
        self.screen = screen

    def wait_ready(self, timeout: float | None = None) -> bool:
        """Block until the worker has created its UIA object (first run may generate the wrapper)."""
        self._ensure_thread()
        return self._ready.wait(timeout) and self.error is None

    def find_async(self, x: float, y: float, radius: float,
                   callback: Callable[[Target | None], None]) -> None:
        """Queue a search; `callback(Target | None)` runs later ON THE WORKER THREAD (see module doc)."""
        if self._closed:
            self._safe_call(callback, None)
            return
        self._ensure_thread()
        self._q.put(_Job(float(x), float(y), float(radius), callback, self._clock() + self.timeout_s))

    def find(self, x: float, y: float, radius: float) -> Target | None:
        """Blocking search; None if nothing is found or the timeout passes."""
        done = threading.Event()
        box: list = [None]

        def cb(t):
            box[0] = t
            done.set()

        self.find_async(x, y, radius, cb)
        if not done.wait(self.timeout_s + 0.05):
            return None
        return box[0]

    def close(self, timeout: float = 1.0) -> None:
        """Stop the worker; queued requests get None."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            th = self._thread
        self._q.put(None)
        if th is not None and th is not threading.current_thread():
            th.join(timeout)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------ worker
    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is None and not self._closed:
                self._thread = threading.Thread(target=self._run, name="uia-target-finder", daemon=True)
                self._thread.start()

    @staticmethod
    def _safe_call(callback, value) -> None:
        try:
            callback(value)
        except Exception:
            log.exception("TargetFinder callback failed")

    def _run(self) -> None:
        com_inited = False
        adapter = None
        try:
            if self.error is not None:
                raise self.error
            if self._factory is _com_adapter_factory:
                _per_monitor_dpi_thread().__enter__()  # for this worker's whole life (never restored)
                com_inited = _co_initialize()
            adapter = self._factory()
        except BaseException as e:                     # no COM / UIA: every request answers None
            self.error = e
            log.warning("UI Automation unavailable: %s", e)
        finally:
            self._ready.set()
        try:
            while True:
                job = self._q.get()
                if job is None:
                    break
                if self._closed or adapter is None or self._clock() > job.deadline:
                    self._safe_call(job.callback, None)
                    continue
                t0 = self._clock()
                try:
                    res = find_target(adapter, job.x, job.y, job.radius, self.screen,
                                      deadline=job.deadline, clock=self._clock, own_pid=self._own_pid)
                except Exception:
                    log.exception("UIA target search failed")
                    res = None
                log.debug("UIA find (%.0f, %.0f) r=%.0f -> %s in %.0f ms", job.x, job.y, job.radius,
                          res, (self._clock() - t0) * 1000)
                self._safe_call(job.callback, res)
        finally:
            while True:                                # answer anything still queued
                try:
                    job = self._q.get_nowait()
                except queue.Empty:
                    break
                if job is not None:
                    self._safe_call(job.callback, None)
            if adapter is not None and hasattr(adapter, "close"):
                try:
                    adapter.close()
                except Exception:
                    pass
            adapter = None
            if com_inited:
                _co_uninitialize()


def _co_initialize() -> bool:
    """Initialise COM on this thread (MTA, as Microsoft recommends for UIA clients; STA if the thread
    already has one). Returns True if CoUninitialize must be called later."""
    import comtypes
    try:
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
        return True
    except OSError:                                    # RPC_E_CHANGED_MODE: already STA here; fine
        return False


def _co_uninitialize() -> None:
    import gc

    import comtypes
    gc.collect()                                       # release COM pointers before uninitialising
    try:
        comtypes.CoUninitialize()
    except OSError:
        pass
