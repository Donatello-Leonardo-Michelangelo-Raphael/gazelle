"""Moving the system cursor and synthesising clicks (Windows, ctypes `user32.SendInput`).

Used by eye-mouse mode. Every event we inject carries ``dwExtraInfo = INJECT_TAG``. Windows also sets
``LLMHF_INJECTED`` on it, and that flag is what `activation.GlobalInputListener` uses to keep our own
moves and clicks out of click learning, pointer labels and the "real mouse moved" signal.

Coordinates: callers pass Qt **logical** px (the overlay / gaze space). They are converted to the
**physical** px Windows uses with the screen geometry and devicePixelRatio given to `set_screen`
(the inverse of `recording.click_log.physical_to_logical`). Until `set_screen` is called, the
geometry is (0, 0) and the DPR is the system DPI / 96.

This assumes a DPI-aware process (Qt 6 makes the app per-monitor DPI aware), so `GetSystemMetrics`
reports the virtual desktop in physical px.

Thread-safe (one lock around every injection); no Qt.
"""
from __future__ import annotations

import ctypes
import logging
import math
import sys
import threading
import time
from ctypes import wintypes

log = logging.getLogger(__name__)

INJECT_TAG = 0x45594D53          # "EYMS": marks every event this module injects (MOUSEINPUT.dwExtraInfo)

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN = 76, 77, 78, 79

_BUTTON_FLAGS = {
    "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
    "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
}

ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):      # only here so the union (and INPUT) has the size Windows expects
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


# --------------------------------------------------------------------------- user32 access
user32 = None                    # loaded lazily; tests replace it with a fake (never touch the real one)
_lock = threading.RLock()
_screen: tuple[float, float, float | None] = (0.0, 0.0, None)    # geo_x, geo_y (logical), dpr (None = auto)


def _lib():
    global user32
    if user32 is None:
        if sys.platform != "win32":                       # pragma: no cover - Windows-only feature
            raise OSError("os_input needs Windows (user32)")
        lib = ctypes.WinDLL("user32", use_last_error=True)
        lib.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
        lib.SendInput.restype = wintypes.UINT
        lib.GetSystemMetrics.argtypes = (ctypes.c_int,)
        lib.GetSystemMetrics.restype = ctypes.c_int
        lib.GetDoubleClickTime.restype = wintypes.UINT
        user32 = lib
    return user32


# --------------------------------------------------------------------------- DPI
def set_screen(geo_x: float, geo_y: float, dpr: float) -> None:
    """The Qt screen the logical coordinates belong to: its geometry origin and devicePixelRatio."""
    global _screen
    with _lock:
        _screen = (float(geo_x), float(geo_y), float(dpr) if dpr else None)


def _dpr() -> float:
    dpr = _screen[2]
    if dpr:
        return dpr
    try:
        return max(1.0, float(_lib().GetDpiForSystem()) / 96.0)
    except Exception:  # noqa: BLE001 - old Windows / fake without it
        return 1.0


def logical_to_physical(x: float, y: float, geo_x: float, geo_y: float, dpr: float) -> tuple[int, int]:
    """Inverse of `recording.click_log.physical_to_logical`: Qt logical px → Windows physical px."""
    dpr = dpr or 1.0
    return (int(round(geo_x * dpr + (x - geo_x) * dpr)),
            int(round(geo_y * dpr + (y - geo_y) * dpr)))


def _to_physical(x: float, y: float) -> tuple[int, int]:
    return logical_to_physical(x, y, _screen[0], _screen[1], _dpr())


# --------------------------------------------------------------------------- injection
def _mouse_input(flags: int, dx: int = 0, dy: int = 0) -> INPUT:
    inp = INPUT(type=INPUT_MOUSE)
    inp.mi = MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=INJECT_TAG)
    return inp


def _send(inputs: list[INPUT]) -> bool:
    arr = (INPUT * len(inputs))(*inputs)
    sent = _lib().SendInput(len(inputs), arr, ctypes.sizeof(INPUT))
    if sent != len(inputs):
        # UIPI: Windows silently refuses input into windows of a higher integrity level (elevated apps)
        log.warning("SendInput injected %s of %d events (blocked, e.g. by an elevated window?)",
                    sent, len(inputs))
        return False
    return True


def _normalised(px: int, py: int) -> tuple[int, int]:
    """Physical px → SendInput absolute coordinates (0..65535 over the virtual desktop), pixel centre."""
    lib = _lib()
    vx, vy = lib.GetSystemMetrics(SM_XVIRTUALSCREEN), lib.GetSystemMetrics(SM_YVIRTUALSCREEN)
    vw = max(1, lib.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    vh = max(1, lib.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    nx = int(math.floor((px - vx + 0.5) * 65536 / vw))
    ny = int(math.floor((py - vy + 0.5) * 65536 / vh))
    return min(max(nx, 0), 65535), min(max(ny, 0), 65535)


def move_cursor(x: float, y: float) -> tuple[int, int]:
    """Move the system cursor to logical (x, y). Returns the physical target. One tagged SendInput."""
    with _lock:
        px, py = _to_physical(x, y)
        nx, ny = _normalised(px, py)
        _send([_mouse_input(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, nx, ny)])
        return px, py


def click(button: str = "left") -> bool:
    """Press and release `button` ("left" | "right") at the current cursor position."""
    down, up = _flags(button)
    with _lock:
        return _send([_mouse_input(down), _mouse_input(up)])


def double_click(gap_s: float = 0.0) -> bool:
    """Two left clicks at the current cursor position, well inside GetDoubleClickTime().

    gap_s = 0 sends all four events in one SendInput call (atomic: nothing can move the cursor between
    them). A positive gap is capped at a third of the double-click time so it always counts as double.
    """
    down, up = _flags("left")
    with _lock:
        if gap_s <= 0:
            return _send([_mouse_input(down), _mouse_input(up), _mouse_input(down), _mouse_input(up)])
        gap = min(gap_s, double_click_time_s() / 3.0)
        ok = _send([_mouse_input(down), _mouse_input(up)])
        time.sleep(gap)
        return _send([_mouse_input(down), _mouse_input(up)]) and ok


def double_click_time_s() -> float:
    try:
        ms = int(_lib().GetDoubleClickTime())
    except Exception:  # noqa: BLE001
        ms = 0
    return (ms if ms > 0 else 500) / 1000.0


def _flags(button: str) -> tuple[int, int]:
    try:
        return _BUTTON_FLAGS[button]
    except KeyError:
        raise ValueError(f"button must be 'left' or 'right', not {button!r}") from None
