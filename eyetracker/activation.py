"""Ctrl + wiggle turns tracking on, Esc turns it off, Ctrl+Shift+A toggles eye-mouse mode.

"""
from __future__ import annotations

import logging
import time
from collections import deque
from enum import Enum
from typing import Callable

log = logging.getLogger(__name__)


class ActivationEvent(Enum):
    ACTIVATE = "activate"
    DEACTIVATE = "deactivate"
    EYE_MOUSE_TOGGLE = "eye_mouse_toggle"     # Ctrl+Shift+A pressed (the app decides what it means)


class WiggleDetector:
    """Recognises a quick horizontal left-right shake of the mouse while Ctrl is held."""

    def __init__(self, min_reversals: int = 3, min_px: float = 25,
                 window_ms: float = 700, cooldown_ms: float = 1000):
        self.min_reversals = min_reversals
        self.min_px = min_px
        self.window_ms = window_ms
        self.cooldown_ms = cooldown_ms
        self._ctrl = False
        self._last_fire = -float("inf")
        self.reset()

    def reset(self) -> None:
        self._anchor: float | None = None   # extreme x of the current swing
        self._direction = 0                 # +1 right, -1 left, 0 = no swing yet
        self._reversals: deque[float] = deque()

    def set_ctrl(self, pressed: bool, t_ms: float) -> None:
        if pressed == self._ctrl:
            return  # key auto-repeat
        self._ctrl = pressed
        self.reset()

    def on_mouse_move(self, x: float, y: float, t_ms: float) -> bool:
        if not self._ctrl:
            return False
        if t_ms - self._last_fire < self.cooldown_ms:
            self.reset()
            return False
        if self._anchor is None:
            self._anchor = x
            return False

        dx = x - self._anchor
        sign = (dx > 0) - (dx < 0)
        if sign == 0:
            return False
        if self._direction != 0 and sign == self._direction:
            self._anchor = x                 # swing continues to a new extreme
            return False
        if abs(dx) < self.min_px:
            return False                     # jitter
        if self._direction == 0:
            self._direction, self._anchor = sign, x
            return False

        # a genuine reversal
        self._direction, self._anchor = sign, x
        self._reversals.append(t_ms)
        while self._reversals and t_ms - self._reversals[0] > self.window_ms:
            self._reversals.popleft()
        if len(self._reversals) >= self.min_reversals:
            self._last_fire = t_ms
            self.reset()
            return True
        return False


class ActivationController:
    """Turns raw key/mouse events into ACTIVATE / DEACTIVATE / EYE_MOUSE_TOGGLE events (pure logic, no Qt).

    Keys are the names from `GlobalInputListener._key_name`: "ctrl", "shift", "esc", "a" or anything else.
    Ctrl+Shift+A fires EYE_MOUSE_TOGGLE once per press of A (auto-repeat of A is ignored), whatever the
    tracking state; it changes nothing about the wiggle detector or Esc.
    """

    HOTKEY = "a"                          # with Ctrl + Shift held

    def __init__(self, detector: WiggleDetector, on_event: Callable[[ActivationEvent], None]):
        self._detector = detector
        self._on_event = on_event
        self._active = False
        self._ctrl = False
        self._shift = False
        self._hotkey_down = False         # A is held (its auto-repeat presses are ignored)

    @property
    def active(self) -> bool:
        return self._active

    @property
    def detector(self) -> WiggleDetector:
        return self._detector

    def set_active(self, active: bool) -> None:
        self._active = active

    def key_down(self, key: str, t_ms: float) -> None:
        if key == "ctrl":
            self._ctrl = True
            self._detector.set_ctrl(True, t_ms)
        elif key == "shift":
            self._shift = True
        elif key == self.HOTKEY:
            repeat, self._hotkey_down = self._hotkey_down, True
            if not repeat and self._ctrl and self._shift:
                self._on_event(ActivationEvent.EYE_MOUSE_TOGGLE)
        elif key == "esc" and self._active:
            self._active = False
            self._on_event(ActivationEvent.DEACTIVATE)

    def key_up(self, key: str, t_ms: float) -> None:
        if key == "ctrl":
            self._ctrl = False
            self._detector.set_ctrl(False, t_ms)
        elif key == "shift":
            self._shift = False
        elif key == self.HOTKEY:
            self._hotkey_down = False

    def mouse_move(self, x: float, y: float, t_ms: float) -> None:
        if self._detector.on_mouse_move(x, y, t_ms) and not self._active:
            self._active = True
            self._on_event(ActivationEvent.ACTIVATE)


# --------------------------------------------------------------------------- pynput adapter
try:
    from PySide6.QtCore import QObject, Signal
except ImportError:  # pragma: no cover - Qt is a hard dependency of the app
    QObject = object  # type: ignore[assignment,misc]
    Signal = None  # type: ignore[assignment]


class GlobalInputListener(QObject):  # type: ignore[misc]
    """Listens to the global keyboard/mouse (never swallows input) and emits Qt signals.

    The pynput callbacks run on pynput's own threads; they only update the tiny
    ActivationController and emit queued signals, so the system mouse never lags.

    The hooks are listen-only: Ctrl+Shift+A also reaches the focused app (it is rarely bound there).

    Injected mouse events (Windows' LLMHF_INJECTED flag, which pynput passes as `injected`; this
    includes the eye-mouse's own `control.os_input` moves and clicks, tagged INJECT_TAG) are dropped
    entirely: they never feed the wiggle detector, `clicked`, `left_button`, `pointer_moved` or
    `real_mouse_moved`, so synthetic clicks can't pollute click learning. Events without the flag
    (or from a pynput that doesn't pass it) count as real.
    """

    if Signal is not None:
        activated = Signal()
        deactivated = Signal()
        escape_pressed = Signal()
        clicked = Signal(float, float, float)      # physical x, y, time.monotonic() (left button press)
        # pointer-label feed; emitted only while pointer_events_enabled:
        pointer_moved = Signal(float, float, float)    # physical x, y, time.monotonic()
        left_button = Signal(bool, float)              # pressed?, time.monotonic()
        key_activity = Signal(float)                   # time.monotonic() ONLY: which key is never reported
        eye_mouse_toggle = Signal()                    # Ctrl+Shift+A pressed (once per press, not on repeats)
        # the user moved the PHYSICAL mouse (never injected moves); throttled to one per
        # real_mouse_interval_s; emitted while real_mouse_events_enabled (default on), whatever the state:
        real_mouse_moved = Signal(float, float, float)  # physical x, y, time.monotonic()

    def __init__(self, detector: WiggleDetector, parent=None):
        super().__init__(parent)
        self.controller = ActivationController(detector, self._emit)
        self._kb = None
        self._mouse = None
        self.pointer_events_enabled = False        # the app turns this on while it learns from the pointer
        self.real_mouse_events_enabled = True      # real_mouse_moved feed (eye-mouse pauses latching on it)
        self.real_mouse_interval_s = 0.05          # at most ~20 real_mouse_moved per second
        self._last_real_move = -float("inf")

    # called from pynput threads
    def _emit(self, event: ActivationEvent) -> None:
        if event is ActivationEvent.ACTIVATE:
            self.activated.emit()
        elif event is ActivationEvent.EYE_MOUSE_TOGGLE:
            self.eye_mouse_toggle.emit()
        else:
            self.deactivated.emit()

    @staticmethod
    def _key_name(key) -> str:
        from pynput import keyboard
        if key is None:
            return "other"
        if key in (keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r):
            return "ctrl"
        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            return "shift"
        if key == keyboard.Key.esc:
            return "esc"
        # the A key: by virtual-key code (with Ctrl held, Windows may report the char as "\x01")
        if getattr(key, "vk", None) == 0x41 or getattr(key, "char", None) in ("a", "A", "\x01"):
            return "a"
        return "other"

    def _on_press(self, key) -> None:
        name = self._key_name(key)
        if name == "esc":
            self.escape_pressed.emit()
        now = time.monotonic()
        self.controller.key_down(name, now * 1000.0)
        if self.pointer_events_enabled:
            self.key_activity.emit(now)            # typing flag for the pointer labeler (no key identity)

    def _on_release(self, key) -> None:
        self.controller.key_up(self._key_name(key), time.monotonic() * 1000.0)

    # pynput 1.8 passes a 5th/3rd `injected` argument when the callback accepts it
    def _on_move(self, x, y, injected: bool = False) -> None:
        if injected:
            return                                 # synthetic (e.g. our own eye-mouse cursor move)
        now = time.monotonic()
        self.controller.mouse_move(float(x), float(y), now * 1000.0)
        if self.pointer_events_enabled:
            self.pointer_moved.emit(float(x), float(y), now)
        if self.real_mouse_events_enabled and now - self._last_real_move >= self.real_mouse_interval_s:
            self._last_real_move = now
            self.real_mouse_moved.emit(float(x), float(y), now)

    def _on_click(self, x, y, button, pressed, injected: bool = False) -> None:
        from pynput import mouse
        if injected or button != mouse.Button.left:
            return                                 # injected: our own eye-mouse clicks never teach the model
        now = time.monotonic()
        if self.pointer_events_enabled:
            self.left_button.emit(bool(pressed), now)
        if pressed:
            self.clicked.emit(float(x), float(y), now)

    def start(self) -> None:
        from pynput import keyboard, mouse
        self._kb = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._mouse = mouse.Listener(on_move=self._on_move, on_click=self._on_click)
        self._kb.daemon = True
        self._mouse.daemon = True
        self._kb.start()
        self._mouse.start()
        log.info("Global input listener started")

    def stop(self) -> None:
        for listener in (self._kb, self._mouse):
            if listener is not None:
                listener.stop()
        self._kb = self._mouse = None

    def set_active(self, active: bool) -> None:
        self.controller.set_active(active)
