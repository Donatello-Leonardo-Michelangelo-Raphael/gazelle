"""TC-ACT-*: Ctrl + wiggle turns tracking on, Esc turns it off.

"""
import pytest

activation = pytest.importorskip("eyetracker.activation", reason="eyetracker.activation not implemented yet")
from eyetracker.activation import ActivationController, ActivationEvent, WiggleDetector  # noqa: E402

from helpers.synthetic import wiggle_moves  # noqa: E402


# ----------------------------------------------------------------------------- helpers
class Harness:
    """ActivationController + a list of the events it emitted (delegates everything else)."""

    def __init__(self, **detector_kwargs):
        self.events: list[ActivationEvent] = []
        self.controller = ActivationController(WiggleDetector(**detector_kwargs), self.events.append)

    def __getattr__(self, name):
        return getattr(self.controller, name)


@pytest.fixture
def ctl():
    return Harness()


def feed(controller, moves):
    for x, y, t in moves:
        controller.mouse_move(x, y, t)


def ctrl_wiggle(controller, t0=0.0, **kw):
    moves = wiggle_moves(t0=t0, **kw)
    controller.key_down("ctrl", t0)
    feed(controller, moves)
    controller.key_up("ctrl", moves[-1][2] + 10)
    return moves[-1][2]


# ----------------------------------------------------------------------------- WiggleDetector
class TestWiggleDetector:
    def test_tc_act_01_ctrl_plus_quick_wiggle_fires_once(self):
        """TC-ACT-01: Ctrl held + 4 brisk 60-px swings -> detector fires exactly once."""
        d = WiggleDetector()
        d.set_ctrl(True, 0)
        fired = [d.on_mouse_move(x, y, t) for x, y, t in wiggle_moves()]
        assert fired.count(True) == 1

    def test_tc_act_02_wiggle_without_ctrl_never_fires(self):
        """TC-ACT-02: the same wiggle without Ctrl is normal mouse use -> no trigger."""
        d = WiggleDetector()
        assert not any(d.on_mouse_move(x, y, t) for x, y, t in wiggle_moves(swings=8))

    def test_tc_act_03_slow_back_and_forth_does_not_fire(self):
        """TC-ACT-03: swings spread over > window_ms (slow, deliberate drag) -> no trigger."""
        d = WiggleDetector()
        d.set_ctrl(True, 0)
        moves = wiggle_moves(step_ms=150)  # each swing 450 ms; reversals span ~900 ms
        assert not any(d.on_mouse_move(x, y, t) for x, y, t in moves)

    def test_tc_act_04_single_long_swipe_does_not_fire(self):
        """TC-ACT-04: one long swipe (e.g. Ctrl+drag to copy) has no reversals."""
        d = WiggleDetector()
        d.set_ctrl(True, 0)
        moves = [(500 + 20 * i, 500, 10 * i) for i in range(1, 40)]
        assert not any(d.on_mouse_move(x, y, t) for x, y, t in moves)

    def test_tc_act_05_small_jitter_is_ignored(self):
        """TC-ACT-05: hand tremor (swings < min_px) never counts as a reversal."""
        d = WiggleDetector()
        d.set_ctrl(True, 0)
        moves = wiggle_moves(swings=12, amplitude=10)
        assert not any(d.on_mouse_move(x, y, t) for x, y, t in moves)

    def test_tc_act_06_vertical_wiggle_is_ignored(self):
        """TC-ACT-06: only horizontal shaking counts."""
        d = WiggleDetector()
        d.set_ctrl(True, 0)
        moves = wiggle_moves(axis="y", swings=6)
        assert not any(d.on_mouse_move(x, y, t) for x, y, t in moves)

    def test_tc_act_07_cooldown_blocks_immediate_second_trigger(self):
        """TC-ACT-07: a 2nd wiggle within cooldown_ms is ignored; after cooldown it fires again."""
        d = WiggleDetector(cooldown_ms=1000)
        d.set_ctrl(True, 0)
        first = wiggle_moves(t0=0)
        assert [d.on_mouse_move(*m) for m in first].count(True) == 1
        t_end = first[-1][2]
        too_soon = wiggle_moves(t0=t_end + 50, x0=first[-1][0])
        assert not any(d.on_mouse_move(*m) for m in too_soon)
        later = wiggle_moves(t0=t_end + 1500, x0=too_soon[-1][0])
        assert [d.on_mouse_move(*m) for m in later].count(True) == 1

    def test_tc_act_10_releasing_ctrl_mid_wiggle_resets_history(self):
        """TC-ACT-10: 2 reversals, release Ctrl, press again, 1 more reversal -> no trigger."""
        d = WiggleDetector()
        d.set_ctrl(True, 0)
        part1 = wiggle_moves(t0=0, swings=3)          # 2 reversals
        assert not any(d.on_mouse_move(*m) for m in part1)
        d.set_ctrl(False, part1[-1][2] + 5)
        d.set_ctrl(True, part1[-1][2] + 10)
        part2 = wiggle_moves(t0=part1[-1][2] + 10, swings=2, x0=part1[-1][0])  # direction + 1 reversal
        assert not any(d.on_mouse_move(*m) for m in part2)

    def test_tc_act_11_thresholds_are_configurable(self):
        """TC-ACT-11: min_reversals=2 fires with only 3 swings; default (3) does not."""
        moves = wiggle_moves(swings=3)
        lenient = WiggleDetector(min_reversals=2)
        lenient.set_ctrl(True, 0)
        assert any(lenient.on_mouse_move(*m) for m in moves)
        strict = WiggleDetector()
        strict.set_ctrl(True, 0)
        assert not any(strict.on_mouse_move(*m) for m in moves)

    @pytest.mark.parametrize("amplitude,expected", [(24, False), (40, True)])
    def test_tc_act_14_min_px_boundary(self, amplitude, expected):
        """TC-ACT-14: swings just under min_px (25) don't count, comfortably above do."""
        d = WiggleDetector(min_px=25)
        d.set_ctrl(True, 0)
        moves = wiggle_moves(amplitude=amplitude, swings=5)
        assert any(d.on_mouse_move(*m) for m in moves) is expected


# ----------------------------------------------------------------------------- ActivationController
class TestActivationController:
    def test_tc_act_01b_controller_emits_activate(self, ctl):
        """TC-ACT-01: controller turns the wiggle into an ACTIVATE event and becomes active."""
        ctrl_wiggle(ctl)
        assert ctl.events == [ActivationEvent.ACTIVATE]
        assert ctl.active is True

    def test_tc_act_08_esc_deactivates_only_when_active(self, ctl):
        """TC-ACT-08: Esc while idle -> nothing; Esc while active -> DEACTIVATE."""
        ctl.key_down("esc", 0)
        assert ctl.events == []
        t = ctrl_wiggle(ctl, t0=100)
        ctl.key_down("esc", t + 100)
        assert ctl.events == [ActivationEvent.ACTIVATE, ActivationEvent.DEACTIVATE]
        assert ctl.active is False

    def test_tc_act_09_wiggle_while_active_is_ignored(self, ctl):
        """TC-ACT-09: a second Ctrl+wiggle while already tracking emits nothing new."""
        t = ctrl_wiggle(ctl, t0=0)
        ctrl_wiggle(ctl, t0=t + 2000)
        assert ctl.events == [ActivationEvent.ACTIVATE]

    def test_tc_act_12_set_active_syncs_with_tray(self, ctl):
        """TC-ACT-12: tray 'Stop' calls set_active(False); the next wiggle activates again."""
        t = ctrl_wiggle(ctl, t0=0)
        ctl.set_active(False)
        ctrl_wiggle(ctl, t0=t + 2000)
        assert ctl.events == [ActivationEvent.ACTIVATE, ActivationEvent.ACTIVATE]

    def test_tc_act_13_other_keys_are_ignored(self, ctl):
        """TC-ACT-13: shift/alt/letters neither activate nor deactivate, and don't act as Ctrl."""
        for key in ("shift", "alt", "a", "space"):
            ctl.key_down(key, 0)
        feed(ctl, wiggle_moves(swings=6))
        assert ctl.events == []

    def test_tc_act_15_esc_cancels_then_wiggle_restarts(self, ctl):
        """TC-ACT-15: full cycle on -> off -> on works repeatedly."""
        t = 0.0
        for _ in range(3):
            t = ctrl_wiggle(ctl, t0=t) + 1500
            ctl.key_down("esc", t)
            ctl.key_up("esc", t + 10)
            t += 100
        assert ctl.events == [ActivationEvent.ACTIVATE, ActivationEvent.DEACTIVATE] * 3


# ----------------------------------------------------------------------------- pointer-label feed
def test_tc_act_16_pointer_feed_is_opt_in_and_never_reveals_keys(qapp):
    """TC-ACT-16: the listener's pointer feed (moves, left button, key ACTIVITY) is silent until enabled;
    the key signal carries only a timestamp; the wiggle/Esc/click behaviour is unchanged."""
    pytest.importorskip("pynput")
    from pynput import keyboard, mouse

    from eyetracker.activation import GlobalInputListener
    lst = GlobalInputListener(WiggleDetector())
    got = {"move": [], "button": [], "key": [], "click": [], "esc": 0}
    lst.pointer_moved.connect(lambda x, y, t: got["move"].append((x, y, t)))
    lst.left_button.connect(lambda p, t: got["button"].append((p, t)))
    lst.key_activity.connect(lambda *a: got["key"].append(a))
    lst.clicked.connect(lambda x, y, t: got["click"].append((x, y)))
    lst.escape_pressed.connect(lambda: got.__setitem__("esc", got["esc"] + 1))

    lst._on_move(10, 20)
    lst._on_press(keyboard.KeyCode.from_char("a"))
    lst._on_click(10, 20, mouse.Button.left, True)
    assert got["move"] == [] and got["key"] == [] and got["button"] == []      # opt-in: off by default
    assert got["click"] == [(10.0, 20.0)]

    lst.pointer_events_enabled = True
    lst._on_move(30, 40)
    lst._on_press(keyboard.KeyCode.from_char("a"))
    lst._on_press(keyboard.Key.esc)
    lst._on_click(30, 40, mouse.Button.left, True)
    lst._on_click(30, 40, mouse.Button.left, False)
    lst._on_click(30, 40, mouse.Button.right, True)
    assert [m[:2] for m in got["move"]] == [(30.0, 40.0)]
    assert len(got["key"]) == 2 and all(len(a) == 1 and isinstance(a[0], float) for a in got["key"])
    assert [b[0] for b in got["button"]] == [True, False]                      # left button only
    assert got["click"] == [(10.0, 20.0), (30.0, 40.0)] and got["esc"] == 1    # clicks: presses only


# ----------------------------------------------------------------------------- Ctrl+Shift+A (eye-mouse toggle)
TOGGLE = ActivationEvent.EYE_MOUSE_TOGGLE


class TestEyeMouseHotkey:
    def test_tc_act_17_ctrl_shift_a_emits_toggle_once(self, ctl):
        """TC-ACT-17: Ctrl+Shift+A -> exactly one EYE_MOUSE_TOGGLE (either modifier order)."""
        ctl.key_down("ctrl", 0)
        ctl.key_down("shift", 1)
        ctl.key_down("a", 2)
        ctl.key_up("a", 3)
        ctl.key_up("shift", 4)
        ctl.key_up("ctrl", 5)
        ctl.key_down("shift", 10)
        ctl.key_down("ctrl", 11)
        ctl.key_down("a", 12)
        assert ctl.events == [TOGGLE, TOGGLE]

    def test_tc_act_18_partial_combos_do_nothing(self, ctl):
        """TC-ACT-18: Ctrl+A, Shift+A, plain A and Ctrl+Shift+other emit nothing."""
        ctl.key_down("ctrl", 0); ctl.key_down("a", 1); ctl.key_up("a", 2); ctl.key_up("ctrl", 3)
        ctl.key_down("shift", 4); ctl.key_down("a", 5); ctl.key_up("a", 6); ctl.key_up("shift", 7)
        ctl.key_down("a", 8); ctl.key_up("a", 9)
        ctl.key_down("ctrl", 10); ctl.key_down("shift", 11); ctl.key_down("other", 12)
        assert ctl.events == []

    def test_tc_act_19_auto_repeat_is_ignored(self, ctl):
        """TC-ACT-19: holding A (auto-repeat presses) toggles once; releasing and pressing again toggles again."""
        ctl.key_down("ctrl", 0)
        ctl.key_down("shift", 0)
        for t in range(1, 30):
            ctl.key_down("ctrl", t); ctl.key_down("shift", t); ctl.key_down("a", t)   # all keys repeat
        assert ctl.events == [TOGGLE]
        ctl.key_up("a", 40)
        ctl.key_down("a", 50)
        assert ctl.events == [TOGGLE, TOGGLE]

    def test_tc_act_20_a_held_before_modifiers_does_not_fire(self, ctl):
        """TC-ACT-20: A already held when Ctrl+Shift go down is a repeat, not a fresh press."""
        ctl.key_down("a", 0)
        ctl.key_down("ctrl", 1); ctl.key_down("shift", 2)
        ctl.key_down("a", 3)
        assert ctl.events == []

    def test_tc_act_21_hotkey_does_not_disturb_wiggle_or_esc(self, ctl):
        """TC-ACT-21: Ctrl+Shift+A then a wiggle (Ctrl still held) activates; Esc still deactivates."""
        ctl.key_down("ctrl", 0)
        ctl.key_down("shift", 1)
        ctl.key_down("a", 2)
        ctl.key_up("a", 3)
        ctl.key_up("shift", 4)
        feed(ctl, wiggle_moves(t0=10))
        assert ctl.events == [TOGGLE, ActivationEvent.ACTIVATE] and ctl.active
        ctl.key_down("esc", 2000)
        assert ctl.events[-1] is ActivationEvent.DEACTIVATE and not ctl.active
        ctl.key_up("ctrl", 2001)
        ctl.key_down("shift", 2002); ctl.key_down("a", 2003)                   # Ctrl released: no toggle
        assert ctl.events.count(TOGGLE) == 1


# ----------------------------------------------------------------------------- GlobalInputListener: hotkey + injected events
@pytest.fixture
def listener(qapp):
    pytest.importorskip("pynput")
    from eyetracker.activation import GlobalInputListener
    lst = GlobalInputListener(WiggleDetector())
    got = {"move": [], "button": [], "click": [], "real": [], "toggle": 0, "act": 0, "esc": 0}
    lst.pointer_moved.connect(lambda x, y, t: got["move"].append((x, y)))
    lst.left_button.connect(lambda p, t: got["button"].append(p))
    lst.clicked.connect(lambda x, y, t: got["click"].append((x, y)))
    lst.real_mouse_moved.connect(lambda x, y, t: got["real"].append((x, y, t)))
    lst.eye_mouse_toggle.connect(lambda: got.__setitem__("toggle", got["toggle"] + 1))
    lst.activated.connect(lambda: got.__setitem__("act", got["act"] + 1))
    lst.escape_pressed.connect(lambda: got.__setitem__("esc", got["esc"] + 1))
    lst.got = got
    return lst


def test_tc_act_22_listener_ctrl_shift_a_signal(listener):
    """TC-ACT-22: real pynput keys -> eye_mouse_toggle once per press; A recognised by vk or by the Ctrl char."""
    from pynput import keyboard
    K = keyboard.Key
    a_vk = keyboard.KeyCode.from_vk(0x41)
    a_ctrl_char = keyboard.KeyCode(char="\x01")
    listener._on_press(K.ctrl_l)
    listener._on_press(K.shift)
    listener._on_press(a_vk)
    listener._on_press(a_vk)                     # auto-repeat
    listener._on_release(a_vk)
    listener._on_press(a_ctrl_char)
    listener._on_release(a_ctrl_char)
    listener._on_release(K.shift)
    listener._on_press(keyboard.KeyCode.from_char("a"))            # Ctrl+A only
    listener._on_press(None)                                       # pynput can't translate a key
    assert listener.got["toggle"] == 2
    listener._on_press(K.esc)
    assert listener.got["esc"] == 1                                # Esc unchanged


def test_tc_act_23_injected_clicks_and_moves_never_reach_learning(listener):
    """TC-ACT-23: injected (synthetic) moves/clicks are dropped from clicked, left_button, pointer_moved and
    real_mouse_moved; real ones (and ones without the flag) still arrive."""
    from pynput import mouse
    listener.pointer_events_enabled = True
    listener.real_mouse_interval_s = 0.0
    listener._on_move(5, 6, True)
    listener._on_click(5, 6, mouse.Button.left, True, True)
    listener._on_click(5, 6, mouse.Button.left, False, True)
    assert listener.got["move"] == [] and listener.got["click"] == [] and listener.got["button"] == []
    assert listener.got["real"] == []
    listener._on_move(7, 8, False)
    listener._on_click(7, 8, mouse.Button.left, True, False)
    listener._on_click(7, 8, mouse.Button.left, False)             # pynput without `injected`: real
    listener._on_move(9, 10)
    assert listener.got["move"] == [(7.0, 8.0), (9.0, 10.0)]
    assert listener.got["click"] == [(7.0, 8.0)] and listener.got["button"] == [True, False]
    assert [r[:2] for r in listener.got["real"]] == [(7.0, 8.0), (9.0, 10.0)]


def test_tc_act_24_real_mouse_moved_without_pointer_feed_and_throttled(listener, monkeypatch):
    """TC-ACT-24: real_mouse_moved works with pointer_events_enabled off, is throttled, and can be disabled."""
    import eyetracker.activation as act
    clock = {"t": 100.0}
    monkeypatch.setattr(act.time, "monotonic", lambda: clock["t"])
    assert listener.pointer_events_enabled is False
    for i in range(10):                         # 10 moves within 45 ms -> one signal
        clock["t"] = 100.0 + 0.005 * i
        listener._on_move(i, 0)
    clock["t"] = 100.06
    listener._on_move(50, 0)
    assert [r[0] for r in listener.got["real"]] == [0.0, 50.0]
    assert listener.got["move"] == []
    listener.real_mouse_events_enabled = False
    clock["t"] = 101.0
    listener._on_move(60, 0)
    assert len(listener.got["real"]) == 2


def test_tc_act_25_injected_moves_cannot_wiggle(listener):
    """TC-ACT-25: an injected Ctrl+wiggle (synthetic cursor moves) never activates; a real one does."""
    from pynput import keyboard
    listener._on_press(keyboard.Key.ctrl)
    moves = wiggle_moves()
    for x, y, t in moves:
        listener._on_move(x, y, True)
    assert listener.got["act"] == 0
    # real moves: drive the controller directly with the synthetic timeline (listener uses wall time)
    for x, y, t in moves:
        listener.controller.mouse_move(x, y, t)
    assert listener.got["act"] == 1


def test_tc_act_26_pynput_passes_injected_to_our_callbacks(qapp):
    """TC-ACT-26: pynput 1.8's arg-count wrapper hands `injected` to _on_move/_on_click (and not to _on_press)."""
    pytest.importorskip("pynput")
    from pynput._util import AbstractListener

    from eyetracker.activation import GlobalInputListener
    lst = GlobalInputListener(WiggleDetector())
    assert AbstractListener._wrap(None, lst._on_move, 3) == lst._on_move
    assert AbstractListener._wrap(None, lst._on_click, 5) == lst._on_click
