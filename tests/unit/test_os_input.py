"""TC-OSI-*: eye-mouse OS input (cursor moves and synthetic clicks via SendInput).

user32 is always a fake here: these tests never move the real cursor or click.
"""
import threading

import pytest

from eyetracker.control import os_input
from eyetracker.recording.click_log import physical_to_logical

L_DOWN, L_UP = os_input.MOUSEEVENTF_LEFTDOWN, os_input.MOUSEEVENTF_LEFTUP
R_DOWN, R_UP = os_input.MOUSEEVENTF_RIGHTDOWN, os_input.MOUSEEVENTF_RIGHTUP
MOVE_ABS = os_input.MOUSEEVENTF_MOVE | os_input.MOUSEEVENTF_ABSOLUTE | os_input.MOUSEEVENTF_VIRTUALDESK


class FakeUser32:
    """Records SendInput batches as lists of (type, flags, dx, dy, extra); virtual desktop 1920x1080 at 0,0."""

    def __init__(self, metrics=None, dct_ms=500, accept=True):
        self.batches: list[list[tuple]] = []
        self.sizes: list[int] = []
        self.metrics = metrics or {76: 0, 77: 0, 78: 1920, 79: 1080}
        self.dct_ms = dct_ms
        self.accept = accept

    def SendInput(self, n, arr, size):
        self.batches.append([(arr[i].type, arr[i].mi.dwFlags, arr[i].mi.dx, arr[i].mi.dy, arr[i].mi.dwExtraInfo)
                             for i in range(n)])
        self.sizes.append(size)
        return n if self.accept else 0

    def GetSystemMetrics(self, idx):
        return self.metrics[idx]

    def GetDoubleClickTime(self):
        return self.dct_ms

    def GetDpiForSystem(self):
        return 120

    def __getattr__(self, name):          # anything else (SetCursorPos, mouse_event, ...) must never be used
        raise AssertionError(f"unexpected user32.{name}")


@pytest.fixture
def fake(monkeypatch):
    f = FakeUser32()
    monkeypatch.setattr(os_input, "user32", f)
    monkeypatch.setattr(os_input, "_screen", (0.0, 0.0, 1.25))
    return f


def flags(batch):
    return [e[1] for e in batch]


def test_tc_osi_01_logical_to_physical_inverts_click_log():
    """TC-OSI-01: logical->physical at DPR 1.25 is the inverse of click_log.physical_to_logical (any screen origin)."""
    assert os_input.logical_to_physical(768, 432, 0, 0, 1.25) == (960, 540)
    assert os_input.logical_to_physical(1535, 863, 0, 0, 1.25) == (1919, 1079)
    for geo in ((0, 0), (1536, 0), (-1229, 100)):
        for x, y in ((10, 20), (700.4, 300.6), (geo[0] + 5, geo[1] + 5)):
            px, py = os_input.logical_to_physical(x, y, *geo, 1.25)
            lx, ly = physical_to_logical(px, py, *geo, 1.25)
            assert abs(lx - x) <= 0.5 and abs(ly - y) <= 0.5


def test_tc_osi_02_move_cursor_converts_and_tags(fake):
    """TC-OSI-02: move_cursor(768, 432) logical -> physical (960, 540) -> one tagged absolute move whose
    normalised coordinates map back to that physical pixel."""
    assert os_input.move_cursor(768, 432) == (960, 540)
    assert len(fake.batches) == 1 and len(fake.batches[0]) == 1
    typ, fl, nx, ny, extra = fake.batches[0][0]
    assert typ == os_input.INPUT_MOUSE and fl == MOVE_ABS and extra == os_input.INJECT_TAG
    assert nx * 1920 // 65536 == 960 and ny * 1080 // 65536 == 540
    assert fake.sizes[0] == os_input.ctypes.sizeof(os_input.INPUT)


@pytest.mark.parametrize("lx,ly", [(0, 0), (1535, 863), (100.2, 700.7), (1000, 5)])
def test_tc_osi_03_normalised_coordinates_round_trip(fake, lx, ly):
    """TC-OSI-03: every target pixel survives the 0..65535 normalisation, including the screen corners."""
    px, py = os_input.move_cursor(lx, ly)
    _, _, nx, ny, _ = fake.batches[-1][0]
    assert 0 <= nx <= 65535 and 0 <= ny <= 65535
    assert nx * 1920 // 65536 == px and ny * 1080 // 65536 == py


def test_tc_osi_04_virtual_desktop_offset(monkeypatch):
    """TC-OSI-04: a second monitor left of the primary shifts the virtual desktop origin; the mapping follows."""
    f = FakeUser32(metrics={76: -1280, 77: 0, 78: 1280 + 1920, 79: 1080})
    monkeypatch.setattr(os_input, "user32", f)
    monkeypatch.setattr(os_input, "_screen", (0.0, 0.0, 1.25))
    px, py = os_input.move_cursor(768, 432)
    _, _, nx, _, _ = f.batches[0][0]
    assert -1280 + nx * 3200 // 65536 == px == 960


def test_tc_osi_05_left_and_right_click_sequences(fake):
    """TC-OSI-05: click() = left down+up in ONE SendInput (no move, so at the current position); right likewise."""
    assert os_input.click() is True
    assert os_input.click("right") is True
    assert [flags(b) for b in fake.batches] == [[L_DOWN, L_UP], [R_DOWN, R_UP]]
    assert all(e[4] == os_input.INJECT_TAG and e[2] == 0 and e[3] == 0 for b in fake.batches for e in b)
    with pytest.raises(ValueError):
        os_input.click("middle")


def test_tc_osi_06_double_click_is_atomic(fake):
    """TC-OSI-06: double_click() = down, up, down, up in a single SendInput: same position, ~0 ms apart."""
    assert os_input.double_click() is True
    assert [flags(b) for b in fake.batches] == [[L_DOWN, L_UP, L_DOWN, L_UP]]
    assert all(not (e[1] & os_input.MOUSEEVENTF_MOVE) and e[4] == os_input.INJECT_TAG for e in fake.batches[0])


def test_tc_osi_07_double_click_gap_stays_inside_double_click_time(fake, monkeypatch):
    """TC-OSI-07: with a gap, two batches separated by min(gap, GetDoubleClickTime / 3)."""
    slept = []
    monkeypatch.setattr(os_input.time, "sleep", slept.append)
    fake.dct_ms = 300
    os_input.double_click(gap_s=1.0)
    assert [flags(b) for b in fake.batches] == [[L_DOWN, L_UP], [L_DOWN, L_UP]]
    assert slept == [pytest.approx(0.1)] and slept[0] < fake.dct_ms / 1000
    os_input.double_click(gap_s=0.02)
    assert slept[-1] == pytest.approx(0.02)


def test_tc_osi_08_blocked_injection_reports_false(monkeypatch):
    """TC-OSI-08: SendInput inserting fewer events (UIPI, elevated window) -> False, no exception."""
    f = FakeUser32(accept=False)
    monkeypatch.setattr(os_input, "user32", f)
    assert os_input.click() is False
    assert os_input.double_click() is False


def test_tc_osi_09_default_dpr_is_system_dpi(monkeypatch):
    """TC-OSI-09: before set_screen, the DPR comes from GetDpiForSystem (120 dpi -> 1.25); set_screen overrides it."""
    f = FakeUser32()
    monkeypatch.setattr(os_input, "user32", f)
    monkeypatch.setattr(os_input, "_screen", (0.0, 0.0, None))
    assert os_input.move_cursor(768, 432) == (960, 540)
    os_input.set_screen(0, 0, 1.5)
    assert os_input.move_cursor(100, 100) == (150, 150)
    os_input.set_screen(0, 0, 1.0)
    assert os_input.move_cursor(100, 100) == (100, 100)


def test_tc_osi_10_thread_safe_batches_never_interleave(fake):
    """TC-OSI-10: concurrent double clicks from several threads arrive as whole 4-event batches."""
    def work():
        for _ in range(50):
            os_input.double_click()
            os_input.move_cursor(10, 10)
    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(fake.batches) == 400
    assert all(flags(b) in ([L_DOWN, L_UP, L_DOWN, L_UP], [MOVE_ABS]) for b in fake.batches)


def test_tc_osi_11_input_struct_matches_windows_layout():
    """TC-OSI-11: sizeof(INPUT) is what SendInput expects (40 bytes on 64-bit, 28 on 32-bit)."""
    expected = 40 if os_input.ctypes.sizeof(os_input.ctypes.c_void_p) == 8 else 28
    assert os_input.ctypes.sizeof(os_input.INPUT) == expected
