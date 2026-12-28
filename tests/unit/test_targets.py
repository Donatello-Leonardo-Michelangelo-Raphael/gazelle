"""TargetFinder logic (control/targets.py) over a fake UIA tree: no COM needed.

The one real-UIA test is opt-in:  pytest -m uia   (read-only; never moves the cursor or clicks).
"""
from __future__ import annotations

import threading
import time

import pytest

from eyetracker.control import targets as T
from eyetracker.control.targets import ElementInfo, ScreenGeometry, TargetFinder, find_target

OWN_PID = 4242
OTHER_PID = 1000
SCREEN = ScreenGeometry(0, 0, 1536, 864, 1.25)            # a laptop screen: logical px, DPR 1.25


class Node:
    """A fake UIA element; rect is given in LOGICAL px and stored physical (× dpr) like real UIA."""
    _n = 0

    def __init__(self, control_type, rect, name="", parent=None, patterns=(), pid=OTHER_PID, dpr=1.25):
        Node._n += 1
        self.key = (Node._n,)
        self.control_type, self.name, self.parent, self.pid = control_type, name, parent, pid
        self.patterns = frozenset(patterns)
        self.rect_phys = tuple(v * dpr for v in rect)
        self.children: list[Node] = []
        if parent is not None:
            parent.children.append(self)


class FakeUIA:
    """element_at returns the deepest node whose (physical) rect contains the point, last child on top."""

    def __init__(self, root: Node, clock=None, cost_s=0.0):
        self.root = root
        self.calls = {"element_at": 0, "parent": 0, "info": 0}
        self.points: list[tuple[int, int]] = []
        self.clock, self.cost_s = clock, cost_s

    def _tick(self, kind):
        self.calls[kind] += 1
        if self.clock is not None:
            self.clock.t += self.cost_s

    def element_at(self, px, py):
        self._tick("element_at")
        self.points.append((px, py))

        def hit(n):
            l, t, r, b = n.rect_phys
            if not (l <= px < r and t <= py < b):
                return None
            for c in reversed(n.children):
                h = hit(c)
                if h is not None:
                    return h
            return n
        return hit(self.root)

    def parent(self, el):
        self._tick("parent")
        return el.parent

    def info(self, el):
        self._tick("info")
        return ElementInfo(key=el.key, control_type=el.control_type, name=el.name, rect=el.rect_phys,
                           pid=el.pid, patterns=el.patterns)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def desktop():
    root = Node("Pane", (0, 0, 1536, 864), "Desktop 1")
    folder = Node("List", (0, 0, 1536, 864), "Desktop", parent=root)
    return root, folder


def find(tree, x, y, r=40, **kw):
    kw.setdefault("own_pid", OWN_PID)
    return find_target(FakeUIA(tree), x, y, r, SCREEN, **kw)


# ------------------------------------------------------------------ ancestor walking
def test_walks_up_from_icon_label_to_listitem():
    root, folder = desktop()
    item = Node("ListItem", (0, 100, 75, 170), "gazelle", parent=folder, patterns=("Invoke", "SelectionItem"))
    Node("Image", (20, 105, 55, 140), parent=item)
    Node("Text", (0, 140, 75, 170), "gazelle", parent=item)
    t = find(root, 37, 120)
    assert t is not None and t.control_type == "ListItem" and t.name == "gazelle"
    assert t.rect == (0, 100, 75, 170) and t.center == (38, 135)


def test_pattern_makes_custom_element_clickable_but_only_if_small():
    root, _ = desktop()
    small = Node("Group", (500, 500, 600, 540), "card", parent=root, patterns=("Invoke",))
    Node("Text", (510, 505, 590, 535), parent=small)
    assert find(root, 550, 520).name == "card"
    root2, _ = desktop()
    big = Node("Group", (300, 80, 900, 230), "message bubble", parent=root2, patterns=("Invoke",))
    Node("Text", (310, 90, 890, 220), parent=big)
    assert find(root2, 550, 150) is None                  # Chromium-style Invoke on a big container


def test_non_clickable_chain_gives_none():
    root, _ = desktop()
    g = Node("Group", (100, 100, 400, 300), parent=root)
    Node("Text", (120, 120, 380, 140), "label", parent=g)
    assert find(root, 200, 130) is None


# ------------------------------------------------------------------ rejection rules
@pytest.mark.parametrize("ctype", ["Pane", "Window", "Document"])
def test_rejects_pane_window_document_even_with_patterns(ctype):
    root, _ = desktop()
    Node(ctype, (100, 100, 200, 150), "x", parent=root, patterns=("Invoke",))
    assert find(root, 150, 125) is None


def test_rejects_more_than_a_quarter_of_the_screen():
    root, _ = desktop()
    Node("Button", (0, 0, 1000, 500), "huge", parent=root)   # 500k px² > 1536·864/4
    assert find(root, 500, 250) is None
    root2, _ = desktop()
    Node("Button", (0, 0, 700, 400), "big but ok", parent=root2)
    assert find(root2, 350, 200).name == "big but ok"


def test_ignores_our_own_overlay():
    root, _ = desktop()
    Node("Button", (100, 100, 200, 150), "behind", parent=root)
    Node("Button", (0, 0, 1536, 864), "overlay", parent=root, pid=OWN_PID)   # topmost, ours
    assert find(root, 150, 125) is None


def test_rect_is_clipped_to_screen_so_centre_is_visible():
    root, _ = desktop()
    Node("DataItem", (1400, 800, 1700, 1100), "cell", parent=root)
    t = find(root, 1450, 840)
    assert t.rect == (1400, 800, 1536, 864) and t.center == (1468, 832)


def test_candidate_farther_than_radius_is_dropped():
    root, _ = desktop()
    parent = Node("DataItem", (900, 50, 1000, 60), "stale rect", parent=root)
    Node("Text", (1300, 540, 1350, 580), parent=parent)    # child hit far from parent's (stale) rect
    assert find(root, 1320, 560, r=60) is None


# ------------------------------------------------------------------ nearest choice
def test_picks_rect_nearest_the_gaze():
    root, _ = desktop()
    Node("Button", (100, 100, 140, 140), "left", parent=root)       # 30 px from (170, 120)
    Node("Button", (180, 100, 220, 140), "right", parent=root)      # 10 px
    t = find(root, 170, 120, r=40)
    assert t.name == "right" and t.center == (200, 120)


def test_inside_wins_and_short_circuits():
    root, _ = desktop()
    Node("Button", (100, 100, 140, 140), "here", parent=root)
    Node("Button", (145, 100, 185, 140), "near", parent=root)
    ua = FakeUIA(root)
    t = find_target(ua, 120, 120, 40, SCREEN, own_pid=OWN_PID)
    assert t.name == "here"
    assert ua.calls["element_at"] == 1                     # gaze hit contains the gaze: stop at once


def test_nothing_within_radius():
    root, _ = desktop()
    Node("Button", (100, 100, 140, 140), "far", parent=root)
    assert find(root, 400, 400, r=40) is None


def test_probe_points_and_offscreen_points_skipped():
    pts = T.probe_points(100, 100, 40)
    assert len(pts) == 17 and pts[0] == (100, 100)
    assert pts[1] == pytest.approx((120, 100)) and pts[9] == pytest.approx((140, 100))
    root, _ = desktop()
    ua = FakeUIA(root)
    find_target(ua, 5, 5, 40, SCREEN, own_pid=OWN_PID)     # top-left corner: many probes off screen
    assert all(0 <= px < 1536 * 1.25 and 0 <= py < 864 * 1.25 for px, py in ua.points)
    assert len(ua.points) < 17


# ------------------------------------------------------------------ DPI conversion
def test_probe_points_are_sent_in_physical_px():
    root, _ = desktop()
    ua = FakeUIA(root)
    find_target(ua, 800, 400, 40, SCREEN, own_pid=OWN_PID)
    assert ua.points[0] == (1000, 500)                     # 800·1.25, 400·1.25


def test_screen_geometry_conversions_with_offset_origin():
    g = ScreenGeometry(100, 50, 800, 600, 1.5)
    px = g.to_physical(300, 250)
    assert px == (450, 375)
    assert g.rect_to_logical((450, 375, 600, 450)) == pytest.approx((300, 250, 400, 300))
    assert ScreenGeometry(0, 0, 10, 10, 0).to_physical(3, 4) == (3, 4)   # dpr 0 → 1


def test_returned_rect_and_centre_are_logical():
    root, _ = desktop()
    Node("Button", (1000, 820, 1040, 860), "taskbar app", parent=root)
    t = find(root, 1020, 840)
    assert t.rect == (1000, 820, 1040, 860) and t.center == (1020, 840)


# ------------------------------------------------------------------ timeout
def test_timeout_returns_none():
    root, _ = desktop()
    Node("Button", (100, 100, 140, 140), "b", parent=root)
    clock = FakeClock()
    ua = FakeUIA(root, clock=clock, cost_s=0.02)           # 20 ms per UIA call
    assert find_target(ua, 300, 300, 40, SCREEN, deadline=0.15, clock=clock, own_pid=OWN_PID) is None
    clock.t = 0.0
    ua2 = FakeUIA(root, clock=clock, cost_s=0.001)
    assert find_target(ua2, 150, 120, 40, SCREEN, deadline=0.15, clock=clock, own_pid=OWN_PID).name == "b"


def test_memo_avoids_rewalking_the_same_element():
    root, folder = desktop()
    item = Node("ListItem", (100, 100, 300, 140), "wide item", parent=folder)
    ua = FakeUIA(root)
    find_target(ua, 200, 60, 40, SCREEN, own_pid=OWN_PID)  # several probes hit the item / desktop
    assert ua.calls["parent"] <= 4


# ------------------------------------------------------------------ worker thread
def make_finder(root, **kw):
    return TargetFinder(screen=SCREEN, adapter_factory=lambda: FakeUIA(root), own_pid=OWN_PID, **kw)


def test_finder_find_and_async_callback_on_worker_thread():
    root, _ = desktop()
    Node("Button", (100, 100, 140, 140), "b", parent=root)
    f = make_finder(root, timeout_s=1.0)
    try:
        assert f.wait_ready(2)
        assert f.find(120, 120, 40).name == "b"
        got, threads, done = [], [], threading.Event()

        def cb(t):
            got.append(t)
            threads.append(threading.current_thread())
            done.set()
        f.find_async(120, 120, 40, cb)
        assert done.wait(2)
        assert got[0].name == "b" and threads[0] is not threading.main_thread()
    finally:
        f.close()


def test_finder_timeout_and_stale_jobs_get_none():
    root, _ = desktop()
    Node("Button", (100, 100, 140, 140), "b", parent=root)

    class Slow(FakeUIA):
        def element_at(self, px, py):
            time.sleep(0.1)
            return super().element_at(px, py)
    f = TargetFinder(screen=SCREEN, adapter_factory=lambda: Slow(root), own_pid=OWN_PID, timeout_s=0.05)
    try:
        f.wait_ready(2)
        t0 = time.perf_counter()
        assert f.find(300, 300, 40) is None
        assert time.perf_counter() - t0 < 0.5
        results, done = [], threading.Event()
        for _ in range(3):                                  # queued behind the slow one → stale → None
            f.find_async(120, 120, 40, lambda t: (results.append(t), len(results) == 3 and done.set()))
        assert done.wait(3)
        assert results == [None, None, None]
    finally:
        f.close()


def test_finder_close_answers_none_and_factory_error_is_reported():
    root, _ = desktop()
    f = make_finder(root)
    f.close()
    got = []
    f.find_async(1, 1, 40, got.append)
    assert got == [None]

    def boom():
        raise RuntimeError("no UIA")
    g = TargetFinder(screen=SCREEN, adapter_factory=boom, own_pid=OWN_PID)
    try:
        assert g.wait_ready(2) is False and isinstance(g.error, RuntimeError)
        assert g.find(10, 10, 40) is None
    finally:
        g.close()


def test_callback_exception_does_not_kill_worker():
    root, _ = desktop()
    Node("Button", (100, 100, 140, 140), "b", parent=root)
    f = make_finder(root, timeout_s=1.0)
    try:
        f.find_async(120, 120, 40, lambda t: 1 / 0)
        assert f.find(120, 120, 40).name == "b"
    finally:
        f.close()


# ------------------------------------------------------------------ real UIA (opt-in)
@pytest.mark.uia
def test_real_uia_taskbar_is_found(request):
    if "uia" not in request.config.option.markexpr or "not uia" in request.config.option.markexpr:
        pytest.skip("opt-in: pytest -m uia")
    pytest.importorskip("comtypes")
    f = TargetFinder(timeout_s=0.5)
    try:
        assert f.wait_ready(15), f.error
        s = f.screen
        hits = [f.find(s.x + s.w * fx, s.y + s.h - 20, 40) for fx in (0.4, 0.45, 0.5, 0.55, 0.6)]
        found = [h for h in hits if h is not None]
        assert found, "no taskbar button found along the bottom row"
        for h in found:
            l, t, r, b = h.rect
            assert l <= h.center[0] <= r and t <= h.center[1] <= b
    finally:
        f.close()
