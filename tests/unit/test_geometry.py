"""TC-GEO-*: screen rectangle maths, visual angle, edge-arrow placement.

"""
import math

import numpy as np
import pytest

geometry = pytest.importorskip("eyetracker.geometry", reason="eyetracker.geometry not implemented yet")
from eyetracker.geometry import ScreenRect, edge_point, px_per_degree, px_to_degrees  # noqa: E402

W, H = 1920, 1080


@pytest.fixture
def scr():
    return ScreenRect(0, 0, W, H)


def test_tc_geo_01_center_and_contains(scr):
    """TC-GEO-01: centre is (960, 540); contains() respects edges and margins."""
    assert scr.center == (960.0, 540.0)
    assert scr.contains(0, 0) and scr.contains(W - 1, H - 1)
    assert not scr.contains(-1, 10)
    assert scr.contains(-50, 10, margin=100)       # positive margin grows the rect
    assert not scr.contains(50, 10, margin=-100)   # negative margin shrinks it


def test_tc_geo_02_offset_screen():
    """TC-GEO-02: a primary screen not at the origin (e.g. right of a laptop panel)."""
    s = ScreenRect(1920, 0, 2560, 1440)
    assert s.center == (1920 + 1280.0, 720.0)
    assert s.contains(2000, 100) and not s.contains(100, 100)


def test_tc_geo_03_normalize(scr):
    """TC-GEO-03: normalize maps the screen to [0,1]^2 (and beyond when outside)."""
    assert scr.normalize(0, 0) == (0.0, 0.0)
    assert scr.normalize(W, H) == (1.0, 1.0)
    assert scr.normalize(-W / 2, H / 2) == (-0.5, 0.5)


def test_tc_geo_04_outside_distance(scr):
    """TC-GEO-04: 0 inside; distance in px beyond the nearest edge outside."""
    assert scr.outside_distance(500, 500) == 0
    assert scr.outside_distance(-100, 500) == pytest.approx(100)
    assert scr.outside_distance(W + 30, H + 40) == pytest.approx(50)  # corner: Euclidean


def test_tc_geo_05_px_per_degree_known_value():
    """TC-GEO-05: 1920 px over 34.5 cm at 60 cm -> ≈ 58.3 px per degree."""
    ppd = px_per_degree(1920, 34.5, 60.0)
    expected = (1920 / 34.5) * 2 * 60.0 * math.tan(math.radians(0.5))
    assert ppd == pytest.approx(expected, rel=1e-3)
    assert ppd == pytest.approx(58.3, abs=0.5)


def test_tc_geo_06_px_to_degrees_inverse(scr):
    """TC-GEO-06: px_to_degrees(px_per_degree) ≈ 1° and scales ~linearly for small angles."""
    ppd = px_per_degree(1920, 34.5, 60.0)
    assert px_to_degrees(ppd, 1920, 34.5, 60.0) == pytest.approx(1.0, rel=1e-2)
    assert px_to_degrees(3 * ppd, 1920, 34.5, 60.0) == pytest.approx(3.0, rel=2e-2)
    assert px_to_degrees(0, 1920, 34.5, 60.0) == 0


@pytest.mark.parametrize("direction,expected_xy,expected_angle", [
    ((1, 0), (W - 24, H / 2), 0.0),
    ((-1, 0), (24, H / 2), math.pi),
    ((0, 1), (W / 2, H - 24), math.pi / 2),
    ((0, -1), (W / 2, 24), -math.pi / 2),
])
def test_tc_geo_07_edge_point_cardinal_directions(scr, direction, expected_xy, expected_angle):
    """TC-GEO-07: arrows for left/right/up/down sit centred on that edge, 24 px inside."""
    x, y, ang = edge_point(scr, direction, inset=24)
    assert (x, y) == pytest.approx(expected_xy, abs=0.5)
    assert math.cos(ang) == pytest.approx(math.cos(expected_angle), abs=1e-6)
    assert math.sin(ang) == pytest.approx(math.sin(expected_angle), abs=1e-6)


def test_tc_geo_08_diagonal_hits_nearest_edge(scr):
    """TC-GEO-08: on a 16:9 screen a 45° up-left direction hits the TOP edge first."""
    d = (-1 / math.sqrt(2), -1 / math.sqrt(2))
    x, y, _ = edge_point(scr, d, inset=24)
    assert y == pytest.approx(24, abs=0.5)
    assert 24 <= x < W / 2


def test_tc_geo_09_edge_point_always_inside_screen(scr):
    """TC-GEO-09: for 360 random directions the arrow is always fully on screen."""
    rng = np.random.default_rng(0)
    for a in rng.uniform(-math.pi, math.pi, 360):
        x, y, _ = edge_point(scr, (math.cos(a), math.sin(a)), inset=24)
        assert 24 - 1e-6 <= x <= W - 24 + 1e-6
        assert 24 - 1e-6 <= y <= H - 24 + 1e-6


def test_tc_geo_10_unnormalised_direction_accepted(scr):
    """TC-GEO-10: (5, 0) behaves exactly like (1, 0)."""
    assert edge_point(scr, (5, 0)) == pytest.approx(edge_point(scr, (1, 0)))
