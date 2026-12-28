"""TC-LIT-*: hard-light check (eyetracker/lighting.py).

"""
import numpy as np
import pytest

from eyetracker.lighting import BLOTCH_HARD, EDGE_HARD, SIZE, LightMonitor, LightStats, measure_light, measure_region


def _face(kind: str, seed: int = 0) -> np.ndarray:
    """96×96 'face region': skin with a little texture, two dark eyes, and the given light."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    img = np.full((SIZE, SIZE), 150.0, np.float32) + rng.normal(0, 3, (SIZE, SIZE))
    for cx in (30, 66):
        img[(xx - cx) ** 2 + ((yy - 30) * 2) ** 2 < 60] = 60
    if kind == "soft":                     # gentle gradient from one side: fine
        img *= 0.65 + 0.5 * xx / SIZE
    elif kind == "sun":                    # a sharp-edged shaft of sun across the face, the rest in shade
        img *= np.where(np.abs(xx - 0.4 * yy - 30) < 14, 1.5, 0.5)
    return np.clip(img, 0, 255).astype(np.float32)


def test_tc_lit_01_soft_light_is_fine_and_sun_is_hard():
    """TC-LIT-01: an even face and a soft side gradient aren't flagged; a sharp shadow + sunlit patch is."""
    for kind in ("even", "soft"):
        st = measure_region(_face(kind))
        assert not st.hard, (kind, st)
    st = measure_region(_face("sun"))
    assert st.edge >= EDGE_HARD and st.blotch >= BLOTCH_HARD and st.hard


def test_tc_lit_02_measure_light_needs_a_face():
    """TC-LIT-02: no landmarks, too few, or a tiny face → None (the monitor keeps its state)."""
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert measure_light(frame, None) is None
    assert measure_light(frame, np.zeros((10, 3))) is None
    tiny = np.full((478, 3), 0.5)
    tiny[:, 0] += np.linspace(0, 0.01, 478)
    assert measure_light(frame, tiny) is None


def test_tc_lit_03_monitor_hysteresis():
    """TC-LIT-03: the warning turns on only after ≥ 7 of the last 9 checks are hard (≈ 3 s), ignores
    no-face gaps, and turns off only when ≤ 2 of 9 are hard (no flicker on a passing cloud)."""
    hard, soft = LightStats(2.0, 0.5, 120), LightStats(0.8, 0.2, 140)
    m = LightMonitor()
    for _ in range(6):
        assert m.update(hard) is False
    assert m.update(None) is False
    for _ in range(3):
        m.update(hard)
    assert m.hard
    for _ in range(5):
        assert m.update(soft) is True          # 4 hard of the last 9 still: stays on
    for _ in range(2):
        m.update(soft)
    assert m.update(soft) is False
    m.reset()
    assert not m.hard and m.last is None


@pytest.mark.parametrize("kind,hard", [("even", False), ("sun", True)])
def test_tc_lit_04_full_frame_with_landmarks(kind, hard):
    """TC-LIT-04: measure_light crops brows-to-jaw from the full frame using the landmarks."""
    import cv2
    frame = np.zeros((720, 1280, 3), np.uint8)
    face = cv2.resize(_face(kind), (300, 300)).astype(np.uint8)
    frame[200:500, 500:800] = face[..., None]
    lm = np.zeros((478, 3))
    lm[:, 0] = np.linspace(500, 800, 478) / 1280
    lm[:, 1] = 350 / 720
    lm[67, 1] = lm[297, 1] = 200 / 720
    lm[207, 1] = lm[427, 1] = 500 / 720
    assert measure_light(frame, lm).hard is hard
