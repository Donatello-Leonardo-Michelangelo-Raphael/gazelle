"""TC-CLK-*: pairing clicks with the gaze just before them; DPI conversion; local storage.

"""
import numpy as np
import pytest

pytest.importorskip("eyetracker.recording.click_log", reason="click log not implemented yet")
from eyetracker.recording.click_log import ClickCollector, ClickLog, load_clicks, physical_to_logical  # noqa: E402


def test_tc_clk_01_physical_to_logical_125_percent():
    """TC-CLK-01: at 125 % scaling a physical (1920, 1080) click is logical (1536, 864)."""
    assert physical_to_logical(1920, 1080, 0, 0, 1.25) == pytest.approx((1536, 864))
    assert physical_to_logical(960, 540, 0, 0, 1.25) == pytest.approx((768, 432))
    assert physical_to_logical(100, 50, 0, 0, 1.0) == (100, 50)


def test_tc_clk_02_uses_gaze_from_300_to_50_ms_before():
    """TC-CLK-02: only samples 300–50 ms before the click form its label (eyes land before the hand)."""
    c = ClickCollector()
    for i in range(40):                                  # 30 fps for 1.33 s
        t = i / 30
        in_window = 1.30 - 0.300 <= t <= 1.30 - 0.050
        c.add(t, np.array([t]), (1000.0 if in_window else 0.0, 500.0), True)
    s = c.label(1.30, (1000.0, 500.0))
    assert s is not None and 6 <= s.n <= 9               # ~0.25 s × 30 fps
    assert s.pred == pytest.approx((1000.0, 500.0))      # samples outside 300–50 ms before are excluded
    assert s.click == (1000.0, 500.0)


def test_tc_clk_03_unusable_samples_never_label():
    """TC-CLK-03: no-face / eyes-closed samples are skipped; too few samples → None."""
    c = ClickCollector()
    for i in range(30):
        c.add(i / 30, np.zeros(3), (1.0, 1.0), usable=(i % 10 == 0))
    assert c.label(1.0, (5.0, 5.0)) is None


def test_tc_clk_04_buffer_forgets_old_samples():
    """TC-CLK-04: the ring buffer only keeps ~1.5 s."""
    c = ClickCollector(keep_s=1.5)
    for i in range(300):
        c.add(i / 30, np.zeros(2), (0.0, 0.0), True)
    assert len(c._buf) <= 47


def test_tc_clk_05_log_round_trip(tmp_path):
    """TC-CLK-05: ClickLog appends across sessions and loads back (numbers only)."""
    from eyetracker.recording.click_log import ClickSample
    p = tmp_path / "cam__l2cs_clicks.npz"
    for session in (1, 2):
        log = ClickLog(p, session)
        for k in range(3):
            log.add(ClickSample(float(k), (10.0 * k, 20.0), (11.0 * k, 25.0), np.arange(9.0), 8), accepted=k != 1)
        log.flush()
    d = load_clicks(p)
    assert len(d["t"]) == 6 and set(d["session"]) == {1.0, 2.0}
    assert d["features"].shape == (6, 9) and list(d["accepted"][:3]) == [1.0, 0.0, 1.0]


def test_tc_clk_06_blink_frames_never_label():
    """TC-CLK-06: samples whose eye openness is < 60 % of the recent median (blinks the gaze gate holds
    through) are dropped; a window that is mostly blink gives no label at all."""
    c = ClickCollector()
    for i in range(40):
        t = i / 30
        blink = 1.10 <= t <= 1.20                         # 4 blink frames inside the 1.0–1.25 s window
        c.add(t, np.array([t]), (0.0, 900.0) if blink else (1000.0, 500.0), True, ear=0.08 if blink else 0.3)
    s = c.label(1.30, (1000.0, 500.0))
    assert s is not None and s.n <= 5 and s.pred == pytest.approx((1000.0, 500.0))
    c = ClickCollector()
    for i in range(40):
        t = i / 30
        c.add(t, np.array([t]), (1000.0, 500.0), True, ear=0.08 if t >= 0.95 else 0.3)   # eyes closing
    assert c.label(1.30, (1000.0, 500.0)) is None


def test_tc_clk_07_schema_v2_stores_kind_weight_and_n(tmp_path):
    """TC-CLK-07: pointer labels are stored with kind, weight and sample count next to the old fields."""
    from eyetracker.recording.click_log import SCHEMA_VERSION, ClickSample
    from eyetracker.recording.pointer_labels import PointerLabel
    p = tmp_path / "cam__l2cs_clicks.npz"
    log = ClickLog(p, 7)
    log.add(ClickSample(1.0, (10.0, 20.0), (11.0, 25.0), np.arange(9.0), 8), accepted=True)
    log.add(PointerLabel(2.0, (30.0, 40.0), np.arange(9.0), (31.0, 45.0), 12, "move_end", 0.6), accepted=False)
    log.add(PointerLabel(3.0, (50.0, 60.0), np.arange(9.0), (52.0, 66.0), 5, "drag", 0.4), accepted=True)
    log.flush()
    d = load_clicks(p)
    assert d["schema"] == SCHEMA_VERSION == 2
    assert list(d["kind"]) == ["click", "move_end", "drag"]
    assert list(d["weight"]) == pytest.approx([1.0, 0.6, 0.4]) and list(d["n"]) == [8, 12, 5]
    assert list(d["click_x"]) == [10.0, 30.0, 50.0] and list(d["accepted"]) == [1.0, 0.0, 1.0]
    assert set(d["session"]) == {7.0} and d["features"].shape == (3, 9)


def test_tc_clk_08_old_v1_files_still_load_and_upgrade(tmp_path):
    """TC-CLK-08: a v1 clicks file (7 columns, no kinds) loads with its old fields (as clicks, weight 1,
    n unknown), and appending new labels upgrades it in place without losing the old rows."""
    from eyetracker.recording.click_log import ClickSample
    p = tmp_path / "cam__l2cs_clicks.npz"
    old_rows = np.array([[1.0, 10.0, 20.0, 11.0, 25.0, 1.0, 5.0], [2.0, 30.0, 40.0, 33.0, 44.0, 0.0, 5.0]])
    np.savez_compressed(p, rows=old_rows, features=np.zeros((2, 9)),
                        fields=np.array(("t", "click_x", "click_y", "pred_x", "pred_y", "accepted", "session")))
    d = load_clicks(p)
    for name in ("t", "click_x", "click_y", "pred_x", "pred_y", "accepted", "session"):
        assert list(d[name]) == list(old_rows[:, ("t", "click_x", "click_y", "pred_x", "pred_y", "accepted",
                                                  "session").index(name)])
    assert list(d["kind"]) == ["click", "click"] and list(d["weight"]) == [1.0, 1.0] and np.isnan(d["n"]).all()
    assert d["schema"] == 1
    log = ClickLog(p, 6)
    log.add(ClickSample(3.0, (50.0, 60.0), (51.0, 61.0), np.ones(9), 7), accepted=True)
    log.flush()
    d = load_clicks(p)
    assert list(d["t"]) == [1.0, 2.0, 3.0] and list(d["session"]) == [5.0, 5.0, 6.0] and d["schema"] == 2
