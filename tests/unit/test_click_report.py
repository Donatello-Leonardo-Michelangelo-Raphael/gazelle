"""TC-RPT-*: the click-learning feasibility report's maths (online replay with no peeking)."""
import numpy as np
import pytest

pytest.importorskip("eyetracker.tools.click_report", reason="click report not implemented yet")
from eyetracker.tools.click_report import agreement, region_bias, replay  # noqa: E402

W, H, PPD = 1536, 864, 46.8


def data(n=80, blind=0.2, seed=0):
    rng = np.random.default_rng(seed)
    T = np.column_stack([rng.uniform(50, W - 50, n), rng.uniform(50, H - 50, n)])
    P = T - np.array([0, 140]) + rng.normal(0, 25, (n, 2))
    nb = int(blind * n)
    idx = rng.choice(n, nb, replace=False)
    P[idx] = np.column_stack([rng.uniform(0, W, nb), rng.uniform(0, H, nb)])
    return P, T, np.arange(n) * 15.0


def test_tc_rpt_01_replay_shows_gain_without_peeking():
    """TC-RPT-01: online correction (learned from earlier clicks only) beats no correction clearly."""
    P, T, t = data()
    r = replay(P, T, t, W, H, PPD)
    assert r.after_px < 0.5 * r.before_px
    assert 0.6 < r.accepted_frac < 1.0                    # blind clicks were gated


def test_tc_rpt_02_no_gain_when_there_is_no_bias():
    """TC-RPT-02: with unbiased gaze the report must not invent a big gain."""
    rng = np.random.default_rng(1)
    T = np.column_stack([rng.uniform(50, W - 50, 60), rng.uniform(50, H - 50, 60)])
    P = T + rng.normal(0, 25, (60, 2))
    r = replay(P, T, np.arange(60.0), W, H, PPD)
    assert abs(r.after_px - r.before_px) < 0.25 * r.before_px


def test_tc_rpt_03_agreement_and_region_bias():
    """TC-RPT-03: agreement shares are fractions; region bias recovers the vertical offset."""
    P, T, _ = data(blind=0.0)
    a = agreement(P, T, PPD)
    assert 0 <= a["within_2deg"] <= a["within_4deg"] <= a["within_6deg"] <= 1
    rb = region_bias(P, T, W, H)
    assert np.nanmedian(rb[..., 1]) == pytest.approx(140, abs=25)


def test_tc_rpt_04_label_summary_by_kind():
    """TC-RPT-04: labels are summarised per kind (count, accepted share, weight, median error px/°),
    and files without kinds (schema v1) count as clicks."""
    from eyetracker.tools.click_report import label_summary
    n = 10
    d = {"t": np.arange(3 * n, dtype=float), "pred_x": np.full(3 * n, 500.0), "pred_y": np.full(3 * n, 400.0),
         "click_x": np.r_[np.full(n, 500.0), np.full(n, 500.0), np.full(n, 500.0)],
         "click_y": np.r_[np.full(n, 447.0), np.full(n, 494.0), np.full(n, 400.0 + 4 * 46.8)],
         "accepted": np.r_[np.ones(n), np.ones(n), np.zeros(n)],
         "kind": np.array(["click"] * n + ["move_end"] * n + ["slow"] * n),
         "weight": np.r_[np.ones(n), np.full(n, 0.6), np.full(n, 0.3)]}
    d["pred_x"][0] = np.nan                                     # unusable rows are ignored
    s = label_summary(d, 47.0)
    assert list(s) == ["click", "move_end", "slow"]
    assert s["click"]["count"] == n - 1 and s["click"]["median_deg"] == pytest.approx(1.0)
    assert s["move_end"]["median_px"] == pytest.approx(94.0) and s["move_end"]["weight"] == pytest.approx(0.6)
    assert s["slow"]["accepted_frac"] == 0.0 and np.isnan(s["slow"]["median_accepted_deg"])
    legacy = {k: v[:n] for k, v in d.items() if k not in ("kind", "weight")}
    assert list(label_summary(legacy, 47.0)) == ["click"]
