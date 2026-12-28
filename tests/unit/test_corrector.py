"""TC-COR-*: GazeCorrector, learning gaze corrections from clicks (you look where you click).

"""
import numpy as np
import pytest

pytest.importorskip("eyetracker.model.corrector", reason="corrector not implemented yet")
from eyetracker.model.corrector import GazeCorrector  # noqa: E402

W, H, PPD = 1536, 864, 46.8


def clicks(n, offset=(0, 140), noise=20, seed=0, blind=0.0, t0=0.0, dt=10.0):
    rng = np.random.default_rng(seed)
    T = np.column_stack([rng.uniform(50, W - 50, n), rng.uniform(50, H - 50, n)])
    P = T - np.asarray(offset) + rng.normal(0, noise, (n, 2))
    nb = int(blind * n)
    idx = rng.choice(n, nb, replace=False)
    P[idx] = np.column_stack([rng.uniform(0, W, nb), rng.uniform(0, H, nb)])     # clicks made without looking
    return P, T, t0 + np.arange(n) * dt


def test_tc_cor_01_identity_before_data():
    """TC-COR-01: with no clicks the correction does nothing."""
    c = GazeCorrector(W, H, PPD)
    assert c.apply(100.0, 200.0) == (100.0, 200.0) and c.n_accepted == 0


def test_tc_cor_02_recovers_offset():
    """TC-COR-02: a consistent 140 px vertical offset (like the real one) is learned from ~10 clicks."""
    c = GazeCorrector(W, H, PPD)
    P, T, t = clicks(10)
    for p, tg, ti in zip(P, T, t):
        c.add(tuple(p), tuple(tg), ti)
    assert c.offset == pytest.approx([0, 140], abs=20)
    err_before = np.mean(np.linalg.norm(T - P, axis=1))
    err_after = np.mean([np.hypot(*(np.array(c.apply(*p)) - tg)) for p, tg in zip(P, T)])
    assert err_after < 0.3 * err_before


def test_tc_cor_03_blind_clicks_rejected():
    """TC-COR-03: 20 % of clicks made without looking are gated out and don't spoil the offset."""
    c = GazeCorrector(W, H, PPD)
    P, T, t = clicks(60, blind=0.2, seed=1)
    acc = [c.add(tuple(p), tuple(tg), ti) for p, tg, ti in zip(P, T, t)]
    assert np.mean(acc[12:]) < 0.95                       # some rejected
    assert c.offset == pytest.approx([0, 140], abs=25) or c.affine is not None
    P2, T2, _ = clicks(40, seed=9)
    err = np.mean([np.hypot(*(np.array(c.apply(*p)) - tg)) for p, tg in zip(P2, T2)])
    assert err < 60


def test_tc_cor_04_follows_drift():
    """TC-COR-04: when the offset changes (you sat differently), time decay lets it follow."""
    c = GazeCorrector(W, H, PPD, half_life_s=120)
    for P, T, t in (clicks(20, offset=(0, 140), seed=2, t0=0), clicks(20, offset=(-80, 40), seed=3, t0=1200)):
        for p, tg, ti in zip(P, T, t):
            c.add(tuple(p), tuple(tg), ti)
    x, y = c.apply(500.0, 400.0)
    assert (x - 500, y - 400) == pytest.approx((-80, 40), abs=30)


def test_tc_cor_05_no_feedback_lock_in():
    """TC-COR-05: starting far off (8° offset) it still accepts clicks during warm-up and converges."""
    c = GazeCorrector(W, H, PPD)
    P, T, t = clicks(15, offset=(0, 8 * PPD), noise=15, seed=4)
    acc = [c.add(tuple(p), tuple(tg), ti) for p, tg, ti in zip(P, T, t)]
    assert sum(acc) >= 12
    assert c.offset[1] == pytest.approx(8 * PPD, abs=30)


def test_tc_cor_06_affine_after_enough_spread_clicks():
    """TC-COR-06: with ≥ 15 clicks over ≥ 3 regions an affine correction fixes a scale error too."""
    rng = np.random.default_rng(5)
    T = np.column_stack([rng.uniform(50, W - 50, 40), rng.uniform(50, H - 50, 40)])
    P = np.column_stack([T[:, 0], 432 + (T[:, 1] - 432) * 0.7 - 60]) + rng.normal(0, 10, (40, 2))  # squashed + shifted
    c = GazeCorrector(W, H, PPD)
    for i, (p, tg) in enumerate(zip(P, T)):
        c.add(tuple(p), tuple(tg), i * 5.0)
    assert c.affine is not None
    err = np.mean([np.hypot(*(np.array(c.apply(*p)) - tg)) for p, tg in zip(P, T)])
    assert err < 30


def test_tc_cor_07_calibration_clicks_leave_one_out():
    """TC-COR-07: from_calibration_clicks sets the base offset and gives an honest leave-one-out score."""
    P, T, _ = clicks(9, seed=6)
    c, raw, loo = GazeCorrector.from_calibration_clicks(P, T, W, H, PPD)
    assert raw == pytest.approx(140, abs=25) and loo < 45
    assert c.base_offset == pytest.approx([0, 140], abs=20)


def test_tc_cor_08_would_accept_is_the_gate_without_learning():
    """TC-COR-08: would_accept() gives exactly add()'s gate decision (10° from raw while warming up, then
    6° from the corrected point) and never changes the corrector (used to screen pointer labels)."""
    c = GazeCorrector(W, H, PPD)
    assert c.would_accept((500, 400), (500, 400 + 9 * PPD)) and not c.would_accept((500, 400), (500, 400 + 11 * PPD))
    assert c.n_accepted == 0 and not c.pairs
    P, T, _ = clicks(8)
    for p, t in zip(P, T):
        expect = c.would_accept(tuple(p), tuple(t))
        assert c.add(tuple(p), tuple(t), 0.0) == expect
    # after warm-up the gate is 6° around the CORRECTED point (offset ≈ (0, 140))
    assert c.would_accept((500, 400), (500, 540 + 5 * PPD)) and not c.would_accept((500, 400), (500, 540 + 7 * PPD))


# --------------------------------------------------------------------------- re-anchoring
def test_tc_cor_09_anchor_applies_before_clicks_and_resets_them():
    """TC-COR-09: a re-anchor maps raw output per axis (scale + offset) before the click correction;
    installing one drops learned clicks and the calibration offset; clicks then learn on top of it."""
    c = GazeCorrector(W, H, PPD)
    c.set_base((0.0, 140.0))
    c.add((500.0, 300.0), (500.0, 440.0), 0.0)
    c.set_anchor(np.array([[1.5, -100.0], [0.5, 200.0]]), {"kind": "anchor"})
    assert c.pairs == [] and list(c.offset) == [0.0, 0.0] and list(c.base_offset) == [0.0, 0.0]
    assert c.apply(200.0, 100.0) == pytest.approx((200.0, 250.0))
    assert c.anchor_info["kind"] == "anchor"
    for k in range(5):                                         # clicks 30 px right of the anchored point
        c.add((200.0, 100.0), (230.0, 250.0), 1.0 + k)
    assert c.pairs[0].pred == pytest.approx((200.0, 250.0))     # stored on top of the anchor
    assert c.apply(200.0, 100.0) == pytest.approx((230.0, 250.0), abs=1.0)
    c.set_anchor(None)
    assert c.apply(10.0, 20.0) == (10.0, 20.0)


def test_tc_cor_10_fit_anchor_recovers_scale_and_offset():
    """TC-COR-10: fit_anchor recovers a per-axis gain/offset error from 9 dots (with noise); < 3 dots →
    offset only; a wild scale is clamped; the leave-one-out score is honest (≥ the in-sample error)."""
    from eyetracker.model.corrector import anchor_loo_error, apply_anchor, fit_anchor
    rng = np.random.default_rng(3)
    T = np.array([(x, y) for y in (150, 430, 710) for x in (200, 770, 1340)], float)
    P = np.column_stack([(T[:, 0] - 60) / 1.6, (T[:, 1] + 90) / 0.7]) + rng.normal(0, 8, (9, 2))
    A = fit_anchor(P, T, W, H)
    assert A[0, 0] == pytest.approx(1.6, abs=0.1) and A[1, 0] == pytest.approx(0.7, abs=0.1)
    err = np.linalg.norm(apply_anchor(A, P) - T, axis=1).mean()
    assert err < 20.0
    loo = anchor_loo_error(P, T, W, H)
    assert err <= loo < 40.0
    A2 = fit_anchor(P[:2], T[:2], W, H)
    assert A2[0, 0] == 1.0 and A2[1, 0] == 1.0
    flat = np.column_stack([np.full(9, 700.0) + rng.normal(0, 1, 9), T[:, 1]])   # no x spread at all
    assert 0.4 <= fit_anchor(flat, T, W, H)[0, 0] <= 2.5


def test_tc_cor_11_old_pickled_corrector_without_anchor_field():
    """TC-COR-11: a corrector pickled before re-anchoring existed (no `anchor` attribute) still works."""
    import pickle
    c = GazeCorrector(W, H, PPD)
    c.set_base((5.0, 7.0))
    state = dict(vars(c))
    state.pop("anchor")
    state.pop("anchor_info")
    old = GazeCorrector.__new__(GazeCorrector)
    old.__dict__.update(state)
    old = pickle.loads(pickle.dumps(old))
    assert old.apply(100.0, 100.0) == pytest.approx((105.0, 107.0))
    assert old.add((100.0, 100.0), (105.0, 107.0), 0.0)


def test_tc_cor_12_clicks_missing_the_same_way_suggest_a_move():
    """TC-COR-12: when most recent clicks are refused by the gate and all miss in the same direction, the
    corrector reports the mean miss (you or the camera moved); scattered refusals (blind clicks) or
    accepted clicks don't."""
    import numpy as np
    from eyetracker.model.corrector import GazeCorrector
    c = GazeCorrector(1536, 864, px_per_deg=46.8)
    for k in range(5):                                   # accepted clicks: no suspicion
        c.add((300.0 + 100 * k, 400.0), (305.0 + 100 * k, 402.0), float(k))
    assert c.move_suspected() is None
    for k in range(5):                                   # now every click lands ~8° lower
        c.add((300.0 + 150 * k, 300.0), (300.0 + 150 * k, 300.0 + 8 * 46.8), 10.0 + k)
    miss = c.move_suspected()
    assert miss is not None and miss[1] == pytest.approx(8 * 46.8, abs=10) and abs(miss[0]) < 10
    d = GazeCorrector(1536, 864, px_per_deg=46.8)
    for k, (dx, dy) in enumerate([(9, 0), (-9, 0), (0, 9), (0, -9), (7, 7), (-7, -7)]):
        d.add((768.0, 432.0), (768.0 + dx * 46.8, 432.0 + dy * 46.8), float(k))
    assert d.move_suspected() is None                    # blind clicks all over the place
