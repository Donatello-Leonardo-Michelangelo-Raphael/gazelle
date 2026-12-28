"""TC-PPOL-*: which posture blocks join the calibration training (routine.select_posture_blocks).

"""
import math

import numpy as np
import pytest

from eyetracker.calibration import routine
from eyetracker.calibration.routine import (
    POSTURE_POLICIES, POSTURE_POLICY, PostureCandidate as C, select_posture_blocks, train_profile,
)

PPD = 33.9
LABELS = ["posture_back", "posture_in"]
V0 = 100.0                                   # main-only validation error, px


def px(deg):
    """Validation error `deg` degrees worse than the main-only model."""
    return V0 + deg * PPD


def cands(all_deg, back_deg, in_deg, usable=(True, True, True)):
    return [C(LABELS, px(all_deg), usable[0], "all"), C(["posture_back"], px(back_deg), usable[1], "back"),
            C(["posture_in"], px(in_deg), usable[2], "in")]


def pick(cs, policy, labels=LABELS, v_base=V0):
    c = select_posture_blocks(cs, labels, v_base, PPD, policy)
    return None if c is None else c.model


def test_tc_ppol_01_policy_table():
    """TC-PPOL-01: three policies, (all-blocks, single-block) tolerances in degrees; default = today's."""
    assert POSTURE_POLICY == "first_within"
    assert POSTURE_POLICIES["first_within"] == (0.15, 0.15)
    assert POSTURE_POLICIES["always_both"][0] == math.inf
    assert POSTURE_POLICIES["both_within_0.30"] == (0.30, 0.15)
    with pytest.raises(KeyError):
        select_posture_blocks([], LABELS, V0, PPD, "nonsense")


@pytest.mark.parametrize("policy", sorted(POSTURE_POLICIES))
def test_tc_ppol_02_all_blocks_within_tolerance_win_for_every_policy(policy):
    """TC-PPOL-02: both blocks costing ≤ 0.15° are taken by every policy, without fitting the singles
    (the candidates are a lazy iterator, consumed only up to the accepted one)."""
    consumed = []

    def lazy():
        for c in cands(0.10, 0.0, 0.0):
            consumed.append(c.model)
            yield c
    assert pick(lazy(), policy) == "all"
    assert consumed == ["all"]


@pytest.mark.parametrize("all_deg, expect", [(0.25, "back"), (0.35, "back"), (5.0, "back")])
def test_tc_ppol_03_first_within_falls_back_to_best_single(all_deg, expect):
    """TC-PPOL-03 (the current rule): both blocks cost > 0.15° → the single block within
    0.15° with the lower validation error."""
    assert pick(cands(all_deg, 0.05, 0.10), "first_within") == expect
    assert pick(cands(all_deg, 0.10, 0.05), "first_within") == "in"
    assert pick(cands(all_deg, 0.05, 0.40), "first_within") == "back"


def test_tc_ppol_04_first_within_nothing_when_all_hurt():
    """TC-PPOL-04: every candidate costs > 0.15° → main posture only (None)."""
    assert pick(cands(0.5, 0.3, 0.2), "first_within") is None


def test_tc_ppol_05_always_both():
    """TC-PPOL-05: "always_both" takes both blocks whatever validation does; only a failed fit (another
    model kind) falls back to the singles, under the 0.15° single-block tolerance."""
    assert pick(cands(5.0, 0.0, 0.0), "always_both") == "all"
    assert pick(cands(0.0, 0.05, 0.10, usable=(False, True, True)), "always_both") == "back"
    assert pick(cands(0.0, 0.3, 0.3, usable=(False, True, True)), "always_both") is None


def test_tc_ppol_06_both_within_030():
    """TC-PPOL-06: "both_within_0.30" takes both blocks up to 0.30°, else today's single-block fallback."""
    assert pick(cands(0.25, 0.0, 0.0), "both_within_0.30") == "all"
    assert pick(cands(0.25, 0.0, 0.0), "first_within") == "back"
    assert pick(cands(0.35, 0.10, 0.05), "both_within_0.30") == "in"
    assert pick(cands(0.35, 0.20, 0.20), "both_within_0.30") is None


@pytest.mark.parametrize("policy", sorted(POSTURE_POLICIES))
def test_tc_ppol_07_missing_validation_counts_as_within(policy):
    """TC-PPOL-07: no validation dots (v_base None) or a candidate without a score → within tolerance;
    unusable candidates are skipped; no candidates → None."""
    assert pick(cands(9.0, 9.0, 9.0), policy, v_base=None) == "all"
    assert pick([C(LABELS, None, True, "all")], policy) == "all"
    assert pick(cands(0.0, 0.0, 0.0, usable=(False, False, False)), policy) is None
    assert pick([], policy) is None


def test_tc_ppol_08_one_block_only_uses_the_all_blocks_tolerance():
    """TC-PPOL-08: a session with one posture block has one candidate, which counts as "all blocks"."""
    one = [C(["posture_back"], px(0.25), True, "back")]
    assert pick(one, "first_within", labels=["posture_back"]) is None
    assert pick(one, "both_within_0.30", labels=["posture_back"]) == "back"
    assert pick(one, "always_both", labels=["posture_back"]) == "back"


def test_tc_ppol_09_default_policy_is_read_at_call_time(monkeypatch):
    """TC-PPOL-09: policy=None uses routine.POSTURE_POLICY as it is when called."""
    cs = cands(0.25, 0.0, 0.0)
    assert select_posture_blocks(cs, LABELS, V0, PPD).model == "back"
    monkeypatch.setattr(routine, "POSTURE_POLICY", "always_both")
    assert select_posture_blocks(cs, LABELS, V0, PPD).model == "all"


def test_tc_ppol_10_train_profile_follows_the_policy_and_keeps_the_honest_score(monkeypatch):
    """TC-PPOL-10: train_profile applies POSTURE_POLICY. Nonsense posture labels are refused by today's
    rule but taken by "always_both"; the posture score (by the model that never saw the posture dots) is
    the same either way."""
    from helpers.synthetic_rays import NAMES, SCREEN, SCREEN_MM
    from unit.test_calibration_routine import _ray_calibration
    data = _ray_calibration(scramble_posture=True)
    kw = dict(px_per_deg=46.8, screen_width_mm=SCREEN_MM, frame=(1280, 720))
    today = train_profile(data, "l2cs", "Cam", SCREEN, NAMES, **kw)
    monkeypatch.setattr(routine, "POSTURE_POLICY", "always_both")
    both = train_profile(data, "l2cs", "Cam", SCREEN, NAMES, **kw)
    assert today.posture_blocks == [] and not today.posture_trained
    assert both.posture_blocks == LABELS and both.posture_trained
    assert both.posture_error_deg == pytest.approx(today.posture_error_deg)
    assert both.posture_errors == today.posture_errors
    assert both.validation_error_deg > today.validation_error_deg
    assert np.isfinite(today.validation_error_deg)
