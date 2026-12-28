"""TC-EXP-*: smart exposure keeps the face and eyes well exposed as the light changes.

Spec: eyetracker/exposure.py.
"""
import numpy as np
import pytest

from eyetracker.exposure import (
    EXPOSURE_MAX, EXPOSURE_MIN, GAIN_LEVELS, LEVEL_MAX, split_level, SKIN_HIGH, SKIN_LOW, STEP_GAIN, ExposureController, ExposureStats, measure,
)

FACE = ExposureStats  # shorthand


def stats(skin, clip=0.0, iris=60.0, face=True):
    return ExposureStats(skin, clip, iris, face)


class FakeScene:
    """Brightness model of a gamma-encoded camera: each exposure step multiplies brightness by ~1.37, clipped."""

    def __init__(self, skin_at_minus6: float, white_at_minus6: float | None = None, gain: float = STEP_GAIN):
        self.gain = gain
        self.skin0 = skin_at_minus6
        self.white0 = white_at_minus6 if white_at_minus6 is not None else skin_at_minus6 * 1.4

    def stats(self, exposure: float) -> ExposureStats:
        k = self.gain ** (exposure + 6)
        skin = min(255.0, self.skin0 * k)
        white = self.white0 * k
        clip = 0.0 if white < 250 else min(0.4, 0.05 + (white - 250) / 400)
        return ExposureStats(skin, clip, min(255.0, 45 * k), True)


def run(ctl: ExposureController, scene: FakeScene, seconds: float, t0: float = 0.0, fps: float = 15.0):
    """Feed the controller like the pipeline does; returns the exposures it chose over time."""
    t, chosen = t0, []
    while t < t0 + seconds:
        new = ctl.update(scene.stats(ctl.exposure), t)
        if new is not None:
            chosen.append((t, new))
        t += 1 / fps
    return chosen


def test_tc_exp_01_bright_room_converges_darker_into_band():
    """TC-EXP-01: today's over-exposed case (skin ≈ 245 at −6) → settles darker with skin in 110–170."""
    ctl = ExposureController(-6, "continuous")
    scene = FakeScene(245)
    run(ctl, scene, 8)
    assert ctl.exposure < -6
    assert SKIN_LOW <= scene.stats(ctl.exposure).skin <= SKIN_HIGH


def test_tc_exp_02_dark_room_brightens_but_never_below_30fps():
    """TC-EXP-02: a dim room brightens; the exposure never goes past −5 (~31 ms, 30 fps kept): beyond that the
    level raises the camera gain instead, and the face ends up in the band."""
    ctl = ExposureController(-8, "continuous")
    scene = FakeScene(30)
    run(ctl, scene, 10)
    exposure, gain = split_level(ctl.exposure)
    assert exposure == EXPOSURE_MAX == -5 and gain > 0
    assert SKIN_LOW <= scene.stats(ctl.exposure).skin <= SKIN_HIGH
    assert split_level(-7) == (-7.0, 0) and split_level(LEVEL_MAX) == (-5.0, GAIN_LEVELS[-1])


def test_tc_exp_03_in_band_never_changes():
    """TC-EXP-03: a well-lit face (skin 140) → no change, ever (no hunting)."""
    ctl = ExposureController(-6, "continuous")
    assert run(ctl, FakeScene(140), 20) == []


def test_tc_exp_04_no_oscillation_at_band_edges():
    """TC-EXP-04: whatever the starting brightness, after settling it changes at most once more."""
    for skin in (60, 90, 105, 175, 200, 230):
        ctl = ExposureController(-6, "continuous")
        scene = FakeScene(skin, white_at_minus6=skin * 1.2)
        changes = run(ctl, scene, 30)
        late = [c for c in changes if c[0] > 8]
        assert len(late) <= 1, (skin, changes)


def test_tc_exp_05_clipped_eye_whites_force_darker():
    """TC-EXP-05: skin looks fine (150) but 6 % of the eye box is pure white → one step darker."""
    ctl = ExposureController(-6, "continuous", settle_s=0)
    new = None
    for i in range(40):
        new = new or ctl.update(stats(150, clip=0.06), i * 0.1)
    assert new == -7


def test_tc_exp_06_no_brightening_when_eye_whites_near_clipping():
    """TC-EXP-06: skin a bit dark (100) but eye whites already clipping 2 % → don't brighten."""
    ctl = ExposureController(-6, "continuous", settle_s=0)
    assert all(ctl.update(stats(100, clip=0.02), i * 0.1) is None for i in range(60))


def test_tc_exp_07_no_darkening_when_iris_crushed():
    """TC-EXP-07: skin bright (180) but the iris is already near black (p5 = 10) → don't go darker."""
    ctl = ExposureController(-6, "continuous", settle_s=0)
    assert all(ctl.update(stats(180, iris=10), i * 0.1) is None for i in range(60))


def test_tc_exp_08_settle_mode_freezes_after_settling():
    """TC-EXP-08: calibration ('settle'): adjusts in the first seconds, then holds even if the light changes."""
    ctl = ExposureController(-6, "settle", settle_s=4)
    run(ctl, FakeScene(245), 4)
    settled = ctl.exposure
    assert settled < -6
    assert run(ctl, FakeScene(40), 10, t0=4) == []       # lights dimmed mid-calibration: no change
    assert ctl.frozen() and ctl.exposure == settled


def test_tc_exp_09_continuous_is_fast_first_then_one_step_at_a_time():
    """TC-EXP-09: after the first seconds, continuous mode moves one step per change, ≥ 1.5 s apart."""
    ctl = ExposureController(-8, "continuous", settle_s=4)
    run(ctl, FakeScene(140, white_at_minus6=160), 5)       # settle at a good exposure first
    before = ctl.exposure
    changes = run(ctl, FakeScene(250 / STEP_GAIN ** (before + 6) * 1.0), 12, t0=5)
    steps = [b - a for a, b in zip([before] + [c[1] for c in changes], [c[1] for c in changes])]
    assert changes and all(abs(s) == 1 for s in steps)
    assert all(t2 - t1 >= 1.5 for (t1, _), (t2, _) in zip(changes, changes[1:]))


def test_tc_exp_10_limits_and_off_mode():
    """TC-EXP-10: level stays within −11…0 (exposure −11…−5, then gain); 'off' never changes anything; bad mode rejected."""
    ctl = ExposureController(3, "continuous")
    assert ctl.exposure == LEVEL_MAX
    run(ctl, FakeScene(255 * 40, white_at_minus6=255 * 40), 20)
    assert ctl.exposure >= EXPOSURE_MIN
    off = ExposureController(-6, "off")
    assert run(off, FakeScene(250), 5) == []
    with pytest.raises(ValueError):
        ExposureController(-6, "sometimes")


def test_tc_exp_11_measure_uses_face_patches_not_background():
    """TC-EXP-11: white background + mid-grey face → skin ≈ face value; eye clip from the eye boxes only."""
    from eyetracker.exposure import CHEEK_A, CHEEK_B, EYE_CONTOURS, FOREHEAD
    h, w = 400, 400
    frame = np.full((h, w, 3), 255, np.uint8)                 # blown-out background
    frame[100:300, 120:280] = 130                              # the face
    lm = np.zeros((478, 2))
    lm[:, 0], lm[:, 1] = 0.5, 0.5
    lm[:200, 0] = np.linspace(0.32, 0.68, 200)                 # face width for the patch size
    lm[FOREHEAD], lm[CHEEK_A], lm[CHEEK_B] = (0.5, 0.3), (0.38, 0.6), (0.62, 0.6)
    for k, contour in enumerate(EYE_CONTOURS):
        cx = 0.4 if k == 0 else 0.6
        for j, i in enumerate(contour):
            ang = 2 * np.pi * j / len(contour)
            lm[i] = (cx + 0.04 * np.cos(ang), 0.45 + 0.015 * np.sin(ang))
    frame[int(0.43 * h):int(0.47 * h), int(0.37 * w):int(0.43 * w)] = 252   # eye white of one eye clipped
    s = measure(frame, lm)
    assert s.face and abs(s.skin - 130) < 3
    assert 0.05 < s.eye_clip < 0.9
    centre = measure(frame, None)
    assert not centre.face and centre.eye_clip == 0.0


def test_tc_exp_12_learns_real_step_size_and_stops_hunting():
    """TC-EXP-12: on a camera whose step is ×1.7 (not the assumed ×1.37) it learns the step size and,
    with skin starting just outside the band, settles without flipping back and forth."""
    for skin in (175, 180, 100, 105):
        ctl = ExposureController(-6, "continuous", settle_s=4)
        scene = FakeScene(skin * 1.7 ** 2, white_at_minus6=skin * 1.7 ** 2 * 1.1, gain=1.7)  # ~2 steps off
        changes = run(ctl, scene, 120)
        late = [c for c in changes if c[0] > 10]
        assert late == [], (skin, changes)
        # tracking tolerates the wider 95–190 band (a ×1.7 step can't always land inside 110–170)
        from eyetracker.exposure import ACT_HIGH, ACT_LOW
        assert ACT_LOW <= scene.stats(ctl.exposure).skin <= ACT_HIGH


def test_tc_exp_13_learned_gain_converges():
    """TC-EXP-13: after a few changes the learned step ratio is close to the camera's real one."""
    ctl = ExposureController(-5, "settle", settle_s=60)
    scene = FakeScene(600, white_at_minus6=600, gain=1.6)       # very bright: several steps down
    run(ctl, scene, 10)
    ctl.override(-5, 10.0)                                      # push it bright again, it must come back
    run(ctl, scene, 10, t0=10)
    assert abs(ctl.gain - 1.6) < 0.25, ctl.gain


def test_tc_exp_14_no_hunting_with_natural_face_movement():
    """TC-EXP-14: seen live: skin swings ±20 % (head turns, talking) at an exposure near the band edge.
    After settling, tracking must not keep flipping between two exposures."""
    rng = np.random.default_rng(3)

    class Wobbly(FakeScene):
        def stats(self, exposure):
            s = super().stats(exposure)
            return ExposureStats(min(255.0, s.skin * rng.uniform(0.8, 1.2)), s.eye_clip, s.iris_dark, True)

    for base in (165, 175, 110, 100):
        ctl = ExposureController(-9, "continuous", settle_s=4)
        scene = Wobbly(base / 1.55 ** 3, white_at_minus6=base / 1.55 ** 3 * 1.2, gain=1.55)  # at -9: skin ≈ base
        changes = run(ctl, scene, 120)
        late = [c for c in changes if c[0] > 6]
        assert len(late) <= 1, (base, changes)
