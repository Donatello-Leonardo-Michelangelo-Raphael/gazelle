"""TC-FEA-*: backend feature maths (iris position, EAR, head pose, feature vector).

These run without a camera: landmarks are generated synthetically.
"""
import numpy as np
import pytest

mpb = pytest.importorskip("eyetracker.backends.mediapipe_backend",
                          reason="mediapipe backend not implemented yet (or mediapipe missing)")
from eyetracker.backends.base import FeatureResult, available_backends, create_backend  # noqa: E402
from eyetracker.backends.mediapipe_backend import (  # noqa: E402
    FEATURE_NAMES, build_feature_vector, euler_to_matrix, eye_aspect_ratio,
    head_pose_from_matrix, iris_position,
)

from helpers.synthetic import make_eye_points, make_face_landmarks  # noqa: E402


def _iris(e):
    return iris_position(e.left_corner, e.right_corner, e.top, e.bottom, e.iris)


# ----------------------------------------------------------------------------- iris position
def test_tc_fea_01_centered_iris_is_zero():
    """TC-FEA-01: iris in the middle of the eye -> (0, 0)."""
    assert _iris(make_eye_points()) == pytest.approx((0.0, 0.0), abs=1e-9)


@pytest.mark.parametrize("h,v", [(0.3, 0.0), (-0.5, 0.0), (0.0, 0.4), (0.2, -0.3), (0.8, 0.6)])
def test_tc_fea_02_known_offsets_recovered(h, v):
    """TC-FEA-02: synthetic iris offsets are recovered exactly."""
    assert _iris(make_eye_points(iris_h=h, iris_v=v)) == pytest.approx((h, v), abs=1e-6)


@pytest.mark.parametrize("roll", [-25, -10, 10, 25])
def test_tc_fea_03_roll_invariant(roll):
    """TC-FEA-03: tilting the head (roll) doesn't change the normalised iris position."""
    assert _iris(make_eye_points(iris_h=0.3, iris_v=-0.2, roll_deg=roll)) == pytest.approx((0.3, -0.2), abs=1e-6)


def test_tc_fea_04_scale_invariant():
    """TC-FEA-04: sitting closer (bigger eye in the image) gives the same value."""
    small = _iris(make_eye_points(width=30, height=10, iris_h=0.4))
    big = _iris(make_eye_points(width=90, height=30, iris_h=0.4))
    assert small == pytest.approx(big, abs=1e-6)


# ----------------------------------------------------------------------------- EAR
def test_tc_fea_05_ear_open_vs_closed():
    """TC-FEA-05: open eye EAR in the typical 0.2–0.4 band; closed < 0.12; ordering holds."""
    open_ear = eye_aspect_ratio(make_eye_points(openness=1.0).ear6)
    closed_ear = eye_aspect_ratio(make_eye_points(openness=0.15).ear6)
    assert 0.2 <= open_ear <= 0.4
    assert closed_ear < 0.12
    assert closed_ear < open_ear


def test_tc_fea_06_ear_monotonic_in_openness():
    """TC-FEA-06: EAR grows monotonically as the eye opens."""
    ears = [eye_aspect_ratio(make_eye_points(openness=o).ear6) for o in np.linspace(0.1, 1.2, 12)]
    assert all(b > a for a, b in zip(ears, ears[1:]))


def test_tc_fea_07_ear_degenerate_eye_is_safe():
    """TC-FEA-07: all six points identical (bad detection) -> 0.0, not a crash/NaN."""
    assert eye_aspect_ratio(np.zeros((6, 2))) == 0.0


# ----------------------------------------------------------------------------- head pose
def test_tc_fea_08_identity_matrix_is_zero_pose():
    """TC-FEA-08: identity rotation -> yaw = pitch = roll = 0."""
    assert head_pose_from_matrix(np.eye(4)) == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)


@pytest.mark.parametrize("ypr", [(20, 0, 0), (0, -15, 0), (0, 0, 10), (30, 10, -5), (-35, -20, 15)])
def test_tc_fea_09_euler_round_trip(ypr):
    """TC-FEA-09: head_pose_from_matrix(euler_to_matrix(y, p, r)) == (y, p, r) within ±40°."""
    R = euler_to_matrix(*ypr)
    assert R.shape == (3, 3)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)   # proper rotation
    assert head_pose_from_matrix(R) == pytest.approx(ypr, abs=1e-6)


def test_tc_fea_10_accepts_4x4_transform():
    """TC-FEA-10: MediaPipe returns a 4×4 matrix with translation - rotation part is used."""
    M = np.eye(4)
    M[:3, :3] = euler_to_matrix(15, -5, 3)
    M[:3, 3] = [1.0, -2.0, 40.0]
    assert head_pose_from_matrix(M) == pytest.approx((15, -5, 3), abs=1e-6)


# ----------------------------------------------------------------------------- feature vector
def test_tc_fea_11_feature_vector_shape_and_names():
    """TC-FEA-11: 19 finite features, matching FEATURE_NAMES."""
    assert len(FEATURE_NAMES) == 19 == len(set(FEATURE_NAMES))
    vec = build_feature_vector(make_face_landmarks(), {}, np.eye(4))
    assert vec.shape == (19,)
    assert np.all(np.isfinite(vec))


def test_tc_fea_12_iris_shift_moves_features_in_right_direction():
    """TC-FEA-12: looking right (iris_h > 0) increases both eyes' h features."""
    names = FEATURE_NAMES
    i_h = [k for k, n in enumerate(names) if n.endswith("iris_h")]
    assert len(i_h) == 2
    centre = build_feature_vector(make_face_landmarks(iris_h=0.0), {}, np.eye(4))
    right = build_feature_vector(make_face_landmarks(iris_h=0.4), {}, np.eye(4))
    assert all(right[k] > centre[k] + 0.3 for k in i_h)


def test_tc_fea_13_blendshapes_are_used():
    """TC-FEA-13: eyeLook* blendshape values appear in the vector; missing ones default to 0."""
    bs = {"eyeLookOutLeft": 0.7, "eyeLookInRight": 0.6}
    vec = build_feature_vector(make_face_landmarks(), bs, np.eye(4))
    named = dict(zip(FEATURE_NAMES, vec))
    assert named["eyeLookOutLeft"] == pytest.approx(0.7)
    assert named["eyeLookInRight"] == pytest.approx(0.6)
    assert named["eyeLookUpLeft"] == 0.0


def test_tc_fea_14_closed_eyes_lower_ear_feature():
    """TC-FEA-14: the EAR feature drops when the eyes close."""
    k = FEATURE_NAMES.index("ear")
    open_v = build_feature_vector(make_face_landmarks(openness=1.0), {}, np.eye(4))
    closed_v = build_feature_vector(make_face_landmarks(openness=0.15), {}, np.eye(4))
    assert closed_v[k] < open_v[k] * 0.5


# ----------------------------------------------------------------------------- base module
def test_tc_fea_15_no_face_result():
    """TC-FEA-15: FeatureResult.no_face() is the canonical 'nothing detected' value."""
    r = FeatureResult.no_face()
    assert r.face_found is False and r.features is None and r.eye_openness == 0.0


def test_tc_fea_16_backend_registry():
    """TC-FEA-16: mediapipe is always available; unknown names are rejected."""
    avail = available_backends()
    assert avail["mediapipe"] is True and "l2cs" in avail
    with pytest.raises(ValueError):
        create_backend("does-not-exist")


def test_tc_fea_17_l2cs_unavailable_is_reported_cleanly():
    """TC-FEA-17: if torch/l2cs isn't installed, create_backend('l2cs') raises BackendUnavailableError."""
    from eyetracker.backends.base import BackendUnavailableError
    if available_backends()["l2cs"]:
        pytest.skip("L2CS is installed on this machine")
    with pytest.raises(BackendUnavailableError):
        create_backend("l2cs")
