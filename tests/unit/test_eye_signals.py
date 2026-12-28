"""TC-EYE-*: per-eye eye signals (EyeSignals) for wink / double-blink gestures.

Spec: backends/base.py EyeSignals, backends/mediapipe_backend.py eye_signals(), pipeline.GazeSample.eyes.
The signals are in the PERSON's own left / right convention (non-mirrored camera): MediaPipe's LEFT_EYE
landmark set (image left) is the person's RIGHT eye; the eyeBlinkLeft blendshape is the person's LEFT eye.
No camera, no MediaPipe model, no GPU.
"""
from __future__ import annotations

import dataclasses
import pickle
import types

import numpy as np
import pytest

from eyetracker.backends.base import EyeSignals, FeatureResult
from eyetracker.backends.mediapipe_backend import (FEATURE_NAMES as MP_FEATURES, LEFT_EYE, RIGHT_EYE,
                                                   MediaPipeBackend, build_feature_vector, eye_signals)
from helpers.synthetic import EAR_CLOSED, EAR_OPEN, make_face_landmarks

OPEN_EYES = EyeSignals(ear_l=0.28, ear_r=0.29, blink_l=0.1, blink_r=0.1)


def wink_landmarks(closed_side: str, closed_openness: float = 0.1) -> np.ndarray:
    """Synthetic face with ONE eye closed. closed_side is the PERSON's side: their left eye is the
    code's RIGHT_EYE landmark set (image right in a non-mirrored camera)."""
    lm = make_face_landmarks(openness=1.0)
    closed = make_face_landmarks(openness=closed_openness)
    idx = RIGHT_EYE if closed_side == "left" else LEFT_EYE
    for k in (*idx.ear, idx.top, idx.bottom, idx.iris):
        lm[k] = closed[k]
    return lm


# --------------------------------------------------------------------------- the dataclass
def test_tc_eye_01_dataclass_defaults_frozen_and_optional_on_feature_result():
    """TC-EYE-01: EyeSignals has squint defaults 0, is frozen and hashable/comparable; FeatureResult.eyes
    defaults to None so every existing constructor (and no_face()) keeps working."""
    e = EyeSignals(0.3, 0.2, 0.1, 0.6)
    assert (e.squint_l, e.squint_r) == (0.0, 0.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.ear_l = 0.0  # type: ignore[misc]
    assert e == EyeSignals(0.3, 0.2, 0.1, 0.6, 0.0, 0.0) and hash(e) == hash(EyeSignals(0.3, 0.2, 0.1, 0.6))
    assert FeatureResult(features=None, face_found=False, eye_openness=0.0).eyes is None
    assert FeatureResult.no_face().eyes is None
    assert FeatureResult(None, True, 0.3, eyes=e).eyes is e


# --------------------------------------------------------------------------- MediaPipe mapping
def test_tc_eye_02_ear_per_eye_matches_the_averaged_feature():
    """TC-EYE-02: the two per-eye EARs average to the feature vector's 'ear' column, and the feature vector
    itself is unchanged (same 19 names, eyes not in it)."""
    for lm in (make_face_landmarks(), wink_landmarks("left"), wink_landmarks("right")):
        e = eye_signals(lm, {})
        vec = build_feature_vector(lm, {}, np.eye(4))
        assert len(vec) == len(MP_FEATURES) == 19
        assert (e.ear_l + e.ear_r) / 2 == pytest.approx(vec[MP_FEATURES.index("ear")])


def test_tc_eye_03_blendshapes_map_straight_through():
    """TC-EYE-03: eyeBlinkLeft/Right → blink_l/r and eyeSquintLeft/Right → squint_l/r (MediaPipe's blendshape
    names already are the person's own sides); missing blendshapes read 0."""
    bs = {"eyeBlinkLeft": 0.7, "eyeBlinkRight": 0.2, "eyeSquintLeft": 0.4, "eyeSquintRight": 0.1}
    e = eye_signals(make_face_landmarks(), bs)
    assert (e.blink_l, e.blink_r, e.squint_l, e.squint_r) == pytest.approx((0.7, 0.2, 0.4, 0.1))
    e0 = eye_signals(make_face_landmarks(), {})
    assert (e0.blink_l, e0.blink_r, e0.squint_l, e0.squint_r) == (0.0, 0.0, 0.0, 0.0)


def test_tc_eye_04_side_convention_person_left_is_image_right():
    """TC-EYE-04: closing the PERSON's left eye (the image-right eye, landmarks 362/263/…) lowers ear_l only;
    closing their right eye (image-left, landmarks 33/133/…) lowers ear_r only."""
    lm_l = wink_landmarks("left")
    assert lm_l[RIGHT_EYE.outer, 0] > lm_l[LEFT_EYE.outer, 0]       # RIGHT_EYE set is on the image right
    left_wink = eye_signals(lm_l, {})
    right_wink = eye_signals(wink_landmarks("right"), {})
    open_ = eye_signals(make_face_landmarks(), {})
    assert left_wink.ear_l < 0.4 * open_.ear_l and left_wink.ear_r == pytest.approx(open_.ear_r)
    assert right_wink.ear_r < 0.4 * open_.ear_r and right_wink.ear_l == pytest.approx(open_.ear_l)


class _Cat:
    def __init__(self, name, score):
        self.category_name, self.score = name, score


class _Pt:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


def _fake_mediapipe_backend(lm: np.ndarray, blendshapes: dict[str, float]) -> MediaPipeBackend:
    """A MediaPipeBackend whose landmarker is a stub returning the given landmarks + blendshapes."""
    be = MediaPipeBackend.__new__(MediaPipeBackend)
    res = types.SimpleNamespace(face_landmarks=[[_Pt(*p) for p in lm]],
                                face_blendshapes=[[_Cat(k, v) for k, v in blendshapes.items()]],
                                facial_transformation_matrixes=[np.eye(4)])
    be._landmarker = types.SimpleNamespace(detect_for_video=lambda image, ts: res)
    be._mp = types.SimpleNamespace(Image=lambda **kw: None, ImageFormat=types.SimpleNamespace(SRGB=1))
    be._last_ts = 0
    return be


def test_tc_eye_05_mediapipe_extract_fills_eyes_in_person_convention():
    """TC-EYE-05: MediaPipeBackend.extract returns FeatureResult.eyes: a synthetic LEFT wink (person's left,
    image right) gives a low ear_l and passes eyeBlinkLeft through as blink_l; features unchanged."""
    frame = np.zeros((640, 640, 3), np.uint8)       # w == h: extract's aspect correction leaves lm unchanged
    lm = wink_landmarks("left")
    bs = {"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.15, "eyeSquintLeft": 0.5, "eyeSquintRight": 0.2,
          "eyeLookInLeft": 0.3}
    r = _fake_mediapipe_backend(lm, bs).extract(frame)
    assert r.face_found and r.eyes is not None
    assert r.eyes.ear_l < 0.4 * r.eyes.ear_r
    assert (r.eyes.blink_l, r.eyes.blink_r, r.eyes.squint_l, r.eyes.squint_r) == pytest.approx((0.8, 0.15, 0.5, 0.2))
    assert len(r.features) == 19 and r.eye_openness == pytest.approx((r.eyes.ear_l + r.eyes.ear_r) / 2)
    np.testing.assert_allclose(r.features, build_feature_vector(lm, bs, np.eye(4)))


# --------------------------------------------------------------------------- deep engines pass it through
def _mp_result_with_eyes() -> FeatureResult:
    lm = make_face_landmarks()
    feats = build_feature_vector(lm, {}, np.eye(4))
    return FeatureResult(features=feats, face_found=True, eye_openness=float(feats[-1]), head_pose=(1.0, 2.0, 3.0),
                         landmarks=lm, eyes=EyeSignals(0.1, 0.3, 0.8, 0.1, 0.2, 0.05))


def test_tc_eye_06_l2cs_and_unigaze_pass_eyes_through_without_changing_features():
    """TC-EYE-06: L2CS and UniGaze copy their internal MediaPipe pass's EyeSignals into their FeatureResult;
    their 21 feature columns (FEATURE_NAMES) and PREPROCESS tags are unchanged."""
    from eyetracker.backends import l2cs_backend, unigaze_backend
    assert len(l2cs_backend.FEATURE_NAMES) == 21 and "ear" in l2cs_backend.FEATURE_NAMES
    assert l2cs_backend.PREPROCESS == "blur3+iris" and unigaze_backend.PREPROCESS == "norm600+iris"
    mp = _mp_result_with_eyes()
    eyes_stub = types.SimpleNamespace(extract=lambda frame: mp, feature_names=MP_FEATURES)
    frame = np.zeros((480, 640, 3), np.uint8)

    l2 = l2cs_backend.L2CSBackend.__new__(l2cs_backend.L2CSBackend)
    l2._eyes = eyes_stub
    l2._gaze_angles = lambda crop: (5.0, -3.0)
    r = l2.extract(frame)
    assert r.face_found and r.eyes == mp.eyes and len(r.features) == 21

    ug = unigaze_backend.UniGazeBackend.__new__(unigaze_backend.UniGazeBackend)
    ug._eyes = eyes_stub
    ug.gaze_angles = lambda image, pts, wh, origin=(0.0, 0.0): (5.0, -3.0)
    r2 = ug.extract(frame)
    assert r2.face_found and r2.eyes == mp.eyes and len(r2.features) == 21
    np.testing.assert_allclose(r.features, r2.features)


# --------------------------------------------------------------------------- child-process round trip
class EyeEchoBackend:
    """Hosted by RemoteBackend in a child process: returns a FeatureResult carrying EyeSignals."""

    name = "eyeecho"
    feature_names = ["mean"]

    def __init__(self, **kwargs):
        self.device_info = {"device": "cpu"}

    def extract(self, frame):
        v = float(frame.mean()) / 255.0
        return FeatureResult(features=np.array([v]), face_found=True, eye_openness=0.3,
                             eyes=EyeSignals(ear_l=v, ear_r=0.25, blink_l=0.9, blink_r=0.05, squint_l=0.3))

    def close(self):
        pass


def test_tc_eye_07_eye_signals_survive_pickling_and_the_child_process():
    """TC-EYE-07: FeatureResult(eyes=EyeSignals) pickles losslessly, and comes back intact from a
    RemoteBackend child process (the transport the L2CS / UniGaze engines use)."""
    fr = FeatureResult(np.array([1.0]), True, 0.3, eyes=EyeSignals(0.1, 0.2, 0.3, 0.4, 0.5, 0.6))
    back = pickle.loads(pickle.dumps(fr))
    assert back.eyes == fr.eyes and isinstance(back.eyes, EyeSignals)

    from eyetracker.backends.remote import RemoteBackend
    rb = RemoteBackend(f"{__name__}:EyeEchoBackend", {}, name="eyeecho", ready_timeout=60)
    try:
        r = rb.extract(np.full((48, 64, 3), 51, np.uint8))
    finally:
        rb.close()
    assert isinstance(r.eyes, EyeSignals)
    assert r.eyes == EyeSignals(ear_l=pytest.approx(0.2), ear_r=0.25, blink_l=0.9, blink_r=0.05, squint_l=0.3)


# --------------------------------------------------------------------------- GazeSample.eyes via GazeEngine
def _with_eyes(result: FeatureResult, eyes: EyeSignals) -> FeatureResult:
    return dataclasses.replace(result, eyes=eyes)


def test_tc_eye_08_gaze_sample_carries_eyes_every_face_frame_incl_blinks_and_closure(subject, trained_profile,
                                                                                      screen, frame):
    """TC-EYE-08: GazeSample.eyes is the backend's EyeSignals on every frame with a face: normal tracking, the
    blink-hold / rollback frames (sample.blink), EYES_CLOSED; None with no face; also in features-only mode."""
    from eyetracker.model.filters import make_filter
    from eyetracker.model.onscreen import GazeState
    from eyetracker.pipeline import GazeEngine
    from helpers.fake_backend import FakeBackend

    shut = EyeSignals(ear_l=0.05, ear_r=0.05, blink_l=0.9, blink_r=0.9)
    blink = [0.95, 0.7, 0.5, 0.55, 0.65, 0.8, 0.9, 1.0, 1.0]
    script = [_with_eyes(subject.result(700, 350), OPEN_EYES) for _ in range(40)]
    script += [_with_eyes(subject.result(700, 350, ear=EAR_OPEN * r), EyeSignals(0.28 * r, 0.29 * r, 1 - r, 1 - r))
               for r in blink]
    script += [_with_eyes(subject.result(700, 350), OPEN_EYES) for _ in range(10)]
    script += [_with_eyes(subject.closed(), shut) for _ in range(19)]
    script += [subject.no_face() for _ in range(3)]
    eng = GazeEngine(FakeBackend(script), trained_profile, screen, point_filter=make_filter("one_euro"))
    out = [eng.process(frame, i / 30) for i in range(len(script))]

    for s, res in zip(out, script):
        assert s.eyes == (res.eyes if res.face_found else None)
    assert any(s.blink and s.eyes is not None for s in out[40:49])          # blink-hold frames carry eyes
    closed = [s for s in out[59:78] if s.state is GazeState.EYES_CLOSED]
    assert closed and all(s.eyes == shut for s in closed)                    # EYES_CLOSED frames carry eyes
    assert all(s.eyes is None and s.state is GazeState.NO_FACE for s in out[-3:])

    cal = GazeEngine(FakeBackend([_with_eyes(subject.result(500, 500), OPEN_EYES),
                                  _with_eyes(subject.closed(), shut), subject.no_face()]), None, screen)
    assert [cal.process(frame, i / 30).eyes for i in range(3)] == [OPEN_EYES, shut, None]


def test_tc_eye_09_backend_without_eyes_gives_none():
    """TC-EYE-09: a backend that never sets eyes (old / fake backends) → GazeSample.eyes None, nothing breaks."""
    from eyetracker.geometry import ScreenRect
    from eyetracker.pipeline import GazeEngine
    from helpers.fake_backend import FakeBackend
    eng = GazeEngine(FakeBackend([FeatureResult(np.zeros(19), True, EAR_CLOSED)]), None, ScreenRect(0, 0, 1920, 1080))
    assert eng.process(None, 0.0).eyes is None
