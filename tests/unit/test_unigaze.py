"""TC-UNI-*: UniGaze engine: data normalisation maths, the plain-PyTorch ViT, and the feature layout.

"""
import numpy as np
import pytest

from eyetracker.backends import face_normalize as fn


def _rot(rx, ry, rz):
    import cv2
    return cv2.Rodrigues(np.radians([rx, ry, rz]).reshape(3, 1))[0]


def _scene(rx=8.0, ry=-12.0, rz=3.0, t=(30.0, 60.0, 450.0), w=1280, h=720):
    """A posed 3D face (ETH model) in front of a C270-like camera → its 6 projected points."""
    K = fn.camera_matrix(w, h)
    R = _rot(rx, ry, rz)
    P = (R @ fn.FACE6.T).T + np.asarray(t)
    uv = (K @ P.T).T
    return K, R, np.asarray(t, float), uv[:, :2] / uv[:, 2:]


def test_tc_uni_01_head_pose_and_face_centre_recovered():
    """TC-UNI-01: solvePnP on the 6 landmarks recovers the posed head; the face centre is mean(eyes, nose)."""
    K, R, t, pts = _scene()
    Rh, th = fn.head_pose(pts, K)
    assert np.allclose(Rh, R, atol=1e-4) and np.allclose(th, t, atol=1e-2)
    P = (R @ fn.FACE6.T).T + t
    c = fn.face_center(Rh, th)
    assert np.allclose(c, (P[:4].mean(0) + P[4:].mean(0)) / 2, atol=1e-2)


def test_tc_uni_02_normalised_view_centres_face_at_fixed_distance():
    """TC-UNI-02: the virtual camera looks straight at the face centre (it lands in the middle of the
    224×224 picture), R is a rotation, and the face appears as if 600 mm away (eye-corner spacing scales)."""
    import cv2
    K, R, t, pts = _scene()
    Rh, th = fn.head_pose(pts, K)
    c = fn.face_center(Rh, th)
    Rn = fn.normalising_rotation(c, Rh)
    assert np.allclose(Rn @ Rn.T, np.eye(3), atol=1e-9) and np.linalg.det(Rn) == pytest.approx(1.0)
    W = fn.warp_matrix(K, Rn, float(np.linalg.norm(c)))
    cc = K @ c
    centre = cv2.perspectiveTransform((cc[:2] / cc[2]).reshape(1, 1, 2), W).reshape(2)
    assert np.allclose(centre, (fn.ROI / 2, fn.ROI / 2), atol=0.5)
    eyes = cv2.perspectiveTransform(pts[[0, 3]].reshape(-1, 1, 2), W).reshape(2, 2)
    expected = fn.FOCAL_NORM * np.linalg.norm(fn.FACE6[0] - fn.FACE6[3]) / fn.DISTANCE_MM
    assert np.linalg.norm(eyes[0] - eyes[1]) == pytest.approx(expected, rel=0.15)   # head is turned a bit


def test_tc_uni_03_denormalise_round_trip():
    """TC-UNI-03: a camera-frame gaze direction rotated into the virtual camera and back is unchanged."""
    K, R, t, pts = _scene()
    Rh, th = fn.head_pose(pts, K)
    Rn = fn.normalising_rotation(fn.face_center(Rh, th), Rh)
    g = fn.pitchyaw_to_vector(np.radians(-7.0), np.radians(15.0))
    pn, yn = fn.vector_to_pitchyaw(Rn @ g)
    p, y = fn.denormalize(float(pn), float(yn), Rn)
    assert np.degrees(p) == pytest.approx(-7.0, abs=1e-6) and np.degrees(y) == pytest.approx(15.0, abs=1e-6)


def test_tc_uni_04_crop_with_origin_equals_full_frame():
    """TC-UNI-04: normalising a crop (with its top-left corner as origin) gives the same picture as the
    whole frame, so offline tools can work on the recorded face crops."""
    K, R, t, pts = _scene()
    rng = np.random.default_rng(1)
    frame = cv2_blur(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
    full, R1, d1 = fn.normalize(frame, pts, K)
    cx, cy = pts.mean(axis=0)                 # the 224-px view spans ~140 mm ≈ 440 px here: crop 640 px
    x1, y1 = int(cx) - 320, max(int(cy) - 320, 0)
    crop = frame[y1:y1 + 640, x1:x1 + 640]
    part, R2, d2 = fn.normalize(crop, pts, K, origin=(x1, y1))
    assert np.allclose(R1, R2) and d1 == pytest.approx(d2)
    assert np.abs(full.astype(int) - part.astype(int)).max() <= 1


def cv2_blur(img):
    import cv2
    return cv2.GaussianBlur(img, (0, 0), 3)


def test_tc_uni_05_default_focal_from_field_of_view():
    """TC-UNI-05: with no measured focal length the C270's 55° diagonal field of view is used
    (≈1410 px at 1280×720; the mirror measured 1429 px)."""
    assert fn.default_focal(1280, 720) == pytest.approx(1410.5, abs=1.0)
    K = fn.camera_matrix(1280, 720, 1429.0)
    assert K[0, 0] == 1429.0 and K[0, 2] == pytest.approx(639.5) and K[1, 2] == pytest.approx(359.5)


def test_tc_uni_06_feature_layout_matches_l2cs():
    """TC-UNI-06: UniGaze returns the same 21 columns as L2CS (gaze in degrees / 45 first, then face box,
    head pose, eye openness, 12 iris columns), so gaze models and tools work unchanged; an implausible head
    pose (no angles) counts as no face. Its PREPROCESS tag differs from L2CS's, forcing a recalibration."""
    from eyetracker.backends import l2cs_backend as lb
    from eyetracker.backends import unigaze_backend as ub
    from eyetracker.backends.base import FeatureResult, backend_preprocess
    from eyetracker.backends.mediapipe_backend import FEATURE_NAMES as MP_NAMES
    assert ub.FEATURE_NAMES == lb.FEATURE_NAMES
    assert backend_preprocess("unigaze") == ub.PREPROCESS != backend_preprocess("l2cs")

    class FakeEyes:
        feature_names = MP_NAMES

        def extract(self, frame):
            lm = np.tile([0.5, 0.5, 0.0], (478, 1)); lm[:10, :2] = 0.3; lm[10:20, :2] = 0.7
            return FeatureResult(features=np.arange(len(MP_NAMES), dtype=float), face_found=True,
                                 eye_openness=0.3, head_pose=(0.0, 0.0, 0.0), landmarks=lm)

    be = ub.UniGazeBackend.__new__(ub.UniGazeBackend)
    be._eyes = FakeEyes()
    seen = {}

    def fake_angles(image, points, frame_wh, origin=(0.0, 0.0)):
        seen.update(points=points, frame_wh=frame_wh, origin=origin)
        return 4.5, -9.0
    be.gaze_angles = fake_angles
    r = be.extract(np.zeros((720, 1280, 3), np.uint8))
    assert r.features[0] == 0.1 and r.features[1] == -0.2 and r.features[8] == 0.3 and len(r.features) == 21
    assert seen["frame_wh"] == (1280, 720) and seen["points"].shape == (6, 2)
    r = be.extract(np.zeros((300, 300, 3), np.uint8), origin=(100, 50), frame_wh=(1280, 720))
    assert seen["origin"] == (100, 50) and seen["frame_wh"] == (1280, 720)
    assert np.allclose(seen["points"], np.full((6, 2), 150.0) + (100, 50))     # landmark 0.5 → 150 px + origin
    be.gaze_angles = lambda *a, **k: None
    assert not be.extract(np.zeros((720, 1280, 3), np.uint8)).face_found


def test_tc_uni_07_benchmark_passes_crop_origin():
    """TC-UNI-07: the benchmark hands geometry-aware engines the crop's place in the frame."""
    from types import SimpleNamespace

    from eyetracker.backends.base import FeatureResult
    from eyetracker.tools.benchmark import BackendCropExtractor
    calls = []

    class Eng:
        feature_names = ["gaze_pitch", "gaze_yaw", "face_cx", "face_cy", "face_size"]
        accepts_origin = True

        def extract(self, img, origin=(0, 0), frame_wh=None):
            calls.append((origin, frame_wh))
            return FeatureResult(features=np.array([0.1, 0.2, 0.5, 0.5, 0.5]), face_found=True, eye_openness=0.3)

    ext = BackendCropExtractor(Eng(), "k", "height")
    row = SimpleNamespace(crop_box=(300, 100, 700, 500))
    sess = SimpleNamespace(meta=SimpleNamespace(actual_resolution=(1280, 720)))
    res = ext.extract(np.zeros((400, 400, 3), np.uint8), row, sess)
    assert calls == [((300, 100), (1280, 720))]
    assert res.features[2] == pytest.approx(500 / 1280)          # position features still mapped to the frame


def test_tc_uni_09_preprocess_tag_flip_on_and_off():
    """TC-UNI-09: flip averaging has its own PREPROCESS tag, so profiles calibrated with and without it are
    told apart. It is OFF by default, so the app keeps norm600+iris."""
    from eyetracker.backends import unigaze_backend as ub
    from eyetracker.backends.base import backend_preprocess
    assert ub.FLIP_TTA is False
    assert ub.preprocess_tag(False) == "norm600+iris" == ub.PREPROCESS == backend_preprocess("unigaze")
    assert ub.preprocess_tag(True) == "norm600+flip+iris" != ub.PREPROCESS


def test_tc_uni_10_benchmark_unigaze_extractor_keys():
    """TC-UNI-10: benchmark extractors: 'unigaze' follows the app default (no flip → the v1 key, so older
    caches are reused); 'unigaze-flip' caches under a v2 key; 'unigaze-noflip' forces v1."""
    from eyetracker.tools.benchmark import UNIGAZE_SPECS, unigaze_extractor_key
    assert set(UNIGAZE_SPECS) == {"unigaze", "unigaze-cpu", "unigaze-flip", "unigaze-flip-cpu",
                                  "unigaze-noflip", "unigaze-noflip-cpu"}
    assert unigaze_extractor_key("unigaze") == ("unigaze-v1-norm600+iris", False)
    assert unigaze_extractor_key("unigaze-cpu") == ("unigaze-v1-norm600+iris", False)
    assert unigaze_extractor_key("unigaze-flip") == ("unigaze-v2-norm600+flip+iris", True)
    assert unigaze_extractor_key("unigaze-flip-cpu") == ("unigaze-v2-norm600+flip+iris", True)
    assert unigaze_extractor_key("unigaze-noflip") == ("unigaze-v1-norm600+iris", False)
    assert unigaze_extractor_key("unigaze-noflip-cpu") == ("unigaze-v1-norm600+iris", False)


torch = pytest.importorskip("torch", reason="PyTorch not installed (pip install -e .[deep])")


def _fake_engine(flip_tta, yaw_bias=0.0, pitch_bias=0.0):
    """A UniGazeBackend whose 'network' is mirror-antisymmetric in yaw (right-half minus left-half
    brightness) and mirror-symmetric in pitch (top minus bottom), plus constant biases. Records its inputs."""
    from eyetracker.backends import unigaze_backend as ub
    be = ub.UniGazeBackend.__new__(ub.UniGazeBackend)
    be.flip_tta = flip_tta
    be._torch, be._device, be._dtype = torch, torch.device("cpu"), torch.float32
    be._mean = torch.zeros(1, 3, 1, 1)
    be._std = torch.ones(1, 3, 1, 1)
    seen = []

    def model(x):
        seen.append(x.clone())
        g = x.mean(1)                                    # (B, H, W)
        h, w = g.shape[1:]
        yaw = g[:, :, w // 2:].mean((1, 2)) - g[:, :, :w // 2].mean((1, 2)) + yaw_bias
        pitch = g[:, :h // 2].mean((1, 2)) - g[:, h // 2:].mean((1, 2)) + pitch_bias
        return torch.stack([pitch, yaw], 1)
    be._model = model
    return be, seen


def _face():
    rng = np.random.default_rng(3)
    img = rng.integers(0, 120, (224, 224, 3), dtype=np.uint8)
    img[:100, 140:] += 120                               # bright upper-right: looks up and to one side
    return img


def test_tc_uni_11_flip_tta_batch_of_two_and_mirror_symmetry():
    """TC-UNI-11: with flip_tta the normalised face and its horizontal mirror run as ONE batch of 2
    (224×224 each, the second the mirror of the first); without it a batch of 1. Mirroring the input of
    a mirror-consistent network negates yaw and keeps pitch, so flip averaging leaves its output unchanged."""
    import cv2
    face = _face()
    on, seen_on = _fake_engine(True)
    off, seen_off = _fake_engine(False)
    p1, y1 = on.predict_normalised(face)
    p0, y0 = off.predict_normalised(face)
    assert len(seen_on) == 1 and tuple(seen_on[0].shape) == (2, 3, 224, 224)
    assert torch.equal(seen_on[0][1], torch.flip(seen_on[0][0], dims=[2]))     # mirror along the width
    assert len(seen_off) == 1 and tuple(seen_off[0].shape) == (1, 3, 224, 224)
    pm, ym = off.predict_normalised(cv2.flip(face, 1))
    assert abs(y0) > 0.05 and abs(p0) > 0.05
    assert ym == pytest.approx(-y0, abs=1e-6) and pm == pytest.approx(p0, abs=1e-6)
    assert y1 == pytest.approx(y0, abs=1e-6) and p1 == pytest.approx(p0, abs=1e-6)


def test_tc_uni_12_flip_tta_average_cancels_mirror_asymmetric_bias():
    """TC-UNI-12: averaging (pitch, yaw) with the mirror's (pitch, −yaw) cancels a yaw error that does not
    flip with the picture (e.g. a lamp reflection on one lens) and keeps a pitch bias (mirror-symmetric);
    the averaged result is the same for a face and its mirror up to the sign of yaw."""
    import cv2
    face = _face()
    clean, _ = _fake_engine(False)
    biased, _ = _fake_engine(False, yaw_bias=0.2, pitch_bias=0.1)
    tta, _ = _fake_engine(True, yaw_bias=0.2, pitch_bias=0.1)
    pc, yc = clean.predict_normalised(face)
    pb, yb = biased.predict_normalised(face)
    pt, yt = tta.predict_normalised(face)
    assert yb == pytest.approx(yc + 0.2, abs=1e-6)
    assert yt == pytest.approx(yc, abs=1e-6) and pt == pytest.approx(pc + 0.1, abs=1e-6)
    pm, ym = tta.predict_normalised(cv2.flip(face, 1))
    assert ym == pytest.approx(-yt, abs=1e-6) and pm == pytest.approx(pt, abs=1e-6)


def test_tc_uni_13_gaze_angles_denormalises_the_averaged_prediction(monkeypatch):
    """TC-UNI-13: gaze_angles feeds the flip-averaged normalised prediction through denormalize (output
    layout unchanged: (pitch, yaw) degrees in the real camera)."""
    from eyetracker.backends import face_normalize as fnm
    be, seen = _fake_engine(True)
    be._focal, be._K_cache = None, {}
    face = _face()
    R = _rot(5.0, -10.0, 2.0)
    monkeypatch.setattr(fnm, "normalize", lambda image, pts, K, origin=(0.0, 0.0): (face, R, 600.0))
    pn, yn = be.predict_normalised(face)
    p, y = be.gaze_angles(np.zeros((720, 1280, 3), np.uint8), np.zeros((6, 2)), (1280, 720))
    ep, ey = fnm.denormalize(pn, yn, R)
    assert (p, y) == pytest.approx((np.degrees(ep), np.degrees(ey)), abs=1e-9)
    assert tuple(seen[-1].shape) == (2, 3, 224, 224)


def test_tc_uni_08_network_shape_and_checkpoint_layout(tmp_path):
    """TC-UNI-08: 224×224 RGB → (batch, 2); parameter names follow the published checkpoint (timm layout,
    'vit.' prefix, 'gaze_fc' head) and its unused ImageNet head is skipped when loading."""
    from safetensors.torch import save_file

    from eyetracker.backends.unigaze_model import UniGaze, load_unigaze
    m = UniGaze().eval()
    with torch.inference_mode():
        assert m(torch.zeros(2, 3, 224, 224)).shape == (2, 2)
    keys = set(m.state_dict())
    for k in ("vit.patch_embed.proj.weight", "vit.cls_token", "vit.pos_embed", "vit.blocks.11.attn.qkv.weight",
              "vit.blocks.0.mlp.fc2.bias", "vit.norm.weight", "gaze_fc.weight"):
        assert k in keys
    assert m.state_dict()["vit.pos_embed"].shape == (1, 197, 768)
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    sd["vit.head.weight"] = torch.zeros(1000, 768)
    sd["vit.head.bias"] = torch.zeros(1000)
    f = tmp_path / "w.safetensors"
    save_file(sd, str(f))
    loaded = load_unigaze(str(f), torch.device("cpu"))
    x = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        assert torch.allclose(loaded(x), m(x), atol=1e-5)
