"""TC-L2C-*: vendored L2CS-Net network + face-crop maths (CPU only; skips without torch).

"""
import numpy as np
import pytest

from eyetracker.backends.l2cs_backend import face_crop_box  # pure NumPy, always testable


def test_tc_l2c_01_face_crop_is_square_and_centred():
    """TC-L2C-01: crop box is square around the landmark extent, in pixels."""
    lm = np.array([[0.4, 0.3, 0], [0.6, 0.3, 0], [0.5, 0.7, 0]])   # 128 px wide, 192 px tall at 640×480
    x1, y1, x2, y2 = face_crop_box(lm, 640, 480)
    assert (x2 - x1) == pytest.approx(192, abs=2) and (y2 - y1) == pytest.approx(192, abs=2)
    assert (x1 + x2) / 2 == pytest.approx(320, abs=2) and (y1 + y2) / 2 == pytest.approx(240, abs=2)


def test_tc_l2c_02_face_crop_clipped_to_frame():
    """TC-L2C-02: a face at the frame edge never yields out-of-bounds coordinates."""
    lm = np.array([[0.0, 0.0, 0], [0.1, 0.2, 0]])
    x1, y1, x2, y2 = face_crop_box(lm, 640, 480)
    assert x1 >= 0 and y1 >= 0 and x2 <= 640 and y2 <= 480 and x2 > x1 and y2 > y1


torch = pytest.importorskip("torch", reason="PyTorch not installed (pip install -e .[deep])")
from eyetracker.backends.l2cs_model import L2CS, NUM_BINS, bins_to_degrees  # noqa: E402


def test_tc_l2c_03_network_shapes():
    """TC-L2C-03: 448×448 RGB batch → two (batch, 90) logit tensors."""
    m = L2CS().eval()
    with torch.inference_mode():
        yaw, pitch = m(torch.zeros(2, 3, 448, 448))
    assert yaw.shape == (2, NUM_BINS) and pitch.shape == (2, NUM_BINS)


def test_tc_l2c_04_bins_to_degrees():
    """TC-L2C-04: a one-hot bin k maps to k·4 − 180 degrees; uniform logits map to the centre."""
    logits = torch.full((3, NUM_BINS), -1e4)
    for row, k in enumerate((0, 45, 89)):
        logits[row, k] = 1e4
    deg = bins_to_degrees(logits)
    assert deg.tolist() == pytest.approx([-180.0, 0.0, 176.0])
    assert float(bins_to_degrees(torch.zeros(1, NUM_BINS))[0]) == pytest.approx(-2.0)   # mean idx 44.5


def test_tc_l2c_05_checkpoint_keys_match():
    """TC-L2C-05: the vendored network's parameter names match the official checkpoint layout."""
    keys = set(L2CS().state_dict())
    for k in ("conv1.weight", "layer4.2.bn3.running_var", "fc_yaw_gaze.weight", "fc_pitch_gaze.bias"):
        assert k in keys


def test_tc_l2c_06_face_crop_is_blurred_before_the_network():
    """TC-L2C-06: the 448×448 face crop gets the PRE_BLUR_SIGMA Gaussian blur before L2CS (it cuts the
    fixation noise roughly in half on real recordings); profiles are tagged with PREPROCESS."""
    torch = pytest.importorskip("torch")
    import cv2
    import numpy as np
    from eyetracker.backends import l2cs_backend as lb
    from eyetracker.backends.base import backend_preprocess
    assert lb.PRE_BLUR_SIGMA > 0 and lb.PREPROCESS == f"blur{lb.PRE_BLUR_SIGMA:g}+iris"
    assert backend_preprocess("l2cs") == lb.PREPROCESS and backend_preprocess("mediapipe") == ""
    be = lb.L2CSBackend.__new__(lb.L2CSBackend)              # no weights: a fake network records its input
    seen = []

    def model(x):
        seen.append(x.clone())
        z = torch.zeros(1, 90)
        return z, z
    be._torch, be._device, be._model = torch, torch.device("cpu"), model
    be._mean, be._std = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
    crop = np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    be._gaze_angles(crop)
    got = seen[0][0].permute(1, 2, 0).numpy() * 255.0
    resized = cv2.resize(crop, (448, 448), interpolation=cv2.INTER_LINEAR)
    want = cv2.cvtColor(cv2.GaussianBlur(resized, (0, 0), lb.PRE_BLUR_SIGMA), cv2.COLOR_BGR2RGB)
    assert np.abs(got - want).max() < 1.0
    assert got.std() < 0.5 * cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(float).std()


def test_tc_l2c_07_iris_columns_appended_from_the_mediapipe_pass():
    """TC-L2C-07: extract() appends the 12 MediaPipe iris/eyeLook columns (IRIS_FEATURES order) after the
    9 L2CS columns, which keep their positions; without MediaPipe features they are zeros."""
    import numpy as np
    from eyetracker.backends import l2cs_backend as lb
    from eyetracker.backends.base import FeatureResult
    from eyetracker.backends.mediapipe_backend import FEATURE_NAMES as MP_NAMES
    assert lb.FEATURE_NAMES[:9] == ["gaze_pitch", "gaze_yaw", "face_cx", "face_cy", "face_size",
                                    "head_yaw", "head_pitch", "head_roll", "ear"]
    assert lb.FEATURE_NAMES[9:] == list(lb.IRIS_FEATURES) and len(lb.FEATURE_NAMES) == 21

    class FakeEyes:
        feature_names = MP_NAMES

        def __init__(self, features):
            self.features = features

        def extract(self, frame):
            lm = np.tile([0.5, 0.5, 0.0], (478, 1)); lm[:10, :2] = 0.3; lm[10:20, :2] = 0.7
            return FeatureResult(features=self.features, face_found=True, eye_openness=0.3,
                                 head_pose=(0.0, 0.0, 0.0), landmarks=lm)

    be = lb.L2CSBackend.__new__(lb.L2CSBackend)
    be._gaze_angles = lambda crop: (4.5, -9.0)
    mp = np.arange(len(MP_NAMES), dtype=float)
    be._eyes = FakeEyes(mp)
    r = be.extract(np.zeros((720, 1280, 3), np.uint8))
    assert r.features[0] == 0.1 and r.features[1] == -0.2 and r.features[8] == 0.3
    assert list(r.features[9:]) == [mp[MP_NAMES.index(n)] for n in lb.IRIS_FEATURES]
    be._eyes = FakeEyes(None)
    assert (be.extract(np.zeros((720, 1280, 3), np.uint8)).features[9:] == 0).all()
