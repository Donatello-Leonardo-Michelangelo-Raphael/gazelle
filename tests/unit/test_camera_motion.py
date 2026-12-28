"""TC-MOV-*: has the camera moved since calibrating? (eyetracker/camera_motion.py)"""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from eyetracker.camera_motion import (  # noqa: E402
    MOVE_FRAC, SIG_H, SIG_W, CameraMoveMonitor, estimate_shift, person_mask, snapshot,
)


def _room(seed=0):
    rng = np.random.default_rng(seed)
    room = cv2.GaussianBlur((rng.random((900, 1700)) * 255).astype(np.uint8), (0, 0), 3)
    room = cv2.equalizeHist(room)
    for _ in range(60):
        cv2.rectangle(room, tuple(rng.integers(0, 1600, 2).tolist()), tuple(rng.integers(0, 1600, 2).tolist()),
                      int(rng.integers(0, 255)), 3)
    return room


ROOM = _room()


def _view(dx=0, dy=0, face_x=0.5, room=ROOM):
    """A 1280×720 camera picture of the room, shifted by (dx, dy) px, with a person (face + body)."""
    f = room[100 + dy:100 + dy + 720, 200 + dx:200 + dx + 1280].copy()
    cx = int(face_x * 1280)
    cv2.circle(f, (cx, 380), 160, 128, -1)                 # head (inside the head cut-out)
    f[620:, max(cx - 350, 0):cx + 350] = 90                  # shoulders, starting below the chin
    lm = np.array([[face_x - 0.11, 0.3], [face_x + 0.11, 0.75]])
    return cv2.cvtColor(f, cv2.COLOR_GRAY2BGR), lm


def test_tc_cam_01_background_shift_is_measured():
    """TC-MOV-01: a camera shift of the whole picture is measured within ~2 px (as a fraction of the width);
    no shift reads ~0."""
    ref = snapshot(*_view())
    assert estimate_shift(ref, snapshot(*_view())).frac < 0.002
    s = estimate_shift(ref, snapshot(*_view(dx=45)))
    assert s.dx * 1280 == pytest.approx(-45, abs=2) and abs(s.dy * 1280) < 2
    s = estimate_shift(ref, snapshot(*_view(dy=40)))
    assert s.dy * 1280 == pytest.approx(-40, abs=2)


def test_tc_cam_02_the_person_moving_is_not_a_camera_move():
    """TC-MOV-02: the face and body are masked out, so the person moving sideways gives no shift."""
    ref = snapshot(*_view())
    assert estimate_shift(ref, snapshot(*_view(face_x=0.40))).frac < 0.002
    m = person_mask(np.array([[0.4, 0.3], [0.6, 0.7]]))
    assert m.shape == (SIG_H, SIG_W) and m[SIG_H - 1, SIG_W // 2] == 0 and m[5, 5] == 255
    assert (person_mask(None) == 255).all()


def test_tc_cam_03_monitor_needs_a_persistent_shift_and_clears():
    """TC-MOV-03: 'moved' needs 6 of the last 8 checks past MOVE_FRAC (a one-off doesn't count) and clears
    once the camera is back."""
    mon = CameraMoveMonitor(snapshot(*_view()))
    assert mon.usable
    moved = snapshot(*_view(dx=int(1280 * MOVE_FRAC * 2)))
    still = snapshot(*_view(face_x=0.45))
    assert not mon.update(moved) and not any(mon.update(still) for _ in range(4))
    assert [mon.update(moved) for _ in range(6)][-1] is True
    assert mon.last.frac >= MOVE_FRAC
    assert [mon.update(still) for _ in range(8)][-1] is False


def test_tc_cam_04_plain_wall_gives_no_verdict():
    """TC-MOV-04: a featureless background can't be matched: the check is unusable and never fires."""
    plain = np.full((900, 1700), 120, np.uint8)
    mon = CameraMoveMonitor(snapshot(*_view(room=plain)))
    assert not mon.usable
    assert not any(mon.update(snapshot(*_view(dx=80, room=plain))) for _ in range(8))


def test_tc_mov_05_stored_snapshot_has_the_person_blanked_out():
    """TC-MOV-05: privacy: the snapshot (saved in the profile) is black wherever the person is, and the
    mask marks those pixels as not background."""
    frame, lm = _view()
    snap = snapshot(frame, lm)
    person = person_mask(lm) == 0
    assert person.any() and (snap.image[person] == 0).all() and (snap.mask[person] == 0).all()


def _white_room(kind):
    """A bright, nearly plain wall like the user's: optionally a slanted ceiling line and a door frame."""
    r = np.full((1000, 1800), 235, np.uint8)
    if kind in ("ceiling+door", "ceiling"):
        cv2.fillPoly(r, [np.array([[0, 0], [1800, 0], [1800, 120], [0, 260]])], 205)
    if kind == "ceiling+door":
        cv2.rectangle(r, (150, 330), (330, 1000), 190, -1)
        cv2.rectangle(r, (150, 330), (330, 1000), 150, 6)
        cv2.rectangle(r, (1500, 600), (1800, 1000), 120, -1)
    return cv2.GaussianBlur(r, (0, 0), 2)


def _close_view(r, dx=0, dy=0, fx=0.47, fy=0.53, size=0.37, seed=0, gain=1.0):
    """Sitting close: the face is 37 % of the picture width; head, hair, neck and shoulders drawn."""
    rng = np.random.default_rng(seed)
    f = r[150 + dy:150 + dy + 720, 250 + dx:250 + dx + 1280].astype(np.float32) * gain
    fw, fh = size, size * 1280 / 720 * 1.25
    x0, x1, y0, y1 = fx - fw / 2, fx + fw / 2, fy - fh / 2, fy + fh / 2
    cx, cy = int(fx * 1280), int(fy * 720)
    cv2.ellipse(f, (cx, int((y0 + 0.2 * fh) * 720)), (int(fw * 768), int(fh * 432)), 0, 180, 360, 60, -1)
    cv2.rectangle(f, (int((x0 - 0.1 * fw) * 1280), int((y0 + 0.2 * fh) * 720)),
                  (int((x1 + 0.1 * fw) * 1280), int((y0 + 0.5 * fh) * 720)), 60, -1)
    cv2.ellipse(f, (cx, cy + 10), (int(fw * 640), int(fh * 360)), 0, 0, 360, 150, -1)
    sh = int((y1 + 0.3 * fh) * 720)
    cv2.rectangle(f, (int((x0 - fw) * 1280), sh), (int((x1 + fw) * 1280), 720), 70, -1)
    cv2.rectangle(f, (int((x0 + 0.25 * fw) * 1280), int(y1 * 720) - 5), (int((x1 - 0.25 * fw) * 1280), sh), 140, -1)
    f += rng.normal(0, 3.0, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8), np.array([[x0, y0], [x1, y1]])


def test_tc_mov_06_sitting_close_in_front_of_a_white_wall():
    """TC-MOV-06: face 37 % of the picture, a white wall with only a ceiling line and a door frame: usable;
    the person leaning in / sitting back / moving sideways or lower, or the light dimming, reads still;
    camera moves of 3-8 % (turn, lid tilt, both) are measured within 3 px and read MOVED."""
    r = _white_room("ceiling+door")
    ref = snapshot(*_close_view(r))
    mon = CameraMoveMonitor(ref)
    assert mon.usable and mon.directions == 2 and mon.describe().startswith("on:")
    for kw in (dict(size=0.42), dict(size=0.32), dict(fx=0.53), dict(fy=0.58), dict(gain=0.85, seed=3)):
        s = estimate_shift(ref, snapshot(*_close_view(r, **kw)))
        assert s is not None and s.frac < 0.005, kw
    for dx, dy in ((-51, 0), (0, -43), (38, 0), (102, 20)):
        s = estimate_shift(ref, snapshot(*_close_view(r, dx=dx, dy=dy, size=0.40)))
        assert s is not None and s.frac >= MOVE_FRAC
        assert s.dx * 1280 == pytest.approx(-dx, abs=3) and s.dy * 1280 == pytest.approx(-dy, abs=3)


def test_tc_mov_07_one_line_only_trusts_the_shift_across_it():
    """TC-MOV-07: only a ceiling line in view (aperture problem): one constrained direction; a camera turn
    along the line can't be measured and never counts (no false alarm), a lid tilt across it does."""
    r = _white_room("ceiling")
    ref = snapshot(*_close_view(r))
    mon = CameraMoveMonitor(ref)
    assert mon.usable and mon.directions == 1
    assert estimate_shift(ref, snapshot(*_close_view(r, dx=51))).frac < MOVE_FRAC
    assert estimate_shift(ref, snapshot(*_close_view(r, dy=-43))).frac >= MOVE_FRAC
    plain = CameraMoveMonitor(snapshot(*_close_view(_white_room("plain"))))
    assert not plain.usable and plain.describe().startswith("off: too little")


def test_tc_mov_08_old_snapshots_are_not_compared():
    """TC-MOV-08: a profile's snapshot from before v2 (no version field when unpickled) is marked outdated:
    the check stays off and says how to refresh it."""
    from eyetracker.camera_motion import BackgroundRef
    snap = snapshot(*_view())
    old = BackgroundRef(image=snap.image, mask=snap.mask)
    del old.__dict__["version"]
    mon = CameraMoveMonitor(old)
    assert mon.outdated and not mon.usable and "older version" in mon.describe()
