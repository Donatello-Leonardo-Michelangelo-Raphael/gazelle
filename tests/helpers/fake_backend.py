"""Test doubles that stand in for the camera and the gaze backends."""
from __future__ import annotations

from typing import Iterable

import numpy as np


class FakeBackend:
    """A GazeBackend that ignores the frame and replays a scripted list of FeatureResults.

    Lets integration tests drive the *real* GazeEngine (regressor, gate, filters)
    with a precisely known gaze path.
    """

    name = "fake"

    def __init__(self, script: Iterable, n_features: int = 19):
        self._script = iter(script)
        self.feature_names = [f"f{i}" for i in range(n_features)]
        self.calls = 0
        self.closed = False

    def extract(self, frame):  # noqa: ARG002 - frame intentionally ignored
        self.calls += 1
        return next(self._script)

    def close(self) -> None:
        self.closed = True


class FakeCapture:
    """Minimal stand-in for cv2.VideoCapture used by CameraStream tests.

    Produces solid-colour frames whose pixel value is the frame counter,
    so tests can tell which frame they received.
    """

    def __init__(self, index: int = 0, *args, opens: bool = True, width: int = 640,
                 height: int = 480, fail_after: int | None = None, **kwargs):
        self.index = index
        self._opens = opens
        self._w, self._h = width, height
        self._count = 0
        self._fail_after = fail_after
        self.released = False
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:  # noqa: N802 - mirrors OpenCV API
        return self._opens and not self.released

    def set(self, prop: int, value: float) -> bool:
        self.props[prop] = value
        return True

    def read(self):
        if not self.isOpened() or (self._fail_after is not None and self._count >= self._fail_after):
            return False, None
        self._count += 1
        frame = np.full((self._h, self._w, 3), self._count % 256, dtype=np.uint8)
        return True, frame

    def release(self) -> None:
        self.released = True


def capture_factory(**kwargs):
    """Return a factory compatible with CameraStream(capture_factory=...)."""
    created: list[FakeCapture] = []

    def factory(index, *args, **kw):
        cap = FakeCapture(index, *args, **{**kwargs, **kw})
        created.append(cap)
        return cap

    factory.created = created  # type: ignore[attr-defined]
    return factory
