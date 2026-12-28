"""TC-PTR-12: pointer labels wired into the running app (collected + logged, never learned from yet).

Reuses the faked app from test_app_sessions (camera worker and engines faked out).
"""
import numpy as np
import pytest

pytest.importorskip("pytestqt", reason="pytest-qt not installed")
pytest.importorskip("eyetracker.recording.pointer_labels", reason="pointer labels not implemented yet")
import eyetracker.app as appmod  # noqa: E402
from integration.test_app_sessions import app  # noqa: E402,F401 - the shared fixture

pytestmark = pytest.mark.ui


def test_tc_ptr_12_app_logs_pointer_labels_but_learns_only_from_clicks(app):  # noqa: F811
    """TC-PTR-12: while tracking, a pointing movement that stops is logged as a move_end label (weight 0.6)
    but does not change the live corrector; the listener's pointer feed is on only while learning."""
    from eyetracker.model.onscreen import GazeState
    from eyetracker.model.profile import clicks_path
    from eyetracker.pipeline import GazeSample
    from eyetracker.recording.click_log import load_clicks

    assert not app.listener.pointer_events_enabled
    app.start_tracking()
    assert app.listener.pointer_events_enabled
    scr = app.screen
    dpr = appmod.QApplication.primaryScreen().devicePixelRatio()
    p0 = (scr.x + 0.2 * scr.width, scr.y + 0.5 * scr.height)
    p1 = (scr.x + 0.7 * scr.width, scr.y + 0.4 * scr.height)
    t0 = 100.0
    events = [(t0 + 0.5, "move", p0)]
    for i in range(1, 51):                                     # 0.4 s minimum-jerk movement at 125 Hz
        s = i / 50
        f = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        events.append((t0 + 1.0 + 0.4 * s, "move", (p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1]))))
    events += [(t0 + i / 30, "sample", None) for i in range(120)]
    events.sort(key=lambda e: e[0])
    for t, kind, p in events:
        if kind == "move":
            app._on_pointer_move(p[0] * dpr, p[1] * dpr, t)
        else:
            raw0 = p1 if t >= t0 + 1.15 else p0                # the eyes are on the target before the cursor
            app._on_sample(GazeSample(t, GazeState.ON_SCREEN, *raw0, None, raw0, np.zeros(9), 0.3, 30.0,
                                      False, raw0))
    assert app._corrector.n_accepted == 0                      # weak labels are never learned from (yet)
    cam, engine = app._camera.name, app._choice.backend
    app.stop_tracking()
    assert not app.listener.pointer_events_enabled
    d = load_clicks(clicks_path(cam, engine))
    assert list(d["kind"]) == ["move_end"] and d["weight"][0] == pytest.approx(0.6)
    assert (d["click_x"][0], d["click_y"][0]) == pytest.approx(p1, abs=1.0) and d["accepted"][0] == 1.0
