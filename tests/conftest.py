"""Shared pytest fixtures for the eye-tracker test-suite.

Fixture map
-----------
isolated_home      (autouse) EYETRACKER_HOME -> tmp dir; real %APPDATA% is never touched
screen             ScreenRect(0, 0, 1920, 1080)
subject            SyntheticSubject (deterministic fake person)
on_off_data        synthetic ON + OFF datasets from the subject
trained_profile    a GazeProfile fitted on the subject (regressor + classifier + thresholds)
frame              a dummy BGR frame (FakeBackend ignores it)
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from helpers.synthetic import EAR_CLOSED, EAR_OPEN, SCREEN_H, SCREEN_W, SyntheticSubject

# UI tests must never pop up real windows.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Point the app's data folder at a temp dir for every test."""
    home = tmp_path / "EyeTrackerHome"
    home.mkdir()
    monkeypatch.setenv("EYETRACKER_HOME", str(home))
    return home


@pytest.fixture
def screen():
    geometry = pytest.importorskip("eyetracker.geometry", reason="eyetracker.geometry not implemented yet")
    return geometry.ScreenRect(0, 0, SCREEN_W, SCREEN_H)


@pytest.fixture
def subject():
    return SyntheticSubject(seed=0)


@pytest.fixture
def on_off_data(subject):
    X_on, Y_on = subject.on_screen_dataset(n=1500)
    X_off, off_labels = subject.off_screen_dataset(per_label=90)
    return {"X_on": X_on, "Y_on": Y_on, "X_off": X_off, "off_labels": off_labels}


@pytest.fixture
def trained_profile(screen, subject, on_off_data):
    """A GazeProfile trained directly on synthetic data (bypasses the calibration UI)."""
    reg_mod = pytest.importorskip("eyetracker.model.regressor", reason="regressor not implemented yet")
    on_mod = pytest.importorskip("eyetracker.model.onscreen", reason="onscreen not implemented yet")
    prof_mod = pytest.importorskip("eyetracker.model.profile", reason="profile not implemented yet")

    reg = reg_mod.GazeRegressor().fit(on_off_data["X_on"], on_off_data["Y_on"])
    raw_on = reg.predict(on_off_data["X_on"])
    raw_off = reg.predict(on_off_data["X_off"])
    feats = np.vstack([on_off_data["X_on"], on_off_data["X_off"]])
    raw = np.vstack([raw_on, raw_off])
    labels = np.r_[np.ones(len(raw_on), bool), np.zeros(len(raw_off), bool)]
    clf = on_mod.OnScreenClassifier().fit(feats, raw, labels, screen)

    return prof_mod.GazeProfile(
        backend="fake",
        camera_name="Synthetic Cam",
        screen=screen,
        feature_names=[f"f{i}" for i in range(subject.n_features)],
        regressor=reg,
        classifier=clf,
        ear_threshold=(EAR_OPEN + EAR_CLOSED) / 2,
    )


@pytest.fixture
def frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)
