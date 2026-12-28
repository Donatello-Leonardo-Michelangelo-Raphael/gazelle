"""Accuracy / precision / data-loss maths for the accuracy test and validation.

"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from eyetracker.model.onscreen import GazeState


@dataclass
class TargetResult:
    target: tuple[float, float]
    mean_gaze: tuple[float, float] | None
    error_px: float | None
    precision_px: float | None
    n_samples: int


@dataclass
class AccuracyReport:
    mean_error_px: float
    mean_error_deg: float
    precision_rms_px: float
    data_loss_pct: float
    targets: list[TargetResult]


def compute_accuracy(targets, samples_per_target, px_per_deg: float) -> AccuracyReport:
    if len(targets) != len(samples_per_target):
        raise ValueError(f"{len(targets)} targets but {len(samples_per_target)} sample lists")
    results, errors, sq_dev = [], [], []
    total = valid_total = 0
    for target, samples in zip(targets, samples_per_target):
        total += len(samples)
        pts = np.array([(s.x, s.y) for s in samples
                        if s.state is GazeState.ON_SCREEN and s.x is not None], float).reshape(-1, 2)
        valid_total += len(pts)
        if len(pts) == 0:
            results.append(TargetResult(tuple(target), None, None, None, 0))
            continue
        mean = pts.mean(axis=0)
        dev = np.linalg.norm(pts - mean, axis=1)
        err = float(np.linalg.norm(mean - np.asarray(target, float)))
        errors.append(err)
        sq_dev.extend(dev ** 2)
        results.append(TargetResult(tuple(target), (float(mean[0]), float(mean[1])), err,
                                    float(np.sqrt(np.mean(dev ** 2))), len(pts)))
    mean_err = float(np.mean(errors)) if errors else math.nan
    return AccuracyReport(
        mean_error_px=mean_err,
        mean_error_deg=mean_err / px_per_deg if px_per_deg else math.nan,
        precision_rms_px=float(np.sqrt(np.mean(sq_dev))) if sq_dev else math.nan,
        data_loss_pct=100.0 * (total - valid_total) / total if total else 0.0,
        targets=results,
    )
