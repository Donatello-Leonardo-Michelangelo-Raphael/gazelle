"""Synthetic per-eye signals with MediaPipe's measured blendshape cross-talk ("leak").

During a wink the CLOSED eye's eyeBlink reaches only a moderate value while the OPEN eye's rises too; the
EARs separate cleanly. The numbers below are made up to show that effect. This module models it, plus squint
co-activation (the open eye narrows a little during a wink), looking down (both blendshapes rise, the
EARs drop) and the usual frame noise. Deterministic for a given seed. No camera, no Qt.

    LeakyFace          the person: per-eye open EAR, leak, noise
    Event              one physical closure (start, end, depth left, depth right, ramp)
    LeakyFace.frames   [(t, EyeSignals)] at 30 fps for a list of events
    calibration_step   labelled (label, t, EyeSignals) like the calibration's wink step
    natural_events     spontaneous blinks (some incomplete / asymmetric, some in pairs), squints, looks down
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FPS = 30.0
DT = 1.0 / FPS


@dataclass
class Event:
    start: float
    end: float
    depth_l: float          # physical closure 0..1 of the person's left eye
    depth_r: float
    ramp: float = 0.05      # lid travel time at each end (s)
    kind: str = "close"     # "close" | "squint" | "down"


@dataclass
class LeakyFace:
    ear_open_l: float = 0.27
    ear_open_r: float = 0.27
    ear_closed: float = 0.10
    blink_open: float = 0.07
    blink_gain: float = 0.55      # own closure -> own eyeBlink (closed eye of a wink reaches ~0.6)
    leak: float = 0.35            # the OTHER eye's closure -> this eyeBlink (open eye of a wink ~0.43)
    squint_ear: float = 0.10      # the open eye's EAR narrows by this fraction during a wink
    blink_noise: float = 0.025
    ear_noise: float = 0.006
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    def _level(self, t: float, events) -> tuple[float, float, float, float]:
        """(closure_l, closure_r, squint, down) at time t."""
        cl = cr = sq = dn = 0.0
        for e in events:
            if t < e.start - e.ramp or t > e.end + e.ramp:
                continue
            if t < e.start:
                f = 1.0 - (e.start - t) / e.ramp
            elif t > e.end:
                f = 1.0 - (t - e.end) / e.ramp
            else:
                f = 1.0
            f = max(0.0, min(1.0, f))
            if e.kind == "close":
                cl, cr = max(cl, f * e.depth_l), max(cr, f * e.depth_r)
            elif e.kind == "squint":
                sq = max(sq, f * e.depth_l)
            elif e.kind == "down":
                dn = max(dn, f * e.depth_l)
        return cl, cr, sq, dn

    def signals(self, cl: float, cr: float, sq: float = 0.0, dn: float = 0.0):
        from eyetracker.backends.base import EyeSignals
        r = self.rng
        bo = self.blink_open + 0.25 * dn + 0.12 * sq
        blink_l = bo + self.blink_gain * cl + self.leak * cr + r.normal(0, self.blink_noise)
        blink_r = bo + self.blink_gain * cr + self.leak * cl + r.normal(0, self.blink_noise)
        # a full both-eye blink saturates near 0.95 (the leak adds on top of the own closure)
        blink_l, blink_r = (float(np.clip(b, 0.0, 0.97)) for b in (blink_l, blink_r))
        shrink = 1.0 - 0.25 * dn - 0.12 * sq
        ear_l = (self.ear_open_l * shrink - (self.ear_open_l * shrink - self.ear_closed) * cl) \
            * (1.0 - self.squint_ear * cr * (1.0 - cl)) + r.normal(0, self.ear_noise)
        ear_r = (self.ear_open_r * shrink - (self.ear_open_r * shrink - self.ear_closed) * cr) \
            * (1.0 - self.squint_ear * cl * (1.0 - cr)) + r.normal(0, self.ear_noise)
        squint_l = float(np.clip(0.08 + 0.2 * cl + 0.35 * cr + 0.4 * sq + r.normal(0, 0.02), 0, 1))
        squint_r = float(np.clip(0.08 + 0.2 * cr + 0.35 * cl + 0.4 * sq + r.normal(0, 0.02), 0, 1))
        return EyeSignals(ear_l=float(max(ear_l, 0.02)), ear_r=float(max(ear_r, 0.02)),
                          blink_l=blink_l, blink_r=blink_r, squint_l=squint_l, squint_r=squint_r)

    def frames(self, duration: float, events, t0: float = 0.0):
        out = []
        n = int(round(duration * FPS))
        for k in range(n):
            t = t0 + k * DT + 1e-6
            out.append((t, self.signals(*self._level(t, events))))
        return out


def wink(side: str, start: float, dur: float = 0.3) -> Event:
    return Event(start, start + dur, 1.0 if side == "left" else 0.0, 1.0 if side == "right" else 0.0)


def blink(start: float, dur: float = 0.15, depth_l: float = 1.0, depth_r: float = 1.0) -> Event:
    return Event(start, start + dur, depth_l, depth_r, ramp=0.04)


def double_blink(start: float, gap: float = 0.18, dur: float = 0.15) -> list[Event]:
    return [blink(start, dur), blink(start + dur + gap, dur)]


def calibration_step(face: LeakyFace, seed: int = 1, cues: int = 3, open_s: float = 0.9,
                     open_settle_s: float = 0.35, wink_s: float = 1.3, double_s: float = 1.5):
    """Labelled samples like the calibration's wink step (routine.Phase.GESTURE): rest "open" → cue,
    3 × each of wink_left / wink_right / double_blink, then a last rest. The first ``open_settle_s`` of
    each rest is dropped, as the SampleCollector does. Reaction 0.25-0.55 s, winks 0.25-0.5 s."""
    rng = np.random.default_rng(seed)
    segs: list[tuple[str, float, float, float]] = []      # label, start, dur, settle
    events: list[Event] = []
    t = 0.0
    for label in ("wink_left", "wink_right", "double_blink"):
        for _ in range(cues):
            segs.append(("open", t, open_s, open_settle_s))
            t += open_s
            cue = double_s if label == "double_blink" else wink_s
            start = t + rng.uniform(0.25, 0.55)
            if label == "double_blink":
                events += double_blink(start, gap=rng.uniform(0.1, 0.22), dur=rng.uniform(0.12, 0.2))
            else:
                events.append(wink(label.split("_")[1], start, rng.uniform(0.25, 0.5)))
            segs.append((label, t, cue, 0.0))
            t += cue
    segs.append(("open", t, open_s, open_settle_s))
    t += open_s
    out = []
    for tt, eyes in face.frames(t, events):
        for label, s, d, settle in segs:
            if s <= tt < s + d:
                if tt - s >= settle:
                    out.append((label, tt, eyes))
                break
    return out


def natural_events(duration: float, seed: int = 2, blink_rate_per_min: float = 18.0,
                   pair_frac: float = 0.15, incomplete_frac: float = 0.3, asym_frac: float = 0.15,
                   squints_per_min: float = 2.0, downs_per_min: float = 2.0) -> list[Event]:
    """Spontaneous behaviour, no gestures: blinks (100-300 ms; some incomplete, some asymmetric, some in
    quick pairs 0.15-0.6 s apart), squints and glances down at the keyboard."""
    rng = np.random.default_rng(seed)
    ev: list[Event] = []
    t = 0.5
    while t < duration - 1.0:
        t += rng.exponential(60.0 / blink_rate_per_min)
        if t >= duration - 1.0:
            break
        dur = rng.uniform(0.1, 0.3)
        dl = dr = 1.0
        if rng.random() < incomplete_frac:
            dl = dr = rng.uniform(0.5, 0.85)
        if rng.random() < asym_frac:                    # one lid lags / stops short
            if rng.random() < 0.5:
                dl *= rng.uniform(0.6, 0.9)
            else:
                dr *= rng.uniform(0.6, 0.9)
        ev.append(blink(t, dur, dl, dr))
        if rng.random() < pair_frac:
            gap = rng.uniform(0.15, 0.6)
            ev.append(blink(t + dur + gap, rng.uniform(0.1, 0.25)))
            t += dur + gap + 0.3
    for kind, rate, depth in (("squint", squints_per_min, (0.5, 1.0)), ("down", downs_per_min, (0.6, 1.0))):
        n = rng.poisson(rate * duration / 60.0)
        for s in rng.uniform(0.5, duration - 3.0, n):
            ev.append(Event(s, s + rng.uniform(0.5, 2.5), rng.uniform(*depth), 0.0, ramp=0.15, kind=kind))
    return ev
