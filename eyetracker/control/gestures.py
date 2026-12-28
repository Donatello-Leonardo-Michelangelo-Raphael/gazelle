"""Wink and double-blink gestures from the per-eye ``EyeSignals``.

Gestures (the user's own left/right eye):

- ``LEFT_CLICK``: the left eye shuts while the right stays open, for
  ``min_closed_s``..``max_wink_s`` (80-800 ms).
- ``RIGHT_CLICK``: the mirror case.
- ``DOUBLE_CLICK``: two both-eye closures, each at most ``max_blink_s``, the
  second starting at most ``double_gap_s`` after the first reopened.

Every gesture fires on *reopen* (for the double, on the second reopen), because
the gaze is unreliable while an eye is shut.

Closure score (per eye, 0 = open, 1 = shut)::

    ear_term = clip((ear_open - ear) / (ear_open * (1 - EAR_CLOSED_RATIO)), 0, 1)
    closure  = clip(w_blink * blink + (1 - w_blink) * ear_term, 0, 1)

``blink`` is MediaPipe's ``eyeBlink`` blendshape, ``ear`` the eye aspect ratio.
``w_blink`` defaults to W_BLINK (0.7); ``fit_thresholds`` tries 0.7 / 0.5 / 0.3
and keeps the one that separates the user's winks best, because the eyeBlink
blendshapes leak between the eyes (a wink's open eye also
reads higher than at rest; the EARs separate cleanly).
A wink also needs the closing eye's peak to exceed the other eye's peak by
WINK_MIN_CONTRAST × (closed - open) (both lids drooping is not a wink).
The EAR is normalised per eye by that eye's
learned open EAR (``GestureThresholds.ear_open_l/_r``): it counts as fully
shut at ``EAR_CLOSED_RATIO`` (35 %) of the open value. If one of the two inputs
is missing (NaN, or EAR <= 0) the other is used alone.

The per-eye thresholds ``closed_*`` / ``open_*`` apply to that score with
hysteresis: an eye becomes "closed" when its score reaches ``closed_*`` and is
"open" again once it drops to ``open_*`` or below. The ``_l`` / ``_r`` fields
belong to the ``EyeSignals`` channels ``*_l`` / ``*_r``; ``swap_lr`` only swaps
which click each channel produces (for a backend whose sides come out
mirrored). Pure Python + numpy, no Qt.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace
from enum import Enum
from typing import Any, Iterable, Sequence

import numpy as np

from eyetracker.backends.base import EyeSignals

# Closure-score formula
W_BLINK = 0.7               # weight of the blendshape; the EAR term gets the rest
EAR_CLOSED_RATIO = 0.35     # EAR of a shut eye, as a fraction of its open EAR
DEFAULT_EAR_OPEN = 0.28

# Recogniser rules
WINK_OTHER_MAX_FRAC = 0.85  # during a wink the other eye's peak must stay below
                            # open + 0.85 * (closed - open) of its own thresholds
MAX_FRAME_GAP_S = 0.25      # a longer gap between frames aborts an open episode
WINK_MIN_CONTRAST = 1.0     # a wink's closing eye must peak above the other eye's peak by at least
                            # this × (closed - open) of its own thresholds (both lids drooping, e.g.
                            # looking down, is not a wink)

# fit_thresholds
MIN_SPAN = 0.15             # open -> closed separation below this = unusable eye data
CLOSED_FRAC = 0.55          # closed threshold at 55 % of the open->shut span
OPEN_FRAC = 0.25            # reopen threshold at 25 %
CLOSED_FRAC_MAX = 0.85      # never raise the closed threshold above 85 %
SWAP_MIN_EVIDENCE = 0.1
W_BLINK_CANDIDATES = (0.7, 0.5, 0.3)   # blendshape weights fit_thresholds tries (W_BLINK first)
SEP_MIN_GAIN = 0.03         # another weight must widen the open/closed separation by this much


class Gesture(Enum):
    LEFT_CLICK = "left_click"
    RIGHT_CLICK = "right_click"
    DOUBLE_CLICK = "double_click"


# ----------------------------------------------------------------------------
# Closure score
# ----------------------------------------------------------------------------
def _finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def closure_score(blink: float, ear: float, ear_open: float = DEFAULT_EAR_OPEN,
                  w_blink: float = W_BLINK) -> float:
    """One eye's closure, 0 = open, 1 = shut (formula in the module docstring; ``w_blink`` is W_BLINK,
    learned per person by ``fit_thresholds``)."""
    have_blink = _finite(blink)
    have_ear = _finite(ear) and float(ear) > 0.0 and _finite(ear_open) and float(ear_open) > 0.0
    ear_term = 0.0
    if have_ear:
        ear_term = (float(ear_open) - float(ear)) / (float(ear_open) * (1.0 - EAR_CLOSED_RATIO))
        ear_term = min(1.0, max(0.0, ear_term))
    if have_blink and have_ear:
        s = w_blink * float(blink) + (1.0 - w_blink) * ear_term
    elif have_blink:
        s = float(blink)
    elif have_ear:
        s = ear_term
    else:
        s = 0.0
    return min(1.0, max(0.0, s))


def closure_scores(eyes: EyeSignals, th: "GestureThresholds") -> tuple[float, float]:
    """(left-channel, right-channel) closure scores for one frame."""
    return (closure_score(eyes.blink_l, eyes.ear_l, th.ear_open_l, th.w_blink),
            closure_score(eyes.blink_r, eyes.ear_r, th.ear_open_r, th.w_blink))


# ----------------------------------------------------------------------------
# Thresholds
# ----------------------------------------------------------------------------
@dataclass
class GestureThresholds:
    closed_l: float = 0.5
    closed_r: float = 0.5
    open_l: float = 0.3
    open_r: float = 0.3
    min_closed_s: float = 0.08
    max_wink_s: float = 0.8
    max_blink_s: float = 0.4
    double_gap_s: float = 0.3
    swap_lr: bool = False
    # Per-eye open EAR used to normalise the EAR term of the closure score.
    ear_open_l: float = DEFAULT_EAR_OPEN
    ear_open_r: float = DEFAULT_EAR_OPEN
    # Blendshape weight of the closure score (the EAR term gets 1 - w_blink); fit_thresholds picks it.
    w_blink: float = W_BLINK

    @classmethod
    def default(cls) -> "GestureThresholds":
        return cls()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "GestureThresholds":
        """Back-compatible: unknown keys are ignored, missing or bad ones get defaults."""
        out = cls()
        if not d:
            return out
        for f in fields(cls):
            if f.name not in d:
                continue
            v = d[f.name]
            try:
                if f.name == "swap_lr":
                    v = bool(v)
                else:
                    v = float(v)
                    if not math.isfinite(v):
                        continue
            except (TypeError, ValueError):
                continue
            setattr(out, f.name, v)
        return out

    def closed(self, ch: int) -> float:
        return self.closed_l if ch == 0 else self.closed_r

    def opened(self, ch: int) -> float:
        """Reopen threshold, always strictly below the closed threshold."""
        o = self.open_l if ch == 0 else self.open_r
        c = self.closed(ch)
        return o if o < c else c - 0.05


# ----------------------------------------------------------------------------
# Recogniser
# ----------------------------------------------------------------------------
class _Episode:
    __slots__ = ("start", "ever", "overlap", "peaks", "pending_ref", "aborted")

    def __init__(self, start: float, pending_ref: float | None):
        self.start = start
        self.ever = [False, False]
        self.overlap = False
        self.peaks = [0.0, 0.0]
        self.pending_ref = pending_ref   # end time of the first blink of a double, if in time
        self.aborted: str | None = None


class GestureRecognizer:
    """Per-frame state machine; feed it every frame (``update``), ~30 fps.

    An *episode* starts when either eye crosses its closed threshold (only once
    both eyes have been seen not-closed, so a closure already under way when the
    face appears is ignored) and ends on the frame where no eye is closed any
    more. It is then classified:

    - one eye only, 80-800 ms, and the other eye's peak stayed below its guard
      level -> wink -> LEFT_CLICK / RIGHT_CLICK (swapped by ``swap_lr``);
    - both eyes, closed together at some frame, <= ``max_blink_s`` -> a blink:
      the first one becomes a *pending* double; a second blink that starts
      <= ``double_gap_s`` after the pending one ended -> DOUBLE_CLICK;
    - anything else (too short, too long, other eye half-shut, eyes shut one
      after the other with no overlap) -> nothing. A pending double expires
      silently after ``double_gap_s``, and a wink or a rejected episode clears it.

    ``eyes=None`` (no face) or a frame gap > 0.25 s aborts everything.
    ``last_episode`` holds a small dict about the last finished episode
    (``result`` or ``reason``) for logging and for ``fit_thresholds``.
    """

    def __init__(self, th: GestureThresholds | None = None):
        self.th = th if th is not None else GestureThresholds.default()
        self.last_episode: dict | None = None
        self.last_scores: tuple[float, float] = (0.0, 0.0)
        self.reset()

    # -- state -----------------------------------------------------------
    def reset(self) -> None:
        self._closed = [False, False]
        self._initialised = False
        self._armed = False
        self._ep: _Episode | None = None
        self._pending_end: float | None = None
        self._partial_since: float | None = None
        self._last_t: float | None = None
        self._busy = False

    @property
    def busy(self) -> bool:
        """True while an eye is closing or closed, or a double blink is pending."""
        return self._busy

    # -- main ------------------------------------------------------------
    def update(self, eyes: EyeSignals | None, t: float) -> Gesture | None:
        if eyes is None:
            if self._ep is not None:
                self._record(self._ep, t, reason="no_face")
            self.reset()
            return None

        if self._last_t is not None and t - self._last_t > MAX_FRAME_GAP_S:
            if self._ep is not None:
                self._record(self._ep, t, reason="frame_gap")
            self.reset()
        self._last_t = t

        th = self.th
        s = closure_scores(eyes, th)
        self.last_scores = s

        if not self._initialised:
            self._closed = [s[i] >= th.closed(i) for i in (0, 1)]
            self._initialised = True
        else:
            for i in (0, 1):
                if self._closed[i]:
                    if s[i] <= th.opened(i):
                        self._closed[i] = False
                elif s[i] >= th.closed(i):
                    self._closed[i] = True
        any_closed = self._closed[0] or self._closed[1]

        result: Gesture | None = None
        if self._ep is None:
            if not self._armed:
                self._armed = not any_closed
            elif any_closed:
                ref = self._pending_end
                if ref is not None and t - ref > th.double_gap_s:
                    ref = None
                self._ep = _Episode(t, ref)
                self._pending_end = None

        if self._ep is not None:
            ep = self._ep
            for i in (0, 1):
                ep.ever[i] = ep.ever[i] or self._closed[i]
                ep.peaks[i] = max(ep.peaks[i], s[i])
            if self._closed[0] and self._closed[1]:
                ep.overlap = True
            if not any_closed:
                self._ep = None
                result = self._classify(ep, t)

        if self._pending_end is not None and self._ep is None and t - self._pending_end > th.double_gap_s:
            self._pending_end = None

        partial = s[0] > th.opened(0) or s[1] > th.opened(1)
        if partial:
            if self._partial_since is None:
                self._partial_since = t
        else:
            self._partial_since = None
        closing = partial and (t - self._partial_since) < th.max_wink_s
        self._busy = bool(self._ep is not None or self._pending_end is not None or closing)
        return result

    # -- helpers ---------------------------------------------------------
    def _record(self, ep: _Episode, t_end: float, result: Gesture | None = None,
                reason: str | None = None, kind: str = "") -> None:
        self.last_episode = {
            "kind": kind, "start": ep.start, "end": t_end, "duration": t_end - ep.start,
            "eyes": tuple(ep.ever), "peaks": tuple(ep.peaks),
            "result": result, "reason": reason,
        }

    def _classify(self, ep: _Episode, t_end: float) -> Gesture | None:
        th = self.th
        dur = t_end - ep.start
        if ep.ever[0] and ep.ever[1]:
            if not ep.overlap:
                self._record(ep, t_end, reason="alternating", kind="blink")
                return None
            if dur > th.max_blink_s:
                self._record(ep, t_end, reason="blink_too_long", kind="blink")
                return None
            if ep.pending_ref is not None:
                self._record(ep, t_end, result=Gesture.DOUBLE_CLICK, kind="blink")
                return Gesture.DOUBLE_CLICK
            self._pending_end = t_end
            self._record(ep, t_end, reason="single_blink", kind="blink")
            return None

        i = 0 if ep.ever[0] else 1
        j = 1 - i
        if dur < th.min_closed_s:
            self._record(ep, t_end, reason="wink_too_short", kind="wink")
            return None
        if dur > th.max_wink_s:
            self._record(ep, t_end, reason="wink_too_long", kind="wink")
            return None
        guard = th.opened(j) + WINK_OTHER_MAX_FRAC * (th.closed(j) - th.opened(j))
        if ep.peaks[j] >= guard:
            self._record(ep, t_end, reason="other_eye_closing", kind="wink")
            return None
        if ep.peaks[i] - ep.peaks[j] < WINK_MIN_CONTRAST * (th.closed(i) - th.opened(i)):
            self._record(ep, t_end, reason="low_contrast", kind="wink")
            return None
        left = (i == 0) != bool(th.swap_lr)
        g = Gesture.LEFT_CLICK if left else Gesture.RIGHT_CLICK
        self._record(ep, t_end, result=g, kind="wink")
        return g


# ----------------------------------------------------------------------------
# Fitting from the calibration's wink step
# ----------------------------------------------------------------------------
_EXPECTED = {"wink_left": Gesture.LEFT_CLICK, "wink_right": Gesture.RIGHT_CLICK,
             "double_blink": Gesture.DOUBLE_CLICK}
_SIDE = {"wink_left": "left", "wink_right": "right"}


def _peak_level(x: np.ndarray, base: float) -> float | None:
    """Typical level of the 'closed' frames in a segment: the median of the frames
    in the top half of the base->max range (robust to a stray spike)."""
    if x.size == 0:
        return None
    top = float(np.percentile(x, 98))
    if top - base < 1e-6:
        return float(np.median(x[x >= np.percentile(x, 90)]))
    sel = x[x >= base + 0.5 * (top - base)]
    return float(np.median(sel)) if sel.size else top


def _replay(samples: Sequence[tuple[str, float, EyeSignals]], th: GestureThresholds):
    """Run the samples through a recogniser; returns (detections, episodes) with
    each entry tagged by the label active when it ended."""
    rec = GestureRecognizer(th)
    detections: list[tuple[str, Gesture]] = []
    episodes: list[tuple[str, dict]] = []
    prev_ep = None
    for label, t, eyes in samples:
        g = rec.update(eyes, t)
        if g is not None:
            detections.append((label, g))
        if rec.last_episode is not None and rec.last_episode is not prev_ep:
            episodes.append((label, rec.last_episode))
            prev_ep = rec.last_episode
    return detections, episodes


def _validate(samples, th: GestureThresholds, labels_present: set[str], expected: int) -> dict:
    detections, episodes = _replay(samples, th)
    out: dict[str, Any] = {}
    for label, want in _EXPECTED.items():
        got = [g for (lab, g) in detections if lab == label]
        correct = sum(1 for g in got if g == want)
        wrong = len(got) - correct
        reasons: dict[str, int] = {}
        for lab, ep in episodes:
            if lab == label and ep.get("reason"):
                reasons[ep["reason"]] = reasons.get(ep["reason"], 0) + 1
        # The first blink of every double is logged as "single_blink"; keep only the lonely ones.
        doubles = sum(1 for g in got if g == Gesture.DOUBLE_CLICK)
        if "single_blink" in reasons:
            reasons["single_blink"] = max(0, reasons["single_blink"] - doubles)
            if not reasons["single_blink"]:
                del reasons["single_blink"]
        present = label in labels_present
        ok = present and correct >= max(1, expected - 1) and wrong == 0
        out[label] = {"count": correct, "wrong": wrong, "expected": expected,
                      "present": present, "ok": ok, "rejected": reasons}
    out["open_false"] = sum(1 for (lab, _g) in detections if lab == "open")
    return out


def _score(val: dict) -> int:
    return sum(val[k]["count"] - 2 * val[k]["wrong"] for k in _EXPECTED) - 2 * val["open_false"]


def fit_thresholds(samples: Sequence[tuple[str, float, EyeSignals]] | Iterable,
                   expected: int = 3) -> tuple[GestureThresholds, dict]:
    """Learn per-eye closure thresholds (and ``swap_lr``) from the labelled wink step.

    ``samples``: ``(label, t, EyeSignals)`` in time order, labels ``"open"``,
    ``"wink_left"``, ``"wink_right"``, ``"double_blink"`` (each gesture done
    about ``expected`` times). Other labels are ignored by the fit (but still
    replayed). Returns ``(thresholds, report)``; the report has
    ``ok``, ``swap_lr``, ``tips`` (user-facing), ``eyes`` (per signal channel
    levels) and ``gestures[label]`` with ``ok``, ``count``, ``expected``,
    ``wrong``, ``margin`` and (winks) ``other_eye_margin``.
    """
    samples = [(str(lab), float(t), e) for (lab, t, e) in samples if e is not None]
    defaults = GestureThresholds.default()
    if not samples:
        report = {"ok": False, "swap_lr": False, "used_defaults": True, "eyes": {},
                  "gestures": {k: {"ok": False, "count": 0, "expected": expected, "wrong": 0,
                                   "present": False, "margin": None} for k in _EXPECTED},
                  "open_false": 0,
                  "tips": ["No wink data was recorded; using default wink settings."]}
        return defaults, report

    labels = np.array([s[0] for s in samples])
    eyes = [s[2] for s in samples]
    present = set(labels.tolist())
    tips: list[str] = []

    # 1. Per-eye open EAR (normalises the EAR term).
    open_mask = labels == "open"
    ear_open = []
    for attr in ("ear_l", "ear_r"):
        ears = np.array([float(getattr(e, attr)) if _finite(getattr(e, attr)) else np.nan for e in eyes])
        valid = np.isfinite(ears) & (ears > 0)
        if np.count_nonzero(valid & open_mask) >= 5:
            ear_open.append(float(np.median(ears[valid & open_mask])))
        elif np.count_nonzero(valid) >= 5:
            ear_open.append(float(np.percentile(ears[valid], 75)))
        else:
            ear_open.append(DEFAULT_EAR_OPEN)
    wl, wr, db = labels == "wink_left", labels == "wink_right", labels == "double_blink"

    def fit_for(w_blink: float) -> dict:
        """Steps 2-5 for one blendshape weight of the closure score."""
        base_th = replace(defaults, ear_open_l=ear_open[0], ear_open_r=ear_open[1], w_blink=w_blink)
        S = np.array([closure_scores(e, base_th) for e in eyes])        # (n, 2)

        # 2. Open level per channel.
        open_lvl = []
        for c in (0, 1):
            if np.count_nonzero(open_mask) >= 5:
                open_lvl.append(float(np.median(S[open_mask, c])))
            else:
                open_lvl.append(float(np.percentile(S[:, c], 25)))

        # 3. Swap: does the labelled LEFT wink close the "right" channel?
        def rise(mask, c):
            p = _peak_level(S[mask, c], open_lvl[c])
            return 0.0 if p is None else p - open_lvl[c]

        evidence = 0.0
        if wl.any():
            evidence += rise(wl, 1) - rise(wl, 0)
        if wr.any():
            evidence += rise(wr, 0) - rise(wr, 1)
        swap = evidence > SWAP_MIN_EVIDENCE

        # Which labelled wink closes each channel.
        wink_of = {0: wr if swap else wl, 1: wl if swap else wr}
        wink_label_of = {0: "wink_right" if swap else "wink_left", 1: "wink_left" if swap else "wink_right"}

        # 4. Per-channel thresholds.
        closed_th = [defaults.closed_l, defaults.closed_r]
        open_th = [defaults.open_l, defaults.open_r]
        span = [0.0, 0.0]
        wink_peak: list[float | None] = [None, None]
        blink_peak: list[float | None] = [None, None]
        other_peak: list[float | None] = [None, None]   # channel c while the OTHER eye winks
        for c in (0, 1):
            wink_peak[c] = _peak_level(S[wink_of[c], c], open_lvl[c]) if wink_of[c].any() else None
            blink_peak[c] = _peak_level(S[db, c], open_lvl[c]) if db.any() else None
            if wink_of[1 - c].any():
                other_peak[c] = float(np.percentile(S[wink_of[1 - c], c], 97))
        fallback = [False, False]
        for c in (0, 1):
            reach = [p for p in (wink_peak[c], blink_peak[c]) if p is not None]
            if not reach or min(reach) - open_lvl[c] < MIN_SPAN:
                fallback[c] = True
                span[c] = (min(reach) - open_lvl[c]) if reach else 0.0
                continue
            span[c] = min(reach) - open_lvl[c]
            closed_th[c] = open_lvl[c] + CLOSED_FRAC * span[c]
            open_th[c] = open_lvl[c] + OPEN_FRAC * span[c]
        # Raise a closed threshold so this eye's sympathetic closure during the
        # other eye's wink stays under the wink guard (when it can).
        for c in (0, 1):
            if fallback[c] or other_peak[c] is None:
                continue
            need = open_th[c] + (other_peak[c] + 0.02 - open_th[c]) / WINK_OTHER_MAX_FRAC
            cap = open_lvl[c] + CLOSED_FRAC_MAX * span[c]
            closed_th[c] = max(closed_th[c], min(need, cap))

        # Separation: per channel, how far its own closure (wink or blink, whichever is weaker) stays above
        # both its open-eye noise and its sympathetic rise while the other eye winks (MediaPipe's eyeBlink
        # blendshapes leak between the eyes, the EARs much less, so the best weight differs per person).
        sep = math.inf
        for c in (0, 1):
            if fallback[c]:
                sep = min(sep, span[c] - MIN_SPAN)
                continue
            hi = open_lvl[c] + span[c]
            lo = float(np.percentile(S[open_mask, c], 99)) if np.count_nonzero(open_mask) >= 5 else open_lvl[c]
            if other_peak[c] is not None:
                lo = max(lo, other_peak[c])
            sep = min(sep, hi - lo)

        fitted = replace(base_th, closed_l=closed_th[0], closed_r=closed_th[1],
                         open_l=open_th[0], open_r=open_th[1], swap_lr=swap)

        # 5. Validate by replay; keep the defaults if they do strictly better.
        val = _validate(samples, fitted, present, expected)
        used_defaults = False
        dflt = replace(defaults, ear_open_l=ear_open[0], ear_open_r=ear_open[1], swap_lr=swap)
        val_d = _validate(samples, dflt, present, expected)
        if _score(val_d) > _score(val):
            fitted, val, used_defaults = dflt, val_d, True
        return {"fitted": fitted, "val": val, "used_defaults": used_defaults, "open_lvl": open_lvl,
                "swap": swap, "evidence": evidence, "wink_label_of": wink_label_of, "span": span,
                "wink_peak": wink_peak, "blink_peak": blink_peak, "other_peak": other_peak,
                "fallback": fallback, "closed_th": closed_th, "open_th": open_th, "sep": sep}

    # The blendshape weight: the default first; another only if it validates better, or as well with a
    # clearly larger separation.
    best = fit_for(W_BLINK)
    for w in W_BLINK_CANDIDATES:
        if w == W_BLINK:
            continue
        cand = fit_for(w)
        if (_score(cand["val"]), cand["sep"]) > (_score(best["val"]), best["sep"] + SEP_MIN_GAIN):
            best = cand
    fitted, val, used_defaults = best["fitted"], best["val"], best["used_defaults"]
    open_lvl, swap, evidence = best["open_lvl"], best["swap"], best["evidence"]
    wink_label_of, span, fallback = best["wink_label_of"], best["span"], best["fallback"]
    wink_peak, blink_peak, other_peak = best["wink_peak"], best["blink_peak"], best["other_peak"]
    eye_rep: dict[str, dict] = {}
    for c, name in ((0, "l"), (1, "r")):
        eye_rep[name] = {"open_level": open_lvl[c], "ear_open": ear_open[c],
                         "wink_level": wink_peak[c], "blink_level": blink_peak[c],
                         "span": span[c], "closed": best["closed_th"][c], "open": best["open_th"][c],
                         "fallback": fallback[c]}

    # 6. Report.
    gestures: dict[str, dict] = {}
    for label in _EXPECTED:
        v = dict(val[label])
        g_tips: list[str] = []
        if label in _SIDE:
            side = _SIDE[label]
            other = "right" if side == "left" else "left"
            c = 0 if wink_label_of[0] == label else 1          # channel that should close
            j = 1 - c
            margin = None
            if wink_peak[c] is not None and span[c] > 0:
                margin = (wink_peak[c] - fitted.closed(c)) / span[c]
            other_margin = None
            if other_peak[j] is not None:
                guard = fitted.opened(j) + WINK_OTHER_MAX_FRAC * (fitted.closed(j) - fitted.opened(j))
                other_margin = (guard - other_peak[j]) / max(span[j], 1e-6) if span[j] > 0 else guard - other_peak[j]
            v["margin"] = margin
            v["other_eye_margin"] = other_margin
            if not v["ok"]:
                rej = v["rejected"]
                if not v["present"]:
                    g_tips.append(f"No {side}-wink data was recorded; using default settings.")
                elif fallback[c] or (margin is not None and margin < 0):
                    g_tips.append(f"Your {side} eye barely closed during the {side} wink — close it fully.")
                elif (other_margin is not None and other_margin < 0) or rej.get("other_eye_closing") \
                        or rej.get("single_blink") or rej.get("blink_too_long"):
                    g_tips.append(f"Your {side} wink also closed your {other} eye a lot — try a firmer "
                                  f"wink, or we'll need another gesture.")
                elif rej.get("wink_too_long"):
                    g_tips.append(f"Your {side} winks were held too long — keep each under "
                                  f"{fitted.max_wink_s:.1f} s.")
                elif rej.get("wink_too_short"):
                    g_tips.append(f"Your {side} winks were very quick — hold each a little longer.")
                elif v["wrong"]:
                    g_tips.append(f"Your {side} wink was mistaken for another gesture — try a clearer wink.")
                else:
                    g_tips.append(f"We caught {v['count']} of {expected} {side} winks — try again with "
                                  f"clear winks.")
        else:
            margins = [(blink_peak[c] - fitted.closed(c)) / span[c]
                       for c in (0, 1) if blink_peak[c] is not None and span[c] > 0]
            v["margin"] = min(margins) if margins else None
            if not v["ok"]:
                rej = v["rejected"]
                if not v["present"]:
                    g_tips.append("No double-blink data was recorded; using default settings.")
                elif rej.get("blink_too_long"):
                    g_tips.append(f"Your blinks were slow — keep each under {fitted.max_blink_s:.1f} s.")
                elif rej.get("single_blink", 0) >= 2:
                    g_tips.append(f"Blink twice faster: start the second blink within "
                                  f"{fitted.double_gap_s:.1f} s of the first.")
                elif v["margin"] is not None and v["margin"] < 0:
                    g_tips.append("Your blinks didn't close your eyes fully — blink firmly.")
                else:
                    g_tips.append(f"We caught {v['count']} of {expected} double blinks — blink twice "
                                  f"quickly and firmly.")
        v["tips"] = g_tips
        tips.extend(g_tips)
        gestures[label] = v

    if val["open_false"]:
        tips.append("Gestures were detected while your eyes should have been open — "
                    "relax your face during normal use.")

    report = {
        "ok": all(gestures[k]["ok"] for k in _EXPECTED) and val["open_false"] == 0,
        "swap_lr": swap,
        "swap_evidence": evidence,
        "used_defaults": used_defaults,
        "w_blink": fitted.w_blink,
        "separation": best["sep"],
        "eyes": eye_rep,
        "gestures": gestures,
        "open_false": val["open_false"],
        "tips": tips,
    }
    return fitted, report
