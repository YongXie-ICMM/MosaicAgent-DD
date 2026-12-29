"""Opt-in patch review. Never writes to the segmentation or the workbench."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from .active_review import Evidence, Tool, _ask, _dump

ORDER = ("BG", "2L", "1L", "TL")  # checkpoint channel order
WIDTHS = (13, 17, 25, 33, 49)
_grid = np.abs(np.arange(49) - 24)
_radius = np.maximum(_grid[:, None], _grid[None, :])
_core = _radius <= 6


def _check_prob(p):
    if (p.shape != (4, 49, 49) or p.dtype.kind != "f" or not np.isfinite(p).all()
            or p.min() < 0 or p.max() > 1 or not np.allclose(p.sum(0), 1, atol=1e-5)):
        raise ValueError("invalid or unnormalised probabilities")


def _summary(prob, k):
    means = prob.mean(axis=1)
    others = np.delete(prob, k, axis=0)
    margin = prob[k] - others.max(axis=0)
    return dict(mean=float(means[k]), gap=float(means[k] - others.mean(1).max()),
                share=float((prob.argmax(0) == k).mean()), spread=float(prob[k].std()),
                positive=float(np.maximum(margin, 0).mean()),
                negative=float(np.maximum(-margin, 0).mean()))


@dataclass(frozen=True)
class Probe:
    proposal: str
    features: dict
    windows: list
    colour_ok: bool
    context_ok: bool
    stable: bool

    def choose(self, requested):
        allowed = {"contrast": self.colour_ok, "context": self.context_ok,
                   "confidence": self.stable}
        if allowed[requested]:
            return requested, "requested"
        # A conflicting flip is informative even if no check can corroborate the label.
        for key in ("contrast", "confidence", "context"):
            if allowed[key]:
                return key, "unreliable_" + requested
        return "confidence", "check_disagreement"

    def observe(self, name):
        f = self.features
        common = dict(target_px=13, proposal=self.proposal)
        if name == "contrast":
            return Evidence(dict(common, nearest_anchor=ORDER[int(f["nearest"])],
                                 distance_to_proposal=f["distance"], rgb_gap=f["colour_gap"],
                                 fraction_closest_to_proposal=f["pixel_support"]))
        if name == "context":
            return Evidence(dict(common, window_px=int(f["width"]),
                                 ring_proposal_share=f["ring_share"],
                                 ring_mean_probability=f["ring_mean"]))
        if name == "confidence":
            return Evidence(dict(common, original_mean=f["native_mean"],
                                 reflected_mean=f["flip_mean"], reflected_share=f["flip_share"],
                                 fraction_changed=f["disagreement"]))
        raise ValueError("unknown check")


def probe(rgb, native, reflected, proposal, anchors):
    """Use aligned 49x49 crops. Reflected scores must already be flipped back.

    The centre 13x13 is invariant. Stop at the first new annulus that moves
    too far in RGB or class composition, or changes the dominant class.
    """
    rgb, native, reflected = map(np.asarray, (rgb, native, reflected))
    anchors = np.asarray(anchors, dtype=float)
    if (rgb.shape != (49, 49, 3) or rgb.dtype != np.uint8
            or anchors.shape != (4, 3) or not np.isfinite(anchors).all()
            or anchors.min() < 0 or anchors.max() > 255
            or len(np.unique(anchors, axis=0)) != 4):
        raise ValueError("invalid RGB or anchors")
    _check_prob(native)
    _check_prob(reflected)
    k = ORDER.index(proposal)
    orig, flip = native[:, _core], reflected[:, _core]
    if (np.sum(orig.argmax(0) == k) < 102 or orig.mean(1).argmax() != k):
        raise ValueError("proposal does not match the native target")
    f = {"is_" + label: int(k == i) for i, label in enumerate(ORDER)}
    blend = (native + reflected) / 2
    for name, arr in [("native", orig), ("flip", flip), ("blend", blend[:, _core])]:
        f.update({name + "_" + key: v for key, v in _summary(arr, k).items()})
        f.update({name + "_" + label: float(v) for label, v in zip(ORDER, arr.mean(1))})
    f["disagreement"] = float((orig.argmax(0) != flip.argmax(0)).mean())
    f["shift"] = float(np.abs(orig - flip).sum(0).mean() / 2)
    pixels = rgb[_core].astype(float)
    median = np.median(pixels, axis=0)
    distance = np.linalg.norm(anchors - median, axis=1)
    pixel_match = np.linalg.norm(pixels[:, None] - anchors, axis=2).argmin(1)
    f.update(nearest=int(distance.argmin()), distance=float(distance[k]),
             colour_gap=float(np.delete(distance, k).min() - distance[k]),
             pixel_support=float((pixel_match == k).mean()),
             rgb_spread=float(np.median(np.linalg.norm(pixels - median, axis=1))))
    for idx, label in enumerate(ORDER):
        f["distance_" + label] = float(distance[idx])
    for key, val in zip("rgb", median):
        f[key] = float(val)
    closest, second = sorted(distance)[:2]
    colour_ok = (closest <= 32 and second - closest >= max(6, f["rgb_spread"])
                 and (pixel_match == distance.argmin()).mean() >= .65)
    labels = blend.argmax(0)
    share = f["blend_share"]
    width, windows = 13, []
    for candidate in WIDTHS[1:]:
        annulus = (_radius > width // 2) & (_radius <= candidate // 2)
        rgb_shift = float(np.linalg.norm(np.median(rgb[annulus], axis=0) - median))
        counts = np.bincount(labels[annulus], minlength=4)
        fraction = float(counts[k] / counts.sum())
        ok = bool(rgb_shift <= 12 and counts.argmax() == k and abs(share - fraction) <= .25)
        windows.append(dict(width=candidate, rgb_shift=rgb_shift, share=fraction, passed=ok))
        if not ok:
            break
        width = candidate
    # At width 13 no ring is admitted. Never pass a rejected ring to the judge.
    ring = (_radius > 6) & (_radius <= width // 2)
    f.update(width=width, ring_share=float((labels[ring] == k).mean()) if width > 13 else -1.,
             ring_mean=float(blend[k, ring].mean()) if width > 13 else -1.)
    stable = bool(f["disagreement"] <= .25 and f["shift"] <= .15)
    return Probe(proposal, f, windows, bool(colour_ok), width > 13 and stable, stable)


_DESCRIPTIONS = {
    "contrast": "Nearest RGB anchor. Positive rgb_gap favours the proposal. "
                "Illumination can change the colours.",
    "context": "Only stable surrounding rings are shown. They exclude the 13x13 target "
               "and share the same predictor. Do not equate ring majority with target truth.",
    "confidence": "Compare the native and horizontally reflected segmentation after alignment. "
                  "A change indicates uncertainty. These are two views of the same model.",
}
_ERRORS = (ValueError, KeyError, TypeError, RuntimeError, ArithmeticError, OSError, IndexError)


def reassess(case, observation, judge):
    """Reuse an ordinary first request, then show exactly one eligible check."""
    log = dict(id=case.key, advisory_only=True, guard=case.guard, calls=0)
    if case.guard:
        return log
    try:
        if (not case.initial.image or not case.key or set(case.tools) != set(_DESCRIPTIONS)
                or case.initial.facts["proposal"] != observation.proposal):
            raise ValueError("unbound proposal or invalid menu")
        log["initial"] = case.initial.record()
        log["calls"] = 1
        first = log["first"] = _ask(judge, case)
        name, reason = observation.choose(first["tool"])
        check = observation.observe(name)
        log.update(tool=name, reason=reason, evidence=check.record(),
                   windows=observation.windows, colour_ok=observation.colour_ok,
                   context_ok=observation.context_ok, stable=observation.stable)
        revised = replace(case, tools={name: Tool(_DESCRIPTIONS[name], lambda: check)})
        log["calls"] = 2
        log["second"] = _ask(judge, revised, check, first, name)
    except _ERRORS as exc:
        log.update(guard="review_failure", error=type(exc).__name__)
    return log


def resolve(log, score, cutoff, band=.035):
    """A fitted score decides outside a fixed interval. A guard always wins."""
    result = dict(log, action="REVIEW")
    if log["guard"]:
        return result
    try:
        if (any(not isinstance(v, (int, float, np.integer, np.floating))
                or isinstance(v, bool) or not math.isfinite(v) for v in (score, cutoff, band))
                or not 0 <= score <= 1 or not 0 < cutoff < 1
                or not 0 <= band < min(cutoff, 1 - cutoff)):
            raise ValueError("invalid calibration")
        rule = "ACCEPT" if score >= cutoff else "REVIEW"
        second = log["second"]["action"]
        if second not in ("ACCEPT", "REVIEW"):
            raise ValueError("invalid action")
        tie = cutoff - band < score < cutoff + band
        result.update(score=float(score), cutoff=float(cutoff), band=float(band),
                      deterministic=rule, used_second=tie, action=second if tie else rule)
        _dump(result)
    except _ERRORS as exc:
        return dict(log, action="REVIEW", guard="resolution_failure", error=type(exc).__name__)
    return result


def review(case, judge, score_fn, cutoff, *, rgb, native, reflected, anchors, band=.035):
    """Fail closed. score_fn consumes named probe features, never the reference."""
    if case.guard:
        return dict(id=case.key, advisory_only=True, guard=case.guard, action="REVIEW", calls=0)
    try:
        p = probe(rgb, native, reflected, case.initial.facts["proposal"], anchors)
        score = score_fn(p.features.copy())
    except _ERRORS as exc:
        return dict(id=case.key, advisory_only=True, guard="invalid_probe_or_score",
                    error=type(exc).__name__, action="REVIEW", calls=0)
    return resolve(reassess(case, p, judge), score, cutoff, band)
