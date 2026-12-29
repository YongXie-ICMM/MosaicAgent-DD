"""Bounded, advisory evidence gathering. No writes to masks, queues or verdicts."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Evidence:
    facts: dict
    image: bytes | None = None  # PNG

    def record(self):
        return {"facts": self.facts, "png_sha256": (
            hashlib.sha256(self.image).hexdigest() if self.image else None)}


@dataclass(frozen=True)
class Tool:
    description: str
    observe: Callable[[], Evidence]


@dataclass(frozen=True)
class Case:
    key: str
    question: str
    issues: tuple[str, ...]
    initial: Evidence
    tools: dict[str, Tool]
    fixed: str
    rule: Callable[[Evidence], str]
    guard: str = ""  # A nonempty reason forces referral in every arm.


def _dump(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, ensure_ascii=False)


def _verdict(action, guard="", **extra):
    if action not in ("ACCEPT", "REVIEW"):
        raise ValueError("invalid action")
    return dict(proposed=action, action="REVIEW" if guard else action, guard=guard, **extra)


def _ask(judge, case, observation=None, first=None, tool=None):
    choices = {"action": ["ACCEPT", "REVIEW"], "feature": list(case.issues)}
    images = [case.initial.image]
    prompt = (
        "Review an optical MoS2 micrograph. " + case.question +
        "\nUse ACCEPT for a pass and REVIEW for a problem or unresolved doubt. "
        "Name the key visual feature. Never infer chemical identity. "
        "Initial evidence " + _dump(case.initial.facts))
    if observation is None:
        choices["tool"] = list(case.tools)
        prompt += ("\nSelect one most useful check to test the provisional decision. "
                   "Choose for this image, even if it looks clear. Available checks " +
                   _dump({name: t.description for name, t in case.tools.items()}))
    else:
        if observation.image:
            images.append(observation.image)
        prompt += ("\nReassess independently. Change the action if warranted by the extra "
                   "observation. Prior assessment " + _dump({k: first[k] for k in choices}) +
                   "\nCheck performed " + tool + " " + case.tools[tool].description +
                   "\nResult " + _dump(observation.facts))
    reply = judge(prompt, images, choices)
    if not isinstance(reply, dict) or set(reply) != set(choices) or any(
            reply[k] not in choices[k] for k in choices):
        raise ValueError("unrecognized model response")
    return reply


def compare(case: Case, judge=None, arms="ABCD"):
    """Run matched policies, sharing identical observations and model calls once.

    A uses a fixed tool and rule, B one judgement, C a fixed check and D
    a chosen check. Only D is needed in deployment. Failures are referrals.
    """
    if not arms or set(arms) - set("ABCD") or case.fixed not in case.tools:
        raise ValueError("invalid arms or fixed tool")
    if not case.initial.image or not case.key:
        raise ValueError("missing initial image or identity")
    trace = dict(id=case.key, initial=case.initial.record(), checks={}, arms={},
                 advisory_only=True, fixed=case.fixed)
    _dump(trace)
    results = trace["arms"]
    observations = {}
    failures = (OSError, ValueError, TypeError, KeyError, RuntimeError, ArithmeticError)

    def fetch(name):
        if name not in observations:
            try:
                obs = case.tools[name].observe()
                if not isinstance(obs, Evidence) or not isinstance(obs.facts, dict):
                    raise ValueError("invalid evidence")
                if not obs.image and not obs.facts:
                    raise ValueError("empty evidence")
                record = obs.record()
                _dump(record)
                same_image = not obs.image or obs.image == case.initial.image
                if same_image and obs.facts.items() <= case.initial.facts.items():
                    raise ValueError("duplicate evidence")
                trace["checks"][name] = record
                observations[name] = obs
            except failures as exc:
                trace["checks"][name] = {"unavailable": type(exc).__name__}
                observations[name] = None
        return observations[name]

    def refer(reason, calls, name=None):
        return _verdict("REVIEW", reason, calls=calls, tool=name)

    if "A" in arms:
        obs = fetch(case.fixed)
        if obs is None:
            results["A"] = refer("missing_evidence", 0, case.fixed)
        else:
            try:
                results["A"] = _verdict(case.rule(obs), case.guard, calls=0, tool=case.fixed)
            except failures as exc:
                results["A"] = refer("rule_failure", 0, case.fixed)
                results["A"]["error"] = type(exc).__name__
    if not set(arms) - {"A"}:
        return trace

    try:
        first = _ask(judge, case)
    except failures as exc:
        trace["initial_error"] = type(exc).__name__
        for arm in "BCD":
            if arm in arms:
                results[arm] = refer("initial_failure", int(judge is not None))
        return trace
    trace["first"] = first

    def finish(reply, calls, name=None):
        return _verdict(reply["action"],
                        case.guard, calls=calls, tool=name,
                        feature=reply["feature"])

    if "B" in arms:
        results["B"] = finish(first, 1)
    finals = {}
    for arm, name in (("C", case.fixed), ("D", first["tool"])):
        if arm not in arms:
            continue
        if name not in finals:
            obs = fetch(name)
            if obs is None:
                finals[name] = refer("missing_evidence", 1, name)
            else:
                try:
                    final = _ask(judge, case, obs, first, name)
                    finals[name] = finish(final, 2, name)
                except failures as exc:
                    finals[name] = refer("final_failure", 2, name)
                    finals[name]["error"] = type(exc).__name__
        results[arm] = finals[name].copy()
    return trace
