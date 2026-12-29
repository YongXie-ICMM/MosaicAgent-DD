"""Review a pre-bound 13x13 proposal using stored, label-free tool results."""
from __future__ import annotations

import math

from .active_review import Case, Evidence, Tool


CLASSES = ("BG", "1L", "2L", "TL")
DESCRIPTIONS = {
    "confidence": "Assess uncertain 0409 scores with an independent-field calibration. "
                  "calibrated_accept_probability estimates the chance this proposal passes "
                  "the majority test. Use accept_threshold as the decision cutoff.",
    "context": "Check patch continuity with predicted shares in a 49 by 49 neighborhood. "
               "A small isolated patch can still be correct.",
    "contrast": "Compare median patch color with historical class colors. Lower RGB "
                "distance means more similar. Color can vary with illumination.",
}


def _verify(value, limit=1):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= limit:
        raise ValueError("invalid tool value")


def _observe(name, payload):
    """Allow only the documented numeric evidence and layer symbols."""
    if name == "confidence":
        numbers = {"proposed_mean_probability", "rival_mean_probability", "predicted_share",
                   "calibrated_accept_probability", "accept_threshold"}
        if set(payload) != numbers | {"rival"} or payload["rival"] not in CLASSES:
            raise ValueError("invalid confidence record")
        for key in numbers:
            _verify(payload[key])
    elif name == "context":
        if (set(payload) != {"dominant", "window_px", "proposal_share", "class_shares"}
                or payload["window_px"] != 49 or payload["dominant"] not in CLASSES
                or set(payload["class_shares"]) != set(CLASSES)):
            raise ValueError("invalid context record")
        _verify(payload["proposal_share"])
        for value in payload["class_shares"].values():
            _verify(value)
        if abs(sum(payload["class_shares"].values()) - 1) > 1e-4:
            raise ValueError("invalid class shares")
    else:
        if (set(payload) != {"median_rgb", "nearest_anchor", "distances_rgb"}
                or payload["nearest_anchor"] not in CLASSES
                or set(payload["distances_rgb"]) != set(CLASSES)
                or len(payload["median_rgb"]) != 3):
            raise ValueError("invalid color record")
        for value in payload["median_rgb"]:
            _verify(value, 255)
        for value in payload["distances_rgb"].values():
            _verify(value, 442)
    return Evidence(payload)


def patch_case(row, preview):
    if row["proposal"] not in CLASSES:
        raise ValueError("unknown class")

    def rule(obs):
        f = obs.facts
        return "ACCEPT" if f["calibrated_accept_probability"] >= f["accept_threshold"] else "REVIEW"

    return Case(
        row["id"],
        "Does the proposed layer class plausibly cover MORE THAN HALF of the 13 by 13 "
        "pixel patch inside the yellow outline? Judge only the marked patch. BG substrate, "
        "1L monolayer, 2L bilayer, TL thicker. Accept if the proposed majority looks correct. "
        "Refer otherwise.",
        ("uniform", "boundary", "color", "mixed"),
        Evidence({"proposal": row["proposal"]}, preview),
        {k: Tool(v, lambda k=k: _observe(k, row["tools"][k])) for k, v in DESCRIPTIONS.items()},
        "confidence", rule)
