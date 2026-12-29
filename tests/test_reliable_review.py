"""Synthetic aligned patches and mock judgements only. No weights or server."""
from dataclasses import replace
import json
from unittest.mock import Mock

import numpy as np
import pytest

from flakepipeline.active_review import compare
from flakepipeline.patch_review import patch_case
from flakepipeline.reliable_review import probe, resolve, review


@pytest.fixture
def case():
    return patch_case({"id": "synthetic", "proposal": "2L", "tools": {}}, b"preview")


@pytest.fixture
def inputs():
    rgb = np.full((49, 49, 3), 100, np.uint8)
    prob = np.zeros((4, 49, 49), np.float32)
    prob[1] = 1
    anchors = [[0, 0, 0], [100, 100, 100], [140, 100, 100], [240, 240, 240]]
    return dict(rgb=rgb, native=prob, reflected=prob.copy(), anchors=anchors)


def test_admit_one_ring_then_stop_at_optical_edge(inputs):
    inputs["rgb"][12:37, 12:37, 0] += 13
    inputs["rgb"][16:33, 16:33, 0] -= 1
    inputs["rgb"][18:31, 18:31, 0] = 100
    for p in (inputs["native"], inputs["reflected"]):
        p[1, 18:31, 18:31] = .75
        p[2, 18:31, 18:31] = .25
    obs = probe(proposal="2L", **inputs)
    assert [(w["width"], w["passed"]) for w in obs.windows] == [(17, True), (25, False)]
    assert obs.context_ok and obs.features["native_mean"] == .75
    assert obs.observe("context").facts == dict(
        target_px=13, proposal="2L", window_px=17, ring_proposal_share=1.,
        ring_mean_probability=1.)


def test_native_majority_cutoff_and_colour_contradiction(inputs):
    inputs["rgb"][:, :, 0] = 140
    y, x = np.indices((13, 13)).reshape(2, -1) + 18
    native = inputs["native"]
    native[1, y[:67], x[:67]] = 0
    native[2, y[:67], x[:67]] = 1
    obs = probe(proposal="2L", **inputs)
    facts = obs.observe("contrast").facts
    assert obs.features["native_share"] == pytest.approx(102 / 169)
    assert obs.colour_ok and facts["nearest_anchor"] == "1L" and facts["rgb_gap"] < 0
    native[1, y[67], x[67]] = 0
    native[2, y[67], x[67]] = 1
    with pytest.raises(ValueError):
        probe(proposal="2L", **inputs)


def test_other_class_never_outvotes_target_or_enters_second_prompt(case, inputs):
    for p in (inputs["native"], inputs["reflected"]):
        p[1] = 0
        p[2] = 1
        p[1, 18:31, 18:31] = 1
        p[2, 18:31, 18:31] = 0
    judge = Mock(side_effect=[dict(action="REVIEW", feature="mixed", tool="context"),
                              dict(action="ACCEPT", feature="color")])
    result = review(case, judge, lambda f: .49, .5, **inputs)
    assert not result["context_ok"] and result["windows"][0]["passed"] is False
    assert (result["tool"], result["reason"]) == ("contrast", "unreliable_context")
    assert result["evidence"]["facts"]["nearest_anchor"] == "2L"
    assert result["action"] == "ACCEPT" and result["used_second"]
    prompt = judge.call_args.args[0]
    assert "ring_proposal_share" not in prompt and "nearest_anchor" in prompt


@pytest.mark.parametrize("tool,field", [
    ("context", "window_px"), ("confidence", "fraction_changed"), ("contrast", "rgb_gap")])
def test_same_first_request_and_one_selected_result(case, inputs, tool, field):
    first = dict(action="REVIEW", feature="color", tool=tool)
    old = Mock(return_value=first)
    compare(case, old, arms="B")
    judge = Mock(side_effect=[first, dict(action="ACCEPT", feature="uniform")])
    result = review(case, judge, lambda f: f["native_share"], .5, **inputs)
    assert judge.call_args_list[0] == old.call_args
    assert judge.call_count == result["calls"] == 2
    assert result["advisory_only"] and not result["guard"]
    assert result["tool"] == tool and result["reason"] == "requested"
    assert result["windows"][-1]["width"] == 49
    prompt, images, choices = judge.call_args.args
    assert images == [case.initial.image] and "tool" not in choices
    facts = result["evidence"]["facts"]
    assert field in facts and json.dumps(facts, sort_keys=True) in prompt
    json.dumps(result, allow_nan=False)


def test_ambiguous_colour_and_disagreeing_reflection(inputs):
    inputs["rgb"][:, :, 0] = 120  # Halfway between the two layer anchors.
    obs = probe(proposal="2L", **inputs)
    assert not obs.colour_ok and obs.stable
    assert obs.choose("contrast") == ("confidence", "unreliable_contrast")
    inputs["reflected"][[1, 2]] = inputs["reflected"][[2, 1]]
    obs = probe(proposal="2L", **inputs)
    assert not obs.stable and not obs.context_ok
    assert obs.choose("context") == ("confidence", "check_disagreement")
    assert obs.observe("confidence").facts["fraction_changed"] == 1.


@pytest.mark.parametrize("score,second,expected,used", [
    (.375, "ACCEPT", "REVIEW", False), (.625, "REVIEW", "ACCEPT", False),
    (.49, "ACCEPT", "ACCEPT", True), (.51, "REVIEW", "REVIEW", True)])
def test_only_use_reassessment_inside_open_band(score, second, expected, used):
    result = resolve(dict(guard="", second=dict(action=second)), score, .5, .125)
    assert result["action"] == expected and result["used_second"] is used
    assert result["deterministic"] == ("ACCEPT" if score >= .5 else "REVIEW")


@pytest.mark.parametrize("score,cutoff,band", [
    (True, .5, .1), (float("nan"), .5, .1), (1.1, .5, .1), (.9, 0, .1), (.9, .8, .3)])
def test_invalid_resolution_refers(score, cutoff, band):
    result = resolve(dict(guard="", second=dict(action="ACCEPT")), score, cutoff, band)
    assert result["guard"] and result["action"] == "REVIEW"


@pytest.mark.parametrize("failure", ["guard", "shape", "mass", "nan", "anchors", "label", "score"])
def test_failed_preflight_cannot_call_judge_or_accept(case, inputs, failure):
    judge, score = Mock(), Mock(return_value=.9)
    if failure == "guard":
        case = replace(case, guard="invalid_image")
    elif failure == "shape":
        inputs["rgb"] = inputs["rgb"][:-1]
    elif failure == "mass":
        inputs["native"][0, 0, 0] = .5
    elif failure == "nan":
        inputs["reflected"][0, 0, 0] = np.nan
    elif failure == "anchors":
        inputs["anchors"][2] = inputs["anchors"][1]
    elif failure == "label":
        inputs["native"][[1, 2]] = inputs["native"][[2, 1]]
    else:
        score.side_effect = ValueError("unavailable")
    result = review(case, judge, score, .5, **inputs)
    assert result["action"] == "REVIEW" and result["guard"] and not result["calls"]
    judge.assert_not_called()
    assert score.call_count == int(failure == "score")


@pytest.mark.parametrize("responses", [
    [dict(action="ACCEPT", feature="uniform", tool="unknown")],
    [dict(action="ACCEPT", feature="uniform", tool="contrast"), TimeoutError()]])
def test_model_errors_override_even_a_high_score(case, inputs, responses):
    judge = Mock(side_effect=responses)
    result = review(case, judge, lambda f: .99, .5, **inputs)
    assert result["action"] == "REVIEW" and result["guard"]
    assert result["calls"] == judge.call_count == len(responses)
