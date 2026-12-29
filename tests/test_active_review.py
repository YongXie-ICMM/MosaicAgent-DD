"""Synthetic evidence only. No model, network, scanner or file access."""
from dataclasses import replace
import hashlib
import io
import json
from unittest.mock import Mock

from PIL import Image
import pytest

from flakepipeline.active_review import Case, Evidence, Tool, compare


def _png(color):
    out = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def case():
    return Case(
        key="synthetic-01", question="Check focus.",
        issues=("clear", "blur"),
        initial=Evidence({"view": "preview"}, _png("red")),
        tools={
            "focus": Tool("Measure focus", Mock(return_value=Evidence({"score": 17}))),
            "crop": Tool("Inspect native crop", Mock(return_value=Evidence(
                {"view": "native"}, _png("blue")))),
        },
        fixed="focus", rule=Mock(return_value="ACCEPT"))


def _first(tool="crop"):
    return {"action": "ACCEPT", "feature": "clear", "tool": tool}


def _final():
    return {"action": "REVIEW", "feature": "blur"}


def test_four_arms_share_initial_and_keep_second_observations_separate(case):
    judge = Mock(side_effect=[_first(), _final(), {"action": "ACCEPT", "feature": "clear"}])
    trace = compare(case, judge)
    arms = trace["arms"]
    assert trace["advisory_only"] is True
    assert trace["id"] == case.key
    assert trace["initial"]["png_sha256"] == hashlib.sha256(case.initial.image).hexdigest()
    assert {k: v["action"] for k, v in arms.items()} == {
        "A": "ACCEPT", "B": "ACCEPT", "C": "REVIEW", "D": "ACCEPT"}
    assert [arms[k]["calls"] for k in "ABCD"] == [0, 1, 2, 2]
    assert [arms[k]["tool"] for k in "ABCD"] == ["focus", None, "focus", "crop"]
    assert trace["first"] == _first()
    case.rule.assert_called_once_with(case.tools["focus"].observe.return_value)
    for tool in case.tools.values():
        tool.observe.assert_called_once_with()
    initial, fixed, adaptive = [call.args for call in judge.call_args_list]
    assert set(initial[2]["tool"]) == {"focus", "crop"}
    assert "tool" not in fixed[2] and "tool" not in adaptive[2]
    assert initial[1] == fixed[1] == [case.initial.image]
    assert adaptive[1] == [case.initial.image, case.tools["crop"].observe.return_value.image]
    score = json.dumps({"score": 17})
    native = json.dumps({"view": "native"})
    assert score in fixed[0] and score not in adaptive[0]
    assert native in adaptive[0] and native not in fixed[0]
    json.dumps(trace, allow_nan=False)


def test_identical_fixed_and_adaptive_checks_share_one_final_call(case):
    judge = Mock(side_effect=[_first("focus"), _final()])
    arms = compare(case, judge)["arms"]
    assert arms["C"] == arms["D"] and arms["C"] is not arms["D"]
    assert arms["D"]["action"] == "REVIEW" and arms["D"]["calls"] == 2
    assert judge.call_count == 2
    case.tools["focus"].observe.assert_called_once_with()
    case.tools["crop"].observe.assert_not_called()


@pytest.mark.parametrize("color,selected", [("red", "crop"), ("blue", "focus")])
def test_d_only_chooses_by_observation_without_eager_checks(case, color, selected):
    case = replace(case, initial=Evidence({"view": "preview"}, _png(color)))

    def judge(prompt, images, choices):
        if "tool" in choices:
            return _first("crop" if images[0] == _png("red") else "focus")
        return _final()

    trace = compare(case, judge, arms="D")
    assert set(trace["arms"]) == {"D"}
    assert trace["arms"]["D"]["tool"] == selected
    assert set(trace["checks"]) == {selected}
    for name, tool in case.tools.items():
        assert tool.observe.call_count == int(name == selected)
    case.rule.assert_not_called()


def test_guard_keeps_original_proposal_but_forces_human_review(case):
    judge = Mock(side_effect=[_first("focus"), {"action": "ACCEPT", "feature": "clear"}])
    arms = compare(replace(case, guard="invalid_support"), judge)["arms"]
    for result in arms.values():
        assert result["proposed"] == "ACCEPT"
        assert result["action"] == "REVIEW" and result["guard"] == "invalid_support"


def test_unavailable_tool_is_cached_and_other_arm_still_runs(case):
    case.tools["focus"].observe.side_effect = OSError("private filename")
    judge = Mock(side_effect=[_first(), _final()])
    trace = compare(case, judge)
    case.tools["focus"].observe.assert_called_once_with()
    case.rule.assert_not_called()
    assert "private filename" not in json.dumps(trace)
    assert trace["checks"]["focus"] == {"unavailable": "OSError"}
    for k in "AC":
        assert trace["arms"][k]["guard"] == "missing_evidence"
        assert trace["arms"][k]["action"] == "REVIEW"
    assert trace["arms"]["D"]["feature"] == "blur"
    assert judge.call_count == 2


@pytest.mark.parametrize("reply", [
    None, {"action": "ACCEPT"}, _first("nonexistent"),
    dict(_first(), feature="invented"), dict(_first(), action="DROP"),
    dict(_first(), extra="bad"), RuntimeError("private diagnostic"),
])
def test_invalid_initial_judgment_never_dispatches_tool(case, reply):
    judge = Mock(side_effect=[reply])
    trace = compare(case, judge, arms="BCD")
    assert trace["checks"] == {}
    assert set(trace["arms"]) == set("BCD")
    assert "private diagnostic" not in json.dumps(trace)
    for result in trace["arms"].values():
        assert result["action"] == "REVIEW" and result["guard"] == "initial_failure"
    for tool in case.tools.values():
        tool.observe.assert_not_called()


def test_second_judgment_cannot_dispatch_another_tool(case):
    judge = Mock(side_effect=[_first(), _first("focus")])
    result = compare(case, judge, "D")["arms"]["D"]
    assert result["guard"] == "final_failure" and result["action"] == "REVIEW"
    case.tools["focus"].observe.assert_not_called()
    assert judge.call_count == 2


@pytest.mark.parametrize("kind", ["exact", "same_image_only", "empty", "nonfinite"])
def test_duplicate_or_unusable_evidence_prevents_second_judgment(case, kind):
    case.tools["crop"].observe.return_value = {
        "exact": case.initial, "same_image_only": Evidence({}, case.initial.image),
        "empty": Evidence({}), "nonfinite": Evidence({"metric": float("nan")}),
    }[kind]
    judge = Mock(return_value=_first())
    trace = compare(case, judge, "D")
    assert trace["arms"]["D"]["action"] == "REVIEW"
    assert trace["arms"]["D"]["guard"] == "missing_evidence"
    assert judge.call_count == 1
    json.dumps(trace, allow_nan=False)


def test_rule_only_never_calls_model_and_bad_inputs_stop_before_execution(case):
    judge = Mock()
    for invalid in ("", "AX"):
        with pytest.raises(ValueError):
            compare(case, judge, invalid)
    with pytest.raises(ValueError):
        compare(replace(case, initial=Evidence({})), judge)
    with pytest.raises(ValueError):
        compare(replace(case, key=""), judge)
    case.tools["focus"].observe.assert_not_called()
    assert compare(case, judge, "A")["arms"]["A"]["action"] == "ACCEPT"
    judge.assert_not_called()


@pytest.mark.parametrize("bad", [None, Evidence({"view": "preview"}), "text"])
def test_failed_checks_do_not_substitute_other_tools(case, bad):
    case.tools["crop"].observe.return_value = bad
    judge = Mock(return_value=_first())
    trace = compare(case, judge, "D")
    assert trace["arms"]["D"]["guard"] == "missing_evidence"
    assert judge.call_count == 1
    case.tools["focus"].observe.assert_not_called()


def test_broken_rule_cannot_break_matched_arms(case):
    case.rule.return_value = "DROP"
    trace = compare(case, Mock(side_effect=[_first("focus"), _final()]))
    assert trace["arms"]["A"]["guard"] == "rule_failure"
    assert trace["arms"]["D"]["feature"] == "blur"
