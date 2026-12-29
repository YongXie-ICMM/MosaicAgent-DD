"""Small synthetic fixtures for the opt-in evidence review command."""
import hashlib
import json
import sys
from unittest.mock import Mock

import pytest
from PIL import Image

from flakepipeline.active_review import compare
from flakepipeline.review_cases import build_case, main


@pytest.fixture
def field(tmp_path):
    path = tmp_path / "field.png"
    Image.new("RGB", (384, 384), (128, 128, 128)).save(path)
    return dict(id="synthetic", image="field.png", kind="field", focus=7.0,
                focus_ref=20.0, contrast=10.0,
                image_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_disk_cli_uses_no_ai_by_default_and_refuses_overwrite(field, tmp_path, monkeypatch):
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps(field))
    output = tmp_path / "report.jsonl"
    monkeypatch.setattr(sys, "argv", ["review_cases", str(cases), str(output)])
    main()
    data = json.loads(output.read_text())
    assert data["calls"] == [] and list(data["arms"]) == ["A"]
    assert data["arms"]["A"]["action"] == "REVIEW"
    assert data["manifest_sha256"] == hashlib.sha256(cases.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        main()
    assert data == json.loads(output.read_text())
    cases.write_text((json.dumps(field) + "\n") * 2)
    with pytest.raises(SystemExit):
        main()


@pytest.mark.parametrize("kwargs", [
    {"focus": float("nan")}, {"contrast": -1}, {"focus_ref": 0},
    {"image_sha256": "stale"}, {"image": "../outside.png"}, {"kind": "other"}])
def test_bad_provenance_or_metrics_stop_before_model(field, tmp_path, kwargs):
    with pytest.raises(ValueError):
        build_case(dict(field, **kwargs), tmp_path)


def test_field_tools_match_full_resolution_and_low_texture(tmp_path, field):
    case = build_case(dict(field, contrast=2), tmp_path)
    assert case.tools["grid"].observe().facts["textured"] == 0
    assert compare(case, arms="A")["arms"]["A"]["action"] == "ACCEPT"
    assert case.tools["center"].observe().facts["crop_xywh"] == [32, 32, 320, 320]
    assert case.tools["corner"].observe().image
    Image.new("RGB", (3072, 3072), "black").save(tmp_path / "large.png")
    large = dict(field, image="large.png")
    del large["image_sha256"]
    assert build_case(large, tmp_path).tools["grid"].observe().facts["textured"] == 0


def test_region_guard_and_unavailable_prediction(tmp_path, field):
    r = dict(field, kind="region", mask="prediction.png", bbox_fill=.1,
             solidity=.99, pct_of_all_crystal=1.1)

    def evaluate():
        return compare(build_case(r, tmp_path), arms="A")["arms"]["A"]

    assert evaluate()["guard"] == "missing_evidence"
    path = tmp_path / r["mask"]
    for size, color in [((384, 384), "white"), ((384, 385), "black")]:
        Image.new("RGB", size, color).save(path)
        assert evaluate()["guard"] == "missing_evidence"
    Image.new("RGB", (384, 384), (128, 128, 0)).save(path)
    assert evaluate()["proposed"] == "ACCEPT" and evaluate()["guard"] == "high_impact"
    r.update(pct_of_all_crystal=.7)
    assert evaluate()["action"] == "ACCEPT"
    r.update(solidity=.6)
    assert evaluate()["action"] == "REVIEW"
    r.update(mask_sha256="changed")
    assert evaluate()["guard"] == "missing_evidence"


def test_patch_tools_are_separate_and_reject_unexpected_labels(tmp_path, field):
    shares = {"2L": .7, "1L": .3, "BG": 0, "TL": 0}
    tools = {
        "confidence": dict(proposed_mean_probability=.51, rival="1L",
                           rival_mean_probability=.49, predicted_share=.61,
                           calibrated_accept_probability=.48, accept_threshold=.5),
        "context": dict(window_px=49, dominant="2L", proposal_share=.7, class_shares=shares),
        "contrast": dict(median_rgb=[101, 100, 100], nearest_anchor="2L",
                         distances_rgb={"BG": 89, "1L": 20, "2L": 11, "TL": 60})}
    row = dict(field, kind="patch", proposal="2L", tools=tools)
    case = build_case(row, tmp_path)
    assert compare(case, arms="A")["arms"]["A"]["action"] == "REVIEW"
    for name in tools:
        assert case.tools[name].observe().facts == tools[name]
    tools["context"]["annotation"] = "2L"
    model = Mock(return_value={"feature": "color", "action": "ACCEPT", "tool": "context"})
    assert compare(case, model, "D")["arms"]["D"]["guard"] == "missing_evidence"
    model.assert_called_once()
