"""Synthetic, fully offline checks for the loopback vision adapter."""
import base64
import hashlib
import io
import json
from unittest.mock import patch

from PIL import Image
import pytest

from flakepipeline.local_vision import LocalVision


def _png(color="red"):
    out = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(out, format="PNG")
    return out.getvalue()


def _reply(raw, reason="stop"):
    return json.dumps({
        "choices": [{"message": {"content": raw}, "finish_reason": reason}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13},
    }).encode()


@pytest.fixture
def connection():
    with patch("flakepipeline.local_vision.http.client.HTTPConnection") as factory:
        factory.return_value.getresponse.return_value.status = 200
        yield factory


def test_local_vision_request_and_audit(connection, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://example.invalid:99")
    client = LocalVision()
    images = [_png(), _png("blue")]
    choices = {"color": ["red", "blue"], "action": ["stay", "defer"]}
    raw = '{"color":"red", "action":"stay"}'
    conn = connection.return_value
    conn.getresponse.return_value.read.return_value = _reply(raw)
    prompt = "Compare these two synthetic images. 颜色"
    assert client(prompt, images, choices) == json.loads(raw)
    connection.assert_called_once_with("127.0.0.1", 19387, timeout=60)
    conn.close.assert_called_once()
    args, kwargs = conn.request.call_args
    assert args == ("POST", "/v1/chat/completions")
    assert kwargs["headers"] == {"Content-Type": "application/json"}
    body = json.loads(kwargs["body"])
    assert body["model"] == "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
    assert (body["temperature"], body["seed"], body["max_tokens"]) == (0, 17, 96)
    assert body["response_format"]["type"] == "json_schema"
    spec = body["response_format"]["json_schema"]
    assert spec["strict"] is True
    schema = spec["schema"]
    assert schema["required"] == list(choices)
    assert schema["additionalProperties"] is False
    assert {k: v["enum"] for k, v in schema["properties"].items()} == choices
    blocks = body["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["image_url", "image_url", "text"]
    assert blocks[-1]["text"] == prompt
    for block, image in zip(blocks[:-1], images):
        assert block["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(image).decode()
    audit, = client.calls
    assert audit["error"] is None and audit["raw_output"] == raw
    assert audit["usage"]["total_tokens"] == 13 and audit["elapsed_s"] >= 0
    assert audit["prompt"] == prompt
    assert audit["image_sha256"] == [hashlib.sha256(im).hexdigest() for im in images]
    assert audit["request_sha256"] == hashlib.sha256(kwargs["body"]).hexdigest()
    assert "base64" not in json.dumps(audit, allow_nan=False)


@pytest.mark.parametrize("data", [
    b"bad envelope", b'{"choices":[]}', b'{"choices":[null]}',
    _reply("not JSON"), _reply("[]"), _reply("{}"), _reply('{"action":true}'),
    _reply('{"action":"skip"}'), _reply('{"action":"stay","extra":"stay"}'),
    _reply('{"action":"defer","action":"stay"}'),
    _reply('{"action":"stay"}', "length"),
])
def test_bad_replies_fail_closed(connection, data):
    client = LocalVision()
    connection.return_value.getresponse.return_value.read.return_value = data
    with pytest.raises((ValueError, RuntimeError)):
        client("Review", [_png()], {"action": ["stay", "defer"]})
    record, = client.calls
    assert record["error"] and record["raw_output"] is None
    assert record["elapsed_s"] >= 0
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("status", [302, 307, 400, 503])
def test_http_errors_never_redirect_or_read_body(connection, status):
    response = connection.return_value.getresponse.return_value
    response.status = status
    client = LocalVision()
    with pytest.raises(RuntimeError, match=str(status)):
        client("Review", [_png()], {"action": ["stay"]})
    response.read.assert_not_called()
    assert connection.call_count == 1
    assert client.calls[0]["http_status"] == status


def test_no_transport_details_in_audit_or_exception(connection):
    connection.return_value.getresponse.side_effect = TimeoutError("private diagnostic")
    client = LocalVision()
    with pytest.raises(RuntimeError) as error:
        client("Review", [_png()], {"action": ["stay"]})
    assert "private diagnostic" not in str(error.value) + json.dumps(client.calls)
    connection.return_value.close.assert_called_once()


def test_invalid_arguments_never_connect(connection):
    for options in ({"port": 0}, {"port": "example.invalid"}, {"port": True},
                    {"timeout": float("inf")}, {"timeout": -1}, {"model": ""}):
        with pytest.raises(ValueError):
            LocalVision(**options)
    client = LocalVision()
    for choices in ({}, {"x": []}, {"x": "abc"}, {"x": ["a", "a"]}, {"x": [1]}):
        with pytest.raises(ValueError):
            client("Review", [_png()], choices)
    with pytest.raises(ValueError):
        client("Review", [b"not png"], {"action": ["stay"]})
    assert client.calls == []
    connection.assert_not_called()
