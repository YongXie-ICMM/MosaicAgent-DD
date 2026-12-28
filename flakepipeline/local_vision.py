"""Opt-in local vision judgments with auditable inputs and constrained replies."""
from __future__ import annotations

import base64
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import time


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _schema(choices):
    if not isinstance(choices, dict) or not choices:
        raise ValueError("Supply at least one decision field")
    properties = {}
    for key, values in choices.items():
        if (not isinstance(key, str) or not key.strip()
                or not isinstance(values, list) or not values
                or not all(isinstance(s, str) and s.strip() for s in values)
                or len(set(values)) != len(values)):
            raise ValueError("Each field requires distinct nonempty string choices")
        properties[key] = {"type": "string", "enum": list(values)}
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


class LocalVision:
    """Call a local llama-server. No credentials, proxies, redirects or retries.

    The caller may persist calls as a local audit record. It contains prompt
    text and validated decisions. Image bytes and server error bodies stay out.
    """

    def __init__(self, port=19387, model="Qwen3VL-4B-Instruct-Q4_K_M.gguf", timeout=60):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Expected an integer TCP port")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Expected a model identifier")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Expected a finite positive timeout in seconds")
        self.port, self.model, self.timeout = port, model, timeout
        self.calls = []

    def __call__(self, prompt: str, images: list[bytes],
                 choices: dict[str, list[str]]) -> dict[str, str]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty prompt")
        if not isinstance(images, (list, tuple)) or not all(
                isinstance(png, bytes) and png.startswith(b"\x89PNG\r\n\x1a\n") for png in images):
            raise ValueError("Expected a sequence of PNG images")
        schema = _schema(choices)
        content = []
        for png in images:
            url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": url}})
        content.append({"type": "text", "text": prompt})
        options = {"model": self.model, "temperature": 0, "seed": 17, "max_tokens": 96}
        payload = {
            **options, "stream": False,
            "messages": [{"role": "user", "content": content}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "review", "strict": True, "schema": schema}},
        }
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        record = {
            **options, "started_utc": datetime.now(timezone.utc).isoformat(),
            "port": self.port, "prompt": prompt, "prompt_sha256": _sha(prompt.encode("utf-8")),
            "image_sha256": [_sha(png) for png in images], "request_sha256": _sha(body),
            "schema": schema, "usage": {}, "raw_output": None, "error": None,
        }
        self.calls.append(record)
        start = time.monotonic()
        try:
            # Direct connection to the IPv4 loopback literal, ignoring proxy variables.
            with closing(http.client.HTTPConnection("127.0.0.1", self.port,
                                                     timeout=self.timeout)) as conn:
                conn.request("POST", "/v1/chat/completions", body=body,
                             headers={"Content-Type": "application/json"})
                response = conn.getresponse()
                record["http_status"] = response.status
                if response.status != 200:
                    raise RuntimeError(f"Local vision HTTP status {response.status}")
                data = response.read(1_048_577)
                if len(data) > 1_048_576:
                    raise RuntimeError("Local vision response exceeds 1 MiB")
            record["response_sha256"] = _sha(data)
            answer = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object)
            usage = answer.get("usage") or {}
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if type(usage.get(key)) is int and usage[key] >= 0:
                    record["usage"][key] = usage[key]
            item, = answer["choices"]
            if item.get("finish_reason") != "stop" or item["message"].get("refusal"):
                raise RuntimeError("Local vision did not return a complete decision")
            raw = item["message"]["content"]
            record["output_sha256"] = _sha(raw.encode("utf-8"))
            decision = json.loads(raw, object_pairs_hook=_unique_object)
            if (not isinstance(decision, dict) or decision.keys() != choices.keys()
                    or any(decision[k] not in choices[k] for k in choices)):
                raise ValueError("Unexpected decision")
            record["raw_output"] = raw
            return decision
        except (OSError, http.client.HTTPException) as exc:
            record["error"] = "Local vision connection failed: " + type(exc).__name__
            raise RuntimeError(record["error"]) from None
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            record["error"] = "Invalid local vision response"
            raise ValueError(record["error"]) from None
        except RuntimeError as exc:
            record["error"] = str(exc)
            raise
        finally:
            record["elapsed_s"] = time.monotonic() - start
