"""Exceptions and reply parsing shared by RMA's operations.

This is the closed-track build: every model call goes through rma.reduction.openrouter_backend (OpenRouter), invoked
by the reduction pipelines. RMA's own direct provider paths (the Claude Code CLI, the Anthropic Messages API,
OpenAI-compatible endpoints) are removed from this package.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass


class ModelConfigurationError(RuntimeError):
    """Raised when a requested model backend is not configured."""


class ModelRequestError(RuntimeError):
    """Raised when a configured model backend rejects or fails a request."""


@dataclass(frozen=True)
class ModelResponse:
    text: str
    provider: str
    model: str


def parse_json_response(raw: str):
    """Decode the first complete JSON value in a model reply.

    Tolerates ```json fences and trailing prose. Returns None if there is no
    decodable value. Mirrors rma.completeness._parse_json_block so both the
    orchestrator and the completeness passes accept the same replies.
    """
    raw = (raw or "").strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, re.DOTALL)
    if fence:
        raw = fence.group(1).strip()
    try:
        return json.loads(raw)
    except Exception:
        pass
    # Decode the FIRST complete value starting at the earliest '{' or '[' so a
    # wrapper object is not mistaken for one of its inner arrays.
    decoder = json.JSONDecoder()
    for start in sorted(i for i in (raw.find("{"), raw.find("[")) if i >= 0):
        try:
            value, _ = decoder.raw_decode(raw[start:])
            return value
        except Exception:
            continue
    return None
