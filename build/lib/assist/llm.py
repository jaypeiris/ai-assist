"""Thin HTTP clients for OpenAI and Anthropic (no SDKs)."""
from __future__ import annotations

import json
import os
import urllib.request
import urllib.error

from assist.core.errors import PhaseError


def _require_env(var: str) -> str:
    val = os.environ.get(var)
    if not val:
        raise PhaseError(f"Environment variable {var} is not set.")
    return val


def call_openai(prompt: str, model: str) -> str:
    """Call the OpenAI Responses API over HTTPS."""
    api_key = _require_env("OPENAI_API_KEY")
    url = "https://api.openai.com/v1/responses"
    payload = {
        "model": model,
        "input": prompt,
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode() if e.fp else str(e)
        raise PhaseError(f"OpenAI API error ({e.code}): {detail}") from e
    except urllib.error.URLError as e:
        raise PhaseError(f"OpenAI network error: {e.reason}") from e

    # Responses API returns output as a list of items.
    for item in body.get("output", []):
        if item.get("type") == "message":
            parts = item.get("content", [])
            return "".join(p.get("text", "") for p in parts)
    return body.get("output_text", "")


def call_anthropic(prompt: str, model: str) -> str:
    """Call the Anthropic Messages API over HTTPS."""
    api_key = _require_env("ANTHROPIC_API_KEY")
    url = "https://api.anthropic.com/v1/messages"
    payload = {
        "model": model,
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": prompt}],
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode() if e.fp else str(e)
        raise PhaseError(f"Anthropic API error ({e.code}): {detail}") from e
    except urllib.error.URLError as e:
        raise PhaseError(f"Anthropic network error: {e.reason}") from e

    blocks = body.get("content", [])
    return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")


def call_llm(prompt: str, model: str | None = None) -> str:
    """Dispatch to the correct provider based on ASSIST_LLM_PROVIDER."""
    provider = os.environ.get("ASSIST_LLM_PROVIDER", "").lower()
    if provider == "openai":
        return call_openai(prompt, model or "gpt-4o")
    elif provider == "anthropic":
        return call_anthropic(prompt, model or "claude-sonnet-4-20250514")
    else:
        raise PhaseError(
            "ASSIST_LLM_PROVIDER is not set. "
            "Set it to 'openai' or 'anthropic' and provide the matching API key."
        )
