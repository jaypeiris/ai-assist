"""Optional audit logging: append-only JSON lines with secret redaction."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any


# Patterns that look like API keys or secrets.
_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{20,}"),          # OpenAI keys
    re.compile(r"sk-ant-[A-Za-z0-9\-]{20,}"),    # Anthropic keys
    re.compile(r"(?i)bearer\s+\S{20,}"),          # Bearer tokens
)

_REDACTED = "***REDACTED***"


def redact(text: str) -> str:
    """Replace patterns that look like secrets with a redaction marker."""
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(_REDACTED, text)
    return text


class AuditLogger:
    """Append-only JSON-lines audit logger.

    Each entry is a single JSON object on one line, containing:
    - timestamp (ISO 8601)
    - event type
    - event-specific data (secrets redacted)
    """

    def __init__(self, filepath: Path) -> None:
        self._filepath = filepath

    def _write(self, entry: dict[str, Any]) -> None:
        entry["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        line = json.dumps(entry, default=str)
        with open(self._filepath, "a") as f:
            f.write(line + "\n")

    def log_start(self, mode: str, provider: str | None, model: str | None) -> None:
        self._write({
            "event": "run_start",
            "mode": mode,
            "provider": provider,
            "model": model,
        })

    def log_prompt(self, prompt: str, model: str | None) -> None:
        self._write({
            "event": "llm_prompt",
            "prompt": redact(prompt),
            "model": model,
        })

    def log_response(self, response: str, model: str | None) -> None:
        self._write({
            "event": "llm_response",
            "response": redact(response),
            "model": model,
        })

    def log_end(self, final_output: str) -> None:
        self._write({
            "event": "run_end",
            "output_length": len(final_output),
        })
