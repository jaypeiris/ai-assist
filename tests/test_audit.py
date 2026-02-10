"""Tests for audit logging."""
from __future__ import annotations

import json
from pathlib import Path

from assist.audit import AuditLogger, redact


# ── Redaction ───────────────────────────────────────────────────────


class TestRedact:
    def test_openai_key(self) -> None:
        text = "key is sk-abc123def456ghi789jkl012mno345"
        assert "sk-" not in redact(text)
        assert "***REDACTED***" in redact(text)

    def test_anthropic_key(self) -> None:
        text = "key is sk-ant-abc123-def456-ghi789-jklmno"
        assert "sk-ant-" not in redact(text)

    def test_bearer_token(self) -> None:
        text = "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.test"
        assert "eyJ" not in redact(text)

    def test_no_secrets_unchanged(self) -> None:
        text = "This is a normal prompt about scaling APIs."
        assert redact(text) == text

    def test_multiple_secrets(self) -> None:
        text = "keys: sk-abc123def456ghi789jkl012mno345 and sk-xyz789abc123def456ghi012jkl345"
        result = redact(text)
        assert result.count("***REDACTED***") == 2


# ── AuditLogger ─────────────────────────────────────────────────────


class TestAuditLogger:
    def test_creates_file(self, tmp_path: Path) -> None:
        log_file = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_file)
        logger.log_start("brainstorm", "openai", "gpt-4o")

        assert log_file.exists()

    def test_append_only(self, tmp_path: Path) -> None:
        log_file = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_file)
        logger.log_start("brainstorm", "openai", "gpt-4o")
        logger.log_end("output")

        lines = log_file.read_text().strip().split("\n")
        assert len(lines) == 2

    def test_json_lines_format(self, tmp_path: Path) -> None:
        log_file = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_file)
        logger.log_start("brainstorm", "openai", "gpt-4o")

        lines = log_file.read_text().strip().split("\n")
        entry = json.loads(lines[0])
        assert entry["event"] == "run_start"
        assert entry["mode"] == "brainstorm"
        assert "timestamp" in entry

    def test_log_prompt(self, tmp_path: Path) -> None:
        log_file = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_file)
        logger.log_prompt("What is 2+2?", "gpt-4o")

        entry = json.loads(log_file.read_text().strip())
        assert entry["event"] == "llm_prompt"
        assert entry["prompt"] == "What is 2+2?"

    def test_log_response(self, tmp_path: Path) -> None:
        log_file = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_file)
        logger.log_response("The answer is 4.", "gpt-4o")

        entry = json.loads(log_file.read_text().strip())
        assert entry["event"] == "llm_response"
        assert entry["response"] == "The answer is 4."

    def test_log_end_captures_length(self, tmp_path: Path) -> None:
        log_file = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_file)
        logger.log_end("short output")

        entry = json.loads(log_file.read_text().strip())
        assert entry["event"] == "run_end"
        assert entry["output_length"] == len("short output")

    def test_secrets_redacted_in_prompt(self, tmp_path: Path) -> None:
        log_file = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_file)
        logger.log_prompt("key: sk-abc123def456ghi789jkl012mno345", "gpt-4o")

        entry = json.loads(log_file.read_text().strip())
        assert "sk-" not in entry["prompt"]
        assert "***REDACTED***" in entry["prompt"]

    def test_secrets_redacted_in_response(self, tmp_path: Path) -> None:
        log_file = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_file)
        logger.log_response("token: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.test", "gpt-4o")

        entry = json.loads(log_file.read_text().strip())
        assert "eyJ" not in entry["response"]

    def test_full_session(self, tmp_path: Path) -> None:
        log_file = tmp_path / "audit.jsonl"
        logger = AuditLogger(log_file)

        logger.log_start("brainstorm", "openai", "gpt-4o")
        logger.log_prompt("prompt 1", "gpt-4o")
        logger.log_response("response 1", "gpt-4o")
        logger.log_prompt("prompt 2", "gpt-4o")
        logger.log_response("response 2", "gpt-4o")
        logger.log_end("final output")

        lines = log_file.read_text().strip().split("\n")
        assert len(lines) == 6
        events = [json.loads(l)["event"] for l in lines]
        assert events == [
            "run_start", "llm_prompt", "llm_response",
            "llm_prompt", "llm_response", "run_end",
        ]
