"""Tests for CLI polish: help text, guarantees, error messages."""
from __future__ import annotations

from typer.testing import CliRunner

from assist.cli import app

runner = CliRunner()


class TestAppHelp:
    def test_app_help_mentions_guarantees(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert "Guarantees" in result.output

    def test_app_help_mentions_deterministic(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert "Deterministic" in result.output

    def test_app_help_mentions_brainstorm(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert "brainstorm" in result.output

    def test_app_help_mentions_replay(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert "replay" in result.output


class TestBrainstormHelp:
    def test_brainstorm_help_mentions_guarantees(self) -> None:
        result = runner.invoke(app, ["brainstorm", "--help"])
        assert "Guarantees" in result.output

    def test_brainstorm_help_mentions_bounded(self) -> None:
        result = runner.invoke(app, ["brainstorm", "--help"])
        assert "bounded" in result.output

    def test_brainstorm_help_mentions_failure_modes(self) -> None:
        result = runner.invoke(app, ["brainstorm", "--help"])
        assert "Failure modes" in result.output

    def test_brainstorm_help_lists_all_flags(self) -> None:
        result = runner.invoke(app, ["brainstorm", "--help"])
        assert "--set" in result.output
        assert "--llm-input" in result.output
        assert "--non-interactive" in result.output
        assert "--save-run" in result.output
        assert "--model" in result.output


class TestReplayHelp:
    def test_replay_help_mentions_zero_llm(self) -> None:
        result = runner.invoke(app, ["replay", "--help"])
        assert "zero LLM calls" in result.output

    def test_replay_help_mentions_deterministic(self) -> None:
        result = runner.invoke(app, ["replay", "--help"])
        assert "deterministic" in result.output
