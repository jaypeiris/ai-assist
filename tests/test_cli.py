"""Tests for CLI commands via Typer's test runner."""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from assist.cli import app

runner = CliRunner()


def test_list_command(tmp_templates: Path) -> None:
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            result = runner.invoke(app, ["list"])
    assert result.exit_code == 0
    assert "alpha" in result.output
    assert "beta" in result.output


def test_render_command(tmp_templates: Path) -> None:
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            result = runner.invoke(app, ["render", "alpha", "test problem"])
    assert result.exit_code == 0
    assert "test problem" in result.output
    assert "none" in result.output  # default for context


def test_render_with_override(tmp_templates: Path) -> None:
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            result = runner.invoke(
                app, ["render", "alpha", "test problem", "--set", "context=override"]
            )
    assert result.exit_code == 0
    assert "override" in result.output


def test_render_unknown_template(tmp_templates: Path) -> None:
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            result = runner.invoke(app, ["render", "nonexistent", "idea"])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_run_without_provider(tmp_templates: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != "ASSIST_LLM_PROVIDER"}
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            with mock.patch.dict(os.environ, env, clear=True):
                result = runner.invoke(app, ["run", "alpha", "test"])
    assert result.exit_code == 1
    assert "ASSIST_LLM_PROVIDER" in result.output


def test_decide_without_provider(tmp_templates: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != "ASSIST_LLM_PROVIDER"}
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            with mock.patch.dict(os.environ, env, clear=True):
                result = runner.invoke(app, ["decide", "alpha", "test"])
    assert result.exit_code == 1
    assert "ASSIST_LLM_PROVIDER" in result.output


def test_decide_runs_interview(tmp_templates: Path) -> None:
    """Verify decide wires through to run_interview and prints its output."""
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            with mock.patch(
                "assist.cli.run_interview", return_value="final interview output"
            ) as mock_interview:
                result = runner.invoke(app, ["decide", "alpha", "my idea"])
    assert result.exit_code == 0
    assert "final interview output" in result.output
    # Verify the base prompt was passed through.
    call_args = mock_interview.call_args
    base_prompt = call_args[0][0]
    assert "my idea" in base_prompt


def test_decide_with_override(tmp_templates: Path) -> None:
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            with mock.patch(
                "assist.cli.run_interview", return_value="ok"
            ) as mock_interview:
                result = runner.invoke(
                    app,
                    ["decide", "alpha", "idea", "--set", "context=custom"],
                )
    assert result.exit_code == 0
    base_prompt = mock_interview.call_args[0][0]
    assert "custom" in base_prompt


def test_decide_forwards_model(tmp_templates: Path) -> None:
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            with mock.patch(
                "assist.cli.run_interview", return_value="ok"
            ) as mock_interview:
                result = runner.invoke(
                    app,
                    ["decide", "alpha", "idea", "--model", "gpt-4o-mini"],
                )
    assert result.exit_code == 0
    assert mock_interview.call_args[0][1] == "gpt-4o-mini"


def test_decide_no_idea_prompts_for_seed(tmp_templates: Path) -> None:
    """When IDEA is omitted, decide should prompt for the primary slot."""
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            with mock.patch(
                "assist.cli.run_interview", return_value="interview result"
            ) as mock_interview:
                # alpha template has slots [problem, context] → primary = problem.
                # Typer runner's `input` kwarg feeds stdin.
                result = runner.invoke(
                    app, ["decide", "alpha"], input="my seed idea\n"
                )
    assert result.exit_code == 0
    assert "Briefly describe the problem" in result.output
    assert "interview result" in result.output
    # The rendered base prompt should contain the seed answer.
    base_prompt = mock_interview.call_args[0][0]
    assert "my seed idea" in base_prompt


def test_decide_no_idea_uses_system_slot(tmp_templates: Path) -> None:
    """beta template has slots [system, depth] → prompt should ask for 'system'."""
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            with mock.patch(
                "assist.cli.run_interview", return_value="ok"
            ):
                result = runner.invoke(
                    app, ["decide", "beta"], input="my system desc\n"
                )
    assert result.exit_code == 0
    assert "Briefly describe the system" in result.output


def test_decide_no_idea_empty_input_errors(tmp_templates: Path) -> None:
    """Empty seed input should error, not proceed."""
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            result = runner.invoke(app, ["decide", "alpha"], input="\n")
    assert result.exit_code == 1
    assert "no input provided" in result.output


def test_decide_no_idea_eof_errors(tmp_templates: Path) -> None:
    """EOF on seed input should error."""
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            result = runner.invoke(app, ["decide", "alpha"], input="")
    assert result.exit_code == 1


def test_decide_with_idea_still_works(tmp_templates: Path) -> None:
    """Providing IDEA positionally should skip the seed prompt entirely."""
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            with mock.patch(
                "assist.cli.run_interview", return_value="done"
            ) as mock_interview:
                result = runner.invoke(app, ["decide", "alpha", "explicit idea"])
    assert result.exit_code == 0
    # Should NOT contain the seed prompt text.
    assert "Briefly describe" not in result.output
    assert "explicit idea" in mock_interview.call_args[0][0]


def test_doctor_passes(tmp_templates: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != "ASSIST_LLM_PROVIDER"}
    with mock.patch("assist.cli.TEMPLATES_DIR", tmp_templates):
        with mock.patch("assist.templates.TEMPLATES_DIR", tmp_templates):
            with mock.patch.dict(os.environ, env, clear=True):
                result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "All checks passed" in result.output
