"""Tests for run state capture and replay."""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import pytest
from typer.testing import CliRunner

from assist.cli import app
from assist.core.enums import ReasoningPhase
from assist.core.models import ReasoningResult
from assist.runstate import RunState

runner = CliRunner()


def _mock_reasoning(content: str = "LLM synthesized output."):
    return ReasoningResult(phase=ReasoningPhase.REASON, content=content)


# ── RunState model ──────────────────────────────────────────────────


class TestRunState:
    def test_roundtrip_json(self) -> None:
        state = RunState(
            mode="brainstorm",
            values={"problem": "test", "audience": "general"},
            provider="openai",
            model="gpt-4o",
            final_output="== Inputs ==\n\n  problem: test\n",
        )
        data = json.loads(state.to_json())
        restored = RunState.from_dict(data)

        assert restored.mode == state.mode
        assert restored.values == state.values
        assert restored.provider == state.provider
        assert restored.model == state.model
        assert restored.final_output == state.final_output

    def test_save_and_load(self, tmp_path: Path) -> None:
        state = RunState(
            mode="brainstorm",
            values={"problem": "scale"},
            final_output="output text",
        )
        filepath = tmp_path / "run.json"
        state.save(filepath)
        loaded = RunState.load(filepath)

        assert loaded.mode == "brainstorm"
        assert loaded.values == {"problem": "scale"}
        assert loaded.final_output == "output text"

    def test_load_invalid_file(self, tmp_path: Path) -> None:
        filepath = tmp_path / "bad.json"
        filepath.write_text("[1, 2, 3]")

        with pytest.raises(ValueError, match="expected object"):
            RunState.load(filepath)

    def test_defaults(self) -> None:
        state = RunState(mode="test", values={})
        assert state.reasoning_transcript == []
        assert state.provider is None
        assert state.model is None
        assert state.max_reasoning_turns == 5
        assert state.final_output == ""


# ── --save-run flag ─────────────────────────────────────────────────


class TestSaveRunCLI:
    def test_save_run_creates_file_deterministic(self, tmp_schemas: Path, tmp_path: Path) -> None:
        """--save-run in deterministic mode captures synthesis output."""
        run_file = tmp_path / "run.json"
        env = {k: v for k, v in os.environ.items() if k != "ASSIST_LLM_PROVIDER"}
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                result = runner.invoke(
                    app,
                    ["brainstorm", "--set", "problem=test",
                     "--save-run", str(run_file)],
                )

        assert result.exit_code == 0
        assert run_file.exists()

        state = RunState.load(run_file)
        assert state.mode == "brainstorm"
        assert state.values["problem"] == "test"
        assert "Brainstorm Directions" in state.final_output

    def test_save_run_creates_file_llm(self, tmp_schemas: Path, tmp_path: Path) -> None:
        """--save-run in LLM mode captures LLM synthesis output."""
        run_file = tmp_path / "run.json"
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, {"ASSIST_LLM_PROVIDER": "openai"}):
                with mock.patch(
                    "assist.cli.run_reasoning",
                    return_value=_mock_reasoning("LLM ideas"),
                ):
                    result = runner.invoke(
                        app,
                        ["brainstorm", "--set", "problem=test",
                         "--save-run", str(run_file)],
                    )

        assert result.exit_code == 0
        state = RunState.load(run_file)
        assert "LLM ideas" in state.final_output

    def test_save_run_captures_model(self, tmp_schemas: Path, tmp_path: Path) -> None:
        run_file = tmp_path / "run.json"
        env = {k: v for k, v in os.environ.items() if k != "ASSIST_LLM_PROVIDER"}
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                runner.invoke(
                    app,
                    ["brainstorm", "--set", "problem=test",
                     "--model", "gpt-4o-mini",
                     "--save-run", str(run_file)],
                )

        state = RunState.load(run_file)
        assert state.model == "gpt-4o-mini"


# ── replay command ──────────────────────────────────────────────────


class TestReplayCLI:
    def test_replay_produces_saved_output(self, tmp_path: Path) -> None:
        state = RunState(
            mode="brainstorm",
            values={"problem": "test"},
            final_output="== Inputs ==\n\n  problem: test\n\n== Synthesis ==\n\nideas",
        )
        run_file = tmp_path / "run.json"
        state.save(run_file)

        result = runner.invoke(app, ["replay", str(run_file)])

        assert result.exit_code == 0
        assert "== Inputs ==" in result.output
        assert "problem: test" in result.output
        assert "ideas" in result.output

    def test_replay_missing_file_errors(self) -> None:
        result = runner.invoke(app, ["replay", "/no/such/file.json"])

        assert result.exit_code == 1
        assert "not found" in result.output

    def test_replay_invalid_json_errors(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text("not json")

        result = runner.invoke(app, ["replay", str(bad)])

        assert result.exit_code == 1

    def test_replay_makes_zero_llm_calls(self, tmp_path: Path) -> None:
        state = RunState(
            mode="brainstorm",
            values={"problem": "test"},
            final_output="output",
        )
        run_file = tmp_path / "run.json"
        state.save(run_file)

        with mock.patch("assist.llm.call_llm") as mock_llm:
            result = runner.invoke(app, ["replay", str(run_file)])

        assert result.exit_code == 0
        mock_llm.assert_not_called()

    def test_replay_deterministic(self, tmp_path: Path) -> None:
        state = RunState(
            mode="brainstorm",
            values={"problem": "scale"},
            final_output="deterministic output",
        )
        run_file = tmp_path / "run.json"
        state.save(run_file)

        r1 = runner.invoke(app, ["replay", str(run_file)])
        r2 = runner.invoke(app, ["replay", str(run_file)])

        assert r1.output == r2.output

    def test_replay_in_help(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert "replay" in result.output
