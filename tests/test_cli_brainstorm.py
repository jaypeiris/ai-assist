"""Integration tests for the brainstorm CLI mode."""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from assist.cli import app
from assist.collect import collect_fields
from assist.core.enums import ReasoningPhase
from assist.core.models import ReasoningResult

runner = CliRunner()


def _mock_reasoning(content: str = "LLM synthesized output."):
    """Return a ReasoningResult suitable for mocking run_reasoning."""
    return ReasoningResult(phase=ReasoningPhase.REASON, content=content)


# ── Full deterministic flow ─────────────────────────────────────────


class TestBrainstormDeterministicFlow:
    """Deterministic mode: no LLM, no provider, real synthesis output."""

    def _clean_env(self):
        return {k: v for k, v in os.environ.items() if k != "ASSIST_LLM_PROVIDER"}

    def test_produces_structured_output(self, tmp_schemas: Path) -> None:
        """Deterministic brainstorm must produce a useful artifact."""
        env = self._clean_env()
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                result = runner.invoke(
                    app,
                    ["brainstorm", "--set", "problem=scaling APIs"],
                )

        assert result.exit_code == 0
        assert "== Inputs ==" in result.output
        assert "problem: scaling APIs" in result.output
        assert "== Synthesis ==" in result.output
        # Must contain real brainstorm content, not placeholders.
        assert "Problem" in result.output
        assert "scaling APIs" in result.output
        assert "Brainstorm Directions" in result.output
        assert "Suggested Next Steps" in result.output

    def test_defaults_appear_in_output(self, tmp_schemas: Path) -> None:
        env = self._clean_env()
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                result = runner.invoke(
                    app,
                    ["brainstorm", "--set", "problem=test"],
                )

        assert result.exit_code == 0
        assert "audience: general" in result.output
        assert "count: 5" in result.output

    def test_prompts_for_missing_required_field(self, tmp_schemas: Path) -> None:
        """Only 'problem' should be prompted; audience and count have defaults."""
        env = self._clean_env()
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch(
                    "assist.cli.collect_fields",
                    wraps=collect_fields,
                ) as mock_collect:
                    result = runner.invoke(
                        app,
                        ["brainstorm"],
                        input="user typed problem\n",
                    )

        assert result.exit_code == 0
        # collect_fields was called without 'problem' pre-filled
        _, kwargs = mock_collect.call_args
        assert "problem" not in kwargs.get("provided", mock_collect.call_args[0][1])
        # The value from stdin was collected and appears in output
        assert "problem: user typed problem" in result.output

    def test_set_overrides_skip_prompting(self, tmp_schemas: Path) -> None:
        """All required fields provided via --set: no prompting at all."""
        env = self._clean_env()
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                result = runner.invoke(
                    app,
                    [
                        "brainstorm",
                        "--set", "problem=test",
                        "--set", "audience=engineers",
                        "--set", "count=10",
                    ],
                )

        assert result.exit_code == 0
        assert "audience: engineers" in result.output
        assert "count: 10" in result.output
        assert "What problem" not in result.output

    def test_no_llm_calls_in_deterministic_mode(self, tmp_schemas: Path) -> None:
        """Without provider, run_reasoning must never be called."""
        env = self._clean_env()
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("assist.cli.run_reasoning") as mock_reason:
                    result = runner.invoke(
                        app,
                        ["brainstorm", "--set", "problem=test"],
                    )

        assert result.exit_code == 0
        mock_reason.assert_not_called()

    def test_count_controls_directions(self, tmp_schemas: Path) -> None:
        """The count field should control number of brainstorm directions."""
        env = self._clean_env()
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                result = runner.invoke(
                    app,
                    ["brainstorm", "--set", "problem=test", "--set", "count=3"],
                )

        assert result.exit_code == 0
        assert "  3." in result.output
        assert "  4." not in result.output


# ── LLM-enabled flow ───────────────────────────────────────────────


class TestBrainstormLLMFlow:
    """LLM mode: provider set, reasoning runs, LLM synthesis used."""

    def test_llm_reasoning_when_provider_set(self, tmp_schemas: Path) -> None:
        """With provider set, run_reasoning is called and its output used."""
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, {"ASSIST_LLM_PROVIDER": "openai"}):
                with mock.patch(
                    "assist.cli.run_reasoning",
                    return_value=_mock_reasoning("LLM says: use microservices"),
                ) as mock_reason:
                    result = runner.invoke(
                        app,
                        ["brainstorm", "--set", "problem=scaling APIs"],
                    )

        assert result.exit_code == 0
        mock_reason.assert_called_once()
        assert "LLM says: use microservices" in result.output

    def test_model_forwarded_to_reasoning(self, tmp_schemas: Path) -> None:
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, {"ASSIST_LLM_PROVIDER": "openai"}):
                with mock.patch(
                    "assist.cli.run_reasoning",
                    return_value=_mock_reasoning(),
                ) as mock_reason:
                    result = runner.invoke(
                        app,
                        ["brainstorm", "--set", "problem=test", "--model", "gpt-4o-mini"],
                    )

        assert result.exit_code == 0
        _, kwargs = mock_reason.call_args
        assert kwargs["model"] == "gpt-4o-mini"

    def test_reasoning_error_exits_cleanly(self, tmp_schemas: Path) -> None:
        from assist.core.errors import PhaseError

        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, {"ASSIST_LLM_PROVIDER": "openai"}):
                with mock.patch(
                    "assist.cli.run_reasoning",
                    side_effect=PhaseError("API key missing"),
                ):
                    result = runner.invoke(
                        app,
                        ["brainstorm", "--set", "problem=test"],
                    )

        assert result.exit_code == 1
        assert "API key missing" in result.output


# ── --llm-input flag ────────────────────────────────────────────────


class TestBrainstormLLMInput:
    def test_llm_input_uses_llm_collection(self, tmp_schemas: Path) -> None:
        """--llm-input should call collect_fields_llm, not collect_fields."""
        fake_values = {"problem": "from LLM", "audience": "general", "count": "5"}

        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, {"ASSIST_LLM_PROVIDER": "openai"}):
                with mock.patch(
                    "assist.cli.collect_fields_llm", return_value=fake_values,
                ) as mock_llm_collect:
                    with mock.patch(
                        "assist.cli.collect_fields",
                    ) as mock_det_collect:
                        with mock.patch(
                            "assist.cli.run_reasoning",
                            return_value=_mock_reasoning(),
                        ):
                            result = runner.invoke(
                                app,
                                ["brainstorm", "--llm-input"],
                            )

        assert result.exit_code == 0
        mock_llm_collect.assert_called_once()
        mock_det_collect.assert_not_called()
        assert "problem: from LLM" in result.output

    def test_without_llm_input_uses_deterministic(self, tmp_schemas: Path) -> None:
        """Default (no --llm-input) should call collect_fields."""
        env = {k: v for k, v in os.environ.items() if k != "ASSIST_LLM_PROVIDER"}
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch(
                    "assist.cli.collect_fields",
                    return_value={"problem": "det", "audience": "general", "count": "5"},
                ) as mock_det_collect:
                    with mock.patch(
                        "assist.cli.collect_fields_llm",
                    ) as mock_llm_collect:
                        result = runner.invoke(app, ["brainstorm"])

        assert result.exit_code == 0
        mock_det_collect.assert_called_once()
        mock_llm_collect.assert_not_called()

    def test_llm_input_without_provider_errors(self, tmp_schemas: Path) -> None:
        """--llm-input requires ASSIST_LLM_PROVIDER to be set."""
        env = {k: v for k, v in os.environ.items() if k != "ASSIST_LLM_PROVIDER"}
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                result = runner.invoke(
                    app,
                    ["brainstorm", "--llm-input", "--set", "problem=test"],
                )

        assert result.exit_code == 1
        assert "ASSIST_LLM_PROVIDER" in result.output

    def test_model_forwarded_to_llm_collection(self, tmp_schemas: Path) -> None:
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, {"ASSIST_LLM_PROVIDER": "openai"}):
                with mock.patch(
                    "assist.cli.collect_fields_llm",
                    return_value={"problem": "x", "audience": "general", "count": "5"},
                ) as mock_llm_collect:
                    with mock.patch(
                        "assist.cli.run_reasoning",
                        return_value=_mock_reasoning(),
                    ):
                        result = runner.invoke(
                            app,
                            ["brainstorm", "--llm-input", "--model", "gpt-4o-mini"],
                        )

        assert result.exit_code == 0
        _, kwargs = mock_llm_collect.call_args
        assert kwargs["model"] == "gpt-4o-mini"


# ── Error paths ─────────────────────────────────────────────────────


class TestBrainstormErrors:
    def test_missing_schema_errors(self, tmp_path: Path) -> None:
        empty_dir = tmp_path / "empty_schemas"
        empty_dir.mkdir()
        with mock.patch("assist.cli.SCHEMAS_DIR", empty_dir):
            result = runner.invoke(app, ["brainstorm"])

        assert result.exit_code == 1
        assert "not found" in result.output


# ── Replay ──────────────────────────────────────────────────────────


class TestReplay:
    def test_replay_works_without_provider(self, tmp_path: Path) -> None:
        """Replay never resolves provider."""
        from assist.runstate import RunState

        state = RunState(
            mode="brainstorm",
            values={"problem": "test"},
            final_output="Replayed output.",
        )
        run_file = tmp_path / "run.json"
        state.save(run_file)

        env = {k: v for k, v in os.environ.items() if k != "ASSIST_LLM_PROVIDER"}
        with mock.patch.dict(os.environ, env, clear=True):
            result = runner.invoke(app, ["replay", str(run_file)])

        assert result.exit_code == 0
        assert "Replayed output." in result.output


# ── Help text ───────────────────────────────────────────────────────


class TestBrainstormHelp:
    def test_help_shows_description(self) -> None:
        result = runner.invoke(app, ["brainstorm", "--help"])

        assert result.exit_code == 0
        assert "Brainstorm ideas" in result.output

    def test_help_shows_flags(self) -> None:
        result = runner.invoke(app, ["brainstorm", "--help"])

        assert "--set" in result.output
        assert "--model" in result.output
        assert "--llm-input" in result.output

    def test_no_template_argument_in_help(self) -> None:
        """brainstorm should NOT require a template name."""
        result = runner.invoke(app, ["brainstorm", "--help"])

        assert "TEMPLATE_NAME" not in result.output

    def test_app_help_lists_brainstorm(self) -> None:
        result = runner.invoke(app, ["--help"])

        assert "brainstorm" in result.output
