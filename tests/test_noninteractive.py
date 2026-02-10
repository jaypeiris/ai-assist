"""Tests for non-interactive / batch mode."""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import pytest
from typer.testing import CliRunner

from assist.cli import app
from assist.collect import collect_fields_noninteractive
from assist.core.enums import FieldKind
from assist.core.errors import CollectionError
from assist.core.models import Field, Schema

runner = CliRunner()


# ── Helpers ──────────────────────────────────────────────────────────


def _field(name: str, *, required: bool = True, default: str | None = None) -> Field:
    return Field(name=name, description=f"{name}?", kind=FieldKind.TEXT,
                 required=required, default=default)


def _schema(*fields: Field) -> Schema:
    return Schema(fields=fields)


def _clean_env():
    return {k: v for k, v in os.environ.items() if k != "ASSIST_LLM_PROVIDER"}


# ── collect_fields_noninteractive ───────────────────────────────────


class TestCollectFieldsNoninteractive:
    def test_all_provided(self) -> None:
        schema = _schema(_field("a"), _field("b"))
        values = collect_fields_noninteractive(schema, {"a": "x", "b": "y"})
        assert values == {"a": "x", "b": "y"}

    def test_defaults_used(self) -> None:
        schema = _schema(_field("a"), _field("b", default="default_b"))
        values = collect_fields_noninteractive(schema, {"a": "x"})
        assert values == {"a": "x", "b": "default_b"}

    def test_missing_required_raises(self) -> None:
        schema = _schema(_field("a"), _field("b"))
        with pytest.raises(CollectionError, match="missing required fields: a, b"):
            collect_fields_noninteractive(schema, {})

    def test_missing_one_required_raises(self) -> None:
        schema = _schema(_field("a"), _field("b"))
        with pytest.raises(CollectionError, match="b"):
            collect_fields_noninteractive(schema, {"a": "x"})

    def test_error_suggests_set_flag(self) -> None:
        schema = _schema(_field("x"))
        with pytest.raises(CollectionError, match="--set"):
            collect_fields_noninteractive(schema, {})

    def test_optional_fields_skipped(self) -> None:
        schema = _schema(_field("a"), _field("opt", required=False))
        values = collect_fields_noninteractive(schema, {"a": "x"})
        assert values == {"a": "x"}
        assert "opt" not in values

    def test_override_beats_default(self) -> None:
        schema = _schema(_field("a", default="d"))
        values = collect_fields_noninteractive(schema, {"a": "override"})
        assert values["a"] == "override"

    def test_all_defaults_no_overrides(self) -> None:
        schema = _schema(_field("a", default="da"), _field("b", default="db"))
        values = collect_fields_noninteractive(schema, {})
        assert values == {"a": "da", "b": "db"}


# ── CLI integration ─────────────────────────────────────────────────


class TestNonInteractiveCLI:
    def test_non_interactive_produces_synthesis(self, tmp_schemas: Path) -> None:
        """Non-interactive mode must produce useful deterministic synthesis."""
        env = _clean_env()
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                result = runner.invoke(
                    app,
                    ["brainstorm", "--non-interactive",
                     "--set", "problem=test"],
                )

        assert result.exit_code == 0
        assert "problem: test" in result.output
        assert "== Synthesis ==" in result.output
        assert "Brainstorm Directions" in result.output

    def test_non_interactive_missing_required_errors(self, tmp_schemas: Path) -> None:
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            result = runner.invoke(
                app,
                ["brainstorm", "--non-interactive"],
            )

        assert result.exit_code == 1

    def test_non_interactive_short_flag(self, tmp_schemas: Path) -> None:
        env = _clean_env()
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                result = runner.invoke(
                    app,
                    ["brainstorm", "-n", "--set", "problem=test"],
                )

        assert result.exit_code == 0

    def test_non_interactive_skips_reasoning(self, tmp_schemas: Path) -> None:
        """Non-interactive mode must never call run_reasoning."""
        env = _clean_env()
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("assist.cli.run_reasoning") as mock_reason:
                    runner.invoke(
                        app,
                        ["brainstorm", "-n", "--set", "problem=test"],
                    )

        mock_reason.assert_not_called()

    def test_non_interactive_skips_reasoning_even_with_provider(self, tmp_schemas: Path) -> None:
        """Non-interactive mode skips reasoning even when provider is set."""
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, {"ASSIST_LLM_PROVIDER": "openai"}):
                with mock.patch("assist.cli.run_reasoning") as mock_reason:
                    runner.invoke(
                        app,
                        ["brainstorm", "-n", "--set", "problem=test"],
                    )

        mock_reason.assert_not_called()

    def test_non_interactive_defaults_fill_in(self, tmp_schemas: Path) -> None:
        """Audience and count have defaults, so only problem is needed."""
        env = _clean_env()
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch.dict(os.environ, env, clear=True):
                result = runner.invoke(
                    app,
                    ["brainstorm", "-n", "--set", "problem=test"],
                )

        assert result.exit_code == 0
        assert "audience: general" in result.output
        assert "count: 5" in result.output

    def test_non_interactive_in_help(self) -> None:
        result = runner.invoke(app, ["brainstorm", "--help"])
        assert "--non-interactive" in result.output

    def test_non_interactive_overrides_llm_input(self, tmp_schemas: Path) -> None:
        """--non-interactive takes precedence over --llm-input."""
        with mock.patch("assist.cli.SCHEMAS_DIR", tmp_schemas):
            with mock.patch("assist.cli.collect_fields_llm") as mock_llm:
                result = runner.invoke(
                    app,
                    ["brainstorm", "-n", "--llm-input",
                     "--set", "problem=test"],
                )

        assert result.exit_code == 0
        mock_llm.assert_not_called()
