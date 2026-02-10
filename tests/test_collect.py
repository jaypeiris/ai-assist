"""Tests for deterministic field collection."""
from __future__ import annotations

import io

import pytest

from assist.collect import collect_fields
from assist.core.enums import FieldKind
from assist.core.models import Field, Schema


# ── Helpers ──────────────────────────────────────────────────────────


def _field(
    name: str,
    prompt: str = "",
    required: bool = True,
    default: str | None = None,
) -> Field:
    return Field(
        name=name,
        description=prompt or f"{name}?",
        kind=FieldKind.TEXT,
        required=required,
        default=default,
    )


def _fake_input(answers: list[str]):
    """Return an input_fn that pops answers in order."""
    it = iter(answers)

    def _fn(prompt: str) -> str:
        return next(it)

    return _fn


# ── Tests ────────────────────────────────────────────────────────────


class TestCollectFields:
    def test_prompts_required_fields_only(self) -> None:
        schema = Schema(fields=(
            _field("req", prompt="Required field"),
            _field("opt", prompt="Optional field", required=False),
        ))
        out = io.StringIO()
        result = collect_fields(
            schema, {}, input_fn=_fake_input(["val"]), out=out,
        )

        assert result == {"req": "val"}
        assert out.getvalue() == "Required field: "

    def test_defaults_not_prompted(self) -> None:
        schema = Schema(fields=(
            _field("x", prompt="Enter x", default="fallback"),
        ))
        calls: list[str] = []

        def spy(prompt: str) -> str:
            calls.append(prompt)
            return "unused"

        out = io.StringIO()
        result = collect_fields(schema, {}, input_fn=spy, out=out)

        assert result == {"x": "fallback"}
        assert calls == []
        assert out.getvalue() == ""

    def test_overrides_not_prompted(self) -> None:
        schema = Schema(fields=(
            _field("topic", prompt="Topic?"),
        ))
        calls: list[str] = []

        def spy(prompt: str) -> str:
            calls.append(prompt)
            return "unused"

        out = io.StringIO()
        result = collect_fields(
            schema, {"topic": "override_val"}, input_fn=spy, out=out,
        )

        assert result == {"topic": "override_val"}
        assert calls == []
        assert out.getvalue() == ""

    def test_schema_field_order_preserved(self) -> None:
        schema = Schema(fields=(
            _field("c", prompt="C?"),
            _field("a", prompt="A?"),
            _field("b", prompt="B?"),
        ))
        out = io.StringIO()
        result = collect_fields(
            schema, {}, input_fn=_fake_input(["1", "2", "3"]), out=out,
        )

        assert list(result.keys()) == ["c", "a", "b"]
        assert list(result.values()) == ["1", "2", "3"]
        assert out.getvalue() == "C?: A?: B?: "

    def test_empty_input_accepted(self) -> None:
        schema = Schema(fields=(_field("x", prompt="X?"),))
        out = io.StringIO()
        result = collect_fields(
            schema, {}, input_fn=_fake_input([""]), out=out,
        )

        assert result == {"x": ""}

    def test_mixed_scenario(self) -> None:
        schema = Schema(fields=(
            _field("provided", prompt="Provided?"),
            _field("defaulted", prompt="Defaulted?", default="d"),
            _field("optional", prompt="Optional?", required=False),
            _field("missing", prompt="Missing?"),
        ))
        out = io.StringIO()
        result = collect_fields(
            schema,
            {"provided": "yes"},
            input_fn=_fake_input(["user_input"]),
            out=out,
        )

        assert result == {
            "provided": "yes",
            "defaulted": "d",
            "missing": "user_input",
        }
        assert "optional" not in result
        assert out.getvalue() == "Missing?: "

    def test_no_prompting_when_all_satisfied(self) -> None:
        schema = Schema(fields=(
            _field("a", default="d1"),
            _field("b"),
        ))
        calls: list[str] = []

        def spy(prompt: str) -> str:
            calls.append(prompt)
            return "unused"

        out = io.StringIO()
        result = collect_fields(
            schema, {"b": "val"}, input_fn=spy, out=out,
        )

        assert result == {"a": "d1", "b": "val"}
        assert calls == []
        assert out.getvalue() == ""

    def test_optional_without_default_skipped(self) -> None:
        schema = Schema(fields=(
            _field("opt", required=False),
        ))
        calls: list[str] = []

        def spy(prompt: str) -> str:
            calls.append(prompt)
            return "unused"

        out = io.StringIO()
        result = collect_fields(schema, {}, input_fn=spy, out=out)

        assert result == {}
        assert calls == []
        assert out.getvalue() == ""

    def test_override_beats_default(self) -> None:
        schema = Schema(fields=(
            _field("x", default="fallback"),
        ))
        out = io.StringIO()
        result = collect_fields(
            schema, {"x": "explicit"}, input_fn=_fake_input([]), out=out,
        )

        assert result == {"x": "explicit"}

    def test_all_resolution_sources(self) -> None:
        """Four fields, each resolved by a different path."""
        schema = Schema(fields=(
            _field("from_override", prompt="O?"),
            _field("from_default", prompt="D?", default="def"),
            _field("from_prompt", prompt="P?"),
            _field("skipped", prompt="S?", required=False),
        ))
        out = io.StringIO()
        result = collect_fields(
            schema,
            {"from_override": "ov"},
            input_fn=_fake_input(["prompted"]),
            out=out,
        )

        assert result == {
            "from_override": "ov",
            "from_default": "def",
            "from_prompt": "prompted",
        }
        assert "skipped" not in result
        # Only the prompted field writes to out
        assert out.getvalue() == "P?: "
