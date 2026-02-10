"""Tests for LLM-assisted field collection."""
from __future__ import annotations

import io

import pytest

from assist.collect import (
    _build_llm_prompt,
    _parse_llm_response,
    collect_fields_llm,
)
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


def _fake_llm(response: str):
    """Return an llm callable that returns *response* and records calls."""
    calls: list[tuple[str, str | None]] = []

    def _fn(prompt: str, model: str | None) -> str:
        calls.append((prompt, model))
        return response

    _fn.calls = calls  # type: ignore[attr-defined]
    return _fn


# ── TestBuildLLMPrompt ───────────────────────────────────────────────


class TestBuildLLMPrompt:
    def test_contains_all_field_names(self) -> None:
        fields = (_field("topic", "What topic?"), _field("depth", "How deep?"))
        prompt = _build_llm_prompt(fields)

        assert "topic" in prompt
        assert "depth" in prompt

    def test_contains_field_descriptions(self) -> None:
        fields = (_field("x", "Describe X"),)
        prompt = _build_llm_prompt(fields)

        assert "Describe X" in prompt

    def test_contains_format_instruction(self) -> None:
        prompt = _build_llm_prompt((_field("a"),))

        assert "field_name: value" in prompt


# ── TestParseLLMResponse ─────────────────────────────────────────────


class TestParseLLMResponse:
    def test_all_fields_returned(self) -> None:
        fields = (_field("topic"), _field("depth"))
        response = "topic: machine learning\ndepth: deep"
        parsed = _parse_llm_response(response, fields)

        assert parsed == {"topic": "machine learning", "depth": "deep"}

    def test_partial_fields(self) -> None:
        fields = (_field("a"), _field("b"), _field("c"))
        response = "a: alpha\nc: gamma"
        parsed = _parse_llm_response(response, fields)

        assert parsed == {"a": "alpha", "c": "gamma"}
        assert "b" not in parsed

    def test_ignores_preamble_and_trailing_text(self) -> None:
        fields = (_field("topic"),)
        response = "Sure! Here are the values:\ntopic: testing\nHope that helps!"
        parsed = _parse_llm_response(response, fields)

        assert parsed == {"topic": "testing"}

    def test_empty_response(self) -> None:
        fields = (_field("x"),)
        parsed = _parse_llm_response("", fields)

        assert parsed == {}

    def test_garbage_response(self) -> None:
        fields = (_field("x"),)
        parsed = _parse_llm_response("no parseable content here at all", fields)

        assert parsed == {}

    def test_colon_in_value_preserved(self) -> None:
        fields = (_field("url"),)
        response = "url: https://example.com:8080/path"
        parsed = _parse_llm_response(response, fields)

        assert parsed == {"url": "https://example.com:8080/path"}

    def test_ignores_unknown_fields(self) -> None:
        fields = (_field("real"),)
        response = "real: yes\nfake: no"
        parsed = _parse_llm_response(response, fields)

        assert parsed == {"real": "yes"}
        assert "fake" not in parsed

    def test_strips_whitespace(self) -> None:
        fields = (_field("x"),)
        response = "  x:   padded value   "
        parsed = _parse_llm_response(response, fields)

        assert parsed == {"x": "padded value"}

    def test_handles_dash_prefix(self) -> None:
        fields = (_field("topic"),)
        response = "- topic: echoed back with dash"
        parsed = _parse_llm_response(response, fields)

        assert parsed == {"topic": "echoed back with dash"}

    def test_blank_lines_skipped(self) -> None:
        fields = (_field("a"), _field("b"))
        response = "a: one\n\n\nb: two\n"
        parsed = _parse_llm_response(response, fields)

        assert parsed == {"a": "one", "b": "two"}


# ── TestCollectFieldsLLM ────────────────────────────────────────────


class TestCollectFieldsLLM:
    def test_llm_fills_all_no_prompting(self) -> None:
        schema = Schema(fields=(
            _field("topic", "Topic?"),
            _field("depth", "Depth?"),
        ))
        llm = _fake_llm("topic: AI safety\ndepth: thorough")
        calls: list[str] = []

        def spy(prompt: str) -> str:
            calls.append(prompt)
            return "unused"

        out = io.StringIO()
        result = collect_fields_llm(
            schema, {}, llm=llm, input_fn=spy, out=out,
        )

        assert result == {"topic": "AI safety", "depth": "thorough"}
        assert calls == []
        assert out.getvalue() == ""

    def test_llm_partial_fallback_to_deterministic(self) -> None:
        schema = Schema(fields=(
            _field("a", "A?"),
            _field("b", "B?"),
            _field("c", "C?"),
        ))
        llm = _fake_llm("a: alpha\nc: gamma")
        out = io.StringIO()

        result = collect_fields_llm(
            schema, {}, llm=llm, input_fn=_fake_input(["beta"]), out=out,
        )

        assert result == {"a": "alpha", "b": "beta", "c": "gamma"}
        # Only 'b' was prompted
        assert out.getvalue() == "B?: "

    def test_llm_error_full_fallback(self) -> None:
        schema = Schema(fields=(
            _field("x", "X?"),
            _field("y", "Y?"),
        ))

        def boom(prompt: str, model: str | None) -> str:
            raise RuntimeError("LLM unavailable")

        out = io.StringIO()
        result = collect_fields_llm(
            schema, {}, llm=boom, input_fn=_fake_input(["vx", "vy"]), out=out,
        )

        assert result == {"x": "vx", "y": "vy"}
        assert out.getvalue() == "X?: Y?: "

    def test_overrides_skip_llm(self) -> None:
        schema = Schema(fields=(
            _field("a", "A?"),
            _field("b", "B?"),
        ))
        llm = _fake_llm("b: from_llm")

        result = collect_fields_llm(
            schema, {"a": "override"}, llm=llm, input_fn=_fake_input([]),
        )

        assert result == {"a": "override", "b": "from_llm"}
        # LLM prompt should only contain field 'b'
        assert len(llm.calls) == 1
        assert "a" not in llm.calls[0][0].split("Fields:")[1]

    def test_defaults_skip_llm(self) -> None:
        schema = Schema(fields=(
            _field("with_default", "D?", default="fallback"),
            _field("no_default", "N?"),
        ))
        llm = _fake_llm("no_default: from_llm")

        result = collect_fields_llm(
            schema, {}, llm=llm, input_fn=_fake_input([]),
        )

        assert result == {"with_default": "fallback", "no_default": "from_llm"}
        # LLM prompt should only contain 'no_default'
        assert len(llm.calls) == 1
        assert "with_default" not in llm.calls[0][0].split("Fields:")[1]

    def test_no_missing_fields_skips_llm(self) -> None:
        schema = Schema(fields=(
            _field("a", default="d1"),
            _field("b"),
        ))
        llm = _fake_llm("should not be called")

        result = collect_fields_llm(
            schema, {"b": "val"}, llm=llm, input_fn=_fake_input([]),
        )

        assert result == {"a": "d1", "b": "val"}
        assert llm.calls == []

    def test_model_forwarded_to_llm(self) -> None:
        schema = Schema(fields=(_field("x"),))
        llm = _fake_llm("x: val")

        collect_fields_llm(
            schema, {}, llm=llm, model="gpt-4o",
            input_fn=_fake_input([]),
        )

        assert llm.calls[0][1] == "gpt-4o"

    def test_field_order_preserved(self) -> None:
        schema = Schema(fields=(
            _field("c", "C?"),
            _field("a", "A?"),
            _field("b", "B?"),
        ))
        # LLM returns in different order
        llm = _fake_llm("b: B\na: A\nc: C")

        result = collect_fields_llm(
            schema, {}, llm=llm, input_fn=_fake_input([]),
        )

        assert list(result.keys()) == ["c", "a", "b"]

    def test_llm_garbage_full_fallback(self) -> None:
        schema = Schema(fields=(
            _field("x", "X?"),
        ))
        llm = _fake_llm("I don't understand the question")
        out = io.StringIO()

        result = collect_fields_llm(
            schema, {}, llm=llm, input_fn=_fake_input(["manual"]), out=out,
        )

        assert result == {"x": "manual"}
        assert out.getvalue() == "X?: "

    def test_optional_fields_skipped(self) -> None:
        schema = Schema(fields=(
            _field("req", "Required?"),
            _field("opt", "Optional?", required=False),
        ))
        llm = _fake_llm("req: from_llm")

        result = collect_fields_llm(
            schema, {}, llm=llm, input_fn=_fake_input([]),
        )

        assert result == {"req": "from_llm"}
        assert "opt" not in result

    def test_mixed_all_sources(self) -> None:
        """Override + default + LLM + deterministic fallback in one call."""
        schema = Schema(fields=(
            _field("from_override", "O?"),
            _field("from_default", "D?", default="def"),
            _field("from_llm", "L?"),
            _field("from_prompt", "P?"),
            _field("skipped", "S?", required=False),
        ))
        llm = _fake_llm("from_llm: llm_val")
        out = io.StringIO()

        result = collect_fields_llm(
            schema,
            {"from_override": "ov"},
            llm=llm,
            input_fn=_fake_input(["prompted"]),
            out=out,
        )

        assert result == {
            "from_override": "ov",
            "from_default": "def",
            "from_llm": "llm_val",
            "from_prompt": "prompted",
        }
        assert "skipped" not in result
        assert out.getvalue() == "P?: "
