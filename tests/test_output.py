"""Tests for deterministic output rendering."""
from __future__ import annotations

import json

import pytest

from assist.core.enums import FieldKind
from assist.core.models import Field, Schema
from assist.output import (
    available_renderers,
    get_renderer,
    render_json,
    render_plain,
)


# ── Helpers ──────────────────────────────────────────────────────────


def _field(name: str) -> Field:
    return Field(name=name, description=f"{name}?", kind=FieldKind.TEXT)


SCHEMA = Schema(fields=(_field("problem"), _field("constraints")))
VALUES = {"problem": "scale the API", "constraints": "small team"}


# ── Tests ────────────────────────────────────────────────────────────


class TestRenderPlain:
    def test_full_render(self) -> None:
        out = render_plain(SCHEMA, VALUES, "Use microservices.")

        assert "== Inputs ==" in out
        assert "  problem: scale the API" in out
        assert "  constraints: small team" in out
        assert "== Synthesis ==" in out
        assert "Use microservices." in out

    def test_field_order_follows_schema(self) -> None:
        schema = Schema(fields=(_field("c"), _field("a"), _field("b")))
        values = {"a": "A", "b": "B", "c": "C"}

        out = render_plain(schema, values, "done")
        lines = out.splitlines()
        field_lines = [l for l in lines if l.startswith("  ")]

        assert field_lines[0] == "  c: C"
        assert field_lines[1] == "  a: A"
        assert field_lines[2] == "  b: B"

    def test_extra_values_ignored(self) -> None:
        schema = Schema(fields=(_field("x"),))
        values = {"x": "val", "extra": "should not appear"}

        out = render_plain(schema, values, "done")

        assert "x: val" in out
        assert "extra" not in out

    def test_partial_values(self) -> None:
        out = render_plain(SCHEMA, {"problem": "test"}, "done")

        assert "problem: test" in out
        assert "constraints" not in out

    def test_empty_values(self) -> None:
        out = render_plain(SCHEMA, {}, "content")

        assert "== Inputs ==" in out
        assert "== Synthesis ==" in out
        assert "content" in out
        # No field lines between headers
        lines = out.splitlines()
        field_lines = [l for l in lines if l.startswith("  ")]
        assert field_lines == []

    def test_multiline_content(self) -> None:
        content = "Line one.\nLine two.\nLine three."
        out = render_plain(SCHEMA, VALUES, content)

        assert "Line one." in out
        assert "Line two." in out
        assert "Line three." in out

    def test_empty_content(self) -> None:
        out = render_plain(SCHEMA, VALUES, "")

        assert "== Synthesis ==" in out
        assert out.endswith("\n")

    def test_deterministic(self) -> None:
        first = render_plain(SCHEMA, VALUES, "same output")
        second = render_plain(SCHEMA, VALUES, "same output")

        assert first == second

    def test_sections_separated_by_blank_line(self) -> None:
        out = render_plain(SCHEMA, VALUES, "done")
        lines = out.splitlines()

        # Find section headers
        inputs_idx = lines.index("== Inputs ==")
        synthesis_idx = lines.index("== Synthesis ==")

        # Blank line before synthesis section
        assert lines[synthesis_idx - 1] == ""
        # Blank line after inputs header
        assert lines[inputs_idx + 1] == ""

    def test_no_trailing_whitespace_on_field_lines(self) -> None:
        out = render_plain(SCHEMA, VALUES, "x")

        for line in out.splitlines():
            if line.startswith("  ") and ":" in line:
                assert line == line.rstrip()


# ── JSON renderer ──────────────────────────────────────────────────


class TestRenderJson:
    def test_valid_json(self) -> None:
        out = render_json(SCHEMA, VALUES, "synthesis text")
        data = json.loads(out)

        assert data["inputs"]["problem"] == "scale the API"
        assert data["inputs"]["constraints"] == "small team"
        assert data["synthesis"] == "synthesis text"

    def test_field_order_follows_schema(self) -> None:
        schema = Schema(fields=(_field("c"), _field("a"), _field("b")))
        values = {"a": "A", "b": "B", "c": "C"}

        out = render_json(schema, values, "done")
        data = json.loads(out)
        keys = list(data["inputs"].keys())

        assert keys == ["c", "a", "b"]

    def test_extra_values_ignored(self) -> None:
        schema = Schema(fields=(_field("x"),))
        values = {"x": "val", "extra": "nope"}

        out = render_json(schema, values, "done")
        data = json.loads(out)

        assert "extra" not in data["inputs"]

    def test_deterministic(self) -> None:
        first = render_json(SCHEMA, VALUES, "x")
        second = render_json(SCHEMA, VALUES, "x")

        assert first == second


# ── Renderer registry ──────────────────────────────────────────────


class TestRendererRegistry:
    def test_get_plain(self) -> None:
        r = get_renderer("plain")
        assert r is render_plain

    def test_get_json(self) -> None:
        r = get_renderer("json")
        assert r is render_json

    def test_unknown_raises(self) -> None:
        with pytest.raises(KeyError, match="Unknown renderer 'xml'"):
            get_renderer("xml")

    def test_available_renderers(self) -> None:
        renderers = available_renderers()
        assert "plain" in renderers
        assert "json" in renderers
