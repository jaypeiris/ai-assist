"""Tests for slot filling and rendering."""
from __future__ import annotations

import pytest

from assist.render import build_context, choose_idea_slot, render_prompt
from assist.templates import Template


def _make_template(
    slots: list[str],
    defaults: dict[str, str] | None = None,
    prompt: str = "",
) -> Template:
    return Template(
        name="test",
        description="test template",
        slots=slots,
        defaults=defaults or {},
        prompt=prompt or " ".join(f"{{{{{s}}}}}" for s in slots),
    )


# ── choose_idea_slot ─────────────────────────────────────────────────


class TestChooseIdeaSlot:
    def test_problem_takes_priority(self) -> None:
        assert choose_idea_slot(["context", "problem", "system"]) == "problem"

    def test_system_if_no_problem(self) -> None:
        assert choose_idea_slot(["context", "system"]) == "system"

    def test_workflow(self) -> None:
        assert choose_idea_slot(["workflow", "extra"]) == "workflow"

    def test_decision(self) -> None:
        assert choose_idea_slot(["extra", "decision"]) == "decision"

    def test_trigger(self) -> None:
        assert choose_idea_slot(["trigger", "extra"]) == "trigger"

    def test_step(self) -> None:
        assert choose_idea_slot(["extra", "step"]) == "step"

    def test_falls_back_to_first(self) -> None:
        assert choose_idea_slot(["foo", "bar"]) == "foo"


# ── build_context ────────────────────────────────────────────────────


class TestBuildContext:
    def test_idea_fills_priority_slot(self) -> None:
        tpl = _make_template(["problem", "context"], {"context": "default"})
        ctx = build_context(tpl, "my idea")
        assert ctx["problem"] == "my idea"
        assert ctx["context"] == "default"

    def test_override_replaces_default(self) -> None:
        tpl = _make_template(["problem", "context"], {"context": "default"})
        ctx = build_context(tpl, "my idea", {"context": "override"})
        assert ctx["context"] == "override"

    def test_override_unknown_slot_raises(self) -> None:
        tpl = _make_template(["problem"], {})
        with pytest.raises(ValueError, match="Unknown slot 'nope'"):
            build_context(tpl, "x", {"nope": "val"})

    def test_missing_slot_raises(self) -> None:
        tpl = _make_template(["problem", "other"], {})
        with pytest.raises(ValueError, match="Slots without values"):
            build_context(tpl, "x")

    def test_override_with_newline(self) -> None:
        tpl = _make_template(["problem", "notes"], {"notes": ""})
        ctx = build_context(tpl, "x", {"notes": "line1\nline2"})
        assert ctx["notes"] == "line1\nline2"


# ── render_prompt ────────────────────────────────────────────────────


class TestRenderPrompt:
    def test_basic_render(self) -> None:
        tpl = _make_template(["problem"], prompt="Solve: {{problem}}")
        result = render_prompt(tpl, {"problem": "world hunger"})
        assert result == "Solve: world hunger"

    def test_multiline_render(self) -> None:
        tpl = _make_template(
            ["problem", "context"],
            prompt="Problem: {{problem}}\nContext: {{context}}\n",
        )
        result = render_prompt(tpl, {"problem": "x", "context": "y"})
        assert "Problem: x" in result
        assert "Context: y" in result
