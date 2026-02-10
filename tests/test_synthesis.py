"""Tests for deterministic synthesis."""
from __future__ import annotations

from assist.core.enums import FieldKind
from assist.core.models import Field, Schema
from assist.synthesis import synthesize_deterministic


# ── Helpers ──────────────────────────────────────────────────────────


def _field(name: str, *, default: str | None = None) -> Field:
    return Field(name=name, description=f"{name}?", kind=FieldKind.TEXT, default=default)


SCHEMA = Schema(fields=(
    _field("problem"),
    _field("audience", default="general"),
    _field("count", default="5"),
))

VALUES = {"problem": "scaling APIs", "audience": "engineers", "count": "5"}


# ── Structure tests ─────────────────────────────────────────────────


class TestSynthesisStructure:
    def test_contains_problem_restatement(self) -> None:
        out = synthesize_deterministic(SCHEMA, VALUES)

        assert "Problem" in out
        assert "scaling APIs" in out

    def test_contains_audience(self) -> None:
        out = synthesize_deterministic(SCHEMA, VALUES)

        assert "Target Audience" in out
        assert "engineers" in out

    def test_contains_directions(self) -> None:
        out = synthesize_deterministic(SCHEMA, VALUES)

        assert "Brainstorm Directions" in out
        assert "  1." in out

    def test_contains_next_steps(self) -> None:
        out = synthesize_deterministic(SCHEMA, VALUES)

        assert "Suggested Next Steps" in out

    def test_no_llm_references(self) -> None:
        """Deterministic synthesis must not mention LLM or provider."""
        out = synthesize_deterministic(SCHEMA, VALUES)

        assert "LLM" not in out
        assert "ASSIST_LLM_PROVIDER" not in out
        assert "placeholder" not in out.lower()


# ── Count behavior ──────────────────────────────────────────────────


class TestSynthesisCount:
    def test_default_count_5(self) -> None:
        out = synthesize_deterministic(SCHEMA, {**VALUES, "count": "5"})

        assert "  5." in out
        assert "  6." not in out

    def test_count_3(self) -> None:
        out = synthesize_deterministic(SCHEMA, {**VALUES, "count": "3"})

        assert "  3." in out
        assert "  4." not in out

    def test_count_1(self) -> None:
        out = synthesize_deterministic(SCHEMA, {**VALUES, "count": "1"})

        assert "  1." in out
        assert "  2." not in out

    def test_count_10(self) -> None:
        out = synthesize_deterministic(SCHEMA, {**VALUES, "count": "10"})

        assert "  10." in out
        assert "  11." not in out

    def test_invalid_count_defaults_to_5(self) -> None:
        out = synthesize_deterministic(SCHEMA, {**VALUES, "count": "abc"})

        assert "  5." in out
        assert "  6." not in out

    def test_count_clamped_to_10(self) -> None:
        out = synthesize_deterministic(SCHEMA, {**VALUES, "count": "99"})

        assert "  10." in out
        assert "  11." not in out


# ── Determinism ─────────────────────────────────────────────────────


class TestSynthesisDeterminism:
    def test_same_inputs_same_output(self) -> None:
        first = synthesize_deterministic(SCHEMA, VALUES)
        second = synthesize_deterministic(SCHEMA, VALUES)

        assert first == second

    def test_different_problem_different_output(self) -> None:
        out1 = synthesize_deterministic(SCHEMA, {**VALUES, "problem": "A"})
        out2 = synthesize_deterministic(SCHEMA, {**VALUES, "problem": "B"})

        assert out1 != out2

    def test_missing_problem_shows_not_specified(self) -> None:
        out = synthesize_deterministic(SCHEMA, {"audience": "general", "count": "5"})

        assert "Not specified" in out
