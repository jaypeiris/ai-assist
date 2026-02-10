"""Tests for mode definitions, registry, and runtime pipeline enforcement."""
from __future__ import annotations

import os
from unittest import mock

import pytest

from assist.core.enums import CollectionStrategy, FieldKind, ReasoningPhase
from assist.core.errors import CollectionError, PhaseError
from assist.core.models import Field, Mode, ReasoningResult, Schema
from assist.modes import (
    ModeRunner,
    clear_registry,
    get_mode,
    list_modes,
    register_mode,
)


# ── Helpers ──────────────────────────────────────────────────────────


def _field(name: str, *, required: bool = True, default: str | None = None) -> Field:
    return Field(
        name=name, description=f"{name}?", kind=FieldKind.TEXT,
        required=required, default=default,
    )


def _schema(*fields: Field) -> Schema:
    return Schema(fields=fields)


def _mode(
    name: str = "test",
    schema: Schema | None = None,
    allowed: tuple[CollectionStrategy, ...] = (
        CollectionStrategy.DETERMINISTIC,
        CollectionStrategy.LLM_ASSISTED,
    ),
    max_turns: int = 5,
) -> Mode:
    if schema is None:
        schema = _schema(_field("problem"), _field("context", default="none"))
    return Mode(
        name=name,
        description=f"{name} mode.",
        schema=schema,
        default_strategy=CollectionStrategy.DETERMINISTIC,
        phase_sequence=(ReasoningPhase.COLLECT, ReasoningPhase.REASON, ReasoningPhase.RENDER),
        renderer_key="plain",
        allowed_strategies=allowed,
        max_reasoning_turns=max_turns,
    )


def _result(content: str = "synthesis") -> ReasoningResult:
    return ReasoningResult(phase=ReasoningPhase.REASON, content=content)


# ── Registry ────────────────────────────────────────────────────────


class TestModeRegistry:
    def setup_method(self) -> None:
        clear_registry()

    def teardown_method(self) -> None:
        clear_registry()

    def test_register_and_get(self) -> None:
        mode = _mode("brainstorm")
        register_mode(mode)

        assert get_mode("brainstorm") is mode

    def test_get_missing_returns_none(self) -> None:
        assert get_mode("nonexistent") is None

    def test_list_modes_empty(self) -> None:
        assert list_modes() == ()

    def test_list_modes_returns_all(self) -> None:
        register_mode(_mode("alpha"))
        register_mode(_mode("beta"))

        modes = list_modes()
        assert len(modes) == 2
        names = {m.name for m in modes}
        assert names == {"alpha", "beta"}

    def test_register_overwrites(self) -> None:
        register_mode(_mode("x"))
        new = _mode("x")
        register_mode(new)

        assert get_mode("x") is new

    def test_clear_registry(self) -> None:
        register_mode(_mode("a"))
        clear_registry()

        assert list_modes() == ()


# ── Strategy validation ─────────────────────────────────────────────


class TestStrategyValidation:
    def test_allowed_strategy_passes(self) -> None:
        runner = ModeRunner(_mode(allowed=(CollectionStrategy.DETERMINISTIC,)))
        runner.validate_strategy(CollectionStrategy.DETERMINISTIC)

    def test_disallowed_strategy_raises(self) -> None:
        runner = ModeRunner(_mode(allowed=(CollectionStrategy.DETERMINISTIC,)))

        with pytest.raises(PhaseError, match="LLM_ASSISTED not allowed"):
            runner.validate_strategy(CollectionStrategy.LLM_ASSISTED)

    def test_both_strategies_allowed(self) -> None:
        runner = ModeRunner(_mode(
            allowed=(CollectionStrategy.DETERMINISTIC, CollectionStrategy.LLM_ASSISTED),
        ))
        runner.validate_strategy(CollectionStrategy.DETERMINISTIC)
        runner.validate_strategy(CollectionStrategy.LLM_ASSISTED)

    def test_error_message_includes_mode_name(self) -> None:
        runner = ModeRunner(_mode(
            name="brainstorm",
            allowed=(CollectionStrategy.DETERMINISTIC,),
        ))

        with pytest.raises(PhaseError, match="brainstorm"):
            runner.validate_strategy(CollectionStrategy.LLM_ASSISTED)


# ── Collection invariants ───────────────────────────────────────────


class TestCollectionInvariants:
    def test_mark_collected_succeeds(self) -> None:
        runner = ModeRunner(_mode())
        runner.mark_collected({"problem": "test", "context": "none"})

        assert runner.collected == {"problem": "test", "context": "none"}

    def test_mark_collected_with_defaults_succeeds(self) -> None:
        """Fields with defaults don't need to be in values."""
        runner = ModeRunner(_mode())
        runner.mark_collected({"problem": "test"})

        assert runner.collected == {"problem": "test"}

    def test_mark_collected_missing_required_raises(self) -> None:
        schema = _schema(_field("a"), _field("b"))
        runner = ModeRunner(_mode(schema=schema))

        with pytest.raises(CollectionError, match="Missing required fields: a, b"):
            runner.mark_collected({})

    def test_mark_collected_partial_missing_raises(self) -> None:
        schema = _schema(_field("a"), _field("b"))
        runner = ModeRunner(_mode(schema=schema))

        with pytest.raises(CollectionError, match="b"):
            runner.mark_collected({"a": "val"})


# ── Reasoning invariants ────────────────────────────────────────────


class TestReasoningInvariants:
    def test_reason_before_collect_raises(self) -> None:
        runner = ModeRunner(_mode())

        with pytest.raises(PhaseError, match="Cannot reason before collection"):
            runner.mark_reasoned(_result())

    def test_reason_after_collect_succeeds(self) -> None:
        runner = ModeRunner(_mode())
        runner.mark_collected({"problem": "test"})
        runner.mark_reasoned(_result("done"))

        assert runner.result is not None
        assert runner.result.content == "done"

    def test_validate_can_reason_before_collect_raises(self) -> None:
        runner = ModeRunner(_mode())

        with pytest.raises(PhaseError, match="Cannot reason before collection"):
            runner.validate_can_reason()

    def test_validate_can_reason_after_collect_passes(self) -> None:
        runner = ModeRunner(_mode())
        runner.mark_collected({"problem": "test"})
        runner.validate_can_reason()


# ── Rendering invariants ────────────────────────────────────────────


class TestRenderingInvariants:
    def test_render_before_collect_raises(self) -> None:
        runner = ModeRunner(_mode())

        with pytest.raises(PhaseError, match="Cannot render before collection"):
            runner.validate_can_render()

    def test_render_before_reason_raises(self) -> None:
        runner = ModeRunner(_mode())
        runner.mark_collected({"problem": "test"})

        with pytest.raises(PhaseError, match="Cannot render before reasoning"):
            runner.validate_can_render()

    def test_render_after_full_pipeline_passes(self) -> None:
        runner = ModeRunner(_mode())
        runner.mark_collected({"problem": "test"})
        runner.mark_reasoned(_result())
        runner.validate_can_render()


# ── Provider invariants ─────────────────────────────────────────────


class TestProviderInvariants:
    def test_require_provider_raises_when_unset(self) -> None:
        runner = ModeRunner(_mode())
        env = {k: v for k, v in os.environ.items() if k != "ASSIST_LLM_PROVIDER"}

        with mock.patch.dict(os.environ, env, clear=True):
            with pytest.raises(PhaseError, match="ASSIST_LLM_PROVIDER is not set"):
                runner.require_provider()

    def test_require_provider_passes_when_set(self) -> None:
        runner = ModeRunner(_mode())

        with mock.patch.dict(os.environ, {"ASSIST_LLM_PROVIDER": "openai"}):
            runner.require_provider()


# ── Full pipeline ───────────────────────────────────────────────────


class TestFullPipeline:
    def test_happy_path(self) -> None:
        runner = ModeRunner(_mode())
        runner.validate_strategy(CollectionStrategy.DETERMINISTIC)
        runner.mark_collected({"problem": "scale API"})
        runner.validate_can_reason()
        runner.mark_reasoned(_result("Use caching."))
        runner.validate_can_render()

        assert runner.collected == {"problem": "scale API"}
        assert runner.result.content == "Use caching."

    def test_skip_to_render_raises(self) -> None:
        runner = ModeRunner(_mode())

        with pytest.raises(PhaseError):
            runner.validate_can_render()

    def test_skip_reasoning_raises(self) -> None:
        runner = ModeRunner(_mode())
        runner.mark_collected({"problem": "test"})

        with pytest.raises(PhaseError, match="reasoning"):
            runner.validate_can_render()


# ── Mode model extensions ───────────────────────────────────────────


class TestModeModel:
    def test_allowed_strategies_default(self) -> None:
        mode = Mode(
            name="t", description="t", schema=_schema(),
            default_strategy=CollectionStrategy.DETERMINISTIC,
            phase_sequence=(), renderer_key="plain",
        )
        assert mode.allowed_strategies == (CollectionStrategy.DETERMINISTIC,)

    def test_max_reasoning_turns_default(self) -> None:
        mode = Mode(
            name="t", description="t", schema=_schema(),
            default_strategy=CollectionStrategy.DETERMINISTIC,
            phase_sequence=(), renderer_key="plain",
        )
        assert mode.max_reasoning_turns == 5

    def test_custom_max_reasoning_turns(self) -> None:
        mode = _mode(max_turns=3)
        assert mode.max_reasoning_turns == 3
