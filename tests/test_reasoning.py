"""Tests for the bounded reasoning phase."""
from __future__ import annotations

import io

from assist.core.enums import FieldKind, ReasoningPhase
from assist.core.models import Field, Schema, ReasoningResult
from assist.reasoning import (
    MAX_TURNS,
    REASONING_INSTRUCTION,
    SYNTHESIS_INSTRUCTION,
    _build_context,
    run_reasoning,
)


# ── Helpers ──────────────────────────────────────────────────────────


def _field(name: str, prompt: str = "") -> Field:
    return Field(
        name=name,
        description=prompt or f"{name}?",
        kind=FieldKind.TEXT,
    )


SCHEMA = Schema(fields=(
    _field("problem", "What problem?"),
    _field("constraints", "Any constraints?"),
))

VALUES = {"problem": "scale the API", "constraints": "small team"}


def _make_llm(responses: list[str]):
    """Return a fake LLM that yields responses and records all prompts."""
    it = iter(responses)
    prompts: list[str] = []

    def fake(prompt: str, model: str | None = None) -> str:
        prompts.append(prompt)
        return next(it)

    fake.prompts = prompts  # type: ignore[attr-defined]
    return fake


def _make_input(answers: list[str]):
    """Return a fake input that yields answers; raises EOFError when exhausted."""
    it = iter(answers)

    def fake(prompt: str = "") -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError

    return fake


# ── TestBuildContext ──────────────────────────────────────────────────


class TestBuildContext:
    def test_includes_all_values(self) -> None:
        ctx = _build_context(SCHEMA, VALUES)

        assert "problem: scale the API" in ctx
        assert "constraints: small team" in ctx

    def test_preserves_schema_field_order(self) -> None:
        ctx = _build_context(SCHEMA, VALUES)
        lines = ctx.strip().splitlines()
        field_lines = [l for l in lines if ": " in l and not l.startswith("CONTEXT")]

        assert field_lines[0].startswith("problem:")
        assert field_lines[1].startswith("constraints:")

    def test_skips_absent_fields(self) -> None:
        ctx = _build_context(SCHEMA, {"problem": "test"})

        assert "problem: test" in ctx
        assert "constraints" not in ctx

    def test_starts_with_context_header(self) -> None:
        ctx = _build_context(SCHEMA, VALUES)

        assert ctx.startswith("CONTEXT")


# ── TestRunReasoning — stop conditions ───────────────────────────────


class TestStopOnFinal:
    def test_final_marker_returns_immediately(self) -> None:
        llm = _make_llm(["FINAL: The answer is 42."])
        out = io.StringIO()

        result = run_reasoning(
            SCHEMA, VALUES, llm=llm, input_fn=_make_input([]), out=out,
        )

        assert result.content == "The answer is 42."
        assert result.phase == ReasoningPhase.REASON
        # No questions displayed.
        assert "Q1" not in out.getvalue()
        # LLM called exactly once (no synthesis call).
        assert len(llm.prompts) == 1

    def test_final_marker_case_insensitive(self) -> None:
        llm = _make_llm(["final: lowercase works too"])
        result = run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input([]), out=io.StringIO(),
        )

        assert result.content == "lowercase works too"

    def test_final_after_questions(self) -> None:
        llm = _make_llm([
            "What is the scale?",
            "FINAL: Synthesized after one question.",
        ])
        out = io.StringIO()

        result = run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input(["10k users"]), out=out,
        )

        assert result.content == "Synthesized after one question."
        assert "Q1: What is the scale?" in out.getvalue()
        # Two LLM calls: question + final, no separate synthesis.
        assert len(llm.prompts) == 2


class TestStopOnEmptyInput:
    def test_empty_answer_triggers_synthesis(self) -> None:
        llm = _make_llm([
            "First question?",
            "Synthesis output.",  # synthesis call
        ])
        out = io.StringIO()

        result = run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input([""]), out=out,
        )

        assert result.content == "Synthesis output."
        assert "Q1: First question?" in out.getvalue()

    def test_whitespace_only_counts_as_empty(self) -> None:
        llm = _make_llm(["Question?", "Synthesis."])

        result = run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input(["   "]), out=io.StringIO(),
        )

        assert result.content == "Synthesis."

    def test_eof_treated_as_empty(self) -> None:
        llm = _make_llm(["Question?", "Synthesis."])

        result = run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input([]),  # EOFError on first read
            out=io.StringIO(),
        )

        assert result.content == "Synthesis."

    def test_answers_then_empty_stops(self) -> None:
        llm = _make_llm([
            "Q one?",
            "Q two?",
            "Synthesis after two.",
        ])
        out = io.StringIO()

        result = run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input(["answer1", ""]), out=out,
        )

        assert result.content == "Synthesis after two."
        assert "Q1" in out.getvalue()
        assert "Q2" in out.getvalue()
        assert "Q3" not in out.getvalue()


class TestStopOnMaxTurns:
    def test_max_turns_triggers_synthesis(self) -> None:
        questions = [f"Question {i + 1}?" for i in range(MAX_TURNS)]
        llm = _make_llm(questions + ["Final after max."])
        answers = [f"answer {i + 1}" for i in range(MAX_TURNS)]
        out = io.StringIO()

        result = run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input(answers), out=out,
        )

        assert result.content == "Final after max."
        assert f"Q{MAX_TURNS}" in out.getvalue()

    def test_custom_max_turns(self) -> None:
        llm = _make_llm(["Q1?", "Q2?", "Synth."])

        result = run_reasoning(
            SCHEMA, VALUES, llm=llm, max_turns=2,
            input_fn=_make_input(["a1", "a2"]), out=io.StringIO(),
        )

        assert result.content == "Synth."
        # 2 question calls + 1 synthesis = 3
        assert len(llm.prompts) == 3


# ── TestRunReasoning — synthesis ─────────────────────────────────────


class TestSynthesis:
    def test_synthesis_called_exactly_once(self) -> None:
        llm = _make_llm(["Q?", "Synthesis."])

        run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input([""]), out=io.StringIO(),
        )

        # 1 question call + 1 synthesis call = 2
        assert len(llm.prompts) == 2

    def test_synthesis_prompt_contains_context(self) -> None:
        llm = _make_llm(["Q?", "Synthesis."])

        run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input([""]), out=io.StringIO(),
        )

        synthesis_prompt = llm.prompts[-1]
        assert "problem: scale the API" in synthesis_prompt
        assert "constraints: small team" in synthesis_prompt

    def test_synthesis_prompt_contains_transcript(self) -> None:
        llm = _make_llm(["What is the budget?", "Another Q?", "Synthesis."])

        run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input(["$10k", ""]), out=io.StringIO(),
        )

        synthesis_prompt = llm.prompts[-1]
        assert "Q: What is the budget?" in synthesis_prompt
        assert "A: $10k" in synthesis_prompt
        assert SYNTHESIS_INSTRUCTION.strip() in synthesis_prompt

    def test_synthesis_prompt_has_no_transcript_on_immediate_stop(self) -> None:
        llm = _make_llm(["First Q?", "Synthesis."])

        run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input([""]), out=io.StringIO(),
        )

        synthesis_prompt = llm.prompts[-1]
        # No Q/A transcript since user stopped immediately.
        assert "Q:" not in synthesis_prompt
        assert "A:" not in synthesis_prompt


# ── TestRunReasoning — structured state ──────────────────────────────


class TestStructuredState:
    def test_context_sent_to_llm_every_turn(self) -> None:
        llm = _make_llm(["Q1?", "FINAL: Done."])

        run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input(["yes"]), out=io.StringIO(),
        )

        # Both calls should contain the structured context.
        for p in llm.prompts:
            assert "problem: scale the API" in p
            assert "constraints: small team" in p

    def test_reasoning_instruction_in_question_prompts(self) -> None:
        llm = _make_llm(["Q?", "Synthesis."])

        run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input([""]), out=io.StringIO(),
        )

        question_prompt = llm.prompts[0]
        assert REASONING_INSTRUCTION.strip() in question_prompt

    def test_transcript_accumulates(self) -> None:
        llm = _make_llm(["Q1?", "Q2?", "Q3?", "Synth."])

        run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input(["a1", "a2", ""]), out=io.StringIO(),
        )

        # First call: no transcript yet.
        assert "Q:" not in llm.prompts[0]
        # Second call: Q1/A1 present.
        assert "Q: Q1?" in llm.prompts[1]
        assert "A: a1" in llm.prompts[1]
        # Third call: Q1/A1 and Q2/A2 present.
        assert "A: a1" in llm.prompts[2]
        assert "A: a2" in llm.prompts[2]

    def test_result_type(self) -> None:
        llm = _make_llm(["FINAL: Done."])

        result = run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input([]), out=io.StringIO(),
        )

        assert isinstance(result, ReasoningResult)
        assert result.phase == ReasoningPhase.REASON


# ── TestRunReasoning — DI ────────────────────────────────────────────


class TestDependencyInjection:
    def test_model_forwarded(self) -> None:
        models_seen: list[str | None] = []

        def spy(prompt: str, model: str | None = None) -> str:
            models_seen.append(model)
            return "FINAL: done"

        run_reasoning(
            SCHEMA, VALUES, llm=spy, model="gpt-4o-mini",
            input_fn=_make_input([]), out=io.StringIO(),
        )

        assert models_seen[0] == "gpt-4o-mini"

    def test_output_stream_receives_questions(self) -> None:
        llm = _make_llm(["First?", "Second?", "Synth."])
        out = io.StringIO()

        run_reasoning(
            SCHEMA, VALUES, llm=llm,
            input_fn=_make_input(["a", ""]), out=out,
        )

        output = out.getvalue()
        assert "\nQ1: First?\n" in output
        assert "\nQ2: Second?\n" in output
