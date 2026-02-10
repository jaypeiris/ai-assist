"""Tests for the decision interview loop."""
from __future__ import annotations

import io
from unittest import mock

from assist.interview import (
    INTERVIEW_INSTRUCTION,
    MAX_QUESTIONS,
    SYNTHESIS_INSTRUCTION,
    run_interview,
)


BASE = "You are a helpful assistant.\n\nProblem: test\n"


def _make_llm(responses: list[str]):
    """Return a fake LLM callable that yields responses in order."""
    it = iter(responses)

    def fake_llm(prompt: str, model: str | None = None) -> str:
        return next(it)

    return fake_llm


def _make_input(answers: list[str]):
    """Return a fake input function that yields answers in order."""
    it = iter(answers)

    def fake_input(prompt: str = "") -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError

    return fake_input


class TestInterviewLoop:
    def test_single_question_then_synthesis(self) -> None:
        llm = _make_llm([
            "What is the scale?",              # Q1
            "FINAL: Final synthesis output.",   # model has enough after 1 Q/A
        ])
        out = io.StringIO()
        result = run_interview(
            BASE, model=None, llm=llm,
            input_fn=_make_input(["about 1000 users"]),
            out=out,
        )
        assert result == "Final synthesis output."
        assert "Q1: What is the scale?" in out.getvalue()

    def test_model_returns_final_immediately(self) -> None:
        llm = _make_llm(["FINAL: Here is the complete answer."])
        out = io.StringIO()
        result = run_interview(
            BASE, model=None, llm=llm,
            input_fn=_make_input([]),
            out=out,
        )
        assert result == "Here is the complete answer."
        # No questions should have been printed.
        assert "Q1" not in out.getvalue()

    def test_empty_answer_stops_loop(self) -> None:
        llm = _make_llm([
            "First question?",
            "Second question?",
            "Synthesized.",  # synthesis after early stop
        ])
        out = io.StringIO()
        result = run_interview(
            BASE, model=None, llm=llm,
            input_fn=_make_input(["answer one", ""]),
            out=out,
        )
        assert result == "Synthesized."
        assert "Q1" in out.getvalue()
        assert "Q2" in out.getvalue()
        # Q3 should not appear — user stopped at Q2.
        assert "Q3" not in out.getvalue()

    def test_max_questions_reached(self) -> None:
        questions = [f"Question {i+1}?" for i in range(MAX_QUESTIONS)]
        llm = _make_llm(questions + ["Final after max."])
        answers = [f"answer {i+1}" for i in range(MAX_QUESTIONS)]
        out = io.StringIO()
        result = run_interview(
            BASE, model=None, llm=llm,
            input_fn=_make_input(answers),
            out=out,
        )
        assert result == "Final after max."
        assert f"Q{MAX_QUESTIONS}" in out.getvalue()

    def test_transcript_accumulates(self) -> None:
        """Verify the transcript sent to the LLM grows with each Q/A pair."""
        prompts_seen: list[str] = []

        def tracking_llm(prompt: str, model: str | None = None) -> str:
            prompts_seen.append(prompt)
            if len(prompts_seen) == 1:
                return "What is the goal?"
            if len(prompts_seen) == 2:
                return "What are the constraints?"
            if len(prompts_seen) == 3:
                return "Anything else?"  # Q3, user will EOFError here
            # synthesis call (4th)
            return "Done."

        out = io.StringIO()
        run_interview(
            BASE, model=None, llm=tracking_llm,
            input_fn=_make_input(["speed", "low budget"]),  # EOFError on Q3
            out=out,
        )

        # First call: base prompt + instruction, no transcript yet.
        assert "Q:" not in prompts_seen[0]
        # Second call: should contain Q1/A1.
        assert "Q: What is the goal?" in prompts_seen[1]
        assert "A: speed" in prompts_seen[1]
        # Third call: should contain Q1/A1 and Q2/A2.
        assert "Q: What are the constraints?" in prompts_seen[2]
        assert "A: low budget" in prompts_seen[2]
        # Synthesis call (4th): both Q/A pairs + synthesis instruction.
        assert "A: speed" in prompts_seen[3]
        assert "A: low budget" in prompts_seen[3]
        assert SYNTHESIS_INSTRUCTION.strip() in prompts_seen[3]

    def test_eof_treated_as_empty_answer(self) -> None:
        llm = _make_llm(["A question?", "Synthesis."])
        out = io.StringIO()
        result = run_interview(
            BASE, model=None, llm=llm,
            input_fn=_make_input([]),  # will raise EOFError
            out=out,
        )
        assert result == "Synthesis."

    def test_model_kwarg_forwarded(self) -> None:
        seen_model: list[str | None] = []

        def spy_llm(prompt: str, model: str | None = None) -> str:
            seen_model.append(model)
            return "FINAL: done"

        run_interview(
            BASE, model="gpt-4o-mini", llm=spy_llm,
            input_fn=_make_input([]),
            out=io.StringIO(),
        )
        assert seen_model[0] == "gpt-4o-mini"
