"""Bounded reasoning phase over structured collected input.

Reasoning is an OPTIONAL enrichment phase. It is always LLM-backed.
It should never be called in deterministic mode.

The reasoning loop asks clarifying questions, then produces a synthesis
via the LLM. The synthesis text is the final output of this phase.
"""
from __future__ import annotations

import sys
from typing import Callable, TextIO

from assist.core.enums import ReasoningPhase
from assist.core.models import ReasoningResult, Schema
from assist.llm import call_llm


MAX_TURNS = 5

REASONING_INSTRUCTION = (
    "\n\n---\n"
    "REASONING PHASE\n"
    "You are refining a structured decision.\n"
    "Ask exactly ONE short, decision-oriented question to clarify ambiguity, "
    "surface a trade-off, or challenge an assumption.\n"
    "Output ONLY the question — no preamble, no numbering, no explanation.\n"
    "If you have enough information to produce a final synthesis, "
    "respond with exactly the prefix FINAL: followed by your complete output."
)

SYNTHESIS_INSTRUCTION = (
    "\n\n---\n"
    "The reasoning phase is complete. Produce a final synthesis that "
    "incorporates all collected inputs and every answer from the reasoning "
    "phase. Be concise and actionable. Stop."
)


def _build_context(schema: Schema, values: dict[str, str]) -> str:
    """Format collected values as a structured context block."""
    lines = ["CONTEXT", ""]
    for field in schema.fields:
        if field.name in values:
            lines.append(f"{field.name}: {values[field.name]}")
    return "\n".join(lines)


def run_reasoning(
    schema: Schema,
    values: dict[str, str],
    *,
    llm: Callable[[str, str | None], str] = call_llm,
    model: str | None = None,
    max_turns: int = MAX_TURNS,
    input_fn: Callable[[str], str] | None = None,
    out: TextIO = sys.stdout,
) -> ReasoningResult:
    """Run a bounded LLM reasoning loop over structured input.

    This function ALWAYS calls the LLM. It should only be invoked
    when an LLM provider is configured.

    The LLM receives the collected field values as structured context
    and asks one decision-oriented question per turn.

    Stop conditions:
    - *max_turns* reached -> forced synthesis.
    - User enters empty input -> forced synthesis.
    - LLM returns ``FINAL: <content>`` -> immediate return.

    Args:
        schema: The schema that defines the fields.
        values: Collected field values (field name -> value).
        llm: Callable(prompt, model) -> str. Defaults to call_llm.
        model: Optional model override passed to the LLM.
        max_turns: Maximum number of Q/A turns before forced synthesis.
        input_fn: Callable(prompt) -> str for reading user answers.
                  Defaults to builtin input().
        out: Output stream for questions. Defaults to stdout.

    Returns:
        A ReasoningResult with phase=REASON and the synthesis content.
    """
    if input_fn is None:
        input_fn = input

    context = _build_context(schema, values)
    transcript = ""

    for i in range(max_turns):
        prompt = context + REASONING_INSTRUCTION + transcript
        response = llm(prompt, model)
        text = response.strip()

        # Stop: model produced a final answer.
        if text.upper().startswith("FINAL:"):
            content = text[len("FINAL:"):].strip()
            return ReasoningResult(
                phase=ReasoningPhase.REASON,
                content=content,
            )

        # Display question.
        out.write(f"\nQ{i + 1}: {text}\n")
        out.flush()

        # Read user answer.
        try:
            answer = input_fn("A: ")
        except EOFError:
            answer = ""

        # Stop: empty answer means "done, synthesize".
        if not answer.strip():
            break

        transcript += f"\nQ: {text}\nA: {answer.strip()}"

    # Final synthesis — exactly once.
    prompt = context + transcript + SYNTHESIS_INSTRUCTION
    content = llm(prompt, model)
    return ReasoningResult(
        phase=ReasoningPhase.REASON,
        content=content,
    )
