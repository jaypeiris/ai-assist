"""Decision interview loop: ask clarifying questions via LLM, then synthesize."""
from __future__ import annotations

import sys
from typing import Callable, TextIO

from assist.llm import call_llm

MAX_QUESTIONS = 5

INTERVIEW_INSTRUCTION = (
    "\n\n---\n"
    "DECISION INTERVIEW MODE\n"
    "You are conducting a short decision interview.\n"
    "Ask exactly ONE clarifying question to narrow down ambiguity, "
    "surface a hidden constraint, or validate an assumption.\n"
    "Output ONLY the question — no preamble, no numbering, no explanation.\n"
    "If you already have enough information to produce a complete final answer, "
    "respond with exactly the prefix FINAL: followed by your full answer."
)

SYNTHESIS_INSTRUCTION = (
    "\n\n---\n"
    "The interview is complete. Now produce the final output using the "
    "template's structure above. Incorporate every answer from the interview. "
    "Be concise. Stop."
)


def run_interview(
    base_prompt: str,
    model: str | None = None,
    *,
    llm: Callable[[str, str | None], str] = call_llm,
    input_fn: Callable[[str], str] | None = None,
    out: TextIO = sys.stdout,
) -> str:
    """Run the decision interview loop and return the final synthesis.

    Args:
        base_prompt: The fully rendered template prompt.
        model: Optional model override passed to the LLM.
        llm: Callable(prompt, model) -> str. Defaults to call_llm.
        input_fn: Callable(prompt_text) -> str for reading user input.
                  Defaults to builtin input().
        out: Output stream for questions. Defaults to stdout.

    Returns:
        The final synthesized output from the LLM.
    """
    if input_fn is None:
        input_fn = input

    transcript = ""

    for i in range(MAX_QUESTIONS):
        prompt = base_prompt + INTERVIEW_INSTRUCTION + transcript
        response = llm(prompt, model)
        text = response.strip()

        # Stop condition (b): model produced a final answer directly.
        if text.upper().startswith("FINAL:"):
            return text[len("FINAL:"):].strip()

        # Print the question.
        out.write(f"\nQ{i + 1}: {text}\n")
        out.flush()

        # Read user answer.
        try:
            answer = input_fn("A: ")
        except EOFError:
            answer = ""

        # Stop condition (c): empty answer means "stop, give me the output".
        if not answer.strip():
            break

        transcript += f"\nQ: {text}\nA: {answer.strip()}"

    # Final synthesis pass.
    prompt = base_prompt + transcript + SYNTHESIS_INSTRUCTION
    return llm(prompt, model)
