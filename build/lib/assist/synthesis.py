"""Deterministic synthesis: structured output from collected inputs alone.

Synthesis is the REQUIRED final phase in every run. It produces a
useful, structured artifact from collected field values.

Two modes:
  - deterministic: template-driven, no LLM, always works.
  - LLM-backed: produced by the reasoning module's final synthesis call.

This module handles the deterministic path only.
"""
from __future__ import annotations

from assist.core.models import Schema


def synthesize_deterministic(schema: Schema, values: dict[str, str]) -> str:
    """Produce a structured brainstorm artifact from collected inputs.

    Fully deterministic. No LLM calls. Uses field values to generate
    a useful starting point for structured thinking.

    Returns plain text suitable for direct rendering.
    """
    problem = values.get("problem", "Not specified")
    audience = values.get("audience", "general")
    count_str = values.get("count", "5")

    try:
        count = int(count_str)
    except ValueError:
        count = 5
    count = max(1, min(count, 10))

    lines: list[str] = []

    # Problem restatement.
    lines.append("Problem")
    lines.append(f"  {problem}")
    lines.append("")

    # Audience.
    lines.append("Target Audience")
    lines.append(f"  {audience}")
    lines.append("")

    # Brainstorm directions.
    directions = _brainstorm_directions(count)
    lines.append(f"Brainstorm Directions ({count})")
    lines.append("")
    for i, direction in enumerate(directions, 1):
        lines.append(f"  {i}. {direction}")
    lines.append("")

    # Next steps.
    lines.append("Suggested Next Steps")
    lines.append("")
    for step in _next_steps():
        lines.append(f"  - {step}")

    return "\n".join(lines)


def _brainstorm_directions(count: int) -> list[str]:
    """Return up to *count* structured thinking prompts."""
    all_directions = [
        "Decompose this into independent sub-problems",
        "Identify the primary constraint or bottleneck",
        "Find the simplest viable approach",
        "Research existing solutions and reusable patterns",
        "Define measurable success criteria",
        "Identify who is most affected and why",
        "Consider what happens if this is not solved",
        "Map dependencies and prerequisites",
        "Explore the highest-risk assumption to validate first",
        "Estimate the cost of inaction vs. action",
    ]
    return all_directions[:count]


def _next_steps() -> list[str]:
    """Return standard follow-up actions."""
    return [
        "Define success criteria for the chosen direction",
        "Identify key constraints and dependencies",
        "Break the top choice into actionable tasks",
        "Validate assumptions with stakeholders",
    ]
