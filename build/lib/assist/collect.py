"""Field collection: deterministic prompting and optional LLM-assisted mode."""
from __future__ import annotations

import sys
from typing import Callable, TextIO

from assist.core.errors import CollectionError, CoreError
from assist.core.models import Field, Schema
from assist.llm import call_llm


# ── Non-interactive validation ──────────────────────────────────────


def collect_fields_noninteractive(
    schema: Schema,
    provided: dict[str, str],
) -> dict[str, str]:
    """Collect field values without any user prompting.

    Uses overrides and defaults only. Raises CollectionError if any
    required field cannot be resolved without user input.
    """
    values: dict[str, str] = {}
    missing: list[str] = []

    for field in schema.fields:
        if field.name in provided:
            values[field.name] = provided[field.name]
        elif field.default is not None:
            values[field.name] = field.default
        elif field.required:
            missing.append(field.name)

    if missing:
        raise CollectionError(
            f"Non-interactive mode: missing required fields: {', '.join(missing)}. "
            f"Provide them with --set."
        )

    return values


# ── Deterministic collection ─────────────────────────────────────────


def collect_fields(
    schema: Schema,
    provided: dict[str, str],
    *,
    input_fn: Callable[[str], str] | None = None,
    out: TextIO = sys.stdout,
) -> dict[str, str]:
    """Collect values for all schema fields, prompting for missing required ones.

    Resolution order for each field (schema field order preserved):
    1. Value already in *provided* (CLI args / --set overrides) -> use as-is.
    2. Field has a default -> use default.
    3. Field is required -> prompt the user via *out* / *input_fn*.
    4. Otherwise (optional, no default, not provided) -> skip.

    Args:
        schema: The schema defining the fields to collect.
        provided: Pre-filled values from CLI args and --set overrides.
        input_fn: Callable(prompt) -> str for reading user input.
                  Defaults to builtin input().
        out: Output stream for prompts. Defaults to stdout.

    Returns:
        Dict mapping field names to their resolved string values.
    """
    if input_fn is None:
        input_fn = input

    values: dict[str, str] = {}

    for field in schema.fields:
        if field.name in provided:
            values[field.name] = provided[field.name]
        elif field.default is not None:
            values[field.name] = field.default
        elif field.required:
            out.write(f"{field.description}: ")
            out.flush()
            values[field.name] = input_fn("")
        # optional with no default and not provided: skip

    return values


# ── LLM-assisted collection ──────────────────────────────────────────


def _build_llm_prompt(fields: tuple[Field, ...]) -> str:
    """Build a prompt asking the LLM to provide values for the given fields."""
    lines = [
        "Provide values for the following fields.",
        "Respond with EXACTLY one line per field, using the format:",
        "field_name: value",
        "",
        "Do not add any other text, explanation, or formatting.",
        "",
        "Fields:",
    ]
    for f in fields:
        lines.append(f"- {f.name}: {f.description}")
    return "\n".join(lines)


def _parse_llm_response(
    response: str,
    fields: tuple[Field, ...],
) -> dict[str, str]:
    """Parse strict key: value lines from an LLM response.

    Only lines whose key matches a known field name are accepted.
    Unknown keys and unparsable lines are silently ignored.
    """
    valid_names = {f.name for f in fields}
    parsed: dict[str, str] = {}
    for line in response.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip().lstrip("- ")
        if key in valid_names:
            parsed[key] = value.strip()
    return parsed


def collect_fields_llm(
    schema: Schema,
    provided: dict[str, str],
    *,
    llm: Callable[[str, str | None], str] = call_llm,
    model: str | None = None,
    input_fn: Callable[[str], str] | None = None,
    out: TextIO = sys.stdout,
) -> dict[str, str]:
    """Collect field values with a single LLM call, falling back to prompting.

    Phase 1: Resolve overrides and defaults (identical to deterministic).
    Phase 2: Call LLM once for all remaining required fields.
    Phase 3: Deterministic fallback for any fields the LLM missed.

    Args:
        schema: The schema defining the fields to collect.
        provided: Pre-filled values from CLI args and --set overrides.
        llm: Callable(prompt, model) -> str. Defaults to call_llm.
        model: Optional model override passed to the LLM.
        input_fn: Callable(prompt) -> str for deterministic fallback.
                  Defaults to builtin input().
        out: Output stream for fallback prompts. Defaults to stdout.

    Returns:
        Dict mapping field names to their resolved string values.
    """
    if input_fn is None:
        input_fn = input

    values: dict[str, str] = {}

    # Phase 1: resolve overrides and defaults.
    needs_llm: list[Field] = []
    for field in schema.fields:
        if field.name in provided:
            values[field.name] = provided[field.name]
        elif field.default is not None:
            values[field.name] = field.default
        elif field.required:
            needs_llm.append(field)
        # optional without default: skip

    if not needs_llm:
        return values

    # Phase 2: single LLM call.
    llm_filled: dict[str, str] = {}
    try:
        prompt = _build_llm_prompt(tuple(needs_llm))
        response = llm(prompt, model)
        llm_filled = _parse_llm_response(response, tuple(needs_llm))
    except (CoreError, OSError, ValueError, RuntimeError):
        pass  # LLM failed; deterministic fallback for all.

    # Phase 3: merge LLM results; deterministic fallback for remainder.
    for field in needs_llm:
        if field.name in llm_filled:
            values[field.name] = llm_filled[field.name]
        else:
            out.write(f"{field.description}: ")
            out.flush()
            values[field.name] = input_fn("")

    return values
