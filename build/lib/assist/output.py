"""Deterministic output rendering for structured thinking results.

Renderers are pure functions: Schema + values + synthesis text -> str.
They never call LLMs. They are deterministic. They can be swapped per mode.
"""
from __future__ import annotations

import json
from typing import Protocol

from assist.core.models import Schema


# ── Renderer protocol ──────────────────────────────────────────────


class Renderer(Protocol):
    """Pure, deterministic output formatter."""

    def __call__(
        self, schema: Schema, values: dict[str, str], synthesis: str,
    ) -> str: ...


# ── Built-in renderers ─────────────────────────────────────────────


def render_plain(
    schema: Schema,
    values: dict[str, str],
    synthesis: str,
) -> str:
    """Render collected inputs and synthesis as plain text.

    Output format:
        == Inputs ==

        field_name: value
        ...

        == Synthesis ==

        <synthesis content>

    Field order follows the schema definition order.
    Only fields present in *values* are included.
    """
    parts: list[str] = []

    # -- Inputs section --
    parts.append("== Inputs ==")
    parts.append("")
    for field in schema.fields:
        if field.name in values:
            parts.append(f"  {field.name}: {values[field.name]}")
    parts.append("")

    # -- Synthesis section --
    parts.append("== Synthesis ==")
    parts.append("")
    parts.append(synthesis)

    return "\n".join(parts)


def render_json(
    schema: Schema,
    values: dict[str, str],
    synthesis: str,
) -> str:
    """Render as machine-readable JSON."""
    data = {
        "inputs": {
            f.name: values[f.name]
            for f in schema.fields
            if f.name in values
        },
        "synthesis": synthesis,
    }
    return json.dumps(data, indent=2)


# ── Renderer registry ──────────────────────────────────────────────


_RENDERERS: dict[str, Renderer] = {
    "plain": render_plain,
    "json": render_json,
}


def get_renderer(key: str) -> Renderer:
    """Look up a renderer by key. Raises KeyError if not found."""
    if key not in _RENDERERS:
        available = ", ".join(sorted(_RENDERERS.keys()))
        raise KeyError(f"Unknown renderer '{key}'. Available: {available}")
    return _RENDERERS[key]


def register_renderer(key: str, renderer: Renderer) -> None:
    """Register a custom renderer."""
    _RENDERERS[key] = renderer


def available_renderers() -> tuple[str, ...]:
    """Return keys of all registered renderers."""
    return tuple(sorted(_RENDERERS.keys()))
