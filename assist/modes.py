"""Mode definitions, registry, and runtime pipeline enforcement."""
from __future__ import annotations

import os

from assist.core.enums import CollectionStrategy
from assist.core.errors import CollectionError, PhaseError
from assist.core.models import Mode, ReasoningResult


# ── Mode registry ───────────────────────────────────────────────────


_REGISTRY: dict[str, Mode] = {}


def register_mode(mode: Mode) -> None:
    """Register a mode by name."""
    _REGISTRY[mode.name] = mode


def get_mode(name: str) -> Mode | None:
    """Look up a registered mode by name."""
    return _REGISTRY.get(name)


def list_modes() -> tuple[Mode, ...]:
    """Return all registered modes."""
    return tuple(_REGISTRY.values())


def clear_registry() -> None:
    """Remove all registered modes. For testing only."""
    _REGISTRY.clear()


# ── Runtime pipeline enforcement ────────────────────────────────────


class ModeRunner:
    """State machine enforcing pipeline invariants for a mode execution.

    Pipeline: COLLECT -> REASON -> RENDER

    Invariants enforced:
    - Collection strategy must be allowed by the mode.
    - No reasoning before collection is validated.
    - No LLM calls before provider is resolved.
    - No rendering before reasoning completes.
    """

    def __init__(self, mode: Mode) -> None:
        self._mode = mode
        self._collected: dict[str, str] | None = None
        self._result: ReasoningResult | None = None

    @property
    def mode(self) -> Mode:
        return self._mode

    @property
    def collected(self) -> dict[str, str] | None:
        return self._collected

    @property
    def result(self) -> ReasoningResult | None:
        return self._result

    def validate_strategy(self, strategy: CollectionStrategy) -> None:
        """Raise PhaseError if strategy is not allowed for this mode."""
        if strategy not in self._mode.allowed_strategies:
            allowed = ", ".join(s.name for s in self._mode.allowed_strategies)
            raise PhaseError(
                f"Strategy {strategy.name} not allowed for mode "
                f"'{self._mode.name}'. Allowed: {allowed}"
            )

    def mark_collected(self, values: dict[str, str]) -> None:
        """Mark collection as complete after validating required fields."""
        missing = [
            f.name
            for f in self._mode.schema.required_fields()
            if f.name not in values and f.default is None
        ]
        if missing:
            raise CollectionError(
                f"Missing required fields: {', '.join(missing)}"
            )
        self._collected = values

    def require_provider(self) -> None:
        """Check that an LLM provider is available. Raise PhaseError if not."""
        provider = os.environ.get("ASSIST_LLM_PROVIDER", "")
        if not provider:
            raise PhaseError(
                "ASSIST_LLM_PROVIDER is not set. "
                "Set it to 'openai' or 'anthropic' and provide the matching API key."
            )

    def validate_can_reason(self) -> None:
        """Check that prerequisites for reasoning are met."""
        if self._collected is None:
            raise PhaseError("Cannot reason before collection is complete")

    def mark_reasoned(self, result: ReasoningResult) -> None:
        """Mark reasoning as complete. Requires prior collection."""
        self.validate_can_reason()
        self._result = result

    def validate_can_render(self) -> None:
        """Check that prerequisites for rendering are met."""
        if self._collected is None:
            raise PhaseError("Cannot render before collection is complete")
        if self._result is None:
            raise PhaseError("Cannot render before reasoning is complete")
