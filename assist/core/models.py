"""Data models for structured thinking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .enums import CollectionStrategy, FieldKind, ReasoningPhase


@dataclass(frozen=True)
class Field:
    """Single input field definition."""

    name: str
    description: str
    kind: FieldKind
    required: bool = True
    default: Optional[str] = None
    choices: tuple[str, ...] = ()


@dataclass(frozen=True)
class Schema:
    """Ordered collection of fields."""

    fields: tuple[Field, ...]

    def field_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)

    def required_fields(self) -> tuple[Field, ...]:
        return tuple(f for f in self.fields if f.required)


@dataclass(frozen=True)
class Mode:
    """Named thinking workflow."""

    name: str
    description: str
    schema: Schema
    default_strategy: CollectionStrategy
    phase_sequence: tuple[ReasoningPhase, ...]
    renderer_key: str
    allowed_strategies: tuple[CollectionStrategy, ...] = (CollectionStrategy.DETERMINISTIC,)
    max_reasoning_turns: int = 5


@dataclass
class FieldValue:
    """A collected value for a single field."""

    field: Field
    raw: str
    strategy: CollectionStrategy


@dataclass
class CollectedInput:
    """All values gathered for a mode."""

    mode: Mode
    values: dict[str, FieldValue] = field(default_factory=dict)


@dataclass
class ReasoningResult:
    """Output of one reasoning phase."""

    phase: ReasoningPhase
    content: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RunContext:
    """Execution parameters for a thinking run."""

    mode: Mode
    strategy_override: Optional[CollectionStrategy] = None
    max_turns: int = 10
    seed: Optional[int] = None
