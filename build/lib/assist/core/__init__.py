"""Structured thinking core — pure types, zero I/O."""

from .enums import CollectionStrategy, FieldKind, ReasoningPhase
from .errors import CollectionError, CoreError, PhaseError, SchemaError, ValidationError
from .models import CollectedInput, Field, FieldValue, Mode, ReasoningResult, RunContext, Schema
from .contracts import Collector, LLMPort, ModeRegistry, OutputRenderer, Reasoner

__all__ = [
    # Enums
    "CollectionStrategy",
    "FieldKind",
    "ReasoningPhase",
    # Errors
    "CollectionError",
    "CoreError",
    "PhaseError",
    "SchemaError",
    "ValidationError",
    # Models
    "CollectedInput",
    "Field",
    "FieldValue",
    "Mode",
    "ReasoningResult",
    "RunContext",
    "Schema",
    # Contracts
    "Collector",
    "LLMPort",
    "ModeRegistry",
    "OutputRenderer",
    "Reasoner",
]
