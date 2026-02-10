"""Protocol definitions for structured thinking."""

from __future__ import annotations

from typing import Optional, Protocol

from .models import CollectedInput, Mode, ReasoningPhase, ReasoningResult, RunContext, Schema


class Collector(Protocol):
    """Gather field values (deterministic or LLM-assisted)."""

    def collect(self, schema: Schema, context: RunContext) -> CollectedInput: ...


class Reasoner(Protocol):
    """Process one reasoning phase."""

    def reason(self, collected: CollectedInput, phase: ReasoningPhase) -> ReasoningResult: ...


class OutputRenderer(Protocol):
    """Format a reasoning result for display."""

    def render(self, result: ReasoningResult) -> str: ...


class ModeRegistry(Protocol):
    """Lookup and list available modes."""

    def get(self, name: str) -> Optional[Mode]: ...

    def list_modes(self) -> tuple[Mode, ...]: ...


class LLMPort(Protocol):
    """External LLM dependency boundary."""

    def complete(self, prompt: str, model: str) -> str: ...
