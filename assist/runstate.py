"""Run state capture and replay for reproducibility."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RunState:
    """Complete state of a single run, sufficient for replay."""

    mode: str
    values: dict[str, str]
    reasoning_transcript: list[dict[str, str]] = field(default_factory=list)
    provider: str | None = None
    model: str | None = None
    max_reasoning_turns: int = 5
    final_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, filepath: Path) -> None:
        """Write run state to a JSON file."""
        filepath.write_text(self.to_json())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunState:
        return cls(
            mode=data["mode"],
            values=data["values"],
            reasoning_transcript=data.get("reasoning_transcript", []),
            provider=data.get("provider"),
            model=data.get("model"),
            max_reasoning_turns=data.get("max_reasoning_turns", 5),
            final_output=data.get("final_output", ""),
        )

    @classmethod
    def load(cls, filepath: Path) -> RunState:
        """Load run state from a JSON file."""
        with open(filepath) as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid run state file: expected object, got {type(data).__name__}")
        return cls.from_dict(data)
