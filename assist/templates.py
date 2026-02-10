"""Load and validate YAML prompt templates from disk."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


TEMPLATES_DIR = Path(os.environ.get("ASSIST_TEMPLATES_DIR", "templates"))

REQUIRED_KEYS = {"name", "description", "slots", "prompt"}


@dataclass(frozen=True)
class Template:
    name: str
    description: str
    slots: list[str]
    defaults: dict[str, str]
    prompt: str


def _validate_raw(data: dict, filepath: Path) -> None:
    missing = REQUIRED_KEYS - data.keys()
    if missing:
        raise ValueError(f"{filepath}: missing keys {missing}")
    if not isinstance(data["slots"], list) or not data["slots"]:
        raise ValueError(f"{filepath}: 'slots' must be a non-empty list")


def load_template(filepath: Path) -> Template:
    """Load a single template from a YAML file."""
    with open(filepath, "r") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{filepath}: expected a YAML mapping at top level")
    _validate_raw(data, filepath)
    return Template(
        name=data["name"],
        description=data["description"],
        slots=[str(s) for s in data["slots"]],
        defaults={str(k): str(v) for k, v in data.get("defaults", {}).items()},
        prompt=data["prompt"],
    )


def load_all(templates_dir: Path | None = None) -> dict[str, Template]:
    """Load all *.yaml templates from the templates directory."""
    d = templates_dir or TEMPLATES_DIR
    if not d.is_dir():
        raise FileNotFoundError(f"Templates directory not found: {d}")
    templates: dict[str, Template] = {}
    for filepath in sorted(d.glob("*.yaml")):
        tpl = load_template(filepath)
        templates[tpl.name] = tpl
    return templates
