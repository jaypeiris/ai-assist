"""Shared fixtures for tests."""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml


@pytest.fixture()
def tmp_templates(tmp_path: Path) -> Path:
    """Create a temporary templates directory with sample YAML files."""
    tdir = tmp_path / "templates"
    tdir.mkdir()

    (tdir / "alpha.yaml").write_text(
        yaml.dump(
            {
                "name": "alpha",
                "description": "Alpha template.",
                "slots": ["problem", "context"],
                "defaults": {"context": "none"},
                "prompt": "Solve: {{problem}}. Context: {{context}}",
            }
        )
    )

    (tdir / "beta.yaml").write_text(
        yaml.dump(
            {
                "name": "beta",
                "description": "Beta template.",
                "slots": ["system", "depth"],
                "defaults": {"depth": "high"},
                "prompt": "Analyze {{system}} at depth {{depth}}.",
            }
        )
    )

    (tdir / "gamma.yaml").write_text(
        yaml.dump(
            {
                "name": "gamma",
                "description": "Gamma template (no priority slot).",
                "slots": ["topic", "style"],
                "defaults": {"style": "concise"},
                "prompt": "Write about {{topic}} in a {{style}} style.",
            }
        )
    )

    return tdir


@pytest.fixture()
def tmp_schemas(tmp_path: Path) -> Path:
    """Create a temporary schemas directory with a brainstorm schema."""
    sdir = tmp_path / "schemas"
    sdir.mkdir()

    (sdir / "brainstorm.yaml").write_text(
        yaml.dump(
            {
                "name": "brainstorm",
                "fields": [
                    {
                        "name": "problem",
                        "prompt": "What problem are you brainstorming about?",
                        "required": True,
                    },
                    {
                        "name": "audience",
                        "prompt": "Who is the target audience?",
                        "required": True,
                        "default": "general",
                    },
                    {
                        "name": "count",
                        "prompt": "How many ideas to generate?",
                        "required": True,
                        "default": "5",
                    },
                ],
            }
        )
    )

    return sdir
