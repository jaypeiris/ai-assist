"""Tests for template loading."""
from __future__ import annotations

from pathlib import Path

import pytest

from assist.templates import load_all, load_template


def test_load_all_finds_templates(tmp_templates: Path) -> None:
    templates = load_all(tmp_templates)
    assert set(templates.keys()) == {"alpha", "beta", "gamma"}


def test_load_template_fields(tmp_templates: Path) -> None:
    tpl = load_template(tmp_templates / "alpha.yaml")
    assert tpl.name == "alpha"
    assert tpl.slots == ["problem", "context"]
    assert tpl.defaults == {"context": "none"}
    assert "{{problem}}" in tpl.prompt


def test_load_all_missing_dir() -> None:
    with pytest.raises(FileNotFoundError):
        load_all(Path("/nonexistent/path"))


def test_load_template_invalid_yaml(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("just a string")
    with pytest.raises(ValueError, match="expected a YAML mapping"):
        load_template(bad)


def test_load_template_missing_keys(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\n")
    with pytest.raises(ValueError, match="missing keys"):
        load_template(bad)
