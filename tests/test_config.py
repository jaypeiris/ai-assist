"""Tests for config file loading and profile resolution."""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import pytest

from assist.config import (
    EMPTY_CONFIG,
    Config,
    ModeConfig,
    load_config,
    load_profile,
    resolve_model,
)


# ── Helpers ──────────────────────────────────────────────────────────


def _write_config(tmp_path: Path, content: str) -> Path:
    p = tmp_path / "assist.yaml"
    p.write_text(content)
    return p


# ── load_config ─────────────────────────────────────────────────────


class TestLoadConfig:
    def test_no_file_returns_empty(self) -> None:
        cfg = load_config(Path("/nonexistent/path.yaml"))
        assert cfg is EMPTY_CONFIG

    def test_load_minimal(self, tmp_path: Path) -> None:
        p = _write_config(tmp_path, "provider: openai\n")
        cfg = load_config(p)

        assert cfg.provider == "openai"
        assert cfg.model is None

    def test_load_full(self, tmp_path: Path) -> None:
        p = _write_config(tmp_path, """\
provider: anthropic
model: claude-sonnet-4-20250514
max_requests: 20
max_tokens: 100000
modes:
  brainstorm:
    model: gpt-4o-mini
    max_requests: 5
""")
        cfg = load_config(p)

        assert cfg.provider == "anthropic"
        assert cfg.model == "claude-sonnet-4-20250514"
        assert cfg.max_requests == 20
        assert cfg.max_tokens == 100000
        assert "brainstorm" in cfg.modes
        assert cfg.modes["brainstorm"].model == "gpt-4o-mini"
        assert cfg.modes["brainstorm"].max_requests == 5

    def test_empty_file_returns_empty(self, tmp_path: Path) -> None:
        p = _write_config(tmp_path, "")
        cfg = load_config(p)
        assert cfg is EMPTY_CONFIG

    def test_non_dict_returns_empty(self, tmp_path: Path) -> None:
        p = _write_config(tmp_path, "- a\n- b\n")
        cfg = load_config(p)
        assert cfg is EMPTY_CONFIG

    def test_env_var_config_path(self, tmp_path: Path) -> None:
        p = _write_config(tmp_path, "provider: openai\n")
        with mock.patch.dict(os.environ, {"ASSIST_CONFIG": str(p)}):
            cfg = load_config()
        assert cfg.provider == "openai"

    def test_missing_env_var_path(self) -> None:
        with mock.patch.dict(os.environ, {"ASSIST_CONFIG": "/no/such/file.yaml"}):
            cfg = load_config()
        assert cfg is EMPTY_CONFIG


# ── load_profile ────────────────────────────────────────────────────


class TestLoadProfile:
    def test_no_profile_returns_base(self) -> None:
        base = Config(provider="openai", model="gpt-4o")
        result = load_profile(base, None)
        assert result is base

    def test_profile_overrides(self, tmp_path: Path) -> None:
        p = _write_config(tmp_path, """\
provider: openai
model: gpt-4o
profiles:
  fast:
    model: gpt-4o-mini
    max_requests: 3
""")
        with mock.patch.dict(os.environ, {"ASSIST_CONFIG": str(p)}):
            base = load_config()
            result = load_profile(base, "fast")

        assert result.model == "gpt-4o-mini"
        assert result.max_requests == 3
        assert result.provider == "openai"  # inherited from base

    def test_unknown_profile_returns_base(self, tmp_path: Path) -> None:
        p = _write_config(tmp_path, "provider: openai\n")
        with mock.patch.dict(os.environ, {"ASSIST_CONFIG": str(p)}):
            base = load_config()
            result = load_profile(base, "nonexistent")

        assert result.provider == "openai"


# ── resolve_model ───────────────────────────────────────────────────


class TestResolveModel:
    def test_cli_wins(self) -> None:
        cfg = Config(model="config-model", modes={
            "brainstorm": ModeConfig(model="mode-model"),
        })
        assert resolve_model(cli_model="cli-model", config=cfg, mode_name="brainstorm") == "cli-model"

    def test_mode_config_over_global(self) -> None:
        cfg = Config(model="global", modes={
            "brainstorm": ModeConfig(model="mode-specific"),
        })
        assert resolve_model(config=cfg, mode_name="brainstorm") == "mode-specific"

    def test_global_config_fallback(self) -> None:
        cfg = Config(model="global")
        assert resolve_model(config=cfg, mode_name="brainstorm") == "global"

    def test_no_config_returns_none(self) -> None:
        assert resolve_model() is None

    def test_no_mode_name_uses_global(self) -> None:
        cfg = Config(model="global")
        assert resolve_model(config=cfg) == "global"
