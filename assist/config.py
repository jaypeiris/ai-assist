"""Optional YAML config file and named profiles.

Resolution order: CLI flags > profile > config > defaults.

Config file locations (first found wins):
  1. ASSIST_CONFIG env var
  2. ./assist.yaml
  3. ~/.config/assist/config.yaml
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModeConfig:
    """Per-mode configuration."""

    model: str | None = None
    max_requests: int | None = None
    max_tokens: int | None = None


@dataclass(frozen=True)
class Config:
    """Resolved configuration from file + profile."""

    provider: str | None = None
    model: str | None = None
    max_requests: int | None = None
    max_tokens: int | None = None
    modes: dict[str, ModeConfig] = field(default_factory=dict)


EMPTY_CONFIG = Config()


def _find_config_file() -> Path | None:
    """Locate the config file using the search order."""
    # 1. ASSIST_CONFIG env var.
    env_path = os.environ.get("ASSIST_CONFIG")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        return None

    # 2. ./assist.yaml
    local = Path("assist.yaml")
    if local.is_file():
        return local

    # 3. ~/.config/assist/config.yaml
    home = Path.home() / ".config" / "assist" / "config.yaml"
    if home.is_file():
        return home

    return None


def _parse_mode_config(raw: dict[str, Any]) -> ModeConfig:
    """Parse a mode config block."""
    return ModeConfig(
        model=raw.get("model"),
        max_requests=raw.get("max_requests"),
        max_tokens=raw.get("max_tokens"),
    )


def load_config(filepath: Path | None = None) -> Config:
    """Load config from a YAML file.

    Args:
        filepath: Explicit path. If None, searches standard locations.

    Returns:
        Parsed Config. Returns EMPTY_CONFIG if no config file found.
    """
    if filepath is None:
        filepath = _find_config_file()
    if filepath is None or not filepath.is_file():
        return EMPTY_CONFIG

    with open(filepath) as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        return EMPTY_CONFIG

    modes: dict[str, ModeConfig] = {}
    raw_modes = raw.get("modes", {})
    if isinstance(raw_modes, dict):
        for name, mode_raw in raw_modes.items():
            if isinstance(mode_raw, dict):
                modes[name] = _parse_mode_config(mode_raw)

    return Config(
        provider=raw.get("provider"),
        model=raw.get("model"),
        max_requests=raw.get("max_requests"),
        max_tokens=raw.get("max_tokens"),
        modes=modes,
    )


def load_profile(config: Config, profile_name: str | None) -> Config:
    """Load a named profile from config and merge with base config.

    Profiles are defined under a top-level 'profiles' key in the config file.
    Profile values override base config values.

    Since profiles are stored in the same file, we re-parse the file to get
    profile data. For simplicity, profiles are a flat overlay on the base config.
    """
    if profile_name is None:
        return config
    # Profiles are stored as top-level in the config file.
    # Re-load raw data to get profile section.
    filepath = _find_config_file()
    if filepath is None:
        return config

    with open(filepath) as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        return config

    profiles = raw.get("profiles", {})
    if not isinstance(profiles, dict) or profile_name not in profiles:
        return config

    prof = profiles[profile_name]
    if not isinstance(prof, dict):
        return config

    # Profile values override config values.
    return Config(
        provider=prof.get("provider", config.provider),
        model=prof.get("model", config.model),
        max_requests=prof.get("max_requests", config.max_requests),
        max_tokens=prof.get("max_tokens", config.max_tokens),
        modes=config.modes,
    )


def resolve_model(
    *,
    cli_model: str | None = None,
    config: Config = EMPTY_CONFIG,
    mode_name: str | None = None,
) -> str | None:
    """Resolve model with priority: CLI > mode config > global config > None."""
    if cli_model is not None:
        return cli_model
    if mode_name and mode_name in config.modes:
        mode_model = config.modes[mode_name].model
        if mode_model is not None:
            return mode_model
    return config.model
