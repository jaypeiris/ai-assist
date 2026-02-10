"""Centralized provider resolution."""
from __future__ import annotations

import os
from dataclasses import dataclass

from assist.core.errors import PhaseError


VALID_PROVIDERS = frozenset({"openai", "anthropic"})
DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-4-20250514",
}
API_KEY_VARS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


@dataclass(frozen=True)
class ResolvedProvider:
    """Fully resolved provider configuration."""

    name: str
    model: str


def resolve_provider(
    *,
    cli_model: str | None = None,
    env_provider: str | None = None,
) -> ResolvedProvider:
    """Resolve provider from environment, with optional CLI model override.

    Resolution order:
    - Provider: env_provider param (for testing) -> ASSIST_LLM_PROVIDER env var
    - Model: cli_model param -> provider default

    Raises PhaseError if provider is not set or not recognized.
    """
    provider = env_provider or os.environ.get("ASSIST_LLM_PROVIDER", "")
    provider = provider.lower().strip()

    if not provider:
        raise PhaseError(
            "ASSIST_LLM_PROVIDER is not set. "
            "Set it to 'openai' or 'anthropic' and provide the matching API key."
        )

    if provider not in VALID_PROVIDERS:
        raise PhaseError(
            f"Unknown provider: '{provider}'. Use 'openai' or 'anthropic'."
        )

    model = cli_model or DEFAULT_MODELS[provider]
    return ResolvedProvider(name=provider, model=model)


def check_api_key(provider: ResolvedProvider) -> None:
    """Check that the API key for the provider is set. Raise PhaseError if not."""
    key_var = API_KEY_VARS[provider.name]
    if not os.environ.get(key_var):
        raise PhaseError(
            f"{key_var} is not set. Required for provider '{provider.name}'."
        )
