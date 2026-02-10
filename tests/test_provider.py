"""Tests for centralized provider resolution."""
from __future__ import annotations

import os
from unittest import mock

import pytest

from assist.core.errors import PhaseError
from assist.provider import ResolvedProvider, check_api_key, resolve_provider


class TestResolveProvider:
    def test_resolve_from_env(self) -> None:
        with mock.patch.dict(os.environ, {"ASSIST_LLM_PROVIDER": "openai"}):
            result = resolve_provider()

        assert result.name == "openai"
        assert result.model == "gpt-4o"

    def test_resolve_anthropic(self) -> None:
        with mock.patch.dict(os.environ, {"ASSIST_LLM_PROVIDER": "anthropic"}):
            result = resolve_provider()

        assert result.name == "anthropic"
        assert result.model == "claude-sonnet-4-20250514"

    def test_cli_model_overrides_default(self) -> None:
        with mock.patch.dict(os.environ, {"ASSIST_LLM_PROVIDER": "openai"}):
            result = resolve_provider(cli_model="gpt-4o-mini")

        assert result.model == "gpt-4o-mini"

    def test_env_provider_param_overrides_env_var(self) -> None:
        with mock.patch.dict(os.environ, {"ASSIST_LLM_PROVIDER": "openai"}):
            result = resolve_provider(env_provider="anthropic")

        assert result.name == "anthropic"

    def test_missing_provider_raises(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "ASSIST_LLM_PROVIDER"}
        with mock.patch.dict(os.environ, env, clear=True):
            with pytest.raises(PhaseError, match="ASSIST_LLM_PROVIDER is not set"):
                resolve_provider()

    def test_unknown_provider_raises(self) -> None:
        with pytest.raises(PhaseError, match="Unknown provider"):
            resolve_provider(env_provider="gemini")

    def test_case_insensitive(self) -> None:
        result = resolve_provider(env_provider="OpenAI")
        assert result.name == "openai"

    def test_whitespace_stripped(self) -> None:
        result = resolve_provider(env_provider="  anthropic  ")
        assert result.name == "anthropic"


class TestCheckApiKey:
    def test_key_present_passes(self) -> None:
        provider = ResolvedProvider(name="openai", model="gpt-4o")
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            check_api_key(provider)

    def test_key_missing_raises(self) -> None:
        provider = ResolvedProvider(name="openai", model="gpt-4o")
        env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
        with mock.patch.dict(os.environ, env, clear=True):
            with pytest.raises(PhaseError, match="OPENAI_API_KEY is not set"):
                check_api_key(provider)

    def test_anthropic_key_check(self) -> None:
        provider = ResolvedProvider(name="anthropic", model="claude-sonnet-4-20250514")
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        with mock.patch.dict(os.environ, env, clear=True):
            with pytest.raises(PhaseError, match="ANTHROPIC_API_KEY is not set"):
                check_api_key(provider)
