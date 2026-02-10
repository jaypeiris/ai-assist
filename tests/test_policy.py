"""Tests for execution policy and tracking."""
from __future__ import annotations

import pytest

from assist.core.errors import PhaseError
from assist.policy import (
    DEFAULT_POLICY,
    ExecutionPolicy,
    ExecutionTracker,
    policy_for_mode,
)


class TestExecutionPolicy:
    def test_defaults(self) -> None:
        p = ExecutionPolicy()
        assert p.max_requests == 10
        assert p.max_tokens == 50_000

    def test_custom_limits(self) -> None:
        p = ExecutionPolicy(max_requests=3, max_tokens=1000)
        assert p.max_requests == 3
        assert p.max_tokens == 1000

    def test_frozen(self) -> None:
        p = ExecutionPolicy()
        with pytest.raises(AttributeError):
            p.max_requests = 99


class TestPolicyForMode:
    def test_known_mode(self) -> None:
        p = policy_for_mode("brainstorm")
        assert p.max_requests == 8

    def test_unknown_mode_returns_default(self) -> None:
        p = policy_for_mode("nonexistent")
        assert p is DEFAULT_POLICY


class TestExecutionTracker:
    def test_initial_state(self) -> None:
        tracker = ExecutionTracker(policy=ExecutionPolicy())
        assert tracker.request_count == 0
        assert tracker.token_estimate == 0

    def test_record_request_increments_count(self) -> None:
        tracker = ExecutionTracker(policy=ExecutionPolicy(max_requests=5))
        tracker.record_request()
        assert tracker.request_count == 1

    def test_record_request_estimates_tokens(self) -> None:
        tracker = ExecutionTracker(policy=ExecutionPolicy())
        tracker.record_request(prompt_chars=400, response_chars=400)
        assert tracker.token_estimate == 200  # (400+400)//4

    def test_request_limit_reached_raises(self) -> None:
        tracker = ExecutionTracker(policy=ExecutionPolicy(max_requests=2))
        tracker.record_request()
        tracker.record_request()

        with pytest.raises(PhaseError, match="Request limit reached: 2/2"):
            tracker.record_request()

    def test_check_request_raises_at_limit(self) -> None:
        tracker = ExecutionTracker(policy=ExecutionPolicy(max_requests=1))
        tracker.record_request()

        with pytest.raises(PhaseError, match="Request limit reached"):
            tracker.check_request()

    def test_check_request_passes_before_limit(self) -> None:
        tracker = ExecutionTracker(policy=ExecutionPolicy(max_requests=5))
        tracker.record_request()
        tracker.check_request()

    def test_token_limit_raises(self) -> None:
        tracker = ExecutionTracker(
            policy=ExecutionPolicy(max_requests=100, max_tokens=100),
        )

        with pytest.raises(PhaseError, match="Token limit exceeded"):
            tracker.record_request(prompt_chars=500, response_chars=500)

    def test_token_accumulation(self) -> None:
        tracker = ExecutionTracker(policy=ExecutionPolicy())
        tracker.record_request(prompt_chars=100, response_chars=100)
        tracker.record_request(prompt_chars=200, response_chars=200)

        assert tracker.token_estimate == 150  # 50 + 100

    def test_zero_chars_zero_tokens(self) -> None:
        tracker = ExecutionTracker(policy=ExecutionPolicy())
        tracker.record_request()

        assert tracker.token_estimate == 0
