"""Execution policy: bounded LLM usage per run."""
from __future__ import annotations

from dataclasses import dataclass, field

from assist.core.errors import PhaseError


@dataclass(frozen=True)
class ExecutionPolicy:
    """Immutable limits for a single run."""

    max_requests: int = 10
    max_tokens: int = 50_000


# Sensible defaults for known modes.
MODE_POLICIES: dict[str, ExecutionPolicy] = {
    "brainstorm": ExecutionPolicy(max_requests=8, max_tokens=40_000),
}

DEFAULT_POLICY = ExecutionPolicy()


def policy_for_mode(mode_name: str) -> ExecutionPolicy:
    """Return the execution policy for a mode, falling back to defaults."""
    return MODE_POLICIES.get(mode_name, DEFAULT_POLICY)


@dataclass
class ExecutionTracker:
    """Mutable tracker that enforces an ExecutionPolicy during a run."""

    policy: ExecutionPolicy
    _request_count: int = field(default=0, init=False, repr=False)
    _token_estimate: int = field(default=0, init=False, repr=False)

    @property
    def request_count(self) -> int:
        return self._request_count

    @property
    def token_estimate(self) -> int:
        return self._token_estimate

    def check_request(self) -> None:
        """Raise PhaseError if the next request would exceed the limit."""
        if self._request_count >= self.policy.max_requests:
            raise PhaseError(
                f"Request limit reached: {self._request_count}/{self.policy.max_requests}"
            )

    def record_request(self, prompt_chars: int = 0, response_chars: int = 0) -> None:
        """Record a completed request and check limits.

        Token estimate uses chars/4 heuristic.
        """
        self.check_request()
        self._request_count += 1
        self._token_estimate += (prompt_chars + response_chars) // 4
        if self._token_estimate > self.policy.max_tokens:
            raise PhaseError(
                f"Token limit exceeded: ~{self._token_estimate}/{self.policy.max_tokens}"
            )
