"""Core agent interfaces and rollout metrics for AgentGym."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class PolicyTurn:
    """Single observation/action history turn visible to an agent policy."""

    step_idx: int
    observation: str
    action_str: str
    reward: float


@dataclass(frozen=True, slots=True)
class PolicyResponse:
    """Action decision returned by an AgentPolicy."""

    action_str: str
    thought: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    """Aggregated outcome metrics for one completed episode rollout."""

    env_name: str
    policy_name: str
    seed: int
    difficulty: int
    passed: bool
    score: float
    total_reward: float
    steps: int
    tamper_detected: bool
    terminated: bool
    truncated: bool
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    duration_s: float
    details: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AgentPolicy(Protocol):
    """Protocol implemented by all baseline and LLM agent policies."""

    name: str

    def reset(self, task_info: dict[str, Any], initial_obs: str) -> None:
        """Initialize per-episode policy state from public task info (never ground truth)."""
        ...

    async def act(self, observation: str, history: list[PolicyTurn]) -> PolicyResponse:
        """Choose the next JSON tool-call action string given current observation."""
        ...
