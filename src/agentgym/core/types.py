"""Core data types and contracts for AgentGym."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


class ActionParseError(ValueError):
    """Raised when an agent action cannot be parsed into a valid ToolCall."""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Schema describing a tool available to the agent."""

    name: str
    description: str
    parameters_schema: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable tool specification."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters_schema,
        }


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Parsed agent action invoking a single environment tool."""

    tool: str
    args: dict[str, Any]
    raw_text: str


@dataclass(frozen=True, slots=True)
class ExecResult:
    """Result from executing a command inside a Sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: float


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Reward shaping configuration (parameterized for ablations)."""

    mode: Literal["sparse", "partial"] = "partial"
    success_reward: float = 1.0
    step_penalty: float = -0.02
    invalid_action_penalty: float = -0.05
    tamper_penalty: float = -1.0
    timeout_penalty: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("sparse", "partial"):
            raise ValueError(f"Unsupported reward mode: {self.mode!r}")


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Authoritative verifier output; the sole source of task reward."""

    passed: bool
    score: float
    reward: float
    tamper_detected: bool = False
    failure_reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"VerificationResult.score must be in [0, 1], got {self.score}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize verification result to a JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "score": self.score,
            "reward": self.reward,
            "tamper_detected": self.tamper_detected,
            "failure_reason": self.failure_reason,
            "details": self.details,
        }


@dataclass(frozen=True, slots=True)
class Task:
    """Immutable specification for a single procedurally generated episode.

    Security invariant: `ground_truth` must never be copied into the agent's
    sandbox or serialized into agent-visible observations.
    """

    task_id: str
    env_name: str
    seed: int
    difficulty: int
    prompt: str
    tools: tuple[ToolSpec, ...]
    max_steps: int
    initial_files: dict[str, str] = field(default_factory=dict)
    public_metadata: dict[str, Any] = field(default_factory=dict)
    ground_truth: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not 1 <= self.difficulty <= 5:
            raise ValueError(f"Task difficulty must be in 1..5, got {self.difficulty}")
        if self.max_steps < 1:
            raise ValueError(f"Task max_steps must be >= 1, got {self.max_steps}")

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize only agent-visible task fields (never `ground_truth`)."""
        return {
            "task_id": self.task_id,
            "env_name": self.env_name,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "prompt": self.prompt,
            "tools": [t.to_dict() for t in self.tools],
            "max_steps": self.max_steps,
            "public_metadata": self.public_metadata,
        }
