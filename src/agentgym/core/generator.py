"""TaskGenerator protocol and shared validation helpers."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from agentgym.core.types import Task


@runtime_checkable
class TaskGenerator(Protocol):
    """Protocol for deterministic procedural task generators."""

    env_name: str

    def generate(self, seed: int, difficulty: int) -> Task:
        """Generate a deterministic Task for `(seed, difficulty in 1..5)`."""
        ...


def validate_difficulty(difficulty: int) -> int:
    """Validate that difficulty is an integer in `1..5`."""
    if isinstance(difficulty, bool) or not isinstance(difficulty, int):
        raise TypeError(f"difficulty must be an int, got {type(difficulty).__name__}")
    if not 1 <= difficulty <= 5:
        raise ValueError(f"difficulty must be between 1 and 5 inclusive, got {difficulty}")
    return difficulty
