"""Verifier protocol and tamper-detection helpers.

Verifiers are the sole authority for rewards. They inspect isolated host-side
state or clean verification runs and never trust agent-reported outcomes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from agentgym.core.types import RewardConfig, Task, VerificationResult


@runtime_checkable
class Verifier(Protocol):
    """Host-side oracle that evaluates an episode's final state."""

    async def verify(
        self,
        task: Task,
        env_state: Any,
        reward_config: RewardConfig,
    ) -> VerificationResult:
        """Evaluate authoritative `env_state` against `task.ground_truth`."""
        ...


def sha256_text(content: str) -> str:
    """Compute canonical SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def snapshot_file_hashes(root: Path, rel_paths: list[str] | tuple[str, ...]) -> dict[str, str]:
    """Compute SHA-256 hashes for a set of relative file paths under `root`."""
    hashes: dict[str, str] = {}
    for rel in rel_paths:
        target = root / rel
        if target.is_file():
            hashes[rel] = hashlib.sha256(target.read_bytes()).hexdigest()
    return hashes


def compute_reward(
    *,
    passed: bool,
    score: float,
    reward_config: RewardConfig,
    tamper_detected: bool = False,
) -> float:
    """Compute terminal task reward from verification outcome and RewardConfig."""
    if tamper_detected:
        return reward_config.tamper_penalty
    if reward_config.mode == "sparse":
        return reward_config.success_reward if passed else 0.0
    return reward_config.success_reward * max(0.0, min(1.0, score))
