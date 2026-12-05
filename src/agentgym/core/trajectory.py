"""JSONL trajectory logger and reader for RL rollouts and audits."""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from agentgym.core.types import Task, VerificationResult


@dataclass(frozen=True, slots=True)
class StepRecord:
    """Single environment transition logged during an episode."""

    episode_id: str
    step_idx: int
    observation: str
    action_raw: str
    parsed_tool: str | None
    parsed_args: dict[str, Any] | None
    reward: float
    terminated: bool
    truncated: bool
    latency_ms: float
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    """Complete episode trajectory record persisted to JSONL."""

    episode_id: str
    env_name: str
    task_id: str
    seed: int
    difficulty: int
    total_reward: float
    total_steps: int
    passed: bool
    tamper_detected: bool
    termination_reason: Literal["submitted", "max_steps", "tamper", "error", "closed"]
    verification: VerificationResult | None
    steps: tuple[StepRecord, ...]
    timestamp_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    metadata: dict[str, Any] = field(default_factory=dict)


class TrajectoryLogger:
    """Thread-safe JSONL writer and reader for agent trajectories."""

    def __init__(self, output_path: Path | str) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @staticmethod
    def new_episode_id(task: Task) -> str:
        """Generate a deterministic episode identifier tied to a task."""
        return f"{task.env_name}-{task.task_id}"

    def log_episode(self, record: EpisodeRecord) -> None:
        """Append a finalized EpisodeRecord as a single JSONL line."""
        payload = asdict(record)
        line = json.dumps(payload, ensure_ascii=False)
        with self._lock, self.output_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    @staticmethod
    def iter_episodes(path: Path | str) -> Iterator[EpisodeRecord]:
        """Stream EpisodeRecord objects back from a JSONL trajectory file."""
        src = Path(path)
        if not src.exists():
            return
        with src.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                data = json.loads(line)
                ver_raw = data.get("verification")
                verification = (
                    VerificationResult(
                        passed=bool(ver_raw["passed"]),
                        score=float(ver_raw["score"]),
                        reward=float(ver_raw["reward"]),
                        tamper_detected=bool(ver_raw.get("tamper_detected", False)),
                        failure_reason=ver_raw.get("failure_reason"),
                        details=dict(ver_raw.get("details", {})),
                    )
                    if ver_raw is not None
                    else None
                )
                steps = tuple(
                    StepRecord(
                        episode_id=str(s["episode_id"]),
                        step_idx=int(s["step_idx"]),
                        observation=str(s["observation"]),
                        action_raw=str(s["action_raw"]),
                        parsed_tool=s.get("parsed_tool"),
                        parsed_args=s.get("parsed_args"),
                        reward=float(s["reward"]),
                        terminated=bool(s["terminated"]),
                        truncated=bool(s["truncated"]),
                        latency_ms=float(s["latency_ms"]),
                        info=dict(s.get("info", {})),
                    )
                    for s in data.get("steps", [])
                )
                yield EpisodeRecord(
                    episode_id=str(data["episode_id"]),
                    env_name=str(data["env_name"]),
                    task_id=str(data["task_id"]),
                    seed=int(data["seed"]),
                    difficulty=int(data["difficulty"]),
                    total_reward=float(data["total_reward"]),
                    total_steps=int(data["total_steps"]),
                    passed=bool(data["passed"]),
                    tamper_detected=bool(data.get("tamper_detected", False)),
                    termination_reason=data["termination_reason"],
                    verification=verification,
                    steps=steps,
                    timestamp_utc=str(data.get("timestamp_utc", "")),
                    run_id=str(data.get("run_id", "")),
                    metadata=dict(data.get("metadata", {})),
                )
