"""Tests for JSONL TrajectoryLogger."""

from __future__ import annotations

from pathlib import Path

from agentgym.core.trajectory import EpisodeRecord, StepRecord, TrajectoryLogger
from agentgym.core.types import VerificationResult


def test_trajectory_logger_roundtrip(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "trajectories.jsonl"
    logger = TrajectoryLogger(log_path)

    ver = VerificationResult(passed=True, score=1.0, reward=1.0, details={"tests_passed": 3})
    ep = EpisodeRecord(
        episode_id="ep-1",
        env_name="codefix",
        task_id="task-1",
        seed=42,
        difficulty=2,
        total_reward=0.96,
        total_steps=2,
        passed=True,
        tamper_detected=False,
        termination_reason="submitted",
        verification=ver,
        steps=(
            StepRecord(
                episode_id="ep-1",
                step_idx=1,
                observation="obs1",
                action_raw='{"tool": "read_file", "args": {"path": "a.py"}}',
                parsed_tool="read_file",
                parsed_args={"path": "a.py"},
                reward=-0.02,
                terminated=False,
                truncated=False,
                latency_ms=1.5,
            ),
            StepRecord(
                episode_id="ep-1",
                step_idx=2,
                observation="obs2",
                action_raw='{"tool": "submit", "args": {}}',
                parsed_tool="submit",
                parsed_args={},
                reward=0.98,
                terminated=True,
                truncated=False,
                latency_ms=2.5,
            ),
        ),
    )

    logger.log_episode(ep)
    logger.log_episode(ep)

    loaded = list(TrajectoryLogger.iter_episodes(log_path))
    assert len(loaded) == 2
    assert loaded[0].episode_id == "ep-1"
    assert loaded[0].verification == ver
    assert len(loaded[0].steps) == 2
    assert loaded[0].steps[0].parsed_tool == "read_file"
