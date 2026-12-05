"""Tests for BaseAgentEnv Gymnasium compliance, async rollouts, and verifier isolation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import pytest
from gymnasium.utils.env_checker import check_env

from agentgym.core.env import BaseAgentEnv
from agentgym.core.generator import validate_difficulty
from agentgym.core.seeding import make_rng
from agentgym.core.trajectory import TrajectoryLogger
from agentgym.core.types import RewardConfig, Task, ToolCall, ToolSpec, VerificationResult
from agentgym.core.verifier import compute_reward


class _DummyGenerator:
    env_name = "dummy"

    def generate(self, seed: int, difficulty: int) -> Task:
        validate_difficulty(difficulty)
        rng = make_rng(seed, "dummy", difficulty)
        target = rng.randint(10, 99)
        return Task(
            task_id=f"dummy-{seed}-d{difficulty}",
            env_name=self.env_name,
            seed=seed,
            difficulty=difficulty,
            prompt=f"Compute target for seed={seed}",
            tools=(
                ToolSpec(name="peek", description="Peek hint", parameters_schema={}),
                ToolSpec(
                    name="submit",
                    description="Submit answer",
                    parameters_schema={"type": "object", "required": ["value"]},
                ),
            ),
            max_steps=4,
            ground_truth={"expected": target},
        )


class _DummyVerifier:
    async def verify(
        self,
        task: Task,
        env_state: Any,
        reward_config: RewardConfig,
    ) -> VerificationResult:
        if env_state.get("tampered"):
            return VerificationResult(
                passed=False,
                score=0.0,
                reward=compute_reward(
                    passed=False, score=0.0, reward_config=reward_config, tamper_detected=True
                ),
                tamper_detected=True,
                failure_reason="tampering detected",
            )
        expected = task.ground_truth["expected"]
        submitted = env_state.get("submitted_value")
        passed = submitted == expected
        score = 1.0 if passed else 0.0
        return VerificationResult(
            passed=passed,
            score=score,
            reward=compute_reward(passed=passed, score=score, reward_config=reward_config),
        )


class _DummyEnv(BaseAgentEnv):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(generator=_DummyGenerator(), verifier=_DummyVerifier(), **kwargs)
        self._state: dict[str, Any] = {}
        self.cleaned_up = False

    async def _setup_episode(self, task: Task) -> str:
        self._state = {"submitted_value": None, "tampered": False}
        self.cleaned_up = False
        return "Workspace ready."

    async def _execute_tool(self, call: ToolCall, task: Task) -> tuple[str, bool]:
        if call.tool == "peek":
            if call.args.get("tamper"):
                self._state["tampered"] = True
            return f"Hint: difficulty={task.difficulty}", False
        if call.tool == "submit":
            self._state["submitted_value"] = call.args.get("value")
            return "Submitted.", True
        raise AssertionError(f"Unexpected tool {call.tool}")

    async def _export_verification_state(self, task: Task) -> Any:
        return dict(self._state)

    async def _teardown_episode(self) -> None:
        self.cleaned_up = True


def test_gymnasium_check_env_and_sync_episode(tmp_path: Path) -> None:
    log_path = tmp_path / "traj.jsonl"
    env = _DummyEnv(
        difficulty=2,
        reward_config=RewardConfig(mode="sparse", step_penalty=-0.02, success_reward=1.0),
        logger=TrajectoryLogger(log_path),
        render_mode="ansi",
    )
    assert isinstance(env, gym.Env)
    # Gymnasium env_checker validates observation_space, action_space, reset/step signatures
    check_env(env, skip_render_check=True)

    obs, info = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    assert "ground_truth" not in info["task"]
    expected = env._task.ground_truth["expected"]  # test-only inspection

    obs1, r1, term1, trunc1, _ = env.step('{"tool": "peek", "args": {}}')
    assert not term1 and not trunc1
    assert r1 == pytest.approx(-0.02)
    assert "[Step 1/4 | Remaining budget: 3]" in obs1

    _obs2, r2, term2, trunc2, info2 = env.step(
        f'{{"tool": "submit", "args": {{"value": {expected}}}}}'
    )
    assert term2 and not trunc2
    assert r2 == pytest.approx(0.98)
    assert info2["verification"]["passed"] is True
    assert env.cleaned_up is True

    env.close()
    episodes = list(TrajectoryLogger.iter_episodes(log_path))
    assert len(episodes) == 1
    assert episodes[0].passed is True
    assert episodes[0].total_steps == 2


async def test_async_rollout_and_sync_bridge_inside_running_loop() -> None:
    env = _DummyEnv(difficulty=1, reward_config=RewardConfig(step_penalty=-0.05))
    obs, _ = await env.areset(seed=10)
    assert "[Step 0/4 | Remaining budget: 4]" in obs

    # Invalid action gives invalid_action_penalty without crashing
    obs_bad, r_bad, term, trunc, _ = await env.astep("not valid json")
    assert r_bad == pytest.approx(-0.05)
    assert not term and not trunc
    assert "Action parse error" in obs_bad

    # Tamper detection yields -1.0
    await env.astep('{"tool": "peek", "args": {"tamper": true}}')
    _, r_tamper, term_t, _, info_t = await env.astep('{"tool": "submit", "args": {"value": 0}}')
    assert term_t is True
    assert r_tamper == pytest.approx(-1.0)
    assert info_t["verification"]["tamper_detected"] is True
    await env.aclose()

    # Sync reset/step must also work safely even when called inside an active asyncio loop
    sync_env = _DummyEnv(difficulty=1)
    s_obs, _ = sync_env.reset(seed=10)
    assert "[Step 0/4" in s_obs
    for _ in range(4):
        _, _, _, s_trunc, _ = sync_env.step('{"tool": "peek", "args": {}}')
    assert s_trunc is True
    sync_env.close()
