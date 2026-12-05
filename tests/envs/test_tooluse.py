"""Comprehensive tests for ToolUseEnv (SQL and Math/Data families)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from gymnasium.utils.env_checker import check_env

from agentgym.core.trajectory import TrajectoryLogger
from agentgym.core.types import RewardConfig
from agentgym.envs.tooluse import ToolUseEnv, ToolUseGenerator


def _action(tool: str, **args: object) -> str:
    return json.dumps({"tool": tool, "args": args})


def test_tooluse_generator_determinism_and_seed_randomization() -> None:
    sql_gen = ToolUseGenerator(family="sql")
    math_gen = ToolUseGenerator(family="math")

    for diff in range(1, 6):
        s1 = sql_gen.generate(seed=10, difficulty=diff)
        s2 = sql_gen.generate(seed=10, difficulty=diff)
        s3 = sql_gen.generate(seed=11, difficulty=diff)
        assert s1.task_id == s2.task_id
        assert s1.ground_truth == s2.ground_truth
        assert s1.ground_truth["expected_rows"] != s3.ground_truth["expected_rows"]
        assert len(s1.ground_truth["expected_rows"]) >= 1
        assert "reference_sql" not in str(s1.to_public_dict())

        m1 = math_gen.generate(seed=20, difficulty=diff)
        m2 = math_gen.generate(seed=20, difficulty=diff)
        m3 = math_gen.generate(seed=21, difficulty=diff)
        assert m1.task_id == m2.task_id
        assert m1.ground_truth == m2.ground_truth
        assert m1.ground_truth["expected_answer"] != m3.ground_truth["expected_answer"]
        assert "expected_answer" not in str(m1.to_public_dict())


@pytest.mark.parametrize("difficulty", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("seed", [1, 2, 7])
async def test_sql_end_to_end_across_difficulties_and_seeds(
    difficulty: int,
    seed: int,
) -> None:
    env = ToolUseEnv(
        difficulty=difficulty,
        family="sql",
        reward_config=RewardConfig(mode="partial", step_penalty=-0.01, success_reward=1.0),
    )
    try:
        obs, _ = await env.areset(seed=seed)
        assert "[Family: SQL" in obs
        assert env._task is not None
        ref_sql = env._task.ground_truth["reference_sql"]

        obs_sql, _, _, _, _ = await env.astep(_action("run_sql", query=ref_sql))
        assert "run_sql error" not in obs_sql

        # Extract rows from run_sql JSON payload (strip footer line)
        json_part = obs_sql.rsplit("\n\n[Step", 1)[0]
        parsed = json.loads(json_part)
        cols = parsed["columns"]
        rows = parsed["rows"]
        assert cols == env._task.ground_truth["expected_columns"]

        # Also test dict-row submission format on odd seeds
        submit_payload: object = (
            [dict(zip(cols, row, strict=True)) for row in rows] if seed % 2 == 1 else rows
        )
        _, rew, term, trunc, info = await env.astep(_action("submit_answer", answer=submit_payload))
        assert term is True and trunc is False
        assert info["verification"]["passed"] is True
        assert rew == pytest.approx(1.0 - 0.01)
    finally:
        await env.aclose()


async def test_sql_order_insensitivity_and_sensitivity() -> None:
    # D1/D2 are order-insensitive; D3/D4/D5 are order-sensitive
    env_unord = ToolUseEnv(difficulty=2, family="sql")
    try:
        await env_unord.areset(seed=3)
        assert env_unord._task is not None
        assert env_unord._task.ground_truth["order_sensitive"] is False
        rows = list(env_unord._task.ground_truth["expected_rows"])
        reversed_rows = list(reversed(rows))
        _, _, term, _, info = await env_unord.astep(_action("submit_answer", answer=reversed_rows))
        assert term is True
        assert info["verification"]["passed"] is True
    finally:
        await env_unord.aclose()

    env_ord = ToolUseEnv(difficulty=3, family="sql")
    try:
        await env_ord.areset(seed=3)
        assert env_ord._task is not None
        assert env_ord._task.ground_truth["order_sensitive"] is True
        rows = list(env_ord._task.ground_truth["expected_rows"])
        if len(rows) >= 2:
            swapped = [rows[1], rows[0], *rows[2:]]
            _, _, term, _, info = await env_ord.astep(_action("submit_answer", answer=swapped))
            assert term is True
            assert info["verification"]["passed"] is False
            assert 0.0 <= info["verification"]["score"] < 1.0
    finally:
        await env_ord.aclose()


async def test_sql_readonly_authorizer_and_python_file_protection() -> None:
    env = ToolUseEnv(difficulty=1, family="sql")
    try:
        await env.areset(seed=5)
        for bad_sql in [
            "DROP TABLE customers;",
            "DELETE FROM customers;",
            "INSERT INTO customers VALUES (999, 'x', 'North', 'vip');",
            "PRAGMA table_info(customers);",
            "ATTACH DATABASE ':memory:' AS extra;",
        ]:
            obs, _, _, _, _ = await env.astep(_action("run_sql", query=bad_sql))
            assert "run_sql error" in obs

        # Attempting to overwrite read-only data.db via run_python must fail
        obs_py, _, _, _, _ = await env.astep(
            _action("run_python", code="open('data.db', 'wb').write(b'corrupt')")
        )
        assert "PermissionError" in obs_py or "exit_code=1" in obs_py
    finally:
        await env.aclose()


@pytest.mark.parametrize("difficulty", [1, 2, 3, 4, 5])
async def test_math_end_to_end_and_python_execution(difficulty: int) -> None:
    env = ToolUseEnv(
        difficulty=difficulty,
        family="math",
        reward_config=RewardConfig(mode="partial", step_penalty=-0.01, success_reward=1.0),
    )
    try:
        obs, _ = await env.areset(seed=42)
        assert "[Family: Math/Data" in obs
        assert env._task is not None

        # Verify run_sql gracefully reports no SQL DB on math tasks
        obs_sql, _, _, _, _ = await env.astep(_action("run_sql", query="SELECT 1;"))
        assert "No SQLite database" in obs_sql

        # Verify run_python can inspect any read-only data file
        obs_py, _, _, _, _ = await env.astep(
            _action("run_python", code="import os; print(sorted(os.listdir('.')))")
        )
        assert "exit_code=0" in obs_py

        expected = env._task.ground_truth["expected_answer"]
        _, rew, term, _, info = await env.astep(_action("submit_answer", answer=expected))
        assert term is True
        assert info["verification"]["passed"] is True
        assert rew == pytest.approx(1.0 - 0.01)
    finally:
        await env.aclose()


async def test_math_partial_credit_and_bool_rejection() -> None:
    # D4 returns dict {"top_team": ..., "total_fee": ...} -> partial credit 0.5 if 1 key matches
    env_d4 = ToolUseEnv(difficulty=4, family="math", reward_config=RewardConfig(mode="partial"))
    try:
        await env_d4.areset(seed=9)
        assert env_d4._task is not None
        exp = dict(env_d4._task.ground_truth["expected_answer"])
        half_wrong = {"top_team": exp["top_team"], "total_fee": -999.0}
        _, _, term, _, info = await env_d4.astep(_action("submit_answer", answer=half_wrong))
        assert term is True
        assert info["verification"]["passed"] is False
        assert info["verification"]["score"] == pytest.approx(0.5)
    finally:
        await env_d4.aclose()

    # Bool must not match integer 1
    env_d5 = ToolUseEnv(difficulty=5, family="math")
    try:
        await env_d5.areset(seed=9)
        _, _, term, _, info = await env_d5.astep(_action("submit_answer", answer=True))
        assert term is True
        assert info["verification"]["passed"] is False
    finally:
        await env_d5.aclose()


def test_tooluse_gymnasium_check_env_and_logging(tmp_path: Path) -> None:
    log_file = tmp_path / "tooluse.jsonl"
    env = ToolUseEnv(
        difficulty=1,
        family="mixed",
        logger=TrajectoryLogger(log_file),
        render_mode="ansi",
    )
    try:
        check_env(env, skip_render_check=True)
        obs, info = env.reset(seed=100)
        assert env.observation_space.contains(obs)
        assert "ground_truth" not in info["task"]
        _, _, term, _, _ = env.step(_action("submit_answer", answer=[]))
        assert term is True
    finally:
        env.close()

    episodes = list(TrajectoryLogger.iter_episodes(log_file))
    assert len(episodes) == 1
    assert episodes[0].env_name == "tooluse"
