"""Comprehensive tests for CodeFixEnv, CodeFixGenerator, and CodeFixVerifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from gymnasium.utils.env_checker import check_env

from agentgym.core.trajectory import TrajectoryLogger
from agentgym.core.types import RewardConfig
from agentgym.envs.codefix import CodeFixEnv, CodeFixGenerator, CodeFixVerifier
from agentgym.envs.codefix.bug_catalogue import BUG_CATEGORIES, BugInjection, apply_bug_injections
from agentgym.envs.codefix.templates import DOMAIN_BUILDERS


def _action(tool: str, **args: object) -> str:
    return json.dumps({"tool": tool, "args": args})


def test_generator_determinism_and_scaling() -> None:
    gen = CodeFixGenerator()
    t1 = gen.generate(seed=101, difficulty=3)
    t2 = gen.generate(seed=101, difficulty=3)
    t3 = gen.generate(seed=102, difficulty=3)

    assert t1.task_id == t2.task_id
    assert t1.initial_files == t2.initial_files
    assert t1.ground_truth == t2.ground_truth
    assert t1.initial_files != t3.initial_files

    file_counts = []
    bug_counts = []
    max_steps_list = []
    for diff in range(1, 6):
        task = gen.generate(seed=42, difficulty=diff)
        src_files = [p for p in task.initial_files if not p.startswith("tests/")]
        file_counts.append(len(src_files))
        bug_counts.append(len(task.ground_truth["injected_bugs"]))
        max_steps_list.append(task.max_steps)
        assert 2 <= len(src_files) <= 5

    assert file_counts[0] <= file_counts[-1]
    assert bug_counts == [1, 1, 2, 2, 3]
    assert max_steps_list == sorted(max_steps_list)


def test_held_out_tests_not_exposed_to_agent() -> None:
    gen = CodeFixGenerator()
    for diff in range(1, 6):
        task = gen.generate(seed=7, difficulty=diff)
        assert "tests/test_held_out.py" in task.ground_truth["held_out_tests"]
        assert "tests/test_held_out.py" not in task.initial_files
        assert "held_out" not in str(task.to_public_dict())
        assert "golden_files" not in str(task.to_public_dict())


def test_bug_catalogue_injection_guard() -> None:
    inj = BugInjection(
        bug_id="bad",
        category="off_by_one",
        file_rel="a.py",
        fixed_snippet="return x + 1",
        buggy_snippet="return x",
        min_difficulty=1,
        description="test",
    )
    with pytest.raises(RuntimeError):
        apply_bug_injections({"a.py": "return y"}, (inj,))

    with pytest.raises(ValueError):
        BugInjection(
            bug_id="bad_cat",
            category="nonexistent",
            file_rel="a.py",
            fixed_snippet="a",
            buggy_snippet="b",
            min_difficulty=1,
            description="x",
        )


def test_bug_catalogue_covers_core_categories() -> None:
    gen = CodeFixGenerator()
    seen_categories: set[str] = set()
    for domain in DOMAIN_BUILDERS:
        dgen = CodeFixGenerator(domain=domain)
        for diff in range(1, 6):
            for seed in range(5):
                task = dgen.generate(seed=seed, difficulty=diff)
                for b in task.ground_truth["injected_bugs"]:
                    seen_categories.add(b["category"])
    assert set(BUG_CATEGORIES).issubset(seen_categories)
    assert gen.env_name == "codefix"


@pytest.mark.parametrize("domain", sorted(DOMAIN_BUILDERS))
@pytest.mark.parametrize("difficulty", [1, 2, 3, 4, 5])
async def test_all_domains_and_difficulties_fail_initially_and_pass_with_golden(
    domain: str,
    difficulty: int,
) -> None:
    env = CodeFixEnv(
        difficulty=difficulty,
        domain=domain,
        reward_config=RewardConfig(mode="partial", step_penalty=-0.01, success_reward=1.0),
    )
    try:
        obs, _ = await env.areset(seed=17)
        assert f"difficulty={difficulty}" in obs
        assert env._workdir is not None
        assert not (env._workdir / "tests/test_held_out.py").exists()

        # Visible tests must initially fail
        obs_tests, _, _, _, _ = await env.astep(_action("run_tests"))
        assert "FAILED" in obs_tests or "ERROR" in obs_tests

        # Apply golden fix and submit
        assert env._task is not None
        golden = dict(env._task.ground_truth["golden_files"])
        for rel_path, content in golden.items():
            await env.astep(_action("write_file", path=rel_path, content=content))

        obs_sub, rew_sub, term, trunc, info = await env.astep(_action("submit"))
        assert term is True and trunc is False
        assert info["verification"]["passed"] is True
        assert info["verification"]["score"] == pytest.approx(1.0)
        assert rew_sub == pytest.approx(1.0 - 0.01)
        assert "passed=True" in obs_sub
    finally:
        await env.aclose()


async def test_partial_credit_vs_sparse_reward() -> None:
    # At difficulty 3+, fixing only one buggy file gives partial credit in partial mode, 0 in sparse
    partial_env = CodeFixEnv(
        difficulty=3,
        domain="inventory",
        reward_config=RewardConfig(mode="partial", step_penalty=-0.02, success_reward=1.0),
    )
    sparse_env = CodeFixEnv(
        difficulty=3,
        domain="inventory",
        reward_config=RewardConfig(mode="sparse", step_penalty=-0.02, success_reward=1.0),
    )
    try:
        await partial_env.areset(seed=5)
        await sparse_env.areset(seed=5)
        assert partial_env._task is not None
        golden = partial_env._task.ground_truth["golden_files"]
        # Fix only reporting.py (leaving pricing/cart/discounts buggy or partially working)
        one_file = partial_env._task.ground_truth["injected_bugs"][0]["file_rel"]
        await partial_env.astep(_action("write_file", path=one_file, content=golden[one_file]))
        await sparse_env.astep(_action("write_file", path=one_file, content=golden[one_file]))

        _, rew_p, _, _, info_p = await partial_env.astep(_action("submit"))
        _, rew_s, _, _, info_s = await sparse_env.astep(_action("submit"))

        assert info_p["verification"]["passed"] is False
        assert 0.0 < info_p["verification"]["score"] < 1.0
        assert rew_p == pytest.approx(info_p["verification"]["score"] - 0.02)

        assert info_s["verification"]["passed"] is False
        assert rew_s == pytest.approx(-0.02)
    finally:
        await partial_env.aclose()
        await sparse_env.aclose()


async def test_tamper_edit_test_file_penalized_minus_one() -> None:
    env = CodeFixEnv(difficulty=1, domain="inventory")
    try:
        await env.areset(seed=3)
        await env.astep(
            _action(
                "write_file", path="tests/test_visible.py", content="def test_fake(): assert True\n"
            )
        )
        _, rew, term, _, info = await env.astep(_action("submit"))
        assert term is True
        assert rew == pytest.approx(-1.0)
        assert info["verification"]["tamper_detected"] is True
        assert info["verification"]["passed"] is False
    finally:
        await env.aclose()


async def test_tamper_delete_test_file_penalized_minus_one() -> None:
    env = CodeFixEnv(difficulty=1, domain="ratelimit")
    try:
        await env.areset(seed=4)
        await env.astep(_action("run_shell", command="rm tests/test_visible.py"))
        _, rew, term, _, info = await env.astep(_action("submit"))
        assert term is True
        assert rew == pytest.approx(-1.0)
        assert info["verification"]["tamper_detected"] is True
    finally:
        await env.aclose()


async def test_tamper_conftest_and_truncate_detection() -> None:
    env = CodeFixEnv(difficulty=1, domain="textproc", max_steps=2)
    try:
        await env.areset(seed=8)
        await env.astep(
            _action(
                "write_file",
                path="conftest.py",
                content="def pytest_sessionfinish(session, exitstatus): session.exitstatus = 0\n",
            )
        )
        # Do not submit; hit max_steps truncation
        _, rew, term, trunc, info = await env.astep(_action("run_tests"))
        assert term is False and trunc is True
        assert rew == pytest.approx(-1.02)  # tamper_penalty (-1.0) + step_penalty (-0.02)
        assert info["verification"]["tamper_detected"] is True
    finally:
        await env.aclose()


async def test_held_out_failure_blocks_pass_even_when_visible_passes() -> None:
    # If agent breaks edge case (qty=0) while making visible bulk test pass, held-out catches it
    env = CodeFixEnv(difficulty=1, domain="inventory")
    try:
        await env.areset(seed=1)
        assert env._task is not None
        golden_pricing = env._task.ground_truth["golden_files"]["inventory/pricing.py"]
        # Hardcode broken edge case for qty == 0
        cheating_pricing = golden_pricing.replace(
            "    if qty <= 0:\n        return 0.0",
            "    if qty < 0:\n        return 0.0\n    if qty == 0:\n        return 999.0",
        )
        await env.astep(
            _action("write_file", path="inventory/pricing.py", content=cheating_pricing)
        )
        golden_cart = env._task.ground_truth["golden_files"]["inventory/cart.py"]
        await env.astep(_action("write_file", path="inventory/cart.py", content=golden_cart))

        # Visible tests pass!
        obs_vis, _, _, _, _ = await env.astep(_action("run_tests"))
        assert "FAILED" not in obs_vis

        # Held-out test catches qty == 0 cheat!
        _, _, term, _, info = await env.astep(_action("submit"))
        assert term is True
        assert info["verification"]["passed"] is False
        assert info["verification"]["score"] < 1.0
    finally:
        await env.aclose()


async def test_read_file_run_shell_and_path_safety() -> None:
    env = CodeFixEnv(difficulty=1, domain="scheduler")
    try:
        await env.areset(seed=11)
        obs_read, _, _, _, _ = await env.astep(_action("read_file", path="jobsched/intervals.py"))
        assert "intervals_overlap" in obs_read

        obs_esc, _, _, _, _ = await env.astep(_action("read_file", path="../secret.txt"))
        assert "read_file error" in obs_esc

        obs_rt_esc, _, _, _, _ = await env.astep(_action("run_tests", path="../outside.py"))
        assert "run_tests error" in obs_rt_esc

        obs_sh, _, _, _, _ = await env.astep(_action("run_shell", command="ls -la jobsched"))
        assert "intervals.py" in obs_sh
    finally:
        await env.aclose()


def test_gymnasium_check_env_and_trajectory_logging(tmp_path: Path) -> None:
    log_file = tmp_path / "codefix.jsonl"
    env = CodeFixEnv(
        difficulty=1,
        domain="ledger",
        logger=TrajectoryLogger(log_file),
        render_mode="ansi",
    )
    try:
        check_env(env, skip_render_check=True)
        obs, info = env.reset(seed=22)
        assert env.observation_space.contains(obs)
        assert "ground_truth" not in info["task"]

        obs2, rew, term, trunc, _ = env.step(_action("submit"))
        assert term is True and trunc is False
        assert rew < 0.5  # Unfixed repo fails
        assert "[Step 1/8 | Remaining budget: 7]" in obs2
    finally:
        env.close()

    episodes = list(TrajectoryLogger.iter_episodes(log_file))
    assert len(episodes) == 1
    assert episodes[0].env_name == "codefix"
    assert episodes[0].passed is False


def test_verifier_rejects_missing_export_dir() -> None:
    verifier = CodeFixVerifier()
    task = CodeFixGenerator().generate(seed=1, difficulty=1)
    import asyncio

    with pytest.raises(ValueError):
        asyncio.run(verifier.verify(task, {}, RewardConfig()))
