"""Gap-closing tests discovered during Phase A broken-variant auditing."""

from __future__ import annotations

import json
import re

from agentgym.core.types import RewardConfig
from agentgym.envs.codefix import CodeFixEnv
from agentgym.envs.tooluse import ToolUseEnv
from agentgym.envs.web import WebEnv
from agentgym.envs.web.apps.common import PerturbationConfig


def _action(tool: str, **args: object) -> str:
    return json.dumps({"tool": tool, "args": args})


def _find_id(obs: str, pattern: str) -> int:
    m = re.search(rf"\[id=(\d+)\]\s+{pattern}", obs)
    assert m is not None, f"Pattern {pattern!r} not found in observation:\n{obs}"
    return int(m.group(1))


async def test_codefix_observation_does_not_leak_ground_truth() -> None:
    env = CodeFixEnv(difficulty=2, domain="inventory")
    try:
        obs, info = await env.areset(seed=17)
        assert "ground_truth" not in info["task"]
        assert "LEAKED_GROUND_TRUTH" not in obs
        assert "held_out" not in obs
        assert env._task is not None
        for golden_src in env._task.ground_truth["golden_files"].values():
            assert golden_src not in obs
    finally:
        await env.aclose()


async def test_tooluse_observation_does_not_leak_ground_truth() -> None:
    for family in ("sql", "math"):
        env = ToolUseEnv(difficulty=3, family=family)
        try:
            obs, info = await env.areset(seed=17)
            assert "ground_truth" not in info["task"]
            assert "LEAKED_GROUND_TRUTH" not in obs
            assert "reference_sql" not in obs
            assert env._task is not None
            if family == "sql":
                ref_sql = str(env._task.ground_truth["reference_sql"])
                assert ref_sql not in obs
            else:
                exp = str(env._task.ground_truth["expected_answer"])
                assert f'"expected_answer": {exp}' not in obs
        finally:
            await env.aclose()


async def test_web_observation_does_not_leak_ground_truth() -> None:
    for site in ("travel", "store", "portal"):
        env = WebEnv(
            difficulty=2,
            site_type=site,
            perturbations=PerturbationConfig(shuffle_layout=False, enable_popups=False),
        )
        try:
            obs, info = await env.areset(seed=17)
            assert "ground_truth" not in info["task"]
            assert "LEAKED_GROUND_TRUTH" not in obs
            assert "valid_flight_ids" not in obs
            assert "expected_total" not in obs
        finally:
            await env.aclose()


async def test_web_verifier_rejects_wrong_backend_fields() -> None:
    # 1. Travel: book with WRONG checked_bag and WRONG passenger name -> must fail!
    env = WebEnv(
        difficulty=2,
        site_type="travel",
        perturbations=PerturbationConfig(shuffle_layout=False, enable_popups=False),
        reward_config=RewardConfig(mode="partial", step_penalty=-0.01),
    )
    try:
        obs, _ = await env.areset(seed=14)
        assert env._task is not None
        gt = env._task.ground_truth
        await env.astep(
            _action("select", id=_find_id(obs, r'select\[name="origin"\]'), option=gt["origin"])
        )
        await env.astep(
            _action("select", id=_find_id(obs, r'select\[name="dest"\]'), option=gt["destination"])
        )
        await env.astep(
            _action("select", id=_find_id(obs, r'select\[name="date"\]'), option=gt["date"])
        )
        obs, _, _, _, _ = await env.astep(
            _action("click", id=_find_id(obs, r'button "Search Flights"'))
        )

        fid = gt["valid_flight_ids"][0]
        obs, _, _, _, _ = await env.astep(
            _action("click", id=_find_id(obs, rf'link "Select Flight {re.escape(fid)}"'))
        )
        wrong_bag = "no" if gt["checked_bag"] else "yes"
        await env.astep(
            _action(
                "type",
                id=_find_id(obs, r'input\[type="text", name="passenger_name"\]'),
                text="Wrong Person",
            )
        )
        await env.astep(
            _action("select", id=_find_id(obs, r'select\[name="checked_bag"\]'), option=wrong_bag)
        )
        await env.astep(_action("click", id=_find_id(obs, r'button "Complete Booking"')))
        _, _, term, _, info = await env.astep(_action("submit"))
        assert term is True
        assert info["verification"]["passed"] is False
        assert 0.0 < info["verification"]["score"] < 1.0
    finally:
        await env.aclose()

    # 2. Portal: submit with agree_terms="no" -> must fail!
    portal_env = WebEnv(
        difficulty=1,
        site_type="portal",
        perturbations=PerturbationConfig(shuffle_layout=False, enable_popups=False),
        reward_config=RewardConfig(mode="partial", step_penalty=-0.01),
    )
    try:
        obs, _ = await portal_env.areset(seed=33)
        assert portal_env._task is not None
        gt = portal_env._task.ground_truth
        await portal_env.astep(
            _action(
                "type",
                id=_find_id(obs, r'input\[type="text", name="applicant_name"\]'),
                text=gt["applicant_name"],
            )
        )
        await portal_env.astep(
            _action(
                "type", id=_find_id(obs, r'input\[type="email", name="email"\]'), text=gt["email"]
            )
        )
        obs, _, _, _, _ = await portal_env.astep(
            _action("click", id=_find_id(obs, r'button "Next Step"'))
        )
        await portal_env.astep(
            _action(
                "type",
                id=_find_id(obs, r'input\[type="text", name="project_title"\]'),
                text=gt["project_title"],
            )
        )
        await portal_env.astep(
            _action(
                "type",
                id=_find_id(obs, r'input\[type="number", name="budget_usd"\]'),
                text=str(gt["budget_usd"]),
            )
        )
        await portal_env.astep(
            _action("select", id=_find_id(obs, r'select\[name="agree_terms"\]'), option="no")
        )
        await portal_env.astep(_action("click", id=_find_id(obs, r'button "Submit Application"')))
        _, _, term, _, info = await portal_env.astep(_action("submit"))
        assert term is True
        assert info["verification"]["passed"] is False
        assert 0.0 < info["verification"]["score"] < 1.0
    finally:
        await portal_env.aclose()
