"""Regression tests for bugs found during Phase B mutant validation."""

from __future__ import annotations

from agentgym.core.types import RewardConfig
from agentgym.envs.tooluse import ToolUseGenerator, ToolUseVerifier


async def test_tooluse_math_rejects_1e3_and_cent_errors() -> None:
    gen = ToolUseGenerator(family="math")
    verifier = ToolUseVerifier()
    rc = RewardConfig(mode="partial")

    t1 = gen.generate(seed=10, difficulty=1)
    res1 = await verifier.verify(
        t1, {"submitted_answer": float(t1.ground_truth["expected_answer"]) + 0.02}, rc
    )
    assert res1.passed is False

    t3 = gen.generate(seed=10, difficulty=3)
    res3 = await verifier.verify(
        t3, {"submitted_answer": float(t3.ground_truth["expected_answer"]) + 1e-3}, rc
    )
    assert res3.passed is False

    t4 = gen.generate(seed=10, difficulty=4)
    exp4 = dict(t4.ground_truth["expected_answer"])
    res4 = await verifier.verify(
        t4,
        {
            "submitted_answer": {
                "top_team": exp4["top_team"],
                "total_fee": float(exp4["total_fee"]) + 0.05,
            }
        },
        rc,
    )
    assert res4.passed is False


async def test_web_invalid_element_actions_fail_fast() -> None:
    import json
    import re
    import time

    from agentgym.envs.web import WebEnv

    env = WebEnv(difficulty=3, site_type="travel")
    try:
        obs, _ = await env.areset(seed=5)
        m_close = re.search(r'\[id=(\d+)\]\s+button "Close Popup"', obs)
        m_select = re.search(r'\[id=(\d+)\]\s+select\[name="origin"\]', obs)
        assert m_close is not None and m_select is not None
        close_id = int(m_close.group(1))
        origin_id = int(m_select.group(1))

        t0 = time.perf_counter()
        obs1, _, _, _, _ = await env.astep(
            json.dumps({"tool": "select", "args": {"id": close_id, "option": "x"}})
        )
        obs2, _, _, _, _ = await env.astep(
            json.dumps({"tool": "type", "args": {"id": close_id, "text": "x"}})
        )
        obs3, _, _, _, _ = await env.astep(json.dumps({"tool": "click", "args": {"id": origin_id}}))
        dt = time.perf_counter() - t0
        assert "select error" in obs1
        assert "type error" in obs2
        assert "blocked by active popup overlay" in obs3
        assert dt < 1.5, f"Invalid WebEnv actions stalled too long: {dt:.2f}s"
    finally:
        await env.aclose()
