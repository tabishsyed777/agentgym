"""Tests for ReAct harness, LLM adapters, baselines, and evaluation runner."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agentgym.agents import (
    AnthropicBackend,
    CallableLLMBackend,
    HeuristicPolicy,
    LLMGeneration,
    OpenAICompatibleBackend,
    RandomPolicy,
    ReActHarness,
    ZeroShotReActAgent,
    estimate_token_cost,
    extract_react_action,
)
from agentgym.core.trajectory import TrajectoryLogger
from agentgym.envs.tooluse import ToolUseEnv
from agentgym.envs.web import WebEnv
from agentgym.eval import EvalRunner


def test_extract_react_action_formats() -> None:
    thought, act = extract_react_action(
        'Thought: check file\nAction: {"tool": "read_file", "args": {"path": "a.py"}}\nextra note'
    )
    assert thought == "check file"
    assert json.loads(act) == {"tool": "read_file", "args": {"path": "a.py"}}

    thought2, act2 = extract_react_action('```json\n{"tool": "submit", "args": {}}\n```')
    assert thought2 is None
    assert json.loads(act2) == {"tool": "submit", "args": {}}


async def test_openai_and_anthropic_backends_mocked() -> None:
    assert estimate_token_cost("gpt-4o-mini", 1000, 500) > 0.0
    assert estimate_token_cost("unknown-local", 1000, 500) == 0.0

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": 'Action: {"tool": "submit", "args": {}}'}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30},
    }
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.post.return_value = mock_resp

    with patch("httpx.AsyncClient", return_value=mock_client):
        oa = OpenAICompatibleBackend(model="gpt-4o-mini", api_key="test-key")
        gen = await oa.generate([{"role": "user", "content": "hi"}])
        assert gen.prompt_tokens == 120
        assert gen.completion_tokens == 30
        assert gen.cost_usd > 0.0

    mock_anth_resp = MagicMock()
    mock_anth_resp.raise_for_status = MagicMock()
    mock_anth_resp.json.return_value = {
        "content": [{"type": "text", "text": '{"tool": "submit", "args": {}}'}],
        "usage": {"input_tokens": 200, "output_tokens": 40},
    }
    mock_client.post.return_value = mock_anth_resp
    with patch("httpx.AsyncClient", return_value=mock_client):
        ant = AnthropicBackend(model="claude-3-5-haiku-20241022", api_key="test-key")
        gen2 = await ant.generate(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        )
        assert gen2.prompt_tokens == 200
        assert gen2.completion_tokens == 40
        assert gen2.cost_usd > 0.0


async def test_zeroshot_react_harness_with_mock_llm_on_tooluse() -> None:
    env = ToolUseEnv(difficulty=1, family="sql")
    try:
        # Scripted mock LLM that reads prompt's table/columns, runs SQL, then submits exact rows
        state = {"step": 0}

        def _llm_fn(messages: list[dict[str, str]]) -> LLMGeneration:
            state["step"] += 1
            last_user = messages[-1]["content"]
            if state["step"] == 1:
                assert env._task is not None
                ref_sql = env._task.ground_truth["reference_sql"]
                return LLMGeneration(
                    text=f'Thought: run query\nAction: {{"tool": "run_sql", "args": {{"query": {json.dumps(ref_sql)}}}}}',
                    prompt_tokens=100,
                    completion_tokens=25,
                    cost_usd=0.001,
                )
            json_part = last_user.rsplit("\n\n[Step", 1)[0]
            rows = json.loads(json_part)["rows"]
            return LLMGeneration(
                text=f'Thought: submit\nAction: {{"tool": "submit_answer", "args": {{"answer": {json.dumps(rows)}}}}}',
                prompt_tokens=150,
                completion_tokens=20,
                cost_usd=0.001,
            )

        agent = ZeroShotReActAgent(CallableLLMBackend(_llm_fn, model_name="mock-react"))
        harness = ReActHarness()
        metrics = await harness.run_episode(env, agent, seed=42, difficulty=1)
        assert metrics.passed is True
        assert metrics.steps == 2
        assert metrics.prompt_tokens == 250
        assert metrics.completion_tokens == 45
        assert metrics.cost_usd == pytest.approx(0.002)
    finally:
        await env.aclose()


@pytest.mark.parametrize("site_type", ["travel", "store", "portal"])
async def test_heuristic_solves_web_sites_with_perturbations(site_type: str) -> None:
    env = WebEnv(difficulty=3, site_type=site_type)  # type: ignore[arg-type]
    harness = ReActHarness()
    policy = HeuristicPolicy()
    try:
        metrics = await harness.run_episode(env, policy, seed=19, difficulty=3)
        assert metrics.passed is True, f"Heuristic failed {site_type} D3: {metrics.details}"
        assert metrics.tamper_detected is False
    finally:
        await env.aclose()


async def test_eval_runner_outputs_csv_markdown_and_trajectories(tmp_path: Path) -> None:
    runner = EvalRunner()
    policies = [RandomPolicy(seed=7), HeuristicPolicy()]
    episodes, summary = await runner.evaluate(
        env_names=["codefix", "tooluse", "web"],
        policies=policies,
        difficulties=[1, 2],
        seeds_per_difficulty=2,
        base_seed=42,
        output_dir=tmp_path,
        log_trajectories=True,
    )
    # 3 envs * 2 policies * 2 difficulties * 2 seeds = 24 episodes
    assert len(episodes) == 24
    assert len(summary) == 3 * 2 * 3  # per (env, policy): D1, D2, ALL

    ep_csv = tmp_path / "episodes.csv"
    sum_csv = tmp_path / "summary.csv"
    res_md = tmp_path / "results.md"
    traj_jsonl = tmp_path / "trajectories.jsonl"
    assert ep_csv.is_file()
    assert sum_csv.is_file()
    assert res_md.is_file()
    assert traj_jsonl.is_file()

    md_text = res_md.read_text(encoding="utf-8")
    assert "| Env | Policy | Diff |" in md_text
    assert "| web | heuristic | ALL |" in md_text

    logged = list(TrajectoryLogger.iter_episodes(traj_jsonl))
    assert len(logged) == 24
