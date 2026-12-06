import os

import httpx
import pytest

from agentgym.agents import OpenAICompatibleBackend, ReActHarness, ZeroShotReActAgent
from agentgym.agents.llm import CallableLLMBackend, LLMGeneration
from agentgym.envs.tooluse import ToolUseEnv


async def test_failed_provider_truncates_episode() -> None:
    def unavailable(messages: list[dict[str, str]]) -> LLMGeneration:
        raise httpx.ReadTimeout("timed out")

    env = ToolUseEnv(difficulty=1, family="sql")
    try:
        policy = ZeroShotReActAgent(CallableLLMBackend(unavailable))
        result = await ReActHarness().run_episode(env, policy, seed=42, difficulty=1)
        assert result.truncated and not result.passed
        assert result.steps == 0
        assert result.details == {"stage": "policy", "error": "ReadTimeout"}
    finally:
        await env.aclose()


@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="requires OPENAI_API_KEY")
async def test_live_completion() -> None:
    result = await OpenAICompatibleBackend().generate([{"role": "user", "content": "Say hello."}])
    assert result.text.strip()
