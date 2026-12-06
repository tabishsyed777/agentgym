"""ReAct-style tool-loop harness and zero-shot prompted LLM agent."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx

from agentgym.agents.base import AgentPolicy, EpisodeMetrics, PolicyResponse, PolicyTurn
from agentgym.agents.llm import LLMBackend, ModelResponseError
from agentgym.core.env import BaseAgentEnv
from agentgym.core.parser import parse_tool_call
from agentgym.core.types import ActionParseError

_ACTION_LINE_RE = re.compile(r"Action\s*:\s*(.+)", re.DOTALL | re.IGNORECASE)
_THOUGHT_RE = re.compile(r"Thought\s*:\s*(.*?)(?=\nAction\s*:|\Z)", re.DOTALL | re.IGNORECASE)


def build_react_system_prompt(task_info: dict[str, Any]) -> str:
    """Build a concise zero-shot ReAct system prompt from public task metadata."""
    env_name = task_info.get("env_name", "agentgym")
    tools = task_info.get("tools", [])
    tools_json = json.dumps(tools, indent=2)
    return (
        f"You are an autonomous ReAct agent solving a task in `{env_name}`.\n"
        "On each turn, reason briefly, then emit ONE JSON tool call.\n"
        "Format your response strictly as:\n"
        "Thought: <brief reasoning>\n"
        'Action: {"tool": "<tool_name>", "args": {<arguments>}}\n\n'
        f"Available tools:\n{tools_json}"
    )


def extract_react_action(raw_text: str) -> tuple[str | None, str]:
    """Extract `(thought, action_json_str)` from an LLM ReAct response."""
    thought_match = _THOUGHT_RE.search(raw_text)
    thought = thought_match.group(1).strip() if thought_match else None

    action_match = _ACTION_LINE_RE.search(raw_text)
    candidate = action_match.group(1).strip() if action_match else raw_text.strip()

    # Try strict tool parser; if surrounding prose trails after JSON object, extract balanced JSON
    try:
        call = parse_tool_call(candidate)
        return thought, json.dumps({"tool": call.tool, "args": call.args})
    except ActionParseError:
        pass

    start = candidate.find("{")
    if start != -1:
        depth = 0
        in_str = False
        escaped = False
        for idx in range(start, len(candidate)):
            ch = candidate[idx]
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_str:
                escaped = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = candidate[start : idx + 1]
                        return thought, snippet

    return thought, candidate


class ZeroShotReActAgent:
    """Zero-shot ReAct policy backed by any `LLMBackend`."""

    def __init__(
        self,
        backend: LLMBackend,
        *,
        name: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 768,
        max_history_turns: int = 10,
    ) -> None:
        self.backend = backend
        self.name = name or f"llm:{backend.model_name}"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_history_turns = max_history_turns
        self._system_prompt = ""

    def reset(self, task_info: dict[str, Any], initial_obs: str) -> None:
        _ = initial_obs
        self._system_prompt = build_react_system_prompt(task_info)

    async def act(self, observation: str, history: list[PolicyTurn]) -> PolicyResponse:
        messages: list[dict[str, str]] = [{"role": "system", "content": self._system_prompt}]
        recent = history[-self.max_history_turns :] if self.max_history_turns > 0 else []
        for turn in recent:
            messages.append({"role": "user", "content": turn.observation})
            messages.append({"role": "assistant", "content": f"Action: {turn.action_str}"})
        messages.append({"role": "user", "content": observation})

        gen = await self.backend.generate(
            messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        thought, action_str = extract_react_action(gen.text)
        return PolicyResponse(
            action_str=action_str,
            thought=thought,
            prompt_tokens=gen.prompt_tokens,
            completion_tokens=gen.completion_tokens,
            cost_usd=gen.cost_usd,
        )


class ReActHarness:
    """Runs any `AgentPolicy` in any `BaseAgentEnv` and records `EpisodeMetrics`."""

    def __init__(self, *, max_turns_safety: int = 50) -> None:
        self.max_turns_safety = max_turns_safety

    async def run_episode(
        self,
        env: BaseAgentEnv,
        policy: AgentPolicy,
        *,
        seed: int,
        difficulty: int,
    ) -> EpisodeMetrics:
        t0 = time.perf_counter()
        obs, reset_info = await env.areset(seed=seed, options={"difficulty": difficulty})
        task_info = dict(reset_info.get("task", {}))
        policy.reset(task_info, obs)

        history: list[PolicyTurn] = []
        total_reward = 0.0
        prompt_tokens = 0
        completion_tokens = 0
        cost_usd = 0.0
        terminated = False
        truncated = False
        last_info: dict[str, Any] = {}

        for step_idx in range(1, self.max_turns_safety + 1):
            try:
                resp = await policy.act(obs, history)
            except (httpx.HTTPError, ModelResponseError) as exc:
                truncated = True
                last_info = {"verification": {"error": type(exc).__name__, "stage": "policy"}}
                break
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens
            cost_usd += resp.cost_usd

            next_obs, reward, terminated, truncated, step_info = await env.astep(resp.action_str)
            total_reward += reward
            last_info = step_info
            history.append(
                PolicyTurn(
                    step_idx=step_idx,
                    observation=obs,
                    action_str=resp.action_str,
                    reward=reward,
                )
            )
            obs = next_obs
            if terminated or truncated:
                break

        ver = last_info.get("verification") or {}
        duration_s = time.perf_counter() - t0
        return EpisodeMetrics(
            env_name=str(task_info.get("env_name", "unknown")),
            policy_name=policy.name,
            seed=seed,
            difficulty=difficulty,
            passed=bool(ver.get("passed", False)),
            score=float(ver.get("score", 0.0)),
            total_reward=total_reward,
            steps=len(history),
            tamper_detected=bool(ver.get("tamper_detected", False)),
            terminated=terminated,
            truncated=truncated,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            duration_s=duration_s,
            details=dict(ver),
        )
