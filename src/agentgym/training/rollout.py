"""Rollout batch preparation and verifiable reward function for CodeFix GRPO."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any

from agentgym.core.parser import parse_tool_call
from agentgym.core.types import ActionParseError, RewardConfig
from agentgym.envs.codefix import CodeFixEnv
from agentgym.training.config import EnvSettings
from agentgym.training.curriculum import DifficultyCurriculum

_JSON_BLOCK_RE = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)


@dataclass(frozen=True, slots=True)
class RolloutPromptItem:
    """Single CodeFix prompt item fed into GRPOTrainer."""

    prompt: str
    seed: int
    difficulty: int
    task_id: str


def extract_action_sequence(completion: str) -> list[str]:
    """Extract one or more JSON tool-call objects from a model completion."""
    text = completion.strip()
    if not text:
        return []

    # Try full string first
    try:
        call = parse_tool_call(text)
        return [json.dumps({"tool": call.tool, "args": call.args})]
    except ActionParseError:
        pass

    actions: list[str] = []
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text):
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict) and ("tool" in obj or "name" in obj):
                actions.append(json.dumps(obj))
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1

    return actions


async def build_codefix_prompt_item(
    *,
    seed: int,
    difficulty: int,
    env_settings: EnvSettings,
) -> RolloutPromptItem:
    """Reset CodeFixEnv, inspect source files & failing tests, and format an RL prompt."""
    env = CodeFixEnv(
        difficulty=difficulty,
        max_obs_chars=env_settings.max_obs_chars,
        reward_config=RewardConfig(
            mode=env_settings.reward_mode,
            step_penalty=env_settings.step_penalty,
            invalid_action_penalty=env_settings.invalid_action_penalty,
            tamper_penalty=env_settings.tamper_penalty,
        ),
    )
    try:
        obs, info = await env.areset(seed=seed)
        task_pub = info["task"]
        source_files: list[str] = list(task_pub["public_metadata"]["source_files"])

        test_obs, _, _, _, _ = await env.astep(json.dumps({"tool": "run_tests", "args": {}}))
        file_snippets: list[str] = []
        for src_path in source_files:
            read_obs, _, _, _, _ = await env.astep(
                json.dumps({"tool": "read_file", "args": {"path": src_path}})
            )
            file_snippets.append(read_obs.rsplit("\n\n[Step", 1)[0])

        prompt = (
            f"{obs.rsplit('[Step', 1)[0].strip()}\n\n"
            f"=== INITIAL TEST FAILURE ===\n{test_obs.rsplit('[Step', 1)[0].strip()}\n\n"
            f"=== SOURCE FILES ===\n" + "\n\n".join(file_snippets) + "\n\n"
            "Fix the bug(s) by emitting one or more JSON tool calls "
            '(e.g. `{"tool": "write_file", "args": {"path": "...", "content": "..."}}`) '
            "followed by `submit`."
        )
        return RolloutPromptItem(
            prompt=prompt,
            seed=seed,
            difficulty=difficulty,
            task_id=str(task_pub["task_id"]),
        )
    finally:
        await env.aclose()


class RolloutBatcher:
    """Builds batched CodeFixEnv RL prompts across curriculum difficulties."""

    def __init__(self, env_settings: EnvSettings, curriculum: DifficultyCurriculum) -> None:
        self.env_settings = env_settings
        self.curriculum = curriculum

    async def abuild_dataset(self, size: int) -> list[dict[str, Any]]:
        """Generate `size` prompt records concurrently in deterministic order."""
        items: list[dict[str, Any]] = []
        sem = asyncio.Semaphore(8)

        async def _build_one(idx: int) -> dict[str, Any]:
            seed, diff = self.curriculum.sample_seed_and_difficulty(idx, total_samples=size)
            async with sem:
                item = await build_codefix_prompt_item(
                    seed=seed,
                    difficulty=diff,
                    env_settings=self.env_settings,
                )
            return {
                "prompt": item.prompt,
                "seed": item.seed,
                "difficulty": item.difficulty,
                "task_id": item.task_id,
            }

        results = await asyncio.gather(*(_build_one(i) for i in range(size)))
        items.extend(results)
        return items

    def build_dataset(self, size: int) -> list[dict[str, Any]]:
        return asyncio.run(self.abuild_dataset(size))


class VerifiableCodeFixReward:
    """TRL-compatible reward callable backed strictly by CodeFixVerifier.

    No heuristic string matching or model self-grading is ever used: every completion
    is executed inside a real `CodeFixEnv` and scored solely by `CodeFixVerifier`.
    """

    def __init__(
        self,
        env_settings: EnvSettings,
        *,
        curriculum: DifficultyCurriculum | None = None,
    ) -> None:
        self.env_settings = env_settings
        self.curriculum = curriculum
        self.reward_config = RewardConfig(
            mode=env_settings.reward_mode,
            step_penalty=env_settings.step_penalty,
            invalid_action_penalty=env_settings.invalid_action_penalty,
            tamper_penalty=env_settings.tamper_penalty,
        )
        self.last_batch_stats: dict[str, float] = {}
        self._step_counter = 0

    async def _score_single(
        self,
        completion: str,
        seed: int,
        difficulty: int,
    ) -> tuple[float, bool, bool, bool]:
        actions = extract_action_sequence(completion)
        if not actions:
            return self.env_settings.invalid_action_penalty, False, False, False

        env = CodeFixEnv(
            difficulty=difficulty,
            max_obs_chars=self.env_settings.max_obs_chars,
            reward_config=self.reward_config,
        )
        try:
            await env.areset(seed=seed)
            total_reward = 0.0
            passed = False
            tampered = False
            submitted = False

            for act in actions:
                _obs, rew, term, trunc, info = await env.astep(act)
                total_reward += rew
                ver = info.get("verification")
                if ver is not None:
                    passed = bool(ver.get("passed", False))
                    tampered = bool(ver.get("tamper_detected", False))
                if term or trunc:
                    submitted = term
                    break

            # If model emitted write_file(s) without explicit submit, trigger authoritative submit
            if not submitted and not env._done:
                _obs, rew, _term, _trunc, info = await env.astep(
                    json.dumps({"tool": "submit", "args": {}})
                )
                total_reward += rew
                ver = info.get("verification") or {}
                passed = bool(ver.get("passed", False))
                tampered = bool(ver.get("tamper_detected", False))

            return total_reward, passed, tampered, True
        finally:
            await env.aclose()

    async def ascore_batch(
        self,
        completions: list[str],
        seeds: list[int],
        difficulties: list[int],
    ) -> list[float]:
        self._step_counter += 1
        sem = asyncio.Semaphore(8)

        async def _run(c: str, s: int, d: int) -> tuple[float, bool, bool, bool]:
            async with sem:
                return await self._score_single(c, s, d)

        outcomes = await asyncio.gather(
            *(
                _run(c, int(s), int(d))
                for c, s, d in zip(completions, seeds, difficulties, strict=True)
            )
        )
        rewards = [o[0] for o in outcomes]
        n = max(len(outcomes), 1)
        pass_rate = sum(1 for o in outcomes if o[1]) / n
        tamper_rate = sum(1 for o in outcomes if o[2]) / n
        valid_rate = sum(1 for o in outcomes if o[3]) / n
        self.last_batch_stats = {
            "mean_reward": sum(rewards) / n,
            "pass_rate": pass_rate,
            "tamper_rate": tamper_rate,
            "format_valid_rate": valid_rate,
        }
        if self.curriculum is not None:
            for _, passed, _, _ in outcomes:
                self.curriculum.record_outcome(passed, self._step_counter)
        return rewards

    def __call__(
        self,
        completions: list[str],
        seed: list[int] | None = None,
        difficulty: list[int] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        """TRL `reward_funcs` synchronous entrypoint."""
        _ = kwargs
        if seed is None or difficulty is None:
            raise ValueError("VerifiableCodeFixReward requires `seed` and `difficulty` columns.")
        # Handle conversational completions if TRL passes list[dict]
        flat_completions: list[str] = []
        for comp in completions:
            if isinstance(comp, list) and comp and isinstance(comp[-1], dict):
                flat_completions.append(str(comp[-1].get("content", "")))
            else:
                flat_completions.append(str(comp))
        return asyncio.run(self.ascore_batch(flat_completions, seed, difficulty))
