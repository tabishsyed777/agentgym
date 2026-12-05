"""Base Gymnasium-compatible and async-native environment for AgentGym."""

from __future__ import annotations

import asyncio
import json
import string
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Coroutine
from typing import Any, Literal, TypeVar

import gymnasium as gym
from gymnasium import spaces

from agentgym.core.generator import TaskGenerator, validate_difficulty
from agentgym.core.parser import format_observation, parse_tool_call
from agentgym.core.sandbox import Sandbox
from agentgym.core.trajectory import EpisodeRecord, StepRecord, TrajectoryLogger
from agentgym.core.types import (
    ActionParseError,
    RewardConfig,
    Task,
    ToolCall,
    VerificationResult,
)
from agentgym.core.verifier import Verifier

_T = TypeVar("_T")

_PRINTABLE_ASCII = frozenset(string.printable)


class AgentTextSpace(spaces.Text):
    """Gymnasium Text space that samples printable ASCII and accepts valid UTF-8 strings."""

    def __init__(self, max_length: int, *, min_length: int = 0) -> None:
        super().__init__(max_length=max_length, min_length=min_length, charset=_PRINTABLE_ASCII)

    def contains(self, x: Any) -> bool:
        return isinstance(x, str) and self.min_length <= len(x) <= self.max_length


class _SyncLoopBridge:
    """Runs async coroutines safely from synchronous Gymnasium reset/step/close."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and not self._loop.is_closed():
                return self._loop
            ready = threading.Event()
            loop_holder: list[asyncio.AbstractEventLoop] = []

            def _worker() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop_holder.append(loop)
                ready.set()
                loop.run_forever()
                loop.close()

            thread = threading.Thread(target=_worker, name="agentgym-sync-loop", daemon=True)
            thread.start()
            ready.wait()
            self._loop = loop_holder[0]
            self._thread = thread
            return self._loop

    def run(self, coro: Coroutine[Any, Any, _T]) -> _T:
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        return future.result()

    def close(self) -> None:
        with self._lock:
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)


class BaseAgentEnv(gym.Env[str, str], ABC):
    """Abstract base class for verifiable-reward LLM agent environments.

    Implements both standard synchronous Gymnasium (`reset`, `step`, `close`)
    and async rollout methods (`areset`, `astep`, `aclose`).
    """

    def __init__(
        self,
        generator: TaskGenerator,
        verifier: Verifier,
        *,
        difficulty: int = 1,
        max_steps: int | None = None,
        max_obs_chars: int = 8000,
        max_action_chars: int = 32768,
        reward_config: RewardConfig | None = None,
        logger: TrajectoryLogger | None = None,
        sandbox_factory: Callable[[], Sandbox] | None = None,
        verify_on_truncate: bool = False,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.metadata = {"render_modes": ["ansi"]}
        self.generator = generator
        self.verifier = verifier
        self.difficulty = validate_difficulty(difficulty)
        self._max_steps_override = max_steps
        self.max_obs_chars = max_obs_chars
        self.max_action_chars = max_action_chars
        self.reward_config = reward_config or RewardConfig()
        self.logger = logger
        self.sandbox_factory = sandbox_factory
        self.verify_on_truncate = verify_on_truncate
        self.render_mode = render_mode

        self.observation_space: spaces.Text = AgentTextSpace(
            max_length=max(max_obs_chars, 256),
            min_length=0,
        )
        self.action_space: spaces.Text = AgentTextSpace(
            max_length=max_action_chars,
            min_length=1,
        )

        self._bridge = _SyncLoopBridge()
        self._task: Task | None = None
        self._episode_id: str | None = None
        self._step_idx: int = 0
        self._max_steps: int = 1
        self._total_reward: float = 0.0
        self._done: bool = False
        self._steps: list[StepRecord] = []
        self._last_observation: str = ""
        self._last_verification: VerificationResult | None = None

    # ------------------------------------------------------------------
    # Synchronous Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        super().reset(seed=seed)
        resolved_seed = (
            int(seed) if seed is not None else int(self.np_random.integers(0, 2**31 - 1))
        )
        return self._bridge.run(self._areset_with_seed(resolved_seed, options=options))

    def step(self, action: str) -> tuple[str, float, bool, bool, dict[str, Any]]:
        return self._bridge.run(self.astep(action))

    def render(self) -> str | None:
        if self.render_mode == "ansi":
            return self._last_observation
        return None

    def close(self) -> None:
        try:
            self._bridge.run(self.aclose())
        finally:
            self._bridge.close()

    # ------------------------------------------------------------------
    # Async Rollout API
    # ------------------------------------------------------------------

    async def areset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        super().reset(seed=seed)
        resolved_seed = (
            int(seed) if seed is not None else int(self.np_random.integers(0, 2**31 - 1))
        )
        return await self._areset_with_seed(resolved_seed, options=options)

    async def _areset_with_seed(
        self,
        resolved_seed: int,
        *,
        options: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        await self._teardown_episode()

        opts = options or {}
        difficulty = validate_difficulty(int(opts.get("difficulty", self.difficulty)))
        task = self.generator.generate(seed=resolved_seed, difficulty=difficulty)

        self._task = task
        self._episode_id = TrajectoryLogger.new_episode_id(task)
        self._step_idx = 0
        self._max_steps = (
            self._max_steps_override if self._max_steps_override is not None else task.max_steps
        )
        self._total_reward = 0.0
        self._done = False
        self._steps = []
        self._last_verification = None

        setup_context = await self._setup_episode(task)
        tools_summary = json.dumps([t.to_dict() for t in task.tools], indent=2)
        header = (
            f"=== TASK ({task.env_name} | difficulty={task.difficulty} | seed={task.seed}) ===\n"
            f"{task.prompt}\n\n"
            f"=== AVAILABLE TOOLS ===\n{tools_summary}"
        )
        obs = format_observation(
            body=setup_context,
            step_idx=0,
            max_steps=self._max_steps,
            max_obs_chars=self.max_obs_chars,
            header=header,
        )
        self._last_observation = obs

        info: dict[str, Any] = {
            "episode_id": self._episode_id,
            "task": task.to_public_dict(),
            "seed": task.seed,
            "difficulty": task.difficulty,
            "max_steps": self._max_steps,
            **self._extra_info(),
        }
        return obs, info

    async def astep(self, action: str) -> tuple[str, float, bool, bool, dict[str, Any]]:
        if self._task is None or self._episode_id is None:
            raise RuntimeError("Environment must be reset() before calling step().")
        if self._done:
            raise RuntimeError("Episode has already ended; call reset() to start a new episode.")

        task = self._task
        self._step_idx += 1
        t0 = time.perf_counter()

        parsed_call: ToolCall | None = None
        terminated = False
        truncated = False
        verification: VerificationResult | None = None
        step_reward = 0.0
        body = ""

        try:
            parsed_call = parse_tool_call(action, valid_tools=task.tools)
        except ActionParseError as exc:
            step_reward = self.reward_config.invalid_action_penalty
            body = (
                f"Action parse error: {exc}\n"
                'Respond with valid JSON: {"tool": "<tool_name>", "args": {...}}'
            )
            if self._step_idx >= self._max_steps:
                truncated = True
        else:
            tool_output, submitted = await self._execute_tool(parsed_call, task)
            body = tool_output

            if submitted:
                env_state = await self._export_verification_state(task)
                verification = await self.verifier.verify(task, env_state, self.reward_config)
                self._last_verification = verification
                terminated = True
                if verification.tamper_detected:
                    step_reward = verification.reward
                else:
                    step_reward = verification.reward + self.reward_config.step_penalty
                body = (
                    f"{tool_output}\n\n"
                    f"=== VERIFICATION ===\n"
                    f"passed={verification.passed} | score={verification.score:.3f} | "
                    f"tamper_detected={verification.tamper_detected}"
                )
                if verification.failure_reason:
                    body += f" | reason={verification.failure_reason}"
            else:
                step_reward = self.reward_config.step_penalty
                if self._step_idx >= self._max_steps:
                    truncated = True
                    if self.verify_on_truncate:
                        env_state = await self._export_verification_state(task)
                        verification = await self.verifier.verify(
                            task, env_state, self.reward_config
                        )
                        self._last_verification = verification
                        step_reward += (
                            verification.reward
                            if verification.tamper_detected
                            else self.reward_config.timeout_penalty
                        )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._total_reward += step_reward

        obs = format_observation(
            body=body,
            step_idx=self._step_idx,
            max_steps=self._max_steps,
            max_obs_chars=self.max_obs_chars,
        )
        self._last_observation = obs

        step_info: dict[str, Any] = {
            "episode_id": self._episode_id,
            "step_idx": self._step_idx,
            "parsed_tool": parsed_call.tool if parsed_call else None,
            "total_reward": self._total_reward,
            **self._extra_info(),
        }
        if verification is not None:
            step_info["verification"] = verification.to_dict()

        step_record = StepRecord(
            episode_id=self._episode_id,
            step_idx=self._step_idx,
            observation=obs,
            action_raw=action,
            parsed_tool=parsed_call.tool if parsed_call else None,
            parsed_args=parsed_call.args if parsed_call else None,
            reward=step_reward,
            terminated=terminated,
            truncated=truncated,
            latency_ms=latency_ms,
            info=step_info,
        )
        self._steps.append(step_record)

        if terminated or truncated:
            self._done = True
            reason: Literal["submitted", "max_steps", "tamper", "error", "closed"]
            if verification is not None and verification.tamper_detected:
                reason = "tamper"
            elif terminated:
                reason = "submitted"
            else:
                reason = "max_steps"

            if self.logger is not None:
                ep_record = EpisodeRecord(
                    episode_id=self._episode_id,
                    env_name=task.env_name,
                    task_id=task.task_id,
                    seed=task.seed,
                    difficulty=task.difficulty,
                    total_reward=self._total_reward,
                    total_steps=self._step_idx,
                    passed=verification.passed if verification else False,
                    tamper_detected=verification.tamper_detected if verification else False,
                    termination_reason=reason,
                    verification=verification,
                    steps=tuple(self._steps),
                )
                self.logger.log_episode(ep_record)

            await self._teardown_episode()

        return obs, step_reward, terminated, truncated, step_info

    async def aclose(self) -> None:
        await self._teardown_episode()
        self._task = None
        self._done = False

    # ------------------------------------------------------------------
    # Subclass Hooks
    # ------------------------------------------------------------------

    def _extra_info(self) -> dict[str, Any]:
        """Optional per-step metadata hook for subclasses."""
        return {}

    @abstractmethod
    async def _setup_episode(self, task: Task) -> str:
        """Prepare episode state (e.g., workspace, DB, mock server) and return initial context."""

    @abstractmethod
    async def _execute_tool(self, call: ToolCall, task: Task) -> tuple[str, bool]:
        """Execute a validated `ToolCall`. Returns `(tool_output_text, is_submit)`."""

    @abstractmethod
    async def _export_verification_state(self, task: Task) -> Any:
        """Export authoritative host-side state to be verified by `self.verifier`."""

    @abstractmethod
    async def _teardown_episode(self) -> None:
        """Idempotently clean up episode resources (sandboxes, tempdirs, servers)."""
