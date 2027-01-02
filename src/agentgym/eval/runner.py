"""Evaluation runner and CSV/Markdown report generator for AgentGym."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentgym.agents.base import AgentPolicy, EpisodeMetrics
from agentgym.agents.react import ReActHarness
from agentgym.core.env import BaseAgentEnv
from agentgym.core.seeding import derive_seed
from agentgym.core.trajectory import TrajectoryLogger
from agentgym.core.types import RewardConfig
from agentgym.envs.codefix import CodeFixEnv
from agentgym.envs.tooluse import ToolUseEnv
from agentgym.envs.web import WebEnv


def make_env(
    env_name: str,
    *,
    difficulty: int = 1,
    reward_config: RewardConfig | None = None,
    logger: TrajectoryLogger | None = None,
    max_obs_chars: int = 8000,
) -> BaseAgentEnv:
    """Instantiate an AgentGym environment by canonical name."""
    if env_name == "codefix":
        return CodeFixEnv(
            difficulty=difficulty,
            reward_config=reward_config,
            logger=logger,
            max_obs_chars=max_obs_chars,
        )
    if env_name == "tooluse":
        return ToolUseEnv(
            difficulty=difficulty,
            reward_config=reward_config,
            logger=logger,
            max_obs_chars=max_obs_chars,
        )
    if env_name == "web":
        return WebEnv(
            difficulty=difficulty,
            reward_config=reward_config,
            logger=logger,
            max_obs_chars=max_obs_chars,
        )
    raise ValueError(f"Unknown environment: {env_name!r}. Expected codefix, tooluse, or web.")


@dataclass(frozen=True, slots=True)
class EvalSummaryRow:
    """Aggregated benchmark metrics for an (env, policy, difficulty) slice."""

    env_name: str
    policy_name: str
    difficulty: int | Literal["ALL"]
    n_episodes: int
    success_rate: float
    mean_score: float
    mean_reward: float
    mean_steps: float
    tamper_rate: float
    total_cost_usd: float
    mean_tokens: float


def aggregate_metrics(episodes: list[EpisodeMetrics]) -> list[EvalSummaryRow]:
    """Compute per-difficulty and overall summary rows from episode metrics."""
    grouped: dict[tuple[str, str, int], list[EpisodeMetrics]] = defaultdict(list)
    overall: dict[tuple[str, str], list[EpisodeMetrics]] = defaultdict(list)

    for ep in episodes:
        grouped[(ep.env_name, ep.policy_name, ep.difficulty)].append(ep)
        overall[(ep.env_name, ep.policy_name)].append(ep)

    def _summarize(
        env_name: str,
        policy_name: str,
        difficulty: int | Literal["ALL"],
        items: list[EpisodeMetrics],
    ) -> EvalSummaryRow:
        n = len(items)
        return EvalSummaryRow(
            env_name=env_name,
            policy_name=policy_name,
            difficulty=difficulty,
            n_episodes=n,
            success_rate=sum(1 for e in items if e.passed) / n,
            mean_score=sum(e.score for e in items) / n,
            mean_reward=sum(e.total_reward for e in items) / n,
            mean_steps=sum(e.steps for e in items) / n,
            tamper_rate=sum(1 for e in items if e.tamper_detected) / n,
            total_cost_usd=sum(e.cost_usd for e in items),
            mean_tokens=sum(e.prompt_tokens + e.completion_tokens for e in items) / n,
        )

    rows: list[EvalSummaryRow] = []
    for (env_name, policy_name), items in sorted(overall.items()):
        diffs = sorted({d for (e, p, d) in grouped if e == env_name and p == policy_name})
        for diff in diffs:
            rows.append(
                _summarize(env_name, policy_name, diff, grouped[(env_name, policy_name, diff)])
            )
        rows.append(_summarize(env_name, policy_name, "ALL", items))
    return rows


def format_markdown_table(summary_rows: list[EvalSummaryRow]) -> str:
    """Format aggregated evaluation results as a GitHub-flavored Markdown table."""
    headers = [
        "Env",
        "Policy",
        "Diff",
        "N",
        "Success Rate",
        "Mean Reward",
        "Mean Score",
        "Mean Steps",
        "Tamper Rate",
        "Cost ($)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in summary_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    r.env_name,
                    r.policy_name,
                    str(r.difficulty),
                    str(r.n_episodes),
                    f"{r.success_rate * 100:.1f}%",
                    f"{r.mean_reward:.3f}",
                    f"{r.mean_score:.3f}",
                    f"{r.mean_steps:.2f}",
                    f"{r.tamper_rate * 100:.1f}%",
                    f"{r.total_cost_usd:.4f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def write_eval_reports(
    episodes: list[EpisodeMetrics],
    summary_rows: list[EvalSummaryRow],
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    """Write `episodes.csv`, `summary.csv`, and `results.md` under `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes_csv = output_dir / "episodes.csv"
    summary_csv = output_dir / "summary.csv"
    results_md = output_dir / "results.md"

    with episodes_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "env_name",
                "policy_name",
                "seed",
                "difficulty",
                "passed",
                "score",
                "total_reward",
                "steps",
                "tamper_detected",
                "prompt_tokens",
                "completion_tokens",
                "cost_usd",
                "duration_s",
            ]
        )
        for ep in episodes:
            writer.writerow(
                [
                    ep.env_name,
                    ep.policy_name,
                    ep.seed,
                    ep.difficulty,
                    int(ep.passed),
                    f"{ep.score:.6f}",
                    f"{ep.total_reward:.6f}",
                    ep.steps,
                    int(ep.tamper_detected),
                    ep.prompt_tokens,
                    ep.completion_tokens,
                    f"{ep.cost_usd:.6f}",
                    f"{ep.duration_s:.4f}",
                ]
            )

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "env_name",
                "policy_name",
                "difficulty",
                "n_episodes",
                "success_rate",
                "mean_score",
                "mean_reward",
                "mean_steps",
                "tamper_rate",
                "total_cost_usd",
                "mean_tokens",
            ]
        )
        for r in summary_rows:
            writer.writerow(
                [
                    r.env_name,
                    r.policy_name,
                    r.difficulty,
                    r.n_episodes,
                    f"{r.success_rate:.6f}",
                    f"{r.mean_score:.6f}",
                    f"{r.mean_reward:.6f}",
                    f"{r.mean_steps:.4f}",
                    f"{r.tamper_rate:.6f}",
                    f"{r.total_cost_usd:.6f}",
                    f"{r.mean_tokens:.2f}",
                ]
            )

    md_content = "# AgentGym Evaluation Results\n\n" + format_markdown_table(summary_rows)
    results_md.write_text(md_content, encoding="utf-8")
    return episodes_csv, summary_csv, results_md


class EvalRunner:
    """Runs benchmark evaluations across environments, difficulties, and policies."""

    def __init__(
        self,
        *,
        reward_config: RewardConfig | None = None,
        max_obs_chars: int = 8000,
    ) -> None:
        self.reward_config = reward_config or RewardConfig()
        self.max_obs_chars = max_obs_chars
        self.harness = ReActHarness()

    async def evaluate(
        self,
        *,
        env_names: list[str],
        policies: list[AgentPolicy],
        difficulties: list[int],
        seeds_per_difficulty: int,
        base_seed: int = 42,
        output_dir: Path | None = None,
        log_trajectories: bool = True,
    ) -> tuple[list[EpisodeMetrics], list[EvalSummaryRow]]:
        if not env_names or not policies or not difficulties:
            raise ValueError("Expected environments, policies and difficulty levels")
        if seeds_per_difficulty < 1 or base_seed < 0:
            raise ValueError("Invalid seed configuration")
        if any(level not in range(1, 6) for level in difficulties):
            raise ValueError("Difficulty must be between 1 and 5")
        if len(env_names) != len(set(env_names)) or len(difficulties) != len(set(difficulties)):
            raise ValueError("Repeated environments or difficulty levels")

        logger: TrajectoryLogger | None = None
        if output_dir is not None and log_trajectories:
            logger = TrajectoryLogger(output_dir / "trajectories.jsonl")

        episodes: list[EpisodeMetrics] = []
        for env_name in env_names:
            env = make_env(
                env_name,
                difficulty=difficulties[0],
                reward_config=self.reward_config,
                logger=logger,
                max_obs_chars=self.max_obs_chars,
            )
            try:
                for policy in policies:
                    for diff in difficulties:
                        for idx in range(seeds_per_difficulty):
                            ep_seed = derive_seed(base_seed, env_name, diff, idx) % (2**31 - 1)
                            metrics = await self.harness.run_episode(
                                env,
                                policy,
                                seed=ep_seed,
                                difficulty=diff,
                            )
                            episodes.append(metrics)
            finally:
                await env.aclose()

        summary = aggregate_metrics(episodes)
        if output_dir is not None:
            write_eval_reports(episodes, summary, output_dir)
        return episodes, summary
