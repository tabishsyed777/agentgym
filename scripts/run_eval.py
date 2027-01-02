"""CLI benchmark evaluation script for AgentGym."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from agentgym.agents import (
    AgentPolicy,
    AnthropicBackend,
    HeuristicPolicy,
    HuggingFaceLocalBackend,
    OpenAICompatibleBackend,
    RandomPolicy,
    ZeroShotReActAgent,
)
from agentgym.core.types import RewardConfig
from agentgym.eval import EvalRunner, format_markdown_table


def _build_policy(spec: str, seed: int) -> AgentPolicy:
    if spec == "random":
        return RandomPolicy(seed=seed)
    if spec == "heuristic":
        return HeuristicPolicy()
    if spec.startswith("openai:"):
        model = spec.split(":", 1)[1]
        return ZeroShotReActAgent(OpenAICompatibleBackend(model=model))
    if spec.startswith("anthropic:"):
        model = spec.split(":", 1)[1]
        return ZeroShotReActAgent(AnthropicBackend(model=model))
    if spec.startswith("hf:"):
        model_id = spec.split(":", 1)[1]
        return ZeroShotReActAgent(HuggingFaceLocalBackend(model_id=model_id))
    raise ValueError(
        f"Unknown policy spec {spec!r}. Use random, heuristic, openai:<model>, anthropic:<model>, or hf:<model_id>."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AgentGym evaluation suite.")
    parser.add_argument(
        "--envs",
        nargs="+",
        default=["codefix", "tooluse", "web"],
        choices=["codefix", "tooluse", "web"],
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["random", "heuristic"],
        help="Policy specs: random, heuristic, openai:<model>, anthropic:<model>, hf:<model_id>",
    )
    parser.add_argument("--difficulties", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--reward-mode", choices=["partial", "sparse"], default="partial")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/eval_latest"))
    parser.add_argument("--no-trajectories", action="store_true")
    args = parser.parse_args()
    if args.n_seeds < 1 or args.base_seed < 0:
        parser.error("Use at least one seed and a non-negative base seed")
    if any(level not in range(1, 6) for level in args.difficulties):
        parser.error("Difficulty must be between 1 and 5")
    for values in (args.envs, args.policies, args.difficulties):
        if len(values) != len(set(values)):
            parser.error("Duplicate environments, policies or levels distort the benchmark")
    return args


async def main_async() -> None:
    args = parse_args()
    policies = [_build_policy(spec, args.base_seed) for spec in args.policies]
    runner = EvalRunner(reward_config=RewardConfig(mode=args.reward_mode))
    _episodes, summary = await runner.evaluate(
        env_names=list(args.envs),
        policies=policies,
        difficulties=list(args.difficulties),
        seeds_per_difficulty=args.n_seeds,
        base_seed=args.base_seed,
        output_dir=args.out_dir,
        log_trajectories=not args.no_trajectories,
    )
    print(format_markdown_table(summary))
    print(f"Saved CSV, Markdown, and logs to {args.out_dir}")


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
