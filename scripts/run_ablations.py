"""CLI script to run Phase 7 ablations (a-d), plot learning curves, and run reward-hacking audit."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from agentgym.analysis import (
    RewardHackingAuditor,
    format_ablation_markdown,
    format_audit_markdown,
    plot_ablation_curves,
    run_all_ablations,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AgentGym ablations and trajectory audit.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/ablations_phase7"))
    parser.add_argument("--train-steps", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--eval-episodes", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


async def main_async() -> None:
    args = parse_args()
    results = await run_all_ablations(
        output_dir=args.out_dir,
        n_train_steps=args.train_steps,
        batch_size=args.batch_size,
        n_eval_episodes=args.eval_episodes,
        seed=args.seed,
    )
    plot_path = plot_ablation_curves(results, args.out_dir / "learning_curves.png")

    auditor = RewardHackingAuditor()
    audit_report = auditor.audit_jsonl(results.trajectories_path)
    audit_md = format_audit_markdown(audit_report)
    (args.out_dir / "audit_report.md").write_text(audit_md, encoding="utf-8")

    print(format_ablation_markdown(list(results.summary_rows)))
    print(audit_md)
    print(f"Saved curves to {plot_path}")


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
