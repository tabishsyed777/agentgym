"""CLI entrypoint for GRPO fine-tuning on CodeFixEnv."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from agentgym.training import (
    DifficultyCurriculum,
    RolloutBatcher,
    TrainConfig,
    train_grpo,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO fine-tuning on CodeFixEnv.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train/grpo_codefix_24gb.yaml"),
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--curriculum", choices=["fixed", "linear", "adaptive"], default=None)
    parser.add_argument("--reward-mode", choices=["partial", "sparse"], default=None)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate config and generate rollout prompt batch on CPU without running GPU training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig.from_yaml(args.config)
    if args.model:
        cfg = replace(cfg, model_name=args.model)
    if args.output_dir:
        cfg = replace(cfg, output_dir=str(args.output_dir))
    if args.max_steps is not None:
        cfg = replace(cfg, grpo=replace(cfg.grpo, max_steps=args.max_steps))
    if args.curriculum:
        cfg = replace(cfg, curriculum=replace(cfg.curriculum, strategy=args.curriculum))
    if args.reward_mode:
        cfg = replace(cfg, env=replace(cfg.env, reward_mode=args.reward_mode))
    if args.wandb:
        cfg = replace(cfg, logging=replace(cfg.logging, wandb_enabled=True))

    if args.prepare_only:
        curriculum = DifficultyCurriculum(
            cfg.curriculum,
            base_seed=cfg.seed,
            held_out_base_seed=cfg.eval.held_out_base_seed,
        )
        batcher = RolloutBatcher(cfg.env, curriculum)
        dataset = batcher.build_dataset(min(8, cfg.env.train_dataset_size))
        out_path = Path(cfg.output_dir) / "sample_rollout_batch.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            "\n".join(json.dumps(item) for item in dataset) + "\n",
            encoding="utf-8",
        )
        print(f"Prepared {len(dataset)} CodeFixEnv GRPO prompt records at {out_path}")
        return

    adapter_dir = train_grpo(cfg, skip_eval=args.skip_eval)
    print(f"Finished GRPO training. Saved LoRA adapter to {adapter_dir}")


if __name__ == "__main__":
    main()
