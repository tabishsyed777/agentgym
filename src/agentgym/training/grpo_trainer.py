"""TRL GRPO + LoRA training pipeline and before/after held-out evaluator."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from agentgym.agents import AgentPolicy, HuggingFaceLocalBackend, ZeroShotReActAgent
from agentgym.core.seeding import set_global_seed
from agentgym.core.types import RewardConfig
from agentgym.eval import EvalRunner, EvalSummaryRow
from agentgym.training.config import HeldOutEvalSettings, TrainConfig
from agentgym.training.curriculum import DifficultyCurriculum
from agentgym.training.rollout import RolloutBatcher, VerifiableCodeFixReward


def format_before_after_comparison(
    before_rows: list[EvalSummaryRow],
    after_rows: list[EvalSummaryRow],
) -> str:
    """Format a Markdown table comparing held-out metrics before vs. after GRPO."""
    before_by_diff = {r.difficulty: r for r in before_rows}
    after_by_diff = {r.difficulty: r for r in after_rows}
    diffs = sorted(
        {d for d in before_by_diff if isinstance(d, int)}
        | {d for d in after_by_diff if isinstance(d, int)}
    )
    ordered_keys: list[int | Any] = [*diffs, "ALL"]

    lines = [
        "# CodeFixEnv Held-Out Evaluation: Before vs. After GRPO",
        "",
        "| Difficulty | Before Pass% | After Pass% | Delta Pass% | Before Reward | After Reward | Before Steps | After Steps |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key in ordered_keys:
        b = before_by_diff.get(key)
        a = after_by_diff.get(key)
        if b is None or a is None:
            continue
        delta_pass = (a.success_rate - b.success_rate) * 100.0
        lines.append(
            f"| {key} | {b.success_rate * 100:.1f}% | {a.success_rate * 100:.1f}% | "
            f"{delta_pass:+.1f}% | {b.mean_reward:.3f} | {a.mean_reward:.3f} | "
            f"{b.mean_steps:.2f} | {a.mean_steps:.2f} |"
        )
    return "\n".join(lines) + "\n"


async def evaluate_held_out(
    policy: AgentPolicy,
    eval_settings: HeldOutEvalSettings,
    *,
    output_dir: Path,
    reward_config: RewardConfig | None = None,
) -> list[EvalSummaryRow]:
    """Run held-out evaluation on CodeFixEnv using disjoint held-out seeds."""
    runner = EvalRunner(reward_config=reward_config or RewardConfig())
    _episodes, summary = await runner.evaluate(
        env_names=["codefix"],
        policies=[policy],
        difficulties=list(eval_settings.held_out_difficulties),
        seeds_per_difficulty=eval_settings.held_out_seeds_per_diff,
        base_seed=eval_settings.held_out_base_seed,
        output_dir=output_dir,
        log_trajectories=True,
    )
    return summary


def _require_train_stack() -> dict[str, Any]:
    """Lazy-import heavy RL dependencies (`torch`, `transformers`, `peft`, `trl`, `datasets`)."""
    try:
        import datasets  # type: ignore[import-not-found]
        import peft  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
        import transformers  # type: ignore[import-not-found]
        import trl  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "GRPO training requires `agentgym[train]` dependencies "
            "(torch, transformers, trl, peft, accelerate, datasets). "
            "Install with: pip install -e '.[train]'"
        ) from exc

    return {
        "datasets": datasets,
        "peft": peft,
        "torch": torch,
        "transformers": transformers,
        "trl": trl,
    }


def train_grpo(cfg: TrainConfig, *, skip_eval: bool = False) -> Path:
    """Run LoRA GRPO fine-tuning on CodeFixEnv using CodeFixVerifier rewards."""
    stack = _require_train_stack()
    torch = stack["torch"]
    datasets = stack["datasets"]
    peft = stack["peft"]
    transformers = stack["transformers"]
    trl = stack["trl"]

    set_global_seed(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_yaml(out_dir / "resolved_train_config.yaml")

    reward_cfg = RewardConfig(
        mode=cfg.env.reward_mode,
        step_penalty=cfg.env.step_penalty,
        invalid_action_penalty=cfg.env.invalid_action_penalty,
        tamper_penalty=cfg.env.tamper_penalty,
    )

    before_summary: list[EvalSummaryRow] | None = None
    if not skip_eval:
        base_backend = HuggingFaceLocalBackend(cfg.model_name)
        base_agent = ZeroShotReActAgent(base_backend, name=f"before:{cfg.model_name}")
        before_summary = asyncio.run(
            evaluate_held_out(
                base_agent,
                cfg.eval,
                output_dir=out_dir / "before_eval",
                reward_config=reward_cfg,
            )
        )

    curriculum = DifficultyCurriculum(
        cfg.curriculum,
        base_seed=cfg.seed,
        held_out_base_seed=cfg.eval.held_out_base_seed,
    )
    batcher = RolloutBatcher(cfg.env, curriculum)
    raw_records = batcher.build_dataset(cfg.env.train_dataset_size)
    train_ds = datasets.Dataset.from_list(raw_records)

    reward_fn = VerifiableCodeFixReward(cfg.env, curriculum=curriculum)

    quant_config = None
    if cfg.lora.use_4bit and torch.cuda.is_available():
        try:
            quant_config = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if cfg.grpo.bf16 else torch.float16,
            )
        except Exception:
            quant_config = None

    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = transformers.AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=quant_config,
        device_map="auto" if torch.cuda.is_available() else None,
        torch_dtype=torch.bfloat16
        if (cfg.grpo.bf16 and torch.cuda.is_available())
        else torch.float32,
    )

    lora_config = peft.LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(cfg.lora.target_modules),
    )

    report_to = "wandb" if cfg.logging.wandb_enabled else "none"
    if cfg.logging.wandb_enabled:
        try:
            import wandb  # type: ignore[import-not-found]

            wandb.init(
                project=cfg.logging.wandb_project,
                name=cfg.logging.wandb_run_name,
                config={"model_name": cfg.model_name, "seed": cfg.seed},
            )
        except ImportError:
            report_to = "none"

    use_bf16 = bool(cfg.grpo.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    grpo_args = trl.GRPOConfig(
        output_dir=str(out_dir / "checkpoints"),
        seed=cfg.seed,
        learning_rate=cfg.grpo.learning_rate,
        per_device_train_batch_size=cfg.grpo.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.grpo.gradient_accumulation_steps,
        num_generations=cfg.grpo.num_generations,
        max_prompt_length=cfg.grpo.max_prompt_length,
        max_completion_length=cfg.grpo.max_completion_length,
        max_steps=cfg.grpo.max_steps,
        beta=cfg.grpo.beta,
        bf16=use_bf16,
        gradient_checkpointing=cfg.lora.gradient_checkpointing,
        save_strategy="steps",
        save_steps=cfg.logging.save_steps,
        logging_steps=cfg.logging.logging_steps,
        report_to=report_to,
        temperature=cfg.grpo.temperature,
    )

    trainer_cb_base: type[Any] = transformers.TrainerCallback

    class _VerifierLogCallback(trainer_cb_base):  # type: ignore[misc]
        def on_log(
            self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kw: Any
        ) -> None:
            _ = args, state, control, kw
            if logs is not None and reward_fn.last_batch_stats:
                for k, v in reward_fn.last_batch_stats.items():
                    logs[f"verifier/{k}"] = v
                logs["curriculum/difficulty"] = float(curriculum.current_difficulty)

    trainer = trl.GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_fn,
        args=grpo_args,
        train_dataset=train_ds,
        peft_config=lora_config,
        callbacks=[_VerifierLogCallback()],
    )
    trainer.train()

    final_adapter_dir = out_dir / "final_adapter"
    trainer.save_model(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    if not skip_eval and before_summary is not None:
        merged_backend = HuggingFaceLocalBackend(str(final_adapter_dir))
        after_agent = ZeroShotReActAgent(merged_backend, name=f"after_grpo:{cfg.model_name}")
        after_summary = asyncio.run(
            evaluate_held_out(
                after_agent,
                cfg.eval,
                output_dir=out_dir / "after_eval",
                reward_config=reward_cfg,
            )
        )
        comp_md = format_before_after_comparison(before_summary, after_summary)
        (out_dir / "before_after_comparison.md").write_text(comp_md, encoding="utf-8")

    return final_adapter_dir
