"""Training configuration dataclasses and YAML serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass(frozen=True, slots=True)
class LoRASettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    use_4bit: bool = True
    gradient_checkpointing: bool = True
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


@dataclass(frozen=True, slots=True)
class GRPOSettings:
    learning_rate: float = 1e-5
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    num_generations: int = 4
    max_prompt_length: int = 1536
    max_completion_length: int = 768
    max_steps: int = 160
    beta: float = 0.04
    bf16: bool = True
    temperature: float = 0.8


@dataclass(frozen=True, slots=True)
class EnvSettings:
    reward_mode: Literal["partial", "sparse"] = "partial"
    step_penalty: float = -0.02
    invalid_action_penalty: float = -0.05
    tamper_penalty: float = -1.0
    max_obs_chars: int = 6000
    train_dataset_size: int = 128
    eval_batch_size: int = 16


@dataclass(frozen=True, slots=True)
class CurriculumSettings:
    strategy: Literal["fixed", "linear", "adaptive"] = "adaptive"
    start_difficulty: int = 1
    max_difficulty: int = 5
    advance_threshold: float = 0.65
    window_size: int = 16


@dataclass(frozen=True, slots=True)
class HeldOutEvalSettings:
    held_out_base_seed: int = 10000
    held_out_difficulties: tuple[int, ...] = (1, 2, 3, 4, 5)
    held_out_seeds_per_diff: int = 3


@dataclass(frozen=True, slots=True)
class LoggingSettings:
    wandb_enabled: bool = False
    wandb_project: str = "agentgym-rl"
    wandb_run_name: str = "grpo-codefix"
    save_steps: int = 40
    logging_steps: int = 5


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Top-level configuration for GRPO training on CodeFixEnv."""

    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    output_dir: str = "checkpoints/grpo_codefix"
    seed: int = 42
    lora: LoRASettings = field(default_factory=LoRASettings)
    grpo: GRPOSettings = field(default_factory=GRPOSettings)
    env: EnvSettings = field(default_factory=EnvSettings)
    curriculum: CurriculumSettings = field(default_factory=CurriculumSettings)
    eval: HeldOutEvalSettings = field(default_factory=HeldOutEvalSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)

    @classmethod
    def from_yaml(cls, path: Path | str) -> TrainConfig:
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        lora_d = dict(raw.get("lora", {}))
        if "target_modules" in lora_d:
            lora_d["target_modules"] = tuple(lora_d["target_modules"])
        eval_d = dict(raw.get("eval", {}))
        if "held_out_difficulties" in eval_d:
            eval_d["held_out_difficulties"] = tuple(int(x) for x in eval_d["held_out_difficulties"])

        defaults = cls()
        return cls(
            model_name=str(raw.get("model_name", defaults.model_name)),
            output_dir=str(raw.get("output_dir", defaults.output_dir)),
            seed=int(raw.get("seed", defaults.seed)),
            lora=LoRASettings(**lora_d),
            grpo=GRPOSettings(**raw.get("grpo", {})),
            env=EnvSettings(**raw.get("env", {})),
            curriculum=CurriculumSettings(**raw.get("curriculum", {})),
            eval=HeldOutEvalSettings(**eval_d),
            logging=LoggingSettings(**raw.get("logging", {})),
        )

    def to_yaml(self, path: Path | str) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data["lora"]["target_modules"] = list(self.lora.target_modules)
        data["eval"]["held_out_difficulties"] = list(self.eval.held_out_difficulties)
        dest.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
