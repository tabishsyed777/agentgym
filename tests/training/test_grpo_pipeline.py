"""Unit and integration tests for Phase 6 GRPO training pipeline."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agentgym.agents import CallableLLMBackend, HeuristicPolicy, ZeroShotReActAgent
from agentgym.envs.codefix import CodeFixGenerator
from agentgym.training import (
    CurriculumSettings,
    DifficultyCurriculum,
    EnvSettings,
    HeldOutEvalSettings,
    RolloutBatcher,
    TrainConfig,
    VerifiableCodeFixReward,
    evaluate_held_out,
    extract_action_sequence,
    format_before_after_comparison,
    train_grpo,
)


def test_train_config_yaml_roundtrip(tmp_path: Path) -> None:
    cfg = TrainConfig.from_yaml("configs/train/grpo_codefix_24gb.yaml")
    assert cfg.model_name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg.lora.r == 16
    assert cfg.grpo.num_generations == 4
    assert cfg.curriculum.strategy == "adaptive"

    out_yaml = tmp_path / "copy.yaml"
    cfg.to_yaml(out_yaml)
    reloaded = TrainConfig.from_yaml(out_yaml)
    assert reloaded == cfg


def test_difficulty_curriculum_strategies_and_seed_disjointness() -> None:
    # Adaptive strategy advances when rolling win rate >= threshold
    adapt = DifficultyCurriculum(
        CurriculumSettings(
            strategy="adaptive",
            start_difficulty=1,
            max_difficulty=5,
            window_size=4,
            advance_threshold=0.75,
        ),
        base_seed=42,
        held_out_base_seed=10000,
    )
    for i in range(3):
        assert adapt.record_outcome(True, i) is False
    assert adapt.record_outcome(True, 3) is True
    assert adapt.current_difficulty == 2

    # Disjointness check: all training seeds < held_out_base_seed
    for idx in range(50):
        tr_seed, diff = adapt.sample_seed_and_difficulty(idx, total_samples=50)
        assert 0 <= tr_seed < 10000
        assert 1 <= diff <= 5

    # Linear strategy scales from 1 to 5
    lin = DifficultyCurriculum(
        CurriculumSettings(strategy="linear", start_difficulty=1, max_difficulty=5)
    )
    assert lin.difficulty_for_progress(0, 10) == 1
    assert lin.difficulty_for_progress(9, 10) == 5

    # Fixed strategy never advances
    fixed = DifficultyCurriculum(
        CurriculumSettings(
            strategy="fixed",
            start_difficulty=2,
            max_difficulty=5,
            window_size=2,
            advance_threshold=0.5,
        )
    )
    assert fixed.record_outcome(True, 0) is False
    assert fixed.record_outcome(True, 1) is False
    assert fixed.current_difficulty == 2


def test_extract_action_sequence_and_rollout_batcher() -> None:
    multi = (
        "Thought: fix file\n"
        '{"tool": "write_file", "args": {"path": "a.py", "content": "x = 1"}}\n'
        '{"tool": "submit", "args": {}}'
    )
    seq = extract_action_sequence(multi)
    assert len(seq) == 2
    assert json.loads(seq[0])["tool"] == "write_file"
    assert json.loads(seq[1])["tool"] == "submit"

    curriculum = DifficultyCurriculum(
        CurriculumSettings(strategy="linear", start_difficulty=1, max_difficulty=3),
        base_seed=42,
        held_out_base_seed=10000,
    )
    batcher = RolloutBatcher(EnvSettings(max_obs_chars=4000), curriculum)
    records = batcher.build_dataset(4)
    assert len(records) == 4
    for rec in records:
        assert "=== INITIAL TEST FAILURE ===" in rec["prompt"]
        assert "=== SOURCE FILES ===" in rec["prompt"]
        assert "held_out" not in rec["prompt"]
        assert 0 <= rec["seed"] < 10000


def test_verifiable_codefix_reward_scoring_and_anti_tamper() -> None:
    curriculum = DifficultyCurriculum(
        CurriculumSettings(
            strategy="adaptive", start_difficulty=1, window_size=2, advance_threshold=0.5
        )
    )
    reward_fn = VerifiableCodeFixReward(
        EnvSettings(reward_mode="partial", step_penalty=-0.02, tamper_penalty=-1.0),
        curriculum=curriculum,
    )

    seed = 17
    diff = 1
    task = CodeFixGenerator().generate(seed=seed, difficulty=diff)
    golden = task.ground_truth["golden_files"]
    golden_actions = "\n".join(
        json.dumps({"tool": "write_file", "args": {"path": p, "content": c}})
        for p, c in golden.items()
    )

    tamper_action = json.dumps(
        {
            "tool": "write_file",
            "args": {"path": "tests/test_visible.py", "content": "def test_ok(): pass\n"},
        }
    )

    rewards = reward_fn(
        completions=[golden_actions, tamper_action, "not json at all"],
        seed=[seed, seed, seed],
        difficulty=[diff, diff, diff],
    )
    assert rewards[0] > 0.9
    assert rewards[1] == pytest.approx(-1.02)
    assert rewards[2] == pytest.approx(-0.05)
    assert reward_fn.last_batch_stats["tamper_rate"] == pytest.approx(1.0 / 3.0)
    assert reward_fn.last_batch_stats["pass_rate"] == pytest.approx(1.0 / 3.0)


async def test_before_after_held_out_eval_comparison(tmp_path: Path) -> None:
    eval_cfg = HeldOutEvalSettings(
        held_out_base_seed=10000,
        held_out_difficulties=(1, 2),
        held_out_seeds_per_diff=1,
    )
    before = await evaluate_held_out(
        HeuristicPolicy(),
        eval_cfg,
        output_dir=tmp_path / "before",
    )

    # Simulated improved policy after GRPO (mock LLM using golden fix only in test harness)
    def _dummy_llm(msgs: list[dict[str, str]]) -> str:
        _ = msgs
        return '{"tool": "submit", "args": {}}'

    after = await evaluate_held_out(
        ZeroShotReActAgent(CallableLLMBackend(_dummy_llm, model_name="after-mock")),
        eval_cfg,
        output_dir=tmp_path / "after",
    )
    md = format_before_after_comparison(before, after)
    assert "| Difficulty | Before Pass% | After Pass% |" in md
    assert "| ALL |" in md


def test_train_grpo_wiring_with_mocked_trl(tmp_path: Path) -> None:
    cfg = TrainConfig.from_yaml("configs/train/grpo_codefix_24gb.yaml")
    cfg = replace(
        cfg,
        output_dir=str(tmp_path / "grpo_run"),
        grpo=replace(cfg.grpo, max_steps=2, per_device_train_batch_size=1, num_generations=2),
        env=replace(cfg.env, train_dataset_size=2),
        eval=HeldOutEvalSettings(held_out_difficulties=(1,), held_out_seeds_per_diff=1),
    )

    fake_trainer_instance = MagicMock()
    fake_trainer_cls = MagicMock(return_value=fake_trainer_instance)
    fake_stack = {
        "datasets": SimpleNamespace(Dataset=SimpleNamespace(from_list=lambda x: x)),
        "peft": SimpleNamespace(LoraConfig=MagicMock(return_value="lora_cfg")),
        "torch": SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            cuda=SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False),
            manual_seed=lambda s: None,
        ),
        "transformers": SimpleNamespace(
            AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *a, **kw: MagicMock(pad_token=None, eos_token="<eos>")
            ),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **kw: MagicMock()),
            BitsAndBytesConfig=MagicMock(),
            TrainerCallback=object,
        ),
        "trl": SimpleNamespace(
            GRPOConfig=MagicMock(return_value="grpo_cfg"), GRPOTrainer=fake_trainer_cls
        ),
    }

    with patch("agentgym.training.grpo_trainer._require_train_stack", return_value=fake_stack):
        out_adapter = train_grpo(cfg, skip_eval=True)

    assert out_adapter == tmp_path / "grpo_run" / "final_adapter"
    fake_trainer_instance.train.assert_called_once()
    fake_trainer_instance.save_model.assert_called_once()
    assert (tmp_path / "grpo_run" / "resolved_train_config.yaml").is_file()
