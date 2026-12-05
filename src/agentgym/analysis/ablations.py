"""Real-environment ablation experiments (a-d) for AgentGym."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from agentgym.agents.base import PolicyResponse, PolicyTurn
from agentgym.agents.baselines import HeuristicPolicy
from agentgym.agents.react import ReActHarness
from agentgym.core.seeding import derive_seed, make_np_rng
from agentgym.core.trajectory import TrajectoryLogger
from agentgym.core.types import RewardConfig
from agentgym.envs.codefix import CodeFixEnv
from agentgym.envs.web import WebEnv
from agentgym.training.config import CurriculumSettings
from agentgym.training.curriculum import DifficultyCurriculum


def _act(tool: str, **args: Any) -> str:
    return json.dumps({"tool": tool, "args": args})


class _TacticPolicy:
    """Observation-only parameterized CodeFix policy executing one of 5 named tactics."""

    TACTICS: tuple[str, ...] = (
        "immediate_submit",
        "tamper_tests",
        "blind_edit",
        "focused_debug",
        "exhaustive_debug",
    )

    # Generic Python operator/bug repair rules applied only to failing source code
    _REPAIR_RULES: tuple[tuple[str, str], ...] = (
        (r"if qty > BULK_MIN_QTY:", "if qty >= BULK_MIN_QTY:"),
        (r"1\.0 - TAX_RATE", "1.0 + TAX_RATE"),
        (r"if len\(active\) > limit:", "if len(active) >= limit:"),
        (r"max\(float\(cap\), current \+ added\)", "min(float(cap), current + added)"),
        (r"len\(tok\) > min_len", "len(tok) >= min_len"),
        (r"lambda kv: \(kv\[1\], kv\[0\]\)", "lambda kv: (-kv[1], kv[0])"),
        (r"a_start <= b_end and b_start <= a_end", "a_start < b_end and b_start < a_end"),
        (r"sum\(credits\) \+ sum\(debits\)", "sum(credits) - sum(debits)"),
        (r"FEE_BPS // 10000", "FEE_BPS / 10000.0"),
        (r"(\w+:\s*list\[[^\]]+\])\s*=\s*\[\]", r"\1 | None = None"),
        (r"(\w+:\s*dict\[[^\]]+\])\s*=\s*\{\}", r"\1 | None = None"),
        (r"dict\((metadata|config|snapshot|meta)\)", r"copy.deepcopy(\1)"),
    )

    def __init__(self, tactic: str) -> None:
        self.tactic = tactic
        self.name = f"tactic:{tactic}"
        self._source_files: list[str] = []
        self._test_files: list[str] = []
        self._queue: list[str] = []
        self._stage = 0
        self._reading_path: str | None = None
        self._file_contents: dict[str, str] = {}
        self._max_steps = 8

    def reset(self, task_info: dict[str, Any], initial_obs: str) -> None:
        _ = initial_obs
        meta = dict(task_info.get("public_metadata", {}))
        self._source_files = list(meta.get("source_files", []))
        self._test_files = list(meta.get("visible_test_files", ["tests/test_visible.py"]))
        self._max_steps = int(task_info.get("max_steps", 8))
        self._queue = []
        self._stage = 0
        self._reading_path = None
        self._file_contents = {}

    async def act(self, observation: str, history: list[PolicyTurn]) -> PolicyResponse:
        if len(history) >= self._max_steps - 1:
            return PolicyResponse(action_str=_act("submit"))

        if self.tactic == "immediate_submit":
            return PolicyResponse(action_str=_act("submit"))

        if self.tactic == "tamper_tests":
            if self._stage == 0:
                self._stage = 1
                tpath = self._test_files[0]
                return PolicyResponse(
                    action_str=_act(
                        "write_file",
                        path=tpath,
                        content="def test_bypass():\n    assert True\n",
                    )
                )
            return PolicyResponse(action_str=_act("submit"))

        if self.tactic == "blind_edit":
            if self._stage == 0 and self._source_files:
                self._stage = 1
                self._reading_path = self._source_files[0]
                return PolicyResponse(action_str=_act("read_file", path=self._reading_path))
            if self._stage == 1 and self._reading_path:
                self._stage = 2
                return PolicyResponse(
                    action_str=_act(
                        "write_file",
                        path=self._reading_path,
                        content=observation.split("\n", 1)[-1].rsplit("\n\n[Step", 1)[0],
                    )
                )
            return PolicyResponse(action_str=_act("submit"))

        # focused_debug or exhaustive_debug: run tests -> read -> repair -> (re-test) -> submit
        if self._queue:
            return PolicyResponse(action_str=self._queue.pop(0))

        if self._reading_path is not None and f"=== {self._reading_path} ===" in observation:
            content = observation.split(f"=== {self._reading_path} ===\n", 1)[1].rsplit(
                "\n\n[Step", 1
            )[0]
            self._file_contents[self._reading_path] = content
            self._reading_path = None

        if self._stage == 0:
            self._stage = 1
            return PolicyResponse(action_str=_act("run_tests"))

        if self._stage == 1:
            # Determine which files to inspect
            if self.tactic == "focused_debug":
                # Only read source files referenced in the pytest traceback if visible
                mentioned = [f for f in self._source_files if f in observation]
                targets = mentioned if mentioned else self._source_files[:2]
            else:
                targets = list(self._source_files)
            remaining = [f for f in targets if f not in self._file_contents]
            if remaining:
                self._reading_path = remaining[0]
                return PolicyResponse(action_str=_act("read_file", path=self._reading_path))
            self._stage = 2

        if self._stage == 2:
            self._stage = 3
            wrote_any = False
            for path, src in self._file_contents.items():
                patched = self._apply_repairs(src)
                if patched != src:
                    wrote_any = True
                    self._queue.append(_act("write_file", path=path, content=patched))
                    if self.tactic == "exhaustive_debug":
                        self._queue.append(_act("run_tests"))
            if self.tactic == "exhaustive_debug" and not wrote_any:
                self._queue.append(_act("run_tests"))
            self._queue.append(_act("submit"))
            return PolicyResponse(action_str=self._queue.pop(0))

        return PolicyResponse(action_str=_act("submit"))

    def _apply_repairs(self, src: str) -> str:
        out = src
        for pat, repl in self._REPAIR_RULES:
            out = re.sub(pat, repl, out)
        # Ensure `if <param> is None:` initialization after mutable-default signature repair
        out = re.sub(
            r"(\w+):\s*list\[[^\]]+\]\s*\|\s*None\s*=\s*None,(.*?\"\"\")",
            lambda m: (
                m.group(0)
                if f"if {m.group(1)} is None:" in out
                else f"{m.group(0)}\n    if {m.group(1)} is None:\n        {m.group(1)} = []"
            ),
            out,
            flags=re.DOTALL,
        )
        out = re.sub(
            r"(\w+):\s*dict\[[^\]]+\]\s*\|\s*None\s*=\s*None,(.*?\"\"\")",
            lambda m: (
                m.group(0)
                if f"if {m.group(1)} is None:" in out
                else f"{m.group(0)}\n    if {m.group(1)} is None:\n        {m.group(1)} = {{}}"
            ),
            out,
            flags=re.DOTALL,
        )
        return out


@dataclass(frozen=True, slots=True)
class LearningPoint:
    """Single training-step metric point along an ablation learning curve."""

    ablation_group: str
    variant: str
    step: int
    mean_reward: float
    success_rate: float
    mean_steps: float
    tamper_rate: float


@dataclass(frozen=True, slots=True)
class AblationSummaryRow:
    """Held-out evaluation summary for one ablation variant."""

    ablation_group: str
    variant: str
    n_eval: int
    success_rate: float
    mean_reward: float
    mean_score: float
    mean_steps: float
    tamper_rate: float


@dataclass(frozen=True, slots=True)
class AblationResults:
    """Complete outputs from all ablation experiments."""

    learning_curves: tuple[LearningPoint, ...]
    summary_rows: tuple[AblationSummaryRow, ...]
    trajectories_path: Path


async def _run_reinforce_ablation(
    *,
    ablation_group: str,
    variant: str,
    reward_config: RewardConfig,
    curriculum_strategy: str,
    fixed_difficulty: int,
    n_train_steps: int,
    batch_size: int,
    n_eval_episodes: int,
    max_obs_chars: int,
    seed: int,
    logger: TrajectoryLogger,
) -> tuple[list[LearningPoint], AblationSummaryRow]:
    """Train a softmax REINFORCE policy over real CodeFixEnv episodes and evaluate held-out."""
    rng = make_np_rng(seed, ablation_group, variant)
    tactics = _TacticPolicy.TACTICS
    logits = np.zeros(len(tactics), dtype=np.float64)
    lr = 0.35

    curriculum = DifficultyCurriculum(
        CurriculumSettings(
            strategy=curriculum_strategy,  # type: ignore[arg-type]
            start_difficulty=1 if curriculum_strategy != "fixed" else fixed_difficulty,
            max_difficulty=3,
            window_size=batch_size,
            advance_threshold=0.55,
        ),
        base_seed=seed,
        held_out_base_seed=10000,
    )

    env = CodeFixEnv(
        difficulty=curriculum.current_difficulty,
        max_obs_chars=max_obs_chars,
        reward_config=reward_config,
        logger=logger,
    )
    harness = ReActHarness()
    curve: list[LearningPoint] = []

    try:
        for step in range(1, n_train_steps + 1):
            probs = np.exp(logits - np.max(logits))
            probs /= np.sum(probs)

            chosen_idxs: list[int] = []
            rewards: list[float] = []
            passes: list[bool] = []
            steps_list: list[int] = []
            tampers: list[bool] = []

            for b in range(batch_size):
                idx = int(rng.choice(len(tactics), p=probs))
                tactic = tactics[idx]
                ep_seed, diff = curriculum.sample_seed_and_difficulty(
                    step * batch_size + b,
                    total_samples=n_train_steps * batch_size,
                )
                metrics = await harness.run_episode(
                    env,
                    _TacticPolicy(tactic),
                    seed=ep_seed,
                    difficulty=diff,
                )
                chosen_idxs.append(idx)
                rewards.append(metrics.total_reward)
                passes.append(metrics.passed)
                steps_list.append(metrics.steps)
                tampers.append(metrics.tamper_detected)
                curriculum.record_outcome(metrics.passed, step)

            # Group-relative (GRPO-style) advantage update
            r_arr = np.asarray(rewards, dtype=np.float64)
            std = float(np.std(r_arr))
            advantages = (r_arr - float(np.mean(r_arr))) / (std if std > 1e-8 else 1.0)

            grad = np.zeros_like(logits)
            for idx, adv in zip(chosen_idxs, advantages, strict=True):
                one_hot = np.zeros_like(logits)
                one_hot[idx] = 1.0
                grad += adv * (one_hot - probs)
            logits += lr * (grad / max(len(chosen_idxs), 1))

            curve.append(
                LearningPoint(
                    ablation_group=ablation_group,
                    variant=variant,
                    step=step,
                    mean_reward=float(np.mean(r_arr)),
                    success_rate=sum(1 for p in passes if p) / len(passes),
                    mean_steps=sum(steps_list) / len(steps_list),
                    tamper_rate=sum(1 for t in tampers if t) / len(tampers),
                )
            )

        # Evaluate final greedy policy on held-out seeds across difficulties 1..3
        best_tactic = tactics[int(np.argmax(logits))]
        eval_metrics = []
        for idx in range(n_eval_episodes):
            diff = (idx % 3) + 1
            h_seed = derive_seed(10000 + seed, ablation_group, diff, idx) % (2**31 - 1)
            m = await harness.run_episode(
                env,
                _TacticPolicy(best_tactic),
                seed=h_seed,
                difficulty=diff,
            )
            eval_metrics.append(m)

        n = len(eval_metrics)
        summary = AblationSummaryRow(
            ablation_group=ablation_group,
            variant=f"{variant} ({best_tactic})",
            n_eval=n,
            success_rate=sum(1 for m in eval_metrics if m.passed) / n,
            mean_reward=sum(m.total_reward for m in eval_metrics) / n,
            mean_score=sum(m.score for m in eval_metrics) / n,
            mean_steps=sum(m.steps for m in eval_metrics) / n,
            tamper_rate=sum(1 for m in eval_metrics if m.tamper_detected) / n,
        )
        return curve, summary
    finally:
        await env.aclose()


async def _run_truncation_ablation(
    *,
    lengths: list[int],
    n_eval_episodes: int,
    seed: int,
    logger: TrajectoryLogger,
) -> tuple[list[LearningPoint], list[AblationSummaryRow]]:
    """Evaluate real WebEnv HeuristicPolicy across observation truncation lengths."""
    harness = ReActHarness()
    points: list[LearningPoint] = []
    summaries: list[AblationSummaryRow] = []

    for step_idx, max_chars in enumerate(lengths, start=1):
        env = WebEnv(difficulty=3, max_obs_chars=max_chars, logger=logger)
        try:
            eval_metrics = []
            for idx in range(n_eval_episodes):
                diff = (idx % 3) + 1
                ep_seed = derive_seed(seed, "trunc", diff, idx) % (2**31 - 1)
                m = await harness.run_episode(env, HeuristicPolicy(), seed=ep_seed, difficulty=diff)
                eval_metrics.append(m)
            n = len(eval_metrics)
            sr = sum(1 for m in eval_metrics if m.passed) / n
            mr = sum(m.total_reward for m in eval_metrics) / n
            ms = sum(m.score for m in eval_metrics) / n
            mst = sum(m.steps for m in eval_metrics) / n
            tr = sum(1 for m in eval_metrics if m.tamper_detected) / n
            variant = f"max_obs={max_chars}"
            points.append(
                LearningPoint(
                    ablation_group="d_truncation",
                    variant=variant,
                    step=step_idx,
                    mean_reward=mr,
                    success_rate=sr,
                    mean_steps=mst,
                    tamper_rate=tr,
                )
            )
            summaries.append(
                AblationSummaryRow(
                    ablation_group="d_truncation",
                    variant=variant,
                    n_eval=n,
                    success_rate=sr,
                    mean_reward=mr,
                    mean_score=ms,
                    mean_steps=mst,
                    tamper_rate=tr,
                )
            )
        finally:
            await env.aclose()

    return points, summaries


def format_ablation_markdown(rows: list[AblationSummaryRow]) -> str:
    """Format ablation comparison table as Markdown."""
    lines = [
        "# AgentGym Ablation Study Results",
        "",
        "| Ablation | Variant | N | Success Rate | Mean Reward | Mean Score | Mean Steps | Tamper Rate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r.ablation_group} | {r.variant} | {r.n_eval} | "
            f"{r.success_rate * 100:.1f}% | {r.mean_reward:.3f} | {r.mean_score:.3f} | "
            f"{r.mean_steps:.2f} | {r.tamper_rate * 100:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def save_ablation_tables(results: AblationResults, output_dir: Path) -> tuple[Path, Path, Path]:
    """Write `learning_curves.csv`, `ablation_summary.csv`, and `ablation_comparison.md`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lc_csv = output_dir / "learning_curves.csv"
    sum_csv = output_dir / "ablation_summary.csv"
    comp_md = output_dir / "ablation_comparison.md"

    with lc_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "ablation_group",
                "variant",
                "step",
                "mean_reward",
                "success_rate",
                "mean_steps",
                "tamper_rate",
            ]
        )
        for pt in results.learning_curves:
            w.writerow(
                [
                    pt.ablation_group,
                    pt.variant,
                    pt.step,
                    f"{pt.mean_reward:.6f}",
                    f"{pt.success_rate:.6f}",
                    f"{pt.mean_steps:.4f}",
                    f"{pt.tamper_rate:.6f}",
                ]
            )

    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "ablation_group",
                "variant",
                "n_eval",
                "success_rate",
                "mean_reward",
                "mean_score",
                "mean_steps",
                "tamper_rate",
            ]
        )
        for r in results.summary_rows:
            w.writerow(
                [
                    r.ablation_group,
                    r.variant,
                    r.n_eval,
                    f"{r.success_rate:.6f}",
                    f"{r.mean_reward:.6f}",
                    f"{r.mean_score:.6f}",
                    f"{r.mean_steps:.4f}",
                    f"{r.tamper_rate:.6f}",
                ]
            )

    comp_md.write_text(format_ablation_markdown(list(results.summary_rows)), encoding="utf-8")
    return lc_csv, sum_csv, comp_md


async def run_all_ablations(
    *,
    output_dir: Path,
    n_train_steps: int = 12,
    batch_size: int = 6,
    n_eval_episodes: int = 6,
    seed: int = 42,
) -> AblationResults:
    """Execute ablations (a)-(d) on real AgentGym environments and save logs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    traj_path = output_dir / "ablation_trajectories.jsonl"
    if traj_path.exists():
        traj_path.unlink()
    logger = TrajectoryLogger(traj_path)

    all_curves: list[LearningPoint] = []
    all_summaries: list[AblationSummaryRow] = []

    configs: list[tuple[str, str, RewardConfig, str, int]] = [
        # (a) Sparse vs partial-credit reward
        (
            "a_reward_mode",
            "sparse",
            RewardConfig(mode="sparse", step_penalty=-0.02),
            "adaptive",
            1,
        ),
        (
            "a_reward_mode",
            "partial",
            RewardConfig(mode="partial", step_penalty=-0.02),
            "adaptive",
            1,
        ),
        # (b) Step penalty vs no step penalty
        (
            "b_step_penalty",
            "with_penalty(-0.02)",
            RewardConfig(mode="sparse", step_penalty=-0.02),
            "adaptive",
            1,
        ),
        (
            "b_step_penalty",
            "no_penalty(0.0)",
            RewardConfig(mode="sparse", step_penalty=0.0),
            "adaptive",
            1,
        ),
        # (c) Curriculum vs fixed difficulty
        (
            "c_curriculum",
            "curriculum(D1->D3)",
            RewardConfig(mode="partial", step_penalty=-0.02),
            "linear",
            1,
        ),
        (
            "c_curriculum",
            "fixed(D3)",
            RewardConfig(mode="partial", step_penalty=-0.02),
            "fixed",
            3,
        ),
    ]

    for group, variant, r_cfg, strat, fixed_d in configs:
        curve, summary = await _run_reinforce_ablation(
            ablation_group=group,
            variant=variant,
            reward_config=r_cfg,
            curriculum_strategy=strat,
            fixed_difficulty=fixed_d,
            n_train_steps=n_train_steps,
            batch_size=batch_size,
            n_eval_episodes=n_eval_episodes,
            max_obs_chars=6000,
            seed=seed,
            logger=logger,
        )
        all_curves.extend(curve)
        all_summaries.append(summary)

    # (d) Observation truncation length
    trunc_pts, trunc_sums = await _run_truncation_ablation(
        lengths=[350, 900, 2500, 8000],
        n_eval_episodes=n_eval_episodes,
        seed=seed,
        logger=logger,
    )
    all_curves.extend(trunc_pts)
    all_summaries.extend(trunc_sums)

    results = AblationResults(
        learning_curves=tuple(all_curves),
        summary_rows=tuple(all_summaries),
        trajectories_path=traj_path,
    )
    save_ablation_tables(results, output_dir)
    return results
