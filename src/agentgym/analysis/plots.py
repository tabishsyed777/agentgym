"""Learning curve and ablation plotting utilities."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agentgym.analysis.ablations import AblationResults, LearningPoint


def plot_ablation_curves(results: AblationResults, output_path: Path) -> Path:
    """Render a 2x2 PNG figure for ablations (a)-(d)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, dict[str, list[LearningPoint]]] = defaultdict(lambda: defaultdict(list))
    for pt in results.learning_curves:
        grouped[pt.ablation_group][pt.variant].append(pt)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    titles = {
        "a_reward_mode": "(a) Sparse vs. Partial-Credit Reward",
        "b_step_penalty": "(b) With vs. Without Step Penalty (Mean Steps)",
        "c_curriculum": "(c) Curriculum vs. Fixed Difficulty",
        "d_truncation": "(d) Observation Truncation Length (WebEnv)",
    }

    panel_order = ["a_reward_mode", "b_step_penalty", "c_curriculum", "d_truncation"]
    for ax, key in zip(axes.flat, panel_order, strict=True):
        variants = grouped.get(key, {})
        ax.set_title(titles[key], fontsize=11, fontweight="bold")
        if key == "d_truncation":
            xs: list[str] = []
            ys: list[float] = []
            for var_name, pts in variants.items():
                xs.append(var_name.replace("max_obs=", ""))
                ys.append(pts[0].success_rate * 100.0)
            ax.bar(xs, ys, color="#3b82f6")
            ax.set_xlabel("max_obs_chars")
            ax.set_ylabel("Success Rate (%)")
            ax.set_ylim(0, 105)
        elif key == "b_step_penalty":
            for var_name, pts in variants.items():
                pts_s = sorted(pts, key=lambda p: p.step)
                ax.plot(
                    [p.step for p in pts_s],
                    [p.mean_steps for p in pts_s],
                    marker="o",
                    label=var_name,
                )
            ax.set_xlabel("Training Step")
            ax.set_ylabel("Mean Steps / Episode")
            ax.legend(fontsize=9)
        else:
            for var_name, pts in variants.items():
                pts_s = sorted(pts, key=lambda p: p.step)
                ax.plot(
                    [p.step for p in pts_s],
                    [p.mean_reward for p in pts_s],
                    marker="o",
                    label=var_name,
                )
            ax.set_xlabel("Training Step")
            ax.set_ylabel("Mean Episode Reward")
            ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    fig.suptitle("AgentGym RL Ablation Study", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
