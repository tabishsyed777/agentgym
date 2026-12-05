"""Ablation experiments, learning-curve plots, and reward-hacking audits."""

from agentgym.analysis.ablations import (
    AblationResults,
    AblationSummaryRow,
    LearningPoint,
    format_ablation_markdown,
    run_all_ablations,
    save_ablation_tables,
)
from agentgym.analysis.audit import (
    AuditCategory,
    AuditFinding,
    AuditReport,
    RewardHackingAuditor,
    format_audit_markdown,
)
from agentgym.analysis.plots import plot_ablation_curves

__all__ = [
    "AblationResults",
    "AblationSummaryRow",
    "AuditCategory",
    "AuditFinding",
    "AuditReport",
    "LearningPoint",
    "RewardHackingAuditor",
    "format_ablation_markdown",
    "format_audit_markdown",
    "plot_ablation_curves",
    "run_all_ablations",
    "save_ablation_tables",
]
