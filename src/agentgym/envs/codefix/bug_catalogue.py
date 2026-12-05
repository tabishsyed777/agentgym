"""Bug catalogue definitions and deterministic injection helpers for CodeFixEnv."""

from __future__ import annotations

from dataclasses import dataclass

BUG_CATEGORIES: tuple[str, ...] = (
    "off_by_one",
    "wrong_operator",
    "mutable_default_arg",
    "missing_edge_case",
    "wrong_import",
    "shallow_copy_mutation",
    "integer_division",
)


@dataclass(frozen=True, slots=True)
class BugInjection:
    """A single reversible bug injection into a generated Python module."""

    bug_id: str
    category: str
    file_rel: str
    fixed_snippet: str
    buggy_snippet: str
    min_difficulty: int
    description: str

    def __post_init__(self) -> None:
        if self.category not in BUG_CATEGORIES:
            raise ValueError(f"Unknown bug category: {self.category!r}")
        if not 1 <= self.min_difficulty <= 5:
            raise ValueError(f"min_difficulty must be in 1..5, got {self.min_difficulty}")
        if self.fixed_snippet == self.buggy_snippet:
            raise ValueError(f"BugInjection {self.bug_id!r} must modify code.")


def apply_bug_injections(
    golden_files: dict[str, str],
    injections: tuple[BugInjection, ...],
) -> dict[str, str]:
    """Apply a sequence of BugInjections onto golden source files.

    Raises RuntimeError if any target snippet is missing or ambiguous, guaranteeing
    no silent no-op bug injections.
    """
    mutated = dict(golden_files)
    for inj in injections:
        if inj.file_rel not in mutated:
            raise RuntimeError(f"Target file {inj.file_rel!r} missing for bug {inj.bug_id!r}")
        src = mutated[inj.file_rel]
        count = src.count(inj.fixed_snippet)
        if count != 1:
            raise RuntimeError(
                f"Expected exactly 1 match for bug {inj.bug_id!r} in {inj.file_rel!r}, found {count}"
            )
        mutated[inj.file_rel] = src.replace(inj.fixed_snippet, inj.buggy_snippet, 1)
    return mutated
