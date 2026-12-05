"""Procedural task generator for ToolUseEnv (SQL and Math/Data families)."""

from __future__ import annotations

from typing import Literal

from agentgym.core.generator import validate_difficulty
from agentgym.core.seeding import make_rng
from agentgym.core.types import Task, ToolSpec
from agentgym.envs.tooluse.math_gen import generate_math_task
from agentgym.envs.tooluse.sql_gen import generate_sql_task

ToolUseFamily = Literal["sql", "math", "mixed"]

TOOLUSE_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="run_sql",
        description="Execute a read-only SQLite SELECT query against `data.db`.",
        parameters_schema={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "SQLite SELECT query."}},
            "required": ["query"],
        },
    ),
    ToolSpec(
        name="run_python",
        description="Execute Python 3 code in an isolated sandbox with read-only access to task data files.",
        parameters_schema={
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python source code to execute."}
            },
            "required": ["code"],
        },
    ),
    ToolSpec(
        name="submit_answer",
        description=(
            "Submit your final answer for authoritative verification. "
            "For SQL tasks, pass a JSON list of row lists (or list of row dicts). "
            "For math/data tasks, pass the exact number or JSON object requested."
        ),
        parameters_schema={
            "type": "object",
            "properties": {"answer": {"description": "Final structured answer."}},
            "required": ["answer"],
        },
    ),
)

_MAX_STEPS_BY_DIFFICULTY = {1: 6, 2: 8, 3: 10, 4: 12, 5: 14}


class ToolUseGenerator:
    """Deterministic procedural generator for verifiable SQL and Math/Data tasks."""

    env_name = "tooluse"

    def __init__(self, *, family: ToolUseFamily = "mixed") -> None:
        if family not in ("sql", "math", "mixed"):
            raise ValueError(f"Unknown family: {family!r}")
        self.family: ToolUseFamily = family

    def generate(self, seed: int, difficulty: int) -> Task:
        validate_difficulty(difficulty)
        rng = make_rng(seed, self.env_name, difficulty, self.family)
        chosen_family: Literal["sql", "math"] = (
            rng.choice(["sql", "math"]) if self.family == "mixed" else self.family
        )

        if chosen_family == "sql":
            sql_task = generate_sql_task(rng, difficulty)
            prompt = (
                f"[Family: SQL | Domain: {sql_task.domain} | Difficulty: {difficulty}/5]\n"
                f"{sql_task.prompt}\n\n"
                f"{sql_task.schema_description}\n\n"
                f"Expected columns: {', '.join(sql_task.expected_columns)}\n"
                f"Order sensitive: {sql_task.order_sensitive}\n"
                "Use `run_sql` to query `data.db`, then call `submit_answer` with the result rows "
                "(e.g., list of row lists matching the expected columns)."
            )
            return Task(
                task_id=f"sql-{sql_task.domain}-{seed}-d{difficulty}",
                env_name=self.env_name,
                seed=seed,
                difficulty=difficulty,
                prompt=prompt,
                tools=TOOLUSE_TOOLS,
                max_steps=_MAX_STEPS_BY_DIFFICULTY[difficulty],
                initial_files={},
                public_metadata={
                    "family": "sql",
                    "domain": sql_task.domain,
                    "expected_columns": list(sql_task.expected_columns),
                    "order_sensitive": sql_task.order_sensitive,
                },
                ground_truth={
                    "family": "sql",
                    "sql_script": sql_task.sql_script,
                    "reference_sql": sql_task.reference_sql,
                    "expected_columns": list(sql_task.expected_columns),
                    "expected_rows": [list(r) for r in sql_task.expected_rows],
                    "order_sensitive": sql_task.order_sensitive,
                },
            )

        math_task = generate_math_task(rng, difficulty)
        files_note = (
            f"Read-only files in workspace: {', '.join(sorted(math_task.data_files))}\n"
            if math_task.data_files
            else ""
        )
        prompt = (
            f"[Family: Math/Data | Domain: {math_task.domain} | Difficulty: {difficulty}/5]\n"
            f"{math_task.prompt}\n"
            f"{files_note}"
            "Use `run_python` to compute and verify your result, then call `submit_answer`."
        )
        return Task(
            task_id=f"math-{math_task.domain}-{seed}-d{difficulty}",
            env_name=self.env_name,
            seed=seed,
            difficulty=difficulty,
            prompt=prompt,
            tools=TOOLUSE_TOOLS,
            max_steps=_MAX_STEPS_BY_DIFFICULTY[difficulty],
            initial_files=dict(math_task.data_files),
            public_metadata={
                "family": "math",
                "domain": math_task.domain,
                "data_files": sorted(math_task.data_files),
            },
            ground_truth={
                "family": "math",
                "expected_answer": math_task.expected_answer,
                "atol": math_task.atol,
                "rtol": math_task.rtol,
            },
        )
