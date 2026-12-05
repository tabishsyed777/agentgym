"""ToolUseEnv: verifiable SQL and Python data-analysis RL environment."""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentgym.core.env import BaseAgentEnv
from agentgym.core.sandbox import DockerSandbox, Sandbox, create_sandbox
from agentgym.core.trajectory import TrajectoryLogger
from agentgym.core.types import RewardConfig, Task, ToolCall
from agentgym.envs.tooluse.generator import ToolUseFamily, ToolUseGenerator
from agentgym.envs.tooluse.verifier import ToolUseVerifier

_ALLOWED_SQLITE_ACTIONS: frozenset[int] = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
)


def _sqlite_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    dbname: str | None,
    source: str | None,
) -> int:
    _ = arg1, arg2, dbname, source
    if action in _ALLOWED_SQLITE_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class ToolUseEnv(BaseAgentEnv):
    """RL environment for verifiable SQL querying and Python quantitative reasoning."""

    def __init__(
        self,
        *,
        difficulty: int = 1,
        family: ToolUseFamily = "mixed",
        max_steps: int | None = None,
        max_obs_chars: int = 8000,
        reward_config: RewardConfig | None = None,
        logger: TrajectoryLogger | None = None,
        sandbox_factory: Callable[[], Sandbox] | None = None,
        prefer_docker: bool = False,
        command_timeout_s: float = 10.0,
        sql_timeout_s: float = 3.0,
        render_mode: str | None = None,
    ) -> None:
        factory = sandbox_factory or (lambda: create_sandbox(prefer_docker=prefer_docker))
        generator = ToolUseGenerator(family=family)
        verifier = ToolUseVerifier()
        super().__init__(
            generator=generator,
            verifier=verifier,
            difficulty=difficulty,
            max_steps=max_steps,
            max_obs_chars=max_obs_chars,
            reward_config=reward_config,
            logger=logger,
            sandbox_factory=factory,
            verify_on_truncate=False,
            render_mode=render_mode,
        )
        self._sandbox_factory_resolved = factory
        self.command_timeout_s = command_timeout_s
        self.sql_timeout_s = sql_timeout_s
        self._sandbox: Sandbox | None = None
        self._workdir: Path | None = None
        self._db_path: Path | None = None
        self._submitted_answer: Any = None

    async def _setup_episode(self, task: Task) -> str:
        workdir = Path(tempfile.mkdtemp(prefix="agentgym_tooluse_work_"))
        ro_paths: list[str] = []

        for rel_path, content in task.initial_files.items():
            dest = workdir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
            ro_paths.append(rel_path)

        self._db_path = None
        if task.ground_truth.get("family") == "sql":
            db_path = workdir / "data.db"
            conn = sqlite3.connect(db_path)
            try:
                conn.executescript(task.ground_truth["sql_script"])
                conn.commit()
            finally:
                conn.close()
            self._db_path = db_path
            ro_paths.append("data.db")

        sandbox = self._sandbox_factory_resolved()
        await sandbox.start(workdir, read_only_paths=tuple(ro_paths))
        self._workdir = workdir
        self._sandbox = sandbox
        self._submitted_answer = None

        if ro_paths:
            return "Read-only workspace files:\n" + "\n".join(f"- {p}" for p in sorted(ro_paths))
        return "Python sandbox ready."

    def _run_readonly_sql(self, query: str) -> str:
        if self._db_path is None or not self._db_path.exists():
            return "run_sql error: No SQLite database attached to this task; use run_python."
        if not query.strip():
            return "run_sql error: Query must be non-empty."

        deadline = time.monotonic() + self.sql_timeout_s
        conn = sqlite3.connect(f"file:{self._db_path}?mode=ro", uri=True)
        try:
            conn.set_authorizer(_sqlite_authorizer)
            conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 5000)
            cur = conn.execute(query)
            cols = [d[0] for d in (cur.description or ())]
            rows = cur.fetchall()
            total_rows = len(rows)
            preview = [list(r) for r in rows[:50]]
            payload = {
                "columns": cols,
                "row_count": total_rows,
                "rows": preview,
                "truncated_preview": total_rows > 50,
            }
            return json.dumps(payload, indent=2)
        except sqlite3.OperationalError as exc:
            if "interrupted" in str(exc).lower():
                return f"run_sql error: Query timed out after {self.sql_timeout_s:.1f}s."
            return f"run_sql error: {exc}"
        except sqlite3.DatabaseError as exc:
            return f"run_sql error: {exc}"
        finally:
            conn.close()

    async def _execute_tool(self, call: ToolCall, task: Task) -> tuple[str, bool]:
        if call.tool == "run_sql":
            query = str(call.args["query"])
            return self._run_readonly_sql(query), False

        if call.tool == "run_python":
            if self._sandbox is None:
                raise RuntimeError("ToolUseEnv sandbox is not active.")
            code = str(call.args["code"])
            py_exe = "python" if isinstance(self._sandbox, DockerSandbox) else sys.executable
            res = await self._sandbox.exec(
                [py_exe, "-c", code],
                timeout_s=self.command_timeout_s,
            )
            status = "TIMED OUT" if res.timed_out else f"exit_code={res.exit_code}"
            stderr_block = f"\n[stderr]\n{res.stderr}" if res.stderr else ""
            return f"run_python ({status}):\n{res.stdout}{stderr_block}", False

        if call.tool == "submit_answer":
            self._submitted_answer = call.args.get("answer")
            return "Submitted answer for verification.", True

        raise ValueError(f"Unsupported tool: {call.tool!r}")

    async def _export_verification_state(self, task: Task) -> Any:
        return {"submitted_answer": self._submitted_answer}

    async def _teardown_episode(self) -> None:
        if self._sandbox is not None:
            await self._sandbox.cleanup()
            self._sandbox = None
        if self._workdir is not None:
            shutil.rmtree(self._workdir, ignore_errors=True)
            self._workdir = None
        self._db_path = None
        self._submitted_answer = None
