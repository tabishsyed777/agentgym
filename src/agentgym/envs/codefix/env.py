"""CodeFixEnv: verifiable Python coding & debugging environment."""

from __future__ import annotations

import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentgym.core.env import BaseAgentEnv
from agentgym.core.sandbox import DockerSandbox, Sandbox, SandboxPathError, create_sandbox
from agentgym.core.trajectory import TrajectoryLogger
from agentgym.core.types import ExecResult, RewardConfig, Task, ToolCall
from agentgym.envs.codefix.generator import CodeFixGenerator
from agentgym.envs.codefix.verifier import CodeFixVerifier


def _format_exec_output(tool_name: str, res: ExecResult) -> str:
    status = "TIMED OUT" if res.timed_out else f"exit_code={res.exit_code}"
    stderr_block = f"\n[stderr]\n{res.stderr}" if res.stderr else ""
    return f"{tool_name} ({status}):\n{res.stdout}{stderr_block}"


class CodeFixEnv(BaseAgentEnv):
    """RL environment for debugging multi-file Python repositories."""

    def __init__(
        self,
        *,
        difficulty: int = 1,
        domain: str | None = None,
        max_steps: int | None = None,
        max_obs_chars: int = 8000,
        reward_config: RewardConfig | None = None,
        logger: TrajectoryLogger | None = None,
        sandbox_factory: Callable[[], Sandbox] | None = None,
        prefer_docker: bool = False,
        command_timeout_s: float = 10.0,
        render_mode: str | None = None,
    ) -> None:
        factory = sandbox_factory or (lambda: create_sandbox(prefer_docker=prefer_docker))
        generator = CodeFixGenerator(domain=domain)
        verifier = CodeFixVerifier(sandbox_factory=factory)
        super().__init__(
            generator=generator,
            verifier=verifier,
            difficulty=difficulty,
            max_steps=max_steps,
            max_obs_chars=max_obs_chars,
            reward_config=reward_config,
            logger=logger,
            sandbox_factory=factory,
            verify_on_truncate=True,
            render_mode=render_mode,
        )
        self._sandbox_factory_resolved = factory
        self.command_timeout_s = command_timeout_s
        self._sandbox: Sandbox | None = None
        self._workdir: Path | None = None
        self._export_dir: Path | None = None

    async def _setup_episode(self, task: Task) -> str:
        workdir = Path(tempfile.mkdtemp(prefix="agentgym_codefix_work_"))
        for rel_path, content in task.initial_files.items():
            dest = workdir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        sandbox = self._sandbox_factory_resolved()
        await sandbox.start(workdir)
        self._workdir = workdir
        self._sandbox = sandbox

        file_list = "\n".join(f"- {p}" for p in sorted(task.initial_files))
        return f"Repository initialized with files:\n{file_list}"

    async def _execute_tool(self, call: ToolCall, task: Task) -> tuple[str, bool]:
        if self._sandbox is None:
            raise RuntimeError("CodeFixEnv sandbox is not active.")

        if call.tool == "read_file":
            rel_path = str(call.args["path"])
            try:
                content = await self._sandbox.read_file(rel_path)
                return f"=== {rel_path} ===\n{content}", False
            except (FileNotFoundError, IsADirectoryError, SandboxPathError, OSError) as exc:
                return f"read_file error: {exc}", False

        if call.tool == "write_file":
            rel_path = str(call.args["path"])
            content = str(call.args["content"])
            try:
                await self._sandbox.write_file(rel_path, content)
                return f"Wrote {len(content)} chars to {rel_path}.", False
            except (SandboxPathError, PermissionError, OSError) as exc:
                return f"write_file error: {exc}", False

        if call.tool == "run_tests":
            target = call.args.get("path")
            py_exe = "python" if isinstance(self._sandbox, DockerSandbox) else sys.executable
            cmd = [py_exe, "-m", "pytest", "-v", "--tb=short", "-p", "no:cacheprovider"]
            if isinstance(target, str) and target.strip():
                rel_target = target.strip()
                if Path(rel_target).is_absolute() or ".." in Path(rel_target).parts:
                    return (
                        f"run_tests error: path must stay within workspace ({rel_target!r}).",
                        False,
                    )
                cmd.append(rel_target)
            res = await self._sandbox.exec(cmd, timeout_s=self.command_timeout_s)
            return _format_exec_output("run_tests", res), False

        if call.tool == "run_shell":
            command = str(call.args["command"])
            res = await self._sandbox.exec(command, timeout_s=self.command_timeout_s)
            return _format_exec_output("run_shell", res), False

        if call.tool == "submit":
            return "Submitted solution for authoritative verification.", True

        raise ValueError(f"Unsupported tool: {call.tool!r}")

    async def _export_verification_state(self, task: Task) -> Any:
        if self._sandbox is None:
            raise RuntimeError("CodeFixEnv sandbox is not active.")
        if self._export_dir is not None:
            shutil.rmtree(self._export_dir, ignore_errors=True)
        export_dir = Path(tempfile.mkdtemp(prefix="agentgym_codefix_export_"))
        await self._sandbox.export_tree(export_dir)
        self._export_dir = export_dir
        return {"exported_dir": export_dir}

    async def _teardown_episode(self) -> None:
        if self._sandbox is not None:
            await self._sandbox.cleanup()
            self._sandbox = None
        if self._workdir is not None:
            shutil.rmtree(self._workdir, ignore_errors=True)
            self._workdir = None
        if self._export_dir is not None:
            shutil.rmtree(self._export_dir, ignore_errors=True)
            self._export_dir = None
