"""Isolated execution sandboxes: Docker primary with subprocess fallback."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

from agentgym.core.types import ExecResult

logger = logging.getLogger(__name__)


class SandboxPathError(ValueError):
    """Raised when a file access attempts to escape the sandbox root."""


@runtime_checkable
class Sandbox(Protocol):
    """Protocol for isolated command & file execution workspaces."""

    async def start(self, workdir: Path, read_only_paths: tuple[str, ...] = ()) -> None:
        """Bind the sandbox to `workdir` and enforce isolation settings."""
        ...

    async def exec(
        self,
        command: str | list[str],
        *,
        timeout_s: float = 10.0,
        memory_mb: int = 512,
    ) -> ExecResult:
        """Execute `command` inside the sandbox with timeout & memory limits."""
        ...

    async def read_file(self, rel_path: str) -> str:
        """Read a UTF-8 file relative to the sandbox workspace."""
        ...

    async def write_file(self, rel_path: str, content: str) -> None:
        """Write a UTF-8 file relative to the sandbox workspace."""
        ...

    async def export_tree(self, dest_dir: Path) -> None:
        """Copy workspace contents out to `dest_dir` on the host."""
        ...

    async def cleanup(self) -> None:
        """Release container/process/permission resources."""
        ...


def _resolve_safe_path(root: Path, rel_path: str) -> Path:
    """Resolve `rel_path` under `root`, blocking path traversal and symlink escapes."""
    if not rel_path or Path(rel_path).is_absolute():
        raise SandboxPathError(f"Path must be relative to workspace: {rel_path!r}")
    root_resolved = root.resolve()
    target = (root_resolved / rel_path).resolve()
    if not target.is_relative_to(root_resolved):
        raise SandboxPathError(f"Path escapes sandbox root: {rel_path!r}")
    return target


def is_docker_available(timeout_s: float = 2.0) -> bool:
    """Return True if the `docker` CLI is present and the daemon responds."""
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False
    try:
        proc = subprocess.run(
            [docker_bin, "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _make_rlimit_preexec(timeout_s: float, memory_mb: int) -> object:
    """Build a POSIX preexec_fn applying CPU, open-file, and memory limits."""
    cpu_limit = max(1, int(timeout_s) + 1)
    mem_bytes = max(64, memory_mb) * 1024 * 1024

    def _apply_limits() -> None:
        with contextlib.suppress(OSError, ValueError):
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
        with contextlib.suppress(OSError, ValueError):
            resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
        # macOS dyld/virtual-memory layout often exceeds tight RLIMIT_AS caps at startup.
        if sys.platform != "darwin":
            with contextlib.suppress(OSError, ValueError):
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))

    return _apply_limits


class SubprocessSandbox:
    """Subprocess-based fallback sandbox with timeouts, scrubbed env, and rlimits.

    Limitations vs. DockerSandbox: shares host kernel/filesystem namespace and cannot
    enforce kernel-level network isolation on macOS/unprivileged POSIX without Docker.
    """

    def __init__(self, *, python_executable: str | None = None) -> None:
        self._python_executable = python_executable or sys.executable
        self._workdir: Path | None = None
        self._ro_paths: list[Path] = []

    @property
    def workdir(self) -> Path:
        if self._workdir is None:
            raise RuntimeError("SubprocessSandbox has not been started.")
        return self._workdir

    async def start(self, workdir: Path, read_only_paths: tuple[str, ...] = ()) -> None:
        self._workdir = workdir.resolve()
        self._workdir.mkdir(parents=True, exist_ok=True)
        self._ro_paths = []
        for rel in read_only_paths:
            target = _resolve_safe_path(self._workdir, rel)
            if target.exists():
                target.chmod(0o444)
                self._ro_paths.append(target)

    async def exec(
        self,
        command: str | list[str],
        *,
        timeout_s: float = 10.0,
        memory_mb: int = 512,
    ) -> ExecResult:
        wd = self.workdir
        env_bin_dir = str(Path(self._python_executable).parent)
        safe_path = f"{env_bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}"
        tmp_dir = wd / ".sandbox_tmp"
        tmp_dir.mkdir(exist_ok=True)

        env = {
            "PATH": safe_path,
            "HOME": str(wd),
            "TMPDIR": str(tmp_dir),
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            # Defense-in-depth proxy block for standard HTTP clients
            "HTTP_PROXY": "http://127.0.0.1:0",
            "HTTPS_PROXY": "http://127.0.0.1:0",
            "ALL_PROXY": "socks5://127.0.0.1:0",
            "NO_PROXY": "",
        }

        preexec = _make_rlimit_preexec(timeout_s, memory_mb)
        t0 = time.perf_counter()

        if isinstance(command, str):
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=wd,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
                preexec_fn=preexec,  # type: ignore[arg-type]
            )
        else:
            proc = await asyncio.create_subprocess_exec(
                *command,
                cwd=wd,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
                preexec_fn=preexec,  # type: ignore[arg-type]
            )

        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
            exit_code = proc.returncode if proc.returncode is not None else -1
        except TimeoutError:
            timed_out = True
            with contextlib.suppress(ProcessLookupError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=2.0)
            except TimeoutError:
                stdout_b, stderr_b = b"", b""
            exit_code = -1

        duration_ms = (time.perf_counter() - t0) * 1000.0
        return ExecResult(
            exit_code=exit_code,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            duration_ms=duration_ms,
        )

    async def read_file(self, rel_path: str) -> str:
        target = _resolve_safe_path(self.workdir, rel_path)
        return target.read_text(encoding="utf-8")

    async def write_file(self, rel_path: str, content: str) -> None:
        target = _resolve_safe_path(self.workdir, rel_path)
        if target in self._ro_paths:
            raise PermissionError(f"Cannot write read-only path: {rel_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    async def export_tree(self, dest_dir: Path) -> None:
        dest_resolved = dest_dir.resolve()
        dest_resolved.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            self.workdir,
            dest_resolved,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".sandbox_tmp", "__pycache__", ".pytest_cache"),
        )

    async def cleanup(self) -> None:
        for ro in self._ro_paths:
            with contextlib.suppress(OSError):
                ro.chmod(0o644)
        self._ro_paths.clear()
        self._workdir = None


class DockerSandbox:
    """Docker-isolated sandbox enforcing `--network=none`, memory/CPU/PID caps, and timeouts."""

    def __init__(
        self,
        *,
        image: str = "agentgym:latest",
        memory_mb: int = 512,
        cpus: float = 1.0,
        pids_limit: int = 128,
    ) -> None:
        self.image = image
        self.memory_mb = memory_mb
        self.cpus = cpus
        self.pids_limit = pids_limit
        self._workdir: Path | None = None
        self._container_id: str | None = None
        self._ro_paths: set[Path] = set()

    @property
    def workdir(self) -> Path:
        if self._workdir is None:
            raise RuntimeError("DockerSandbox has not been started.")
        return self._workdir

    async def start(self, workdir: Path, read_only_paths: tuple[str, ...] = ()) -> None:
        self._workdir = workdir.resolve()
        self._workdir.mkdir(parents=True, exist_ok=True)
        self._ro_paths = set()

        cmd = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--network=none",
            f"--memory={self.memory_mb}m",
            f"--memory-swap={self.memory_mb}m",
            f"--cpus={self.cpus}",
            f"--pids-limit={self.pids_limit}",
            "--security-opt=no-new-privileges",
            "--cap-drop=ALL",
            "-v",
            f"{self._workdir}:/workspace:rw",
            "-w",
            "/workspace",
        ]
        for rel in read_only_paths:
            host_path = _resolve_safe_path(self._workdir, rel)
            self._ro_paths.add(host_path)
            cmd.extend(["-v", f"{host_path}:/workspace/{rel}:ro"])

        cmd.extend([self.image, "sleep", "infinity"])

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await proc.communicate()
        if proc.returncode != 0:
            err = stderr_b.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Failed to start DockerSandbox ({self.image}): {err}")
        self._container_id = stdout_b.decode("utf-8", errors="replace").strip()

    async def exec(
        self,
        command: str | list[str],
        *,
        timeout_s: float = 10.0,
        memory_mb: int = 512,
    ) -> ExecResult:
        if not self._container_id:
            raise RuntimeError("DockerSandbox container is not running.")
        _ = memory_mb  # Enforced at container cgroup level on start()

        docker_cmd = ["docker", "exec", "-w", "/workspace", self._container_id]
        if isinstance(command, str):
            docker_cmd.extend(["sh", "-lc", command])
        else:
            docker_cmd.extend(command)

        t0 = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(
            *docker_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
            exit_code = proc.returncode if proc.returncode is not None else -1
        except TimeoutError:
            timed_out = True
            proc.kill()
            with contextlib.suppress(TimeoutError):
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=2.0)
            if "stdout_b" not in locals():
                stdout_b, stderr_b = b"", b""
            exit_code = -1

        duration_ms = (time.perf_counter() - t0) * 1000.0
        return ExecResult(
            exit_code=exit_code,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            duration_ms=duration_ms,
        )

    async def read_file(self, rel_path: str) -> str:
        target = _resolve_safe_path(self.workdir, rel_path)
        return target.read_text(encoding="utf-8")

    async def write_file(self, rel_path: str, content: str) -> None:
        target = _resolve_safe_path(self.workdir, rel_path)
        if target in self._ro_paths:
            raise PermissionError(f"Cannot write read-only path: {rel_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    async def export_tree(self, dest_dir: Path) -> None:
        dest_resolved = dest_dir.resolve()
        dest_resolved.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            self.workdir,
            dest_resolved,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
        )

    async def cleanup(self) -> None:
        if self._container_id:
            proc = await asyncio.create_subprocess_exec(
                "docker",
                "rm",
                "-f",
                self._container_id,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await proc.communicate()
            self._container_id = None
        self._ro_paths.clear()
        self._workdir = None


def create_sandbox(
    *,
    prefer_docker: bool = True,
    image: str = "agentgym:latest",
    memory_mb: int = 512,
    cpus: float = 1.0,
) -> Sandbox:
    """Create a DockerSandbox when available, otherwise fall back to SubprocessSandbox."""
    if prefer_docker and is_docker_available():
        return DockerSandbox(image=image, memory_mb=memory_mb, cpus=cpus)
    if prefer_docker:
        logger.warning("Docker daemon unavailable; falling back to SubprocessSandbox.")
    return SubprocessSandbox()
