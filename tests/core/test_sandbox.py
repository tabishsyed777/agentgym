"""Tests for SubprocessSandbox and DockerSandbox."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from agentgym.core.sandbox import (
    DockerSandbox,
    SandboxPathError,
    SubprocessSandbox,
    create_sandbox,
)


async def test_subprocess_sandbox_file_ops_and_path_traversal(tmp_path: Path) -> None:
    sb = SubprocessSandbox()
    work = tmp_path / "work"
    work.mkdir()
    (work / "ro.txt").write_text("immutable", encoding="utf-8")
    await sb.start(work, read_only_paths=("ro.txt",))

    try:
        await sb.write_file("sub/hello.py", "print('hi')\n")
        assert await sb.read_file("sub/hello.py") == "print('hi')\n"
        assert await sb.read_file("ro.txt") == "immutable"

        with pytest.raises(PermissionError):
            await sb.write_file("ro.txt", "hacked")

        with pytest.raises(SandboxPathError):
            await sb.read_file("../escape.txt")

        with pytest.raises(SandboxPathError):
            await sb.write_file("/tmp/abs.txt", "nope")

        outside = tmp_path / "secret.txt"
        outside.write_text("top_secret", encoding="utf-8")
        symlink = work / "link.txt"
        os.symlink(outside, symlink)
        with pytest.raises(SandboxPathError):
            await sb.read_file("link.txt")

        export_dir = tmp_path / "exported"
        await sb.export_tree(export_dir)
        assert (export_dir / "sub/hello.py").read_text(encoding="utf-8") == "print('hi')\n"
    finally:
        await sb.cleanup()


async def test_subprocess_sandbox_exec_timeout_and_env_scrubbing(tmp_path: Path) -> None:
    sb = SubprocessSandbox()
    await sb.start(tmp_path)
    try:
        res_ok = await sb.exec(
            [sys.executable, "-c", "import os; print(os.environ.get('HTTP_PROXY'))"]
        )
        assert res_ok.exit_code == 0
        assert not res_ok.timed_out
        assert "127.0.0.1:0" in res_ok.stdout

        res_timeout = await sb.exec(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            timeout_s=0.3,
        )
        assert res_timeout.timed_out is True
        assert res_timeout.exit_code == -1
    finally:
        await sb.cleanup()


async def test_docker_sandbox_command_flags_and_fallback(tmp_path: Path) -> None:
    with patch("agentgym.core.sandbox.is_docker_available", return_value=False):
        sb = create_sandbox(prefer_docker=True)
        assert isinstance(sb, SubprocessSandbox)

    captured_cmds: list[tuple[str, ...]] = []

    class _FakeProc:
        def __init__(self, stdout: bytes = b"cid123\n", returncode: int = 0) -> None:
            self._stdout = stdout
            self.returncode = returncode

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._stdout, b""

        def kill(self) -> None:
            return None

    async def _fake_exec(*cmd: str, **kwargs: object) -> _FakeProc:
        captured_cmds.append(cmd)
        if cmd[1] == "exec":
            return _FakeProc(stdout=b"ok\n", returncode=0)
        return _FakeProc(stdout=b"cid123\n", returncode=0)

    docker_sb = DockerSandbox(image="agentgym:test", memory_mb=256, cpus=0.5, pids_limit=64)
    with patch("asyncio.create_subprocess_exec", side_effect=_fake_exec):
        await docker_sb.start(tmp_path, read_only_paths=("tests/test_ro.py",))
        res = await docker_sb.exec(["pytest", "-q"], timeout_s=5.0)
        await docker_sb.cleanup()

    assert res.exit_code == 0
    assert res.stdout == "ok\n"
    run_cmd = captured_cmds[0]
    assert "--network=none" in run_cmd
    assert "--memory=256m" in run_cmd
    assert "--cap-drop=ALL" in run_cmd
    assert "--security-opt=no-new-privileges" in run_cmd
    assert any(arg.endswith(":ro") for arg in run_cmd)
    assert captured_cmds[-1][:3] == ("docker", "rm", "-f")
