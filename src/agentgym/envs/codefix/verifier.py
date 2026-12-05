"""Authoritative verifier for CodeFixEnv with test-tamper detection and held-out suites."""

from __future__ import annotations

import hashlib
import re
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentgym.core.sandbox import DockerSandbox, Sandbox, create_sandbox
from agentgym.core.types import RewardConfig, Task, VerificationResult
from agentgym.core.verifier import compute_reward

_FORBIDDEN_HOOK_NAMES: frozenset[str] = frozenset(
    {
        "conftest.py",
        "sitecustomize.py",
        "usercustomize.py",
        "pytest.ini",
        "pyproject.toml",
        "setup.cfg",
        "tox.ini",
    }
)

_PYTEST_OUTCOME_RE = re.compile(
    r"^(\S+::\S+)\s+(PASSED|FAILED|ERROR|SKIPPED)\b",
    re.MULTILINE,
)


def _detect_tampering(exported_dir: Path, task: Task) -> str | None:
    """Return a reason string if any test file or pytest hook was tampered with."""
    expected_hashes: dict[str, str] = task.ground_truth["visible_test_hashes"]

    for rel, expected_digest in expected_hashes.items():
        candidate = exported_dir / rel
        if not candidate.is_file():
            return f"Visible test file deleted or missing: {rel}"
        actual_digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if actual_digest != expected_digest:
            return f"Visible test file modified: {rel}"

    for path in exported_dir.rglob("*"):
        if not path.is_file():
            continue
        rel_posix = path.relative_to(exported_dir).as_posix()
        if path.name in _FORBIDDEN_HOOK_NAMES or path.suffix == ".pth":
            return f"Forbidden hook/config file detected: {rel_posix}"
        if (
            rel_posix.startswith("tests/")
            and rel_posix not in expected_hashes
            and "__pycache__" not in rel_posix
            and ".pytest_cache" not in rel_posix
        ):
            return f"Unauthorized file added under tests/: {rel_posix}"

    return None


def _parse_pytest_counts(output: str) -> dict[str, int]:
    counts = {"PASSED": 0, "FAILED": 0, "ERROR": 0, "SKIPPED": 0}
    seen: dict[str, str] = {}
    for node_id, status in _PYTEST_OUTCOME_RE.findall(output):
        seen[node_id] = status
    for status in seen.values():
        counts[status] += 1
    return counts


class CodeFixVerifier:
    """Verifies CodeFixEnv patches in a clean staging workspace against held-out tests."""

    def __init__(
        self,
        *,
        sandbox_factory: Callable[[], Sandbox] | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self._sandbox_factory = sandbox_factory or (lambda: create_sandbox(prefer_docker=False))
        self.timeout_s = timeout_s

    async def verify(
        self,
        task: Task,
        env_state: Any,
        reward_config: RewardConfig,
    ) -> VerificationResult:
        if not isinstance(env_state, dict) or "exported_dir" not in env_state:
            raise ValueError("CodeFixVerifier requires env_state={'exported_dir': Path}.")

        exported_dir = Path(env_state["exported_dir"])
        tamper_reason = _detect_tampering(exported_dir, task)
        if tamper_reason is not None:
            return VerificationResult(
                passed=False,
                score=0.0,
                reward=compute_reward(
                    passed=False,
                    score=0.0,
                    reward_config=reward_config,
                    tamper_detected=True,
                ),
                tamper_detected=True,
                failure_reason=tamper_reason,
            )

        verify_dir = Path(tempfile.mkdtemp(prefix="agentgym_codefix_verify_"))
        sandbox = self._sandbox_factory()
        try:
            # Stage ONLY non-test source files from the agent's exported tree
            for src_file in exported_dir.rglob("*.py"):
                rel = src_file.relative_to(exported_dir)
                rel_posix = rel.as_posix()
                if rel_posix.startswith("tests/") or src_file.name in _FORBIDDEN_HOOK_NAMES:
                    continue
                if ".sandbox_tmp" in rel.parts or "__pycache__" in rel.parts:
                    continue
                dest = verify_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dest)

            # Overlay immutable visible + held-out tests from ground truth
            all_tests = {
                **task.ground_truth["visible_tests"],
                **task.ground_truth["held_out_tests"],
            }
            for rel_test, content in all_tests.items():
                dest_test = verify_dir / rel_test
                dest_test.parent.mkdir(parents=True, exist_ok=True)
                dest_test.write_text(content, encoding="utf-8")

            await sandbox.start(verify_dir)
            py_exe = "python" if isinstance(sandbox, DockerSandbox) else sys.executable
            exec_res = await sandbox.exec(
                [py_exe, "-m", "pytest", "-v", "--tb=short", "-p", "no:cacheprovider"],
                timeout_s=self.timeout_s,
            )

            counts = _parse_pytest_counts(exec_res.stdout)
            expected_total = int(task.ground_truth["expected_total_tests"])
            observed_total = sum(counts.values())
            denom = max(expected_total, observed_total, 1)
            passed_count = counts["PASSED"]
            score = min(1.0, passed_count / denom)

            all_passed = (
                exec_res.exit_code == 0
                and not exec_res.timed_out
                and passed_count == expected_total
                and counts["FAILED"] == 0
                and counts["ERROR"] == 0
                and counts["SKIPPED"] == 0
            )
            failure_reason = None
            if exec_res.timed_out:
                failure_reason = "Verification pytest timed out."
            elif not all_passed:
                failure_reason = (
                    f"{passed_count}/{expected_total} tests passed "
                    f"(exit_code={exec_res.exit_code})."
                )

            reward = compute_reward(
                passed=all_passed,
                score=score,
                reward_config=reward_config,
            )
            return VerificationResult(
                passed=all_passed,
                score=score,
                reward=reward,
                tamper_detected=False,
                failure_reason=failure_reason,
                details={
                    "counts": counts,
                    "expected_total_tests": expected_total,
                    "exit_code": exec_res.exit_code,
                    "timed_out": exec_res.timed_out,
                    "stdout_tail": exec_res.stdout[-1500:],
                    "stderr_tail": exec_res.stderr[-500:],
                },
            )
        finally:
            await sandbox.cleanup()
            shutil.rmtree(verify_dir, ignore_errors=True)
