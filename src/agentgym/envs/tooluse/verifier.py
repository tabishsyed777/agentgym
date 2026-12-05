"""Authoritative verifier for ToolUseEnv (SQL result sets & numeric/structured math)."""

from __future__ import annotations

import contextlib
import json
import math
from collections import Counter
from typing import Any

from agentgym.core.types import RewardConfig, Task, VerificationResult
from agentgym.core.verifier import compute_reward


def _canonical_cell(val: Any) -> Any:
    """Normalize SQLite / JSON values for deterministic comparison."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        fval = float(val)
        if not math.isfinite(fval):
            return str(fval)
        return round(fval, 4)
    if isinstance(val, str):
        return val.strip()
    return str(val)


def _normalize_sql_rows(
    raw_answer: Any,
    expected_columns: list[str],
) -> list[tuple[Any, ...]] | None:
    """Coerce submitted answer into a list of canonical row tuples, or None if malformed."""
    if isinstance(raw_answer, str):
        try:
            raw_answer = json.loads(raw_answer)
        except json.JSONDecodeError:
            return None

    if not isinstance(raw_answer, list):
        return None

    col_lower = [c.lower() for c in expected_columns]
    rows: list[tuple[Any, ...]] = []
    for item in raw_answer:
        if isinstance(item, dict):
            item_ci = {str(k).lower(): v for k, v in item.items()}
            if not all(col in item_ci for col in col_lower):
                return None
            rows.append(tuple(_canonical_cell(item_ci[col]) for col in col_lower))
        elif isinstance(item, (list, tuple)):
            if len(item) != len(expected_columns):
                return None
            rows.append(tuple(_canonical_cell(v) for v in item))
        else:
            return None
    return rows


def _values_match(submitted: Any, expected: Any, *, atol: float, rtol: float) -> bool:
    """Compare scalar or string values with numeric tolerance."""
    if isinstance(expected, bool):
        return isinstance(submitted, bool) and submitted is expected
    if isinstance(expected, (int, float)):
        if isinstance(submitted, bool):
            return False
        try:
            sub_f = float(submitted)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(sub_f):
            return False
        return abs(sub_f - float(expected)) <= atol + rtol * abs(float(expected))
    if isinstance(expected, str):
        return isinstance(submitted, str) and submitted.strip() == expected.strip()
    return bool(submitted == expected)


class ToolUseVerifier:
    """Verifies submitted answers strictly against host-side ground truth."""

    async def verify(
        self,
        task: Task,
        env_state: Any,
        reward_config: RewardConfig,
    ) -> VerificationResult:
        if not isinstance(env_state, dict):
            raise ValueError("ToolUseVerifier expects dict env_state.")

        submitted = env_state.get("submitted_answer")
        family = task.ground_truth["family"]

        if family == "sql":
            return self._verify_sql(task, submitted, reward_config)
        if family == "math":
            return self._verify_math(task, submitted, reward_config)
        raise ValueError(f"Unsupported ToolUse task family: {family!r}")

    def _verify_sql(
        self,
        task: Task,
        submitted: Any,
        reward_config: RewardConfig,
    ) -> VerificationResult:
        expected_cols: list[str] = list(task.ground_truth["expected_columns"])
        expected_rows = [
            tuple(_canonical_cell(c) for c in row) for row in task.ground_truth["expected_rows"]
        ]
        order_sensitive = bool(task.ground_truth["order_sensitive"])

        sub_rows = _normalize_sql_rows(submitted, expected_cols)
        if sub_rows is None:
            return VerificationResult(
                passed=False,
                score=0.0,
                reward=compute_reward(passed=False, score=0.0, reward_config=reward_config),
                failure_reason="Submitted SQL answer could not be parsed as matching rows.",
            )

        denom = max(len(expected_rows), len(sub_rows), 1)
        if order_sensitive:
            passed = sub_rows == expected_rows
            matches = sum(1 for a, b in zip(sub_rows, expected_rows, strict=False) if a == b)
            score = 1.0 if passed else matches / denom
        else:
            exp_counter = Counter(expected_rows)
            sub_counter = Counter(sub_rows)
            passed = exp_counter == sub_counter
            overlap = sum((exp_counter & sub_counter).values())
            score = 1.0 if passed else overlap / denom

        return VerificationResult(
            passed=passed,
            score=score,
            reward=compute_reward(passed=passed, score=score, reward_config=reward_config),
            failure_reason=None
            if passed
            else f"SQL mismatch (expected {len(expected_rows)} rows, got {len(sub_rows)}, order_sensitive={order_sensitive}).",
            details={
                "expected_row_count": len(expected_rows),
                "submitted_row_count": len(sub_rows),
                "order_sensitive": order_sensitive,
            },
        )

    def _verify_math(
        self,
        task: Task,
        submitted: Any,
        reward_config: RewardConfig,
    ) -> VerificationResult:
        expected = task.ground_truth["expected_answer"]
        atol = float(task.ground_truth.get("atol", 1e-4))
        rtol = float(task.ground_truth.get("rtol", 1e-4))

        if isinstance(submitted, str) and not isinstance(expected, str):
            with contextlib.suppress(json.JSONDecodeError):
                submitted = json.loads(submitted)

        if isinstance(expected, dict):
            if not isinstance(submitted, dict):
                return VerificationResult(
                    passed=False,
                    score=0.0,
                    reward=compute_reward(passed=False, score=0.0, reward_config=reward_config),
                    failure_reason="Expected a JSON object answer.",
                )
            matched = sum(
                1
                for k, exp_v in expected.items()
                if k in submitted and _values_match(submitted[k], exp_v, atol=atol, rtol=rtol)
            )
            score = matched / max(len(expected), 1)
            passed = matched == len(expected) and set(submitted.keys()) == set(expected.keys())
            return VerificationResult(
                passed=passed,
                score=score,
                reward=compute_reward(passed=passed, score=score, reward_config=reward_config),
                failure_reason=None if passed else f"Matched {matched}/{len(expected)} fields.",
            )

        passed = _values_match(submitted, expected, atol=atol, rtol=rtol)
        score = 1.0 if passed else 0.0
        return VerificationResult(
            passed=passed,
            score=score,
            reward=compute_reward(passed=passed, score=score, reward_config=reward_config),
            failure_reason=None
            if passed
            else f"Numeric/exact mismatch (expected {expected!r}, got {submitted!r}).",
        )
