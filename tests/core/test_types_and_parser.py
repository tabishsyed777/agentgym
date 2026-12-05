"""Tests for core data types, tool-call parsing, and observation formatting."""

from __future__ import annotations

import pytest

from agentgym.core.parser import format_observation, parse_tool_call, truncate_text
from agentgym.core.types import ActionParseError, RewardConfig, Task, ToolSpec, VerificationResult
from agentgym.core.verifier import compute_reward


def test_task_validation_and_ground_truth_redaction() -> None:
    tools = (ToolSpec(name="ping", description="Ping", parameters_schema={}),)
    task = Task(
        task_id="t1",
        env_name="dummy",
        seed=7,
        difficulty=3,
        prompt="Solve it",
        tools=tools,
        max_steps=5,
        ground_truth={"secret": "42"},
    )
    pub = task.to_public_dict()
    assert "ground_truth" not in pub
    assert "secret" not in str(pub)
    assert "secret" not in repr(task)

    with pytest.raises(ValueError):
        Task(
            task_id="bad",
            env_name="dummy",
            seed=1,
            difficulty=6,
            prompt="x",
            tools=tools,
            max_steps=5,
        )


def test_parse_tool_call_variants() -> None:
    tools = (
        ToolSpec(
            name="read_file",
            description="Read",
            parameters_schema={"type": "object", "required": ["path"]},
        ),
        ToolSpec(name="submit", description="Submit", parameters_schema={}),
    )

    c1 = parse_tool_call('{"tool": "read_file", "args": {"path": "a.py"}}', tools)
    assert c1.tool == "read_file"
    assert c1.args == {"path": "a.py"}

    c2 = parse_tool_call(
        'Thought: inspect file\n```json\n{"name": "read_file", "arguments": {"path": "b.py"}}\n```',
        tools,
    )
    assert c2.tool == "read_file"
    assert c2.args == {"path": "b.py"}

    c3 = parse_tool_call('{"tool": "submit"}', tools)
    assert c3.tool == "submit"
    assert c3.args == {}


@pytest.mark.parametrize(
    "bad_action",
    [
        "",
        "not json",
        "[1, 2, 3]",
        "{}",
        '{"tool": "unknown_tool", "args": {}}',
        '{"tool": "read_file", "args": {}}',
        '{"tool": "read_file", "args": "not_a_dict"}',
    ],
)
def test_parse_tool_call_rejects_invalid(bad_action: str) -> None:
    tools = (
        ToolSpec(
            name="read_file",
            description="Read",
            parameters_schema={"type": "object", "required": ["path"]},
        ),
    )
    with pytest.raises(ActionParseError):
        parse_tool_call(bad_action, tools)


def test_format_observation_preserves_budget_and_clamps_length() -> None:
    long_body = "X" * 5000
    obs = format_observation(
        body=long_body,
        step_idx=3,
        max_steps=10,
        max_obs_chars=400,
        header="H" * 600,
    )
    assert len(obs) <= 400
    assert "[Step 3/10 | Remaining budget: 7]" in obs
    assert "TRUNCATED" in obs

    short = truncate_text("hello", 100)
    assert short == "hello"


def test_compute_reward_modes() -> None:
    sparse = RewardConfig(mode="sparse", success_reward=1.0, tamper_penalty=-1.0)
    partial = RewardConfig(mode="partial", success_reward=1.0, tamper_penalty=-1.0)

    assert compute_reward(passed=False, score=0.75, reward_config=sparse) == 0.0
    assert compute_reward(passed=True, score=1.0, reward_config=sparse) == 1.0
    assert compute_reward(passed=False, score=0.75, reward_config=partial) == pytest.approx(0.75)
    assert (
        compute_reward(passed=True, score=1.0, reward_config=partial, tamper_detected=True) == -1.0
    )

    with pytest.raises(ValueError):
        VerificationResult(passed=False, score=1.5, reward=0.0)
