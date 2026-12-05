"""Tool-call parsing and observation formatting utilities."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from agentgym.core.types import ActionParseError, ToolCall, ToolSpec

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_tool_call(
    raw_text: str,
    valid_tools: Sequence[ToolSpec] | None = None,
) -> ToolCall:
    """Parse an agent action string into a validated `ToolCall`.

    Accepts a JSON object string `{"tool": "<name>", "args": {...}}` (or OpenAI-style
    `{"name": "<name>", "arguments": {...}}`), optionally enclosed in a single
    markdown ```json fenced block.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ActionParseError("Action must be a non-empty JSON string.")

    text = raw_text.strip()
    candidate = text
    if not text.startswith("{"):
        match = _FENCED_JSON_RE.search(text)
        if not match:
            raise ActionParseError(
                'Action must be a JSON object of the form {"tool": "<name>", "args": {...}}.'
            )
        candidate = match.group(1)

    try:
        payload: Any = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ActionParseError(f"Invalid JSON in action: {exc.msg}") from exc

    if not isinstance(payload, dict):
        raise ActionParseError("Action JSON must decode to an object.")

    tool_name = payload.get("tool") or payload.get("name")
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ActionParseError('Action JSON must include a non-empty string "tool" field.')
    tool_name = tool_name.strip()

    if "args" in payload:
        args = payload["args"]
    elif "arguments" in payload:
        args = payload["arguments"]
    else:
        args = {}

    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError as exc:
            raise ActionParseError(f'Invalid JSON string in "args": {exc.msg}') from exc

    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ActionParseError('Action "args" must be a JSON object.')

    if valid_tools is not None:
        tool_map = {t.name: t for t in valid_tools}
        if tool_name not in tool_map:
            allowed = ", ".join(sorted(tool_map))
            raise ActionParseError(f"Unknown tool {tool_name!r}. Available tools: {allowed}.")
        schema = tool_map[tool_name].parameters_schema
        required = schema.get("required", [])
        if isinstance(required, list):
            missing = [req for req in required if req not in args]
            if missing:
                raise ActionParseError(
                    f"Tool {tool_name!r} missing required argument(s): {', '.join(missing)}."
                )

    return ToolCall(tool=tool_name, args=dict(args), raw_text=raw_text)


def truncate_text(text: str, max_chars: int) -> str:
    """Truncate long tool output while preserving both start and end context."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    marker_reserve = 64
    if max_chars <= marker_reserve + 20:
        return text[:max_chars]

    usable = max_chars - marker_reserve
    head_len = usable // 2
    tail_len = usable - head_len
    omitted = len(text) - (head_len + tail_len)
    marker = f"\n... [TRUNCATED {omitted} chars] ...\n"
    return f"{text[:head_len]}{marker}{text[-tail_len:]}"


def format_observation(
    *,
    body: str,
    step_idx: int,
    max_steps: int,
    max_obs_chars: int = 8000,
    header: str | None = None,
) -> str:
    """Format an observation with an untruncated step/budget status footer."""
    remaining = max(0, max_steps - step_idx)
    status_line = f"[Step {step_idx}/{max_steps} | Remaining budget: {remaining}]"
    if max_obs_chars <= len(status_line) + 4:
        return status_line

    prefix = f"{header}\n\n" if header else ""
    max_prefix = max(0, (max_obs_chars - len(status_line) - 4) // 2)
    if len(prefix) > max_prefix and header:
        prefix = f"{truncate_text(header, max(32, max_prefix - 2))}\n\n"

    budget_for_body = max(32, max_obs_chars - len(prefix) - len(status_line) - 2)
    truncated_body = truncate_text(body, budget_for_body)
    rendered = f"{prefix}{truncated_body}\n\n{status_line}"
    if len(rendered) > max_obs_chars:
        # Final safety clamp while preserving the status footer
        allowed = max(0, max_obs_chars - len(status_line) - 2)
        combined = f"{prefix}{truncated_body}"
        rendered = f"{truncate_text(combined, allowed)}\n\n{status_line}"
    return rendered
