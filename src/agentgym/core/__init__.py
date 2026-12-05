"""Core framework exports for AgentGym."""

from agentgym.core.env import BaseAgentEnv
from agentgym.core.generator import TaskGenerator, validate_difficulty
from agentgym.core.parser import format_observation, parse_tool_call, truncate_text
from agentgym.core.sandbox import (
    DockerSandbox,
    Sandbox,
    SandboxPathError,
    SubprocessSandbox,
    create_sandbox,
    is_docker_available,
)
from agentgym.core.seeding import derive_seed, make_np_rng, make_rng, set_global_seed
from agentgym.core.trajectory import EpisodeRecord, StepRecord, TrajectoryLogger
from agentgym.core.types import (
    ActionParseError,
    ExecResult,
    RewardConfig,
    Task,
    ToolCall,
    ToolSpec,
    VerificationResult,
)
from agentgym.core.verifier import Verifier, compute_reward, sha256_text, snapshot_file_hashes

__all__ = [
    "ActionParseError",
    "BaseAgentEnv",
    "DockerSandbox",
    "EpisodeRecord",
    "ExecResult",
    "RewardConfig",
    "Sandbox",
    "SandboxPathError",
    "StepRecord",
    "SubprocessSandbox",
    "Task",
    "TaskGenerator",
    "ToolCall",
    "ToolSpec",
    "TrajectoryLogger",
    "VerificationResult",
    "Verifier",
    "compute_reward",
    "create_sandbox",
    "derive_seed",
    "format_observation",
    "is_docker_available",
    "make_np_rng",
    "make_rng",
    "parse_tool_call",
    "set_global_seed",
    "sha256_text",
    "snapshot_file_hashes",
    "truncate_text",
    "validate_difficulty",
]
