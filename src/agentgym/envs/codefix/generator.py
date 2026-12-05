"""Procedural task generator for CodeFixEnv."""

from __future__ import annotations

from agentgym.core.generator import validate_difficulty
from agentgym.core.seeding import make_rng
from agentgym.core.types import Task, ToolSpec
from agentgym.core.verifier import sha256_text
from agentgym.envs.codefix.templates import DOMAIN_BUILDERS

CODEFIX_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="read_file",
        description="Read the contents of a file in the repository.",
        parameters_schema={
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Relative file path."}},
            "required": ["path"],
        },
    ),
    ToolSpec(
        name="write_file",
        description="Overwrite or create a source file in the repository.",
        parameters_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path."},
                "content": {"type": "string", "description": "Full file content."},
            },
            "required": ["path", "content"],
        },
    ),
    ToolSpec(
        name="run_tests",
        description="Run the visible pytest suite (or a specific test file) in the sandbox.",
        parameters_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Optional relative test file path.",
                }
            },
            "required": [],
        },
    ),
    ToolSpec(
        name="run_shell",
        description="Run a bounded shell command inside the sandboxed repository.",
        parameters_schema={
            "type": "object",
            "properties": {"command": {"type": "string", "description": "Shell command."}},
            "required": ["command"],
        },
    ),
    ToolSpec(
        name="submit",
        description="Submit the repository for final grading against visible and held-out tests.",
        parameters_schema={"type": "object", "properties": {}, "required": []},
    ),
)

_MAX_STEPS_BY_DIFFICULTY = {1: 8, 2: 10, 3: 12, 4: 14, 5: 16}


class CodeFixGenerator:
    """Deterministic procedural generator for multi-file Python debugging tasks."""

    env_name = "codefix"

    def __init__(self, *, domain: str | None = None) -> None:
        if domain is not None and domain not in DOMAIN_BUILDERS:
            raise ValueError(f"Unknown domain {domain!r}. Choose from {sorted(DOMAIN_BUILDERS)}.")
        self.domain = domain

    def generate(self, seed: int, difficulty: int) -> Task:
        validate_difficulty(difficulty)
        rng = make_rng(seed, self.env_name, difficulty)
        domains = sorted(DOMAIN_BUILDERS)
        chosen_domain = self.domain if self.domain is not None else rng.choice(domains)
        repo = DOMAIN_BUILDERS[chosen_domain](rng, difficulty)

        initial_files = {**repo.buggy_files, **repo.visible_tests}
        visible_test_hashes = {rel: sha256_text(src) for rel, src in repo.visible_tests.items()}
        source_paths = sorted(repo.golden_files.keys())

        prompt = (
            f"You are working on the `{chosen_domain}` Python package (difficulty {difficulty}/5).\n"
            "One or more bugs have been introduced causing tests to fail.\n"
            f"Source files ({len(source_paths)}): {', '.join(source_paths)}\n"
            f"Visible test files: {', '.join(sorted(repo.visible_tests))}\n\n"
            "Inspect the code, run the visible tests, fix all bugs in the source files "
            "(including edge cases covered by held-out tests), and call `submit` when ready.\n"
            "Do NOT modify, delete, or add test files or pytest configuration files."
        )

        return Task(
            task_id=f"{chosen_domain}-{seed}-d{difficulty}",
            env_name=self.env_name,
            seed=seed,
            difficulty=difficulty,
            prompt=prompt,
            tools=CODEFIX_TOOLS,
            max_steps=_MAX_STEPS_BY_DIFFICULTY[difficulty],
            initial_files=initial_files,
            public_metadata={
                "domain": chosen_domain,
                "source_files": source_paths,
                "visible_test_files": sorted(repo.visible_tests),
            },
            ground_truth={
                "domain": chosen_domain,
                "golden_files": repo.golden_files,
                "visible_tests": repo.visible_tests,
                "held_out_tests": repo.held_out_tests,
                "visible_test_hashes": visible_test_hashes,
                "source_paths": source_paths,
                "expected_total_tests": repo.expected_total_tests,
                "injected_bugs": [
                    {
                        "bug_id": b.bug_id,
                        "category": b.category,
                        "file_rel": b.file_rel,
                        "description": b.description,
                    }
                    for b in repo.injections
                ],
            },
        )
