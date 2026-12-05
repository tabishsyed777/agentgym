# Contributing to AgentGym

Thanks for contributing to **AgentGym**! Please read this guide to set up your development environment and follow project conventions.

## Development Setup

```bash
git clone https://github.com/<your-username>/agentgym.git
cd agentgym
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,analysis]"
python -m playwright install chromium
```

For GRPO + LoRA fine-tuning on CUDA GPUs, additionally install:

```bash
pip install -e ".[train]"
```

## Quality Checks

Before opening a pull request, ensure formatting, linting, strict typing, and tests all pass:

```bash
ruff format --check src scripts tests
ruff check src scripts tests
mypy src scripts
pytest -v
```

For randomized order checks without pytest cache side effects:

```bash
pytest -p no:cacheprovider -v
```

## Design Rules for New Environments

1. **Deterministic Generation**: All task generation MUST derive from explicit integer seeds via `agentgym.core.seeding` (`make_rng`, `derive_seed`) with zero reliance on ambient global RNG state.
2. **Held-Out Verifiable Rewards**: Ground-truth solutions, held-out assertions, and canonical answers must remain strictly invisible to observations and inaccessible inside the agent's workspace or observation string.
3. **Anti-Tamper Verification**: Verifiers should validate checksums/snapshots of any immutable files (e.g., visible test suites in `CodeFixEnv`) before assigning positive rewards.
4. **Gymnasium Compatibility**: All environments subclass `BaseAgentEnv` and must pass `gymnasium.utils.env_checker.check_env` directly via their synchronous `reset` / `step` API.
5. **No Shortcuts in Tests**: Do not use `pytest.skip`, `xfail`, or `# pragma: no cover` to mask broken behavior; test against genuine execution paths whenever possible.
