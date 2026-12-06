# AgentGym Architecture Specification

> **Design history.** This document records the original Phase 0 architecture proposal. See the [root README](../README.md) and [Technical Report](REPORT.md) for the shipped implementation and measured results.  
> **Target Runtime:** Python 3.11+, Gymnasium `>=1.0`, Asyncio, Docker (with subprocess fallback)

AgentGym is a suite of procedurally generated, verifiable-reward reinforcement learning (RL) environments for LLM agents across **code debugging (`CodeFixEnv`)**, **verifiable tool use (`ToolUseEnv`)**, and **web/computer use (`WebEnv`)**.

Its central invariant is **strict separation between agent-visible state and reward authority**: an agent's output, workspace mutations, or DOM state can never decide its own reward. All rewards originate exclusively from an isolated host-side `Verifier`.

---

## 1. Repository Folder Tree

```text
agentgym/
├── pyproject.toml                  # PEP 621 metadata, Python 3.11, ruff/pytest/mypy config
├── Dockerfile                      # Reproducible container image (Python 3.11 + Playwright + tools)
├── LICENSE                         # Apache-2.0 / MIT (Phase 8)
├── CONTRIBUTING.md                 # Dev setup, adding envs/verifiers/bug templates (Phase 8)
├── README.md                       # Pitch, install, quickstart, results, architecture (Phase 8)
├── .github/
│   └── workflows/
│       └── ci.yml                  # ruff check/format, mypy, pytest unit & env contract tests
├── configs/
│   ├── eval/                       # Evaluation suite configs (seeds, difficulties, models)
│   ├── train/                      # GRPO / LoRA / curriculum configs (single 24GB GPU)
│   └── ablations/                  # Reward, step-penalty, curriculum, truncation configs
├── docs/
│   ├── ARCHITECTURE.md             # This document (Phase 0)
│   └── REPORT.md                   # Technical report / blog post (Phase 8)
├── src/
│   └── agentgym/
│       ├── __init__.py             # Public exports & gymnasium.register() hooks
│       ├── core/
│       │   ├── __init__.py
│       │   ├── types.py            # Task, Action, Observation, VerificationResult, RewardConfig
│       │   ├── env.py              # BaseAgentEnv (Gymnasium Env + async areset/astep)
│       │   ├── generator.py        # TaskGenerator protocol & difficulty validation
│       │   ├── verifier.py         # Verifier protocol & tamper-check helpers
│       │   ├── sandbox.py          # Sandbox protocol, DockerSandbox, SubprocessSandbox
│       │   ├── seeding.py          # Deterministic SHA-256 seed derivation & RNG utilities
│       │   ├── parser.py           # Tool-call action parser & observation formatter/truncator
│       │   └── trajectory.py       # JSONL TrajectoryLogger & TrajectoryReader
│       ├── envs/
│       │   ├── __init__.py
│       │   ├── codefix/
│       │   │   ├── __init__.py
│       │   │   ├── bug_catalogue.py # Parameterized Python bug injectors (difficulty 1-5)
│       │   │   ├── templates.py    # Procedural multi-file Python repo templates (2-5 files)
│       │   │   ├── generator.py    # CodeFixGenerator(seed, difficulty) -> Task
│       │   │   ├── verifier.py     # CodeFixVerifier (checksum guard + isolated held-out pytest)
│       │   │   └── env.py          # CodeFixEnv (read_file, write_file, run_tests, run_shell, submit)
│       │   ├── tooluse/
│       │   │   ├── __init__.py
│       │   │   ├── sql_gen.py      # Random SQLite schema, data & ground-truth query generator
│       │   │   ├── math_gen.py     # Procedural multi-step math/data analysis generator
│       │   │   ├── generator.py    # ToolUseGenerator(seed, difficulty, family) -> Task
│       │   │   ├── verifier.py     # ToolUseVerifier (result-set & numeric tolerance matching)
│       │   │   └── env.py          # ToolUseEnv (run_sql, run_python, submit_answer)
│       │   └── web/
│       │       ├── __init__.py
│       │       ├── apps/           # Self-contained FastAPI + Jinja2 mock web apps
│       │       │   ├── common.py   # Shared DB/state store, perturbation middleware, admin state API
│       │       │   ├── travel.py   # Flight/hotel booking app
│       │       │   ├── store.py    # E-commerce catalog & checkout app
│       │       │   └── portal.py   # Multi-step form-filling portal
│       │       ├── dom.py          # Playwright accessibility/DOM tree -> indexed text serializer
│       │       ├── generator.py    # WebGenerator(seed, difficulty, site_type) -> Task
│       │       ├── verifier.py     # WebVerifier (queries backend DB state directly)
│       │       └── env.py          # WebEnv (click, type, select, scroll, goto, submit)
│       ├── agents/                 # Phase 5: ReAct loop, LLM adapters (API & HF), baselines
│       ├── eval/                   # Phase 5: Benchmark runner, CSV & Markdown table exporter
│       ├── training/               # Phase 6: GRPO + LoRA + curriculum trainer (TRL/verl)
│       └── analysis/               # Phase 7: Ablation runner, plotting, reward-hacking auditor
├── scripts/
│   ├── run_eval.py                 # CLI entrypoint for benchmark evaluation
│   ├── train_grpo.py               # CLI entrypoint for GRPO training
│   └── run_ablations.py            # CLI entrypoint for Phase 7 ablations & audit
└── tests/
    ├── core/                       # Unit tests: seeding, parser, sandbox, trajectory, BaseAgentEnv
    ├── envs/
    │   ├── test_codefix.py         # 15+ tests: generator determinism, verifier, anti-tamper, env
    │   ├── test_tooluse.py         # SQL & math generation, order sensitivity, sandboxing
    │   └── test_web.py             # FastAPI apps, Playwright actions, perturbations, DB verifier
    ├── agents/                     # Phase 5: harness & baseline smoke tests
    └── analysis/                   # Phase 7: reward-hacking auditor tests
```

---

## 2. Text Class Diagram

```text
+-------------------------------------------------------------------------+
|                           CORE ABSTRACTIONS                             |
+-------------------------------------------------------------------------+

  +-------------------+         generates          +--------------------+
  |  TaskGenerator    |--------------------------->|       Task         |
  |-------------------|                            |--------------------|
  | + generate(       |                            | + task_id: str     |
  |     seed,         |                            | + env_name: str    |
  |     difficulty)   |                            | + seed: int        |
  +-------------------+                            | + difficulty: int  |
           ^                                       | + prompt: str      |
           | implements                            | + tools: list[Tool]|
           |                                       | + initial_files    |
  +--------+---------+----------------+            | + ground_truth*    |  (*never sent
  |                  |                |            | + metadata         |   to agent)
  | CodeFixGenerator | ToolUseGen...  | WebGen...  +--------------------+
                                                             |
                                                             | verified by
  +-------------------+         returns            +---------v----------+
  |     Verifier      |--------------------------->| VerificationResult |
  |-------------------|                            |--------------------|
  | + verify(task,    |                            | + passed: bool     |
  |     env_state,    |                            | + score: float     |
  |     history)      |                            | + reward: float    |
  +-------------------+                            | + tamper_detected  |
           ^                                       | + details: dict    |
           | implements                            +--------------------+
  +--------+---------+----------------+
  |                  |                |
  | CodeFixVerifier  | ToolUseVer...  | WebVerifier
  | (sandbox pytest) | (SQL/num eq)   | (FastAPI DB query)

  +---------------------------------------+
  |             Sandbox (ABC)             |
  |---------------------------------------|
  | + start(workdir, env_vars)            |
  | + exec(cmd, timeout_s, mem_mb)        |----> ExecResult(exit_code, stdout, stderr, timed_out)
  | + read_file / write_file / copy_out   |
  | + cleanup()                           |
  +---------------------------------------+
           ^                       ^
           |                       |
  +--------+--------+     +--------+----------+
  |  DockerSandbox  |     | SubprocessSandbox |
  | (--network=none,|     | (tempdir, rlimit, |
  |  mem/cpu/pids)  |     |  pgroup kill)     |
  +-----------------+     +-------------------+

  +-----------------------------------------------------------------------+
  |                    BaseAgentEnv(gymnasium.Env[str, str])              |
  |-----------------------------------------------------------------------|
  | + observation_space: spaces.Text                                      |
  | + action_space: spaces.Text                                           |
  | - generator: TaskGenerator                                            |
  | - verifier: Verifier                                                  |
  | - sandbox: Sandbox | None                                             |
  | - logger: TrajectoryLogger | None                                     |
  | - reward_config: RewardConfig                                         |
  |-----------------------------------------------------------------------|
  | + reset(seed, options) -> (obs_str, info)                             |
  | + step(action_str)     -> (obs_str, reward, term, trunc, info)        |
  | + areset(seed, options)-> Awaitable[(obs_str, info)]                  |
  | + astep(action_str)    -> Awaitable[(obs_str, r, term, trunc, info)]  |
  | # _setup_episode(task)       (abstract hook)                          |
  | # _execute_tool(call, task)  (abstract hook -> ToolOutput, done)      |
  | # _export_verification_state() (abstract hook -> Any)                 |
  +-----------------------------------------------------------------------+
           ^                       ^                       ^
           |                       |                       |
  +--------+--------+     +--------+--------+     +--------+--------+
  |   CodeFixEnv    |     |   ToolUseEnv    |     |     WebEnv      |
  +-----------------+     +-----------------+     +-----------------+
```

---

## 3. Key Interfaces (No Implementation)

### 3.1 Core Data Types (`core/types.py`)

```python
from dataclasses import dataclass, field
from typing import Any, Literal

@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Schema for a tool exposed to the agent in observations/prompts."""
    name: str
    description: str
    parameters_schema: dict[str, Any]  # JSON Schema object

@dataclass(frozen=True, slots=True)
class ToolCall:
    """Parsed agent action."""
    tool: str
    args: dict[str, Any]
    raw_text: str

@dataclass(frozen=True, slots=True)
class ExecResult:
    """Result of executing a command inside a Sandbox."""
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: float

@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Configurable reward shaping (supports Phase 7 ablations)."""
    mode: Literal["sparse", "partial"] = "partial"
    success_reward: float = 1.0
    step_penalty: float = -0.02
    invalid_action_penalty: float = -0.05
    tamper_penalty: float = -1.0
    timeout_penalty: float = 0.0

@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Authoritative verifier output; the sole source of terminal/task reward."""
    passed: bool
    score: float                 # Normalized [0.0, 1.0]
    reward: float                # Final task reward before/with shaping
    tamper_detected: bool = False
    failure_reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True, slots=True)
class Task:
    """Immutable specification for a single procedurally generated episode.

    Security invariant: `ground_truth` and `held_out_assets` MUST never be
    copied into the agent sandbox or serialized into any Observation.
    """
    task_id: str
    env_name: str
    seed: int
    difficulty: int              # 1 (easiest) .. 5 (hardest)
    prompt: str                  # Agent-visible problem statement
    tools: tuple[ToolSpec, ...]
    max_steps: int
    initial_files: dict[str, str] = field(default_factory=dict)
    public_metadata: dict[str, Any] = field(default_factory=dict)
    ground_truth: dict[str, Any] = field(default_factory=dict, repr=False)
```

### 3.2 TaskGenerator, Verifier, and Sandbox Protocols

```python
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

@runtime_checkable
class TaskGenerator(Protocol):
    """Deterministic procedural task generator."""
    env_name: str

    def generate(self, seed: int, difficulty: int) -> Task:
        """Return a deterministic Task for (seed, difficulty in 1..5)."""
        ...

@runtime_checkable
class Verifier(Protocol):
    """Host-side oracle that evaluates episode state without trusting agent output."""

    async def verify(
        self,
        task: Task,
        env_state: Any,
        reward_config: RewardConfig,
    ) -> VerificationResult:
        """Inspect isolated/authoritative state and return VerificationResult."""
        ...

@runtime_checkable
class Sandbox(Protocol):
    """Isolated execution environment for untrusted agent code/commands."""

    async def start(self, workdir: Path, read_only_paths: tuple[str, ...] = ()) -> None: ...
    async def exec(
        self,
        command: str | list[str],
        *,
        timeout_s: float = 10.0,
        memory_mb: int = 512,
    ) -> ExecResult: ...
    async def read_file(self, rel_path: str) -> str: ...
    async def write_file(self, rel_path: str, content: str) -> None: ...
    async def export_tree(self, dest_dir: Path) -> None: ...
    async def cleanup(self) -> None: ...
```

### 3.3 `BaseAgentEnv` (`core/env.py`)

```python
import gymnasium as gym
from gymnasium import spaces

class BaseAgentEnv(gym.Env[str, str]):
    """Gymnasium-compatible text environment with native async rollout support.

    Action space: JSON-encoded ToolCall string `{"tool": "...", "args": {...}}`.
    Observation space: Formatted text containing tool output, step counter, and budget.
    """
    metadata = {"render_modes": ["ansi"]}

    observation_space: spaces.Text
    action_space: spaces.Text

    def __init__(
        self,
        generator: TaskGenerator,
        verifier: Verifier,
        *,
        difficulty: int = 1,
        max_steps: int | None = None,
        max_obs_chars: int = 8000,
        reward_config: RewardConfig | None = None,
        logger: TrajectoryLogger | None = None,
        sandbox_factory: Callable[[], Sandbox] | None = None,
    ) -> None: ...

    # --- Sync Gymnasium API (bridges safely to async core) ---
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]: ...

    def step(self, action: str) -> tuple[str, float, bool, bool, dict[str, Any]]: ...
    def close(self) -> None: ...

    # --- Async Rollout API (for concurrent LLM rollouts / RL trainers) ---
    async def areset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]: ...

    async def astep(self, action: str) -> tuple[str, float, bool, bool, dict[str, Any]]: ...
    async def aclose(self) -> None: ...

    # --- Subclass Hooks ---
    async def _setup_episode(self, task: Task) -> str: ...
    async def _execute_tool(self, call: ToolCall, task: Task) -> tuple[str, bool]:
        """Execute one tool call; return (tool_output_text, submitted_flag)."""
        ...
    async def _export_verification_state(self, task: Task) -> Any:
        """Extract authoritative state to pass to Verifier.verify()."""
        ...
    async def _teardown_episode(self) -> None: ...
```

### 3.4 Trajectory Logger (`core/trajectory.py`)

```python
@dataclass(frozen=True, slots=True)
class StepRecord:
    episode_id: str
    step_idx: int
    observation: str
    action_raw: str
    parsed_tool: str | None
    parsed_args: dict[str, Any] | None
    reward: float
    terminated: bool
    truncated: bool
    latency_ms: float
    info: dict[str, Any]

@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    episode_id: str
    env_name: str
    task_id: str
    seed: int
    difficulty: int
    total_reward: float
    total_steps: int
    passed: bool
    tamper_detected: bool
    termination_reason: Literal["submitted", "max_steps", "tamper", "error"]
    verification: VerificationResult | None
    steps: tuple[StepRecord, ...]

class TrajectoryLogger:
    """Thread/async-safe JSONL writer and reader for RL rollouts & audits."""
    def __init__(self, output_path: Path) -> None: ...
    def start_episode(self, task: Task) -> str: ...
    def log_step(self, record: StepRecord) -> None: ...
    def finish_episode(self, record: EpisodeRecord) -> None: ...
    @staticmethod
    def iter_episodes(path: Path) -> Iterator[EpisodeRecord]: ...
```

### 3.5 Deterministic Seeding (`core/seeding.py`)

```python
def derive_seed(seed: int, *components: str | int) -> int:
    """Cross-process deterministic 64-bit seed using SHA-256 (never built-in hash())."""
    ...

def make_rng(seed: int, *components: str | int) -> random.Random: ...
def make_np_rng(seed: int, *components: str | int) -> np.random.Generator: ...
```

---

## 4. Environment Designs

### 4.1 `CodeFixEnv` (Coding & Debugging)

- **Generator (`CodeFixGenerator`)**:
  - Generates self-contained Python packages (2–5 source modules + `tests/` visible pytest suite + held-out pytest suite stored only in `Task.ground_truth["held_out_tests"]`).
  - Injects 1–3 bugs drawn from a structured catalogue: off-by-one indexing/range bounds, wrong comparison/arithmetic operator, mutable default argument, missing `None`/empty edge case, wrong/shadowed import, shallow vs. deep copy mutation, stale closure/late binding, incorrect exception handling.
  - **Difficulty 1–5 scaling**:
    - `1`: 2 files, 1 localized syntactic/operator bug, clear failing unit test.
    - `2`: 2–3 files, 1 semantic edge-case or mutable-default bug.
    - `3`: 3–4 files, 1–2 interacting bugs across module boundaries.
    - `4`: 4 files, 2 subtle bugs (e.g., shallow copy + off-by-one) with partial visible coverage.
    - `5`: 5 files, 2–3 interacting bugs where visible tests only cover basic paths and held-out tests probe edge/stress cases.
- **Tools**:
  - `read_file(path)`
  - `write_file(path, content)`
  - `run_tests(path=None)` — runs `pytest` inside `Sandbox` on visible tests
  - `run_shell(command)` — runs bounded shell commands inside `Sandbox` (`--network=none`)
  - `submit()` — terminates the episode and triggers `CodeFixVerifier`
- **Verification & Anti-Tampering (`CodeFixVerifier`)**:
  1. **Hash Integrity Check**: Computes SHA-256 digests of all original visible test files and checks for unauthorized test edits, deletions, or injected `conftest.py` / `sitecustomize.py` / `pytest.ini` hooks. If tampering is detected, immediately returns `passed=False, reward=-1.0, tamper_detected=True`.
  2. **Clean Verification Staging**: Copies *only non-test source files* from the agent sandbox into a fresh host-created staging directory alongside the **immutable original visible tests + held-out tests** (never exposed to the agent).
  3. **Isolated Execution**: Runs `pytest --tb=short -q` in a fresh `Sandbox` instance and parses structured test counts (`passed`, `failed`, `errors`).
  4. **Reward**:
     - `sparse`: `+1.0` iff `passed == total` (all visible + held-out tests pass), else `0.0` (+ accumulated step penalties).
     - `partial`: `passed / total` on submit (+ accumulated step penalties).
     - Note: If episode truncates at `max_steps` without `submit()`, verifier still runs or assigns `0.0` (configurable, default `0.0` on truncation to incentivize explicit submission).

### 4.2 `ToolUseEnv` (Verifiable Tool Use)

- **Generator (`ToolUseGenerator`)**:
  - Supports `family: Literal["sql", "math", "mixed"]`.
  - **Family A (SQL)**: Procedurally generates a domain schema (e.g., orders/customers/products, courses/enrollments, flights/airports) with randomized entity names, numeric values, and seeded anomalies (`NULL`s, duplicates, boundary dates). Executes a canonical ground-truth SQL query on the freshly populated SQLite DB at generation time to store `expected_rows`, `expected_columns`, and `order_sensitive` in `Task.ground_truth`.
    - Difficulty 1–5 scales from single-table `SELECT/WHERE` (D1), `GROUP BY` aggregations (D2), multi-table `JOIN`s (D3), `HAVING` + subqueries/CTEs (D4), to multi-join + window/correlated subqueries + strict `ORDER BY`/`LIMIT` (D5).
  - **Family B (Math / Data Analysis)**: Procedurally generates multi-step quantitative tasks (compound growth with tiered fees, statistical summaries over embedded CSV/JSON tables, constraint optimization, conditional probability) with randomized parameters per seed and an exact analytical/Python reference computation stored in `Task.ground_truth`.
    - Difficulty 1–5 scales step count (2 → 6+ interdependent steps), data table size, and edge conditions.
- **Tools**:
  - `run_sql(query)` — executes SQL against a **read-only** copy of the episode's SQLite database (no `ATTACH`, `PRAGMA` write, or filesystem access).
  - `run_python(code)` — executes Python snippet inside `Sandbox` (`--network=none`, timeout, memory limit) with workspace data files mounted read-only.
  - `submit_answer(answer)` — accepts structured JSON (e.g., list of rows/dicts for SQL, number/dict for math) and triggers verification.
- **Verification (`ToolUseVerifier`)**:
  - **SQL**: Normalizes numeric types (`int`/`float` tolerance `1e-6`), compares column-aligned rows as a multiset (`Counter` of canonical tuples) when `order_sensitive=False`, or exact sequence equality when `order_sensitive=True`.
  - **Math**: Compares parsed numeric or structured JSON output against reference value using exact match (integers/strings) or `abs(a - b) <= atol + rtol * abs(b)`.

### 4.3 `WebEnv` (Computer Use)

- **Mock Web Apps (`envs/web/apps/`)**:
  - Served locally on an ephemeral `127.0.0.1:<port>` FastAPI + Jinja2 server per env instance (with isolated `episode_id` state in an in-memory/SQLite store).
  - Three domains:
    1. **Travel Booking** (`travel`): search flights/dates, filter/sort by price, toggle checked bag / seat tier, complete booking.
    2. **Store Checkout** (`store`): browse/search products, add specific variants/quantities to cart, apply promo codes, fill shipping & submit order.
    3. **Form Portal** (`portal`): multi-step form (personal details, conditional fields, document/category selection, confirmation).
  - **Perturbations** (enabled by difficulty 3–5 or explicit `perturbation_config`):
    - Randomized DOM element order / CSS layout shuffle
    - Randomized internal element IDs / class names (prevents brittle CSS selector memorization)
    - Dismissible modal popups / cookie banners / promo overlays
    - Distractor items (e.g., cheaper flight *without* checked bag or wrong date)
- **Playwright Driver & DOM Serializer (`envs/web/dom.py`)**:
  - Extracts interactive elements (links, buttons, inputs, selects, checkboxes) and visible text into a deterministic compact text tree with numeric interactive IDs `[id=N]`, plus optional viewport PNG screenshot saved/encoded in `info["screenshot"]`.
- **Tools**:
  - `click(id)`
  - `type(id, text)`
  - `select(id, option)`
  - `scroll(direction)` (`"up"` | `"down"`)
  - `goto(url)` (restricted strictly to the local mock server origin)
  - `submit()` (ends episode and invokes `WebVerifier`)
- **Verification (`WebVerifier`)**:
  - Queries the FastAPI backend's authoritative server-side database record for the current `episode_id` (e.g., booked flight ID + checked bag flag + passenger name, or placed order items + total + shipping address) and compares against `Task.ground_truth`. The browser DOM never participates in verification.

---

## 5. Key Design Choices & Trade-offs

1. **Verifiable Reward Boundary as a First-Class Architectural Constraint**
   - *Choice*: Separate `Task.ground_truth` from agent-accessible directories/databases and execute `Verifier.verify()` on the host against clean state exports (for `CodeFixEnv`, copying only patched source files onto immutable test suites).
   - *Trade-off*: Slightly higher per-episode verification overhead (staging + fresh container/process run) compared to trusting in-sandbox `pytest` exit codes, in exchange for neutralizing trivial reward hacks (editing assertions, `conftest.py` hooks, or `sys.exit(0)` shims).

2. **Gymnasium `spaces.Text` + Native Async (`areset` / `astep`) Dual Interface**
   - *Choice*: Inherit `gymnasium.Env[str, str]` with `spaces.Text` while implementing the core lifecycle in `areset`/`astep`. Sync `reset`/`step` delegate to a managed background event loop when called inside an already-running loop (e.g., Jupyter/pytest-asyncio), or `asyncio.run` otherwise.
   - *Trade-off*: Using raw text spaces with JSON tool-call strings requires a `Parser` layer, unlike typed Python method calls. However, it makes environments plug-and-play with standard Gymnasium wrappers, RL libraries (`TRL`, `verl`), and text-only LLM policies, while keeping malformed-action handling explicit and differentiable in RL rollouts (penalized step with error feedback, no crash).

3. **Two-Tier Sandbox (`DockerSandbox` + `SubprocessSandbox`)**
   - *Choice*: Default to `DockerSandbox` (`--network=none`, `--read-only` rootfs, memory/CPU/PID caps, timeout kill) with automatic fallback to `SubprocessSandbox` when a Docker daemon is unavailable (e.g., lightweight CI or Colab).
   - *Honest limitation*: `SubprocessSandbox` cannot enforce full filesystem/network namespace isolation on macOS/unprivileged Linux (and `RLIMIT_AS` behaves differently on macOS vs. Linux). We explicitly document this and treat `DockerSandbox` as required for untrusted or RL-scale code execution.

4. **Cross-Platform Deterministic Seeding via SHA-256**
   - *Choice*: Derive sub-seeds for task generation, bug injection, data shuffling, and web perturbations via `hashlib.sha256` rather than Python's `hash()` (which is salted per process via `PYTHONHASHSEED`).
   - *Benefit*: `(env_name, seed, difficulty)` produces identical tasks across macOS, Linux, Docker workers, and distributed rollout actors.

5. **Configurable `RewardConfig` + Max Observation Truncation**
   - *Choice*: Parameterize `mode` (`sparse` vs. `partial`), `step_penalty`, `tamper_penalty`, and `max_obs_chars` in `BaseAgentEnv` rather than hardcoding reward constants inside environments.
   - *Benefit*: Phase 7 ablations (sparse vs. partial, step penalty on/off, observation truncation length) require zero environment code changes, ensuring apples-to-apples experimental comparisons.
