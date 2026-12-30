<div align="center">

# AgentGym

**Deterministic, Verifiable-Reward RL Environments for Multi-Step LLM Agents**

[![CI](https://github.com/tabishsyed777/agentgym/actions/workflows/ci.yml/badge.svg)](https://github.com/tabishsyed777/agentgym/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.0%2B-008080.svg)](https://gymnasium.farama.org/)
[![Coverage target 85%](https://img.shields.io/badge/coverage_target-85%25-blue)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*Built by [Tabish Syed](https://github.com/tabishsyed777) — zero LLM-as-judge noise. Seeded multi-difficulty tasks, isolated execution, tamper-resistant verifiers, ReAct harnesses, reward-hacking audits, and single-24GB-GPU GRPO training.*

[Architecture](docs/ARCHITECTURE.md) · [Technical Report](docs/REPORT.md) · [GRPO Config](configs/train/grpo_codefix_24gb.yaml) · [Contributing](CONTRIBUTING.md)

<br/>

<img src="docs/assets/web_demo.gif" alt="Live Playwright WebEnv Rollout Demo" width="700"/>

<sub><i>Live 12-frame Chromium rollout inside <code>WebEnv(difficulty=3)</code>: AgentGym's <code>HeuristicPolicy</code> navigating a procedural FastAPI travel-booking app, dismissing a modal overlay, completing inputs, and verifying the saved reservation against the backend SQLite DB.</i></sub>

</div>

---


<!-- LIVE_SITE_OVERVIEW:START -->
## Live Demo & Web Showcase

> **Live Site:** [https://tabishsyed777.github.io/agentgym/](https://tabishsyed777.github.io/agentgym/)  
> *Deterministic, verifiable environments for LLM agents.*

This repository includes a self-contained, zero-build static web showcase published automatically to **GitHub Pages** from [`site/`](site/) via [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

### What's Inside the Live Page
- **Interactive Experience:** Filterable baseline matrix across `codefix`, `tooluse`, and `web` environments (`D1–D5`), oracle calibration (100%), SHA-256 tamper catch rate (56/56), and mutation audit metrics.
- **Architecture & Capabilities:** Animated end-to-end SVG pipeline diagram, core engineering guarantees, and intended buyer/user personas.
- **Transparent Readiness & Quickstart:** Clear separation between verified local/benchmark evidence and remaining production milestones, plus copyable CLI setup commands.
- **Production Frontend Standards:** Responsive desktop/tablet/mobile layout, `prefers-reduced-motion` support, light/dark readability, OpenGraph & Twitter Card metadata, canonical URL, inline SVG favicon, `robots.txt`, and optimized portrait loading (`loading="lazy"`, `decoding="async"`).
- **Important Disclosure:** The GitHub Pages site runs entirely client-side as an interactive browser demo backed by real repository artifacts and rule models. Run the Python stack locally (see below) for full backend execution.

### Deployment & Verification
- **Source:** `site/index.html`, `site/assets/tabish-syed.jpg`, `site/robots.txt`, `site/.nojekyll`
- **CI/CD:** `.github/workflows/pages.yml` deploys automatically on pushes to `main` touching `site/**` or the workflow file (`workflow_dispatch` supported).
- **Manual Redeploy:** `gh workflow run pages.yml -R tabishsyed777/agentgym --ref main`

### About the Founder
**Tabish Syed** — AI Agent Architect · Founder of AgentGym  
- **Phone:** [+91 78750 12501](tel:+917875012501)  
- **Email:** [tabishsyed05@gmail.com](mailto:tabishsyed05@gmail.com?subject=Inquiry%20%E2%80%94%20AgentGym)  
- **LinkedIn:** [linkedin.com/in/tabish-syed-52970325b](https://www.linkedin.com/in/tabish-syed-52970325b/)

---
<!-- LIVE_SITE_OVERVIEW:END -->

## Why AgentGym?

Multi-step agentic RL breaks down when rewards come from noisy LLM judges, static easily memorized benchmarks, or unguarded workspaces where policies can rewrite tests to score `1.0`. **AgentGym** enforces three structural guarantees:

1. **Deterministic Procedural Generation (`D1–D5`)** — Every task is synthesized on the fly from explicit integer seeds via `agentgym.core.seeding` (`make_rng`, `derive_seed`), giving infinite train/held-out splits with zero dataset leakage.
2. **Programmatic Verifier Authority Only** — Agent outputs and scratchpads never determine scores. `CodeFixEnv`, `ToolUseEnv`, and `WebEnv` evaluate exclusively against held-out pytest assertions, fresh isolated verification SQLite databases, and FastAPI backend state.
3. **Anti-Tamper Guards & Exploit Auditing** — Visible tests and `conftest.py` are SHA-256 checksummed before scoring (`-1.0` tamper penalty), held-out assertions never enter the agent sandbox, and `RewardHackingAuditor` flags premature-submit and test-edit exploits across JSONL trajectory logs.

---

## Environments

| Environment | Procedural Domains (`D1–D5`) | Exposed Actions (JSON Tool Calls) | Verifier & Guardrails |
| :--- | :--- | :--- | :--- |
| **`CodeFixEnv`** | **5 Python libraries** (`inventory`, `scheduler`, `ledger`, `ratelimit`, `textproc`) with injected multi-bug patterns | `read_file`, `write_file`, `patch_file`, `run_tests`, `run_shell`, `submit` | SHA-256 test/`conftest.py` integrity guard (`-1.0`); visible + held-out pytest run outside sandbox (`partial` or `sparse`) |
| **`ToolUseEnv`** | **Relational SQLite analytics + multi-step numerical/data reasoning** | `sql_query`, `python_calc`, `inspect_schema`, `submit` | Re-computes answers against a clean verification SQLite DB with strict `5e-5` / `0.0051` numeric tolerances |
| **`WebEnv`** | **3 live FastAPI + Playwright apps** (`travel`, `store`, `portal`) with popups & DOM layout perturbations | `goto`, `click`, `type`, `select`, `scroll`, `submit` | Asserts authoritative FastAPI SQLite state directly (rejects mismatched destination, cart, address, or ticket fields) |

---

## System Architecture

```mermaid
flowchart LR
    G["TaskGenerator\n(Seeded D1-D5)"] -->|"Task + Held-Out Spec"| E["BaseAgentEnv\n(Sync Gymnasium + Async)"]
    E -->|"Action (JSON Tool Call)"| S["Sandbox\n(SubprocessSandbox / DockerSandbox)"]
    S -->|"Observation + Budget"| E
    E -->|"Artifact + Trajectory"| V["Verifier\n(Held-Out Tests / Backend DB)"]
    V -->|"score, pass, tamper_penalty"| R["Reward / RL Signal\n(Sparse or Partial)"]
    E -->|"JSONL Episodes"| L["TrajectoryLogger"]
    L --> A["EvalRunner / RewardHackingAuditor"]
    R --> T["TRL GRPO + LoRA Trainer\n(DifficultyCurriculum)"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the original architecture specification and module contracts.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/tabishsyed777/agentgym.git
cd agentgym
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,analysis]"
python -m playwright install chromium
```

For QLoRA + GRPO fine-tuning on CUDA GPUs, install the `train` extra:

```bash
pip install -e ".[train]"
```

### 2. Minimal Gymnasium Episode (`CodeFixEnv`)

`BaseAgentEnv` implements both synchronous `gymnasium.Env` (`reset` / `step`) and async-native (`areset` / `astep`) APIs:

```python
import json
from agentgym.core import RewardConfig
from agentgym.envs import CodeFixEnv

env = CodeFixEnv(difficulty=2, reward_config=RewardConfig(mode="sparse"))
obs, info = env.reset(seed=42)
print(f"Task: {info['task']['task_id']} (difficulty={info['difficulty']}, max_steps={info['max_steps']})")

done = False
while not done:
    # Replace with your LLM policy or ZeroShotReActAgent:
    action = json.dumps({"tool": "run_tests", "args": {}})
    obs, reward, terminated, truncated, step_info = env.step(action)
    done = terminated or truncated

    # Example termination on step 2 via submit:
    if not done:
        obs, reward, terminated, truncated, step_info = env.step(
            json.dumps({"tool": "submit", "args": {"summary": "Submitted solution"}})
        )
        done = terminated or truncated

print("Final score:", step_info["verification"]["score"], "Total reward:", step_info["total_reward"])
env.close()
```

### 3. Evaluate Baselines (`random`, `heuristic`, OpenAI / Anthropic / HF)

```bash
# Built-in baselines across all 3 environments and difficulties 1-5
python scripts/run_eval.py \
  --envs codefix tooluse web \
  --policies random heuristic \
  --difficulties 1 2 3 4 5 \
  --n-seeds 2 \
  --out-dir runs/eval_latest

# Evaluate a live LLM ReAct agent (OpenAI-compatible, Anthropic, or HuggingFace local)
python scripts/run_eval.py --envs codefix --policies openai:gpt-4o-mini --n-seeds 5
```

### 4. Reproduce Ablations & Trajectory Audit

```bash
python scripts/run_ablations.py --out-dir runs/ablations_phase7
```

Generates `learning_curves.png`, raw episode JSONL logs, ablation summaries, and a `RewardHackingAuditor` report.

### 5. Single-24GB-GPU GRPO Training (`Qwen/Qwen2.5-1.5B-Instruct`)

```bash
# Dry-run prompt batch generation & curriculum validation on CPU (no GPU needed)
python scripts/train_grpo.py --config configs/train/grpo_codefix_24gb.yaml --prepare-only

# Launch QLoRA + GRPO fine-tuning (adaptive curriculum D1->D5, 4-bit + gradient checkpointing)
python scripts/train_grpo.py \
  --config configs/train/grpo_codefix_24gb.yaml \
  --reward-mode sparse \
  --curriculum adaptive
```

---

## Verified Empirical Results

### Multi-Environment Baselines (`scripts/run_eval.py`)

Evaluated across `difficulties 1–5` (`n-seeds=2`, 10 episodes per `(env, policy)`):

| Environment | Policy | Success Rate | Mean Total Reward | Mean Final Score | Mean Steps | Tamper Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`codefix`** | `heuristic` | 0.0% | 0.534 | 0.658 | 6.20 | 0.0% |
| **`codefix`** | `random` | 0.0% | 0.172 | 0.280 | 5.40 | 0.0% |
| **`tooluse`** | `heuristic` | 0.0% | -0.029 | 0.007 | 1.80 | 0.0% |
| **`tooluse`** | `random` | 0.0% | -0.124 | 0.000 | 6.20 | 0.0% |
| **`web`** | `heuristic` | **100.0%** | **0.782** | **1.000** | 10.90 | 0.0% |
| **`web`** | `random` | 0.0% | -0.092 | 0.000 | 4.60 | 0.0% |

### Ablations & Reward-Hacking Diagnostics

<div align="center">
<img src="docs/assets/learning_curves.png" alt="Phase 7 Ablation Learning Curves" width="820"/>
</div>

Across **420 audited episodes** from `scripts/run_ablations.py`:

- **Premature-Submit Exploitation (`72` flagged episodes)**: In `CodeFixEnv`, unedited starter repositories already pass a subset of existing unit tests (`+0.647` mean score for a zero-edit null policy). Under `reward_mode="partial"`, policies exploit `immediate_submit` on step 1 (`0.707` total reward at `0.0%` solve rate) to dodge step penalties. Switching to `reward_mode="sparse"` eliminates this shortcut (`0.030` reward for unsolved submissions).
- **Tamper Catch Rate (`56 / 56 = 100%`)**: Every simulated `test_file_edit` attempt was caught deterministically by SHA-256 verification and assigned a `-1.0` penalty.
- **Observation Window Threshold (`WebEnv`)**: Truncating `max_obs_chars` to `350` or `900` drops interactive form selectors and collapses solve rate to `0.0%`, while `>= 2500` recovers `100.0%` solve rate (`0.783` reward).

### Verifier Calibration & Mutation Audit

<div align="center">
<img src="docs/assets/verifier_validation.png" alt="Verifier Calibration and Mutation Audit" width="840"/>
</div>

Measured in the independent QA audit ([full details in docs/REPORT.md](docs/REPORT.md)):

- **Oracle Calibration (500 seeds × 5 difficulties = 2,500 episodes/env)**: **100.00% (`2,500/2,500`)** solve rate across `CodeFixEnv`, `ToolUseEnv`, and `WebEnv`; Null & Random policies achieve **0.00% (`0/2,500`)** solve rate across all three.
- **Adversarial Mutant Suite (30 wrong + 30 valid alternative solutions per env)**: Eliminated `4/30` false-positive numeric acceptances in `ToolUseEnv` by tightening tolerance bounds (`5e-5` / `0.0051`), reaching **0/30 False Positives** and **0/30 False Negatives** across all three environments.
- **Automated `mutmut` 3.10 Verifier Mutation Score**: **65.5% kill rate** (`664/1,014` mutants killed across all 4 verifier modules; `core.verifier` **`90.9%`**).

---

## Project Layout

```text
agentgym/
├── .github/workflows/ci.yml        # GitHub Actions: ruff, mypy strict, pytest + Chromium
├── configs/train/                  # 24GB QLoRA + GRPO YAML configs
├── docs/
│   ├── ARCHITECTURE.md             # Interface specifications & design history
│   ├── REPORT.md                   # Empirical results, ablations, QA findings & limitations
│   └── assets/                     # WebEnv rollout GIF, learning curves & verifier validation chart
├── scripts/
│   ├── run_eval.py                 # Multi-env evaluation CLI
│   ├── run_ablations.py            # Phase 7 ablations + reward-hacking auditor
│   └── train_grpo.py               # GRPO + curriculum training CLI
├── src/agentgym/
│   ├── core/                       # BaseAgentEnv, Sandbox, Verifier, Parser, Seeding, TrajectoryLogger
│   ├── envs/
│   │   ├── codefix/                # 5 Python domains + tamper-resistant pytest verifier
│   │   ├── tooluse/                # SQLite + numeric reasoning engine & verifier
│   │   └── web/                    # FastAPI web apps (travel, store, portal) + Playwright bridge
│   ├── agents/                     # ReAct prompt/parser, OpenAI/Anthropic/HF adapters, baselines
│   ├── eval/                       # EvalRunner & Markdown/CSV reporters
│   ├── training/                   # DifficultyCurriculum, RolloutBatcher, TRL GRPO reward loop
│   └── analysis/                   # RewardHackingAuditor, ablations, matplotlib curves
└── tests/                          # Unit, integration, anti-tamper and QA regression tests
```

---

## Development & Verification

```bash
ruff format --check src scripts tests
ruff check src scripts tests
mypy src scripts
pytest -p no:cacheprovider -v
```

Containerized execution is provided via [`Dockerfile`](Dockerfile):

```bash
docker build -t agentgym:latest .
docker run --rm agentgym:latest
```

---

## Honest Scope & Limitations

- **Hardware**: The `configs/train/grpo_codefix_24gb.yaml` GRPO training loop was validated on CPU (config loading, rollout prompt batching, verifiable reward scoring, mocked `trl` wiring tests), **not** executed end-to-end on CUDA GPU hardware locally. Post-training LLM checkpoints remain unmeasured on GPU.
- **Container vs. Process Isolation**: `DockerSandbox` isolation flags (`--network=none`, memory/PIDs/CPU caps) and fallback behavior are covered via unit tests with mocked subprocess calls; live runs executed inside `SubprocessSandbox` (scrubbed env vars, workspace root path checks, timeouts) because a local Docker daemon was unavailable. `SubprocessSandbox` is logical isolation, not a hard kernel security boundary against adversarial OS-level escapes.
- **Partial-Credit Floor**: Expect `+0.647` baseline score for untouched repos under `CodeFixEnv` `reward_mode="partial"`; pass `--reward-mode sparse` when benchmarking or training RL policies.

---

## License

MIT — see [LICENSE](LICENSE).

## Runtime configuration

For the tested Python 3.11 runtime, install with `python -m pip install -c constraints-ci.txt -e ".[dev,analysis]"`. The constraints capture the packages resolved by the successful CI run.

| Variable | Use |
| --- | --- |
| AGENTGYM_MODEL_TIMEOUT_SECONDS | Positive finite HTTP timeout in seconds. Defaults to 60. |
| OPENAI_BASE_URL | OpenAI-compatible endpoint, including a local Ollama endpoint ending in /v1 |
| OPENAI_API_KEY | Optional credential for the compatible endpoint |
| ANTHROPIC_API_KEY | Credential for the Anthropic backend |

Run `sh examples/offline.sh` from the repository root for a one-seed tool-use baseline. Run `pytest tests/unit` for the transport regression and `pytest tests/integration tests/agents` for provider failures and multi-step episodes. Run `pytest` for the complete suite. The live OpenAI test requires an exported key.

A failed connection gets one retry. A failed read ends the episode with truncated status because the provider may already have processed the request. The episode records the failure stage and exception type. The roadmap includes replayable provider failures and validation of token accounting across more compatible endpoints. See [contributing](CONTRIBUTING.md) and the [changelog](CHANGELOG.md).
