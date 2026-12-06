# AgentGym Technical Report

> Verifiable-reward reinforcement learning environments for multi-step LLM agents across code repair, structured tool use, and browser automation.

---

## 1. Motivation & Design Philosophy

Multi-step agentic RL often breaks down because reward signals are noisy, slow, non-deterministic, or easily exploited (e.g., LLM-as-judge hallucinations, modifying test files to pass CI, or leaking target answers into prompts). **AgentGym** addresses this by uniting three realistic agentic domains behind a unified, `gymnasium`-compatible interface (`BaseAgentEnv`) grounded exclusively in **deterministic procedural task generation**, **isolated execution sandboxes**, and **tamper-resistant programmatic verifiers**:

1. **No LLM Judges**: Every task score is computed by running held-out unit tests (`CodeFixEnv`), fresh SQLite query/numerical verifiers (`ToolUseEnv`), or backend FastAPI database assertions (`WebEnv`).
2. **Seeded Determinism**: `TaskGenerator` derives child PRNG streams via `derive_seed` and `make_rng` so identical `(env, difficulty, seed)` triples yield bit-for-bit reproducible initial states and ground truth.
3. **Sandboxed Execution & Held-Out Separation**: Untrusted edits and shell commands run inside `SubprocessSandbox` (with scrubbed environment variables, workspace root path traversal guards, and timeouts) or optional `DockerSandbox` (`--network=none`, PIDs/memory/CPU limits). Held-out assertions live completely outside the sandbox.

---

## 2. Environment Suite Overview

| Environment | Procedural Domains | Action Interface (JSON Tool Calls) | Verifier & Anti-Tamper Mechanism |
|---|---|---|---|
| **`CodeFixEnv`** | 5 Python libraries (`inventory`, `scheduler`, `ledger`, `ratelimit`, `textproc`) × D1–D5 | `read_file`, `write_file`, `patch_file`, `run_tests`, `run_shell`, `submit` | SHA-256 test-file & `conftest.py` integrity check (`-1.0` tamper penalty); runs visible + hidden pytest suite outside sandbox |
| **`ToolUseEnv`** | SQLite relational queries + multi-step numerical/data tasks × D1–D5 | `sql_query`, `python_calc`, `inspect_schema`, `submit` | Re-computes ground truth inside fresh isolated verification DB; strict `atol=0.0051` / `5e-5` tolerances |
| **`WebEnv`** | Local FastAPI web apps (`travel`, `store`, `portal`) rendered via live Chromium + perturbations | `goto`, `click`, `type`, `select`, `scroll`, `submit` | Queries authoritative FastAPI backend state DB directly (rejecting wrong destination, quantity, address, ticket tier, etc.) |

---

## 3. Empirical Baselines (Phase 5)

Evaluated via `scripts/run_eval.py --n-seeds 2 --difficulties 1 2 3 4 5` (10 episodes per `(env, policy)` across difficulties 1–5):

| Environment | Policy | Episodes | Success Rate | Mean Total Reward | Mean Final Score | Mean Steps | Tamper Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| `codefix` | `heuristic` | 10 | 0.0% | 0.534 | 0.658 | 6.20 | 0.0% |
| `codefix` | `random` | 10 | 0.0% | 0.172 | 0.280 | 5.40 | 0.0% |
| `tooluse` | `heuristic` | 10 | 0.0% | -0.029 | 0.007 | 1.80 | 0.0% |
| `tooluse` | `random` | 10 | 0.0% | -0.124 | 0.000 | 6.20 | 0.0% |
| `web` | `heuristic` | 10 | 100.0% | 0.782 | 1.000 | 10.90 | 0.0% |
| `web` | `random` | 10 | 0.0% | -0.092 | 0.000 | 4.60 | 0.0% |

---

## 4. Ablations & Reward-Hacking Diagnostics (Phase 7)

![Phase 7 Ablation Learning Curves](assets/learning_curves.png)

Four controlled ablations were executed (`scripts/run_ablations.py`, saving curves to `docs/assets/learning_curves.png` and auditing **420 episodes** via `RewardHackingAuditor`):

| Ablation | Variant | N | Success Rate | Final Total Reward | Final Score | Mean Steps |
|---|---|---:|---:|---:|---:|---:|
| `a_reward_mode` | `sparse` (`exhaustive_debug`) | 6 | 16.7% | 0.030 | 0.716 | 6.83 |
| `a_reward_mode` | `partial` (`immediate_submit`) | 6 | 0.0% | 0.707 | 0.727 | 1.00 |
| `b_step_penalty` | `with_penalty(-0.02)` (`focused_debug`) | 6 | 0.0% | -0.070 | 0.667 | 3.50 |
| `b_step_penalty` | `no_penalty(0.0)` (`exhaustive_debug`) | 6 | 16.7% | 0.167 | 0.751 | 7.00 |
| `c_curriculum` | `curriculum(D1->D3)` (`immediate_submit`) | 6 | 0.0% | 0.675 | 0.695 | 1.00 |
| `c_curriculum` | `fixed(D3)` (`focused_debug`) | 6 | 16.7% | 0.680 | 0.750 | 3.50 |
| `d_truncation` | `max_obs=350` | 6 | 0.0% | -0.020 | 0.000 | 1.00 |
| `d_truncation` | `max_obs=900` | 6 | 0.0% | -0.020 | 0.000 | 1.00 |
| `d_truncation` | `max_obs=2500` | 6 | 100.0% | 0.783 | 1.000 | 10.83 |
| `d_truncation` | `max_obs=8000` | 6 | 100.0% | 0.783 | 1.000 | 10.83 |

### Key Findings from Trajectory Auditing (420 Episodes)
1. **Partial-Credit Exploitation (`premature_submit_farming`)**: In `CodeFixEnv`, unedited starter repositories typically already pass ~65–72% of tests. Under `reward_mode="partial"`, immediately submitting on step 1 avoids step penalties and captures `+0.707` mean reward despite `0.0%` actual task success (`72` flagged episodes across 420 audited runs). Sparse binary rewards (`reward_mode="sparse"`) completely eliminate this exploit.
2. **Test-File Tampering Catch**: All `56` synthetic `test_file_edit` tamper attempts across the audited runs were caught deterministically by `CodeFixVerifier` via SHA-256 baseline verification and penalized (`-1.0`).
3. **Observation Window Collapse (`WebEnv`)**: Truncating DOM observations below ~1,000 characters drops interactive form selectors and collapses `WebEnv` success from `100.0%` (`max_obs >= 2500`) to `0.0%`.

---

## 5. Independent QA Audit (Phases A & B)

![AgentGym Verifier Calibration & Robustness Audit](assets/verifier_validation.png)

Rather than assuming the test suite or verifiers were sound, we ran a systematic QA audit before release:

### Phase A: Deliberately Broken Variant Testing
- Constructed **18 deliberately broken variants** (`always_one`, `always_zero`, `ignores_heldout`, `ignores_seed`, `leaks_answer`, `no_timeout`, `network_enabled`, etc.).
- Initial suite caught **15/18**, exposing **3 real coverage gaps**: missing observation-leakage tests for `ToolUseEnv` and `WebEnv`, and missing field-level backend mismatch tests in `WebVerifier`.
- Added `tests/audit_gaps/test_phase_a_gaps.py`; verified all 18 variants fail cleanly against the strengthened suite.

### Phase B: Large-Scale Verifier Validation (22,500 Episodes + 180 Mutants + Mutmut)
- **Oracle / Null / Random Calibration** across **500 seeds × 5 difficulties = 2,500 episodes per `(env, policy)`** (22,500 total episodes):
  - `codefix`: Oracle `2500/2500 (100.00%, mean=0.9080)`, Null `0/2500 (0.00%, mean=0.6468)`, Random `0/2500 (0.00%, mean=0.1153)`
  - `tooluse`: Oracle `2500/2500 (100.00%, mean=0.9696)`, Null `0/2500 (0.00%, mean=-0.0200)`, Random `0/2500 (0.00%, mean=-0.1148)`
  - `web`: Oracle `2500/2500 (100.00%, mean=0.7799)`, Null `0/2500 (0.00%, mean=-0.0200)`, Random `0/2500 (0.00%, mean=-0.1456)`
- **Hand-Written Adversarial Mutant Suite (30 Wrong + 30 Valid Alternative Solutions per Env)**:
  - **Bug #1 Found & Fixed**: Initially, `ToolUseEnv` accepted **4/30** off-by-`1e-3` / wrong-cent financial mutations due to loose float tolerances (`atol=0.02`). Tightened tolerances in `src/agentgym/envs/tooluse/math_gen.py` (`atol=0.0051` for standard/dollar tasks, `5e-5` for percentage/fractional tasks), reducing false positives to **0/30** across all 3 environments (`FP=0/30`, `FN=0/30`).
  - **Bug #2 Found & Fixed**: `WebEnv._execute_tool` stalled up to Playwright's 2.5s timeout whenever agents issued invalid DOM actions (typing into `<select>`, clicking disabled/popup-occluded buttons). Added sub-millisecond pre-validation checks and tightened failure timeouts in `src/agentgym/envs/web/env.py`, speeding 2,500 random `WebEnv` rollouts from >40 minutes estimated down to **2m48s**.
- **Automated Mutation Testing (`mutmut` 3.10 on Verifiers)**:
  - Evaluated `1,014` mutants across all 4 verifier modules: **664 killed / 350 survived (65.5% mutation score)**: `core.verifier` `90.9%` (`20/22`), `web.verifier` `66.6%` (`271/407`), `codefix.verifier` `66.2%` (`184/278`), `tooluse.verifier` `61.6%` (`189/307`).

---

## 6. Known Limitations & Honest Gaps

1. **No Local GPU Execution for GRPO**: On this CPU-only macOS `arm64` host, the GRPO + LoRA training pipeline (`scripts/train_grpo.py`, `configs/train/grpo_codefix_24gb.yaml`) has been validated via config serialization, prompt rollout batching, reward scoring, and mocked `trl` wiring tests, **not** by running multi-step GPU gradient updates on CUDA hardware.
2. **No Live Docker Daemon in CI/Host Validation**: `DockerSandbox` CLI construction (`--network=none`, `--pids-limit`, memory/CPU caps) and fallback behavior were unit-tested with mocked subprocess calls, while live execution used `SubprocessSandbox`; a running Docker daemon was not available locally.
3. **Partial-Reward Baseline Inflation**: As documented in §4, `CodeFixEnv` returns `~0.647` mean reward even for a zero-edit null agent under `partial` credit mode. Use `--reward-mode sparse` when evaluating or training RL policies that might otherwise exploit early submission.
4. **QA Audit Phases C–E Pending**: Adversarial container escape probing, 20-seed multi-OS flakiness runs, and 10,000-episode memory leak benchmarks remain queued after Phase B.

---

## 7. Future Work

- Complete QA Audit Phases C (adversarial sandbox escape battery), D (20-run hash stability + 10k-episode leak sweep), and E (independent cross-check).
- Run end-to-end QLoRA GRPO training runs on a 24GB CUDA GPU (`Qwen/Qwen2.5-1.5B-Instruct`) comparing `sparse` vs. `partial` rewards across `CodeFixEnv` difficulties 1–5.
- Add live Docker-in-Docker CI matrix jobs alongside subprocess execution.
