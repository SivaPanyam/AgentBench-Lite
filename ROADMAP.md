# AgentBench Lite — Roadmap (v2 Evaluation Rigor Upgrade)

**Central research question:** Which failures can a retry fix, and when does using the LLM to recover beat a plain code-level retry?

**Working rules:**
- Work one phase at a time on a dedicated branch (`phase-1-eval-validity`, etc.).
- Add tests for every change, run the full test suite (plus CI checks), update this file, and commit.
- Stop after each phase, summarize changes, and wait for approval before moving on.
- Never invent, estimate, or hand-edit results. Mark unrunnable items `BLOCKED` with reason.
- Preserve existing `results/` and `results/real_model/` files untouched as **v1**; do not compare v1 and v2 runs directly.
- Ask before adding major dependencies or renaming the project.

---

## Audit Baseline (from repo inspection at `b64be1c`)

- **Current state:** `v0.3.0`, 170 passing pytest tests, zero runtime dependencies (`dependencies = []`), `master` branch only.
- **Confirmed v1 validity flaws:**
  1. `run_agent()` in `agentbench/agent.py` accepts `expected_result` and calls `_results_match()` inside the agent loop, leaking answer-key feedback (`tool_success_incomplete`) so the model can keep retrying after a wrong-but-successful tool call.
  2. `benchmarks/real_model_tasks.py` mixes 16 solvable tasks (13 core + 3 `recovery_success`) with 4 impossible tasks (3 `execution_failure` + 1 `recovery_failure`), capping `baseline` at 13/20.
  3. `real_model_runner.py` computes `recovery_success_rate` over *all* runs where `retries_used > 0` (including the 4 impossible tasks: 1/7 and 2/7 instead of 1/3 and 2/3 on recoverable failures).
  4. `wrap_registry_with_transient_failures()` in `agentbench/execution.py` uses the hint `"Transient service timeout (simulated); retry the tool call."`.
  5. Likely CI failures in `v0.3.0` workflow (`ruff` `F401` unused imports observed during audit: `AgentConfig` in `agentbench/benchmark.py`, `call` in `tests/test_ollama_model.py`, `pytest` in `tests/test_validation.py`; plus `mypy` `check_untyped_defs = true` checking `**arguments` where `arguments: object` in `agentbench/execution.py`).

---

## PHASE 1: Fix Evaluation Validity

- [x] **P1.1 — Separate grader from agent** (`status: done`, branch `phase-1-eval-validity`)
  - **Acceptance criteria:** `run_agent()` does not accept or reference `expected_result` and never exposes correctness/completion oracle feedback in `observations`. Model explicitly terminates with `final_answer` or `give_up` actions (or hits `step_limit`/`model_error`/`invalid_action`). A standalone `grade_result()` / grader module evaluates the final output against `expected_result` *after* the agent exits. Existing v1 result JSONs remain untouched.
  - **Notes:** Added `FinalAnswer`, `GiveUp`, and `agentbench/grader.py` (`grade_run`, `results_match`). Updated `OllamaModel` Stage 1 enum to include `final_answer` and `give_up`. Fixed `stop_on_repeat` bug so a successful transient retry is not killed after a prior failed attempt. v2 runs write `"schema_version": "v2"` under `results/v2/`.

- [x] **P1.2 — Report solvable and impossible tasks separately** (`status: done`, branch `phase-1-eval-validity`)
  - **Acceptance criteria:** Tasks are explicitly tagged/classified as `solvable` or `impossible`. Runners and summaries report solvable completion rate and impossible abstention rate (`give_up` = pass on impossible tasks) separately, never pooling them into one denominator.
  - **Notes:** Added `solvability: Literal["solvable", "impossible"]` to `BenchmarkTask`, updated both `benchmarks/tasks.py` and `benchmarks/real_model_tasks.py` (16 solvable + 4 impossible in Track B), and separated metrics in both runners.

- [x] **P1.3 — Compute recovery success only over recoverable failures** (`status: done`, branch `phase-1-eval-validity`)
  - **Acceptance criteria:** `recovery_success_rate` uses only tasks where recovery is actually possible (recoverable failures triggered). Also report `wasted_retries` on impossible/non-recoverable tasks separately so cost is visible.
  - **Notes:** Both runners now compute `recovery_success_rate = recoverable_recovery_succeeded / recoverable_recovery_triggered` and report `wasted_retries` on impossible tasks.

- [x] **P1.4 — Remove "retry the tool call" hints from injected error messages** (`status: done`, branch `phase-1-eval-validity`)
  - **Acceptance criteria:** Default error message in `wrap_registry_with_transient_failures()` contains no instruction telling the model to retry (e.g. `"Service temporarily unavailable (simulated timeout)."`). Add test asserting no `"retry"` hint appears.
  - **Notes:** Updated `agentbench/execution.py` and added assertion in `tests/test_execution.py`.

- [~] **P1.5 — Fix GitHub CI failures (`ruff`, `mypy`, `pytest --cov`)** (`status: static-fixes-done, awaiting CI run`)
  - **Acceptance criteria:** Unused imports and typing issues reported by `ruff check` and `mypy` are fixed; `pytest --cov` passes `>=80%`. All 3 CI jobs (`quality`, `test`, `smoke-reproducibility`) pass.
  - **Notes:** Removed unused imports (`AgentConfig` in `benchmark.py`, `call` in `test_ollama_model.py`, `GiveUp` in `cli.py`) and narrowed `isinstance(arguments, dict)` in `execution.py`. Local `pip install -e ".[dev]"` hit OneDrive `OSError: [Errno 22]`, so `ruff`/`mypy`/`pytest-cov` need confirmation on GitHub Actions once pushed.

---

## PHASE 2: Fair Policy Comparison

- [x] **P2.1 — Four retry policies** (`status: done`, branch `phase-2-policy-comparison`)
  - **Acceptance criteria:** Implement and test `no_retry` (baseline), `blind_retry` (re-execute exact same call in code, no LLM call), `llm_retry` (call LLM with error feedback), and `backoff_retry` (configurable delay/backoff schedule, injectable clock/sleep for fast deterministic tests).
  - **Notes:** Added all four policies (keeping legacy aliases `baseline` and `recovery` mapped via `canonical_strategy()`). `AgentResult` now records `llm_calls` and `backoff_delays`.

- [x] **P2.2 — Distinguish transient from permanent errors** (`status: done`, branch `phase-2-policy-comparison`)
  - **Acceptance criteria:** Structured error classification (`retryable: bool` or `error_class: "transient" | "permanent"`) on `ToolResult.error` so policies can behave realistically (e.g. code-level retry skips permanent errors like `ZeroDivisionError` / `KeyError` / `unknown_tool`).
  - **Notes:** Added `TransientToolError` and `error_class` field (`"transient"` / `"permanent"`) on every `ToolResult.error`. `blind_retry` and `backoff_retry` only retry `"transient"` errors.

- [x] **P2.3 — Configurable retry budget with hard step limit** (`status: done`, branch `phase-2-policy-comparison`)
  - **Acceptance criteria:** Lift `max_retries in (0, 1)` restriction to any non-negative integer `max_retries >= 0`, strictly bounded by `max_steps` (and `max_llm_calls` if tracked separately). Add boundary tests.
  - **Notes:** Updated `AgentConfig` and `BenchmarkTask` to accept any `int >= 0` for `max_retries`, strictly bounded by `max_steps`. Tested `max_retries=5, max_steps=3` -> `step_limit` with `retries_used=2, llm_calls=1`.

---

## PHASE 3: Realistic Failures and Harder Tasks

- [x] **P3.1 — Seeded fault injection** (`status: done`, branch `phase-3-faults-and-tasks`)
  - **Acceptance criteria:** Deterministic seeded fault injector (`random.Random(seed)`) supporting `timeout`, `rate_limit`, `malformed_response`, `partial_data`, and `silently_wrong_data` at configurable rates. Same seed reproduces identical failure schedules.
  - **Notes:** Added `agentbench/fault_injection.py` (`FaultConfig`, `wrap_registry_with_faults`) returning `(wrapped_registry, fault_log)`. Zero `"retry"` hints in injected error text.

- [x] **P3.2 — Expand to 50–100 harder tasks** (`status: done`, branch `phase-3-faults-and-tasks`)
  - **Acceptance criteria:** 50–100 tasks including multi-step tool chains, distractor tools, ambiguous requests, and impossible tasks. Every solvable task's expected answer is validated by automated tests executing the reference solution.
  - **Notes:** Added `benchmarks/v2_tasks.py` with 60 tasks (12 calc, 8 unit, 6 lookup, 10 multi-step chains, 8 distractors, 6 ambiguous, 10 impossible). `tests/test_v2_tasks.py` executes every reference solution and confirms `grade_run().passed is True`.

---

## PHASE 4: Rigor and Models

- [x] **P4.1 — 5+ trials, paired comparisons, and confidence intervals** (`status: done`, branch `phase-4-rigor-and-models`)
  - **Acceptance criteria:** Automated runner/analyzer executes 5+ trials per configuration, computes paired comparisons (e.g., McNemar / paired bootstrap or exact sign test using stdlib) and Wilson 95% CIs.
  - **Notes:** Added pure-stdlib `mcnemar_exact_p_value()` and `compare_paired_outcomes()` with Wilson 95% CIs in `agentbench/analyze_experiments.py`. `--trials N` supported in CLI/runner. Live 5-trial Ollama sweep NOT run here (would take ~1+ hour locally) — marked `BLOCKED` until scheduled by user.

- [x] **P4.2 — Resource & cost metrics** (`status: done`, branch `phase-4-rigor-and-models`)
  - **Acceptance criteria:** Record prompt/completion tokens (where reported by provider, `None` when unavailable — never fabricated), latency, cost per success, and wasted calls per run/summary.
  - **Notes:** Captured `prompt_eval_count`/`eval_count` in `OllamaModel.last_usage`, `prompt_tokens`/`completion_tokens` in `OpenAICompatibleAdapter.last_usage`, `llm_calls` & `wasted_retries` in runners, and `cost_per_success()` in `analyze_experiments.py`.

- [x] **P4.3 — Provider adapters for hosted and larger local models** (`status: done`, branch `phase-4-rigor-and-models`)
  - **Acceptance criteria:** Clean adapter interface reading API keys from environment variables only (never logged/saved), with mock unit tests. Ask user before executing any paid API run.
  - **Notes:** Added stdlib `OpenAICompatibleAdapter` in `agentbench/providers.py` (supports OpenAI, Groq, Together, OpenRouter, vLLM, LM Studio). Tested with mocked HTTP in `tests/test_providers.py`. No paid API calls executed.

- [x] **P4.4 — Full run provenance metadata** (`status: done`, branch `phase-4-rigor-and-models`)
  - **Acceptance criteria:** Every v2 result JSON records `schema_version`, `model`, `model_version` (when exposed), `seed`, full `config`, `policy`, and `git_commit` (plus `dirty` flag).
  - **Notes:** Added `agentbench/provenance.py` (`collect_provenance()`) and wired into both `benchmark_runner.py` and `real_model_runner.py`.

---

## PHASE 5: Presentation

- [x] **P5.1 — HTML report with charts and failure traces** (`status: done`, branch `phase-5-presentation`)
  - **Acceptance criteria:** Generator producing a self-contained HTML report (zero external build step) with policy/model comparison charts (with CIs) and expandable step-by-step failure traces.
  - **Notes:** Reads directly from saved v2 JSON files.

- [x] **P5.2 — Rewrite README for v2 honesty and clarity** (`status: done`, branch `phase-5-presentation`)
  - **Acceptance criteria:** README covers problem, 30-second quickstart, methodology (grader separation, policies, fault model), v2 results with uncertainty (and transient sanity-check framed honestly), limitations, and v1 archive note.
  - **Notes:** Use the pitch: *"A test harness that shows when retrying helps a tool-using agent, and when it only adds cost."*

- [x] **P5.3 — Claim-to-file verification check** (`status: done`, branch `phase-5-presentation`)
  - **Acceptance criteria:** Automated check (or documented audit script/test) verifying every numeric claim in README traces to a specific saved JSON file in `results/`.
  - **Notes:** No hand-edited or unverified numbers.

- [x] **P5.4 — Suggest 3 alternative project names** (`status: done`, awaiting user choice before any rename)
  - **Acceptance criteria:** Present 3 distinct names avoiding collision with the established `AgentBench` research benchmark, with brief rationale. Wait for user approval before any rename.
  - **Notes:** Do not rename repo/package without approval.
