# AgentBench Lite

[![CI](https://github.com/SivaPanyam/AgentBench-Lite/actions/workflows/ci.yml/badge.svg)](https://github.com/SivaPanyam/AgentBench-Lite/actions/workflows/ci.yml)

**A reproducible benchmark framework for evaluating the reliability and bounded recovery behavior of tool-using AI agents.**

AgentBench Lite investigates how bounded corrective recovery affects the reliability of agents that interact with tools. It provides **two complementary evaluation tracks**:

1. **Track A — Deterministic Agent Evaluation (`MockModel`)**: Scripted action sequences that test every agent state transition, validation rule, error code, retry bound, step limit, and recovery path with 100% reproducibility.
2. **Track B — Real-Model Evaluation (`OllamaModel`)**: Live local-LLM evaluation using Ollama structured JSON outputs on unambiguous natural-language tasks (`benchmarks/real_model_tasks.py`).

## Table of Contents

- [Why Use AgentBench Lite?](#why-use-agentbench-lite)
- [Research Question](#research-question)
- [Architecture](#architecture)
- [How the Agent Works](#how-the-agent-works)
- [Tool Execution, Validation, and Recovery](#tool-execution-validation-and-recovery)
- [Two Evaluation Tracks](#two-evaluation-tracks)
- [Project Structure](#project-structure)
- [Requirements & Installation](#requirements--installation)
- [Local Ollama Setup](#local-ollama-setup)
- [Running the Tests](#running-the-tests)
- [Running Deterministic Experiments (Track A)](#running-deterministic-experiments-track-a)
- [Running Real-Model Experiments (Track B)](#running-real-model-experiments-track-b)
- [Interpreting Results & Failure Classifications](#interpreting-results--failure-classifications)
- [Experimental Findings](#experimental-findings)
- [Current Limitations](#current-limitations)
- [Future Improvements](#future-improvements)

## Why Use AgentBench Lite?

Most LLM agent demos only test the "happy path." In production, tool calls fail—APIs time out, models pass wrong argument types, or fallback instructions are ignored—and naive retry loops burn latency and tokens without improving outcomes.

**AgentBench Lite** is built for:

- **AI Engineers building tool-using agents**: Test whether your retry policy, loop guard (`stop_on_repeat`), and schema validation actually improve reliability before deploying, rather than guessing.
- **Model Evaluators & Teams choosing small/local models**: Compare local models (e.g., `llama3.2:latest` vs. `qwen2.5:3b`) offline on Ollama using reproducible tasks and structured failure taxonomy (`unknown_tool`, `validation_error`, `execution_error`, `invalid_action`, `step_limit`).
- **Researchers studying agent recovery**: Separate **transient infrastructure failures** (where bounded retries lift completion from 0% to 100%) from **semantic fallback failures** (where recovery depends on model reasoning), without needing paid cloud APIs or complex external sandboxes.

## Research Question

**Does a recovery-enabled LLM agent perform more reliably than a baseline agent when executing tool-based tasks, and under which failure conditions does recovery actually help?**

AgentBench Lite compares two strategies on identical tasks with isolated fresh registries:

- **`baseline`**: Executes without corrective retries after tool failures (`strategy="baseline"`).
- **`recovery`**: Allows up to `max_retries=1` bounded corrective retry for eligible tool failures, subject to `max_steps` (`strategy="recovery"`).

## Architecture

```text
Benchmark Task (Track A: tasks.py | Track B: real_model_tasks.py)
        │
        ▼
  run_agent()  (agentbench/agent.py)
        │
        ▼
ModelInterface (MockModel | OllamaModel two-stage JSON schema)
        │
        ▼
_valid_action() ──(malformed / None)──▶ status = "invalid_action"
        │
        ▼
execute_tool() (agentbench/execution.py)
  ├── ToolRegistry lookup ──(missing)──▶ error: "unknown_tool"
  ├── validate_arguments() ──(schema)──▶ error: "validation_error"
  └── tool.function(**args) ──(exc)────▶ error: "execution_error"
        │
        ├── success & matches expected_result ──▶ status = "success"
        ├── success & wrong result ──▶ "tool_success_incomplete"
        │                              (flags repeated_action; optional stop_on_repeat)
        └── eligible failure & recovery & retries_used < max_retries
                │
                ▼
        Corrective Retry (error_feedback passed to model)
```

## How the Agent Works

In `agentbench/agent.py`, `run_agent()` executes a bounded loop up to `AgentConfig.max_steps` (default `5`):

1. **Model invocation**: Calls `model.next_action(task, available_tools, observations, error_feedback, retries_remaining)`. Any raised exception terminates with `status="model_error"` without leaking internal exception details.
2. **Action validation**: `_valid_action()` verifies that the returned object is an `AgentAction` with a non-empty string `tool_name` and a string-keyed `arguments` dict. Otherwise, the agent terminates with `status="invalid_action"`.
3. **Completion detection**: `task_complete` is `True` only when `tool_result.success` is `True` and `_results_match(tool_result.result, expected_result)` passes (strictly distinguishing `bool` from `int`).
4. **Incomplete tool calls & repeat detection**: If a tool succeeds with the wrong result, `outcome` is recorded as `"tool_success_incomplete"`. If the exact `(tool_name, arguments)` pair was already tried, `observation["repeated_action"] = True` and a corrective note are attached; when `AgentConfig.stop_on_repeat=True` (enabled in `real_model_runner.py`), the agent terminates with `status="failed"` rather than burning remaining steps.
5. **Step-limit enforcement**: Exhausting `max_steps` (or failing on the final allowed step when a retry would be needed) terminates with `status="step_limit"`.

## Tool Execution, Validation, and Recovery

### Tools (`agentbench/tools.py`)

| Tool | Functionality | Error Conditions |
| --- | --- | --- |
| `calculator` | `add`, `subtract`, `multiply`, `divide` | Boolean operands (`TypeError`), unsupported operation (`ValueError`), division by zero (`ZeroDivisionError`) |
| `unit_converter` | `km` ↔ `miles`, `celsius` ↔ `fahrenheit` (with case/whitespace/alias normalization, rounded to 4 decimals) | Non-numeric/boolean `value` (`TypeError`), unsupported unit pair (`ValueError`) |
| `mock_lookup` | Case-insensitive lookup for `python`, `java`, `pytest` | Empty key (`ValueError`), unknown key (`KeyError`) |

### Validation (`agentbench/validation.py`)

`validate_arguments()` enforces:
- Dictionary arguments (`invalid_arguments`)
- Required keys present (`missing_argument`)
- No extra keys (`unexpected_argument`)
- Exact Python types, rejecting `bool` for `int`/`float` (`invalid_argument_type`)

### Recovery (`agentbench/agent.py`)

Only errors in `ELIGIBLE_RETRY_ERRORS` (`{"unknown_tool", "validation_error", "execution_error"}`) trigger a corrective retry when `strategy == "recovery"` and `retries_used < max_retries` (`max_retries` is bounded to `0` or `1`). On retry, `error_feedback = {"code": ..., "message": ...}` is passed to the model.

## Two Evaluation Tracks

### Track A — Deterministic (`benchmarks/tasks.py`, `agentbench/benchmark_runner.py`)
- **31 tasks** across 12 represented categories (`calculator`, `unit_conversion`, `mock_lookup`, `tool_selection`, `unknown_tool`, `validation_failure`, `execution_failure`, `malformed_action`, `recovery_success`, `recovery_failure`, `step_limit`, `retry_exhaustion`; `VALID_CATEGORIES` also defines `model_failure`, which is covered in `tests/test_agent.py`).
- Uses `MockModel` with scripted `AgentAction` tuples (and malformed strings / `None` for invalid-action tests).
- Verifies agent state transitions, error taxonomy, retry limits, and step limits deterministically.

### Track B — Real-Model (`benchmarks/real_model_tasks.py`, `agentbench/real_model_runner.py`, `agentbench/ollama_model.py`)
- **20 natural-language tasks** designed specifically for live LLM evaluation:
  - 13 core tool-use tasks (`calculator`, `unit_conversion`, `mock_lookup`)
  - 3 impossible-request `execution_failure` tasks (divide by zero, missing lookup key, unsupported unit conversion)
  - 3 `recovery_success` tasks (explicit initial-failure + fallback instructions)
  - 1 `recovery_failure` task (both initial and fallback actions fail)
- `OllamaModel` uses a two-stage `/api/chat` structured-output pipeline (`temperature=0`):
  - **Stage 1**: Selects `tool_name` constrained by JSON Schema `enum` of available tools.
  - **Stage 2**: Generates `arguments` constrained by per-tool JSON Schema (`additionalProperties: False`, all properties `required`, `calculator.operation` enum).
- Track B avoids expecting `OllamaModel` to produce `unknown_tool` or `malformed_action`, which are structurally prevented by its JSON Schema constraints.

## Project Structure

```text
AgentBench Lite/
├── agentbench/
│   ├── __init__.py
│   ├── agent.py                # AgentAction, MockModel, AgentConfig, run_agent
│   ├── analyze_experiments.py  # Multi-trial & cross-model summary aggregator
│   ├── benchmark.py            # BenchmarkTask, VALID_CATEGORIES, validate_benchmark
│   ├── benchmark_runner.py     # Track A deterministic runner & JSON persistence
│   ├── cli.py                  # Unified shortcut-first `agentbench` CLI
│   ├── execution.py            # ToolResult, create_default_registry, execute_tool, transient-failure wrapper
│   ├── ollama_model.py         # OllamaModel two-stage structured-output adapter
│   ├── real_model_runner.py    # Track B live-model runner & CLI
│   ├── tools.py                # Tool, ToolRegistry, calculator, unit_converter, mock_lookup
│   └── validation.py           # ValidationError, validate_arguments
├── benchmarks/
│   ├── tasks.py                # Track A: 31 deterministic benchmark tasks
│   └── real_model_tasks.py     # Track B: 20 real-model natural-language tasks
├── experiments/
│   └── FINDINGS.md             # Generated cross-model & transient-failure report
├── results/
│   ├── benchmark_*.json        # Preserved Track A deterministic runs
│   ├── repro_check/            # Track A reproducibility verification (run_a == run_b)
│   └── real_model/             # Preserved Track B / Phase 5 live-model runs
├── tests/
│   ├── test_agent.py
│   ├── test_analyze_experiments.py
│   ├── test_benchmark.py
│   ├── test_benchmark_runner.py
│   ├── test_execution.py
│   ├── test_ollama_model.py
│   ├── test_real_model_runner.py
│   ├── test_tools.py
│   └── test_validation.py
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   └── bug_report.yml
│   ├── PULL_REQUEST_TEMPLATE.md
│   ├── dependabot.yml
│   └── workflows/
│       └── ci.yml              # Lint, mypy, Python 3.11/3.12 coverage, reproducibility check
├── .gitignore
├── CHANGELOG.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── examples/
│   └── custom_model_demo.py    # 30-second quickstart (custom tool + model, no Ollama)
└── README.md
```

## Requirements & Installation

- Python 3.11+ (verified on Python 3.12.10)
- `pip`
- Ollama (required only for live Track B runs)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

### 30-Second Quickstart (No Ollama Required)

Run the custom-tool + custom-model demo immediately after cloning:

```powershell
agentbench demo
# or without installing:
python -m agentbench.cli demo
```

### Unified CLI Shortcuts (`agentbench`)

| Shortcut | What It Does | Example |
| --- | --- | --- |
| `agentbench demo` | 1-second transient-failure demo (no Ollama needed) | `agentbench demo` |
| `agentbench doctor` | Check Python, datasets, and local Ollama models | `agentbench doctor` |
| `agentbench det` | Run Track A deterministic suite (31 tasks) | `agentbench det` |
| `agentbench llm` | Run Track B live-model suite (`-m`, `-t`, `-n`, `-l`) | `agentbench llm -m qwen2.5:3b -t -l 6` |
| `agentbench compare` | Print cross-model table & optionally save report | `agentbench compare --save experiments/FINDINGS.md` |
| `agentbench inspect` | Inspect step-by-step traces & errors for a run | `agentbench inspect --failures-only` |

## Local Ollama Setup

1. Install Ollama and ensure the local server is running (`http://localhost:11434`).
2. Pull the benchmarked model:

```powershell
ollama pull llama3.2:latest
ollama list
```

## Running the Tests

Run the full automated test suite (170 tests, no live Ollama server required):

```powershell
python -m pytest -q
```

## Running Deterministic Experiments (Track A)

```powershell
python -m agentbench.benchmark_runner
```

Outputs are written to `results/benchmark_results_<run_id>.json` and `results/benchmark_summary_<run_id>.json` with overwrite protection.

## Running Real-Model Experiments (Track B)

Run the Track B dataset against `llama3.2:latest` with a unique `--run-id`:

```powershell
python -m agentbench.real_model_runner --model llama3.2:latest --strategy both --dataset track_b --timeout 120 --run-id my-track-b-run
```

Optional flags:
- `--dataset track_b|track_a`: Select Track B (`REAL_MODEL_TASKS`, default) or Track A (`BENCHMARK_TASKS`, for historical comparison).
- `--strategy baseline|recovery|both`: Select which strategies to run.
- `--limit N`: Run only the first `N` tasks for smoke testing.
- `--transient-failures`: Inject a simulated transient `execution_error` on the first call to each tool to isolate transient-error recovery.
- `--trials N`: Run `N` repeated trials (`<run-id>-t1` .. `<run-id>-tN`) for variance analysis.
- `--timeout SECONDS`: Per-request Ollama HTTP timeout (default `120`).

Generate a cross-model and multi-trial Markdown report from `results/real_model/`:

```powershell
python -m agentbench.analyze_experiments --output experiments/FINDINGS.md
```

## Extending & Upgrading AgentBench Lite

AgentBench Lite is designed as a modular harness—you can swap models, tools, or task suites without touching the core agent loop:

1. **Plug in any LLM (OpenAI, Anthropic, Gemini, vLLM)**: Implement `ModelInterface.next_action(task, available_tools, observations, error_feedback, retries_remaining) -> AgentAction` and pass it to `run_agent()`.
2. **Add your own tools**: Register any Python function on `ToolRegistry` via `Tool(name=..., description=..., argument_schema=..., function=...)`.
3. **Simulate flaky infrastructure**: Wrap any `ToolRegistry` with `wrap_registry_with_transient_failures(registry, fail_count=1)` to benchmark retry resilience.
4. **Add new benchmark tasks**: Append `BenchmarkTask(...)` entries to `benchmarks/real_model_tasks.py` (or pass a custom tuple to `run_real_model_benchmark()`).

See [examples/custom_model_demo.py](examples/custom_model_demo.py) for a complete runnable 50-line example.

## Interpreting Results & Failure Classifications

Both runners write detailed per-task traces (`history`) and aggregated summaries:
- **`completion_rate`**: Fraction of tasks ending with `status == "success"` and `result == expected_result`.
- **`expected_status_matches`**: Runs matching strategy-specific expected terminal status (`recovery_success` tasks expect `failed` under `baseline` and `success` under `recovery`).
- **`total_steps` / `total_retries`**: Execution overhead of the strategy.
- **`total_repeated_actions`** (Track B): Count of duplicate `(tool_name, arguments)` calls within a task.
- **`recovery_triggered_count` / `recovered_after_failure_count` / `recovery_success_rate`** (Track B): How often recovery was invoked and how often the corrective retry succeeded.
- **Error codes**: `unknown_tool`, `validation_error`, `execution_error`, `malformed_action`, `model_error`.

## Experimental Findings

### Track A — Deterministic (`20261128T133055Z`, 31 tasks)

| Metric | Baseline | Recovery |
| --- | ---: | ---: |
| Completed tasks | 15 / 31 (48.4%) | 18 / 31 (58.1%) |
| Status mismatches | 0 | 0 |
| Total steps | 31 | 36 |
| Total retries | 0 | 5 |

Recovery adds **+9.68 percentage points** in the deterministic suite at the cost of 5 additional steps and 5 retries, with 100% status agreement.

### Side-by-Side Comparison Across Tracks & Failure Regimes

| Evaluation Track / Regime | Model | Tasks | Baseline | Recovery | Uplift | Steps (B/R) | Recovery Success |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Track A: Deterministic** (`20261128T133055Z`) | `MockModel` | 31 | 15/31 (48.4%) | 18/31 (58.1%) | **+9.68 pp** | 31 / 36 | 3/5 (60.0%) |
| **Track B: Semantic Fallback** (`track-b-llama32-20261128`) | `llama3.2:latest` | 20 | 13/20 (65.0%) | 14/20 (70.0%) | **+5.00 pp** | 20 / 28 | 1/7 (14.3%) |
| **Track B: Semantic Fallback** (`track-b-qwen25-3b-20261128`) | `qwen2.5:3b` | 20 | 13/20 (65.0%) | 15/20 (75.0%) | **+10.00 pp** | 20 / 27 | 2/7 (28.6%) |
| **Track B: Transient Failures** (`transient-llama32-20261128`) | `llama3.2:latest` | 6 | 0/6 (0.0%) | 6/6 (100.0%) | **+100.00 pp** | 6 / 12 | 6/6 (100.0%) |
| **Track B: Transient Failures** (`transient-qwen25-3b-20261128`) | `qwen2.5:3b` | 6 | 0/6 (0.0%) | 6/6 (100.0%) | **+100.00 pp** | 6 / 12 | 6/6 (100.0%) |

**Key findings**:
1. **Bounded recovery excels on transient failures**: When tools fail transiently on the first attempt (`execution_error`), `max_retries=1` lifts completion from **0.0% to 100.0%** across both `llama3.2:latest` and `qwen2.5:3b`.
2. **Semantic fallback depends on model reasoning**: When recovery requires pivoting to a *different* fallback tool/argument (`rm_rec_001`–`003`), `qwen2.5:3b` (`28.6%` recovery success, `+10.00 pp` overall) outperforms `llama3.2:latest` (`14.3%` recovery success, `+5.00 pp` overall).
3. **Prompt grounding eliminates anchoring**: Removing a hardcoded `10 + 5` example from `OllamaModel` yielded **13/13 (100%)** 1-step accuracy on all core tasks for both models.
4. *(Full aggregated tables are in [experiments/FINDINGS.md](experiments/FINDINGS.md); historical Phase 5 runs remain preserved in `results/real_model/`.)*

## Current Limitations

- **3B-class local models**: Track B results evaluate `llama3.2:latest` and `qwen2.5:3b`; larger models (7B–70B+) may exhibit higher semantic-fallback recovery rates.
- **Single-trial Track B runs**: Live LLM inference is stochastic; multi-trial runs (`analyze_experiments.py`) are supported but only single Track B trials were executed per regime here.
- **Bounded retry budget (`max_retries <= 1`)**: Multi-step recovery chains requiring more than one retry are not evaluated.
- **Local deterministic tools**: External network APIs, authentication failures, and rate-limit headers are not evaluated beyond simulated transient `execution_error` injection.

## Future Improvements

- Multi-trial (3–5x) Track B sweeps with `analyze_experiments.py` to compute confidence intervals.
- Evaluating larger tool-calling models (7B+ / cloud APIs) on the same Track B suite.
- Multi-hop tasks requiring chained tool calls across `calculator`, `unit_converter`, and `mock_lookup`.
