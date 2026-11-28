# AgentBench Lite

**A reproducible benchmark framework for evaluating the reliability and bounded recovery behavior of tool-using AI agents.**

AgentBench Lite investigates how bounded corrective recovery affects the reliability of agents that interact with tools. It provides **two complementary evaluation tracks**:

1. **Track A — Deterministic Agent Evaluation (`MockModel`)**: Scripted action sequences that test every agent state transition, validation rule, error code, retry bound, step limit, and recovery path with 100% reproducibility.
2. **Track B — Real-Model Evaluation (`OllamaModel`)**: Live local-LLM evaluation using Ollama structured JSON outputs on unambiguous natural-language tasks (`benchmarks/real_model_tasks.py`).

## Table of Contents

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
│   ├── benchmark.py            # BenchmarkTask, VALID_CATEGORIES, validate_benchmark
│   ├── benchmark_runner.py     # Track A deterministic runner & JSON persistence
│   ├── execution.py            # ToolResult, create_default_registry, execute_tool
│   ├── ollama_model.py         # OllamaModel two-stage structured-output adapter
│   ├── real_model_runner.py    # Track B live-model runner & CLI
│   ├── tools.py                # Tool, ToolRegistry, calculator, unit_converter, mock_lookup
│   └── validation.py           # ValidationError, validate_arguments
├── benchmarks/
│   ├── tasks.py                # Track A: 31 deterministic benchmark tasks
│   └── real_model_tasks.py     # Track B: 20 real-model natural-language tasks
├── results/
│   ├── benchmark_*.json        # Preserved Track A deterministic runs
│   ├── repro_check/            # Track A reproducibility verification (run_a == run_b)
│   └── real_model/             # Preserved Track B / Phase 5 live-model runs
├── tests/
│   ├── test_agent.py
│   ├── test_benchmark.py
│   ├── test_benchmark_runner.py
│   ├── test_execution.py
│   ├── test_ollama_model.py
│   ├── test_real_model_runner.py
│   ├── test_tools.py
│   └── test_validation.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Requirements & Installation

- Python 3.12+ (verified on Python 3.12.10)
- `pip`
- Ollama (required only for live Track B runs)

```powershell
cd "C:\Users\sivap\OneDrive\Desktop\AgentBench Lite"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Local Ollama Setup

1. Install Ollama and ensure the local server is running (`http://localhost:11434`).
2. Pull the benchmarked model:

```powershell
ollama pull llama3.2:latest
ollama list
```

## Running the Tests

Run the full automated test suite (161 tests, no live Ollama server required):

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
- `--timeout SECONDS`: Per-request Ollama HTTP timeout (default `120`).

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

### Track B — Live `llama3.2:latest` (`track-b-llama32-20261128`, 20 tasks)

| Metric | Baseline | Recovery |
| --- | ---: | ---: |
| Completed tasks | 13 / 20 (65.0%) | 14 / 20 (70.0%) |
| Expected-status matches | 20 / 20 (100.0%) | 18 / 20 (90.0%) |
| Total steps | 20 | 28 |
| Total retries | 0 | 7 |
| Repeated actions | 0 | 4 |
| Recovery success rate | — | 1 / 7 (14.3%) |
| Avg elapsed time | 42.29 s | 27.61 s |

**Key observations**:
1. **Prompt grounding matters**: Removing a hardcoded `10 + 5` example from `OllamaModel` eliminated earlier prompt-anchoring hallucinations, yielding **13/13 (100%)** 1-step accuracy on all core arithmetic, unit-conversion, and lookup tasks.
2. **Recovery helps selectively**: On `rm_rec_001` (divide by zero followed by fallback addition), `baseline` failed while `recovery` succeeded at step 2 (+5.0 pp overall completion).
3. **Recovery overhead on impossible or complex fallback tasks**: On impossible requests (`rm_fail_001`–`003`) and `rm_rec_002`–`003`, `recovery` triggered 7 retries (14.3% recovery success rate) and 4 repeated actions, increasing total steps from 20 to 28.
4. *(Historical Phase 5 runs on `BENCHMARK_TASKS` such as `phase5-alias-fix-20261022` are preserved unmodified in `results/real_model/` for comparison.)*

## Current Limitations

- **Single local model tested**: Track B results reflect `llama3.2:latest` (3B-class); larger models may exhibit higher recovery success rates.
- **Single-trial live evaluation**: Live LLM inference is stochastic; repeated trials are needed for statistical confidence intervals.
- **Bounded retry budget (`max_retries <= 1`)**: Multi-step recovery chains requiring more than one retry are not evaluated.
- **Local deterministic tools**: Networked/flaky external APIs and transient I/O errors are not simulated.

## Future Improvements

- Multi-trial Track B runner with variance and confidence-interval reporting.
- Cross-model Track B comparison (e.g., `qwen2.5:3b`, `gemma3:1b`, larger tool-use models).
- Transient failure injection (e.g., simulated flaky tool calls) to isolate genuine transient-error recovery from semantic fallback recovery.
