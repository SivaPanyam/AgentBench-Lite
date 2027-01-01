# AgentBench Lite

[![CI](https://github.com/SivaPanyam/AgentBench-Lite/actions/workflows/ci.yml/badge.svg)](https://github.com/SivaPanyam/AgentBench-Lite/actions/workflows/ci.yml)

**A test harness that shows when retrying helps a tool-using agent, and when it only adds cost.**

> **Naming note:** *AgentBench Lite* is an independent, lightweight retry-reliability harness and is **not** affiliated with the academic `AgentBench` suite. Alternative rename candidates are listed in [ROADMAP.md](ROADMAP.md).

## Problem

Agents fail when tool calls fail—timeouts, rate limits, malformed payloads, bad arguments, or impossible requests. Teams often add retries blindly without knowing whether they fix the failure or only burn latency and tokens.

AgentBench Lite isolates that question:

**Which failures can a plain code-level retry fix, and when does calling the LLM again to recover beat it?**

## 30-Second Quickstart (No Ollama Required)

```powershell
python -m pip install -e ".[dev]"
agentbench demo          # 1-second transient-failure sanity check
agentbench det           # reproducible v2 deterministic suite (31 tasks)
python -m pytest -q      # full automated test suite
```

Unified CLI shortcuts (`agentbench`):

| Command | Purpose |
| --- | --- |
| `agentbench demo` | 1-second transient-failure demo (no Ollama needed) |
| `agentbench doctor` | Check Python, datasets, and local Ollama models |
| `agentbench det` | Run Track A deterministic benchmark (`results/v2/`) |
| `agentbench llm -d v2 -p all --seed 42 --timeout-rate 0.2` | Run all 4 policies with seeded fault injection |
| `agentbench llm --provider openai_compat -m gpt-4o-mini` | Run hosted / OpenAI-compatible model (env-var key) |
| `agentbench pair <results.json> no_retry llm_retry` | Exact two-sided McNemar paired comparison |
| `agentbench html --output experiments/report.html` | Standalone HTML report (defaults to latest v2) |
| `agentbench compare --save experiments/FINDINGS.md` | Compare v2 runs only (never mixes v1 and v2) |
| `agentbench inspect --failures-only` | Step-by-step traces (defaults to latest v2) |

## v2 Methodology (Grader-Separated)

1. **No answer-key leakage:** `run_agent()` (`agentbench/agent.py`) never accepts or sees `expected_result`. The model must explicitly end with `FinalAnswer(value)` or `GiveUp(reason)`. Post-hoc grading happens strictly in `agentbench/grader.py` (`grade_run()`).
2. **Solvable vs. impossible reported separately:** Impossible tasks pass when the agent abstains with `GiveUp`. They are never pooled into the solvable denominator.
3. **Recovery success over recoverable failures only:** `recovery_success_rate` counts only *solvable* tasks where a retry fired; retries on impossible tasks are reported separately as `wasted_retries`.
4. **Four retry policies (`AgentConfig.strategy`):**
   - `no_retry` (alias `baseline`): stop on first tool error.
   - `blind_retry`: re-execute the exact same call in code on `"transient"` errors (**0 extra LLM calls**).
   - `llm_retry` (alias `recovery`): call the LLM with structured `error_feedback` (`code`, `error_class`, `message`).
   - `backoff_retry`: code-level retry on `"transient"` errors with exponential backoff (`sleep_fn` injectable for tests).
5. **Realistic seeded fault injection (`agentbench/fault_injection.py`):** Configurable, reproducible `random.Random(seed)` rates for `timeout`, `rate_limit`, `malformed_response`, `partial_data`, and `silently_wrong_data`—with **zero** `"retry"` hints in error messages.
6. **Harder task suite (`benchmarks/v2_tasks.py`):** 60 tasks (50 solvable including 10 multi-step chains, 8 distractor-context, 6 ambiguous; plus 10 impossible), every reference solution validated by `tests/test_v2_tasks.py`.
7. **Provenance & providers:** Every v2 artifact records `schema_version`, `git_commit`, `git_dirty`, `python_version`, `seed`, `policy`, and `config` (`agentbench/provenance.py`). `OpenAICompatibleAdapter` (`agentbench/providers.py`) reads API keys strictly from env vars and captures token usage without ever saving secrets.

## Verified v2 Deterministic Harness Check (Scripted Actions)

> **Important:** These numbers come from **scripted `MockModel` actions** and are a harness sanity check only—they are **not evidence of real LLM performance or recovery gain**.

Source file: [`results/v2/benchmark_summary_v2-det-fair.json`](results/v2/benchmark_summary_v2-det-fair.json) (HTML report with SVG charts & failure traces: [`experiments/report.html`](experiments/report.html)).

| Strategy | All Tasks | Solvable Tasks | Impossible Abstained | Recovery Success (Recoverable Only) | Wasted Retries | Steps | Retries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` (`no_retry`) | 24/31 (77.4%) | 18/19 (94.7%) | 6/12 (50.0%) | 0/0 (0.0%) | 0 | 64 | 0 |
| `recovery` (`llm_retry`) | 24/31 (77.4%) | 18/19 (94.7%) | 6/12 (50.0%) | 3/3 (100.0%) | 8 | 64 | 11 |

*(Under fair policy semantics, every policy passes tool errors back to the model so it can `GiveUp`, `FinalAnswer`, or pick a different call; policies differ only in whether and how the exact same failed call may be repeated. Prior runs `v2-det-baseline` and `v2-det-giveup` are preserved untouched.)*

## v1 Archive (Do Not Compare Directly With v2)

All pre-v2 live-model files in `results/real_model/` were produced under the **v1** loop (where `expected_result` was checked inside `run_agent()` and the transient injector message included a `"retry the tool call"` hint). They are preserved untouched for auditability:

- **Sanity check (transient failure, 6 core tasks, `transient-*-20261128`):** Built to fail once per tool, so `0/6` → `6/6` only confirms the retry loop executes—it is **not** a generalization finding.
- **Single-trial semantic fallback (`track-b-*-20261128`, 20 tasks: 16 solvable, 4 impossible):**
  - `llama3.2:latest`: `13/20` baseline → `14/20` recovery; **1/3** on recoverable fallback tasks (1/7 including impossible tasks).
  - `qwen2.5:3b`: `13/20` baseline → `15/20` recovery; **2/3** on recoverable fallback tasks (2/7 including impossible tasks).
  - With `n=1` trial and overlapping 95% Wilson CIs (`[48%–85%]` vs. `[53%–89%]`), this does **not** statistically rank `qwen2.5:3b` above `llama3.2:latest`.

## Limitations

- **Live v2 multi-trial sweeps not yet executed:** `benchmarks/v2_tasks.py` and the 4-policy harness are implemented and unit-tested, but a 5+ trial live Ollama sweep has not been run yet.
- **Small local models:** Earlier v1 runs tested only 3B-class models (`llama3.2:latest`, `qwen2.5:3b`).
- **Local tools:** Real external HTTP APIs and rate-limit headers are simulated via `fault_injection.py`.

## Project Layout

```text
agentbench/
  agent.py                # Grader-free loop, 4 policies, FinalAnswer/GiveUp, llm_calls
  grader.py               # Post-hoc grade_run() and strict results_match()
  execution.py            # ToolResult, error_class (transient/permanent), TransientToolError
  fault_injection.py      # Seeded FaultConfig (5 fault types) + auditable fault_log
  tools.py                # calculator, unit_converter (aliases), mock_lookup
  validation.py           # Strict argument schema validator
  ollama_model.py         # Two-stage structured Ollama adapter + token usage
  providers.py            # Stdlib OpenAI-compatible adapter (env-var API keys)
  provenance.py           # git commit, dirty flag, python version, seed, config
  benchmark.py            # BenchmarkTask with solvability ("solvable"|"impossible")
  benchmark_runner.py     # Track A deterministic v2 runner (results/v2/)
  real_model_runner.py    # Track B live-model v2 runner (results/v2/real_model/)
  analyze_experiments.py  # Wilson 95% CIs + exact McNemar paired tests
  html_report.py          # Standalone HTML report (inline SVG charts + traces)
  cli.py                  # Unified `agentbench` CLI
benchmarks/
  tasks.py                # 31 deterministic Track A tasks (v2)
  real_model_tasks.py     # 20 Track B tasks (16 solvable, 4 impossible)
  v2_tasks.py             # 60 validated v2 tasks (chains, distractors, ambiguous, impossible)
```

## License

MIT — see [LICENSE](LICENSE).
