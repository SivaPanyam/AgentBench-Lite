# Changelog

All notable changes to **AgentBench Lite** are documented in this file.

## [0.3.0] - 2027-01-01
### Added
- **Wilson 95% Confidence Intervals**: Pure-stdlib `wilson_ci_95()` in `agentbench/analyze_experiments.py` reporting `[low%–high%]` intervals on every run in `experiments/FINDINGS.md`.
- **Hardened GitHub Actions CI**: Split workflow into `quality` (`ruff` + `mypy`), `test` (Python `3.11` / `3.12` matrix with `pytest-cov` >= 80% threshold), and `smoke-reproducibility` (quickstart demos, deterministic run-A vs. run-B equality check, CLI `compare`/`inspect`/`doctor`).
- **GitHub Automation & Templates**: Added `.github/dependabot.yml`, `.github/PULL_REQUEST_TEMPLATE.md`, and `.github/ISSUE_TEMPLATE/bug_report.yml`.
- **Tooling Configuration**: Added `[tool.pytest.ini_options]`, `[tool.ruff]`, and `[tool.mypy]` configuration in `pyproject.toml` (`dev` extra: `pytest`, `pytest-cov`, `ruff`, `mypy`).

## [0.2.0] - 2026-11-28
### Added
- Unified zero-dependency `agentbench` CLI (`demo`, `det`, `llm`, `compare`, `inspect`, `doctor`).
- Two-track evaluation separating Track A deterministic (`benchmarks/tasks.py`) and Track B real-model (`benchmarks/real_model_tasks.py`).
- Transient-failure injection (`wrap_registry_with_transient_failures` and `--transient`).
- Cross-model evaluation (`llama3.2:latest` vs. `qwen2.5:3b`) and multi-trial `--trials` runner.
- Repeated-action detection and `stop_on_repeat` guard in `agentbench/agent.py`.
- Packaging (`pyproject.toml`), MIT `LICENSE`, `examples/custom_model_demo.py`, and initial CI workflow.

### Fixed
- Removed hardcoded `a=10, b=5, operation='add'` prompt leakage in `agentbench/ollama_model.py`.
- Removed duplicate imports and BOM in `agentbench/tools.py`.

## [0.1.0] - 2026-10-21
### Added
- Core deterministic agent loop, tool registry (`calculator`, `unit_converter`, `mock_lookup`), argument validation, bounded recovery (`max_retries <= 1`), 31-task benchmark dataset, JSON persistence, and initial test suite.
