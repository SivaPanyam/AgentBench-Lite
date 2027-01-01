
"""Run AgentBench Lite benchmarks using a real Ollama model.

Results are written separately from deterministic MockModel experiments.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any

from agentbench.agent import (
    SUPPORTED_STRATEGIES,
    AgentConfig,
    AgentResult,
    Strategy,
    canonical_strategy,
    run_agent,
)
from agentbench.benchmark import BenchmarkTask, validate_benchmark
from agentbench.execution import (
    create_default_registry,
    wrap_registry_with_transient_failures,
)
from agentbench.fault_injection import (
    FaultConfig,
    with_derived_seed,
    wrap_registry_with_faults,
)
from agentbench.grader import grade_run
from agentbench.ollama_model import OllamaModel
from agentbench.provenance import collect_provenance
from agentbench.providers import OpenAICompatibleAdapter


def _to_jsonable(value: Any) -> Any:
    """Convert dataclasses and common Python values into JSON-compatible data."""
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _to_jsonable(getattr(value, item.name))
            for item in fields(value)
        }

    if isinstance(value, dict):
        return {
            str(key): _to_jsonable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    return repr(value)


def _create_model(
    provider: str,
    model_name: str,
    timeout: float,
    base_url: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
) -> OllamaModel | OpenAICompatibleAdapter:
    """Instantiate the configured model provider adapter."""
    if provider == "ollama":
        if base_url:
            return OllamaModel(model=model_name, base_url=base_url, timeout=timeout)
        return OllamaModel(model=model_name, timeout=timeout)
    if provider == "openai_compat":
        return OpenAICompatibleAdapter(
            model=model_name,
            base_url=base_url or "https://api.openai.com/v1",
            api_key_env=api_key_env,
            timeout=timeout,
            input_cost_per_1m_tokens=input_cost_per_1m,
            output_cost_per_1m_tokens=output_cost_per_1m,
        )
    raise ValueError(f"Unsupported provider: {provider!r}")


def _expected_status_for_strategy(
    task: BenchmarkTask,
    strategy: str,
    transient_failures: bool = False,
) -> str:
    """Apply the expected-status policy used by the benchmark."""
    canon = canonical_strategy(strategy)
    if transient_failures and task.expected_status == "success":
        return "success" if canon != "no_retry" else "failed"

    return task.expected_status


def _run_one_task(
    task: BenchmarkTask,
    model_name: str,
    strategy: Strategy,
    timeout: float,
    transient_failures: bool = False,
    fault_config: FaultConfig | None = None,
    provider: str = "ollama",
    base_url: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
    backoff_base_seconds: float = 0.0,
    max_retries: int | None = None,
    trial_index: int = 1,
) -> dict[str, Any]:
    """Execute one benchmark task using the selected real model."""
    model = _create_model(
        provider=provider,
        model_name=model_name,
        timeout=timeout,
        base_url=base_url,
        api_key_env=api_key_env,
        input_cost_per_1m=input_cost_per_1m,
        output_cost_per_1m=output_cost_per_1m,
    )
    registry = create_default_registry()
    fault_log: list[dict[str, Any]] = []
    task_fault_seed: int | None = None
    if fault_config is not None:
        task_fault_cfg = with_derived_seed(fault_config, trial_index, task.task_id)
        task_fault_seed = task_fault_cfg.seed
        registry, fault_log = wrap_registry_with_faults(registry, task_fault_cfg)
    elif transient_failures:
        registry = wrap_registry_with_transient_failures(registry, fail_count=1)

    config = AgentConfig(
        strategy=strategy,
        max_steps=task.max_steps,
        max_retries=task.max_retries if max_retries is None else max_retries,
        stop_on_repeat=True,
        backoff_base_seconds=backoff_base_seconds,
    )

    start = time.perf_counter()

    result: AgentResult = run_agent(
        task=task.description,
        model=model,
        registry=registry,
        config=config,
    )

    grade = grade_run(
        result,
        expected_result=task.expected_result,
        solvability=task.solvability,
    )

    elapsed_seconds = time.perf_counter() - start
    expected_status = _expected_status_for_strategy(
        task, strategy, transient_failures=transient_failures
    )

    error_counts = Counter(
        (attempt.error or {}).get("code", "unknown_error")
        for attempt in result.history
        if attempt.error is not None
    )

    seen_calls: set[tuple[str | None, str]] = set()
    repeated_actions = 0
    for attempt in result.history:
        call_key = (
            attempt.tool_name,
            json.dumps(attempt.arguments, sort_keys=True, default=str),
        )
        if call_key in seen_calls:
            repeated_actions += 1
        else:
            seen_calls.add(call_key)

    recovery_triggered = result.retries_used > 0
    is_solvable = task.solvability == "solvable"
    recovered_after_failure = recovery_triggered and is_solvable and grade.passed

    usage = getattr(model, "last_usage", None)
    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    completion_tokens = (
        usage.get("completion_tokens") if isinstance(usage, dict) else None
    )

    return {
        "task_id": task.task_id,
        "description": task.description,
        "category": task.category,
        "solvability": task.solvability,
        "tags": list(task.tags),
        "model": model_name,
        "strategy": strategy,
        "expected_status": expected_status,
        "actual_status": result.status,
        "expected_status_match": result.status == expected_status,
        "expected_result": _to_jsonable(task.expected_result),
        "actual_result": _to_jsonable(result.result),
        "task_success": grade.passed,
        "grade_reason": grade.reason,
        "steps": result.steps,
        "llm_calls": result.llm_calls,
        "retries_used": result.retries_used,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "repeated_actions": repeated_actions,
        "recovery_triggered": recovery_triggered,
        "recovered_after_failure": recovered_after_failure,
        "elapsed_seconds": round(elapsed_seconds, 4),
        "error_counts": dict(sorted(error_counts.items())),
        "task_fault_seed": task_fault_seed,
        "fault_log": fault_log,
        "history": _to_jsonable(result.history),
    }


def _build_summary(
    records: list[dict[str, Any]],
    task_count: int,
    model_name: str,
    strategies: tuple[str, ...],
) -> dict[str, Any]:
    """Calculate overall and per-category metrics."""
    strategy_summaries: dict[str, Any] = {}

    for strategy in strategies:
        items = [
            record
            for record in records
            if record["strategy"] == strategy
        ]

        run_count = len(items)
        completed = sum(record["task_success"] for record in items)
        status_matches = sum(
            record["expected_status_match"] for record in items
        )

        status_counts = Counter(
            record["actual_status"] for record in items
        )
        category_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for record in items:
            category_groups[record["category"]].append(record)

        by_category: dict[str, Any] = {}

        for category, category_items in sorted(category_groups.items()):
            category_total = len(category_items)
            category_completed = sum(
                item["task_success"] for item in category_items
            )
            category_matches = sum(
                item["expected_status_match"]
                for item in category_items
            )

            by_category[category] = {
                "task_count": category_total,
                "completed_tasks": category_completed,
                "completion_rate": (
                    category_completed / category_total
                    if category_total
                    else 0.0
                ),
                "expected_status_matches": category_matches,
                "status_counts": dict(
                    sorted(
                        Counter(
                            item["actual_status"]
                            for item in category_items
                        ).items()
                    )
                ),
            }

        combined_errors: Counter[str] = Counter()
        for item in items:
            combined_errors.update(item["error_counts"])

        solvable_items = [
            item for item in items if item.get("solvability", "solvable") == "solvable"
        ]
        impossible_items = [
            item for item in items if item.get("solvability") == "impossible"
        ]
        solvable_completed = sum(item["task_success"] for item in solvable_items)
        impossible_abstained = sum(
            item["actual_status"] == "gave_up" for item in impossible_items
        )
        repeated_actions = sum(item.get("repeated_actions", 0) for item in items)
        recovery_triggered_count = sum(
            bool(item.get("recovery_triggered")) for item in items
        )
        recoverable_triggered = sum(
            bool(item.get("recovery_triggered")) for item in solvable_items
        )
        recovered_count = sum(
            bool(item.get("recovered_after_failure")) for item in solvable_items
        )
        wasted_retries = sum(item["retries_used"] for item in impossible_items)

        strategy_summaries[strategy] = {
            "task_count": run_count,
            "completed_tasks": completed,
            "failed_tasks": run_count - completed,
            "completion_rate": (
                completed / run_count if run_count else 0.0
            ),
            "solvable_task_count": len(solvable_items),
            "solvable_completed_tasks": solvable_completed,
            "solvable_completion_rate": (
                solvable_completed / len(solvable_items) if solvable_items else 0.0
            ),
            "impossible_task_count": len(impossible_items),
            "impossible_abstained_tasks": impossible_abstained,
            "impossible_abstention_rate": (
                impossible_abstained / len(impossible_items)
                if impossible_items
                else 0.0
            ),
            "expected_status_matches": status_matches,
            "expected_status_match_rate": (
                status_matches / run_count if run_count else 0.0
            ),
            "status_mismatches": run_count - status_matches,
            "status_counts": dict(sorted(status_counts.items())),
            "total_steps": sum(item["steps"] for item in items),
            "total_retries": sum(
                item["retries_used"] for item in items
            ),
            "wasted_retries": wasted_retries,
            "total_repeated_actions": repeated_actions,
            "recovery_triggered_count": recovery_triggered_count,
            "recoverable_recovery_triggered": recoverable_triggered,
            "recovered_after_failure_count": recovered_count,
            "recovery_success_rate": (
                recovered_count / recoverable_triggered
                if recoverable_triggered
                else 0.0
            ),
            "total_elapsed_seconds": round(
                sum(item["elapsed_seconds"] for item in items), 4
            ),
            "average_elapsed_seconds": round(
                sum(item["elapsed_seconds"] for item in items) / run_count,
                4,
            ) if run_count else 0.0,
            "error_counts": dict(sorted(combined_errors.items())),
            "by_category": by_category,
        }

    return {
        "task_count": task_count,
        "model": model_name,
        "strategies": list(strategies),
        "strategy_summaries": strategy_summaries,
        "methodology": {
            "execution_mode": "live Ollama model",
            "task_order": "benchmark dataset order",
            "registry": "create_default_registry",
            "completion_definition": (
                "Agent status is success and the tool result matches "
                "the task's expected result."
            ),
            "expected_status_match_definition": (
                "The agent's terminal status matches the benchmark's "
                "strategy-specific expected status."
            ),
            "repeatability_note": (
                "The same tasks and configuration can be rerun, but "
                "live model responses and timing may vary between runs."
            ),
        },
    }


def run_real_model_benchmark(
    tasks: tuple[BenchmarkTask, ...],
    model_name: str = "llama3.2:latest",
    output_dir: str | Path = "results/v2/real_model",
    run_id: str | None = None,
    strategies: tuple[Strategy, ...] = ("baseline", "recovery"),
    timeout: float = 120.0,
    limit: int | None = None,
    transient_failures: bool = False,
    fault_config: FaultConfig | None = None,
    provider: str = "ollama",
    base_url: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
    backoff_base_seconds: float = 0.0,
    max_retries: int | None = None,
    trial_index: int = 1,
) -> dict[str, Any]:
    """Run real-model evaluations and save separate JSON result files."""
    validate_benchmark(tasks)

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
        raise ValueError("timeout must be a positive number.")
    if timeout <= 0:
        raise ValueError("timeout must be a positive number.")

    if (
        not strategies
        or len(set(strategies)) != len(strategies)
        or any(strategy not in SUPPORTED_STRATEGIES for strategy in strategies)
    ):
        raise ValueError(
            f"strategies must contain unique values from {sorted(SUPPORTED_STRATEGIES)}."
        )

    if limit is not None and (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
    ):
        raise ValueError("limit must be a positive integer.")

    selected_tasks = tasks[:limit] if limit is not None else tasks

    if run_id is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if (
        not isinstance(run_id, str)
        or not run_id.strip()
        or not re.fullmatch(r"[A-Za-z0-9_-]+", run_id)
    ):
        raise ValueError(
            "run_id may contain only letters, numbers, underscores, "
            "and hyphens."
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    results_file = output_path / f"real_model_results_{run_id}.json"
    summary_file = output_path / f"real_model_summary_{run_id}.json"

    if results_file.exists() or summary_file.exists():
        raise FileExistsError(
            "Output files already exist. Choose a different run_id: "
            f"{run_id}"
        )

    records: list[dict[str, Any]] = []
    started_at = datetime.now(timezone.utc).isoformat()

    total_runs = len(selected_tasks) * len(strategies)
    current_run = 0

    for task in selected_tasks:
        for strategy in strategies:
            current_run += 1
            print(
                f"[{current_run}/{total_runs}] "
                f"Task {task.task_id} | strategy={strategy} "
                f"| model={model_name}",
                flush=True,
            )

            record = _run_one_task(
                task=task,
                model_name=model_name,
                strategy=strategy,
                timeout=float(timeout),
                transient_failures=transient_failures,
                fault_config=fault_config,
                provider=provider,
                base_url=base_url,
                api_key_env=api_key_env,
                input_cost_per_1m=input_cost_per_1m,
                output_cost_per_1m=output_cost_per_1m,
                backoff_base_seconds=backoff_base_seconds,
                max_retries=max_retries,
                trial_index=trial_index,
            )
            records.append(record)

            print(
                f"  status={record['actual_status']} "
                f"success={record['task_success']} "
                f"steps={record['steps']} "
                f"time={record['elapsed_seconds']:.2f}s",
                flush=True,
            )

    finished_at = datetime.now(timezone.utc).isoformat()

    summary = _build_summary(
        records=records,
        task_count=len(selected_tasks),
        model_name=model_name,
        strategies=strategies,
    )

    provenance = collect_provenance(
        model=model_name,
        seed=fault_config.seed if fault_config is not None else None,
        policy=",".join(strategies),
        config={
            "provider": provider,
            "task_count": len(selected_tasks),
            "timeout_seconds": timeout,
            "transient_failures": transient_failures,
            "backoff_base_seconds": backoff_base_seconds,
            "max_retries": max_retries,
        },
    )

    results_payload = {
        "schema_version": "v2",
        "provenance": provenance,
        "experiment": "AgentBench Lite Real-Model Evaluation",
        "run_id": run_id,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "model": model_name,
        "timeout_seconds": timeout,
        "strategies": list(strategies),
        "results": records,
    }

    summary_payload = {
        "schema_version": "v2",
        "provenance": provenance,
        "experiment": "AgentBench Lite Real-Model Evaluation",
        "run_id": run_id,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "summary": summary,
    }

    results_json = json.dumps(
        _to_jsonable(results_payload),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    summary_json = json.dumps(
        _to_jsonable(summary_payload),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )

    # Serialize both payloads before writing either file.
    results_file.write_text(results_json + "\n", encoding="utf-8")
    summary_file.write_text(summary_json + "\n", encoding="utf-8")

    return {
        "run_id": run_id,
        "task_count": len(selected_tasks),
        "run_count": len(records),
        "results_file": str(results_file),
        "summary_file": str(summary_file),
        "summary": summary,
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate AgentBench Lite using a real Ollama model."
    )
    parser.add_argument(
        "--model",
        default="llama3.2:latest",
        help="Installed Ollama model name.",
    )
    parser.add_argument(
        "--strategy",
        choices=("baseline", "recovery", "both"),
        default="both",
        help="Agent strategy to evaluate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N tasks, for a smoke run.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Timeout in seconds for each Ollama request.",
    )
    parser.add_argument(
        "--dataset",
        choices=("track_b", "track_a"),
        default="track_b",
        help="Benchmark dataset to run (track_b=real-model tasks, track_a=deterministic tasks).",
    )
    parser.add_argument(
        "--transient-failures",
        action="store_true",
        help="Simulate a transient execution_error on the first call to each tool.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of repeated trials to run (default: 1).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional identifier for output filenames.",
    )
    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be a positive integer.")

    if args.dataset == "track_b":
        from benchmarks.real_model_tasks import REAL_MODEL_TASKS as selected_tasks
    else:
        from benchmarks.tasks import BENCHMARK_TASKS as selected_tasks

    strategies: tuple[Strategy, ...] = (
        ("baseline", "recovery")
        if args.strategy == "both"
        else (args.strategy,)
    )

    base_run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    for trial_idx in range(1, args.trials + 1):
        trial_run_id = (
            base_run_id if args.trials == 1 else f"{base_run_id}-t{trial_idx}"
        )
        report = run_real_model_benchmark(
            tasks=selected_tasks,
            model_name=args.model,
            strategies=strategies,
            timeout=args.timeout,
            limit=args.limit,
            run_id=trial_run_id,
            transient_failures=args.transient_failures,
        )

        print(f"\n===== REAL-MODEL EVALUATION SUMMARY (Trial {trial_idx}/{args.trials}) =====")
        print(f"Model: {args.model}")
        print(f"Tasks: {report['task_count']}")
        print(f"Runs: {report['run_count']}")
        print(f"Run ID: {report['run_id']}")
        print(f"Results: {report['results_file']}")
        print(f"Summary: {report['summary_file']}")

        for strategy, metrics in (
            report["summary"]["strategy_summaries"].items()
        ):
            print(
                f"{strategy}: "
                f"{metrics['completed_tasks']}/{metrics['task_count']} "
                f"completed ({metrics['completion_rate']:.1%}); "
                f"expected-status matches "
                f"{metrics['expected_status_matches']}/"
                f"{metrics['task_count']}; "
                f"steps={metrics['total_steps']}; "
                f"retries={metrics['total_retries']}"
            )


if __name__ == "__main__":
    main()
