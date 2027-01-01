"""Aggregate and analyze AgentBench Lite real-model experiment summaries."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
from typing import Any


Z_95 = 1.959963984540054


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Return the Wilson 95% confidence interval (low, high) for a proportion."""
    if total <= 0:
        return (0.0, 0.0)

    clamped = max(0, min(successes, total))
    p = clamped / total
    z2 = Z_95 * Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (
        Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    )
    low = 0.0 if clamped == 0 else max(0.0, center - half)
    high = 1.0 if clamped == total else min(1.0, center + half)
    return (low, high)


def cost_per_success(total_cost: float | None, successes: int) -> float | None:
    """Return cost per successful task, or None when cost is unavailable or successes == 0."""
    if total_cost is None or successes <= 0:
        return None
    return total_cost / successes


def mcnemar_exact_p_value(only_a_pass: int, only_b_pass: int) -> float:
    """Compute exact two-sided McNemar p-value using pure stdlib binomial math."""
    n = only_a_pass + only_b_pass
    if n <= 0:
        return 1.0
    k = min(only_a_pass, only_b_pass)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def compare_paired_outcomes(
    outcomes_a: dict[str, bool],
    outcomes_b: dict[str, bool],
) -> dict[str, Any]:
    """Compare two strategies/models on the shared set of task IDs."""
    shared_ids = sorted(set(outcomes_a) & set(outcomes_b))
    n = len(shared_ids)
    both_pass = both_fail = only_a_pass = only_b_pass = 0
    for tid in shared_ids:
        a_ok = bool(outcomes_a[tid])
        b_ok = bool(outcomes_b[tid])
        if a_ok and b_ok:
            both_pass += 1
        elif a_ok:
            only_a_pass += 1
        elif b_ok:
            only_b_pass += 1
        else:
            both_fail += 1

    return {
        "paired_tasks": n,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "only_a_pass": only_a_pass,
        "only_b_pass": only_b_pass,
        "ci_95_a": wilson_ci_95(both_pass + only_a_pass, n),
        "ci_95_b": wilson_ci_95(both_pass + only_b_pass, n),
        "mcnemar_p_value": mcnemar_exact_p_value(only_a_pass, only_b_pass),
    }


def load_summary_records(
    results_dir: str | Path = "results/v2/real_model",
    schema_version: str | None = "v2",
) -> list[dict[str, Any]]:
    """Load summary JSON files filtered strictly by ``schema_version``.

    Never mixes v1 and v2 runs in the same table when ``schema_version`` is set.
    """
    directory = Path(results_dir)
    if not directory.exists():
        return []

    records: list[dict[str, Any]] = []
    summary_files = sorted(
        list(directory.glob("real_model_summary_*.json"))
        + list(directory.glob("benchmark_summary_*.json"))
    )
    for path in summary_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        file_schema = str(payload.get("schema_version", "v1"))
        if schema_version is not None and file_schema != schema_version:
            continue

        summary = payload.get("summary", {})
        strategies = summary.get("strategy_summaries") or summary.get("strategies") or {}
        baseline = strategies.get("baseline") or strategies.get("no_retry")
        recovery = strategies.get("recovery") or strategies.get("llm_retry")
        if not baseline or not recovery:
            continue

        task_count = int(summary.get("task_count", 0))
        base_rate = float(baseline.get("completion_rate", 0.0))
        rec_rate = float(recovery.get("completion_rate", 0.0))
        base_completed = int(
            baseline.get("completed_tasks", round(base_rate * task_count))
        )
        rec_completed = int(
            recovery.get("completed_tasks", round(rec_rate * task_count))
        )
        base_ci = wilson_ci_95(base_completed, task_count)
        rec_ci = wilson_ci_95(rec_completed, task_count)

        records.append(
            {
                "run_id": payload.get("run_id", path.stem),
                "schema_version": file_schema,
                "model": summary.get("model", "MockModel"),
                "task_count": task_count,
                "baseline_completed": base_completed,
                "recovery_completed": rec_completed,
                "baseline_completion_rate": base_rate,
                "recovery_completion_rate": rec_rate,
                "baseline_ci_95": base_ci,
                "recovery_ci_95": rec_ci,
                "uplift_pp": round((rec_rate - base_rate) * 100, 2),
                "baseline_status_match_rate": float(
                    baseline.get("expected_status_match_rate", 0.0)
                ),
                "recovery_status_match_rate": float(
                    recovery.get("expected_status_match_rate", 0.0)
                ),
                "baseline_steps": int(baseline.get("total_steps", 0)),
                "recovery_steps": int(recovery.get("total_steps", 0)),
                "recovery_retries": int(recovery.get("total_retries", 0)),
                "recovery_success_rate": float(
                    recovery.get("recovery_success_rate", 0.0)
                ),
                "recovery_repeated_actions": int(
                    recovery.get("total_repeated_actions", 0)
                ),
                "baseline_avg_sec": float(
                    baseline.get("average_elapsed_seconds", 0.0)
                ),
                "recovery_avg_sec": float(
                    recovery.get("average_elapsed_seconds", 0.0)
                ),
            }
        )

    return records


def summarize_by_model(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group runs by (model, task_count) and compute mean and standard deviation."""
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(rec["model"], rec["task_count"])].append(rec)

    aggregates: list[dict[str, Any]] = []
    for (model, task_count), items in sorted(grouped.items()):
        base_rates = [item["baseline_completion_rate"] for item in items]
        rec_rates = [item["recovery_completion_rate"] for item in items]
        uplifts = [item["uplift_pp"] for item in items]

        aggregates.append(
            {
                "model": model,
                "task_count": task_count,
                "trials": len(items),
                "baseline_mean": statistics.mean(base_rates),
                "baseline_stdev": statistics.stdev(base_rates) if len(items) > 1 else 0.0,
                "recovery_mean": statistics.mean(rec_rates),
                "recovery_stdev": statistics.stdev(rec_rates) if len(items) > 1 else 0.0,
                "uplift_pp_mean": statistics.mean(uplifts),
            }
        )

    return aggregates


def render_markdown_report(records: list[dict[str, Any]]) -> str:
    """Render a publication-ready Markdown summary of real-model runs."""
    lines = [
        "# AgentBench Lite — Experimental Findings Report",
        "",
        "Completion intervals report the **Wilson 95% confidence interval**.",
        "",
        "## Per-Run Comparison",
        "",
        "| Run ID | Model | Tasks | Baseline (95% CI) | Recovery (95% CI) | Uplift (pp) | Steps (B/R) | Retries | Recovery Success |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in records:
        b_lo, b_hi = r["baseline_ci_95"]
        r_lo, r_hi = r["recovery_ci_95"]
        lines.append(
            f"| `{r['run_id']}` | `{r['model']}` | {r['task_count']} "
            f"| {r['baseline_completion_rate']:.1%} [{b_lo:.0%}–{b_hi:.0%}] "
            f"| {r['recovery_completion_rate']:.1%} [{r_lo:.0%}–{r_hi:.0%}] "
            f"| {r['uplift_pp']:+.2f} "
            f"| {r['baseline_steps']}/{r['recovery_steps']} "
            f"| {r['recovery_retries']} "
            f"| {r['recovery_success_rate']:.1%} |"
        )

    aggregates = summarize_by_model(records)
    if aggregates:
        lines.extend(
            [
                "",
                "## Aggregated Model Summary",
                "",
                "| Model | Task Suite Size | Trials | Baseline Mean ± SD | Recovery Mean ± SD | Mean Uplift (pp) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for agg in aggregates:
            lines.append(
                f"| `{agg['model']}` | {agg['task_count']} | {agg['trials']} "
                f"| {agg['baseline_mean']:.1%} ± {agg['baseline_stdev']:.1%} "
                f"| {agg['recovery_mean']:.1%} ± {agg['recovery_stdev']:.1%} "
                f"| {agg['uplift_pp_mean']:+.2f} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze AgentBench Lite real-model experiment summaries."
    )
    parser.add_argument(
        "--results-dir",
        default="results/v2/real_model",
        help="Directory containing v2 summary JSON files.",
    )
    parser.add_argument(
        "--schema",
        default="v2",
        choices=("v2", "v1"),
        help="Schema version to load (never mixes v1 and v2).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional Markdown file path to write the report.",
    )
    args = parser.parse_args()

    records = load_summary_records(args.results_dir, schema_version=args.schema)
    report = render_markdown_report(records)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"Wrote analysis report to {args.output} ({len(records)} runs)")
    else:
        print(report)


if __name__ == "__main__":
    main()
