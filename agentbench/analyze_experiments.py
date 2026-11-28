"""Aggregate and analyze AgentBench Lite real-model experiment summaries."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
from typing import Any


def load_summary_records(results_dir: str | Path = "results/real_model") -> list[dict[str, Any]]:
    """Load all real_model_summary_*.json files sorted by run_id."""
    directory = Path(results_dir)
    if not directory.exists():
        return []

    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("real_model_summary_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        summary = payload.get("summary", {})
        strategies = summary.get("strategy_summaries", {})
        baseline = strategies.get("baseline")
        recovery = strategies.get("recovery")
        if not baseline or not recovery:
            continue

        base_rate = float(baseline.get("completion_rate", 0.0))
        rec_rate = float(recovery.get("completion_rate", 0.0))

        records.append(
            {
                "run_id": payload.get("run_id", path.stem),
                "model": summary.get("model", "unknown"),
                "task_count": int(summary.get("task_count", 0)),
                "baseline_completion_rate": base_rate,
                "recovery_completion_rate": rec_rate,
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
        "## Per-Run Comparison",
        "",
        "| Run ID | Model | Tasks | Baseline | Recovery | Uplift (pp) | Steps (B/R) | Retries | Recovery Success |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in records:
        lines.append(
            f"| `{r['run_id']}` | `{r['model']}` | {r['task_count']} "
            f"| {r['baseline_completion_rate']:.1%} "
            f"| {r['recovery_completion_rate']:.1%} "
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
        default="results/real_model",
        help="Directory containing real_model_summary_*.json files.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional Markdown file path to write the report.",
    )
    args = parser.parse_args()

    records = load_summary_records(args.results_dir)
    report = render_markdown_report(records)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"Wrote analysis report to {args.output} ({len(records)} runs)")
    else:
        print(report)


if __name__ == "__main__":
    main()
