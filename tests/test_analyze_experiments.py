"""Tests for the experiment analysis and multi-trial aggregation module."""

import json

from agentbench.analyze_experiments import (
    load_summary_records,
    render_markdown_report,
    summarize_by_model,
)


def _write_summary(path, run_id, model, task_count, base_rate, rec_rate):
    payload = {
        "run_id": run_id,
        "summary": {
            "model": model,
            "task_count": task_count,
            "strategy_summaries": {
                "baseline": {
                    "completion_rate": base_rate,
                    "expected_status_match_rate": 1.0,
                    "total_steps": task_count,
                    "total_retries": 0,
                    "average_elapsed_seconds": 10.0,
                },
                "recovery": {
                    "completion_rate": rec_rate,
                    "expected_status_match_rate": 0.9,
                    "total_steps": task_count + 2,
                    "total_retries": 2,
                    "recovery_success_rate": 0.5,
                    "total_repeated_actions": 1,
                    "average_elapsed_seconds": 12.0,
                },
            },
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_load_and_aggregate_multi_trial_summaries(tmp_path):
    _write_summary(
        tmp_path / "real_model_summary_run1.json",
        "run1",
        "llama3.2:latest",
        20,
        0.60,
        0.70,
    )
    _write_summary(
        tmp_path / "real_model_summary_run2.json",
        "run2",
        "llama3.2:latest",
        20,
        0.70,
        0.80,
    )

    records = load_summary_records(tmp_path)
    assert len(records) == 2
    assert records[0]["uplift_pp"] == 10.0

    aggregates = summarize_by_model(records)
    assert len(aggregates) == 1
    assert aggregates[0]["trials"] == 2
    assert round(aggregates[0]["baseline_mean"], 4) == 0.65
    assert round(aggregates[0]["recovery_mean"], 4) == 0.75
    assert aggregates[0]["uplift_pp_mean"] == 10.0

    report = render_markdown_report(records)
    assert "run1" in report
    assert "llama3.2:latest" in report
    assert "Aggregated Model Summary" in report
