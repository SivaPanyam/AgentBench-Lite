"""Tests for Track B real-model tasks and real_model_runner."""

import json
from unittest.mock import patch

from agentbench.agent import AgentAction
from agentbench.benchmark_runner import run_benchmark
from agentbench.real_model_runner import run_real_model_benchmark
from benchmarks.real_model_tasks import REAL_MODEL_TASKS


def test_real_model_tasks_dataset_is_valid_and_self_consistent(tmp_path):
    assert len(REAL_MODEL_TASKS) == 20

    report = run_benchmark(
        REAL_MODEL_TASKS,
        output_dir=tmp_path,
        run_id="track_b_consistency",
    )

    assert report["summary"]["comparison"]["status_mismatches"] == 0


def test_real_model_runner_tracks_recovery_and_repeat_metrics(tmp_path):
    task = next(item for item in REAL_MODEL_TASKS if item.task_id == "rm_rec_001")

    with patch("agentbench.real_model_runner.OllamaModel") as mock_cls:
        baseline_model = mock_cls.return_value
        baseline_model.next_action.side_effect = [
            AgentAction("calculator", {"operation": "divide", "a": 10, "b": 0}),
            AgentAction("calculator", {"operation": "divide", "a": 10, "b": 0}),
            AgentAction("calculator", {"operation": "add", "a": 10, "b": 5}),
        ]

        report = run_real_model_benchmark(
            tasks=(task,),
            model_name="mock-ollama",
            output_dir=tmp_path,
            run_id="track_b_unit",
        )

    summary = report["summary"]["strategy_summaries"]
    assert summary["baseline"]["completed_tasks"] == 0
    assert summary["baseline"]["recovery_triggered_count"] == 0

    assert summary["recovery"]["completed_tasks"] == 1
    assert summary["recovery"]["recovery_triggered_count"] == 1
    assert summary["recovery"]["recovered_after_failure_count"] == 1
    assert summary["recovery"]["recovery_success_rate"] == 1.0
    assert summary["recovery"]["total_repeated_actions"] == 0

    results_path = tmp_path / "real_model_results_track_b_unit.json"
    data = json.loads(results_path.read_text(encoding="utf-8"))
    assert len(data["results"]) == 2


def test_real_model_runner_transient_failures_mode(tmp_path):
    task = next(item for item in REAL_MODEL_TASKS if item.task_id == "rm_calc_001")
    action = AgentAction("calculator", {"operation": "add", "a": 14, "b": 29})

    with patch("agentbench.real_model_runner.OllamaModel") as mock_cls:
        mock_cls.return_value.next_action.side_effect = [action, action, action]

        report = run_real_model_benchmark(
            tasks=(task,),
            model_name="mock-ollama",
            output_dir=tmp_path,
            run_id="track_b_transient_unit",
            transient_failures=True,
        )

    summary = report["summary"]["strategy_summaries"]
    assert summary["baseline"]["completed_tasks"] == 0
    assert summary["baseline"]["expected_status_matches"] == 1
    assert summary["recovery"]["completed_tasks"] == 1
    assert summary["recovery"]["expected_status_matches"] == 1
    assert summary["recovery"]["recovery_success_rate"] == 1.0


def test_real_model_runner_cli_supports_multiple_trials(tmp_path, monkeypatch):
    calls = []

    def fake_run(**kwargs):
        calls.append(kwargs["run_id"])
        return {
            "task_count": 1,
            "run_count": 2,
            "run_id": kwargs["run_id"],
            "results_file": str(tmp_path / f"{kwargs['run_id']}_r.json"),
            "summary_file": str(tmp_path / f"{kwargs['run_id']}_s.json"),
            "summary": {"strategy_summaries": {}},
        }

    monkeypatch.setattr(
        "agentbench.real_model_runner.run_real_model_benchmark",
        fake_run,
    )
    monkeypatch.setattr(
        "sys.argv",
        ["agentbench-llm", "--trials", "2", "--run-id", "multi"],
    )

    from agentbench.real_model_runner import main

    main()
    assert calls == ["multi-t1", "multi-t2"]
