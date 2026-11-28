"""Tests for the unified shortcut-first agentbench CLI."""

from io import BytesIO
import json
from unittest.mock import patch

from agentbench.cli import main


def test_cli_demo_succeeds(capsys):
    code = main(["demo"])
    out = capsys.readouterr().out

    assert code == 0
    assert "baseline" in out
    assert "recovery" in out
    assert "success=True" in out


def test_cli_det_runs_and_writes_output(tmp_path, capsys):
    code = main(["det", "--output-dir", str(tmp_path), "--run-id", "cli_det_test"])
    out = capsys.readouterr().out

    assert code == 0
    assert "Track A Run ID : cli_det_test" in out
    assert (tmp_path / "benchmark_summary_cli_det_test.json").exists()


def test_cli_compare_and_inspect(tmp_path, capsys):
    summary = {
        "run_id": "sample-run",
        "summary": {
            "model": "qwen2.5:3b",
            "task_count": 1,
            "strategy_summaries": {
                "baseline": {
                    "completion_rate": 0.0,
                    "expected_status_match_rate": 1.0,
                    "total_steps": 1,
                    "total_retries": 0,
                    "average_elapsed_seconds": 1.0,
                },
                "recovery": {
                    "completion_rate": 1.0,
                    "expected_status_match_rate": 1.0,
                    "total_steps": 2,
                    "total_retries": 1,
                    "recovery_success_rate": 1.0,
                    "total_repeated_actions": 0,
                    "average_elapsed_seconds": 2.0,
                },
            },
        },
    }
    results = {
        "run_id": "sample-run",
        "model": "qwen2.5:3b",
        "results": [
            {
                "task_id": "rm_calc_001",
                "strategy": "recovery",
                "actual_status": "success",
                "task_success": True,
                "steps": 2,
                "retries_used": 1,
                "history": [
                    {
                        "step": 1,
                        "tool_name": "calculator",
                        "arguments": {"a": 1, "b": 2, "operation": "add"},
                        "outcome": "execution_error",
                        "corrective_retry": False,
                        "error": {"code": "execution_error", "message": "timeout"},
                    }
                ],
            }
        ],
    }
    (tmp_path / "real_model_summary_sample-run.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    (tmp_path / "real_model_results_sample-run.json").write_text(
        json.dumps(results), encoding="utf-8"
    )

    md_out = tmp_path / "report.md"
    assert main(["compare", "--results-dir", str(tmp_path), "--save", str(md_out)]) == 0
    cmp_out = capsys.readouterr().out
    assert "sample-run" in cmp_out
    assert md_out.exists()

    assert main(["inspect", "sample-run", "--results-dir", str(tmp_path)]) == 0
    ins_out = capsys.readouterr().out
    assert "rm_calc_001" in ins_out
    assert "execution_error:timeout" in ins_out


def test_cli_doctor_reports_ollama_models(capsys):
    body = json.dumps({"models": [{"name": "llama3.2:latest"}, {"name": "qwen2.5:3b"}]}).encode("utf-8")
    with patch("agentbench.cli.urlopen", return_value=BytesIO(body)):
        code = main(["doctor"])
    out = capsys.readouterr().out

    assert code == 0
    assert "llama3.2:latest" in out
    assert "qwen2.5:3b" in out
