"""End-to-end tests for the unified shortcut-first agentbench CLI (v2)."""

from io import BytesIO
import json
from unittest.mock import patch

from agentbench.agent import AgentAction, FinalAnswer
from agentbench.cli import main


def test_cli_demo_succeeds(capsys):
    code = main(["demo"])
    out = capsys.readouterr().out

    assert code == 0
    assert "no_retry" in out
    assert "blind_retry" in out
    assert "llm_retry" in out
    assert "passed=True" in out


def test_cli_det_runs_v2_dataset_end_to_end(tmp_path, capsys):
    code = main(["det", "-d", "v2", "--output-dir", str(tmp_path), "--run-id", "cli_v2_det"])
    out = capsys.readouterr().out

    assert code == 0
    assert "v2 (60 tasks)" in out
    assert (tmp_path / "benchmark_summary_cli_v2_det.json").exists()


def test_cli_llm_wires_v2_four_policies_and_fault_flags(tmp_path, capsys):
    with patch("agentbench.real_model_runner.OllamaModel") as mock_cls:
        mock_cls.return_value.last_usage = {"prompt_tokens": 10, "completion_tokens": 5}
        mock_cls.return_value.next_action.side_effect = [
            # no_retry
            AgentAction("calculator", {"a": 14, "b": 29, "operation": "add"}),
            # blind_retry
            AgentAction("calculator", {"a": 14, "b": 29, "operation": "add"}),
            FinalAnswer(43),
            # llm_retry
            AgentAction("calculator", {"a": 14, "b": 29, "operation": "add"}),
            AgentAction("calculator", {"a": 14, "b": 29, "operation": "add"}),
            FinalAnswer(43),
            # backoff_retry
            AgentAction("calculator", {"a": 14, "b": 29, "operation": "add"}),
            FinalAnswer(43),
        ]
        code = main([
            "llm",
            "-d", "v2",
            "-p", "all",
            "-l", "1",
            "--seed", "7",
            "--timeout-rate", "0.0",
            "--backoff-base", "0.0",
            "--output-dir", str(tmp_path),
            "--run-id", "cli_four_policies",
        ])

    out = capsys.readouterr().out
    assert code == 0
    for policy in ("no_retry", "blind_retry", "llm_retry", "backoff_retry"):
        assert policy in out
    data = json.loads((tmp_path / "real_model_results_cli_four_policies.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == "v2"
    assert data["provenance"]["seed"] == 7
    assert len(data["results"]) == 4


def test_cli_llm_openai_compat_provider_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TEST_CLI_KEY", "sk-test-only")
    resp_call = BytesIO(
        json.dumps({
            "choices": [{"message": {"content": json.dumps({"type": "tool_call", "tool_name": "calculator", "arguments": {"a": 14, "b": 29, "operation": "add"}})}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        }).encode("utf-8")
    )
    resp_final = BytesIO(
        json.dumps({
            "choices": [{"message": {"content": json.dumps({"type": "final_answer", "value": 43})}}],
            "usage": {"prompt_tokens": 25, "completion_tokens": 5},
        }).encode("utf-8")
    )
    with patch("agentbench.providers.urlopen", side_effect=[resp_call, resp_final]):
        code = main([
            "llm",
            "--provider", "openai_compat",
            "--api-key-env", "TEST_CLI_KEY",
            "-m", "gpt-test",
            "-d", "v2",
            "-p", "no_retry",
            "-l", "1",
            "--output-dir", str(tmp_path),
            "--run-id", "cli_openai_compat",
        ])

    assert code == 0
    saved = json.loads((tmp_path / "real_model_results_cli_openai_compat.json").read_text(encoding="utf-8"))
    assert saved["results"][0]["task_success"] is True
    assert "sk-test-only" not in json.dumps(saved)


def test_cli_compare_never_mixes_v1_and_v2(tmp_path, capsys):
    v1_summary = {
        "schema_version": "v1",
        "run_id": "old-v1-run",
        "summary": {
            "model": "llama3.2:latest",
            "task_count": 1,
            "strategy_summaries": {
                "baseline": {"completion_rate": 0.0, "total_steps": 1},
                "recovery": {"completion_rate": 1.0, "total_steps": 2, "total_retries": 1},
            },
        },
    }
    v2_summary = {
        "schema_version": "v2",
        "run_id": "new-v2-run",
        "summary": {
            "model": "qwen2.5:3b",
            "task_count": 1,
            "strategy_summaries": {
                "baseline": {"completion_rate": 0.0, "total_steps": 1},
                "recovery": {"completion_rate": 1.0, "total_steps": 2, "total_retries": 1},
            },
        },
    }
    (tmp_path / "real_model_summary_old.json").write_text(json.dumps(v1_summary), encoding="utf-8")
    (tmp_path / "real_model_summary_new.json").write_text(json.dumps(v2_summary), encoding="utf-8")

    assert main(["compare", "--results-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "new-v2-run" in out
    assert "old-v1-run" not in out


def test_cli_pair_mcnemar_and_html_and_inspect(tmp_path, capsys):
    results = {
        "schema_version": "v2",
        "run_id": "sample-run",
        "provenance": {"git_commit": "deadbeef1234"},
        "results": [
            {
                "task_id": "rm_calc_001",
                "description": "Add",
                "strategy": "baseline",
                "actual_status": "failed",
                "task_success": False,
                "steps": 1,
                "retries_used": 0,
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
            },
            {
                "task_id": "rm_calc_001",
                "description": "Add",
                "strategy": "recovery",
                "actual_status": "success",
                "task_success": True,
                "steps": 3,
                "retries_used": 1,
                "history": [],
            },
        ],
    }
    res_file = tmp_path / "real_model_results_sample-run.json"
    res_file.write_text(json.dumps(results), encoding="utf-8")

    assert main(["pair", str(res_file), "baseline", "recovery"]) == 0
    pair_out = capsys.readouterr().out
    assert "McNemar p-value" in pair_out

    html_out = tmp_path / "out.html"
    assert main(["html", str(res_file), "--output", str(html_out)]) == 0
    assert html_out.exists()
    assert "<svg" in html_out.read_text(encoding="utf-8")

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
