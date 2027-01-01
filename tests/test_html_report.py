"""Tests for the self-contained HTML report generator."""

import json

from agentbench.html_report import generate_html_report


def test_generate_html_report_includes_svg_and_failure_trace(tmp_path):
    results = {
        "schema_version": "v2",
        "run_id": "html-test",
        "provenance": {"git_commit": "abcdef123456"},
        "results": [
            {
                "task_id": "t1",
                "description": "Add 1 and 2",
                "strategy": "baseline",
                "solvability": "solvable",
                "actual_status": "success",
                "task_success": True,
                "history": [],
            },
            {
                "task_id": "t2",
                "description": "Divide by zero",
                "strategy": "baseline",
                "solvability": "impossible",
                "actual_status": "failed",
                "task_success": False,
                "history": [
                    {
                        "step": 1,
                        "tool_name": "calculator",
                        "arguments": {"a": 1, "b": 0, "operation": "divide"},
                        "outcome": "execution_error",
                        "error": {"code": "execution_error", "message": "zero"},
                    }
                ],
            },
        ],
    }
    src = tmp_path / "results.json"
    out = tmp_path / "report.html"
    src.write_text(json.dumps(results), encoding="utf-8")

    generate_html_report(src, out)
    html_text = out.read_text(encoding="utf-8")

    assert "<svg" in html_text
    assert "html-test" in html_text
    assert "abcdef123456" in html_text
    assert "t2" in html_text
    assert "execution_error" in html_text
