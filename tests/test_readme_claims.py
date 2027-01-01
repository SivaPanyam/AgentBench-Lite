"""Verify every numeric claim in README.md traces to a saved result file."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_readme_v2_deterministic_claims_match_saved_json():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    summary_path = ROOT / "results" / "v2" / "benchmark_summary_v2-det-fair.json"
    assert summary_path.exists()

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "v2"
    base = data["summary"]["strategies"]["baseline"]
    rec = data["summary"]["strategies"]["recovery"]

    assert "scripted" in readme.lower()
    assert "not evidence of real llm performance" in readme.lower()
    assert f"{base['completed_tasks']}/{base['task_count']}" in readme
    assert f"{rec['completed_tasks']}/{rec['task_count']}" in readme
    assert f"{base['solvable_completed_tasks']}/{base['solvable_task_count']}" in readme
    assert f"{rec['solvable_completed_tasks']}/{rec['solvable_task_count']}" in readme
    assert f"{rec['impossible_abstained_tasks']}/{rec['impossible_task_count']}" in readme
    assert (
        f"{rec['recoverable_recovery_succeeded']}/{rec['recoverable_recovery_triggered']}"
        in readme
    )
    assert f"| {base['total_steps']} |" in readme
    assert f"| {rec['total_steps']} |" in readme


def test_readme_v1_archive_claims_match_saved_json():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    llama = json.loads(
        (ROOT / "results" / "real_model" / "real_model_summary_track-b-llama32-20261128.json")
        .read_text(encoding="utf-8")
    )["summary"]["strategy_summaries"]
    qwen = json.loads(
        (ROOT / "results" / "real_model" / "real_model_summary_track-b-qwen25-3b-20261128.json")
        .read_text(encoding="utf-8")
    )["summary"]["strategy_summaries"]

    assert f"{llama['baseline']['completed_tasks']}/{llama['baseline']['task_count']}" in readme
    assert f"{llama['recovery']['completed_tasks']}/{llama['recovery']['task_count']}" in readme
    assert f"{qwen['recovery']['completed_tasks']}/{qwen['recovery']['task_count']}" in readme
