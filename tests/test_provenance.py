"""Tests for provenance metadata collection and paired statistical helpers."""

from agentbench.analyze_experiments import (
    compare_paired_outcomes,
    cost_per_success,
    mcnemar_exact_p_value,
)
from agentbench.provenance import collect_provenance


def test_collect_provenance_has_required_fields():
    prov = collect_provenance(
        model="llama3.2:latest",
        model_version="a80c4f17",
        seed=42,
        policy="blind_retry",
        config={"max_retries": 2},
    )
    assert prov["schema_version"] == "v2"
    assert prov["model"] == "llama3.2:latest"
    assert prov["model_version"] == "a80c4f17"
    assert prov["seed"] == 42
    assert prov["policy"] == "blind_retry"
    assert prov["config"] == {"max_retries": 2}
    assert "git_commit" in prov
    assert "git_dirty" in prov
    assert "python_version" in prov


def test_mcnemar_exact_and_paired_comparison():
    assert mcnemar_exact_p_value(0, 0) == 1.0
    assert mcnemar_exact_p_value(0, 6) < 0.05

    paired = compare_paired_outcomes(
        {"t1": True, "t2": False, "t3": False, "t4": True},
        {"t1": True, "t2": True, "t3": True, "t4": True},
    )
    assert paired["paired_tasks"] == 4
    assert paired["both_pass"] == 2
    assert paired["only_b_pass"] == 2
    assert paired["only_a_pass"] == 0
    assert paired["both_fail"] == 0
    assert 0.0 < paired["mcnemar_p_value"] <= 1.0


def test_cost_per_success():
    assert cost_per_success(None, 5) is None
    assert cost_per_success(1.0, 0) is None
    assert cost_per_success(1.5, 3) == 0.5
