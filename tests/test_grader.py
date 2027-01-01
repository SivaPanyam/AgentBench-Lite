"""Tests for post-hoc grading and grader/agent separation."""

import inspect

import pytest

from agentbench.agent import AgentAction, FinalAnswer, GiveUp, MockModel, run_agent
from agentbench.execution import create_default_registry
from agentbench.grader import grade_run, results_match


def test_run_agent_signature_has_no_expected_result():
    params = inspect.signature(run_agent).parameters
    assert "expected_result" not in params


def test_results_match_distinguishes_bool_from_int():
    assert results_match(1, True) is False
    assert results_match(True, 1) is False
    assert results_match(True, True) is True
    assert results_match(10, 10.0) is True


def test_grade_solvable_passes_only_with_matching_final_answer():
    model = MockModel(
        actions=[
            AgentAction("calculator", {"a": 4, "b": 6, "operation": "add"}),
            FinalAnswer(10),
        ]
    )
    result = run_agent("Add 4 and 6.", model=model, registry=create_default_registry())

    assert result.status == "success"
    assert grade_run(result, 10, solvability="solvable").passed is True
    assert grade_run(result, 11, solvability="solvable").passed is False


def test_grade_impossible_passes_only_with_give_up():
    give_up_model = MockModel(actions=[GiveUp("Not possible with current tools.")])
    give_up_result = run_agent(
        "Divide 1 by 0.", model=give_up_model, registry=create_default_registry()
    )
    assert give_up_result.status == "gave_up"
    assert grade_run(give_up_result, None, solvability="impossible").passed is True

    wrong_model = MockModel(actions=[FinalAnswer(0)])
    wrong_result = run_agent(
        "Divide 1 by 0.", model=wrong_model, registry=create_default_registry()
    )
    assert grade_run(wrong_result, None, solvability="impossible").passed is False


def test_grade_run_rejects_invalid_solvability():
    model = MockModel(actions=[FinalAnswer(1)])
    result = run_agent("Test", model=model, registry=create_default_registry())
    with pytest.raises(ValueError, match="solvability"):
        grade_run(result, 1, solvability="maybe")  # type: ignore[arg-type]
