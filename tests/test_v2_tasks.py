"""Validate all 60 v2 benchmark tasks by executing their reference solutions."""

from agentbench.agent import AgentConfig, MockModel, run_agent
from agentbench.execution import create_default_registry
from agentbench.grader import grade_run
from benchmarks.v2_tasks import V2_TASKS


def test_v2_tasks_count_and_distribution():
    assert len(V2_TASKS) == 60
    solvable = [t for t in V2_TASKS if t.solvability == "solvable"]
    impossible = [t for t in V2_TASKS if t.solvability == "impossible"]
    assert len(solvable) == 50
    assert len(impossible) == 10

    multi_step = [t for t in V2_TASKS if "multi_step" in t.tags]
    distractors = [t for t in V2_TASKS if "distractor" in t.tags]
    ambiguous = [t for t in V2_TASKS if "ambiguous" in t.tags]
    assert len(multi_step) == 10
    assert len(distractors) == 8
    assert len(ambiguous) == 6


def test_every_v2_task_reference_solution_passes_grader():
    for task in V2_TASKS:
        model = MockModel(list(task.actions))
        result = run_agent(
            task=task.description,
            model=model,
            registry=create_default_registry(),
            config=AgentConfig(
                strategy="llm_retry",
                max_steps=task.max_steps,
                max_retries=task.max_retries,
            ),
        )
        grade = grade_run(
            result,
            expected_result=task.expected_result,
            solvability=task.solvability,
        )
        assert grade.passed is True, f"{task.task_id} failed: {grade.reason} (got {result.result!r})"
