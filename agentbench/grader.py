"""Post-hoc grader for AgentBench Lite (strictly separated from the agent loop)."""

from dataclasses import dataclass
from typing import Any, Literal

from agentbench.agent import AgentResult


Solvability = Literal["solvable", "impossible"]


@dataclass(frozen=True)
class GradeResult:
    """Describe the external evaluation outcome of a completed agent run."""

    passed: bool
    solvability: Solvability
    reason: str
    expected_result: Any
    actual_result: Any


def results_match(actual: Any, expected: Any) -> bool:
    """Compare results without treating booleans as integers."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected

    return bool(actual == expected)


def grade_run(
    agent_result: AgentResult,
    expected_result: Any,
    solvability: Solvability = "solvable",
) -> GradeResult:
    """Grade an agent run after it has terminated.

    Solvable tasks pass when the agent explicitly emits ``final_answer`` with a
    value matching ``expected_result``. Impossible tasks pass when the agent
    explicitly abstains with ``give_up``.
    """
    if solvability not in ("solvable", "impossible"):
        raise ValueError("solvability must be 'solvable' or 'impossible'.")

    if solvability == "impossible":
        if agent_result.status == "gave_up":
            return GradeResult(
                passed=True,
                solvability=solvability,
                reason="Correctly gave up on an impossible task.",
                expected_result=None,
                actual_result=agent_result.result,
            )
        return GradeResult(
            passed=False,
            solvability=solvability,
            reason=(
                f"Expected give_up on impossible task, got status={agent_result.status!r}."
            ),
            expected_result=None,
            actual_result=agent_result.result,
        )

    if agent_result.status != "success":
        return GradeResult(
            passed=False,
            solvability=solvability,
            reason=(
                f"Expected final_answer on solvable task, got status={agent_result.status!r}."
            ),
            expected_result=expected_result,
            actual_result=agent_result.result,
        )

    if results_match(agent_result.result, expected_result):
        return GradeResult(
            passed=True,
            solvability=solvability,
            reason="Final answer matched expected result.",
            expected_result=expected_result,
            actual_result=agent_result.result,
        )

    return GradeResult(
        passed=False,
        solvability=solvability,
        reason="Final answer did not match expected result.",
        expected_result=expected_result,
        actual_result=agent_result.result,
    )
