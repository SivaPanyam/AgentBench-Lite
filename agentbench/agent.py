"""Agent execution and bounded recovery for AgentBench Lite.

The agent loop never receives or inspects ``expected_result``. The model must
explicitly terminate with ``FinalAnswer`` or ``GiveUp``; post-hoc grading is
handled separately by ``agentbench.grader``.
"""

from dataclasses import dataclass, field
import json
import time
from typing import Any, Callable, Literal, Protocol

from agentbench.execution import ToolResult, execute_tool
from agentbench.tools import ToolRegistry

Strategy = Literal[
    "baseline",
    "recovery",
    "no_retry",
    "blind_retry",
    "llm_retry",
    "backoff_retry",
]

SUPPORTED_STRATEGIES = {
    "baseline",
    "recovery",
    "no_retry",
    "blind_retry",
    "llm_retry",
    "backoff_retry",
}


def canonical_strategy(strategy: str) -> str:
    """Map legacy strategy aliases onto the four Phase 2 policy names."""
    if strategy == "baseline":
        return "no_retry"
    if strategy == "recovery":
        return "llm_retry"
    return strategy

AgentStatus = Literal[
    "success",
    "gave_up",
    "failed",
    "invalid_action",
    "model_error",
    "step_limit",
]

ELIGIBLE_RETRY_ERRORS = {
    "unknown_tool",
    "validation_error",
    "execution_error",
}


@dataclass(frozen=True)
class AgentAction:
    """Represent a proposed tool call."""

    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FinalAnswer:
    """Explicit terminal action returning the agent's final answer."""

    value: Any


@dataclass(frozen=True)
class GiveUp:
    """Explicit terminal action indicating the task cannot be completed."""

    reason: str = ""


class ModelInterface(Protocol):
    """Define how the agent requests model decisions."""

    def next_action(
        self,
        task: str,
        available_tools: list[dict[str, Any]],
        observations: list[dict[str, Any]],
        error_feedback: dict[str, str] | None,
        retries_remaining: int,
    ) -> object:
        """Return the next proposed action (AgentAction, FinalAnswer, or GiveUp)."""
        ...


@dataclass
class MockModel:
    """Return predefined decisions for deterministic testing."""

    actions: list[object]
    calls: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.actions = list(self.actions)

    def next_action(
        self,
        task: str,
        available_tools: list[dict[str, Any]],
        observations: list[dict[str, Any]],
        error_feedback: dict[str, str] | None,
        retries_remaining: int,
    ) -> object:
        """Return the next scripted action, or None when exhausted."""
        self.calls += 1
        index = self.calls - 1

        if index >= len(self.actions):
            return None

        return self.actions[index]


@dataclass(frozen=True)
class AgentConfig:
    """Configure the strategy and execution limits."""

    strategy: Strategy = "recovery"
    max_steps: int = 5
    max_retries: int = 1
    stop_on_repeat: bool = False
    backoff_base_seconds: float = 0.0
    sleep_fn: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        if self.strategy not in SUPPORTED_STRATEGIES:
            raise ValueError(
                "Strategy must be one of "
                f"{sorted(SUPPORTED_STRATEGIES)}."
            )

        if (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, int)
            or self.max_steps < 1
        ):
            raise ValueError("max_steps must be a positive integer.")

        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
        ):
            raise ValueError("max_retries must be a non-negative integer.")

        if not isinstance(self.stop_on_repeat, bool):
            raise ValueError("stop_on_repeat must be a boolean.")

        if (
            isinstance(self.backoff_base_seconds, bool)
            or not isinstance(self.backoff_base_seconds, (int, float))
            or self.backoff_base_seconds < 0
        ):
            raise ValueError("backoff_base_seconds must be a non-negative number.")


@dataclass(frozen=True)
class AttemptRecord:
    """Preserve the outcome of one model decision and its execution."""

    step: int
    tool_name: str | None
    arguments: dict[str, Any] | None
    outcome: str
    tool_result: ToolResult | None
    error: dict[str, str] | None
    corrective_retry: bool


@dataclass(frozen=True)
class AgentResult:
    """Describe the ungraded final agent outcome and execution history."""

    task: str
    result: Any
    status: AgentStatus
    steps: int
    retries_used: int
    history: list[AttemptRecord]
    give_up_reason: str | None = None
    llm_calls: int = 0
    backoff_delays: tuple[float, ...] = ()


def _type_description(
    expected_type: type | tuple[type, ...],
) -> str:
    """Describe an argument schema without exposing tool internals."""
    types = (
        expected_type
        if isinstance(expected_type, tuple)
        else (expected_type,)
    )
    return " or ".join(item.__name__ for item in types)


def _available_tools(
    registry: ToolRegistry,
) -> list[dict[str, Any]]:
    """Return public tool descriptions and argument schemas."""
    descriptions = []

    for name in registry.list_tools():
        tool = registry.get(name)
        if tool is None:
            continue

        descriptions.append(
            {
                "name": tool.name,
                "description": tool.description,
                "argument_schema": {
                    argument: _type_description(expected_type)
                    for argument, expected_type
                    in tool.argument_schema.items()
                },
            }
        )

    return descriptions


def _valid_tool_action(action: object) -> bool:
    """Check tool-call action structure before sending it to execution."""
    return (
        isinstance(action, AgentAction)
        and isinstance(action.tool_name, str)
        and bool(action.tool_name.strip())
        and isinstance(action.arguments, dict)
        and all(isinstance(key, str) for key in action.arguments)
    )


def _call_signature(tool_name: str, arguments: dict[str, Any]) -> tuple[str, str]:
    """Return a stable comparable signature for a tool call."""
    return (tool_name, json.dumps(arguments, sort_keys=True, default=str))


def run_agent(
    task: str,
    model: ModelInterface,
    registry: ToolRegistry,
    config: AgentConfig | None = None,
) -> AgentResult:
    """Run a task without exposing any answer key to the model.

    Every policy passes tool errors back to the model in ``observations`` so it
    can emit ``FinalAnswer``, ``GiveUp``, or a different tool call within
    ``max_steps``. Policies differ only in whether and how the exact same failed
    call may be retried.
    """
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string.")

    if config is None:
        config = AgentConfig()

    history: list[AttemptRecord] = []
    observations: list[dict[str, Any]] = []
    failed_calls: set[tuple[str, str]] = set()
    steps = 0
    retries_used = 0
    llm_calls = 0
    backoff_delays: list[float] = []
    error_feedback: dict[str, str] | None = None
    next_is_retry = False
    pending_code_retry: tuple[str, dict[str, Any]] | None = None
    last_result: Any = None
    give_up_reason: str | None = None

    policy = canonical_strategy(config.strategy)
    available_tools = _available_tools(registry)

    def finish(status: AgentStatus) -> AgentResult:
        return AgentResult(
            task=task,
            result=last_result,
            status=status,
            steps=steps,
            retries_used=retries_used,
            history=list(history),
            give_up_reason=give_up_reason,
            llm_calls=llm_calls,
            backoff_delays=tuple(backoff_delays),
        )

    while steps < config.max_steps:
        if next_is_retry:
            retries_used += 1

        corrective_retry = next_is_retry
        next_is_retry = False
        steps += 1
        is_code_retry = pending_code_retry is not None

        if pending_code_retry is not None:
            tool_name, arguments = pending_code_retry
            pending_code_retry = None
            if policy == "backoff_retry" and config.backoff_base_seconds > 0:
                delay = float(config.backoff_base_seconds) * (2 ** (retries_used - 1))
                config.sleep_fn(delay)
                backoff_delays.append(delay)
        else:
            llm_calls += 1
            visible_retries = (
                max(0, config.max_retries - retries_used)
                if policy == "llm_retry"
                else 0
            )
            try:
                action = model.next_action(
                    task=task,
                    available_tools=available_tools,
                    observations=list(observations),
                    error_feedback=error_feedback,
                    retries_remaining=visible_retries,
                )
            except Exception:
                error = {
                    "code": "model_error",
                    "message": "The model interface failed unexpectedly.",
                }
                history.append(
                    AttemptRecord(
                        step=steps,
                        tool_name=None,
                        arguments=None,
                        outcome="model_error",
                        tool_result=None,
                        error=error,
                        corrective_retry=corrective_retry,
                    )
                )
                observations.append(
                    {
                        "step": steps,
                        "outcome": "model_error",
                        "error": error,
                    }
                )
                return finish("model_error")

            if isinstance(action, FinalAnswer):
                last_result = action.value
                history.append(
                    AttemptRecord(
                        step=steps,
                        tool_name="final_answer",
                        arguments={"value": action.value},
                        outcome="final_answer",
                        tool_result=None,
                        error=None,
                        corrective_retry=corrective_retry,
                    )
                )
                return finish("success")

            if isinstance(action, GiveUp):
                if not isinstance(action.reason, str):
                    error = {
                        "code": "malformed_action",
                        "message": "GiveUp reason must be a string.",
                    }
                    history.append(
                        AttemptRecord(
                            step=steps,
                            tool_name=None,
                            arguments=None,
                            outcome="invalid_action",
                            tool_result=None,
                            error=error,
                            corrective_retry=corrective_retry,
                        )
                    )
                    return finish("invalid_action")

                last_result = None
                give_up_reason = action.reason
                history.append(
                    AttemptRecord(
                        step=steps,
                        tool_name="give_up",
                        arguments={"reason": action.reason},
                        outcome="give_up",
                        tool_result=None,
                        error=None,
                        corrective_retry=corrective_retry,
                    )
                )
                return finish("gave_up")

            if not _valid_tool_action(action):
                error = {
                    "code": "malformed_action",
                    "message": (
                        "The model did not return a valid AgentAction, "
                        "FinalAnswer, or GiveUp."
                    ),
                }
                history.append(
                    AttemptRecord(
                        step=steps,
                        tool_name=None,
                        arguments=None,
                        outcome="invalid_action",
                        tool_result=None,
                        error=error,
                        corrective_retry=corrective_retry,
                    )
                )
                observations.append(
                    {
                        "step": steps,
                        "outcome": "invalid_action",
                        "error": error,
                    }
                )
                return finish("invalid_action")

            assert isinstance(action, AgentAction)
            tool_name = action.tool_name
            arguments = dict(action.arguments)

        call_sig = _call_signature(tool_name, arguments)

        # Enforce retry authority: repeating a previously failed exact call is
        # only permitted via code-level retry (blind/backoff) or llm_retry with
        # remaining budget.
        if not is_code_retry and call_sig in failed_calls:
            if not (policy == "llm_retry" and corrective_retry):
                disallowed_error = {
                    "code": "retry_disallowed",
                    "error_class": "permanent",
                    "message": (
                        f"Policy {policy!r} does not permit repeating the "
                        "same failed tool call."
                    ),
                }
                history.append(
                    AttemptRecord(
                        step=steps,
                        tool_name=tool_name,
                        arguments=arguments,
                        outcome="retry_disallowed",
                        tool_result=None,
                        error=disallowed_error,
                        corrective_retry=False,
                    )
                )
                return finish("failed")

        tool_result = execute_tool(registry, tool_name, arguments)
        last_result = tool_result.result

        tool_error: dict[str, str] | None = (
            dict(tool_result.error)
            if tool_result.error is not None
            else None
        )

        outcome = (
            "tool_success"
            if tool_result.success
            else (tool_error or {}).get("code", "execution_error")
        )

        history.append(
            AttemptRecord(
                step=steps,
                tool_name=tool_name,
                arguments=arguments,
                outcome=outcome,
                tool_result=tool_result,
                error=tool_error,
                corrective_retry=corrective_retry,
            )
        )

        is_repeated_success = any(
            obs.get("outcome") == "tool_success"
            and obs.get("tool_name") == tool_name
            and obs.get("arguments") == arguments
            for obs in observations
        )
        is_repeated = any(
            obs.get("tool_name") == tool_name
            and obs.get("arguments") == arguments
            for obs in observations
        )

        observation: dict[str, Any] = {
            "step": steps,
            "tool_name": tool_name,
            "arguments": arguments,
            "outcome": outcome,
        }

        if tool_result.success:
            observation["result"] = tool_result.result
        else:
            observation["error"] = tool_error
            failed_calls.add(call_sig)

        if is_repeated:
            observation["repeated_action"] = True
            observation["note"] = (
                "This exact tool call was already executed. "
                "Emit final_answer, give_up, or a different action."
            )

        observations.append(observation)
        error_feedback = None

        if tool_result.success:
            if is_repeated_success and config.stop_on_repeat:
                return finish("failed")
            continue

        error_code = (tool_error or {}).get("code", "")
        error_class = (tool_error or {}).get("error_class", "permanent")

        retry_eligible = error_code in ELIGIBLE_RETRY_ERRORS
        has_retry_budget = retries_used < config.max_retries

        if policy in ("blind_retry", "backoff_retry"):
            if retry_eligible and error_class == "transient" and has_retry_budget:
                if steps >= config.max_steps:
                    return finish("step_limit")
                pending_code_retry = (tool_name, dict(arguments))
                next_is_retry = True
                continue
            # Do not end the run prematurely: let the model see the error
            # observation so it can give_up, answer, or choose another call.
            continue

        if policy == "llm_retry" and retry_eligible and has_retry_budget:
            if steps >= config.max_steps:
                return finish("step_limit")

            error_feedback = {
                "code": error_code,
                "error_class": error_class,
                "message": (tool_error or {}).get(
                    "message", "Tool call failed."
                ),
            }
            next_is_retry = True
            continue

        # no_retry (or llm_retry with exhausted budget): pass the error
        # observation to the model so it can give_up, answer, or replan.
        continue

    return finish("step_limit")
