"""Tests for the AgentBench Lite agent controller (v2: grader separated)."""

import pytest

from agentbench.agent import (
    AgentAction,
    AgentConfig,
    FinalAnswer,
    GiveUp,
    MockModel,
    run_agent,
)
from agentbench.execution import (
    create_default_registry,
    wrap_registry_with_transient_failures,
)


def request_action(model):
    """Call the mock model using the expected interface."""
    return model.next_action(
        task="Calculate 10 + 5",
        available_tools=[],
        observations=[],
        error_feedback=None,
        retries_remaining=1,
    )


def test_agent_action_stores_tool_and_arguments():
    action = AgentAction(
        tool_name="calculator",
        arguments={"a": 10, "b": 5, "operation": "add"},
    )

    assert action.tool_name == "calculator"
    assert action.arguments == {
        "a": 10,
        "b": 5,
        "operation": "add",
    }


def test_agent_action_defaults_to_empty_arguments():
    action = AgentAction(tool_name="mock_lookup")
    assert action.arguments == {}


def test_mock_model_returns_actions_in_order():
    first = AgentAction("calculator", {"a": 10})
    second = AgentAction("mock_lookup", {"key": "python"})
    model = MockModel(actions=[first, second])

    assert request_action(model) == first
    assert request_action(model) == second
    assert model.calls == 2


def test_mock_model_returns_malformed_response_for_testing():
    model = MockModel(actions=["malformed"])
    assert request_action(model) == "malformed"


def test_mock_model_returns_none_when_actions_are_exhausted():
    model = MockModel(actions=[AgentAction("calculator")])
    request_action(model)

    assert request_action(model) is None
    assert model.calls == 2


def test_mock_model_copies_input_action_sequence():
    actions = [AgentAction("calculator")]
    model = MockModel(actions=actions)

    actions.append(AgentAction("mock_lookup"))

    assert request_action(model) == AgentAction("calculator")
    assert request_action(model) is None


def test_default_agent_config():
    config = AgentConfig()
    assert config.strategy == "recovery"
    assert config.max_steps == 5
    assert config.max_retries == 1
    assert config.stop_on_repeat is False


@pytest.mark.parametrize(
    "strategy",
    ["baseline", "recovery", "no_retry", "blind_retry", "llm_retry", "backoff_retry"],
)
def test_agent_config_accepts_supported_strategies(strategy):
    assert AgentConfig(strategy=strategy).strategy == strategy


@pytest.mark.parametrize("strategy", ["invalid", "", None])
def test_agent_config_rejects_invalid_strategy(strategy):
    with pytest.raises(ValueError, match="Strategy"):
        AgentConfig(strategy=strategy)


@pytest.mark.parametrize("max_steps", [0, -1, True, 1.5, "5"])
def test_agent_config_rejects_invalid_step_limits(max_steps):
    with pytest.raises(ValueError, match="max_steps"):
        AgentConfig(max_steps=max_steps)


@pytest.mark.parametrize("max_retries", [-1, True, 1.5, "1"])
def test_agent_config_rejects_invalid_retry_limits(max_retries):
    with pytest.raises(ValueError, match="max_retries"):
        AgentConfig(max_retries=max_retries)


@pytest.mark.parametrize("backoff", [-0.1, True, "1"])
def test_agent_config_rejects_invalid_backoff_base_seconds(backoff):
    with pytest.raises(ValueError, match="backoff_base_seconds"):
        AgentConfig(backoff_base_seconds=backoff)


@pytest.mark.parametrize("stop_on_repeat", ["true", 1, None])
def test_agent_config_rejects_invalid_stop_on_repeat(stop_on_repeat):
    with pytest.raises(ValueError, match="stop_on_repeat"):
        AgentConfig(stop_on_repeat=stop_on_repeat)


def test_agent_config_allows_zero_retries():
    assert AgentConfig(max_retries=0).max_retries == 0


def test_agent_config_is_immutable():
    config = AgentConfig()
    with pytest.raises(AttributeError):
        config.max_steps = 10  # type: ignore[misc]


def test_agent_completes_task_with_explicit_final_answer():
    model = MockModel(
        actions=[
            AgentAction("calculator", {"a": 10, "b": 5, "operation": "add"}),
            FinalAnswer(15),
        ]
    )

    result = run_agent(
        task="Calculate 10 + 5",
        model=model,
        registry=create_default_registry(),
    )

    assert result.status == "success"
    assert result.result == 15
    assert result.steps == 2
    assert len(result.history) == 2
    assert result.history[0].outcome == "tool_success"
    assert result.history[1].outcome == "final_answer"


def test_agent_terminates_with_give_up():
    model = MockModel(actions=[GiveUp("Tool cannot do this.")])

    result = run_agent(
        task="Impossible request",
        model=model,
        registry=create_default_registry(),
    )

    assert result.status == "gave_up"
    assert result.result is None
    assert result.give_up_reason == "Tool cannot do this."
    assert result.steps == 1
    assert result.history[0].outcome == "give_up"


def test_agent_gives_up_with_non_string_reason_is_invalid_action():
    model = MockModel(actions=[GiveUp(123)])  # type: ignore[arg-type]

    result = run_agent(
        task="Bad give up",
        model=model,
        registry=create_default_registry(),
    )

    assert result.status == "invalid_action"
    assert result.history[0].error is not None
    assert result.history[0].error["code"] == "malformed_action"


def test_tool_success_does_not_leak_oracle_completion_feedback():
    class ObservingModel:
        def __init__(self):
            self.seen_observations = []

        def next_action(
            self,
            task,
            available_tools,
            observations,
            error_feedback,
            retries_remaining,
        ):
            self.seen_observations.append(observations)
            if len(self.seen_observations) == 1:
                return AgentAction(
                    "calculator", {"a": 2, "b": 3, "operation": "add"}
                )
            return FinalAnswer(5)

    model = ObservingModel()
    result = run_agent(
        task="Calculate 16",
        model=model,
        registry=create_default_registry(),
    )

    assert result.status == "success"
    assert result.result == 5
    first_obs = model.seen_observations[1][0]
    assert first_obs["outcome"] == "tool_success"
    assert "task_complete" not in first_obs


def test_no_retry_blocks_repeating_failed_call_but_shows_observation():
    model = MockModel(
        actions=[
            AgentAction("missing_tool", {}),
            AgentAction("missing_tool", {}),
        ]
    )

    result = run_agent(
        task="Run missing tool",
        model=model,
        registry=create_default_registry(),
        config=AgentConfig(strategy="no_retry"),
    )

    assert result.status == "failed"
    assert result.steps == 2
    assert result.retries_used == 0
    assert model.calls == 2
    assert result.history[0].error is not None
    assert result.history[0].error["code"] == "unknown_tool"
    assert result.history[1].outcome == "retry_disallowed"


def test_no_retry_allows_give_up_after_tool_error():
    model = MockModel(
        actions=[
            AgentAction("missing_tool", {}),
            GiveUp("Tool unavailable."),
        ]
    )

    result = run_agent(
        task="Run missing tool",
        model=model,
        registry=create_default_registry(),
        config=AgentConfig(strategy="no_retry"),
    )

    assert result.status == "gave_up"
    assert result.steps == 2
    assert result.retries_used == 0


def test_recovery_succeeds_after_corrective_retry():
    model = MockModel(
        actions=[
            AgentAction("missing_tool", {}),
            AgentAction("calculator", {"a": 10, "b": 5, "operation": "add"}),
            FinalAnswer(15),
        ]
    )

    result = run_agent(
        task="Calculate 10 + 5",
        model=model,
        registry=create_default_registry(),
    )

    assert result.status == "success"
    assert result.result == 15
    assert result.steps == 3
    assert result.retries_used == 1
    assert result.history[0].outcome == "unknown_tool"
    assert result.history[0].corrective_retry is False
    assert result.history[1].corrective_retry is True


def test_validation_failure_can_be_corrected():
    model = MockModel(
        actions=[
            AgentAction("calculator", {"a": 10}),
            AgentAction("calculator", {"a": 10, "b": 5, "operation": "add"}),
            FinalAnswer(15),
        ]
    )

    result = run_agent(
        task="Calculate 10 + 5",
        model=model,
        registry=create_default_registry(),
    )

    assert result.status == "success"
    assert result.history[0].error is not None
    assert result.history[0].error["code"] == "validation_error"
    assert result.retries_used == 1


def test_execution_failure_can_be_corrected():
    model = MockModel(
        actions=[
            AgentAction("calculator", {"a": 10, "b": 0, "operation": "divide"}),
            AgentAction("calculator", {"a": 10, "b": 5, "operation": "divide"}),
            FinalAnswer(2.0),
        ]
    )

    result = run_agent(
        task="Divide 10 by 5",
        model=model,
        registry=create_default_registry(),
    )

    assert result.status == "success"
    assert result.history[0].error is not None
    assert result.history[0].error["code"] == "execution_error"
    assert result.history[1].tool_result is not None
    assert result.history[1].tool_result.result == 2.0
    assert result.retries_used == 1


def test_second_failure_exhausts_retry_and_passes_observation():
    model = MockModel(
        actions=[
            AgentAction("missing_tool", {}),
            AgentAction("another_missing_tool", {}),
            GiveUp("Both tools missing."),
        ]
    )

    result = run_agent(
        task="Run a tool",
        model=model,
        registry=create_default_registry(),
    )

    assert result.status == "gave_up"
    assert result.retries_used == 1
    assert result.steps == 3
    assert model.calls == 3


def test_malformed_action_returns_structured_failure():
    model = MockModel(actions=["not an action"])

    result = run_agent(
        task="Calculate 10 + 5",
        model=model,
        registry=create_default_registry(),
    )

    assert result.status == "invalid_action"
    assert result.history[0].outcome == "invalid_action"
    assert result.history[0].error is not None
    assert result.history[0].error["code"] == "malformed_action"
    assert model.calls == 1


def test_null_action_returns_invalid_action():
    model = MockModel(actions=[None])

    result = run_agent(
        task="Calculate 10 + 5",
        model=model,
        registry=create_default_registry(),
    )

    assert result.status == "invalid_action"
    assert result.steps == 1
    assert result.history[0].error is not None
    assert result.history[0].error["code"] == "malformed_action"


def test_model_exception_returns_safe_structured_failure():
    class FailingModel:
        def next_action(self, **kwargs):
            raise RuntimeError("private implementation detail")

    result = run_agent(
        task="Calculate 10 + 5",
        model=FailingModel(),
        registry=create_default_registry(),
    )

    assert result.status == "model_error"
    assert result.history[0].error is not None
    assert result.history[0].error["code"] == "model_error"
    assert "private implementation detail" not in result.history[0].error["message"]


def test_step_limit_stops_repeated_incomplete_actions():
    model = MockModel(
        actions=[
            AgentAction("calculator", {"a": 1, "b": 1, "operation": "add"}),
            AgentAction("calculator", {"a": 2, "b": 2, "operation": "add"}),
            AgentAction("calculator", {"a": 3, "b": 3, "operation": "add"}),
        ]
    )

    result = run_agent(
        task="Calculate a result of 100",
        model=model,
        registry=create_default_registry(),
        config=AgentConfig(max_steps=2),
    )

    assert result.status == "step_limit"
    assert result.steps == 2
    assert model.calls == 2


def test_recovery_cannot_exceed_step_limit():
    model = MockModel(actions=[AgentAction("missing_tool", {})])

    result = run_agent(
        task="Run a tool",
        model=model,
        registry=create_default_registry(),
        config=AgentConfig(max_steps=1, max_retries=1),
    )

    assert result.status == "step_limit"
    assert result.steps == 1
    assert result.retries_used == 0
    assert model.calls == 1


def test_model_is_not_called_again_after_final_answer():
    model = MockModel(
        actions=[
            FinalAnswer(15),
            AgentAction("missing_tool", {}),
        ]
    )

    result = run_agent(
        task="Calculate 10 + 5",
        model=model,
        registry=create_default_registry(),
    )

    assert result.status == "success"
    assert model.calls == 1
    assert result.steps == 1


def test_empty_task_is_rejected():
    model = MockModel(actions=[])

    with pytest.raises(ValueError, match="non-empty"):
        run_agent(
            task=" ",
            model=model,
            registry=create_default_registry(),
        )

    assert model.calls == 0


def test_model_receives_error_feedback_and_remaining_retry_budget():
    class RecordingModel:
        def __init__(self):
            self.calls = []

        def next_action(
            self,
            task,
            available_tools,
            observations,
            error_feedback,
            retries_remaining,
        ):
            self.calls.append(
                {
                    "error_feedback": error_feedback,
                    "retries_remaining": retries_remaining,
                    "observations": observations,
                }
            )

            if len(self.calls) == 1:
                return AgentAction("unknown_tool")
            if len(self.calls) == 2:
                return AgentAction("calculator", {"a": 1, "b": 1, "operation": "add"})
            return FinalAnswer(2)

    model = RecordingModel()

    result = run_agent(
        task="Calculate one plus one",
        model=model,
        registry=create_default_registry(),
        config=AgentConfig(strategy="recovery", max_retries=1),
    )

    assert result.status == "success"
    assert result.retries_used == 1
    assert len(model.calls) == 3

    assert model.calls[0]["error_feedback"] is None
    assert model.calls[0]["retries_remaining"] == 1
    assert model.calls[1]["error_feedback"]["code"] == "unknown_tool"
    assert model.calls[1]["retries_remaining"] == 0
    assert model.calls[1]["observations"][0]["outcome"] == "unknown_tool"


def test_malformed_action_during_retry_is_recorded():
    model = MockModel(actions=[AgentAction("unknown_tool"), None])

    result = run_agent(
        task="Calculate two",
        model=model,
        registry=create_default_registry(),
        config=AgentConfig(strategy="recovery", max_retries=1),
    )

    assert result.status == "invalid_action"
    assert result.steps == 2
    assert result.retries_used == 1
    assert result.history[0].error is not None
    assert result.history[0].error["code"] == "unknown_tool"
    assert result.history[1].outcome == "invalid_action"
    assert result.history[1].corrective_retry is True


def test_repeated_action_adds_observation_note():
    class ObservingModel:
        def __init__(self):
            self.calls = []

        def next_action(
            self,
            task,
            available_tools,
            observations,
            error_feedback,
            retries_remaining,
        ):
            self.calls.append(observations)
            if len(self.calls) <= 2:
                return AgentAction(
                    "calculator",
                    {"a": 1, "b": 1, "operation": "add"},
                )
            return FinalAnswer(2)

    model = ObservingModel()
    result = run_agent(
        task="Calculate 1 + 1",
        model=model,
        registry=create_default_registry(),
        config=AgentConfig(max_steps=3),
    )

    assert result.status == "success"
    assert result.steps == 3
    assert model.calls[2][1]["repeated_action"] is True
    assert "already executed" in model.calls[2][1]["note"]


def test_stop_on_repeat_terminates_repeated_action():
    action = AgentAction("calculator", {"a": 1, "b": 1, "operation": "add"})
    model = MockModel(actions=[action, action, action])

    result = run_agent(
        task="Calculate 4",
        model=model,
        registry=create_default_registry(),
        config=AgentConfig(max_steps=5, stop_on_repeat=True),
    )

    assert result.status == "failed"
    assert result.steps == 2
    assert model.calls == 2


def test_retry_exhaustion_after_validation_and_execution_errors():
    model = MockModel(
        actions=[
            AgentAction("calculator", {"a": 10}),
            AgentAction("calculator", {"a": 10, "b": 0, "operation": "divide"}),
            AgentAction("calculator", {"a": 10, "b": 0, "operation": "divide"}),
        ]
    )

    result = run_agent(
        task="Calculate 10 + 5",
        model=model,
        registry=create_default_registry(),
        config=AgentConfig(strategy="recovery", max_retries=1),
    )

    assert result.status == "failed"
    assert result.steps == 3
    assert result.retries_used == 1
    assert model.calls == 3
    assert result.history[0].error is not None
    assert result.history[0].error["code"] == "validation_error"
    assert result.history[1].error is not None
    assert result.history[1].error["code"] == "execution_error"
    assert result.history[1].corrective_retry is True
    assert result.history[2].outcome == "retry_disallowed"


# ---------------------------------------------------------
# Phase 2: Four policies, transient vs permanent, backoff, retry budget
# ---------------------------------------------------------


def test_blind_retry_recovers_transient_error_without_extra_llm_call():
    model = MockModel(
        actions=[
            AgentAction("calculator", {"a": 4, "b": 6, "operation": "add"}),
            FinalAnswer(10),
        ]
    )
    flaky = wrap_registry_with_transient_failures(
        create_default_registry(), fail_count=1
    )

    result = run_agent(
        task="Add 4 and 6.",
        model=model,
        registry=flaky,
        config=AgentConfig(strategy="blind_retry", max_retries=1),
    )

    assert result.status == "success"
    assert result.result == 10
    assert result.steps == 3
    assert result.retries_used == 1
    assert result.llm_calls == 2
    assert model.calls == 2
    assert result.history[0].error is not None
    assert result.history[0].error["error_class"] == "transient"
    assert result.history[1].corrective_retry is True
    assert result.history[1].outcome == "tool_success"


def test_blind_retry_skips_permanent_errors_and_lets_model_give_up():
    model = MockModel(
        actions=[
            AgentAction("calculator", {"a": 10, "b": 0, "operation": "divide"}),
            GiveUp("Cannot divide by zero."),
        ]
    )

    result = run_agent(
        task="Divide 10 by 0.",
        model=model,
        registry=create_default_registry(),
        config=AgentConfig(strategy="blind_retry", max_retries=2),
    )

    assert result.status == "gave_up"
    assert result.steps == 2
    assert result.retries_used == 0
    assert result.llm_calls == 2
    assert result.history[0].error is not None
    assert result.history[0].error["error_class"] == "permanent"


def test_backoff_retry_uses_exponential_delays_with_custom_sleep():
    recorded_delays: list[float] = []
    model = MockModel(
        actions=[
            AgentAction("calculator", {"a": 3, "b": 5, "operation": "add"}),
            FinalAnswer(8),
        ]
    )
    flaky = wrap_registry_with_transient_failures(
        create_default_registry(), fail_count=2
    )

    result = run_agent(
        task="Add 3 and 5.",
        model=model,
        registry=flaky,
        config=AgentConfig(
            strategy="backoff_retry",
            max_retries=2,
            max_steps=5,
            backoff_base_seconds=0.5,
            sleep_fn=recorded_delays.append,
        ),
    )

    assert result.status == "success"
    assert result.result == 8
    assert result.retries_used == 2
    assert result.llm_calls == 2
    assert recorded_delays == [0.5, 1.0]
    assert result.backoff_delays == (0.5, 1.0)


def test_multi_retry_budget_respects_hard_step_limit():
    model = MockModel(
        actions=[
            AgentAction("calculator", {"a": 1, "b": 2, "operation": "add"}),
            FinalAnswer(3),
        ]
    )
    flaky = wrap_registry_with_transient_failures(
        create_default_registry(), fail_count=5
    )

    result = run_agent(
        task="Add 1 and 2.",
        model=model,
        registry=flaky,
        config=AgentConfig(
            strategy="blind_retry",
            max_retries=5,
            max_steps=3,
        ),
    )

    assert result.status == "step_limit"
    assert result.steps == 3
    assert result.retries_used == 2
    assert result.llm_calls == 1
