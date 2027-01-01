
"""Tests for the Ollama model adapter."""

import json
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest

from agentbench.agent import AgentAction, FinalAnswer, GiveUp
from agentbench.ollama_model import OllamaModel, OllamaModelError


def make_response(data):
    """Build a fresh mock Ollama API response."""
    content = json.dumps(data)
    body = json.dumps(
        {"message": {"content": content}}
    ).encode("utf-8")
    return BytesIO(body)


def make_raw_response(content):
    """Build a mock response with specified raw message content."""
    body = json.dumps(
        {"message": {"content": content}}
    ).encode("utf-8")
    return BytesIO(body)


def make_model():
    """Create an adapter configured for tests."""
    return OllamaModel(
        model="gemma3:1b",
        base_url="http://localhost:11434",
        timeout=10,
    )


def calculator_arguments():
    """Return valid calculator arguments."""
    return {
        "a": 4,
        "b": 6,
        "operation": "add",
    }


def test_valid_response_returns_agent_action():
    with patch(
        "agentbench.ollama_model.urlopen",
        side_effect=[
            make_response({"tool_name": "calculator"}),
            make_response(calculator_arguments()),
        ],
    ) as mock_urlopen:
        result = make_model().next_action(
            task="Calculate 4 + 6",
            available_tools=[{"name": "calculator"}],
            observations=[],
            error_feedback=None,
            retries_remaining=1,
        )

    assert result == AgentAction(
        "calculator",
        calculator_arguments(),
    )
    assert mock_urlopen.call_count == 2


def test_request_contains_task_tools_and_feedback():
    with patch(
        "agentbench.ollama_model.urlopen",
        side_effect=[
            make_response({"tool_name": "mock_lookup"}),
            make_response({"key": "python"}),
        ],
    ) as mock_urlopen:
        result = make_model().next_action(
            task="Look up Python",
            available_tools=[{"name": "mock_lookup"}],
            observations=[{"outcome": "unknown_tool"}],
            error_feedback={
                "code": "unknown_tool",
                "message": "Retry",
            },
            retries_remaining=0,
        )

    assert result == AgentAction(
        "mock_lookup",
        {"key": "python"},
    )

    first_request = mock_urlopen.call_args_list[0].args[0]
    second_request = mock_urlopen.call_args_list[1].args[0]

    first_payload = json.loads(
        first_request.data.decode("utf-8")
    )
    second_payload = json.loads(
        second_request.data.decode("utf-8")
    )

    assert (
        first_request.full_url
        == "http://localhost:11434/api/chat"
    )
    assert (
        second_request.full_url
        == "http://localhost:11434/api/chat"
    )

    assert first_payload["model"] == "gemma3:1b"
    assert second_payload["model"] == "gemma3:1b"
    assert first_payload["stream"] is False
    assert second_payload["stream"] is False

    # First request selects the tool.
    selection_schema = first_payload["format"]
    assert selection_schema["type"] == "object"
    assert selection_schema["required"] == ["tool_name"]
    assert selection_schema["properties"]["tool_name"]["enum"] == [
        "mock_lookup",
        "final_answer",
        "give_up",
    ]

    user_message = first_payload["messages"][1]["content"]
    assert "Look up Python" in user_message
    assert "unknown_tool" in user_message
    assert "Retry" in user_message
    assert "Retries remaining: 0" in user_message

    # Second request generates arguments for the selected tool.
    argument_schema = second_payload["format"]
    assert argument_schema["type"] == "object"
    assert argument_schema["required"] == ["key"]
    assert argument_schema["additionalProperties"] is False
    assert argument_schema["properties"]["key"]["type"] == "string"


def test_calculator_schema_requires_all_arguments():
    with patch(
        "agentbench.ollama_model.urlopen",
        side_effect=[
            make_response({"tool_name": "calculator"}),
            make_response(calculator_arguments()),
        ],
    ) as mock_urlopen:
        make_model().next_action(
            task="Calculate 4 + 6",
            available_tools=[{"name": "calculator"}],
            observations=[],
            error_feedback=None,
            retries_remaining=0,
        )

    second_request = mock_urlopen.call_args_list[1].args[0]
    payload = json.loads(
        second_request.data.decode("utf-8")
    )
    schema = payload["format"]

    assert schema["required"] == ["a", "b", "operation"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["a"]["type"] == "number"
    assert schema["properties"]["b"]["type"] == "number"
    assert schema["properties"]["operation"]["type"] == "string"
    assert schema["properties"]["operation"]["enum"] == [
        "add",
        "subtract",
        "multiply",
        "divide",
    ]


@pytest.mark.parametrize(
    "selection",
    [
        [],
        {"tool_name": "calculator", "arguments": {}},
        {"tool_name": "calculator", "extra": True},
    ],
)
def test_invalid_tool_selection_raises_error(selection):
    with patch(
        "agentbench.ollama_model.urlopen",
        return_value=make_response(selection),
    ):
        with pytest.raises(OllamaModelError):
            make_model().next_action(
                "test",
                [{"name": "calculator"}],
                [],
                None,
                0,
            )


def test_unavailable_tool_raises_error():
    with patch(
        "agentbench.ollama_model.urlopen",
        return_value=make_response(
            {"tool_name": "unknown_tool"}
        ),
    ):
        with pytest.raises(
            OllamaModelError,
            match="unavailable",
        ):
            make_model().next_action(
                "test",
                [{"name": "calculator"}],
                [],
                None,
                0,
            )


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        {},
        {"a": 4, "b": 6},
        {"a": "4", "b": 6, "operation": "add"},
        {"a": 4, "b": True, "operation": "add"},
        {"a": 4, "b": 6, "operation": "invalid"},
        {
            "a": 4,
            "b": 6,
            "operation": "add",
            "extra": True,
        },
    ],
)
def test_invalid_arguments_raise_error(arguments):
    with patch(
        "agentbench.ollama_model.urlopen",
        side_effect=[
            make_response({"tool_name": "calculator"}),
            make_response(arguments),
        ],
    ):
        with pytest.raises(OllamaModelError):
            make_model().next_action(
                "Calculate 4 + 6",
                [{"name": "calculator"}],
                [],
                None,
                0,
            )


def test_invalid_json_content_raises_error():
    with patch(
        "agentbench.ollama_model.urlopen",
        side_effect=[
            make_response({"tool_name": "calculator"}),
            make_raw_response("not json"),
        ],
    ):
        with pytest.raises(
            OllamaModelError,
            match="invalid JSON content",
        ):
            make_model().next_action(
                "Calculate 4 + 6",
                [{"name": "calculator"}],
                [],
                None,
                0,
            )


def test_missing_message_content_raises_error():
    response = BytesIO(b'{"unexpected": {}}')

    with patch(
        "agentbench.ollama_model.urlopen",
        return_value=response,
    ):
        with pytest.raises(
            OllamaModelError,
            match="invalid JSON content",
        ):
            make_model().next_action(
                "test",
                [{"name": "calculator"}],
                [],
                None,
                0,
            )


def test_http_error_raises_safe_error():
    error = HTTPError(
        url="http://localhost:11434/api/chat",
        code=500,
        msg="Internal Server Error",
        hdrs=None,
        fp=BytesIO(b""),
    )

    with patch(
        "agentbench.ollama_model.urlopen",
        side_effect=error,
    ):
        with pytest.raises(
            OllamaModelError,
            match="HTTP status 500",
        ):
            make_model().next_action(
                "test",
                [{"name": "calculator"}],
                [],
                None,
                0,
            )


@pytest.mark.parametrize(
    "failure",
    [
        URLError("connection refused"),
        TimeoutError("request timed out"),
    ],
)
def test_connection_failure_and_timeout_raise_safe_error(failure):
    with patch(
        "agentbench.ollama_model.urlopen",
        side_effect=failure,
    ):
        with pytest.raises(OllamaModelError):
            make_model().next_action(
                "test",
                [{"name": "calculator"}],
                [],
                None,
                0,
            )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": ""},
        {"base_url": ""},
        {"timeout": 0},
        {"timeout": -1},
        {"timeout": True},
        {"timeout": "10"},
    ],
)
def test_invalid_constructor_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        OllamaModel(**kwargs)


def test_argument_prompt_does_not_leak_hardcoded_numeric_example():
    with patch(
        "agentbench.ollama_model.urlopen",
        side_effect=[
            make_response({"tool_name": "calculator"}),
            make_response({"a": 7, "b": 8, "operation": "multiply"}),
        ],
    ) as mock_urlopen:
        make_model().next_action(
            task="Multiply 7 by 8.",
            available_tools=[{"name": "calculator"}],
            observations=[],
            error_feedback=None,
            retries_remaining=1,
        )

    second_request = mock_urlopen.call_args_list[1].args[0]
    payload = json.loads(second_request.data.decode("utf-8"))
    argument_prompt = payload["messages"][1]["content"]

    assert "a=10" not in argument_prompt
    assert "b=5" not in argument_prompt


def test_ollama_model_returns_final_answer_from_last_tool_success():
    with patch(
        "agentbench.ollama_model.urlopen",
        return_value=make_response({"tool_name": "final_answer"}),
    ):
        action = make_model().next_action(
            task="Add 4 and 6.",
            available_tools=[{"name": "calculator"}],
            observations=[
                {"step": 1, "outcome": "tool_success", "result": 10},
            ],
            error_feedback=None,
            retries_remaining=1,
        )

    assert action == FinalAnswer(value=10)


def test_ollama_model_returns_give_up_when_selected():
    with patch(
        "agentbench.ollama_model.urlopen",
        return_value=make_response({"tool_name": "give_up"}),
    ):
        action = make_model().next_action(
            task="Divide 10 by 0.",
            available_tools=[{"name": "calculator"}],
            observations=[
                {
                    "step": 1,
                    "outcome": "execution_error",
                    "error": {"code": "execution_error", "message": "zero"},
                }
            ],
            error_feedback=None,
            retries_remaining=0,
        )

    assert isinstance(action, GiveUp)
