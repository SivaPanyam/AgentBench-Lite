"""Tests for OpenAI-compatible provider adapter (mocked HTTP, no paid calls)."""

from io import BytesIO
import json
from unittest.mock import patch

import pytest

from agentbench.agent import AgentAction, FinalAnswer, GiveUp
from agentbench.providers import OpenAICompatibleAdapter, ProviderError


def _mock_response(content: dict, usage: dict | None = None) -> BytesIO:
    body: dict = {"choices": [{"message": {"content": json.dumps(content)}}]}
    if usage is not None:
        body["usage"] = usage
    return BytesIO(json.dumps(body).encode("utf-8"))


def test_adapter_reads_key_from_env_and_never_exposes_it(monkeypatch):
    monkeypatch.delenv("TEST_API_KEY", raising=False)
    adapter = OpenAICompatibleAdapter(model="gpt-test", api_key_env="TEST_API_KEY")
    with pytest.raises(ProviderError, match="TEST_API_KEY"):
        adapter.next_action("Add 1+1", [{"name": "calculator"}], [], None, 1)


def test_adapter_parses_tool_call_and_usage(monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "sk-secret-value")
    adapter = OpenAICompatibleAdapter(
        model="gpt-test",
        api_key_env="TEST_API_KEY",
        input_cost_per_1m_tokens=1.0,
        output_cost_per_1m_tokens=2.0,
    )
    resp = _mock_response(
        {"type": "tool_call", "tool_name": "calculator", "arguments": {"a": 1, "b": 2, "operation": "add"}},
        usage={"prompt_tokens": 100, "completion_tokens": 50},
    )
    with patch("agentbench.providers.urlopen", return_value=resp):
        action = adapter.next_action("Add 1 and 2", [{"name": "calculator"}], [], None, 1)

    assert action == AgentAction("calculator", {"a": 1, "b": 2, "operation": "add"})
    assert adapter.last_usage == {"prompt_tokens": 100, "completion_tokens": 50}
    assert adapter.estimate_cost(100, 50) == pytest.approx(0.0002)


def test_adapter_parses_final_answer_and_give_up(monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "sk-secret-value")
    adapter = OpenAICompatibleAdapter(model="gpt-test", api_key_env="TEST_API_KEY")

    with patch(
        "agentbench.providers.urlopen",
        return_value=_mock_response({"type": "final_answer", "value": 42}),
    ):
        assert adapter.next_action("t", [], [], None, 0) == FinalAnswer(42)

    with patch(
        "agentbench.providers.urlopen",
        return_value=_mock_response({"type": "give_up", "reason": "impossible"}),
    ):
        assert adapter.next_action("t", [], [], None, 0) == GiveUp("impossible")
