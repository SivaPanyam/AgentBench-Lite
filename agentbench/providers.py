"""Stdlib provider adapters for hosted and larger local OpenAI-compatible APIs.

Reads API keys strictly from environment variables (never hardcoded, logged, or
persisted in result JSON). Supports OpenAI, Groq, Together, OpenRouter, vLLM,
and LM Studio chat-completions endpoints with zero external dependencies.
"""

import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from agentbench.agent import AgentAction, FinalAnswer, GiveUp


class ProviderError(RuntimeError):
    """Raised when a model provider cannot return a valid action."""


class OpenAICompatibleAdapter:
    """Adapt any OpenAI-compatible ``/chat/completions`` endpoint to ModelInterface."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 60.0,
        input_cost_per_1m_tokens: float | None = None,
        output_cost_per_1m_tokens: float | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")
        if not isinstance(api_key_env, str) or not api_key_env.strip():
            raise ValueError("api_key_env must be a non-empty string.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be a positive number.")

        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env.strip()
        self.timeout = float(timeout)
        self.input_cost_per_1m_tokens = input_cost_per_1m_tokens
        self.output_cost_per_1m_tokens = output_cost_per_1m_tokens
        self.last_usage: dict[str, int | None] = {
            "prompt_tokens": None,
            "completion_tokens": None,
        }

    def _get_api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise ProviderError(
                f"Missing API key in environment variable {self.api_key_env!r}."
            )
        return key

    def estimate_cost(self, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
        """Return USD cost if both token counts and unit prices are configured."""
        if (
            prompt_tokens is None
            or completion_tokens is None
            or self.input_cost_per_1m_tokens is None
            or self.output_cost_per_1m_tokens is None
        ):
            return None
        return (
            prompt_tokens * self.input_cost_per_1m_tokens
            + completion_tokens * self.output_cost_per_1m_tokens
        ) / 1_000_000.0

    def next_action(
        self,
        task: str,
        available_tools: list[dict[str, Any]],
        observations: list[dict[str, Any]],
        error_feedback: dict[str, str] | None,
        retries_remaining: int,
    ) -> AgentAction | FinalAnswer | GiveUp:
        """Request one structured action JSON object from the provider."""
        api_key = self._get_api_key()
        tool_names = [t["name"] for t in available_tools if isinstance(t, dict) and "name" in t]

        system_prompt = (
            "You are a tool-using agent. Respond ONLY with a JSON object:\n"
            '- Tool call: {"type": "tool_call", "tool_name": "<name>", "arguments": {...}}\n'
            '- Final answer: {"type": "final_answer", "value": <value>}\n'
            '- Give up: {"type": "give_up", "reason": "<short reason>"}\n'
            f"Available tools: {tool_names}"
        )
        user_prompt = json.dumps(
            {
                "task": task,
                "available_tools": available_tools,
                "observations": observations,
                "error_feedback": error_feedback,
                "retries_remaining": retries_remaining,
            },
            default=str,
        )

        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )

        try:
            with urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            raise ProviderError(f"Provider returned HTTP status {exc.code}.") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise ProviderError("Could not connect to provider or request timed out.") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError("Provider returned an invalid JSON response.") from exc

        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            self.last_usage = {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }
        else:
            self.last_usage = {"prompt_tokens": None, "completion_tokens": None}

        try:
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise ProviderError("Provider returned malformed action content.") from exc

        if not isinstance(parsed, dict):
            raise ProviderError("Provider action content must be a JSON object.")

        action_type = parsed.get("type")
        if action_type == "tool_call":
            return AgentAction(
                tool_name=str(parsed.get("tool_name", "")),
                arguments=dict(parsed.get("arguments", {})),
            )
        if action_type == "final_answer":
            return FinalAnswer(value=parsed.get("value"))
        if action_type == "give_up":
            return GiveUp(reason=str(parsed.get("reason", "")))

        raise ProviderError(f"Unsupported provider action type: {action_type!r}")
