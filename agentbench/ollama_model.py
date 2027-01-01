
"""Ollama-backed model adapter for AgentBench Lite."""

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from agentbench.agent import AgentAction, FinalAnswer, GiveUp


class OllamaModelError(RuntimeError):
    """Raised when Ollama cannot provide a valid model action."""


class OllamaModel:
    """Implement the model interface using Ollama's local chat API."""

    def __init__(
        self,
        model: str = "llama3.2:latest",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")

        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")

        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive number.")

        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.last_usage: dict[str, int | None] = {
            "prompt_tokens": None,
            "completion_tokens": None,
        }

    @staticmethod
    def _json_type(expected_type: Any) -> str:
        """Convert Python types or registry type descriptions to JSON Schema."""
        if isinstance(expected_type, str):
            normalized = expected_type.strip().lower()

            type_mapping = {
                "int": "number",
                "float": "number",
                "number": "number",
                "integer": "number",
                "numeric": "number",
                "int or float": "number",
                "str": "string",
                "string": "string",
                "bool": "boolean",
                "boolean": "boolean",
                "dict": "object",
                "object": "object",
                "list": "array",
                "array": "array",
            }

            if normalized not in type_mapping:
                raise ValueError(
                    f"Unsupported argument type description: "
                    f"{expected_type!r}"
                )

            return type_mapping[normalized]

        accepted = (
            expected_type
            if isinstance(expected_type, tuple)
            else (expected_type,)
        )

        # bool is a subclass of int, so check it separately.
        if bool in accepted and not any(
            item in (int, float) for item in accepted
        ):
            return "boolean"

        if any(item in (int, float) for item in accepted):
            return "number"
        if str in accepted:
            return "string"
        if dict in accepted:
            return "object"
        if list in accepted:
            return "array"

        raise ValueError(
            f"Unsupported argument type: {expected_type!r}"
        )

    @classmethod
    def _argument_schema(
        cls,
        tool: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a JSON Schema from a tool's registered argument descriptions."""
        supplied = tool.get("argument_schema")

        properties: dict[str, Any]
        if isinstance(supplied, dict):
            properties = {}

            for name, expected in supplied.items():
                if not isinstance(name, str) or not name:
                    raise OllamaModelError(
                        "Tool argument names must be non-empty strings."
                    )

                properties[name] = {
                    "type": cls._json_type(expected)
                }

            if (
                tool.get("name") == "calculator"
                and "operation" in properties
            ):
                properties["operation"]["enum"] = [
                    "add",
                    "subtract",
                    "multiply",
                    "divide",
                ]
        else:
            # Fallback schemas for the built-in tools.
            known_arguments: dict[str, dict[str, Any]] = {
                "calculator": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                    "operation": {
                        "type": "string",
                        "enum": [
                            "add",
                            "subtract",
                            "multiply",
                            "divide",
                        ],
                    },
                },
                "unit_converter": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "mock_lookup": {
                    "key": {"type": "string"},
                },
            }

            tool_name = tool.get("name")
            properties = (
                known_arguments.get(tool_name, {})
                if isinstance(tool_name, str)
                else {}
            )

        return {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }

    def _request_json(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        """Send a structured-output request to Ollama and parse its JSON."""
        payload = {
            "model": self.model,
            "stream": False,
            "messages": messages,
            "format": schema,
            "options": {"temperature": 0},
        }

        body = json.dumps(payload).encode("utf-8")

        request = Request(
            url=f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                response_data = json.loads(
                    response.read().decode("utf-8")
                )
        except HTTPError as exc:
            raise OllamaModelError(
                f"Ollama returned HTTP status {exc.code}."
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise OllamaModelError(
                "Could not connect to Ollama or the request timed out. "
                "Check that Ollama is running and the model is available."
            ) from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OllamaModelError(
                "Ollama returned an invalid API response."
            ) from exc

        if not isinstance(response_data, dict):
            raise OllamaModelError(
                "Ollama returned an unexpected API response."
            )

        if response_data.get("error"):
            raise OllamaModelError(
                f"Ollama API error: {response_data['error']}"
            )

        prompt_tok = response_data.get("prompt_eval_count")
        comp_tok = response_data.get("eval_count")
        self.last_usage = {
            "prompt_tokens": prompt_tok if isinstance(prompt_tok, int) else None,
            "completion_tokens": comp_tok if isinstance(comp_tok, int) else None,
        }

        try:
            message = response_data["message"]
            content = message["content"]

            if not isinstance(content, str):
                raise TypeError("Message content is not a string.")

            result = json.loads(content)
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise OllamaModelError(
                "Ollama returned invalid JSON content."
            ) from exc

        if not isinstance(result, dict):
            raise OllamaModelError(
                "Ollama must return a JSON object."
            )

        return result

    @staticmethod
    def _validate_arguments(
        arguments: Any,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate argument names, primitive types, and enum constraints."""
        if not isinstance(arguments, dict):
            raise OllamaModelError(
                "Tool arguments must be a JSON object."
            )

        properties = schema["properties"]
        required = schema["required"]

        missing = set(required) - set(arguments)
        extra = set(arguments) - set(properties)

        if missing:
            raise OllamaModelError(
                f"Missing required model arguments: {sorted(missing)}"
            )

        if extra:
            raise OllamaModelError(
                f"Unexpected model arguments: {sorted(extra)}"
            )

        for name, value in arguments.items():
            expected = properties[name]["type"]

            if expected == "number":
                valid = (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                )
            elif expected == "string":
                valid = isinstance(value, str)
            elif expected == "boolean":
                valid = isinstance(value, bool)
            elif expected == "object":
                valid = isinstance(value, dict)
            elif expected == "array":
                valid = isinstance(value, list)
            else:
                valid = False

            if not valid:
                raise OllamaModelError(
                    f"Argument '{name}' must have JSON type "
                    f"'{expected}', got {type(value).__name__}."
                )

            allowed = properties[name].get("enum")
            if allowed is not None and value not in allowed:
                raise OllamaModelError(
                    f"Argument '{name}' must be one of {allowed}."
                )

        return arguments

    def next_action(
        self,
        task: str,
        available_tools: list[dict[str, Any]],
        observations: list[Any],
        error_feedback: Any,
        retries_remaining: int,
    ) -> AgentAction | FinalAnswer | GiveUp:
        """Select a tool or terminal action (final_answer / give_up)."""
        if not isinstance(task, str) or not task.strip():
            raise OllamaModelError("Task must be a non-empty string.")

        tools = [
            item
            for item in available_tools
            if isinstance(item, dict)
            and isinstance(item.get("name"), str)
            and item["name"].strip()
        ]

        if not tools:
            raise OllamaModelError("No valid tools were provided.")

        tool_names = [item["name"] for item in tools]
        tool_by_name = {item["name"]: item for item in tools}

        observations_text = json.dumps(
            observations,
            default=str,
            ensure_ascii=False,
        )
        error_text = json.dumps(
            error_feedback,
            default=str,
            ensure_ascii=False,
        )
        tools_text = json.dumps(
            [
                {
                    "name": item["name"],
                    "description": item.get("description", ""),
                    "argument_schema": item.get("argument_schema", {}),
                }
                for item in tools
            ],
            default=str,
            ensure_ascii=False,
        )

        # Stage 1: select a tool or explicit terminal action.
        selectable_names = [*tool_names, "final_answer", "give_up"]
        selection_context = (
            f"Task:\n{task}\n\n"
            f"Available tools:\n{tools_text}\n\n"
            f"Terminal actions:\n"
            "- final_answer: return the latest successful tool result as the final answer.\n"
            "- give_up: stop if the task cannot be completed with the available tools.\n\n"
            f"Previous observations:\n{observations_text}\n\n"
            f"Error feedback:\n{error_text}\n\n"
            f"Retries remaining: {retries_remaining}\n\n"
            "Choose exactly one tool to run, or choose final_answer if a "
            "previous observation already answers the task, or choose give_up "
            "if the task is impossible with the available tools."
        )

        selection = self._request_json(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a careful tool-selection component. "
                        "Choose exactly one option from the supplied enum: "
                        "an available tool, 'final_answer', or 'give_up'. "
                        "Return only the JSON object matching the schema. "
                        "Never invent a tool name."
                    ),
                },
                {
                    "role": "user",
                    "content": selection_context,
                },
            ],
            {
                "type": "object",
                "properties": {
                    "tool_name": {
                        "type": "string",
                        "enum": selectable_names,
                    }
                },
                "required": ["tool_name"],
                "additionalProperties": False,
            },
        )

        if set(selection) != {"tool_name"}:
            raise OllamaModelError(
                "Tool selection must contain only tool_name."
            )

        tool_name = selection["tool_name"]

        if tool_name == "final_answer":
            last_result: Any = None
            for obs in reversed(observations):
                if isinstance(obs, dict) and obs.get("outcome") == "tool_success":
                    last_result = obs.get("result")
                    break
            return FinalAnswer(value=last_result)

        if tool_name == "give_up":
            return GiveUp(
                reason="Model determined the task cannot be completed with available tools."
            )

        if not isinstance(tool_name, str) or tool_name not in tool_by_name:
            raise OllamaModelError(
                "The model selected an unavailable tool."
            )

        # Stage 2: generate arguments for the selected tool.
        selected_tool = tool_by_name[tool_name]
        argument_schema = self._argument_schema(selected_tool)

        argument_context = (
            f"Task (follow this wording exactly):\n{task}\n\n"
            f"Selected tool: {tool_name}\n"
            f"Tool description: "
            f"{selected_tool.get('description', '')}\n\n"
            f"Required argument schema:\n"
            f"{json.dumps(argument_schema, ensure_ascii=False)}\n\n"
            f"Previous observations:\n{observations_text}\n\n"
            f"Error feedback:\n{error_text}\n\n"
            f"Retries remaining: {retries_remaining}\n\n"
            "Argument-generation rules:\n"
            "1. Extract arguments from the task, not from assumptions.\n"
            "2. Preserve every number and operand exactly as stated.\n"
            "3. Preserve the requested operation, operand order, and unit direction exactly as stated.\n"
            "4. Do not substitute numbers from previous observations for "
            "the values requested by the task.\n"
            "5. Use previous observations to identify failed or incorrect "
            "attempts. Do not blindly repeat an incorrect action.\n"
            "6. If an observation shows a successful tool call but the "
            "task is still incomplete, reconsider the arguments using the "
            "original task rather than repeating the same arguments.\n"
            "7. Use JSON numbers for numeric arguments, not numeric strings.\n"
            "8. Include every required field and no extra fields.\n"
            "9. Return only the argument JSON object."
        )

        arguments = self._request_json(
            [
                {
                    "role": "system",
                    "content": (
                        "You generate precise arguments for tool calls. "
                        "Read the task carefully and preserve its exact "
                        "numbers, operands, units, and requested operation. "
                        "Treat the task as the source of truth. Use previous "
                        "observations to avoid repeating an incorrect action, "
                        "but never let an earlier incorrect argument override "
                        "the original task. Follow the supplied JSON Schema. "
                        "Return only a JSON object with valid arguments. "
                        "Do not include explanations or additional fields."
                    ),
                },
                {
                    "role": "user",
                    "content": argument_context,
                },
            ],
            argument_schema,
        )

        arguments = self._validate_arguments(
            arguments,
            argument_schema,
        )

        return AgentAction(
            tool_name=tool_name,
            arguments=arguments,
        )
