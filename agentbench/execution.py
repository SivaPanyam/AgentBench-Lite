
from dataclasses import dataclass
from typing import Any

from agentbench.tools import (
    Tool,
    ToolRegistry,
    calculator,
    mock_lookup,
    unit_converter,
)
from agentbench.validation import validate_arguments


class TransientToolError(RuntimeError):
    """Raised by tools or fault injectors for transient, retryable failures."""


@dataclass(frozen=True)
class ToolResult:
    """Represent a consistent tool execution result."""

    success: bool
    tool_name: str
    result: Any = None
    error: dict[str, str] | None = None


def create_default_registry() -> ToolRegistry:
    """Create a registry containing all built-in tools."""

    registry = ToolRegistry()

    registry.register(
        Tool(
            name="calculator",
            description="Perform basic arithmetic operations.",
            argument_schema={
                "a": (int, float),
                "b": (int, float),
                "operation": str,
            },
            function=calculator,
        )
    )

    registry.register(
        Tool(
            name="unit_converter",
            description="Convert supported distance and temperature units.",
            argument_schema={
                "value": (int, float),
                "from_unit": str,
                "to_unit": str,
            },
            function=unit_converter,
        )
    )

    registry.register(
        Tool(
            name="mock_lookup",
            description="Look up an entry in the local mock dataset.",
            argument_schema={"key": str},
            function=mock_lookup,
        )
    )

    return registry


def wrap_registry_with_transient_failures(
    registry: ToolRegistry,
    fail_count: int = 1,
    error_message: str = "Service temporarily unavailable (simulated timeout).",
) -> ToolRegistry:
    """Return a new registry whose tools fail transiently for the first N calls."""
    if isinstance(fail_count, bool) or not isinstance(fail_count, int) or fail_count < 1:
        raise ValueError("fail_count must be a positive integer.")

    wrapped = ToolRegistry()

    for name in registry.list_tools():
        tool = registry.get(name)
        if tool is None:
            continue

        state = {"calls": 0}
        original_fn = tool.function

        def flaky_fn(
            *args: Any,
            _fn=original_fn,
            _state=state,
            **kwargs: Any,
        ) -> Any:
            _state["calls"] += 1
            if _state["calls"] <= fail_count:
                raise TransientToolError(error_message)
            return _fn(*args, **kwargs)

        wrapped.register(
            Tool(
                name=tool.name,
                description=tool.description,
                argument_schema=dict(tool.argument_schema),
                function=flaky_fn,
            )
        )

    return wrapped


def execute_tool(
    registry: ToolRegistry,
    tool_name: str,
    arguments: object,
) -> ToolResult:
    """Validate and execute a registered tool safely."""

    if not isinstance(tool_name, str):
        return ToolResult(
            success=False,
            tool_name=str(tool_name),
            error={
                "code": "unknown_tool",
                "message": f"Unknown tool: {tool_name}",
                "error_class": "permanent",
            },
        )

    tool = registry.get(tool_name)

    if tool is None:
        return ToolResult(
            success=False,
            tool_name=tool_name,
            error={
                "code": "unknown_tool",
                "message": f"Unknown tool: {tool_name}",
                "error_class": "permanent",
            },
        )

    errors = validate_arguments(tool.argument_schema, arguments)

    if errors or not isinstance(arguments, dict):
        return ToolResult(
            success=False,
            tool_name=tool_name,
            error={
                "code": "validation_error",
                "message": "; ".join(error.message for error in errors),
                "error_class": "permanent",
            },
        )

    try:
        result = tool.function(**arguments)
        return ToolResult(
            success=True,
            tool_name=tool_name,
            result=result,
        )
    except TransientToolError as error:
        return ToolResult(
            success=False,
            tool_name=tool_name,
            error={
                "code": "execution_error",
                "message": str(error),
                "error_class": "transient",
            },
        )
    except (TypeError, ValueError, ZeroDivisionError, KeyError) as error:
        return ToolResult(
            success=False,
            tool_name=tool_name,
            error={
                "code": "execution_error",
                "message": str(error),
                "error_class": "permanent",
            },
        )
    except Exception:
        return ToolResult(
            success=False,
            tool_name=tool_name,
            error={
                "code": "execution_error",
                "message": "An unexpected error occurred during tool execution.",
                "error_class": "permanent",
            },
        )
