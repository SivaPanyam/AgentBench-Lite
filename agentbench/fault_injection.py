"""Deterministic seeded fault injection for AgentBench Lite (Phase 3)."""

from dataclasses import dataclass, replace
import hashlib
import random
from typing import Any

from agentbench.execution import TransientToolError
from agentbench.tools import Tool, ToolRegistry


def derive_fault_seed(base_seed: int, trial: int, task_id: str) -> int:
    """Derive a stable per-(base_seed, trial, task_id) integer RNG seed.

    Uses SHA-256 instead of Python's randomized ``hash()`` so results are
    reproducible across processes while giving identical fault sequences across
    policies for the same ``(base_seed, trial, task_id)`` and distinct sequences
    across tasks and trials.
    """
    payload = f"{base_seed}:{trial}:{task_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)

FAULT_TYPES = (
    "timeout",
    "rate_limit",
    "malformed_response",
    "partial_data",
    "silently_wrong_data",
)


def _validate_rate(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in [0.0, 1.0].")
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be between 0.0 and 1.0 inclusive.")


@dataclass(frozen=True)
class FaultConfig:
    """Configure seeded probabilities for each realistic fault mode."""

    seed: int = 42
    timeout_rate: float = 0.0
    rate_limit_rate: float = 0.0
    malformed_response_rate: float = 0.0
    partial_data_rate: float = 0.0
    silently_wrong_data_rate: float = 0.0
    target_tools: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer.")

        rates = {
            "timeout_rate": self.timeout_rate,
            "rate_limit_rate": self.rate_limit_rate,
            "malformed_response_rate": self.malformed_response_rate,
            "partial_data_rate": self.partial_data_rate,
            "silently_wrong_data_rate": self.silently_wrong_data_rate,
        }
        for name, rate in rates.items():
            _validate_rate(name, rate)

        if sum(rates.values()) > 1.0 + 1e-12:
            raise ValueError("Sum of fault rates cannot exceed 1.0.")


def _corrupt_partial(value: Any) -> Any:
    """Drop one field from dict responses or truncate strings."""
    if isinstance(value, dict) and len(value) > 1:
        keys = sorted(value.keys())
        return {k: value[k] for k in keys[:-1]}
    if isinstance(value, str) and len(value) > 2:
        return value[: len(value) // 2]
    return value


def _corrupt_silent_wrong(value: Any) -> Any:
    """Alter a successful return value without raising an error."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return round(value + 1.0, 4)
    if isinstance(value, dict):
        corrupted = dict(value)
        if "year" in corrupted and isinstance(corrupted["year"], int):
            corrupted["year"] = corrupted["year"] + 1
        elif corrupted:
            first_key = sorted(corrupted.keys())[0]
            corrupted[first_key] = f"{corrupted[first_key]}_corrupted"
        return corrupted
    if isinstance(value, str):
        return f"{value}_corrupted"
    return value


def with_derived_seed(config: FaultConfig, trial: int, task_id: str) -> FaultConfig:
    """Return a copy of ``config`` with its seed derived from (base_seed, trial, task_id)."""
    return replace(config, seed=derive_fault_seed(config.seed, trial, task_id))


def wrap_registry_with_faults(
    registry: ToolRegistry,
    config: FaultConfig,
) -> tuple[ToolRegistry, list[dict[str, Any]]]:
    """Wrap a ToolRegistry with seeded, auditable fault injection.

    Returns ``(wrapped_registry, fault_log)``. The fault log records every
    injected fault for post-hoc analysis without exposing it to the model.
    Error messages intentionally contain no instructions to retry.
    """
    rng = random.Random(config.seed)
    fault_log: list[dict[str, Any]] = []
    call_counter = {"n": 0}
    wrapped = ToolRegistry()

    def choose_fault() -> str | None:
        roll = rng.random()
        cursor = 0.0
        schedule = (
            ("timeout", config.timeout_rate),
            ("rate_limit", config.rate_limit_rate),
            ("malformed_response", config.malformed_response_rate),
            ("partial_data", config.partial_data_rate),
            ("silently_wrong_data", config.silently_wrong_data_rate),
        )
        for fault_name, rate in schedule:
            cursor += rate
            if roll < cursor:
                return fault_name
        return None

    for name in registry.list_tools():
        tool = registry.get(name)
        if tool is None:
            continue

        should_inject = (
            config.target_tools is None or name in config.target_tools
        )
        original_fn = tool.function

        if not should_inject:
            wrapped.register(tool)
            continue

        def faulty_fn(
            *args: Any,
            _fn=original_fn,
            _tool_name=name,
            **kwargs: Any,
        ) -> Any:
            call_counter["n"] += 1
            call_index = call_counter["n"]
            fault = choose_fault()

            if fault is not None:
                fault_log.append(
                    {
                        "call_index": call_index,
                        "tool_name": _tool_name,
                        "fault_type": fault,
                    }
                )

            if fault == "timeout":
                raise TransientToolError("Upstream service timed out.")
            if fault == "rate_limit":
                raise TransientToolError("Upstream rate limit exceeded (HTTP 429).")
            if fault == "malformed_response":
                raise TransientToolError("Malformed upstream response payload.")

            result = _fn(*args, **kwargs)

            if fault == "partial_data":
                return _corrupt_partial(result)
            if fault == "silently_wrong_data":
                return _corrupt_silent_wrong(result)

            return result

        wrapped.register(
            Tool(
                name=tool.name,
                description=tool.description,
                argument_schema=dict(tool.argument_schema),
                function=faulty_fn,
            )
        )

    return wrapped, fault_log
