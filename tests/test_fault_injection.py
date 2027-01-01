"""Tests for seeded fault injection (Phase 3)."""

import pytest

from agentbench.execution import create_default_registry, execute_tool
from agentbench.fault_injection import FaultConfig, wrap_registry_with_faults


def test_same_seed_produces_identical_fault_schedule():
    config = FaultConfig(
        seed=123,
        timeout_rate=0.2,
        rate_limit_rate=0.2,
        malformed_response_rate=0.2,
        partial_data_rate=0.2,
        silently_wrong_data_rate=0.2,
    )
    reg_a, log_a = wrap_registry_with_faults(create_default_registry(), config)
    reg_b, log_b = wrap_registry_with_faults(create_default_registry(), config)

    for _ in range(20):
        execute_tool(reg_a, "mock_lookup", {"key": "python"})
        execute_tool(reg_b, "mock_lookup", {"key": "python"})

    assert log_a == log_b
    assert len(log_a) == 20


@pytest.mark.parametrize(
    ("rate_field", "expected_fragment"),
    [
        ("timeout_rate", "timed out"),
        ("rate_limit_rate", "rate limit"),
        ("malformed_response_rate", "malformed"),
    ],
)
def test_transient_faults_have_error_class_transient_and_no_retry_hint(
    rate_field, expected_fragment
):
    config = FaultConfig(**{rate_field: 1.0})
    reg, log = wrap_registry_with_faults(create_default_registry(), config)

    result = execute_tool(reg, "calculator", {"a": 2, "b": 3, "operation": "add"})

    assert result.success is False
    assert result.error is not None
    assert result.error["error_class"] == "transient"
    assert expected_fragment in result.error["message"].lower()
    assert "retry" not in result.error["message"].lower()
    assert len(log) == 1


def test_partial_data_and_silently_wrong_data_return_success():
    partial_reg, _ = wrap_registry_with_faults(
        create_default_registry(), FaultConfig(partial_data_rate=1.0)
    )
    partial_res = execute_tool(partial_reg, "mock_lookup", {"key": "python"})
    assert partial_res.success is True
    assert len(partial_res.result) == 2

    wrong_reg, _ = wrap_registry_with_faults(
        create_default_registry(), FaultConfig(silently_wrong_data_rate=1.0)
    )
    wrong_res = execute_tool(wrong_reg, "calculator", {"a": 2, "b": 3, "operation": "add"})
    assert wrong_res.success is True
    assert wrong_res.result == 6  # corrupted silently from 5 -> 6


def test_fault_config_rejects_invalid_rates():
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        FaultConfig(timeout_rate=1.5)
    with pytest.raises(ValueError, match="cannot exceed 1.0"):
        FaultConfig(timeout_rate=0.6, rate_limit_rate=0.6)
    with pytest.raises(ValueError, match="integer"):
        FaultConfig(seed=True)  # type: ignore[arg-type]
