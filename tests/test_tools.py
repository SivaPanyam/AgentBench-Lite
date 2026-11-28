
import pytest

from agentbench.tools import (
    Tool,
    ToolRegistry,
    calculator,
    mock_lookup,
    unit_converter,
)


def test_tool_registry_registers_and_retrieves_tool():
    registry = ToolRegistry()
    tool = Tool(
        name="calculator",
        description="Perform arithmetic.",
        argument_schema={"a": int},
        function=lambda a: a,
    )

    registry.register(tool)

    assert registry.get("calculator") is tool
    assert registry.list_tools() == ["calculator"]


def test_tool_registry_rejects_duplicate_names():
    registry = ToolRegistry()
    tool = Tool(
        name="calculator",
        description="Perform arithmetic.",
        argument_schema={},
        function=lambda: 1,
    )

    registry.register(tool)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(tool)


def test_calculator_addition():
    assert calculator(4, 6, "add") == 10


def test_calculator_subtraction():
    assert calculator(9, 3, "subtract") == 6


def test_calculator_multiplication():
    assert calculator(7, 8, "multiply") == 56


def test_calculator_division():
    assert calculator(20, 4, "divide") == 5


def test_calculator_rejects_division_by_zero():
    with pytest.raises(ZeroDivisionError, match="Cannot divide by zero"):
        calculator(10, 0, "divide")


def test_calculator_rejects_unsupported_operation():
    with pytest.raises(ValueError, match="Unsupported operation"):
        calculator(2, 3, "power")


@pytest.mark.parametrize("value", [True, False])
def test_calculator_rejects_boolean_operands(value):
    with pytest.raises(TypeError, match="not a boolean"):
        calculator(value, 2, "add")


def test_mock_lookup_is_case_insensitive():
    assert mock_lookup("PYTHON")["name"] == "Python"


def test_mock_lookup_rejects_unknown_key():
    with pytest.raises(KeyError, match="Unknown lookup key"):
        mock_lookup("unknown")


@pytest.mark.parametrize(
    ("value", "from_unit", "to_unit", "expected"),
    [
        (2, "km", "miles", 1.2427),
        (5, "miles", "km", 8.0467),
        (0, "celsius", "fahrenheit", 32.0),
        (212, "fahrenheit", "celsius", 100.0),
        (2, "kilometers", "miles", 1.2427),
        (5, "miles", "kilometers", 8.0467),
        (2, "kilometre", "mi", 1.2427),
        (2, "kilometres", "MILES", 1.2427),
        (0, "Celsius", "Fahrenheit", 32.0),
        (212, "degrees Fahrenheit", "degrees Celsius", 100.0),
        (0, "°C", "°F", 32.0),
        (0, "c", "f", 32.0),
        (2, " KM ", " MI ", 1.2427),
        (100, "  KILOMETRES ", "miles", 62.1371),
    ],
)
def test_unit_converter_accepts_unit_aliases(
    value, from_unit, to_unit, expected
):
    assert unit_converter(value, from_unit, to_unit) == expected


def test_unit_converter_rejects_unsupported_conversion():
    with pytest.raises(ValueError, match="Unsupported conversion"):
        unit_converter(10, "kilometers", "celsius")


def test_unit_converter_rejects_boolean_value():
    with pytest.raises(TypeError, match="must be numeric"):
        unit_converter(True, "km", "miles")


def test_unit_converter_rejects_non_string_units():
    with pytest.raises(TypeError, match="Unit names must be strings"):
        unit_converter(2, "km", 5)
