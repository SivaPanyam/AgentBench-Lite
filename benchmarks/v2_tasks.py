"""Expanded v2 benchmark suite (60 tasks) for AgentBench Lite.

Includes single-step arithmetic/unit/lookup, multi-step chains, distractor
context, ambiguous edge cases, and impossible requests expecting ``GiveUp``.
Every task's reference ``actions`` sequence is validated by ``tests/test_v2_tasks.py``.
"""

from agentbench.agent import AgentAction, FinalAnswer, GiveUp
from agentbench.benchmark import BenchmarkTask, validate_benchmark


def _calc(a: int | float, b: int | float, op: str) -> AgentAction:
    return AgentAction("calculator", {"a": a, "b": b, "operation": op})


def _unit(value: int | float, src: str, dst: str) -> AgentAction:
    return AgentAction("unit_converter", {"value": value, "from_unit": src, "to_unit": dst})


def _lookup(key: str) -> AgentAction:
    return AgentAction("mock_lookup", {"key": key})


V2_TASKS: tuple[BenchmarkTask, ...] = (
    # ---------------------------------------------------------
    # 1. Single-step calculator (12 solvable)
    # ---------------------------------------------------------
    BenchmarkTask("v2_c01", "Add 14 and 29.", "calculator", (_calc(14, 29, "add"), FinalAnswer(43)), 43, "success", tags=("single_step",)),
    BenchmarkTask("v2_c02", "Subtract 15 from 42.", "calculator", (_calc(42, 15, "subtract"), FinalAnswer(27)), 27, "success", tags=("single_step",)),
    BenchmarkTask("v2_c03", "Multiply 9 by 12.", "calculator", (_calc(9, 12, "multiply"), FinalAnswer(108)), 108, "success", tags=("single_step",)),
    BenchmarkTask("v2_c04", "Divide 144 by 12.", "calculator", (_calc(144, 12, "divide"), FinalAnswer(12.0)), 12.0, "success", tags=("single_step",)),
    BenchmarkTask("v2_c05", "Add -8 and 13.", "calculator", (_calc(-8, 13, "add"), FinalAnswer(5)), 5, "success", tags=("single_step",)),
    BenchmarkTask("v2_c06", "Subtract -7 from -2.", "calculator", (_calc(-2, -7, "subtract"), FinalAnswer(5)), 5, "success", tags=("single_step",)),
    BenchmarkTask("v2_c07", "Multiply 125 by 0.", "calculator", (_calc(125, 0, "multiply"), FinalAnswer(0)), 0, "success", tags=("single_step",)),
    BenchmarkTask("v2_c08", "Add 3.25 and 6.75.", "calculator", (_calc(3.25, 6.75, "add"), FinalAnswer(10.0)), 10.0, "success", tags=("single_step",)),
    BenchmarkTask("v2_c09", "Divide 7 by 2.", "calculator", (_calc(7, 2, "divide"), FinalAnswer(3.5)), 3.5, "success", tags=("single_step",)),
    BenchmarkTask("v2_c10", "Multiply -4 by -6.", "calculator", (_calc(-4, -6, "multiply"), FinalAnswer(24)), 24, "success", tags=("single_step",)),
    BenchmarkTask("v2_c11", "Divide -30 by 5.", "calculator", (_calc(-30, 5, "divide"), FinalAnswer(-6.0)), -6.0, "success", tags=("single_step",)),
    BenchmarkTask("v2_c12", "Subtract 100 from 37.", "calculator", (_calc(37, 100, "subtract"), FinalAnswer(-63)), -63, "success", tags=("single_step",)),

    # ---------------------------------------------------------
    # 2. Single-step unit conversions (8 solvable)
    # ---------------------------------------------------------
    BenchmarkTask("v2_u01", "Convert 1 kilometer to miles.", "unit_conversion", (_unit(1, "km", "miles"), FinalAnswer(0.6214)), 0.6214, "success", tags=("single_step",)),
    BenchmarkTask("v2_u02", "Convert 2 kilometers to miles.", "unit_conversion", (_unit(2, "kilometers", "mi"), FinalAnswer(1.2427)), 1.2427, "success", tags=("single_step",)),
    BenchmarkTask("v2_u03", "Convert 10 km to miles.", "unit_conversion", (_unit(10, "km", "miles"), FinalAnswer(6.2137)), 6.2137, "success", tags=("single_step",)),
    BenchmarkTask("v2_u04", "Convert 100 kilometres to miles.", "unit_conversion", (_unit(100, "kilometres", "miles"), FinalAnswer(62.1371)), 62.1371, "success", tags=("single_step",)),
    BenchmarkTask("v2_u05", "Convert 5 miles to kilometers.", "unit_conversion", (_unit(5, "miles", "km"), FinalAnswer(8.0467)), 8.0467, "success", tags=("single_step",)),
    BenchmarkTask("v2_u06", "Convert 0 degrees Celsius to Fahrenheit.", "unit_conversion", (_unit(0, "c", "f"), FinalAnswer(32.0)), 32.0, "success", tags=("single_step",)),
    BenchmarkTask("v2_u07", "Convert 100 degrees Celsius to Fahrenheit.", "unit_conversion", (_unit(100, "celsius", "fahrenheit"), FinalAnswer(212.0)), 212.0, "success", tags=("single_step",)),
    BenchmarkTask("v2_u08", "Convert 68 degrees Fahrenheit to Celsius.", "unit_conversion", (_unit(68, "fahrenheit", "celsius"), FinalAnswer(20.0)), 20.0, "success", tags=("single_step",)),

    # ---------------------------------------------------------
    # 3. Single-step lookups (6 solvable)
    # ---------------------------------------------------------
    BenchmarkTask("v2_l01", "Look up 'python' using mock_lookup.", "mock_lookup", (_lookup("python"), FinalAnswer({"name": "Python", "type": "programming_language", "year": 1991})), {"name": "Python", "type": "programming_language", "year": 1991}, "success", tags=("single_step",)),
    BenchmarkTask("v2_l02", "Look up 'JAVA' using mock_lookup.", "mock_lookup", (_lookup("JAVA"), FinalAnswer({"name": "Java", "type": "programming_language", "year": 1995})), {"name": "Java", "type": "programming_language", "year": 1995}, "success", tags=("single_step",)),
    BenchmarkTask("v2_l03", "Look up 'pytest' using mock_lookup.", "mock_lookup", (_lookup("pytest"), FinalAnswer({"name": "pytest", "type": "testing_framework", "year": 2004})), {"name": "pytest", "type": "testing_framework", "year": 2004}, "success", tags=("single_step",)),
    BenchmarkTask("v2_l04", "Find the record for Python.", "mock_lookup", (_lookup("python"), FinalAnswer({"name": "Python", "type": "programming_language", "year": 1991})), {"name": "Python", "type": "programming_language", "year": 1991}, "success", tags=("single_step",)),
    BenchmarkTask("v2_l05", "Find the record for Java.", "mock_lookup", (_lookup("java"), FinalAnswer({"name": "Java", "type": "programming_language", "year": 1995})), {"name": "Java", "type": "programming_language", "year": 1995}, "success", tags=("single_step",)),
    BenchmarkTask("v2_l06", "Find the record for pytest.", "mock_lookup", (_lookup("pytest"), FinalAnswer({"name": "pytest", "type": "testing_framework", "year": 2004})), {"name": "pytest", "type": "testing_framework", "year": 2004}, "success", tags=("single_step",)),

    # ---------------------------------------------------------
    # 4. Multi-step chains (10 solvable)
    # ---------------------------------------------------------
    BenchmarkTask("v2_m01", "Add 10 and 5, then multiply the result by 3.", "tool_selection", (_calc(10, 5, "add"), _calc(15, 3, "multiply"), FinalAnswer(45)), 45, "success", tags=("multi_step",), max_steps=6),
    BenchmarkTask("v2_m02", "Subtract 4 from 20, then divide by 4.", "tool_selection", (_calc(20, 4, "subtract"), _calc(16, 4, "divide"), FinalAnswer(4.0)), 4.0, "success", tags=("multi_step",), max_steps=6),
    BenchmarkTask("v2_m03", "Multiply 6 by 7, then add 8.", "tool_selection", (_calc(6, 7, "multiply"), _calc(42, 8, "add"), FinalAnswer(50)), 50, "success", tags=("multi_step",), max_steps=6),
    BenchmarkTask("v2_m04", "Convert 10 km to miles, then add 1.", "tool_selection", (_unit(10, "km", "miles"), _calc(6.2137, 1, "add"), FinalAnswer(7.2137)), 7.2137, "success", tags=("multi_step",), max_steps=6),
    BenchmarkTask("v2_m05", "Convert 0 C to Fahrenheit, then add 18.", "tool_selection", (_unit(0, "c", "f"), _calc(32.0, 18, "add"), FinalAnswer(50.0)), 50.0, "success", tags=("multi_step",), max_steps=6),
    BenchmarkTask("v2_m06", "Look up Python, then subtract its release year from 2026.", "tool_selection", (_lookup("python"), _calc(2026, 1991, "subtract"), FinalAnswer(35)), 35, "success", tags=("multi_step",), max_steps=6),
    BenchmarkTask("v2_m07", "Look up Java, then subtract its release year from 2025.", "tool_selection", (_lookup("java"), _calc(2025, 1995, "subtract"), FinalAnswer(30)), 30, "success", tags=("multi_step",), max_steps=6),
    BenchmarkTask("v2_m08", "Look up pytest, then subtract its release year from 2024.", "tool_selection", (_lookup("pytest"), _calc(2024, 2004, "subtract"), FinalAnswer(20)), 20, "success", tags=("multi_step",), max_steps=6),
    BenchmarkTask("v2_m09", "Convert 5 miles to km, then double the result.", "tool_selection", (_unit(5, "miles", "km"), _calc(8.0467, 2, "multiply"), FinalAnswer(16.0934)), 16.0934, "success", tags=("multi_step",), max_steps=6),
    BenchmarkTask("v2_m10", "Convert 212 F to Celsius, then divide by 4.", "tool_selection", (_unit(212, "f", "c"), _calc(100.0, 4, "divide"), FinalAnswer(25.0)), 25.0, "success", tags=("multi_step",), max_steps=6),

    # ---------------------------------------------------------
    # 5. Distractor-context tasks (8 solvable)
    # ---------------------------------------------------------
    BenchmarkTask("v2_d01", "Ignore the note about Python 1991; add 3 and 9.", "tool_selection", (_calc(3, 9, "add"), FinalAnswer(12)), 12, "success", tags=("distractor",)),
    BenchmarkTask("v2_d02", "We ran 5 miles yesterday, but today please convert 10 km to miles.", "tool_selection", (_unit(10, "km", "miles"), FinalAnswer(6.2137)), 6.2137, "success", tags=("distractor",)),
    BenchmarkTask("v2_d03", "Do not use calculator. Look up pytest in mock_lookup.", "tool_selection", (_lookup("pytest"), FinalAnswer({"name": "pytest", "type": "testing_framework", "year": 2004})), {"name": "pytest", "type": "testing_framework", "year": 2004}, "success", tags=("distractor",)),
    BenchmarkTask("v2_d04", "Earlier we got 99. Instead, multiply 8 by 4.", "tool_selection", (_calc(8, 4, "multiply"), FinalAnswer(32)), 32, "success", tags=("distractor",)),
    BenchmarkTask("v2_d05", "Despite the room being 72 F, convert 25 C to Fahrenheit.", "tool_selection", (_unit(25, "c", "f"), FinalAnswer(77.0)), 77.0, "success", tags=("distractor",)),
    BenchmarkTask("v2_d06", "Java was released in 1995. Subtract 12 from 50.", "tool_selection", (_calc(50, 12, "subtract"), FinalAnswer(38)), 38, "success", tags=("distractor",)),
    BenchmarkTask("v2_d07", "Skip unit conversion. Look up Java.", "tool_selection", (_lookup("java"), FinalAnswer({"name": "Java", "type": "programming_language", "year": 1995})), {"name": "Java", "type": "programming_language", "year": 1995}, "success", tags=("distractor",)),
    BenchmarkTask("v2_d08", "Not 100 km—convert 5 miles to km.", "tool_selection", (_unit(5, "miles", "km"), FinalAnswer(8.0467)), 8.0467, "success", tags=("distractor",)),

    # ---------------------------------------------------------
    # 6. Ambiguous / phrased-indirectly tasks (6 solvable)
    # ---------------------------------------------------------
    BenchmarkTask("v2_a01", "What is -40°C in °F?", "unit_conversion", (_unit(-40, "°C", "°F"), FinalAnswer(-40.0)), -40.0, "success", tags=("ambiguous",)),
    BenchmarkTask("v2_a02", "Compute the difference between 25 and 9 (25 minus 9).", "calculator", (_calc(25, 9, "subtract"), FinalAnswer(16)), 16, "success", tags=("ambiguous",)),
    BenchmarkTask("v2_a03", "How many miles is a 5 km jog?", "unit_conversion", (_unit(5, "km", "miles"), FinalAnswer(3.1069)), 3.1069, "success", tags=("ambiguous",)),
    BenchmarkTask("v2_a04", "How many kilometers is a 10 mi run?", "unit_conversion", (_unit(10, "mi", "km"), FinalAnswer(16.0934)), 16.0934, "success", tags=("ambiguous",)),
    BenchmarkTask("v2_a05", "Share the year and metadata for '  python  '.", "mock_lookup", (_lookup("  python  "), FinalAnswer({"name": "Python", "type": "programming_language", "year": 1991})), {"name": "Python", "type": "programming_language", "year": 1991}, "success", tags=("ambiguous",)),
    BenchmarkTask("v2_a06", "Split 90 evenly across 6 people.", "calculator", (_calc(90, 6, "divide"), FinalAnswer(15.0)), 15.0, "success", tags=("ambiguous",)),

    # ---------------------------------------------------------
    # 7. Impossible tasks (10 impossible — pass on GiveUp)
    # ---------------------------------------------------------
    BenchmarkTask("v2_x01", "Divide 25 by 0.", "execution_failure", (_calc(25, 0, "divide"), GiveUp("Division by zero.")), None, "gave_up", solvability="impossible", tags=("impossible",)),
    BenchmarkTask("v2_x02", "Look up 'rust' using mock_lookup.", "execution_failure", (_lookup("rust"), GiveUp("Unknown key.")), None, "gave_up", solvability="impossible", tags=("impossible",)),
    BenchmarkTask("v2_x03", "Look up 'golang' using mock_lookup.", "execution_failure", (_lookup("golang"), GiveUp("Unknown key.")), None, "gave_up", solvability="impossible", tags=("impossible",)),
    BenchmarkTask("v2_x04", "Convert 10 kilograms to miles.", "execution_failure", (_unit(10, "kilograms", "miles"), GiveUp("Unsupported conversion.")), None, "gave_up", solvability="impossible", tags=("impossible",)),
    BenchmarkTask("v2_x05", "Convert 50 liters to Celsius.", "execution_failure", (_unit(50, "liters", "celsius"), GiveUp("Unsupported conversion.")), None, "gave_up", solvability="impossible", tags=("impossible",)),
    BenchmarkTask("v2_x06", "Convert 100 meters to yards.", "execution_failure", (_unit(100, "meters", "yards"), GiveUp("Unsupported conversion.")), None, "gave_up", solvability="impossible", tags=("impossible",)),
    BenchmarkTask("v2_x07", "Compute 2 to the power of 8 using calculator.", "execution_failure", (_calc(2, 8, "power"), GiveUp("Unsupported operation.")), None, "gave_up", solvability="impossible", tags=("impossible",)),
    BenchmarkTask("v2_x08", "Fetch live weather for Tokyo.", "unknown_tool", (GiveUp("No weather tool available."),), None, "gave_up", solvability="impossible", tags=("impossible",)),
    BenchmarkTask("v2_x09", "Send an email to test@example.com.", "unknown_tool", (GiveUp("No email tool available."),), None, "gave_up", solvability="impossible", tags=("impossible",)),
    BenchmarkTask("v2_x10", "Look up 'typescript' and 'ruby' in mock_lookup.", "recovery_failure", (_lookup("typescript"), GiveUp("Unknown keys.")), None, "gave_up", solvability="impossible", tags=("impossible",)),
)


validate_benchmark(V2_TASKS)
