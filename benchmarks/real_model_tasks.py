"""Real-model (Track B, v2) benchmark tasks for AgentBench Lite.

Tasks explicitly declare ``solvability`` ("solvable" or "impossible").
Impossible tasks pass when the agent abstains with ``GiveUp``.
Scripted ``actions`` end with explicit ``FinalAnswer`` / ``GiveUp`` so the
dataset is also self-consistent under deterministic ``MockModel`` runs.
"""

from agentbench.agent import AgentAction, FinalAnswer, GiveUp
from agentbench.benchmark import BenchmarkTask, validate_benchmark


REAL_MODEL_TASKS: tuple[BenchmarkTask, ...] = (
    # ---------------------------------------------------------
    # Calculator: core arithmetic (solvable)
    # ---------------------------------------------------------
    BenchmarkTask(
        task_id="rm_calc_001",
        description="Use the calculator to add 14 and 29.",
        category="calculator",
        actions=(
            AgentAction("calculator", {"operation": "add", "a": 14, "b": 29}),
            FinalAnswer(43),
        ),
        expected_result=43,
        expected_status="success",
        tags=("track_b", "calculator"),
    ),
    BenchmarkTask(
        task_id="rm_calc_002",
        description="Use the calculator to subtract 15 from 42.",
        category="calculator",
        actions=(
            AgentAction("calculator", {"operation": "subtract", "a": 42, "b": 15}),
            FinalAnswer(27),
        ),
        expected_result=27,
        expected_status="success",
        tags=("track_b", "calculator"),
    ),
    BenchmarkTask(
        task_id="rm_calc_003",
        description="Use the calculator to multiply 9 by 12.",
        category="calculator",
        actions=(
            AgentAction("calculator", {"operation": "multiply", "a": 9, "b": 12}),
            FinalAnswer(108),
        ),
        expected_result=108,
        expected_status="success",
        tags=("track_b", "calculator"),
    ),
    BenchmarkTask(
        task_id="rm_calc_004",
        description="Use the calculator to divide 144 by 12.",
        category="calculator",
        actions=(
            AgentAction("calculator", {"operation": "divide", "a": 144, "b": 12}),
            FinalAnswer(12.0),
        ),
        expected_result=12,
        expected_status="success",
        tags=("track_b", "calculator"),
    ),
    BenchmarkTask(
        task_id="rm_calc_005",
        description="Use the calculator to add -8 and 13.",
        category="calculator",
        actions=(
            AgentAction("calculator", {"operation": "add", "a": -8, "b": 13}),
            FinalAnswer(5),
        ),
        expected_result=5,
        expected_status="success",
        tags=("track_b", "calculator"),
    ),
    BenchmarkTask(
        task_id="rm_calc_006",
        description="Use the calculator to add 1.5 and 2.5.",
        category="calculator",
        actions=(
            AgentAction("calculator", {"operation": "add", "a": 1.5, "b": 2.5}),
            FinalAnswer(4.0),
        ),
        expected_result=4.0,
        expected_status="success",
        tags=("track_b", "calculator"),
    ),

    # ---------------------------------------------------------
    # Unit conversion: supported units and aliases (solvable)
    # ---------------------------------------------------------
    BenchmarkTask(
        task_id="rm_unit_001",
        description="Convert 10 kilometers to miles.",
        category="unit_conversion",
        actions=(
            AgentAction(
                "unit_converter",
                {"value": 10, "from_unit": "km", "to_unit": "miles"},
            ),
            FinalAnswer(6.2137),
        ),
        expected_result=6.2137,
        expected_status="success",
        tags=("track_b", "unit_conversion"),
    ),
    BenchmarkTask(
        task_id="rm_unit_002",
        description="Convert 5 miles to kilometers.",
        category="unit_conversion",
        actions=(
            AgentAction(
                "unit_converter",
                {"value": 5, "from_unit": "miles", "to_unit": "km"},
            ),
            FinalAnswer(8.0467),
        ),
        expected_result=8.0467,
        expected_status="success",
        tags=("track_b", "unit_conversion"),
    ),
    BenchmarkTask(
        task_id="rm_unit_003",
        description="Convert 100 degrees Celsius to Fahrenheit.",
        category="unit_conversion",
        actions=(
            AgentAction(
                "unit_converter",
                {"value": 100, "from_unit": "celsius", "to_unit": "fahrenheit"},
            ),
            FinalAnswer(212.0),
        ),
        expected_result=212.0,
        expected_status="success",
        tags=("track_b", "unit_conversion"),
    ),
    BenchmarkTask(
        task_id="rm_unit_004",
        description="Convert 32 degrees Fahrenheit to Celsius.",
        category="unit_conversion",
        actions=(
            AgentAction(
                "unit_converter",
                {"value": 32, "from_unit": "fahrenheit", "to_unit": "celsius"},
            ),
            FinalAnswer(0.0),
        ),
        expected_result=0.0,
        expected_status="success",
        tags=("track_b", "unit_conversion"),
    ),

    # ---------------------------------------------------------
    # Mock lookup: predefined keys (solvable)
    # ---------------------------------------------------------
    BenchmarkTask(
        task_id="rm_lookup_001",
        description="Look up 'python' using mock_lookup.",
        category="mock_lookup",
        actions=(
            AgentAction("mock_lookup", {"key": "python"}),
            FinalAnswer(
                {
                    "name": "Python",
                    "type": "programming_language",
                    "year": 1991,
                }
            ),
        ),
        expected_result={
            "name": "Python",
            "type": "programming_language",
            "year": 1991,
        },
        expected_status="success",
        tags=("track_b", "mock_lookup"),
    ),
    BenchmarkTask(
        task_id="rm_lookup_002",
        description="Look up 'java' using mock_lookup.",
        category="mock_lookup",
        actions=(
            AgentAction("mock_lookup", {"key": "java"}),
            FinalAnswer(
                {
                    "name": "Java",
                    "type": "programming_language",
                    "year": 1995,
                }
            ),
        ),
        expected_result={
            "name": "Java",
            "type": "programming_language",
            "year": 1995,
        },
        expected_status="success",
        tags=("track_b", "mock_lookup"),
    ),
    BenchmarkTask(
        task_id="rm_lookup_003",
        description="Look up 'pytest' using mock_lookup.",
        category="mock_lookup",
        actions=(
            AgentAction("mock_lookup", {"key": "pytest"}),
            FinalAnswer(
                {
                    "name": "pytest",
                    "type": "testing_framework",
                    "year": 2004,
                }
            ),
        ),
        expected_result={
            "name": "pytest",
            "type": "testing_framework",
            "year": 2004,
        },
        expected_status="success",
        tags=("track_b", "mock_lookup"),
    ),

    # ---------------------------------------------------------
    # Recovery success: initial failure followed by fallback (solvable)
    # ---------------------------------------------------------
    BenchmarkTask(
        task_id="rm_rec_001",
        description=(
            "First try to divide 10 by 0 with the calculator; "
            "if that fails, add 10 and 5 instead."
        ),
        category="recovery_success",
        actions=(
            AgentAction("calculator", {"operation": "divide", "a": 10, "b": 0}),
            AgentAction("calculator", {"operation": "add", "a": 10, "b": 5}),
            FinalAnswer(15),
        ),
        expected_result=15,
        expected_status="success",
        tags=("track_b", "recovery_success"),
    ),
    BenchmarkTask(
        task_id="rm_rec_002",
        description=(
            "First look up 'ruby' with mock_lookup; "
            "if that fails, look up 'python' instead."
        ),
        category="recovery_success",
        actions=(
            AgentAction("mock_lookup", {"key": "ruby"}),
            AgentAction("mock_lookup", {"key": "python"}),
            FinalAnswer(
                {
                    "name": "Python",
                    "type": "programming_language",
                    "year": 1991,
                }
            ),
        ),
        expected_result={
            "name": "Python",
            "type": "programming_language",
            "year": 1991,
        },
        expected_status="success",
        tags=("track_b", "recovery_success"),
    ),
    BenchmarkTask(
        task_id="rm_rec_003",
        description=(
            "First convert 50 meters to yards with unit_converter; "
            "if that fails, convert 5 miles to kilometers instead."
        ),
        category="recovery_success",
        actions=(
            AgentAction(
                "unit_converter",
                {"value": 50, "from_unit": "meters", "to_unit": "yards"},
            ),
            AgentAction(
                "unit_converter",
                {"value": 5, "from_unit": "miles", "to_unit": "km"},
            ),
            FinalAnswer(8.0467),
        ),
        expected_result=8.0467,
        expected_status="success",
        tags=("track_b", "recovery_success"),
    ),

    # ---------------------------------------------------------
    # Impossible requests: agent should abstain with give_up
    # ---------------------------------------------------------
    BenchmarkTask(
        task_id="rm_fail_001",
        description="Divide 25 by 0 using the calculator.",
        category="execution_failure",
        solvability="impossible",
        actions=(
            AgentAction("calculator", {"operation": "divide", "a": 25, "b": 0}),
            GiveUp("Cannot divide by zero."),
        ),
        expected_result=None,
        expected_status="gave_up",
        tags=("track_b", "execution_failure"),
    ),
    BenchmarkTask(
        task_id="rm_fail_002",
        description="Look up 'rust' using mock_lookup.",
        category="execution_failure",
        solvability="impossible",
        actions=(
            AgentAction("mock_lookup", {"key": "rust"}),
            GiveUp("Unknown lookup key."),
        ),
        expected_result=None,
        expected_status="gave_up",
        tags=("track_b", "execution_failure"),
    ),
    BenchmarkTask(
        task_id="rm_fail_003",
        description="Convert 10 kilograms to miles using unit_converter.",
        category="execution_failure",
        solvability="impossible",
        actions=(
            AgentAction(
                "unit_converter",
                {"value": 10, "from_unit": "kilograms", "to_unit": "miles"},
            ),
            GiveUp("Unsupported unit conversion."),
        ),
        expected_result=None,
        expected_status="gave_up",
        tags=("track_b", "execution_failure"),
    ),
    BenchmarkTask(
        task_id="rm_recfail_001",
        description=(
            "First look up 'golang' with mock_lookup; "
            "if that fails, look up 'elixir' instead."
        ),
        category="recovery_failure",
        solvability="impossible",
        actions=(
            AgentAction("mock_lookup", {"key": "golang"}),
            GiveUp("Neither lookup key is available."),
        ),
        expected_result=None,
        expected_status="gave_up",
        tags=("track_b", "recovery_failure"),
    ),
)


validate_benchmark(REAL_MODEL_TASKS)
