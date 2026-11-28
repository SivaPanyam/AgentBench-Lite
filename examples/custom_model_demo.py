"""30-second quickstart: plug in a custom tool and a custom model (no Ollama needed)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentbench.agent import AgentAction, AgentConfig, run_agent
from agentbench.execution import create_default_registry, wrap_registry_with_transient_failures
from agentbench.tools import Tool


class SimpleRuleModel:
    """Minimal ModelInterface example; replace next_action() with any LLM API."""

    def next_action(
        self,
        task,
        available_tools,
        observations,
        error_feedback,
        retries_remaining,
    ):
        if "temperature" in task.lower():
            return AgentAction("weather_lookup", {"city": "Seattle"})
        return AgentAction("calculator", {"a": 6, "b": 7, "operation": "multiply"})


def main() -> None:
    registry = create_default_registry()
    registry.register(
        Tool(
            name="weather_lookup",
            description="Return mock temperature in Celsius for a city.",
            argument_schema={"city": str},
            function=lambda city: {"city": city, "temp_c": 14},
        )
    )

    # Simulate a transient failure on the first call to any tool.
    flaky_registry = wrap_registry_with_transient_failures(registry, fail_count=1)
    model = SimpleRuleModel()

    for strategy in ("baseline", "recovery"):
        result = run_agent(
            task="Get the temperature for Seattle.",
            expected_result={"city": "Seattle", "temp_c": 14},
            model=model,
            registry=flaky_registry if strategy == "baseline" else wrap_registry_with_transient_failures(registry, fail_count=1),
            config=AgentConfig(strategy=strategy, max_retries=1),
        )
        print(
            f"strategy={strategy:8s} | status={result.status:7s} "
            f"| success={result.task_success} | steps={result.steps} "
            f"| retries={result.retries_used}"
        )


if __name__ == "__main__":
    main()
