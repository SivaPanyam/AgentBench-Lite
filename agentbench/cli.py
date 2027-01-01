"""Unified, shortcut-first CLI for AgentBench Lite."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from urllib.error import URLError
from urllib.request import urlopen

from agentbench.analyze_experiments import (
    load_summary_records,
    render_markdown_report,
    summarize_by_model,
)
from agentbench.benchmark_runner import run_benchmark
from agentbench.real_model_runner import run_real_model_benchmark


def _cmd_demo(_args: argparse.Namespace) -> int:
    """Run a 1-second zero-Ollama demo comparing baseline vs recovery."""
    from agentbench.agent import AgentAction, AgentConfig, FinalAnswer, run_agent
    from agentbench.execution import (
        create_default_registry,
        wrap_registry_with_transient_failures,
    )
    from agentbench.grader import grade_run
    from agentbench.tools import Tool

    class DemoModel:
        def next_action(
            self, task, available_tools, observations, error_feedback, retries_remaining
        ):
            for obs in reversed(observations):
                if isinstance(obs, dict) and obs.get("outcome") == "tool_success":
                    return FinalAnswer(value=obs["result"])
            return AgentAction("weather_lookup", {"city": "Seattle"})

    base_registry = create_default_registry()
    base_registry.register(
        Tool(
            name="weather_lookup",
            description="Return mock temperature in Celsius for a city.",
            argument_schema={"city": str},
            function=lambda city: {"city": city, "temp_c": 14},
        )
    )

    print("AgentBench Lite — Quickstart Demo (Transient Failure Injection)")
    print("-" * 62)
    for strategy in ("baseline", "recovery"):
        flaky = wrap_registry_with_transient_failures(base_registry, fail_count=1)
        result = run_agent(
            task="Get the temperature for Seattle.",
            model=DemoModel(),
            registry=flaky,
            config=AgentConfig(strategy=strategy, max_retries=1),
        )
        grade = grade_run(result, {"city": "Seattle", "temp_c": 14}, solvability="solvable")
        print(
            f"  {strategy:8s} | status={result.status:7s} "
            f"| passed={str(grade.passed):5s} "
            f"| steps={result.steps} | retries={result.retries_used}"
        )
    return 0


def _cmd_det(args: argparse.Namespace) -> int:
    """Run Track A deterministic benchmark."""
    from benchmarks.tasks import BENCHMARK_TASKS

    report = run_benchmark(
        BENCHMARK_TASKS,
        output_dir=args.output_dir,
        run_id=args.run_id,
    )
    print(f"Track A Run ID : {report['run_id']}")
    print(f"Tasks          : {report['task_count']}")
    for strategy, m in report["summary"]["strategies"].items():
        print(
            f"  {strategy:8s}: {m['completed_tasks']}/{m['task_count']} "
            f"({m['completion_rate']:.1%}) | steps={m['total_steps']} "
            f"| retries={m['total_retries']} | mismatches={m['status_mismatch_count']}"
        )
    diff = report["summary"]["comparison"]["completion_rate_difference_percentage_points"]
    print(f"Recovery Uplift: {diff:+.2f} pp")
    return 0


def _cmd_llm(args: argparse.Namespace) -> int:
    """Run Track B real-model benchmark via Ollama."""
    if args.dataset == "track_b":
        from benchmarks.real_model_tasks import REAL_MODEL_TASKS as tasks
    else:
        from benchmarks.tasks import BENCHMARK_TASKS as tasks

    strategies = (
        ("baseline", "recovery") if args.strategy == "both" else (args.strategy,)
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_slug = args.model.replace(":", "-").replace("/", "-")
    base_run_id = args.run_id or f"{args.dataset}-{model_slug}-{stamp}"

    for idx in range(1, args.trials + 1):
        run_id = base_run_id if args.trials == 1 else f"{base_run_id}-t{idx}"
        report = run_real_model_benchmark(
            tasks=tasks,
            model_name=args.model,
            strategies=strategies,
            timeout=args.timeout,
            limit=args.limit,
            run_id=run_id,
            transient_failures=args.transient,
        )
        print(f"\n=== Trial {idx}/{args.trials} ({report['run_id']}) ===")
        for strategy, m in report["summary"]["strategy_summaries"].items():
            print(
                f"  {strategy:8s}: {m['completed_tasks']}/{m['task_count']} "
                f"({m['completion_rate']:.1%}) | matches={m['expected_status_matches']}/{m['task_count']} "
                f"| steps={m['total_steps']} | retries={m['total_retries']} "
                f"| rec_rate={m.get('recovery_success_rate', 0.0):.1%}"
            )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Display a cross-model comparison table and optionally save FINDINGS.md."""
    records = load_summary_records(args.results_dir)
    if not records:
        print(f"No real-model summaries found in {args.results_dir}.")
        return 1

    print(
        f"{'Run ID':34s} | {'Model':15s} | {'N':>2s} | {'Base':>6s} | {'Rec':>6s} | {'Uplift':>8s} | {'RecRate':>7s}"
    )
    print("-" * 92)
    for r in records:
        print(
            f"{r['run_id'][:34]:34s} | {r['model'][:15]:15s} | {r['task_count']:2d} "
            f"| {r['baseline_completion_rate']:6.1%} "
            f"| {r['recovery_completion_rate']:6.1%} "
            f"| {r['uplift_pp']:+7.2f} "
            f"| {r['recovery_success_rate']:7.1%}"
        )

    aggregates = summarize_by_model(records)
    if aggregates:
        print("\nAggregated by Model & Suite Size:")
        for agg in aggregates:
            print(
                f"  {agg['model']:16s} (N={agg['task_count']:2d}, trials={agg['trials']}): "
                f"base={agg['baseline_mean']:.1%} ± {agg['baseline_stdev']:.1%} | "
                f"rec={agg['recovery_mean']:.1%} ± {agg['recovery_stdev']:.1%} | "
                f"mean_uplift={agg['uplift_pp_mean']:+.2f} pp"
            )

    if args.save:
        report = render_markdown_report(records)
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        print(f"\nSaved Markdown report to {out}")

    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    """Inspect per-task execution traces for a real-model run."""
    results_dir = Path(args.results_dir)
    if args.run_id:
        path = results_dir / f"real_model_results_{args.run_id}.json"
    else:
        files = sorted(
            results_dir.glob("real_model_results_*.json"),
            key=lambda p: p.stat().st_mtime,
        )
        if not files:
            print(f"No result files found in {results_dir}.")
            return 1
        path = files[-1]

    if not path.exists():
        print(f"Result file not found: {path}")
        return 1

    payload = json.loads(path.read_text(encoding="utf-8"))
    print(f"Inspecting: {payload.get('run_id')} ({payload.get('model')})")
    print("-" * 78)

    for rec in payload.get("results", []):
        if args.failures_only and rec["task_success"]:
            continue
        status_tag = "PASS" if rec["task_success"] else "FAIL"
        print(
            f"[{status_tag}] {rec['task_id']:14s} ({rec['strategy']:8s}) "
            f"status={rec['actual_status']} steps={rec['steps']} retries={rec['retries_used']}"
        )
        for h in rec.get("history", []):
            err = f" err={h['error']['code']}:{h['error']['message']}" if h.get("error") else ""
            retry = " [RETRY]" if h.get("corrective_retry") else ""
            print(
                f"    step {h['step']}: {h['tool_name']}({h['arguments']}) -> {h['outcome']}{retry}{err}"
            )
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Check Python environment, datasets, and local Ollama availability."""
    print(f"Python  : {sys.version.split()[0]}")
    from benchmarks.tasks import BENCHMARK_TASKS
    from benchmarks.real_model_tasks import REAL_MODEL_TASKS

    print(f"Track A : {len(BENCHMARK_TASKS)} deterministic tasks")
    print(f"Track B : {len(REAL_MODEL_TASKS)} real-model tasks")

    url = f"{args.base_url.rstrip('/')}/api/tags"
    try:
        with urlopen(url, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "?") for m in data.get("models", [])]
        print(f"Ollama  : reachable at {args.base_url} ({len(models)} models)")
        for name in models:
            print(f"  - {name}")
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        print(f"Ollama  : not reachable at {args.base_url} ({exc})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the unified agentbench CLI parser."""
    parser = argparse.ArgumentParser(
        prog="agentbench",
        description="AgentBench Lite — Evaluate LLM tool-calling reliability & recovery.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run 1-second quickstart demo (no Ollama needed).")
    p_demo.set_defaults(func=_cmd_demo)

    p_det = sub.add_parser("det", help="Run Track A deterministic benchmark.")
    p_det.add_argument("--output-dir", default="results", help="Output directory.")
    p_det.add_argument("--run-id", default=None, help="Optional run ID.")
    p_det.set_defaults(func=_cmd_det)

    p_llm = sub.add_parser("llm", help="Run Track B real-model benchmark via Ollama.")
    p_llm.add_argument("-m", "--model", default="llama3.2:latest", help="Ollama model.")
    p_llm.add_argument("-s", "--strategy", choices=("baseline", "recovery", "both"), default="both")
    p_llm.add_argument("-d", "--dataset", choices=("track_b", "track_a"), default="track_b")
    p_llm.add_argument("-l", "--limit", type=int, default=None, help="Evaluate first N tasks.")
    p_llm.add_argument("-t", "--transient", action="store_true", help="Inject transient tool failures.")
    p_llm.add_argument("-n", "--trials", type=int, default=1, help="Number of trials.")
    p_llm.add_argument("--timeout", type=float, default=120.0, help="Request timeout (s).")
    p_llm.add_argument("--run-id", default=None, help="Optional run ID.")
    p_llm.set_defaults(func=_cmd_llm)

    p_cmp = sub.add_parser("compare", help="Compare all real-model runs in a table.")
    p_cmp.add_argument("--results-dir", default="results/real_model", help="Summaries directory.")
    p_cmp.add_argument("--save", default=None, help="Optional Markdown output path.")
    p_cmp.set_defaults(func=_cmd_compare)

    p_ins = sub.add_parser("inspect", help="Inspect step-by-step traces for a run.")
    p_ins.add_argument("run_id", nargs="?", default=None, help="Run ID (defaults to latest).")
    p_ins.add_argument("--results-dir", default="results/real_model", help="Results directory.")
    p_ins.add_argument("--failures-only", action="store_true", help="Show only failed runs.")
    p_ins.set_defaults(func=_cmd_inspect)

    p_doc = sub.add_parser("doctor", help="Check environment, datasets, and Ollama models.")
    p_doc.add_argument("--base-url", default="http://localhost:11434", help="Ollama base URL.")
    p_doc.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the unified agentbench CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
