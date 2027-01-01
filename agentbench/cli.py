"""Unified, shortcut-first CLI for AgentBench Lite (v2)."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import cast
from urllib.error import URLError
from urllib.request import urlopen

from agentbench.agent import (
    SUPPORTED_STRATEGIES,
    AgentAction,
    AgentConfig,
    FinalAnswer,
    Strategy,
    run_agent,
)
from agentbench.analyze_experiments import (
    compare_paired_outcomes,
    load_summary_records,
    render_markdown_report,
    summarize_by_model,
)
from agentbench.benchmark_runner import run_benchmark
from agentbench.execution import (
    create_default_registry,
    wrap_registry_with_transient_failures,
)
from agentbench.fault_injection import FaultConfig
from agentbench.grader import grade_run
from agentbench.html_report import find_latest_v2_results, generate_html_report
from agentbench.real_model_runner import run_real_model_benchmark
from agentbench.tools import Tool

FOUR_POLICIES: tuple[Strategy, ...] = (
    "no_retry",
    "blind_retry",
    "llm_retry",
    "backoff_retry",
)


def _parse_policies(raw: str | None, fallback_strategy: str) -> tuple[Strategy, ...]:
    if raw is None:
        if fallback_strategy == "both":
            return ("baseline", "recovery")
        return (cast(Strategy, fallback_strategy),)
    if raw.strip().lower() == "all":
        return FOUR_POLICIES
    parsed = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not parsed or any(p not in SUPPORTED_STRATEGIES for p in parsed):
        raise ValueError(
            f"Invalid --policies value {raw!r}. Choose from {sorted(SUPPORTED_STRATEGIES)} or 'all'."
        )
    return cast(tuple[Strategy, ...], parsed)


def _load_dataset(name: str):
    if name == "v2":
        from benchmarks.v2_tasks import V2_TASKS

        return V2_TASKS
    if name == "track_b":
        from benchmarks.real_model_tasks import REAL_MODEL_TASKS

        return REAL_MODEL_TASKS
    from benchmarks.tasks import BENCHMARK_TASKS

    return BENCHMARK_TASKS


def _cmd_demo(_args: argparse.Namespace) -> int:
    """Run a 1-second zero-Ollama demo comparing baseline vs recovery."""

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
    for strategy in ("no_retry", "blind_retry", "llm_retry"):
        flaky = wrap_registry_with_transient_failures(base_registry, fail_count=1)
        result = run_agent(
            task="Get the temperature for Seattle.",
            model=DemoModel(),
            registry=flaky,
            config=AgentConfig(strategy=cast(Strategy, strategy), max_retries=1),
        )
        grade = grade_run(result, {"city": "Seattle", "temp_c": 14}, solvability="solvable")
        print(
            f"  {strategy:11s} | status={result.status:7s} "
            f"| passed={str(grade.passed):5s} | steps={result.steps} "
            f"| llm_calls={result.llm_calls} | retries={result.retries_used}"
        )
    return 0


def _cmd_det(args: argparse.Namespace) -> int:
    """Run deterministic benchmark (defaults to Track A v2)."""
    tasks = _load_dataset(args.dataset)
    report = run_benchmark(
        tasks,
        output_dir=args.output_dir,
        run_id=args.run_id,
    )
    print(f"Deterministic Run ID : {report['run_id']}")
    print(f"Dataset              : {args.dataset} ({report['task_count']} tasks)")
    for strategy, m in report["summary"]["strategies"].items():
        print(
            f"  {strategy:8s}: solvable={m['solvable_completed_tasks']}/{m['solvable_task_count']} "
            f"({m['solvable_completion_rate']:.1%}) | "
            f"impossible_abstained={m['impossible_abstained_tasks']}/{m['impossible_task_count']} | "
            f"rec_rate={m['recovery_success_rate']:.1%} | "
            f"wasted_retries={m['wasted_retries']} | steps={m['total_steps']}"
        )
    return 0


def _cmd_llm(args: argparse.Namespace) -> int:
    """Run live-model benchmark (Ollama or OpenAI-compatible) with faults & 4 policies."""
    tasks = _load_dataset(args.dataset)
    strategies = _parse_policies(args.policies, args.strategy)

    fault_config: FaultConfig | None = None
    rates_sum = (
        args.timeout_rate
        + args.rate_limit_rate
        + args.malformed_rate
        + args.partial_data_rate
        + args.silently_wrong_rate
    )
    if rates_sum > 0 or args.seed is not None:
        fault_config = FaultConfig(
            seed=42 if args.seed is None else args.seed,
            timeout_rate=args.timeout_rate,
            rate_limit_rate=args.rate_limit_rate,
            malformed_response_rate=args.malformed_rate,
            partial_data_rate=args.partial_data_rate,
            silently_wrong_data_rate=args.silently_wrong_rate,
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_slug = args.model.replace(":", "-").replace("/", "-")
    base_run_id = args.run_id or f"{args.dataset}-{model_slug}-{stamp}"

    for idx in range(1, args.trials + 1):
        run_id = base_run_id if args.trials == 1 else f"{base_run_id}-t{idx}"
        report = run_real_model_benchmark(
            tasks=tasks,
            model_name=args.model,
            output_dir=args.output_dir,
            strategies=strategies,
            timeout=args.timeout,
            limit=args.limit,
            run_id=run_id,
            transient_failures=args.transient,
            fault_config=fault_config,
            provider=args.provider,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            input_cost_per_1m=args.input_cost,
            output_cost_per_1m=args.output_cost,
            backoff_base_seconds=args.backoff_base,
            max_retries=args.max_retries,
            trial_index=idx,
        )
        print(f"\n=== Trial {idx}/{args.trials} ({report['run_id']}) ===")
        for strategy, m in report["summary"]["strategy_summaries"].items():
            print(
                f"  {strategy:13s}: solvable={m['solvable_completed_tasks']}/{m['solvable_task_count']} "
                f"| abstained={m['impossible_abstained_tasks']}/{m['impossible_task_count']} "
                f"| rec_rate={m['recovery_success_rate']:.1%} "
                f"| wasted={m['wasted_retries']} | steps={m['total_steps']}"
            )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Compare runs strictly within one schema version (defaults to v2)."""
    records = load_summary_records(args.results_dir, schema_version=args.schema)
    if not records and args.results_dir == "results/v2/real_model" and args.schema == "v2":
        records = load_summary_records("results/v2", schema_version="v2")
    if not records:
        print(f"No {args.schema} summaries found in {args.results_dir}.")
        return 1

    print(
        f"Schema: {args.schema}  (v1 and v2 are never mixed)\n"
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


def _cmd_pair(args: argparse.Namespace) -> int:
    """Run exact two-sided McNemar paired comparison between two policies."""
    path = Path(args.results_file)
    if not path.exists():
        print(f"Results file not found: {path}")
        return 1

    data = json.loads(path.read_text(encoding="utf-8"))
    outcomes_a: dict[str, bool] = {}
    outcomes_b: dict[str, bool] = {}
    for rec in data.get("results", []):
        strat = rec.get("strategy")
        tid = rec.get("task_id")
        if strat == args.policy_a:
            outcomes_a[tid] = bool(rec.get("task_success"))
        elif strat == args.policy_b:
            outcomes_b[tid] = bool(rec.get("task_success"))

    if not outcomes_a or not outcomes_b:
        print(f"Could not find both policies ({args.policy_a}, {args.policy_b}) in {path}.")
        return 1

    paired = compare_paired_outcomes(outcomes_a, outcomes_b)
    a_lo, a_hi = paired["ci_95_a"]
    b_lo, b_hi = paired["ci_95_b"]
    print(f"Paired McNemar Comparison ({path.name})")
    print(f"  Policy A ({args.policy_a}) 95% CI: [{a_lo:.1%}–{a_hi:.1%}]")
    print(f"  Policy B ({args.policy_b}) 95% CI: [{b_lo:.1%}–{b_hi:.1%}]")
    print(
        f"  Paired tasks={paired['paired_tasks']} | both_pass={paired['both_pass']} "
        f"| both_fail={paired['both_fail']} | only_{args.policy_a}={paired['only_a_pass']} "
        f"| only_{args.policy_b}={paired['only_b_pass']}"
    )
    print(f"  Exact two-sided McNemar p-value: {paired['mcnemar_p_value']:.4f}")
    return 0


def _cmd_html(args: argparse.Namespace) -> int:
    """Generate a standalone HTML report (defaults to latest v2 results)."""
    src = Path(args.results_file) if args.results_file else find_latest_v2_results()
    out = generate_html_report(src, args.output)
    print(f"Wrote HTML report to {out} (from {src})")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    """Inspect step-by-step traces (defaults to v2 results only)."""
    results_dir = Path(args.results_dir)
    if args.run_id:
        direct = results_dir / f"real_model_results_{args.run_id}.json"
        det = results_dir / f"benchmark_results_{args.run_id}.json"
        det_root = Path("results/v2") / f"benchmark_results_{args.run_id}.json"
        if direct.exists():
            path = direct
        elif det.exists():
            path = det
        elif det_root.exists():
            path = det_root
        else:
            print(f"Result file not found for run_id={args.run_id!r} under {results_dir}.")
            return 1
    else:
        files = sorted(
            list(results_dir.glob("real_model_results_*.json"))
            + list(results_dir.glob("benchmark_results_*.json")),
            key=lambda p: p.stat().st_mtime,
        )
        if not files and results_dir == Path("results/v2/real_model"):
            files = sorted(
                Path("results/v2").glob("benchmark_results_*.json"),
                key=lambda p: p.stat().st_mtime,
            )
        if not files:
            print(f"No v2 result files found in {results_dir}.")
            return 1
        path = files[-1]

    payload = json.loads(path.read_text(encoding="utf-8"))
    print(f"Inspecting: {payload.get('run_id')} (schema={payload.get('schema_version', 'v1')})")
    print("-" * 78)

    for rec in payload.get("results", []):
        if args.failures_only and rec["task_success"]:
            continue
        status_tag = "PASS" if rec["task_success"] else "FAIL"
        print(
            f"[{status_tag}] {rec['task_id']:14s} ({rec['strategy']:11s}) "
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
    """Check Python environment, all datasets, and local Ollama availability."""
    from benchmarks.real_model_tasks import REAL_MODEL_TASKS
    from benchmarks.tasks import BENCHMARK_TASKS
    from benchmarks.v2_tasks import V2_TASKS

    print(f"Python  : {sys.version.split()[0]}")
    print(f"Track A : {len(BENCHMARK_TASKS)} deterministic tasks")
    print(f"Track B : {len(REAL_MODEL_TASKS)} real-model tasks")
    print(f"v2      : {len(V2_TASKS)} validated tasks")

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

    p_det = sub.add_parser("det", help="Run deterministic benchmark (defaults to Track A v2).")
    p_det.add_argument("-d", "--dataset", choices=("track_a", "v2", "track_b"), default="track_a")
    p_det.add_argument("--output-dir", default="results/v2", help="Output directory.")
    p_det.add_argument("--run-id", default=None, help="Optional run ID.")
    p_det.set_defaults(func=_cmd_det)

    p_llm = sub.add_parser("llm", help="Run live-model benchmark with policies & faults.")
    p_llm.add_argument("-m", "--model", default="llama3.2:latest", help="Model name.")
    p_llm.add_argument("--provider", choices=("ollama", "openai_compat"), default="ollama")
    p_llm.add_argument("--base-url", default=None, help="Optional provider base URL.")
    p_llm.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding API key.")
    p_llm.add_argument("--input-cost", type=float, default=None, help="USD per 1M input tokens.")
    p_llm.add_argument("--output-cost", type=float, default=None, help="USD per 1M output tokens.")
    p_llm.add_argument("-s", "--strategy", choices=("baseline", "recovery", "both"), default="both")
    p_llm.add_argument(
        "-p", "--policies", default=None,
        help="Comma-separated policies (no_retry,blind_retry,llm_retry,backoff_retry) or 'all'.",
    )
    p_llm.add_argument("-d", "--dataset", choices=("v2", "track_b", "track_a"), default="v2")
    p_llm.add_argument("--output-dir", default="results/v2/real_model", help="Output directory.")
    p_llm.add_argument("-l", "--limit", type=int, default=None, help="Evaluate first N tasks.")
    p_llm.add_argument("-t", "--transient", action="store_true", help="Fail first call per tool once.")
    p_llm.add_argument("--seed", type=int, default=None, help="RNG seed for fault injection.")
    p_llm.add_argument("--timeout-rate", type=float, default=0.0)
    p_llm.add_argument("--rate-limit-rate", type=float, default=0.0)
    p_llm.add_argument("--malformed-rate", type=float, default=0.0)
    p_llm.add_argument("--partial-data-rate", type=float, default=0.0)
    p_llm.add_argument("--silently-wrong-rate", type=float, default=0.0)
    p_llm.add_argument("--backoff-base", type=float, default=0.0, help="Base backoff delay (s).")
    p_llm.add_argument("--max-retries", type=int, default=None, help="Override per-task max_retries.")
    p_llm.add_argument("-n", "--trials", type=int, default=1, help="Number of trials.")
    p_llm.add_argument("--timeout", type=float, default=120.0, help="Request timeout (s).")
    p_llm.add_argument("--run-id", default=None, help="Optional run ID.")
    p_llm.set_defaults(func=_cmd_llm)

    p_cmp = sub.add_parser("compare", help="Compare runs within one schema (defaults to v2).")
    p_cmp.add_argument("--results-dir", default="results/v2/real_model", help="Summaries directory.")
    p_cmp.add_argument("--schema", choices=("v2", "v1"), default="v2", help="Never mixes v1 & v2.")
    p_cmp.add_argument("--save", default=None, help="Optional Markdown output path.")
    p_cmp.set_defaults(func=_cmd_compare)

    p_pair = sub.add_parser("pair", help="Exact McNemar paired comparison between two policies.")
    p_pair.add_argument("results_file", help="Path to results JSON containing both policies.")
    p_pair.add_argument("policy_a", help="First policy name.")
    p_pair.add_argument("policy_b", help="Second policy name.")
    p_pair.set_defaults(func=_cmd_pair)

    p_html = sub.add_parser("html", help="Generate standalone HTML report (defaults to latest v2).")
    p_html.add_argument("results_file", nargs="?", default=None, help="Optional results JSON path.")
    p_html.add_argument("--output", default="experiments/report.html", help="Output HTML path.")
    p_html.set_defaults(func=_cmd_html)

    p_ins = sub.add_parser("inspect", help="Inspect step-by-step traces (defaults to v2).")
    p_ins.add_argument("run_id", nargs="?", default=None, help="Run ID (defaults to latest v2).")
    p_ins.add_argument("--results-dir", default="results/v2/real_model", help="Results directory.")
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
