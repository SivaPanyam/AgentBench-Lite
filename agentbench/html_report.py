"""Self-contained HTML report generator with SVG charts and failure traces."""

import argparse
import html
import json
from pathlib import Path
from typing import Any

from agentbench.analyze_experiments import wilson_ci_95


def _svg_bar_chart(rows: list[tuple[str, float, float, float, str]]) -> str:
    """Render an inline SVG horizontal bar chart with Wilson 95% CI whiskers.

    Each row is ``(label, rate, ci_low, ci_high, color_hex)``.
    """
    bar_h = 26
    gap = 14
    label_w = 240
    chart_w = 420
    right_pad = 120
    width = label_w + chart_w + right_pad
    height = 24 + len(rows) * (bar_h + gap) + 20

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'style="max-width:{width}px;font-family:system-ui,sans-serif" role="img" '
        'aria-label="Completion rate chart with 95 percent Wilson confidence intervals">',
    ]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = label_w + tick * chart_w
        parts.append(
            f'<line x1="{x:.1f}" y1="12" x2="{x:.1f}" y2="{height - 24}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - 6}" text-anchor="middle" '
            f'font-size="11" fill="#64748b">{int(tick * 100)}%</text>'
        )

    for idx, (label, rate, lo, hi, color) in enumerate(rows):
        y = 20 + idx * (bar_h + gap)
        bw = max(0.0, min(1.0, rate)) * chart_w
        lx = label_w + max(0.0, min(1.0, lo)) * chart_w
        hx = label_w + max(0.0, min(1.0, hi)) * chart_w
        cy = y + bar_h / 2
        safe_label = html.escape(label)
        parts.append(
            f'<text x="{label_w - 10}" y="{cy + 4:.1f}" text-anchor="end" '
            f'font-size="12" fill="#1e293b">{safe_label}</text>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{y}" width="{bw:.1f}" height="{bar_h}" '
            f'rx="4" fill="{color}" opacity="0.9"/>'
        )
        parts.append(
            f'<line x1="{lx:.1f}" y1="{cy:.1f}" x2="{hx:.1f}" y2="{cy:.1f}" '
            'stroke="#0f172a" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{label_w + chart_w + 10}" y="{cy + 4:.1f}" '
            f'font-size="12" fill="#334155">{rate:.1%} [{lo:.0%}–{hi:.0%}]</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def generate_html_report(results_file: str | Path, output_file: str | Path) -> Path:
    """Build a standalone HTML report from any v2 or v1 benchmark results JSON."""
    src = Path(results_file)
    data: dict[str, Any] = json.loads(src.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = data.get("results", [])
    schema_version = html.escape(str(data.get("schema_version", "v1")))
    run_id = html.escape(str(data.get("run_id", src.stem)))
    provenance = data.get("provenance") or {}
    git_commit = html.escape(str(provenance.get("git_commit") or "n/a"))[:12]

    by_strategy: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_strategy.setdefault(str(rec.get("strategy", "unknown")), []).append(rec)

    chart_rows: list[tuple[str, float, float, float, str]] = []
    colors = ["#64748b", "#2563eb", "#059669", "#d97706"]
    for idx, (strat, items) in enumerate(sorted(by_strategy.items())):
        total = len(items)
        passed = sum(bool(r.get("task_success")) for r in items)
        rate = passed / total if total else 0.0
        lo, hi = wilson_ci_95(passed, total)
        chart_rows.append((f"{strat} (all, n={total})", rate, lo, hi, colors[idx % len(colors)]))

        solvable = [r for r in items if r.get("solvability", "solvable") == "solvable"]
        if solvable and len(solvable) != total:
            s_ok = sum(bool(r.get("task_success")) for r in solvable)
            s_lo, s_hi = wilson_ci_95(s_ok, len(solvable))
            chart_rows.append(
                (f"{strat} (solvable, n={len(solvable)})", s_ok / len(solvable), s_lo, s_hi, "#0ea5e9")
            )

    trace_blocks: list[str] = []
    for rec in records:
        if rec.get("task_success"):
            continue
        tid = html.escape(str(rec.get("task_id", "?")))
        strat = html.escape(str(rec.get("strategy", "?")))
        status = html.escape(str(rec.get("actual_status", "?")))
        desc = html.escape(str(rec.get("description", "")))
        steps_html = []
        for h in rec.get("history", []):
            tool = html.escape(str(h.get("tool_name")))
            args = html.escape(json.dumps(h.get("arguments"), default=str))
            outcome_str = html.escape(str(h.get("outcome")))
            err = ""
            if h.get("error"):
                err = f" — <code>{html.escape(str(h['error'].get('code')))}: {html.escape(str(h['error'].get('message')))}</code>"
            steps_html.append(f"<li>Step {h.get('step')}: <b>{tool}</b>({args}) → {outcome_str}{err}</li>")
        trace_blocks.append(
            f"<details><summary><strong>{tid}</strong> [{strat}] — status: <code>{status}</code> — {desc}</summary>"
            f"<ul>{''.join(steps_html)}</ul></details>"
        )

    failures_section = (
        "\n".join(trace_blocks)
        if trace_blocks
        else "<p>No failing records in this run.</p>"
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AgentBench Lite Report — {run_id}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#0f172a;background:#f8fafc;line-height:1.5}}
h1,h2{{margin-top:1.5rem}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:1.25rem;margin:1rem 0}}
.meta{{color:#475569;font-size:.9rem}}
details{{border-bottom:1px solid #e2e8f0;padding:.6rem 0}}
summary{{cursor:pointer}}
code{{background:#f1f5f9;padding:.1rem .35rem;border-radius:4px;font-size:.85rem}}
</style>
</head>
<body>
<h1>AgentBench Lite Report</h1>
<p class="meta">Run ID: <code>{run_id}</code> · Schema: <code>{schema_version}</code> · Git: <code>{git_commit}</code> · Records: {len(records)}</p>
<div class="card">
<h2>Completion Rate (Wilson 95% CI)</h2>
{_svg_bar_chart(chart_rows)}
</div>
<div class="card">
<h2>Failure Traces ({len(trace_blocks)})</h2>
{failures_section}
</div>
</body>
</html>
"""
    out = Path(output_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out


def find_latest_v2_results(results_root: str | Path = "results/v2") -> Path:
    """Locate the most recent v2 results JSON file without touching v1."""
    root = Path(results_root)
    candidates = sorted(
        list(root.glob("real_model/real_model_results_*.json"))
        + list(root.glob("benchmark_results_*.json")),
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(f"No v2 results JSON files found under {root}.")
    return candidates[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate standalone HTML report from v2 results JSON.")
    parser.add_argument(
        "results_file",
        nargs="?",
        default=None,
        help="Path to results JSON (defaults to latest file under results/v2/).",
    )
    parser.add_argument("--output", default="experiments/report.html", help="Output HTML path.")
    args = parser.parse_args()
    src = Path(args.results_file) if args.results_file else find_latest_v2_results()
    out = generate_html_report(src, args.output)
    print(f"Wrote HTML report to {out}")


if __name__ == "__main__":
    main()
