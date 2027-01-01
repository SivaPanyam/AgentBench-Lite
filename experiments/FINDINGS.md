# AgentBench Lite — Experimental Findings Report

Completion intervals report the **Wilson 95% confidence interval**.

## Per-Run Comparison

| Run ID | Model | Tasks | Baseline (95% CI) | Recovery (95% CI) | Uplift (pp) | Steps (B/R) | Retries | Recovery Success |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase5-alias-fix-20261022` | `llama3.2:latest` | 31 | 54.8% [38%–71%] | 58.1% [41%–74%] | +3.23 | 44/50 | 5 | 0.0% |
| `phase5-explicit-tasks-20261022` | `llama3.2:latest` | 2 | 100.0% [34%–100%] | 100.0% [34%–100%] | +0.00 | 2/2 | 0 | 0.0% |
| `phase5-full-explicit-tasks-20261022` | `llama3.2:latest` | 31 | 41.9% [26%–59%] | 45.2% [29%–62%] | +3.23 | 44/54 | 9 | 0.0% |
| `phase5-llama32-repeat-20261022` | `llama3.2:latest` | 31 | 12.9% [5%–29%] | 12.9% [5%–29%] | +0.00 | 95/102 | 7 | 0.0% |
| `phase5-prompt-fix-20261022` | `llama3.2:latest` | 2 | 0.0% [0%–66%] | 0.0% [0%–66%] | +0.00 | 10/10 | 0 | 0.0% |
| `track-b-llama32-20261128` | `llama3.2:latest` | 20 | 65.0% [43%–82%] | 70.0% [48%–85%] | +5.00 | 20/28 | 7 | 14.3% |
| `track-b-qwen25-3b-20261128` | `qwen2.5:3b` | 20 | 65.0% [43%–82%] | 75.0% [53%–89%] | +10.00 | 20/27 | 7 | 28.6% |
| `transient-llama32-20261128` | `llama3.2:latest` | 6 | 0.0% [0%–39%] | 100.0% [61%–100%] | +100.00 | 6/12 | 6 | 100.0% |
| `transient-qwen25-3b-20261128` | `qwen2.5:3b` | 6 | 0.0% [0%–39%] | 100.0% [61%–100%] | +100.00 | 6/12 | 6 | 100.0% |

## Aggregated Model Summary

| Model | Task Suite Size | Trials | Baseline Mean ± SD | Recovery Mean ± SD | Mean Uplift (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llama3.2:latest` | 2 | 2 | 50.0% ± 70.7% | 50.0% ± 70.7% | +0.00 |
| `llama3.2:latest` | 6 | 1 | 0.0% ± 0.0% | 100.0% ± 0.0% | +100.00 |
| `llama3.2:latest` | 20 | 1 | 65.0% ± 0.0% | 70.0% ± 0.0% | +5.00 |
| `llama3.2:latest` | 31 | 3 | 36.6% ± 21.5% | 38.7% ± 23.3% | +2.15 |
| `qwen2.5:3b` | 6 | 1 | 0.0% ± 0.0% | 100.0% ± 0.0% | +100.00 |
| `qwen2.5:3b` | 20 | 1 | 65.0% ± 0.0% | 75.0% ± 0.0% | +10.00 |
