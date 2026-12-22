# Roadmap: small, real, daily slices

One slice per day, each ending with tests passing and a commit the author has
read and can explain. No placeholder commits, no generated filler. If a slice
takes longer, it takes longer; the graph is a side effect, not the goal.

| Day | Slice | Done when |
|---:|---|---|
| 1 | Trajectory schema, JSONL loader, episode metrics, grouped summary, paired comparison, CLI, example data | 12 tests pass; example report reproduced from the README commands |
| 2 | State-action loop detection using observation hashes | A-B-A-B with different observations is not a loop; revisiting the same state-action pair is flagged; tests cover both |
| 3 | Failure taxonomy: invalid action, loop, context pressure, no-progress, wrong final answer | Every unsuccessful example episode gets at least one label; labels are defined in `docs/METRICS.md` |
| 4 | Repeated-run support: group seeds per task instead of rejecting duplicates | Seed variance reported per method; paired comparison uses per-task means with the run count shown |
| 5 | Cost model: price per million prompt/completion tokens from a config file | Cost per success in JSON and Markdown; missing prices stay unknown, never zero |
| 6 | Latency metrics: per-step and per-episode wall time | Median and p95 latency by method; missing latency handled like missing tokens |
| 7 | HTML report with inline SVG charts, no external assets | One self-contained file; opens offline; numbers match the JSON output |
| 8 | Adapter for a second trajectory format (generic OpenAI-style message logs) | Adapter tests use a synthetic fixture; core schema unchanged |
| 9 | Guidance ablation report: same tasks with guidance on/off | Paired deltas for score, steps, invalid rate, and guidance tokens in one table |
| 10 | Confidence intervals for paired score delta (deterministic bootstrap) | Interval omitted below a stated minimum pair count; seed recorded in output |
| 11 | Regression gate: fail CI when success drops or invalid rate rises beyond thresholds | Exit codes documented; gate config in one file; tests for pass and fail |
| 12 | Property-based tests for the loader and metrics using only the standard library | Random valid episodes never crash metrics; invalid inputs always raise with a line number |
| 13 | Benchmark harness example: run a toy deterministic agent end to end | Fresh clone can reproduce the example report with two commands |
| 14 | Write-up: what stronger guidance did to a small model, with the paired numbers | Claims tied to tables in the repo; limitations section reviewed and kept honest |

## After day 14

- LoRA fine-tune evaluation: base vs fine-tuned on the same held-out tasks,
  reported with this tool's paired comparison.
- Public dataset release of anonymised trajectories with a data card.
- Adapters for established harnesses, contributed upstream where welcome.
