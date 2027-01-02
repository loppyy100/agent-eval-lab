# Agent Eval Lab

Reproducible evaluation of agent trajectories: task success, invalid actions,
loops, redundant steps, and token efficiency — with uncertainty intervals and
paired comparisons, and no composite vanity score.

Zero runtime dependencies. Python 3.10+.

## Why this exists

While building a guidance method for the WSDM Cup 2027 Agentic Search
competition, I shipped three versions and smoke-tested each on the same tasks:

- **v1.2** gave the fixed agent sparse, capped guidance. It solved the
  ALFWorld smoke task, scored 0.333 on the WebShop smoke task, and failed the
  HotpotQA smoke task.
- **v1.3 and v1.4** gave stronger, more explicit guidance. Both did worse:
  more invalid actions, more steps, and far more guidance tokens. On the
  WebShop smoke task, guidance grew from 24 tokens (v1.2) to 275 tokens
  (v1.4) while prompt tokens grew from 45,676 to 138,123 — and v1.4 never
  completed a purchase.

"Stronger guidance made a small model worse" is only a useful finding if the
numbers behind it are defined, reproducible, and honest about sample size.
This tool is that measurement layer, generalised beyond one competition.

## Quickstart

```bash
git clone <this-repo>
cd agent-eval-lab
PYTHONPATH=src python3 -m agent_eval_lab evaluate examples/wsdm_smoke_versions.jsonl
PYTHONPATH=src python3 -m agent_eval_lab compare examples/wsdm_smoke_versions.jsonl \
    --baseline whisperer-v1.2 --candidate whisperer-v1.4
```

Or install it: `pip install -e .` and use the `agent-eval-lab` command.

Output for the bundled example:

| Group | Episodes | Success (judged n) | Wilson 95% CI | Mean score (scored n) | Invalid rate | Loop episodes | Redundant steps | Mean prompt tokens (n) | Mean guidance tokens (n) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| whisperer-v1.2 | 3 | 0.333 (3) | [0.061, 0.792] | 0.444 (3) | 0.100 | 0.000 | 0.061 | 25,638 (2) | 38.667 (3) |
| whisperer-v1.3 | 2 | 0.000 (2) | [0.000, 0.658] | 0.000 (1) | 0.200 | 0.000 | 0.150 | — (0) | 38.000 (1) |
| whisperer-v1.4 | 2 | 0.000 (2) | [0.000, 0.658] | 0.000 (1) | 0.240 | 0.000 | 0.225 | 138,123 (1) | 154.500 (2) |

Read the intervals before the point estimates: with one smoke task per
domain, these numbers can catch a regression, not rank methods. The tool
prints the intervals precisely so nobody has to take that on faith.

Paired comparison, v1.4 vs v1.2 on the two shared smoke tasks: +4.5 steps on
average, invalid rate up 0.134, guidance tokens up 142.5 on average, and
+92,447 prompt tokens on the one task where both versions logged them.

## Input format

One JSON object per line (JSONL). Required: `episode_id`, `task_id`,
`method`, `domain`, and a non-empty `steps` list. Everything else is optional
and may be `null` when unknown — missing values are reported as unknown,
never silently treated as zero.

```json
{"episode_id": "run1-task7", "task_id": "task7", "method": "my-agent-v2",
 "domain": "webshop", "success": false, "score": 0.333,
 "metadata": {"context_limit_tokens": 16384},
 "steps": [
   {"action": "search[query]", "valid": true, "prompt_tokens": 1200,
    "completion_tokens": 40, "guidance_tokens": 0},
   {"action": "click[features]", "valid": false, "prompt_tokens": 2400,
    "completion_tokens": 35, "guidance_tokens": 12, "error": "invalid_action"}
 ]}
```

The loader validates types and ranges and reports the exact line number of
any malformed episode. Duplicate `episode_id` values are rejected.

## What it measures

Per episode: success, score, invalid-action rate, repeat-action rate, loop
detection (consecutive runs and period-2–4 cycles), redundant steps, prompt /
completion / guidance tokens, guidance share of prompt, and context pressure.

Per group (method, domain, or both): success rate with a Wilson 95% interval,
mean score with a deterministic bootstrap interval, pooled invalid rate, loop
episode rate, token means with their sample counts, and total tokens per
success.

Paired comparison between two methods on shared `task_id` values: score
wins/losses/ties, paired deltas for steps, invalid rate, tokens, and
redundant steps, plus an exact McNemar test over discordant success pairs.

- `generalisation_gap`: seen-task success rate minus unseen-task success rate, from explicit seen/unseen metadata only; unknown is never guessed.
- `budget_exhausted`: failure label for episodes that ran out of call/step budget before answering.

Full definitions and limitations: [docs/METRICS.md](docs/METRICS.md).

## Example data provenance

`examples/wsdm_smoke_versions.jsonl` is a **synthetic step-level
reconstruction**, not raw benchmark logs. Episode-level totals (steps, valid /
invalid counts, scores, prompt and guidance token totals) are anchored to the
recorded smoke-test results for the three versions; individual actions are
generic placeholders and per-step token splits are illustrative. Fields that
were not recorded are `null`. No benchmark task text, answers, or private
evaluation data are included.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

22 tests, standard library only.

## Roadmap

Built in small daily slices, each with tests and a definition of done:
[docs/ROADMAP.md](docs/ROADMAP.md).  Failure taxonomy is in; next is repeated-run support.

## Contributing

Run the tests with `PYTHONPATH=src python3 -m unittest discover -s tests -v` before opening a pull request. New metrics or failure labels need tests covering their definitions, and this README should be updated in the same change.

## Status

v0.1.0 — first slice. The schema and metric definitions are the stable part;
report formats may still change.
