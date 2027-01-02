# Metric definitions

Agent Eval Lab deliberately avoids a single composite "agent score". A method
can raise task success by spending far more tokens, or cut tokens by giving up
early. Reporting the components separately makes those trade-offs visible.

## Episode metrics

- **Success / score** are copied from the environment or grader. The tool does
  not invent them. Either may be `null` when unknown.
- **Invalid rate** is invalid steps divided by steps whose validity is known.
  Unknown validity is reported separately and never treated as valid.
- **Repeat action rate** is `1 - unique_actions / steps`.
- **Loop** means either the same action at least three times consecutively, or
  a period-2 to period-4 action cycle repeated at least three times. A single
  A-B-A-B backtrack is therefore not called a loop. When a step reports an
  `observation`, loop detection uses the (observation hash, action) pair, so
  repeating an action in a new state is progress, not a loop, while revisiting
  the same state and taking the same action again is flagged in
  `state_action_repeats`. Steps without an observation fall back to the
  action alone.
- **Loop steps** counts steps after the first occurrence/cycle in a detected
  loop.
- **Redundant steps** is the union of invalid steps, immediate repeats, and
  loop steps. It is a diagnostic, not proof that every such step was useless:
  retrying after a transient error can be rational.
- **Prompt / completion / guidance tokens** are summed only when every step
  reports that field. A missing value makes the episode total unknown rather
  than zero.
- **Guidance share of prompt** is guidance tokens divided by prompt tokens.
  Guidance is assumed to be part of the prompt, so it is not added again to
  total tokens.
- **Context pressure** is the largest reported prompt divided by
  `metadata.context_limit_tokens`, when both are available.

## Failure taxonomy

`failure_labels(episode)` labels only episodes judged unsuccessful
(`success is False`); successful and unjudged episodes get no labels.
Labels stack, so one failed episode can carry several:

- **invalid_action**: at least one invalid step.
- **loop**: the episode has a loop (see above).
- **context_pressure**: context pressure is at least 0.90 of a known
  context limit.
- **no_progress**: at least half of the steps are redundant.
- **budget_exhausted**: the episode used its whole step/call budget
  (`metadata.step_budget`, `max_steps`, or `call_budget`) without
  succeeding, so it never committed in time. With no budget in the
  metadata this label is never guessed.
- **wrong_final_answer**: none of the above applies; the trajectory
  looks clean, yet the episode still failed.

`failure_taxonomy(episodes)` counts episodes per label. All six
labels are always present, even at zero, and because labels stack the
counts can sum to more than the number of failed episodes. Labels
describe observable symptoms, not proven causes.

## Aggregate metrics

- Success rate uses only episodes with known success.
- The **Wilson 95% interval** is shown because normal approximations behave
  badly for the tiny samples common in agent smoke tests.
- Mean score uses only scored episodes, and reports how many were scored. Its
  bootstrap interval is deterministic (fixed seed, 2,000 resamples) and is
  omitted for fewer than two scores.
- Invalid rate is pooled over judged steps, so longer episodes contribute more
  steps. Per-episode rates remain available in JSON output.
- Token means report how many episodes had complete token data.
- **Total tokens per success** divides total tokens over episodes with complete
  token data by the number of successes. It is undefined when there are no
  successes, rather than being reported as zero or infinity.

## Generalisation gap

`generalisation_gap` reports success rates on seen and unseen tasks
separately, plus the gap between them (seen minus unseen). An episode
counts as seen or unseen only when its metadata says so explicitly
(`seen` true/false, or `split` of "seen"/"unseen"). Anything else is
reported as unknown and excluded from both rates, never guessed.
Unjudged episodes stay out of the rates, and the gap is null when
either side has no judged episodes. A pilot on familiar tasks is a
smoke test, not proof of generalisation; this makes the difference a
number instead of a vibe.

## Paired comparison

`compare` pairs baseline and candidate episodes by `task_id`. Pairing matters:
the same method can look better merely because it received easier tasks.
The report includes score wins/losses/ties, paired deltas, and an exact
two-sided McNemar test over discordant success pairs. With only a few tasks,
that p-value is descriptive evidence, not a licence to claim a real effect.

Duplicate episodes for the same method and task are rejected. Averaging
repeated runs is a separate design decision (seed variance matters) and should
not happen silently.

## Known limitations

- Differently worded observations of the same state hash differently, so
  state-aware detection can miss a revisit; identical observation text is
  treated as the same state.
- Token counts are only as trustworthy as the harness that logged them.
- Success and score comparability across domains is the benchmark's claim, not
  this tool's. Group by domain before averaging unlike tasks.
- Small smoke tests can find crashes and obvious regressions. They cannot
  rank methods precisely, and the intervals in the output say so.
