from __future__ import annotations

import hashlib
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable

from .models import Episode


def _complete_sum(values: Iterable[int | None]) -> int | None:
    materialised = list(values)
    if any(value is None for value in materialised):
        return None
    return sum(value for value in materialised if value is not None)


def _max_consecutive_repeat(actions: list[str]) -> int:
    best = current = 1
    for previous, action in zip(actions, actions[1:]):
        current = current + 1 if action == previous else 1
        best = max(best, current)
    return best


def _cycle_indices(actions: list, max_period: int = 4) -> set[int]:
    """Indices in repetitions beyond the first cycle of a period-2..4 loop.

    A loop needs at least three full cycles, so an ordinary A-B-A-B
    backtrack is not labelled a loop.
    """
    flagged: set[int] = set()
    n = len(actions)
    for period in range(2, max_period + 1):
        start = 0
        while start + 3 * period <= n:
            cycle = actions[start : start + period]
            if len(set(cycle)) == 1:
                start += 1
                continue
            repeats = 1
            while (
                start + (repeats + 1) * period <= n
                and actions[
                    start + repeats * period : start + (repeats + 1) * period
                ]
                == cycle
            ):
                repeats += 1
            if repeats >= 3:
                flagged.update(range(start + period, start + repeats * period))
                start += repeats * period
            else:
                start += 1
    return flagged


def _run_indices(actions: list, minimum_run: int = 3) -> set[int]:
    flagged: set[int] = set()
    start = 0
    for index in range(1, len(actions) + 1):
        if index == len(actions) or actions[index] != actions[start]:
            if index - start >= minimum_run:
                flagged.update(range(start + 1, index))
            start = index
    return flagged


def _state_action_keys(episode: Episode) -> list[tuple[str | None, str]]:
    keys = []
    for step in episode.steps:
        digest = (
            hashlib.sha256(step.observation.encode()).hexdigest()[:16]
            if step.observation is not None
            else None
        )
        keys.append((digest, step.action))
    return keys


@dataclass(frozen=True)
class EpisodeMetrics:
    episode_id: str
    task_id: str
    method: str
    domain: str
    success: bool | None
    score: float | None
    n_steps: int
    n_valid: int
    n_invalid: int
    n_validity_unknown: int
    invalid_rate: float | None
    unique_actions: int
    repeat_action_rate: float
    max_consecutive_repeat: int
    has_loop: bool
    loop_steps: int
    state_action_repeats: int
    redundant_steps: int
    redundant_step_rate: float
    prompt_tokens: int | None
    completion_tokens: int | None
    guidance_tokens: int | None
    total_tokens: int | None
    guidance_share_of_prompt: float | None
    max_prompt_tokens: int | None
    context_pressure: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def episode_metrics(episode: Episode) -> EpisodeMetrics:
    actions = [step.action for step in episode.steps]
    n_steps = len(actions)
    n_valid = sum(step.valid is True for step in episode.steps)
    n_invalid = sum(step.valid is False for step in episode.steps)
    n_unknown = n_steps - n_valid - n_invalid
    judged = n_valid + n_invalid

    keys = _state_action_keys(episode)
    seen: set[tuple[str, str]] = set()
    state_repeats: set[int] = set()
    for index, (digest, action) in enumerate(keys):
        if digest is None:
            continue
        if (digest, action) in seen:
            state_repeats.add(index)
        seen.add((digest, action))
    loop_indices = _run_indices(keys) | _cycle_indices(keys) | state_repeats
    invalid_indices = {
        index for index, step in enumerate(episode.steps) if step.valid is False
    }
    immediate_repeats = {
        index
        for index in range(1, n_steps)
        if actions[index] == actions[index - 1]
    }
    redundant = loop_indices | invalid_indices | immediate_repeats

    prompt_tokens = _complete_sum(step.prompt_tokens for step in episode.steps)
    completion_tokens = _complete_sum(
        step.completion_tokens for step in episode.steps
    )
    guidance_tokens = _complete_sum(
        step.guidance_tokens for step in episode.steps
    )
    total_tokens = (
        prompt_tokens + completion_tokens
        if prompt_tokens is not None and completion_tokens is not None
        else None
    )
    known_prompts = [
        step.prompt_tokens
        for step in episode.steps
        if step.prompt_tokens is not None
    ]
    max_prompt = max(known_prompts) if known_prompts else None
    context_limit = episode.metadata.get("context_limit_tokens")
    context_pressure = (
        max_prompt / context_limit
        if max_prompt is not None
        and isinstance(context_limit, (int, float))
        and not isinstance(context_limit, bool)
        and context_limit > 0
        else None
    )

    return EpisodeMetrics(
        episode_id=episode.episode_id,
        task_id=episode.task_id,
        method=episode.method,
        domain=episode.domain,
        success=episode.success,
        score=episode.score,
        n_steps=n_steps,
        n_valid=n_valid,
        n_invalid=n_invalid,
        n_validity_unknown=n_unknown,
        invalid_rate=n_invalid / judged if judged else None,
        unique_actions=len(set(actions)),
        repeat_action_rate=1.0 - len(set(actions)) / n_steps,
        max_consecutive_repeat=_max_consecutive_repeat(actions),
        has_loop=bool(loop_indices),
        loop_steps=len(loop_indices),
        state_action_repeats=len(state_repeats),
        redundant_steps=len(redundant),
        redundant_step_rate=len(redundant) / n_steps,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        guidance_tokens=guidance_tokens,
        total_tokens=total_tokens,
        guidance_share_of_prompt=(
            guidance_tokens / prompt_tokens
            if guidance_tokens is not None and prompt_tokens
            else None
        ),
        max_prompt_tokens=max_prompt,
        context_pressure=context_pressure,
    )


def wilson_interval(successes: int, trials: int, z: float = 1.959964) -> list[float] | None:
    if trials == 0:
        return None
    proportion = successes / trials
    denominator = 1 + z * z / trials
    centre = (proportion + z * z / (2 * trials)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / trials
            + z * z / (4 * trials * trials)
        )
        / denominator
    )
    return [max(0.0, centre - margin), min(1.0, centre + margin)]


def failure_labels(episode: Episode) -> list[str]:
    """Observable failure labels for one episode; they stack.

    Only an episode judged unsuccessful (``success is False``) is
    labelled: successful and unjudged episodes return ``[]``. A failed
    episode with no invalid action, loop, context pressure,
    no-progress or budget-exhausted signal is labelled
    ``wrong_final_answer``. The budget signal only fires when the
    episode metadata carries a positive integer ``step_budget``,
    ``max_steps`` or ``call_budget`` and the episode used it all;
    with no budget in the metadata it is never guessed.
    """
    if episode.success is not False:
        return []
    labels: list[str] = []
    if episode.steps:
        metrics = episode_metrics(episode)
        if metrics.n_invalid:
            labels.append("invalid_action")
        if metrics.has_loop:
            labels.append("loop")
        if metrics.context_pressure is not None and metrics.context_pressure >= 0.9:
            labels.append("context_pressure")
        if metrics.redundant_steps * 2 >= metrics.n_steps:
            labels.append("no_progress")
    budget = next(
        (
            episode.metadata[key]
            for key in ("step_budget", "max_steps", "call_budget")
            if isinstance(episode.metadata.get(key), int)
            and not isinstance(episode.metadata.get(key), bool)
            and episode.metadata[key] > 0
        ),
        None,
    )
    if budget is not None and len(episode.steps) >= budget:
        labels.append("budget_exhausted")
    if not labels:
        labels.append("wrong_final_answer")
    return labels


def failure_taxonomy(episodes: Iterable[Episode]) -> dict[str, int]:
    """Count episodes per failure label; labels stack.

    All six labels are always present, even at zero. Because labels
    stack, the counts can sum to more than the number of failed
    episodes; successful and unjudged episodes contribute nothing.
    """
    taxonomy = {
        label: 0
        for label in (
            "invalid_action",
            "loop",
            "context_pressure",
            "no_progress",
            "budget_exhausted",
            "wrong_final_answer",
        )
    }
    for episode in episodes:
        for label in failure_labels(episode):
            taxonomy[label] += 1
    return taxonomy


def bootstrap_mean_interval(
    values: list[float], *, seed: int = 20261222, resamples: int = 2000
) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.choice(values) for _ in values)
        for _ in range(resamples)
    )
    return [means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]]


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def summarise(episodes: list[Episode], group_by: str = "method") -> dict:
    if group_by not in {"method", "domain", "method_domain"}:
        raise ValueError("group_by must be method, domain, or method_domain")
    groups: dict[str, list[EpisodeMetrics]] = defaultdict(list)
    for episode in episodes:
        key = {
            "method": episode.method,
            "domain": episode.domain,
            "method_domain": f"{episode.method} / {episode.domain}",
        }[group_by]
        groups[key].append(episode_metrics(episode))

    summary: dict[str, dict] = {}
    for key in sorted(groups):
        rows = groups[key]
        judged_success = [row for row in rows if row.success is not None]
        successes = sum(row.success is True for row in judged_success)
        scores = [row.score for row in rows if row.score is not None]
        judged_steps = sum(row.n_valid + row.n_invalid for row in rows)
        invalid_steps = sum(row.n_invalid for row in rows)
        prompt_values = [
            float(row.prompt_tokens) for row in rows if row.prompt_tokens is not None
        ]
        guidance_values = [
            float(row.guidance_tokens)
            for row in rows
            if row.guidance_tokens is not None
        ]
        total_token_values = [
            float(row.total_tokens) for row in rows if row.total_tokens is not None
        ]
        successful_token_values = [
            float(row.total_tokens)
            for row in rows
            if row.success is True and row.total_tokens is not None
        ]
        summary[key] = {
            "episodes": len(rows),
            "successes": successes,
            "success_judged_episodes": len(judged_success),
            "success_rate": (
                successes / len(judged_success) if judged_success else None
            ),
            "success_rate_wilson_95ci": wilson_interval(
                successes, len(judged_success)
            ),
            "mean_score": _mean(scores),
            "mean_score_bootstrap_95ci": bootstrap_mean_interval(scores),
            "scored_episodes": len(scores),
            "median_steps": _median([float(row.n_steps) for row in rows]),
            "invalid_rate_pooled": (
                invalid_steps / judged_steps if judged_steps else None
            ),
            "loop_episode_rate": _mean(
                [1.0 if row.has_loop else 0.0 for row in rows]
            ),
            "mean_redundant_step_rate": _mean(
                [row.redundant_step_rate for row in rows]
            ),
            "mean_prompt_tokens": _mean(prompt_values),
            "prompt_token_episodes": len(prompt_values),
            "mean_guidance_tokens": _mean(guidance_values),
            "guidance_token_episodes": len(guidance_values),
            "mean_total_tokens": _mean(total_token_values),
            "total_tokens_per_success": (
                sum(total_token_values) / successes
                if total_token_values and successes
                else None
            ),
            "median_total_tokens_successful": _median(successful_token_values),
            "max_context_pressure": max(
                (
                    row.context_pressure
                    for row in rows
                    if row.context_pressure is not None
                ),
                default=None,
            ),
        }
    return summary


def failure_counts(episodes: list[Episode]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for episode in episodes:
        metrics = episode_metrics(episode)
        if episode.success is False:
            counts["unsuccessful_episode"] += 1
        if metrics.n_invalid:
            counts["episode_with_invalid_action"] += 1
        if metrics.has_loop:
            counts["episode_with_loop"] += 1
        if metrics.context_pressure is not None and metrics.context_pressure >= 0.9:
            counts["episode_context_pressure_at_least_90pct"] += 1
        for step in episode.steps:
            if step.error:
                counts[f"error:{step.error}"] += 1
    return dict(sorted(counts.items()))


def _split_label(episode: Episode) -> str:
    seen = episode.metadata.get("seen")
    if seen is True:
        return "seen"
    if seen is False:
        return "unseen"
    split = episode.metadata.get("split")
    if split in ("seen", "unseen"):
        return split
    return "unknown"


def generalisation_gap(episodes: Iterable[Episode]) -> dict:
    """Seen-vs-unseen success gap, from explicit metadata only.

    An episode counts as seen or unseen only when its metadata says so
    (``seen`` true/false, or ``split`` of "seen"/"unseen"). Anything
    else is reported as unknown and excluded from both rates, never
    guessed. Unjudged episodes (success is None) stay out of the rates.
    ``gap`` is the seen rate minus the unseen rate, or None when either
    side has no judged episodes.
    """
    counts = {
        label: {"judged": 0, "successes": 0, "episodes": 0}
        for label in ("seen", "unseen", "unknown")
    }
    for episode in episodes:
        bucket = counts[_split_label(episode)]
        bucket["episodes"] += 1
        if episode.success is not None:
            bucket["judged"] += 1
            bucket["successes"] += int(episode.success)
    rates = {
        label: (
            counts[label]["successes"] / counts[label]["judged"]
            if counts[label]["judged"]
            else None
        )
        for label in counts
    }
    gap = (
        rates["seen"] - rates["unseen"]
        if rates["seen"] is not None and rates["unseen"] is not None
        else None
    )
    return {
        "seen": {**counts["seen"], "success_rate": rates["seen"]},
        "unseen": {**counts["unseen"], "success_rate": rates["unseen"]},
        "unknown": {**counts["unknown"], "success_rate": rates["unknown"]},
        "gap": gap,
    }
