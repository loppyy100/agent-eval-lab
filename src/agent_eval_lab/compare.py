from __future__ import annotations

import math
import statistics
from collections import defaultdict

from .metrics import episode_metrics
from .models import Episode


def _exact_mcnemar_p(baseline_only: int, candidate_only: int) -> float | None:
    discordant = baseline_only + candidate_only
    if discordant == 0:
        return None
    tail = sum(
        math.comb(discordant, k)
        for k in range(min(baseline_only, candidate_only) + 1)
    ) / (2**discordant)
    return min(1.0, 2 * tail)


def _paired_delta(rows: list[dict], field: str) -> dict:
    deltas = [
        row[field] for row in rows if row[field] is not None
    ]
    return {
        "pairs": len(deltas),
        "mean_delta_candidate_minus_baseline": (
            statistics.fmean(deltas) if deltas else None
        ),
        "median_delta_candidate_minus_baseline": (
            float(statistics.median(deltas)) if deltas else None
        ),
    }


def compare_methods(
    episodes: list[Episode], baseline: str, candidate: str
) -> dict:
    by_method_task: dict[str, dict[str, list[Episode]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for episode in episodes:
        if episode.method in {baseline, candidate}:
            by_method_task[episode.method][episode.task_id].append(episode)

    for method in (baseline, candidate):
        if not by_method_task[method]:
            raise ValueError(f"no episodes found for method {method!r}")
        duplicated = [
            task_id
            for task_id, rows in by_method_task[method].items()
            if len(rows) > 1
        ]
        if duplicated:
            raise ValueError(
                f"method {method!r} has multiple episodes for task(s): "
                + ", ".join(sorted(duplicated))
            )

    baseline_tasks = set(by_method_task[baseline])
    candidate_tasks = set(by_method_task[candidate])
    shared_tasks = sorted(baseline_tasks & candidate_tasks)
    if not shared_tasks:
        raise ValueError("baseline and candidate share no task_id values")

    pairs: list[dict] = []
    baseline_only_success = candidate_only_success = 0
    wins = losses = ties = 0
    for task_id in shared_tasks:
        base = episode_metrics(by_method_task[baseline][task_id][0])
        cand = episode_metrics(by_method_task[candidate][task_id][0])
        if base.success is not None and cand.success is not None:
            if base.success and not cand.success:
                baseline_only_success += 1
            elif cand.success and not base.success:
                candidate_only_success += 1
        score_delta = (
            cand.score - base.score
            if base.score is not None and cand.score is not None
            else None
        )
        if score_delta is not None:
            if score_delta > 0:
                wins += 1
            elif score_delta < 0:
                losses += 1
            else:
                ties += 1
        pairs.append(
            {
                "task_id": task_id,
                "domain": base.domain,
                "baseline_success": base.success,
                "candidate_success": cand.success,
                "score_delta": score_delta,
                "steps_delta": cand.n_steps - base.n_steps,
                "invalid_rate_delta": (
                    cand.invalid_rate - base.invalid_rate
                    if base.invalid_rate is not None
                    and cand.invalid_rate is not None
                    else None
                ),
                "prompt_tokens_delta": (
                    cand.prompt_tokens - base.prompt_tokens
                    if base.prompt_tokens is not None
                    and cand.prompt_tokens is not None
                    else None
                ),
                "guidance_tokens_delta": (
                    cand.guidance_tokens - base.guidance_tokens
                    if base.guidance_tokens is not None
                    and cand.guidance_tokens is not None
                    else None
                ),
                "redundant_step_rate_delta": (
                    cand.redundant_step_rate - base.redundant_step_rate
                ),
            }
        )

    return {
        "baseline": baseline,
        "candidate": candidate,
        "paired_tasks": len(shared_tasks),
        "baseline_only_tasks": sorted(baseline_tasks - candidate_tasks),
        "candidate_only_tasks": sorted(candidate_tasks - baseline_tasks),
        "score_wins_candidate": wins,
        "score_losses_candidate": losses,
        "score_ties": ties,
        "success_discordant": {
            "baseline_only_success": baseline_only_success,
            "candidate_only_success": candidate_only_success,
            "mcnemar_exact_two_sided_p": _exact_mcnemar_p(
                baseline_only_success, candidate_only_success
            ),
        },
        "deltas": {
            "score": _paired_delta(pairs, "score_delta"),
            "steps": _paired_delta(pairs, "steps_delta"),
            "invalid_rate": _paired_delta(pairs, "invalid_rate_delta"),
            "prompt_tokens": _paired_delta(pairs, "prompt_tokens_delta"),
            "guidance_tokens": _paired_delta(pairs, "guidance_tokens_delta"),
            "redundant_step_rate": _paired_delta(
                pairs, "redundant_step_rate_delta"
            ),
        },
        "pairs": pairs,
    }
