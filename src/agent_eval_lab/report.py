from __future__ import annotations


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        return f"{value:.{digits}f}"
    if isinstance(value, list):
        return "[" + ", ".join(_fmt(item, digits) for item in value) + "]"
    return str(value)


def summary_markdown(summary: dict) -> str:
    lines = [
        "| Group | Episodes | Success (judged n) | Wilson 95% CI | "
        "Mean score (scored n) | Invalid rate | Loop episodes | "
        "Redundant steps | Mean prompt tokens (n) | Mean guidance tokens (n) |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, row in summary.items():
        lines.append(
            "| {group} | {episodes} | {success} | {ci} | {score} | "
            "{invalid} | {loops} | {redundant} | {prompt} | {guidance} |".format(
                group=group,
                episodes=row["episodes"],
                success=(
                    f"{_fmt(row['success_rate'])} "
                    f"({row['success_judged_episodes']})"
                ),
                ci=_fmt(row["success_rate_wilson_95ci"]),
                score=f"{_fmt(row['mean_score'])} ({row['scored_episodes']})",
                invalid=_fmt(row["invalid_rate_pooled"]),
                loops=_fmt(row["loop_episode_rate"]),
                redundant=_fmt(row["mean_redundant_step_rate"]),
                prompt=(
                    f"{_fmt(row['mean_prompt_tokens'])} "
                    f"({row['prompt_token_episodes']})"
                ),
                guidance=(
                    f"{_fmt(row['mean_guidance_tokens'])} "
                    f"({row['guidance_token_episodes']})"
                ),
            )
        )
    return "\n".join(lines) + "\n"


def comparison_markdown(result: dict) -> str:
    lines = [
        f"# {result['candidate']} vs {result['baseline']}",
        "",
        f"Paired tasks: {result['paired_tasks']}. "
        f"Score wins/losses/ties for candidate: "
        f"{result['score_wins_candidate']}/"
        f"{result['score_losses_candidate']}/"
        f"{result['score_ties']}.",
        "",
        "| Metric | Pairs | Mean delta (candidate − baseline) | Median delta |",
        "|---|---:|---:|---:|",
    ]
    for metric, row in result["deltas"].items():
        lines.append(
            f"| {metric} | {row['pairs']} | "
            f"{_fmt(row['mean_delta_candidate_minus_baseline'])} | "
            f"{_fmt(row['median_delta_candidate_minus_baseline'])} |"
        )
    discordant = result["success_discordant"]
    lines.extend(
        [
            "",
            f"Success discordant pairs: baseline-only "
            f"{discordant['baseline_only_success']}, candidate-only "
            f"{discordant['candidate_only_success']}; exact McNemar "
            f"two-sided p = {_fmt(discordant['mcnemar_exact_two_sided_p'])}.",
            "",
        ]
    )
    return "\n".join(lines)
