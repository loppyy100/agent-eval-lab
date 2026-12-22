from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .compare import compare_methods
from .io import TrajectoryFormatError, load_jsonl
from .metrics import episode_metrics, failure_counts, summarise
from .report import comparison_markdown, summary_markdown


def _emit(text: str, output: str | None) -> None:
    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-eval-lab",
        description="Evaluate agent trajectories from JSONL.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    evaluate = subparsers.add_parser(
        "evaluate", help="summarise episodes by method or domain"
    )
    evaluate.add_argument("input", help="JSONL trajectory file")
    evaluate.add_argument(
        "--group-by",
        choices=["method", "domain", "method_domain"],
        default="method",
    )
    evaluate.add_argument("--format", choices=["json", "markdown"], default="markdown")
    evaluate.add_argument("--episodes", action="store_true", help="include per-episode metrics in JSON output")
    evaluate.add_argument("--out", help="write output to this file instead of stdout")

    compare = subparsers.add_parser(
        "compare", help="paired comparison of two methods on shared task_id values"
    )
    compare.add_argument("input", help="JSONL trajectory file")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--format", choices=["json", "markdown"], default="markdown")
    compare.add_argument("--out", help="write output to this file instead of stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        episodes = load_jsonl(args.input)
        if args.command == "evaluate":
            summary = summarise(episodes, group_by=args.group_by)
            if args.format == "markdown":
                _emit(summary_markdown(summary), args.out)
            else:
                payload = {
                    "group_by": args.group_by,
                    "summary": summary,
                    "failure_counts": failure_counts(episodes),
                }
                if args.episodes:
                    payload["episodes"] = [
                        episode_metrics(episode).to_dict() for episode in episodes
                    ]
                _emit(json.dumps(payload, indent=2) + "\n", args.out)
        else:
            result = compare_methods(episodes, args.baseline, args.candidate)
            if args.format == "markdown":
                _emit(comparison_markdown(result), args.out)
            else:
                _emit(json.dumps(result, indent=2) + "\n", args.out)
    except (OSError, TrajectoryFormatError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
