import json
import tempfile
import unittest
from pathlib import Path

from agent_eval_lab.cli import main
from agent_eval_lab.compare import compare_methods
from agent_eval_lab.io import TrajectoryFormatError, load_jsonl
from agent_eval_lab.models import Episode


def episode(method, task, success, score, prompt_tokens):
    return Episode.from_dict(
        {
            "episode_id": f"{method}-{task}",
            "task_id": task,
            "method": method,
            "domain": "test",
            "success": success,
            "score": score,
            "steps": [
                {
                    "action": "finish",
                    "valid": True,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": 5,
                    "guidance_tokens": 0,
                }
            ],
        }
    )


class CompareTest(unittest.TestCase):
    def test_paired_comparison(self):
        episodes = [
            episode("base", "t1", True, 1.0, 100),
            episode("cand", "t1", False, 0.0, 300),
            episode("base", "t2", False, 0.0, 100),
            episode("cand", "t2", True, 1.0, 200),
            episode("cand", "t3", True, 1.0, 200),
        ]
        result = compare_methods(episodes, "base", "cand")
        self.assertEqual(result["paired_tasks"], 2)
        self.assertEqual(result["score_wins_candidate"], 1)
        self.assertEqual(result["score_losses_candidate"], 1)
        self.assertEqual(result["candidate_only_tasks"], ["t3"])
        self.assertEqual(
            result["deltas"]["prompt_tokens"][
                "mean_delta_candidate_minus_baseline"
            ],
            150.0,
        )
        self.assertEqual(
            result["success_discordant"]["mcnemar_exact_two_sided_p"], 1.0
        )

    def test_duplicate_task_for_method_is_rejected(self):
        episodes = [
            episode("base", "t1", True, 1.0, 100),
            episode("base", "t1", True, 1.0, 100),
            episode("cand", "t1", True, 1.0, 100),
        ]
        episodes[1] = Episode.from_dict(
            {
                "episode_id": "base-t1-copy",
                "task_id": "t1",
                "method": "base",
                "domain": "test",
                "steps": [{"action": "finish"}],
            }
        )
        with self.assertRaisesRegex(ValueError, "multiple episodes"):
            compare_methods(episodes, "base", "cand")


class IoAndCliTest(unittest.TestCase):
    def write_jsonl(self, rows):
        handle = tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
        )
        with handle:
            for row in rows:
                handle.write(row if isinstance(row, str) else json.dumps(row))
                handle.write("\n")
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        return handle.name

    def test_bad_line_reports_line_number(self):
        path = self.write_jsonl(
            [
                {
                    "episode_id": "ok",
                    "task_id": "t",
                    "method": "m",
                    "domain": "d",
                    "steps": [{"action": "a"}],
                },
                "{not json",
            ]
        )
        with self.assertRaisesRegex(TrajectoryFormatError, ":2:"):
            load_jsonl(path)

    def test_negative_tokens_rejected(self):
        path = self.write_jsonl(
            [
                {
                    "episode_id": "bad",
                    "task_id": "t",
                    "method": "m",
                    "domain": "d",
                    "steps": [{"action": "a", "prompt_tokens": -1}],
                }
            ]
        )
        with self.assertRaisesRegex(TrajectoryFormatError, "non-negative"):
            load_jsonl(path)

    def test_cli_evaluate_and_compare(self):
        rows = []
        for method, score in (("base", 0.0), ("cand", 1.0)):
            rows.append(
                {
                    "episode_id": f"{method}-t1",
                    "task_id": "t1",
                    "method": method,
                    "domain": "test",
                    "success": bool(score),
                    "score": score,
                    "steps": [{"action": "finish", "valid": True}],
                }
            )
        path = self.write_jsonl(rows)
        with tempfile.TemporaryDirectory() as directory:
            output = str(Path(directory) / "report.md")
            self.assertEqual(main(["evaluate", path, "--out", output]), 0)
            self.assertIn("base", Path(output).read_text(encoding="utf-8"))
            self.assertEqual(
                main(
                    [
                        "compare",
                        path,
                        "--baseline",
                        "base",
                        "--candidate",
                        "cand",
                        "--format",
                        "json",
                        "--out",
                        output,
                    ]
                ),
                0,
            )
            payload = json.loads(Path(output).read_text(encoding="utf-8"))
            self.assertEqual(payload["paired_tasks"], 1)


if __name__ == "__main__":
    unittest.main()
