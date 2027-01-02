import unittest

from agent_eval_lab.metrics import (
    episode_metrics,
    failure_labels,
    failure_taxonomy,
    summarise,
    wilson_interval,
)
from agent_eval_lab.models import Episode


def make_episode(actions, valid=None, success=False, score=0.0, method="m1"):
    valid = valid or [True] * len(actions)
    return Episode.from_dict(
        {
            "episode_id": f"{method}-ep",
            "task_id": "task-1",
            "method": method,
            "domain": "test",
            "success": success,
            "score": score,
            "metadata": {"context_limit_tokens": 1000},
            "steps": [
                {
                    "action": action,
                    "valid": is_valid,
                    "prompt_tokens": 100 * (index + 1),
                    "completion_tokens": 10,
                    "guidance_tokens": 5,
                }
                for index, (action, is_valid) in enumerate(zip(actions, valid))
            ],
        }
    )


class EpisodeMetricsTest(unittest.TestCase):
    def test_invalid_and_token_metrics(self):
        metrics = episode_metrics(
            make_episode(["a", "b", "c"], valid=[True, False, True])
        )
        self.assertEqual(metrics.n_invalid, 1)
        self.assertAlmostEqual(metrics.invalid_rate, 1 / 3)
        self.assertEqual(metrics.prompt_tokens, 600)
        self.assertEqual(metrics.total_tokens, 630)
        self.assertEqual(metrics.guidance_tokens, 15)
        self.assertAlmostEqual(metrics.context_pressure, 0.3)

    def test_consecutive_run_is_a_loop(self):
        metrics = episode_metrics(make_episode(["a", "a", "a", "b"]))
        self.assertTrue(metrics.has_loop)
        self.assertEqual(metrics.max_consecutive_repeat, 3)
        self.assertEqual(metrics.loop_steps, 2)
        self.assertEqual(metrics.redundant_steps, 2)

    def test_period_two_cycle_needs_three_cycles(self):
        two_cycles = episode_metrics(make_episode(["a", "b", "a", "b"]))
        three_cycles = episode_metrics(
            make_episode(["a", "b", "a", "b", "a", "b"])
        )
        self.assertFalse(two_cycles.has_loop)
        self.assertTrue(three_cycles.has_loop)
        self.assertEqual(three_cycles.loop_steps, 4)

    def test_missing_tokens_are_not_treated_as_zero(self):
        episode = Episode.from_dict(
            {
                "episode_id": "ep",
                "task_id": "task",
                "method": "m",
                "domain": "d",
                "steps": [
                    {"action": "a", "valid": True, "prompt_tokens": 10},
                    {"action": "b", "valid": True},
                ],
            }
        )
        metrics = episode_metrics(episode)
        self.assertIsNone(metrics.prompt_tokens)
        self.assertIsNone(metrics.total_tokens)
        self.assertEqual(metrics.max_prompt_tokens, 10)

    def test_unknown_validity_is_excluded_from_invalid_rate(self):
        episode = Episode.from_dict(
            {
                "episode_id": "ep",
                "task_id": "task",
                "method": "m",
                "domain": "d",
                "steps": [
                    {"action": "a", "valid": False},
                    {"action": "b"},
                ],
            }
        )
        metrics = episode_metrics(episode)
        self.assertEqual(metrics.invalid_rate, 1.0)
        self.assertEqual(metrics.n_validity_unknown, 1)

    def test_same_actions_in_new_states_are_not_a_loop(self):
        episode = Episode.from_dict({
            "episode_id": "ep", "task_id": "t", "method": "m", "domain": "d",
            "steps": [
                {"action": action, "valid": True, "observation": f"page-{i}"}
                for i, action in enumerate(["a", "b"] * 3)
            ],
        })
        metrics = episode_metrics(episode)
        self.assertFalse(metrics.has_loop)
        self.assertEqual(metrics.state_action_repeats, 0)

    def test_revisiting_same_state_and_action_is_flagged(self):
        episode = Episode.from_dict({
            "episode_id": "ep", "task_id": "t", "method": "m", "domain": "d",
            "steps": [
                {"action": "search[x]", "valid": True, "observation": "results"},
                {"action": "click[y]", "valid": True, "observation": "item"},
                {"action": "search[x]", "valid": True, "observation": "results"},
            ],
        })
        metrics = episode_metrics(episode)
        self.assertTrue(metrics.has_loop)
        self.assertEqual(metrics.state_action_repeats, 1)


class SummaryTest(unittest.TestCase):
    def test_wilson_interval_for_tiny_sample_is_wide(self):
        interval = wilson_interval(1, 3)
        self.assertLess(interval[0], 0.1)
        self.assertGreater(interval[1], 0.7)

    def test_summary_groups_by_method(self):
        episodes = [
            make_episode(["a"], success=True, score=1.0, method="good"),
            make_episode(["a", "a", "a"], success=False, score=0.0, method="bad"),
        ]
        summary = summarise(episodes)
        self.assertEqual(summary["good"]["success_rate"], 1.0)
        self.assertEqual(summary["bad"]["loop_episode_rate"], 1.0)
        self.assertIsNotNone(summary["good"]["success_rate_wilson_95ci"])


class FailureTaxonomyTest(unittest.TestCase):
    def test_failure_labels_stack(self) -> None:
        episode = make_episode(
            ["search"] * 10,
            valid=[False] + [True] * 9,
        )
        self.assertEqual(
            failure_labels(episode),
            ["invalid_action", "loop", "context_pressure", "no_progress"],
        )

    def test_failure_labels_only_for_failed_episodes(self) -> None:
        clean_failure = make_episode(["search", "open", "answer"])
        self.assertEqual(
            failure_labels(clean_failure), ["wrong_final_answer"]
        )
        messy = ["search"] * 10
        valid = [False] + [True] * 9
        self.assertEqual(
            failure_labels(make_episode(messy, valid=valid, success=True)), []
        )
        self.assertEqual(
            failure_labels(make_episode(messy, valid=valid, success=None)), []
        )

    def test_failure_taxonomy_counts_stacked_labels(self) -> None:
        episodes = [
            make_episode(["search"] * 10, valid=[False] + [True] * 9),
            make_episode(["search", "open", "answer"]),
            make_episode(
                ["search"] * 10,
                valid=[False] + [True] * 9,
                success=True,
            ),
        ]
        self.assertEqual(
            failure_taxonomy(episodes),
            {
                "invalid_action": 1,
                "loop": 1,
                "context_pressure": 1,
                "no_progress": 1,
                "budget_exhausted": 0,
                "wrong_final_answer": 1,
            },
        )

    def test_budget_exhausted_when_steps_reach_budget(self) -> None:
        episode = make_episode(["search", "open", "back"])
        episode.metadata["step_budget"] = 3
        self.assertEqual(failure_labels(episode), ["budget_exhausted"])

    def test_no_budget_label_below_budget_or_without_metadata(self) -> None:
        below = make_episode(["search", "finish[wrong]"])
        below.metadata["call_budget"] = 20
        self.assertEqual(failure_labels(below), ["wrong_final_answer"])
        no_budget = make_episode(["search", "finish[wrong]"])
        self.assertEqual(failure_labels(no_budget), ["wrong_final_answer"])


if __name__ == "__main__":
    unittest.main()


class GeneralisationGapTest(unittest.TestCase):
    def _episode(self, episode_id, success, metadata):
        return Episode.from_dict(
            {
                "episode_id": episode_id,
                "task_id": episode_id,
                "method": "m",
                "domain": "d",
                "success": success,
                "metadata": metadata,
                "steps": [{"action": "a", "valid": True}],
            }
        )

    def test_gap_arithmetic(self):
        from agent_eval_lab.metrics import generalisation_gap

        result = generalisation_gap(
            [
                self._episode("s1", True, {"seen": True}),
                self._episode("s2", True, {"split": "seen"}),
                self._episode("u1", True, {"seen": False}),
                self._episode("u2", False, {"split": "unseen"}),
            ]
        )
        self.assertEqual(result["seen"]["success_rate"], 1.0)
        self.assertEqual(result["unseen"]["success_rate"], 0.5)
        self.assertEqual(result["gap"], 0.5)

    def test_unknown_never_guessed(self):
        from agent_eval_lab.metrics import generalisation_gap

        result = generalisation_gap(
            [
                self._episode("a", True, {}),
                self._episode("b", False, {"split": "train"}),
                self._episode("c", True, {"seen": "yes"}),
            ]
        )
        self.assertEqual(result["unknown"]["episodes"], 3)
        self.assertEqual(result["seen"]["judged"], 0)
        self.assertIsNone(result["gap"])

    def test_unjudged_excluded(self):
        from agent_eval_lab.metrics import generalisation_gap

        result = generalisation_gap(
            [
                self._episode("s1", None, {"seen": True}),
                self._episode("u1", True, {"seen": False}),
            ]
        )
        self.assertEqual(result["seen"]["episodes"], 1)
        self.assertEqual(result["seen"]["judged"], 0)
        self.assertIsNone(result["seen"]["success_rate"])
        self.assertIsNone(result["gap"])
