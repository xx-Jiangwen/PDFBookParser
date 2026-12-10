"""Offline tests for P3d dry-run and development-only threshold selection."""

import tempfile
import unittest
from pathlib import Path

from pdfbookparser.config import Config
from pdfbookparser.structqa_evaluation import (
    run_structqa_evaluation,
    select_adaptive_threshold,
)

from tests.test_structqa import StructureBackend


class StructQAEvaluationTest(unittest.TestCase):
    def test_threshold_is_deterministic_and_uses_development_scores(self):
        rows = [
            {
                "system": "S1",
                "question": {"text": "牛顿第二定律是什么"},
                "top_score": score,
                "evidence_hit": hit,
            }
            for score, hit in (
                (0.005, False),
                (0.02, True),
                (0.04, False),
            )
        ]
        first = select_adaptive_threshold(rows)
        second = select_adaptive_threshold(list(reversed(rows)))
        self.assertEqual(first, second)
        self.assertIn("selected_threshold", first)

    def test_dry_run_makes_no_model_calls_or_output(self):
        dataset = {
            "book_id": "book",
            "generator": "test",
            "questions": [
                {
                    "qid": "book:q0001",
                    "type": "T1",
                    "text": "第一章包含哪几节？",
                    "split": "dev",
                    "gold": {
                        "node_id": "book:1",
                        "titles": ["第一节"],
                        "known_titles": ["第一节"],
                    },
                }
            ],
            "stats": {"type_counts": {"T1": 1}},
        }

        class NoCallGateway:
            def __getattr__(self, name):
                raise AssertionError("dry-run called gateway.%s" % name)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "report"
            result = run_structqa_evaluation(
                [dataset],
                [dataset],
                backend=StructureBackend(),
                gateway=NoCallGateway(),
                config=Config(llm_model="fake"),
                db="unused",
                output_dir=str(output),
                cache_dir=str(Path(temporary) / "cache"),
                sample=1,
                workers=1,
                seed=1,
                bootstrap_iterations=1,
                rerank_dev_sample=1,
                rerank_test_sample=1,
                threshold_dev_sample=1,
                p3b_test_sample=1,
                dry_run=True,
            )
            self.assertTrue(result["dry_run"])
            self.assertTrue(
                result["token_estimate"][
                    "same_model_for_answers_agent_judge"
                ]
            )
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
