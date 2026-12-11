"""Offline tests for P3d dry-run and development-only threshold selection."""

import tempfile
import unittest
from pathlib import Path

from pdfbookparser.config import Config
from pdfbookparser.llm import ModelGateway
from pdfbookparser.retrieval_evaluation import PromptCache
from pdfbookparser.structqa_evaluation import (
    run_structqa_evaluation,
    select_adaptive_threshold,
)

from tests.test_structqa import StructureBackend


class StructQAEvaluationTest(unittest.TestCase):
    def test_prompt_cache_key_ignores_stream_transport_flag(self):
        false_gateway = ModelGateway(
            Config(llm_model="fake", llm_stream=False)
        )
        true_gateway = ModelGateway(
            Config(llm_model="fake", llm_stream=True)
        )
        with tempfile.TemporaryDirectory() as temporary:
            false_cache = PromptCache(temporary, false_gateway)
            true_cache = PromptCache(temporary, true_gateway)
            messages = [{"role": "user", "content": "same prompt"}]
            self.assertEqual(
                false_cache.key("fake", messages),
                true_cache.key("fake", messages),
            )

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
                generation_model="generator-model",
            )
            self.assertTrue(result["dry_run"])
            self.assertTrue(
                result["token_estimate"][
                    "same_model_for_answers_agent_judge"
                ]
            )
            self.assertFalse(output.exists())

    def test_rerank_only_dry_run_skips_models_and_output(self):
        question = {
            "qid": "book:q0001",
            "type": "T1",
            "text": "第一章包含哪几节？",
            "split": "test",
            "gold": {
                "node_id": "book:1",
                "chunk_id": "book:1:0",
                "page_start": 1,
                "page_end": 1,
            },
        }
        dataset = {
            "book_id": "book",
            "questions": [question],
            "stats": {"type_counts": {"T1": 1}},
        }

        class NoCallGateway:
            def __getattr__(self, name):
                raise AssertionError("dry-run called gateway.%s" % name)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "rerank"
            result = run_structqa_evaluation(
                [dataset],
                [dataset],
                backend=StructureBackend(),
                gateway=NoCallGateway(),
                config=Config(
                    llm_model="fake",
                    rerank_model="qwen3-rerank",
                ),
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
                generation_model="generator",
                only_rerank=True,
            )
            self.assertTrue(result["only_rerank"])
            self.assertEqual(
                result["token_estimate"]["rerank_model"],
                "qwen3-rerank",
            )
            self.assertFalse(output.exists())

    def test_agent_only_dry_run_uses_baseline_usage_without_calls(self):
        baseline = {
            "structqa": {
                "rows": [
                    {
                        "system": "S3",
                        "tokens": 50000,
                        "llm_calls": 20,
                    },
                    {
                        "system": "S4",
                        "tokens": 50000,
                        "llm_calls": 20,
                    },
                ]
            },
            "p3b": {
                "test_rows": [
                    {
                        "system": "S4",
                        "tokens": 12000,
                        "steps": 2,
                    }
                ]
            },
        }

        class NoCallGateway:
            def __getattr__(self, name):
                raise AssertionError("dry-run called gateway.%s" % name)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "agentfix"
            result = run_structqa_evaluation(
                [
                    {
                        "book_id": "book",
                        "questions": [{"qid": "book:q1"}],
                        "stats": {"type_counts": {"T1": 1}},
                    }
                ],
                [{"book_id": "book", "questions": []}],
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
                generation_model="generator",
                only_s3_s4=True,
                baseline_report=baseline,
            )
            self.assertTrue(result["only_s3_s4"])
            self.assertGreater(
                result["token_estimate"]["estimated_input_tokens"],
                62000,
            )
            self.assertFalse(output.exists())

    def test_tocnav_dry_run_skips_rerank_and_uses_empirical_budget(self):
        baseline = {
            "cost": {
                "llm_input_tokens": 100000,
                "llm_output_tokens": 20000,
            },
            "structqa": {"rows": []},
        }

        class NoCallGateway:
            def __getattr__(self, name):
                raise AssertionError("dry-run called gateway.%s" % name)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "tocnav"
            result = run_structqa_evaluation(
                [
                    {
                        "book_id": "book",
                        "questions": [{"qid": "book:q1"}],
                        "stats": {"type_counts": {"T1": 1}},
                    }
                ],
                [{"book_id": "book", "questions": []}],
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
                generation_model="generator",
                baseline_report=baseline,
                skip_rerank=True,
            )
            self.assertTrue(result["skip_rerank"])
            self.assertEqual(
                result["token_estimate"]["estimated_input_tokens"],
                110000,
            )
            self.assertEqual(
                result["token_estimate"]["estimated_rerank_tokens"],
                0,
            )
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
