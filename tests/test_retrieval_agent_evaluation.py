"""Offline tests for P3c evaluation protocol and report rendering."""

import unittest

from pdfbookparser.retrieval_agent_evaluation import (
    estimate_calls,
    render_agent_report,
    stable_sample,
)
from pdfbookparser.retrieval_evaluation import PromptCache


def _question(qid, chunk_id, status="auto"):
    return {
        "qid": qid,
        "type": "natural",
        "text": "问题",
        "status": status,
        "gold": {
            "chunk_id": chunk_id,
            "node_id": "book:1",
            "page_start": 1,
            "page_end": 1,
        },
    }


class AgentEvaluationProtocolTest(unittest.TestCase):
    def test_sample_is_deterministic_and_test_split_only(self):
        questions = [
            _question("q%d" % index, "chunk-%d" % index)
            for index in range(20)
        ]
        first = stable_sample(questions, 7)
        second = stable_sample(list(reversed(questions)), 7)
        self.assertEqual(
            [row["qid"] for row in first],
            [row["qid"] for row in second],
        )
        self.assertEqual(len(first), 7)
        self.assertTrue(
            all(row["qid"] in {item["qid"] for item in first} for row in first)
        )

    def test_call_estimate_triggers_sample_twenty(self):
        forty = estimate_calls(382, 40)
        twenty = estimate_calls(382, 20)
        self.assertGreater(forty["total"], 1500)
        self.assertGreater(twenty["total"], 1500)
        self.assertLess(twenty["total"], forty["total"])

    def test_failed_p3c_shapes_are_not_cacheable(self):
        self.assertFalse(
            PromptCache._cacheable(
                {"answer": "", "answerable": "yes", "citations": []},
                "P3c S1 作答",
            )
        )
        self.assertFalse(
            PromptCache._cacheable(
                {"score": 4},
                "P3c 答案判官",
            )
        )

    def test_report_contains_required_sections(self):
        empty_metrics = {
            "count": 1,
            "section": {"recall@1": 0, "recall@3": 0, "recall@5": 0},
            "mrr@10": 0,
            "ndcg@3": 0,
            "chapter_hit@3": 0,
        }
        report = {
            "model": "fake",
            "provenance": {
                "routing_model": "fake",
                "answer_model": "fake",
                "agent_model": "fake",
                "judge_model": "fake",
                "dataset_generators": {
                    "book": {
                        "generation_models": ["gen"],
                        "validation_models": ["validate"],
                    }
                },
                "prior_route_cache": {
                    "model": "old",
                    "successful_responses": 435,
                    "complete_metrics": False,
                },
            },
            "sample": 20,
            "question_count": 40,
            "tools_probe": {"native_tools_supported": False},
            "call_estimate": {"total": 100},
            "route": {
                "route_metrics": {
                    split: {
                        "count": 1,
                        "route_hit@1": 0,
                        "route_hit@3": 0,
                        "route_hit@5": 0,
                        "average_toc_tokens": 10,
                        "two_stage_calls": 0,
                    }
                    for split in ("dev", "test", "all")
                },
                "aggregate": {
                    mode: {
                        split: empty_metrics
                        for split in ("dev", "test")
                    }
                    for mode in (
                        "hybrid",
                        "route_only_k3",
                        "route_hybrid_k3",
                        "route_only_k5",
                        "route_hybrid_k5",
                    )
                },
                "decision": {"statement": "默认 hybrid"},
            },
            "agent": {
                "summary": {
                    system: {
                        "combined": {
                            "count": 1,
                            "evidence_hit": 0,
                            "verified_rate": 0,
                            "partial_rate": 0,
                            "answer_score": 0,
                            "average_steps": 1,
                            "forced_finish_rate": 0,
                            "p50_ms": 1,
                            "p95_ms": 1,
                        }
                    }
                    for system in ("S1", "S2", "S3")
                },
                "significance": [],
                "refusal": {
                    "summary": {
                        system: {
                            "count": 1,
                            "correct_refusal_rate": 1,
                            "wrong_answer_rate": 0,
                        }
                        for system in ("S1", "S2", "S3")
                    }
                },
            },
            "cost": {
                "llm_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "embedding_calls": 0,
                "embedding_tokens": 0,
                "elapsed_seconds": 0,
            },
            "failures": [],
        }
        markdown = render_agent_report(report)
        for heading in (
            "摘要结论",
            "P3c-1 目录路由",
            "P3c-3 三系统对比",
            "配对 bootstrap",
            "拒答",
            "成本",
            "典型失败",
            "局限",
        ):
            self.assertIn(heading, markdown)


if __name__ == "__main__":
    unittest.main()
