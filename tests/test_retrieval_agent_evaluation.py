"""Offline tests for P3c evaluation protocol and report rendering."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pdfbookparser.config import Config
from pdfbookparser.retrieval.router import (
    RouterCache,
    compact_toc,
    toc_fingerprint,
)
from pdfbookparser.retrieval_agent_evaluation import (
    _write_partial_report,
    estimate_evaluation_tokens,
    prompt_cache_models,
    render_agent_report,
    run_agent_evaluation,
    stable_sample,
    stable_split_sample,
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


class EstimateBackend:
    def __init__(self):
        self.nodes = {
            "book:1": {
                "node_id": "book:1",
                "book_id": "book",
                "parent_id": None,
                "seq": 1,
                "ord": 0,
                "level": 1,
                "title": "第一章",
                "path": ["第一章"],
                "page_start": 1,
                "page_end": 10,
            }
        }

    def get_all_nodes(self, book_ids=None):
        return self.nodes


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

    def test_split_sample_is_deterministic_and_cache_aware(self):
        questions = [
            {
                **_question(
                    "q%d" % index,
                    "chunk-%d" % index,
                ),
                "text": "问题%d" % index,
                "gold_text": "参考文本" * 50,
            }
            for index in range(100)
        ]
        dataset = {"book_id": "book", "questions": questions}
        with TemporaryDirectory() as temporary:
            config = Config(
                llm_model="fake",
                router_cache_dir=str(Path(temporary) / "route"),
                agent_max_tokens=1000,
            )
            backend = EstimateBackend()
            first = estimate_evaluation_tokens(
                [dataset],
                backend=backend,
                config=config,
                model="fake",
                route_dev_sample=30,
                route_test_sample=40,
                sample=20,
                refusal_sample=10,
                cache_dir=str(Path(temporary) / "prompt"),
            )
            selected = stable_split_sample(
                questions,
                30,
                "dev",
            )[0]
            compact = compact_toc(backend, "book")
            cache = RouterCache(config.router_cache_dir)
            cache.put(
                cache.key(
                    "fake",
                    selected["text"],
                    toc_fingerprint(compact),
                ),
                {
                    "nodes": [{"node_id": "book:1"}],
                    "confidence": 0.9,
                },
            )
            second = estimate_evaluation_tokens(
                [dataset],
                backend=backend,
                config=config,
                model="fake",
                route_dev_sample=30,
                route_test_sample=40,
                sample=20,
                refusal_sample=10,
                cache_dir=str(Path(temporary) / "prompt"),
            )
            skipped = estimate_evaluation_tokens(
                [dataset],
                backend=backend,
                config=config,
                model="fake",
                route_dev_sample=30,
                route_test_sample=40,
                sample=20,
                refusal_sample=10,
                cache_dir=str(Path(temporary) / "prompt"),
                skip_route_eval=True,
            )
            self.assertEqual(first["route_cache_hits"], 0)
            self.assertGreater(second["route_cache_hits"], 0)
            self.assertLess(
                second["estimated_new_tokens"],
                first["estimated_new_tokens"],
            )
            self.assertLess(
                skipped["route_questions"],
                first["route_questions"],
            )

    def test_dry_run_makes_no_gateway_calls_or_output(self):
        questions = [
            {
                **_question("q%d" % index, "chunk-%d" % index),
                "text": "问题%d" % index,
                "gold_text": "参考文本" * 30,
            }
            for index in range(20)
        ]
        dataset = {"book_id": "book", "questions": questions}

        class NoCallGateway:
            def __getattr__(self, name):
                raise AssertionError("dry-run called gateway.%s" % name)

        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "report"
            config = Config(
                llm_model="fake",
                router_cache_dir=str(Path(temporary) / "route"),
                agent_max_tokens=1000,
            )
            result = run_agent_evaluation(
                [dataset],
                backend=EstimateBackend(),
                gateway=NoCallGateway(),
                config=config,
                db="unused",
                sample=20,
                output_dir=str(output),
                cache_dir=str(Path(temporary) / "prompt"),
                seed=1,
                bootstrap_iterations=1,
                route_dev_sample=10,
                route_test_sample=10,
                refusal_sample=10,
                max_tokens=100000,
                dry_run=True,
                allow_over_estimate=True,
            )
            self.assertTrue(result["dry_run"])
            self.assertTrue(result["allow_over_estimate"])
            self.assertFalse(output.exists())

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

    def test_prompt_cache_counts_are_scoped_by_model(self):
        with TemporaryDirectory() as temporary:
            Path(temporary, "one.json").write_text(
                '{"model":"model-a","parsed":{}}\n',
                encoding="utf-8",
            )
            Path(temporary, "two.json").write_text(
                '{"model":"model-b","parsed":{}}\n',
                encoding="utf-8",
            )
            self.assertEqual(
                prompt_cache_models(temporary),
                {"model-a": 1, "model-b": 1},
            )

    def test_partial_report_is_written_on_quota_stop(self):
        with TemporaryDirectory() as temporary:
            path = _write_partial_report(
                temporary,
                model="fake",
                stage="routing",
                token_estimate={"estimated_new_tokens": 100},
                call_records=[],
                reason="HTTP 403",
            )
            self.assertIn("PARTIAL", Path(path).read_text(encoding="utf-8"))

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
            "agent_max_tokens": 12000,
            "agent_finish_evidence_chars": 6000,
            "question_count": 40,
            "tools_probe": {"native_tools_supported": False},
            "token_estimate": {
                "estimated_new_tokens": 100,
                "total_cached_tokens": 20,
                "route_cache_hits": 2,
            },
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
                "decision": {
                    "selected_k": 3,
                    "statement": "默认 hybrid",
                },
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
                            "mean_compressions": 0,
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
