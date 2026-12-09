"""Offline tests for synthetic retrieval evaluation."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pdfbookparser.config import Config
from pdfbookparser.llm import extract_json
from pdfbookparser.retrieval.indexer import index_document
from pdfbookparser.retrieval.store import connect_database
from pdfbookparser.retrieval_evaluation import (
    PromptCache,
    _rule_status,
    _validation_map,
    _dataset_questions,
    aggregate_metrics,
    bootstrap_pair,
    collect_book_chunks,
    evaluate_rankings,
    generate_dataset,
    index_fingerprint,
    question_overlap,
    render_retrieval_report,
    review_dataset,
    run_evaluation,
    sample_chunks_by_chapter,
    stable_split,
)

_FIXTURE = Path(__file__).parent / "fixtures" / "retrieval" / "synthetic.json"
_EVAL_FIXTURE = (
    Path(__file__).parent
    / "fixtures"
    / "retrieval_eval"
    / "synthetic.json"
)


def _chunk(chunk_id, node_id, chapter_id, node, text):
    return {
        "chunk_id": chunk_id,
        "node_id": node_id,
        "chapter_id": chapter_id,
        "node": node,
        "text": text,
        "char_count": len(text),
        "block_types": ["paragraph"],
        "page_start": 3,
        "page_end": 3,
        "path": ["第一章", node],
        "printed_page": 2,
    }


class RetrievalEvaluationSampleTest(unittest.TestCase):
    def test_sampling_is_deterministic_stratified_and_two_per_node(self):
        chunks = []
        for chapter_index, count in enumerate((10, 5, 2), 1):
            chapter_id = "c%d" % chapter_index
            for index in range(count):
                node_index = index // 3
                node_id = "n%d_%d" % (chapter_index, node_index)
                chunks.append(
                    _chunk(
                        "chunk-%d-%d" % (chapter_index, index),
                        node_id,
                        chapter_id,
                        "node%d" % node_index,
                        "足够长的正文" * 30,
                    )
                )
        first = sample_chunks_by_chapter(chunks, 9, 20261209)
        second = sample_chunks_by_chapter(chunks, 9, 20261209)
        self.assertEqual(
            [item["chunk_id"] for item in first],
            [item["chunk_id"] for item in second],
        )
        self.assertEqual(len(first), 9)
        per_node = {}
        for item in first:
            per_node[item["node_id"]] = per_node.get(item["node_id"], 0) + 1
        self.assertTrue(all(count <= 2 for count in per_node.values()))
        chapters = [item["chapter_id"] for item in first]
        self.assertGreater(chapters.count("c1"), chapters.count("c3"))
        self.assertEqual(
            len(sample_chunks_by_chapter(chunks, len(chunks), 20261209)),
            len(chunks),
        )

    def test_overlap_and_rule_filters(self):
        self.assertGreater(question_overlap("牛顿第二定律", "牛顿第二定律内容"), 0.5)
        chunk = {"path": ["第一章 力学"], "text": "牛顿第二定律说明力与加速度的关系。"}
        seen = set()
        self.assertEqual(
            _rule_status({"type": "natural", "text": "如图这个关系是什么"}, chunk, seen),
            "rule",
        )
        self.assertEqual(
            _rule_status({"type": "keyword", "text": "牛顿定律"}, chunk, seen),
            None,
        )
        self.assertEqual(
            _rule_status({"type": "keyword", "text": "牛顿定律"}, chunk, seen),
            "duplicate",
        )
        numbered = {"path": ["第一章 力学", "1. 牛顿定律"], "text": chunk["text"]}
        self.assertEqual(
            _rule_status(
                {"type": "natural", "text": "牛顿定律说明了什么"},
                numbered,
                set(),
            ),
            "rule",
        )


class FakeGenerationGateway:
    def __init__(self):
        self.config = Config(
            llm_model="fake-model",
            embedding_model="fake-embedding",
        )
        self.calls = {"llm": 0, "vlm": 0, "embedding": 0}
        self.call_records = []

    def _chat_json(self, messages, model, purpose, **kwargs):
        self.calls["llm"] += 1
        self.call_records.append(
            {
                "purpose": purpose,
                "channel": "llm",
                "prompt": messages,
                "response": "{}",
                "usage": {"total_tokens": 10},
                "cache_hit": False,
            }
        )
        if purpose == "检索评测问题生成":
            return {
                "questions": [
                    {"type": "keyword", "text": "牛顿定律"},
                    {"type": "natural", "text": "如图这个关系是什么"},
                    {
                        "type": "paraphrase",
                        "text": "物体运动改变与作用力之间有怎样的联系",
                    },
                ]
            }
        return {
            "results": [
                {
                    "index": 0,
                    "answerable": True,
                    "self_contained": True,
                    "specific": 3,
                },
                {
                    "index": 1,
                    "answerable": True,
                    "self_contained": True,
                    "specific": 3,
                },
                {
                    "index": 2,
                    "answerable": True,
                    "self_contained": True,
                    "specific": 1,
                },
            ]
        }


class FakeBackend:
    def __init__(self):
        fixture = json.loads(_EVAL_FIXTURE.read_text(encoding="utf-8"))
        self.nodes = fixture["nodes"]
        self.chunks = fixture["chunks"]

    def get_all_nodes(self, book_ids=None):
        return self.nodes

    def get_section_chunks(self, node_id, include_descendants=False):
        return self.chunks.get(node_id, [])


class DatasetGenerationTest(unittest.TestCase):
    def test_json_fences_extra_text_and_missing_fields(self):
        fenced = "模型说明：\n```json\n{\"questions\":[]}\n```\n以上为结果。"
        self.assertEqual(extract_json(fenced), {"questions": []})
        parsed = {
            "results": [
                {
                    "index": 0,
                    "answerable": True,
                    "self_contained": True,
                    "specific": 2,
                },
                {"index": 1, "answerable": True},
                {"index": "invalid"},
            ]
        }
        mapped = _validation_map(parsed, 3)
        self.assertIn(0, mapped)
        self.assertIn(1, mapped)
        self.assertNotIn(2, mapped)
        self.assertEqual(_validation_map({"results": None}, 3), {})

    def test_generation_filters_and_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            backend = FakeBackend()
            gateway = FakeGenerationGateway()
            output = str(Path(temporary) / "book.qa.json")
            cache = str(Path(temporary) / "cache")
            dataset = generate_dataset(
                backend=backend,
                backend_name="fake",
                gateway=gateway,
                config=gateway.config,
                book_id="book",
                target_chunks=1,
                seed=1,
                cache_dir=cache,
                out_path=output,
            )
            self.assertEqual(dataset["stats"]["sampled_chunks"], 1)
            self.assertEqual(dataset["stats"]["generated"], 3)
            self.assertEqual(dataset["stats"]["kept"], 1)
            self.assertEqual(dataset["stats"]["dropped_by"]["rule"], 1)
            self.assertEqual(dataset["stats"]["dropped_by"]["too_generic"], 1)
            self.assertTrue(Path(output).exists())
            self.assertTrue(Path(output).with_suffix(".llm_calls.jsonl").exists())
            cached_records = [
                json.loads(path.read_text(encoding="utf-8"))
                for path in Path(cache).glob("*.json")
            ]
            self.assertEqual(
                [item["usage"]["total_tokens"] for item in cached_records],
                [10, 10],
            )
            first_calls = gateway.calls["llm"]
            gateway.calls["llm"] = 0
            second = generate_dataset(
                backend=backend,
                backend_name="fake",
                gateway=gateway,
                config=gateway.config,
                book_id="book",
                target_chunks=1,
                seed=1,
                cache_dir=cache,
                out_path=str(Path(temporary) / "second.json"),
            )
            self.assertEqual(gateway.calls["llm"], 0)
            self.assertEqual(second["stats"]["cache_hits"], 2)
            self.assertGreater(first_calls, 0)

    def test_sampling_eligibility_excludes_short_and_table_chunks(self):
        backend = FakeBackend()
        backend.chunks["book:2"].extend(
            [
                {
                    "chunk_id": "book:2:medium",
                    "node_id": "book:2",
                    "text": "中等长度正文" * 10,
                    "char_count": 80,
                    "block_types": ["paragraph"],
                    "page_start": 3,
                    "page_end": 3,
                },
                {
                    "chunk_id": "book:2:short",
                    "node_id": "book:2",
                    "text": "太短",
                    "char_count": 2,
                    "block_types": ["paragraph"],
                    "page_start": 3,
                    "page_end": 3,
                },
                {
                    "chunk_id": "book:2:table",
                    "node_id": "book:2",
                    "text": "表格" * 100,
                    "char_count": 200,
                    "block_types": ["table"],
                    "page_start": 4,
                    "page_end": 4,
                },
            ]
        )
        _chunks, eligible = collect_book_chunks(backend, "book")
        self.assertEqual(
            [item["chunk_id"] for item in eligible],
            ["book:2:0"],
        )
        _chunks, relaxed = collect_book_chunks(
            backend,
            "book",
            min_chunk_chars=60,
        )
        self.assertEqual(
            [item["chunk_id"] for item in relaxed],
            ["book:2:0", "book:2:medium"],
        )

    def test_failed_generation_is_not_reused_from_cache(self):
        class BrokenGateway(FakeGenerationGateway):
            def _chat_json(self, messages, model, purpose, **kwargs):
                self.calls["llm"] += 1
                self.call_records.append(
                    {
                        "purpose": purpose,
                        "channel": "llm",
                        "prompt": messages,
                        "response": None,
                        "usage": None,
                        "error": (
                            "HTTP 403 AllocationQuota.FreeTierOnly"
                        ),
                    }
                )
                return None

        with tempfile.TemporaryDirectory() as temporary:
            gateway = BrokenGateway()
            options = {
                "backend": FakeBackend(),
                "backend_name": "fake",
                "gateway": gateway,
                "config": gateway.config,
                "book_id": "book",
                "target_chunks": 1,
                "seed": 1,
                "cache_dir": str(Path(temporary) / "cache"),
                "out_path": str(Path(temporary) / "book.qa.json"),
            }
            first = generate_dataset(**options)
            second = generate_dataset(**options)
            self.assertEqual(first["stats"]["kept"], 0)
            self.assertTrue(first["stats"]["incomplete"])
            self.assertEqual(
                first["stats"]["incomplete_reason"],
                "AllocationQuota.FreeTierOnly",
            )
            self.assertEqual(list(Path(options["cache_dir"]).glob("*.json")), [])
            self.assertEqual(second["stats"]["cache_hits"], 0)
            self.assertEqual(gateway.calls["llm"], 2)

    def test_null_cache_entry_is_retried_and_replaced(self):
        with tempfile.TemporaryDirectory() as temporary:
            gateway = FakeGenerationGateway()
            cache = PromptCache(temporary, gateway)
            messages = [{"role": "user", "content": "合成提示词"}]
            path = cache.directory / (cache.key("fake-model", messages) + ".json")
            path.write_text('{"parsed": null}\n', encoding="utf-8")
            parsed, record = cache.get_or_create(
                model="fake-model",
                messages=messages,
                purpose="检索评测问题生成",
            )
            self.assertIsInstance(parsed, dict)
            self.assertFalse(record["cache_hit"])
            self.assertIsNotNone(
                json.loads(path.read_text(encoding="utf-8"))["parsed"]
            )

    def test_unparsable_schema_is_not_cached(self):
        class InvalidGateway(FakeGenerationGateway):
            def _chat_json(self, messages, model, purpose, **kwargs):
                self.calls["llm"] += 1
                return {"unexpected": True}

        with tempfile.TemporaryDirectory() as temporary:
            gateway = InvalidGateway()
            cache = PromptCache(temporary, gateway)
            parsed, _record = cache.get_or_create(
                model="fake-model",
                messages=[{"role": "user", "content": "合成提示词"}],
                purpose="检索评测问题生成",
            )
            self.assertEqual(parsed, {"unexpected": True})
            self.assertEqual(list(cache.directory.glob("*.json")), [])

    def test_resume_preserves_questions_when_model_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            gateway = FakeGenerationGateway()
            output = str(Path(temporary) / "book.qa.json")
            options = {
                "backend": FakeBackend(),
                "backend_name": "fake",
                "gateway": gateway,
                "config": gateway.config,
                "book_id": "book",
                "target_chunks": 1,
                "seed": 1,
                "cache_dir": str(Path(temporary) / "cache"),
                "out_path": output,
            }
            first = generate_dataset(**options)
            self.assertEqual(first["stats"]["kept"], 1)
            gateway.config.llm_model = "new-model"
            gateway.calls["llm"] = 0
            resumed = generate_dataset(**options)
            self.assertEqual(gateway.calls["llm"], 0)
            self.assertEqual(resumed["stats"]["resumed_questions"], 1)
            self.assertEqual(
                resumed["questions"][0]["generation_model"],
                "fake-model",
            )
            self.assertEqual(resumed["generation_model"], "new-model")
            self.assertEqual(
                resumed["generation_models"],
                ["fake-model"],
            )

    def test_review_is_stratified_and_reports_acceptance(self):
        dataset = {
            "book_id": "book",
            "questions": [
                {
                    "qid": "q%d" % index,
                    "type": qtype,
                    "text": "问题%d" % index,
                    "gold": {
                        "path": ["第一章"],
                        "page_start": 1,
                        "page_end": 1,
                        "toc_page_start": 1,
                    },
                    "specific": 2,
                    "overlap": 0.2,
                    "status": "accepted" if index == 0 else "auto",
                }
                for index, qtype in enumerate(
                    ["keyword", "natural", "paraphrase"] * 2
                )
            ],
        }
        markdown, summary = review_dataset(dataset, sample=3, seed=1)
        self.assertEqual(summary["accepted"], 1)
        self.assertEqual(summary["auto"], 5)
        self.assertIn("逐题核对", markdown)
        self.assertIn("## q", markdown)


class MetricsTest(unittest.TestCase):
    def test_section_page_block_and_near_miss(self):
        hierarchy = {
            "g": {"node_id": "g", "parent_id": "p"},
            "p": {"node_id": "p", "parent_id": None},
            "s": {"node_id": "s", "parent_id": "p"},
            "c": {"node_id": "c", "parent_id": "g"},
        }
        question = {
            "gold": {
                "node_id": "g",
                "chunk_id": "gold",
                "page_start": 5,
                "page_end": 5,
            }
        }
        hits = [
            {
                "chunk": {"chunk_id": "other", "page_start": 9, "page_end": 9},
                "location": {"node_id": "s"},
            },
            {
                "chunk": {"chunk_id": "gold", "page_start": 4, "page_end": 4},
                "location": {"node_id": "g"},
            },
            {
                "chunk": {"chunk_id": "again", "page_start": 8, "page_end": 8},
                "location": {"node_id": "g"},
            },
        ]
        metrics = evaluate_rankings(question, hits, hierarchy=hierarchy)
        self.assertEqual(metrics["section_rank"], 2)
        self.assertTrue(metrics["section_recall"]["recall@3"])
        self.assertFalse(metrics["page_recall"]["recall@1"])
        self.assertTrue(metrics["page_recall"]["recall@3"])
        self.assertEqual(metrics["block_rank"], 2)
        self.assertAlmostEqual(metrics["mrr@10"], 0.5)
        self.assertAlmostEqual(metrics["ndcg@3"], 1 / math.log2(3))
        self.assertFalse(metrics["near_miss@3"])
        self.assertTrue(metrics["ancestor_hit@3"])
        self.assertTrue(metrics["chapter_hit@3"])
        near = evaluate_rankings(
            question,
            [hits[0]],
            hierarchy=hierarchy,
        )
        self.assertTrue(near["near_miss@3"])
        self.assertFalse(near["ancestor_hit@3"])
        self.assertTrue(near["chapter_hit@3"])
        self.assertEqual(
            stable_split("same-chunk"),
            stable_split("same-chunk"),
        )

    def test_aggregate_bootstrap_and_report_sections(self):
        rows = [
            {
                "metrics": {
                    "section_recall": {
                        "recall@1": True,
                        "recall@3": True,
                        "recall@5": True,
                        "recall@10": True,
                    },
                    "page_recall": {"recall@1": True, "recall@3": True},
                    "block_rank": 1,
                    "mrr@10": 1.0,
                    "ndcg@3": 1.0,
                    "near_miss@3": False,
                }
            },
            {
                "metrics": {
                    "section_recall": {
                        "recall@1": False,
                        "recall@3": False,
                        "recall@5": False,
                        "recall@10": False,
                    },
                    "page_recall": {"recall@1": False, "recall@3": False},
                    "block_rank": None,
                    "mrr@10": 0.0,
                    "ndcg@3": 0.0,
                    "near_miss@3": True,
                }
            },
        ]
        aggregate = aggregate_metrics(rows)
        self.assertEqual(aggregate["section"]["recall@3"], 0.5)
        bootstrap = bootstrap_pair([0, 0], [0, 0], seed=1, iterations=100)
        self.assertLessEqual(bootstrap["ci95"][0], 0)
        self.assertGreaterEqual(bootstrap["ci95"][1], 0)
        report = {
            "datasets": [{"has_unreviewed": True, "questions": 2}],
            "main": [
                {
                    "name": "sqlite:hybrid",
                    "section": {
                        "recall@1": 0.5,
                        "recall@3": 0.5,
                        "recall@5": 0.5,
                        "recall@10": 0.5,
                    },
                    "page": {"recall@1": 0.5, "recall@3": 0.5},
                    "block": {"recall@1": 0.5, "recall@3": 0.5},
                    "mrr@10": 0.5,
                    "ndcg@3": 0.5,
                    "near_miss@3": 0.5,
                }
            ],
            "by_book": {
                "sqlite:hybrid": {
                    "book": aggregate,
                }
            },
            "significance": [
                {
                    "backend": "sqlite",
                    "comparison": "hybrid vs bm25",
                    "metric": "recall@3",
                    "diff": 0.0,
                    "ci95": [0.0, 0.0],
                    "left_only": 0,
                    "right_only": 0,
                    "significant": False,
                }
            ],
            "groups": {},
            "ablations": {},
            "backend_equivalence": {},
            "judge": {},
            "cost": {
                "embedding_calls": 0,
                "embedding_tokens": 0,
                "elapsed_seconds": 0.1,
            },
            "latency": {
                "p50_ms": 1,
                "p95_ms": 2,
                "by_run": {"sqlite:hybrid": {"p50_ms": 1, "p95_ms": 2}},
            },
        }
        markdown = render_retrieval_report(report)
        for heading in (
            "摘要结论",
            "主表",
            "分书结果",
            "显著性",
            "后端对等性",
            "成本与耗时",
        ):
            self.assertIn(heading, markdown)
        for heading in ("### 节命中", "### 页命中", "### 严格块命中"):
            self.assertIn(heading, markdown)
        self.assertIn("差异不显著", markdown)
        self.assertIn("sqlite:hybrid", markdown)

    def test_rejected_questions_are_excluded(self):
        dataset = {
            "questions": [
                {"qid": "a", "status": "accepted"},
                {"qid": "r", "status": "rejected"},
                {"qid": "u", "status": "auto"},
            ]
        }
        reviewed, _ = _dataset_questions(dataset, include_unreviewed=False)
        self.assertEqual([item["qid"] for item in reviewed], ["a"])
        all_items, has_auto = _dataset_questions(dataset, include_unreviewed=True)
        self.assertEqual([item["qid"] for item in all_items], ["a", "u"])
        self.assertTrue(has_auto)

    def test_index_fingerprint_mismatch_fails_before_search(self):
        backend = FakeBackend()
        chunks, _ = collect_book_chunks(backend, "book")
        dataset = {
            "book_id": "book",
            "index_fingerprint": "wrong",
            "questions": [],
        }
        gateway = FakeGenerationGateway()
        with self.assertRaisesRegex(ValueError, "指纹不一致"):
            run_evaluation(
                [dataset],
                backends={"fake": backend},
                gateway=gateway,
                modes=["bm25"],
                include_unreviewed=True,
                ablation=False,
                judge_failures=False,
                judge_cap=0,
                seed=1,
                bootstrap_iterations=10,
                output_dir="/tmp/unused-retrieval-eval",
                cache_dir="/tmp/unused-retrieval-cache",
            )
        self.assertNotEqual(index_fingerprint(chunks), "wrong")

    def test_incomplete_dataset_is_excluded_from_comparisons(self):
        backend = FakeBackend()
        chunks, _ = collect_book_chunks(backend, "book")
        fingerprint = index_fingerprint(chunks)
        base_question = {
            "type": "natural",
            "text": "加速度与什么有关",
            "overlap": 0.1,
            "status": "accepted",
            "gold": {
                "chunk_id": "book:2:0",
                "node_id": "book:2",
                "path": ["第一章", "第一节"],
                "page_start": 3,
                "page_end": 3,
            },
        }
        complete = {
            "book_id": "book",
            "index_fingerprint": fingerprint,
            "questions": [{**base_question, "qid": "book:q0001"}],
        }
        incomplete = {
            "book_id": "book",
            "index_fingerprint": fingerprint,
            "stats": {
                "incomplete": True,
                "incomplete_reason": "AllocationQuota.FreeTierOnly",
            },
            "questions": [{**base_question, "qid": "book:q9999"}],
        }
        hit = {
            "rank": 1,
            "score": 1.0,
            "book": {"book_id": "book", "title": "Book"},
            "chunk": {
                "chunk_id": "book:2:0",
                "text": "合成正文",
                "page_start": 3,
                "page_end": 3,
            },
            "location": {
                "node_id": "book:2",
                "title": "第一节",
                "level": 2,
                "breadcrumb": "第一章 > 第一节",
            },
            "match": {"ranks": {"bm25": 1}, "terms": []},
        }
        searched = []

        def fake_search(*args, **kwargs):
            searched.append(kwargs["book_ids"])
            return {"hits": [hit], "took_ms": 1}

        with tempfile.TemporaryDirectory() as temporary:
            with patch(
                "pdfbookparser.retrieval_evaluation.search",
                side_effect=fake_search,
            ):
                report = run_evaluation(
                    [complete, incomplete],
                    backends={"fake": backend},
                    gateway=FakeGenerationGateway(),
                    modes=["bm25"],
                    include_unreviewed=True,
                    ablation=False,
                    judge_failures=False,
                    judge_cap=0,
                    seed=1,
                    bootstrap_iterations=10,
                    output_dir=temporary,
                    cache_dir=str(Path(temporary) / "cache"),
                )
            markdown = (Path(temporary) / "report.md").read_text(
                encoding="utf-8"
            )
        self.assertEqual(len(searched), 1)
        self.assertFalse(report["datasets"][1]["included_in_comparison"])
        self.assertIn("未纳入主表", markdown)
        self.assertIn("AllocationQuota.FreeTierOnly", markdown)

    def test_judge_cache_and_cap(self):
        class JudgeGateway(FakeGenerationGateway):
            def _chat_json(self, messages, model, purpose, **kwargs):
                self.calls["llm"] += 1
                self.call_records.append(
                    {
                        "purpose": purpose,
                        "channel": "llm",
                        "prompt": messages,
                        "response": "{\"answers_question\":true}",
                        "usage": {"total_tokens": 8},
                    }
                )
                return {
                    "answers_question": True,
                    "reason": "片段可以回答问题",
                }

        backend = FakeBackend()
        chunks, _ = collect_book_chunks(backend, "book")
        questions = []
        for index in range(2):
            questions.append(
                {
                    "qid": "book:q%04d" % index,
                    "type": "natural",
                    "text": "问题%d" % index,
                    "overlap": 0.1,
                    "status": "auto",
                    "gold": {
                        "chunk_id": "book:2:0",
                        "node_id": "book:2",
                        "path": ["第一章", "第一节"],
                        "page_start": 3,
                        "page_end": 3,
                    },
                }
            )
        dataset = {
            "book_id": "book",
            "index_fingerprint": index_fingerprint(chunks),
            "questions": questions,
        }
        hits = [
            {
                "rank": 1,
                "score": 0.1,
                "book": {"book_id": "book", "title": "Book"},
                "chunk": {
                    "chunk_id": "wrong:0",
                    "text": "错误片段",
                    "page_start": 20,
                    "page_end": 20,
                },
                "location": {
                    "node_id": "book:1",
                    "title": "第一章",
                    "level": 1,
                    "breadcrumb": "第一章",
                },
                "match": {"ranks": {"bm25": 1}, "terms": []},
            }
        ]
        fake_search = lambda *args, **kwargs: {
            "hits": hits,
            "took_ms": 1,
        }
        gateway = JudgeGateway()
        with tempfile.TemporaryDirectory() as temporary:
            with patch(
                "pdfbookparser.retrieval_evaluation.search",
                side_effect=fake_search,
            ):
                result = run_evaluation(
                    [dataset],
                    backends={"fake": backend},
                    gateway=gateway,
                    modes=["bm25", "hybrid_hier"],
                    include_unreviewed=True,
                    ablation=False,
                    judge_failures=True,
                    judge_cap=1,
                    seed=1,
                    bootstrap_iterations=10,
                    output_dir=temporary,
                    cache_dir=str(Path(temporary) / "cache"),
                )
            self.assertEqual(
                result["judge"]["fake:bm25"]["loose_recall@3"],
                0.5,
            )
            self.assertEqual(
                result["judge"]["fake:hybrid_hier"]["judge_calls"],
                1,
            )
            self.assertEqual(
                result["judge"]["fake:bm25"]["judge_calls"],
                1,
            )
            calls = (Path(temporary) / "llm_calls.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertEqual(len(calls), 2)

        class UnavailableGateway(FakeGenerationGateway):
            def _chat_json(self, messages, model, purpose, **kwargs):
                self.calls["llm"] += 1
                self.call_records.append(
                    {
                        "purpose": purpose,
                        "channel": "llm",
                        "prompt": messages,
                        "response": None,
                        "usage": None,
                        "error": "HTTP 403 AllocationQuota.FreeTierOnly",
                    }
                )
                return None

        unavailable = UnavailableGateway()
        with tempfile.TemporaryDirectory() as temporary:
            with patch(
                "pdfbookparser.retrieval_evaluation.search",
                side_effect=fake_search,
            ):
                result = run_evaluation(
                    [dataset],
                    backends={"fake": backend},
                    gateway=unavailable,
                    modes=["bm25", "hybrid_hier"],
                    include_unreviewed=True,
                    ablation=False,
                    judge_failures=True,
                    judge_cap=150,
                    seed=1,
                    bootstrap_iterations=10,
                    output_dir=temporary,
                    cache_dir=str(Path(temporary) / "cache"),
                )
            self.assertEqual(unavailable.calls["llm"], 1)
            self.assertEqual(
                result["judge"]["fake:bm25"]["loose_status"],
                "not_computed",
            )
            self.assertIsNone(
                result["judge"]["fake:bm25"]["loose_recall@3"]
            )
            self.assertEqual(
                result["judge"]["fake:bm25"]["reason"],
                "AllocationQuota.FreeTierOnly",
            )
            self.assertEqual(
                list((Path(temporary) / "cache").glob("*.json")),
                [],
            )


if __name__ == "__main__":
    unittest.main()
