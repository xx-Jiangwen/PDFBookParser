"""Offline tests for zero-shot TOC routing and route_hybrid."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pdfbookparser.config import Config
from pdfbookparser.llm import ModelGateway
from pdfbookparser.retrieval.agent import RetrievalAgent
from pdfbookparser.retrieval.indexer import index_document
from pdfbookparser.retrieval.router import (
    RouterCache,
    compact_toc,
    route,
    toc_fingerprint,
)
from pdfbookparser.retrieval.search import search

_FIXTURE = Path(__file__).parent / "fixtures" / "retrieval" / "synthetic.json"


class FakeTocBackend:
    def __init__(self):
        self.nodes = {
            "book:1": {
                "node_id": "book:1",
                "book_id": "book",
                "parent_id": None,
                "seq": 1,
                "ord": 0,
                "level": 1,
                "title": "第一章 力学",
                "path": ["第一章 力学"],
                "page_start": 1,
                "page_end": 20,
            },
            "book:1:1": {
                "node_id": "book:1:1",
                "book_id": "book",
                "parent_id": "book:1",
                "seq": 2,
                "ord": 0,
                "level": 2,
                "title": "牛顿定律",
                "path": ["第一章 力学", "牛顿定律"],
                "page_start": 2,
                "page_end": 8,
            },
            "book:2": {
                "node_id": "book:2",
                "book_id": "book",
                "parent_id": None,
                "seq": 3,
                "ord": 1,
                "level": 1,
                "title": "附录",
                "path": ["附录"],
                "page_start": 21,
                "page_end": 30,
            },
        }

    def get_all_nodes(self, book_ids=None):
        return self.nodes


class TocOutlineTest(unittest.TestCase):
    def test_outline_uses_title_indentation_and_no_ancestor_path(self):
        outline = compact_toc(
            FakeTocBackend(),
            "book",
            outline=True,
            include_child_count=True,
        )
        lines = outline.splitlines()
        self.assertEqual(
            lines[0],
            "book:1 | 第一章 力学 | 1-20 | children=1",
        )
        self.assertEqual(
            lines[1],
            "book:1:1 |   牛顿定律 | 2-8 | children=0",
        )
        self.assertNotIn("第一章 力学 > 牛顿定律", outline)

    def test_agent_toc_budget_and_subtree_instructions(self):
        config = Config(llm_model="fake", agent_toc_chars=1000)
        gateway = ModelGateway(config)
        agent = RetrievalAgent(
            db="unused",
            backend=FakeTocBackend(),
            gateway=gateway,
            config=config,
        )
        full = "node | root | 1-1"
        fallback = "node | root | 1-1 | children=1"
        with patch(
            "pdfbookparser.retrieval.agent.compact_toc",
            side_effect=[full * 1000, fallback],
        ):
            result = agent._toc_observation("book")
        self.assertTrue(result["truncated"])
        self.assertEqual(result["shown_depth"], 2)
        self.assertIn(
            "目录过长，只显示到第 2 层；用 get_toc(node_id=<节点>) 展开该子树",
            result["toc"],
        )
        with patch(
            "pdfbookparser.retrieval.agent.compact_toc",
            return_value=(
                "book:1:1 | 牛顿定律 | 2-8\n"
                "book:1:1:1 |   惯性 | 3-4"
            ),
        ):
            subtree = agent._toc_observation("book", node_id="book:1:1")
        self.assertFalse(subtree["truncated"])
        self.assertIn("book:1:1:1 |   惯性", subtree["toc"])


class FakeRouterGateway:
    def __init__(self, replies, target):
        self.replies = list(replies)
        self.target = target
        self.config = target
        self.prompts = []

    def _chat_json(self, messages, model, purpose, **kwargs):
        self.prompts.append(messages)
        return self.replies.pop(0)


class FakeEmbeddingGateway:
    def __init__(self, replies):
        self.replies = list(replies)
        self.config = Config(
            embedding_model="fake-embedding",
            router_min_confidence=0.35,
        )
        self.embedding_available = True
        self.calls = {"llm": 0, "vlm": 0, "embedding": 0}
        self.call_records = []

    def embed(self, texts):
        self.calls["embedding"] += 1
        return [[1.0, 0.0, 0.0] for _ in texts]

    def _chat_json(self, messages, model, purpose, **kwargs):
        self.calls["llm"] += 1
        return self.replies.pop(0)


class RouterTest(unittest.TestCase):
    def test_invalid_ids_are_corrected_by_title_or_dropped(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Config(router_cache_dir=temporary)
            gateway = FakeRouterGateway(
                [
                    {
                        "nodes": [
                            {"node_id": "附录", "reason": "标题精确纠正"},
                            {"node_id": "不存在", "reason": "非法"},
                        ],
                        "confidence": 0.9,
                    }
                ],
                config,
            )
            result = route(
                "附录是什么",
                "book",
                backend=FakeTocBackend(),
                gateway=gateway,
                config=config,
                k=3,
            )
            self.assertEqual(result.nodes[0]["node_id"], "book:2")
            self.assertEqual(result.invalid_ids, ["不存在"])
            self.assertEqual(result.corrected_ids[0]["to"], "book:2")

    def test_two_stage_route_expands_selected_branch(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Config(
                router_cache_dir=temporary,
                router_max_toc_chars=45,
            )
            gateway = FakeRouterGateway(
                [
                    {
                        "nodes": [{"node_id": "book:1", "reason": "力学"}],
                        "confidence": 0.8,
                    },
                    {
                        "nodes": [
                            {"node_id": "book:1:1", "reason": "牛顿"}
                        ],
                        "confidence": 0.9,
                    },
                ],
                config,
            )
            result = route(
                "牛顿定律",
                "book",
                backend=FakeTocBackend(),
                gateway=gateway,
                config=config,
                k=3,
            )
            self.assertTrue(result.two_stage)
            self.assertEqual(result.nodes[0]["node_id"], "book:1:1")
            self.assertEqual(len(gateway.prompts), 2)
            self.assertIn("牛顿定律", gateway.prompts[1][1]["content"])

    def test_duplicate_title_is_not_silently_corrected(self):
        backend = FakeTocBackend()
        backend.nodes["book:2"]["title"] = "小结"
        backend.nodes["book:2"]["path"] = ["小结"]
        backend.nodes["book:3"] = {
            **backend.nodes["book:2"],
            "node_id": "book:3",
            "seq": 4,
            "path": ["附录", "小结"],
        }
        with tempfile.TemporaryDirectory() as temporary:
            config = Config(router_cache_dir=temporary)
            gateway = FakeRouterGateway(
                [
                    {
                        "nodes": [{"node_id": "小结", "reason": "重名"}],
                        "confidence": 0.9,
                    }
                ],
                config,
            )
            result = route(
                "小结",
                "book",
                backend=backend,
                gateway=gateway,
                config=config,
                k=3,
            )
            self.assertEqual(result.nodes, [])
            self.assertEqual(result.invalid_ids, ["小结"])

    def test_router_uses_one_k5_cache_and_prefixes_smaller_k(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Config(router_cache_dir=temporary)
            gateway = FakeRouterGateway(
                [
                    {
                        "nodes": [
                            {"node_id": "book:1", "reason": "一"},
                            {"node_id": "book:2", "reason": "二"},
                        ],
                        "confidence": 0.9,
                    }
                ],
                config,
            )
            three = route(
                "问题",
                "book",
                backend=FakeTocBackend(),
                gateway=gateway,
                config=config,
                k=3,
            )
            one = route(
                "问题",
                "book",
                backend=FakeTocBackend(),
                gateway=gateway,
                config=config,
                k=1,
            )
            self.assertEqual(len(gateway.prompts), 1)
            self.assertEqual(
                [item["node_id"] for item in one.nodes],
                [item["node_id"] for item in three.nodes[:1]],
            )
            self.assertIn(
                "最多选择 5 个节点",
                gateway.prompts[0][0]["content"],
            )

    def test_legacy_k5_router_cache_remains_readable(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Config(router_cache_dir=temporary)
            backend = FakeTocBackend()
            compact = compact_toc(backend, "book")
            cache = RouterCache(temporary)
            key = cache.key(
                config.llm_model,
                "问题",
                toc_fingerprint(compact),
                prompt_version="p3c-router-v1:k5",
            )
            cache.put(
                key,
                {
                    "nodes": [{"node_id": "book:1", "reason": "旧缓存"}],
                    "confidence": 0.8,
                },
            )
            gateway = FakeRouterGateway([], config)
            result = route(
                "问题",
                "book",
                backend=backend,
                gateway=gateway,
                config=config,
                k=3,
            )
            self.assertEqual(result.nodes[0]["node_id"], "book:1")
            self.assertEqual(gateway.prompts, [])

    def test_second_stage_failure_falls_back_to_first_branch(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Config(
                router_cache_dir=temporary,
                router_max_toc_chars=45,
            )
            gateway = FakeRouterGateway(
                [
                    {
                        "nodes": [{"node_id": "book:1", "reason": "力学"}],
                        "confidence": 0.8,
                    },
                    {
                        "nodes": [{"node_id": "bad", "reason": "非法"}],
                        "confidence": 0.9,
                    },
                ],
                config,
            )
            result = route(
                "牛顿定律",
                "book",
                backend=FakeTocBackend(),
                gateway=gateway,
                config=config,
                k=3,
            )
            self.assertEqual(result.nodes[0]["node_id"], "book:1")
            self.assertAlmostEqual(result.confidence, 0.8)
            self.assertTrue(
                any("第一阶段分支" in warning for warning in result.warnings)
            )

    def test_all_invalid_returns_empty_and_falls_back(self):
        with tempfile.TemporaryDirectory() as temporary:
            db = str(Path(temporary) / "library.db")
            document = json.loads(_FIXTURE.read_text(encoding="utf-8"))
            index_document(
                document,
                source_json=str(_FIXTURE),
                db_path=db,
                book_id="synthetic",
                no_embed=True,
            )
            gateway = FakeEmbeddingGateway(
                [
                    {
                        "nodes": [{"node_id": "bad", "reason": "bad"}],
                        "confidence": 0.9,
                    }
                ]
            )
            gateway.config.router_cache_dir = str(
                Path(temporary) / "router-cache"
            )
            result = search(
                db,
                "牛顿定律",
                mode="route_only",
                book_ids=["synthetic"],
                gateway=gateway,
            )
            self.assertEqual(result["mode_resolved"], "hybrid")
            self.assertTrue(result["hits"])
            self.assertTrue(
                any("回退" in warning for warning in result["warnings"])
            )

    def test_route_modes_without_gateway_or_book_are_hybrid(self):
        with tempfile.TemporaryDirectory() as temporary:
            db = str(Path(temporary) / "library.db")
            document = json.loads(_FIXTURE.read_text(encoding="utf-8"))
            index_document(
                document,
                source_json=str(_FIXTURE),
                db_path=db,
                book_id="synthetic",
                no_embed=True,
            )
            for mode in ("route_hybrid", "route_only"):
                with self.subTest(mode=mode):
                    result = search(
                        db,
                        "牛顿",
                        mode=mode,
                        book_ids=["synthetic"],
                    )
                    self.assertEqual(result["mode"], mode)
                    self.assertEqual(result["mode_resolved"], "hybrid")
                    self.assertTrue(result["hits"])

    def test_route_hybrid_drops_nested_routed_nodes(self):
        with tempfile.TemporaryDirectory() as temporary:
            db = str(Path(temporary) / "library.db")
            document = json.loads(_FIXTURE.read_text(encoding="utf-8"))
            index_document(
                document,
                source_json=str(_FIXTURE),
                db_path=db,
                book_id="synthetic",
                no_embed=True,
            )
            gateway = FakeEmbeddingGateway(
                [
                    {
                        "nodes": [
                            {"node_id": "synthetic:1", "reason": "父节点"},
                            {"node_id": "synthetic:2", "reason": "子节点"},
                        ],
                        "confidence": 0.9,
                    }
                ]
            )
            gateway.config.router_cache_dir = str(
                Path(temporary) / "router-cache"
            )
            result = search(
                db,
                "牛顿定律",
                mode="route_hybrid",
                book_ids=["synthetic"],
                gateway=gateway,
            )
            self.assertIn(
                "synthetic:2",
                result["route"]["dropped_nested_nodes"],
            )

    def test_compact_toc_subtree_uses_parent_links(self):
        compact = compact_toc(
            FakeTocBackend(),
            "book",
            node_id="book:1",
        )
        self.assertIn("book:1:1", compact)
        self.assertNotIn("book:2", compact)


if __name__ == "__main__":
    unittest.main()
