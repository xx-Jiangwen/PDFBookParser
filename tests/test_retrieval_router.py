"""Offline tests for zero-shot TOC routing and route_hybrid."""

import json
import tempfile
import unittest
from pathlib import Path

from pdfbookparser.config import Config
from pdfbookparser.retrieval.indexer import index_document
from pdfbookparser.retrieval.router import compact_toc, route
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
