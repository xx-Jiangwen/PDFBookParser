"""Backend contract tests shared by SQLite now and ES later."""

import os
import tempfile
import unittest
import uuid
from pathlib import Path
from typing import Callable

from pdfbookparser.config import Config
from pdfbookparser.retrieval.backend import QueryInput, SqliteBackend
from pdfbookparser.retrieval.es_backend import (
    ElasticsearchBackend,
    ElasticsearchTransport,
)
from pdfbookparser.retrieval.tokenizer import tokenize, tokenized_text


class BackendContract:
    backend_factory: Callable[[str], object]

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.db = str(Path(self.temporary.name) / "contract.db")
        self.backend = self.make_backend(self.db)
        self.backend.upsert_book(
            {
                "book_id": "contract-book",
                "title": "契约测试书",
                "pdf_sha256": "",
                "source_json": "/tmp/contract.json",
                "page_count": 5,
                "parser_version": "test",
                "embed_model": "contract-model",
                "indexed_at": "2026-01-01T00:00:00+00:00",
            }
        )
        self.backend.replace_nodes_and_chunks(
            "contract-book",
            [
                {
                    "node_id": "contract-book:1",
                    "book_id": "contract-book",
                    "parent_id": None,
                    "ord": 0,
                    "level": 1,
                    "title": "第一章",
                    "title_prefix": "",
                    "path": ["第一章"],
                    "page_start": 1,
                    "page_end": 3,
                    "printed_page": 1,
                    "source": "llm",
                    "is_inferred": False,
                    "chunk_count": 2,
                    "char_count": 20,
                    "fts_title_path": tokenized_text("第一章"),
                    "lead": tokenized_text("牛顿 定律 牛顿"),
                },
                {
                    "node_id": "contract-book:2",
                    "book_id": "contract-book",
                    "parent_id": "contract-book:1",
                    "ord": 0,
                    "level": 2,
                    "title": "第一节",
                    "title_prefix": "",
                    "path": ["第一章", "第一节"],
                    "page_start": 2,
                    "page_end": 2,
                    "printed_page": 2,
                    "source": "llm",
                    "is_inferred": False,
                    "chunk_count": 2,
                    "char_count": 20,
                    "fts_title_path": tokenized_text("第一章 第一节"),
                    "lead": tokenized_text("牛顿 定律"),
                },
            ],
            [
                {
                    "chunk_id": "contract-book:2:0",
                    "book_id": "contract-book",
                    "node_id": "contract-book:2",
                    "ord": 0,
                    "text": "牛顿第二定律",
                    "page_start": 2,
                    "page_end": 2,
                    "block_types": ["paragraph"],
                    "char_count": 6,
                    "fts_title_path": tokenized_text("第一章 第一节"),
                    "fts_body": tokenized_text("牛顿第二定律"),
                },
                {
                    "chunk_id": "contract-book:2:1",
                    "book_id": "contract-book",
                    "node_id": "contract-book:2",
                    "ord": 1,
                    "text": "摩擦力",
                    "page_start": 3,
                    "page_end": 3,
                    "block_types": ["paragraph"],
                    "char_count": 3,
                    "fts_title_path": tokenized_text("第一章 第一节"),
                    "fts_body": tokenized_text("摩擦力"),
                },
            ],
        )
        self.backend.upsert_vectors(
            [
                {
                    "chunk_id": "contract-book:2:0",
                    "model": "contract-model",
                    "vector": [0.0, 1.0],
                    "text_hash": "hash-a",
                },
                {
                    "chunk_id": "contract-book:2:1",
                    "model": "contract-model",
                    "vector": [1.0, 0.0],
                    "text_hash": "hash-b",
                },
            ]
        )

    def tearDown(self):
        if hasattr(self.backend, "close"):
            self.backend.close()
        self.cleanup_backend()
        self.temporary.cleanup()

    def make_backend(self, path):
        return self.backend_factory(path)

    def cleanup_backend(self):
        return None

    def filters(self):
        return {
            "book_ids": ["contract-book"],
            "scope_node_id": None,
            "min_level": None,
            "max_level": None,
            "model": "contract-model",
            "title_weight": 2.0,
            "body_weight": 1.0,
            "lead_weight": 1.0,
        }

    def test_book_node_chunk_reads(self):
        self.assertEqual(self.backend.get_book("contract-book")["title"], "契约测试书")
        self.assertEqual(len(self.backend.list_books()), 1)
        node = self.backend.get_node("contract-book:2")
        self.assertEqual(node["path"], ["第一章", "第一节"])
        children = self.backend.get_children("contract-book", "contract-book:1")
        self.assertEqual(children[0]["node_id"], "contract-book:2")
        toc = self.backend.get_toc("contract-book", max_depth=1)
        self.assertEqual(toc["nodes"][0]["children"][0]["title"], "第一节")
        neighbors = self.backend.get_chunk_neighbors("contract-book:2:0", 1)
        self.assertEqual(neighbors["after"][0]["text"], "摩擦力")
        section = self.backend.get_section_chunks("contract-book:2")
        self.assertEqual([chunk["ord"] for chunk in section], [0, 1])
        subtree = self.backend.get_section_chunks(
            "contract-book:1",
            include_descendants=True,
        )
        self.assertEqual(len(subtree), 2)

    def test_recalls_return_ordered_raw_scores(self):
        bm25 = self.backend.bm25_chunks(
            QueryInput(text="牛顿", tokens=("牛顿",)),
            self.filters(),
            10,
        )
        self.assertEqual(bm25[0].item_id, "contract-book:2:0")
        self.assertGreater(bm25[0].score, bm25[-1].score if len(bm25) > 1 else -1)
        text = "第一章"
        nodes = self.backend.bm25_nodes(
            QueryInput(text=text, tokens=tuple(tokenize(text))),
            self.filters(),
            10,
        )
        self.assertEqual(
            {node.item_id for node in nodes},
            {"contract-book:1", "contract-book:2"},
        )
        self.assertEqual(
            [node.score for node in nodes],
            sorted((node.score for node in nodes), reverse=True),
        )
        vectors = self.backend.vector_chunks([1.0, 0.0], self.filters(), 10)
        self.assertEqual(vectors[0].item_id, "contract-book:2:1")
        self.assertGreaterEqual(vectors[0].score, vectors[1].score)

    def test_long_query_with_many_missing_terms_returns_match(self):
        query = "为何牛顿第二定律在实践中必须认真完成"
        bm25 = self.backend.bm25_chunks(
            QueryInput(text=query, tokens=tuple(tokenize(query))),
            self.filters(),
            10,
        )
        self.assertIn(
            "contract-book:2:0",
            {hit.item_id for hit in bm25},
        )

    def test_scope_filter_restricts_recall_to_subtree(self):
        self.backend.replace_nodes_and_chunks(
            "contract-book",
            [
                {
                    "node_id": "contract-book:1",
                    "book_id": "contract-book",
                    "parent_id": None,
                    "ord": 0,
                    "level": 1,
                    "title": "第一章",
                    "title_prefix": "",
                    "path": ["第一章"],
                    "page_start": 1,
                    "page_end": 5,
                    "printed_page": 1,
                    "source": "test",
                    "is_inferred": False,
                    "chunk_count": 1,
                    "char_count": 6,
                    "fts_title_path": tokenized_text("第一章"),
                    "lead": tokenized_text("牛顿"),
                },
                {
                    "node_id": "contract-book:3",
                    "book_id": "contract-book",
                    "parent_id": None,
                    "ord": 1,
                    "level": 1,
                    "title": "第二章",
                    "title_prefix": "",
                    "path": ["第二章"],
                    "page_start": 6,
                    "page_end": 9,
                    "printed_page": 6,
                    "source": "test",
                    "is_inferred": False,
                    "chunk_count": 1,
                    "char_count": 6,
                    "fts_title_path": tokenized_text("第二章"),
                    "lead": tokenized_text("牛顿"),
                },
            ],
            [
                {
                    "chunk_id": "contract-book:1:0",
                    "book_id": "contract-book",
                    "node_id": "contract-book:1",
                    "ord": 0,
                    "text": "牛顿第一定律",
                    "page_start": 2,
                    "page_end": 2,
                    "block_types": ["paragraph"],
                    "char_count": 6,
                    "fts_title_path": tokenized_text("第一章"),
                    "fts_body": tokenized_text("牛顿第一定律"),
                },
                {
                    "chunk_id": "contract-book:3:0",
                    "book_id": "contract-book",
                    "node_id": "contract-book:3",
                    "ord": 0,
                    "text": "牛顿第二定律",
                    "page_start": 7,
                    "page_end": 7,
                    "block_types": ["paragraph"],
                    "char_count": 6,
                    "fts_title_path": tokenized_text("第二章"),
                    "fts_body": tokenized_text("牛顿第二定律"),
                },
            ],
        )
        filters = self.filters()
        filters["scope_node_id"] = "contract-book:1"
        chunks = self.backend.bm25_chunks(
            QueryInput(text="牛顿", tokens=("牛顿",)),
            filters,
            10,
        )
        nodes = self.backend.bm25_nodes(
            QueryInput(text="牛顿", tokens=("牛顿",)),
            filters,
            10,
        )
        self.assertEqual(
            {hit.item_id for hit in chunks},
            {"contract-book:1:0"},
        )
        self.assertEqual(
            {hit.item_id for hit in nodes},
            {"contract-book:1"},
        )

    def test_vector_reuse_metadata_and_delete(self):
        existing = self.backend.get_existing_vectors(
            "contract-book",
            "contract-model",
        )
        self.assertIn(("contract-book:2:0", "hash-a"), existing)
        self.assertTrue(
            self.backend.has_vectors("contract-model", ["contract-book"])
        )
        self.assertEqual(len(self.backend.get_books(["contract-book"])), 1)
        self.backend.delete_book("contract-book")
        self.assertIsNone(self.backend.get_book("contract-book"))


class SqliteBackendContractTest(BackendContract, unittest.TestCase):
    backend_factory = staticmethod(
        lambda path: SqliteBackend(path, create=True)
    )


class ElasticsearchBackendContractTest(BackendContract, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        url = os.environ.get("PDFBP_ES_URL", "http://127.0.0.1:9200")
        try:
            ElasticsearchTransport(url, timeout=2).request("GET", "/")
        except Exception as exc:
            raise unittest.SkipTest("Elasticsearch 不可达：%s" % exc)

    def setUp(self):
        self.prefix = "pdfbp_test_" + uuid.uuid4().hex[:12]
        self.config = Config(
            es_url=os.environ.get("PDFBP_ES_URL", "http://127.0.0.1:9200"),
            es_index_prefix=self.prefix,
            es_analyzer=os.environ.get("PDFBP_ES_ANALYZER", "auto"),
            es_timeout=5,
        )
        super().setUp()

    def make_backend(self, path):
        return ElasticsearchBackend(
            path,
            config=self.config,
            bulk_size=2,
        )

    def cleanup_backend(self):
        for suffix in ("books", "nodes", "chunks"):
            self.backend.delete_index(self.prefix + "_" + suffix)


if __name__ == "__main__":
    unittest.main()
