"""Offline tests for tokenization, chunking, indexing and retrieval."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pdfbookparser.config import Config
from pdfbookparser.cli import build_retrieval_parser
from pdfbookparser.retrieval.chunker import chunk_node_content
from pdfbookparser.retrieval.backend import SqliteBackend
from pdfbookparser.retrieval.indexer import index_document
from pdfbookparser.retrieval.mcp_server import handle_message
from pdfbookparser.retrieval.search import (
    SearchOptions,
    get_toc,
    list_books,
    read_section,
    search,
)
from pdfbookparser.retrieval.store import connect_database
from pdfbookparser.retrieval.tokenizer import fts_query, tokenize

_FIXTURE = Path(__file__).parent / "fixtures" / "retrieval" / "synthetic.json"


class FakeEmbeddingGateway:
    def __init__(self):
        self.config = Config(embedding_model="fake-embedding")
        self.embedding_available = True
        self.calls = {"llm": 0, "vlm": 0, "embedding": 0}
        self.call_records = []
        self.embedded_texts = []

    def embed(self, texts):
        self.calls["embedding"] += 1
        self.embedded_texts.extend(texts)
        self.call_records.append(
            {
                "channel": "embedding",
                "usage": {"total_tokens": len(texts) * 3},
            }
        )
        vectors = []
        for text in texts:
            if "摩擦" in text:
                vectors.append([1.0, 0.0, 0.0])
            elif "牛顿" in text or "加速度" in text:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


class TokenizerTest(unittest.TestCase):
    def test_chinese_bigrams_english_hyphen_and_special_characters(self):
        self.assertEqual(tokenize("牛顿第二"), ["牛顿", "顿第", "第二"])
        tokens = tokenize("v-t 加速 OR (x)")
        self.assertIn("v-t", tokens)
        self.assertIn("v", tokens)
        self.assertIn("t", tokens)
        self.assertIn("加速", tokens)
        expression = fts_query('加速 OR "x" & (')
        self.assertIn('"加速"', expression)
        self.assertNotIn("(", expression)

    def test_retrieval_ask_parser(self):
        args = build_retrieval_parser().parse_args(
            ["ask", "问题", "--book-id", "book"]
        )
        self.assertEqual(args.retrieval_command, "ask")
        self.assertEqual(args.question, "问题")
        self.assertEqual(args.trace_dir, "output/traces/agent")


class ChunkerTest(unittest.TestCase):
    def test_heading_table_image_and_page_numbers(self):
        chunks = chunk_node_content(
            [
                {"type": "paragraph", "text": "第一段。", "page_idx": 0},
                {"type": "title", "text": "问题", "page_idx": 1},
                {"type": "paragraph", "text": "第二段。", "page_idx": 1},
                {"type": "table", "text": "表格内容", "page_idx": 2},
                {"type": "image", "text": "", "page_idx": 3},
                {"type": "image", "text": "图片说明", "page_idx": 4},
            ],
            chunk_chars=80,
        )
        self.assertEqual(chunks[0].text, "第一段。")
        self.assertEqual(chunks[1].text, "【问题】第二段。")
        self.assertEqual(chunks[2].block_types, ["table"])
        self.assertEqual(chunks[2].page_start, 3)
        self.assertIn("图片说明", chunks[-1].text)
        self.assertTrue(all(chunk.page_start >= 1 for chunk in chunks))

    def test_long_paragraph_splits_at_sentence_boundaries(self):
        text = "甲" * 50 + "。" + "乙" * 50 + "。" + "丙" * 50 + "。"
        chunks = chunk_node_content(
            [{"type": "paragraph", "text": text, "page_idx": 0}],
            chunk_chars=80,
        )
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.text) <= 80 for chunk in chunks))
        self.assertTrue(all(chunk.text.endswith("。") for chunk in chunks))


class IndexAndSearchTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.db = str(Path(self.temporary.name) / "library.db")
        self.document = json.loads(_FIXTURE.read_text(encoding="utf-8"))
        self.gateway = FakeEmbeddingGateway()
        self.summary = index_document(
            self.document,
            source_json=str(_FIXTURE),
            db_path=self.db,
            book_id="synthetic",
            config=self.gateway.config,
            gateway=self.gateway,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_index_structure_paths_pages_and_empty_node(self):
        self.assertEqual(self.summary["book_id"], "synthetic")
        self.assertEqual(self.summary["nodes"], 9)
        self.assertGreater(self.summary["chunks"], 0)
        self.assertEqual(self.summary["vectors"], self.summary["chunks"])
        connection = connect_database(self.db, create=False)
        try:
            node = connection.execute(
                "SELECT * FROM nodes WHERE title = ?",
                ("第一节 牛顿定律",),
            ).fetchone()
            self.assertRegex(node["node_id"], r"^synthetic:\d+$")
            self.assertEqual(
                json.loads(node["path_json"]),
                ["第一章 力学基础", "第一节 牛顿定律"],
            )
            self.assertEqual(node["page_start"], 3)
            self.assertEqual(node["printed_page"], 2)
            empty = connection.execute(
                "SELECT * FROM nodes WHERE title = ?",
                ("空白目录小节",),
            ).fetchone()
            self.assertEqual(empty["chunk_count"], 0)
        finally:
            connection.close()

    def test_duplicate_reindex_requires_replace_and_reuses_vectors(self):
        with self.assertRaisesRegex(ValueError, "--replace"):
            index_document(
                self.document,
                source_json=str(_FIXTURE),
                db_path=self.db,
                book_id="synthetic",
                config=self.gateway.config,
                gateway=FakeEmbeddingGateway(),
            )
        second_gateway = FakeEmbeddingGateway()
        summary = index_document(
            self.document,
            source_json=str(_FIXTURE),
            db_path=self.db,
            book_id="synthetic",
            replace=True,
            config=second_gateway.config,
            gateway=second_gateway,
        )
        self.assertEqual(summary["reused_vectors"], summary["chunks"])
        self.assertEqual(summary["embedding_calls"], 0)
        self.assertEqual(second_gateway.calls["embedding"], 0)

    def test_two_character_query_and_special_characters(self):
        response = search(self.db, "加速", mode="bm25", top_k=3)
        self.assertFalse(response.get("error"))
        self.assertTrue(response["hits"])
        self.assertIn("加速度", response["hits"][0]["chunk"]["text"])
        safe = search(self.db, '牛顿 OR (第二) "', mode="bm25", top_k=3)
        self.assertNotIn("error", safe)

    def test_modes_rrf_and_hierarchy_signal(self):
        query_gateway = FakeEmbeddingGateway()
        query_gateway.embed = lambda texts: [[1.0, 0.0, 0.0] for _ in texts]
        bm25 = search(self.db, "牛顿第二定律", mode="bm25", top_k=5)
        hybrid = search(
            self.db,
            "牛顿第二定律",
            mode="hybrid",
            top_k=5,
            gateway=query_gateway,
        )
        vector = search(
            self.db,
            "牛顿第二定律",
            mode="vector",
            top_k=5,
            gateway=query_gateway,
        )
        hierarchical = search(
            self.db,
            "牛顿定律",
            mode="hybrid_hier",
            top_k=5,
            gateway=query_gateway,
            options=SearchOptions(section_weight=1.0),
        )
        alias = search(
            self.db,
            "牛顿第二定律",
            mode="hybrid_hier",
            top_k=5,
            gateway=query_gateway,
        )
        self.assertIn("bm25", hybrid["hits"][0]["match"]["ranks"])
        self.assertNotEqual(
            bm25["hits"][0]["chunk"]["chunk_id"],
            vector["hits"][0]["chunk"]["chunk_id"],
        )
        self.assertAlmostEqual(
            hybrid["hits"][0]["score"],
            1 / 61 + 1 / 63,
            places=6,
        )
        self.assertIn(
            "vector",
            {
                key
                for hit in hybrid["hits"]
                for key in hit["match"]["ranks"]
            },
        )
        self.assertTrue(
            any(
                hit["location"]["title"] == "第一节 牛顿定律"
                and "section" in hit["match"]["ranks"]
                for hit in hierarchical["hits"]
            )
        )
        self.assertTrue(bm25["hits"])
        self.assertEqual(hybrid["mode_resolved"], "hybrid")
        self.assertEqual(alias["mode_resolved"], "hybrid")
        self.assertTrue(bm25["hits"][0]["hierarchy"])

    def test_section_weight_zero_matches_hybrid(self):
        gateway = FakeEmbeddingGateway()
        hybrid = search(
            self.db,
            "牛顿定律",
            mode="hybrid",
            top_k=5,
            gateway=gateway,
        )
        disabled = search(
            self.db,
            "牛顿定律",
            mode="hybrid_hier",
            top_k=5,
            gateway=gateway,
            options=SearchOptions(section_weight=0),
        )
        default = search(
            self.db,
            "牛顿定律",
            mode="hybrid_hier",
            top_k=5,
            gateway=gateway,
        )
        self.assertEqual(
            [hit["chunk"]["chunk_id"] for hit in hybrid["hits"]],
            [hit["chunk"]["chunk_id"] for hit in disabled["hits"]],
        )
        self.assertEqual(
            [hit["chunk"]["chunk_id"] for hit in hybrid["hits"]],
            [hit["chunk"]["chunk_id"] for hit in default["hits"]],
        )

    def test_hierarchy_redesign_options(self):
        gateway = FakeEmbeddingGateway()
        hybrid = search(
            self.db,
            "牛顿",
            mode="hybrid",
            top_k=5,
            gateway=gateway,
        )
        confidence = search(
            self.db,
            "牛顿",
            mode="hybrid_hier",
            top_k=5,
            gateway=gateway,
            options=SearchOptions(
                section_mode="confidence",
                section_confidence=999.0,
            ),
        )
        self.assertEqual(
            [hit["chunk"]["chunk_id"] for hit in hybrid["hits"]],
            [hit["chunk"]["chunk_id"] for hit in confidence["hits"]],
        )
        evidence = search(
            self.db,
            "牛顿",
            mode="hybrid_hier",
            top_k=5,
            gateway=gateway,
            options=SearchOptions(section_mode="evidence_top2"),
        )
        self.assertTrue(
            any("section" in hit["match"]["ranks"] for hit in evidence["hits"])
        )
        staged = search(
            self.db,
            "牛顿",
            mode="hybrid_hier",
            top_k=5,
            gateway=gateway,
            options=SearchOptions(
                section_mode="evidence_topk",
                section_top_k=3,
            ),
        )
        self.assertTrue(
            any("section" in hit["match"]["ranks"] for hit in staged["hits"])
        )
        self_scope = search(
            self.db,
            "牛顿",
            mode="hybrid_hier",
            top_k=5,
            gateway=gateway,
            options=SearchOptions(section_scope="self"),
        )
        self.assertTrue(self_scope["hits"])
        weak = search(
            self.db,
            "牛顿",
            mode="hybrid_hier",
            top_k=5,
            gateway=gateway,
            options=SearchOptions(section_weight=0.1),
        )
        self.assertTrue(
            any("section" in hit["match"]["ranks"] for hit in weak["hits"])
        )
        decay = search(
            self.db,
            "牛顿",
            mode="hybrid_hier",
            top_k=5,
            gateway=gateway,
            options=SearchOptions(
                section_scope="ancestor_decay",
                ancestor_decay=0.5,
            ),
        )
        self.assertTrue(decay["hits"])

    def test_filters_scope_diversity_expand_and_truncation(self):
        narrowed = search(
            self.db,
            "牛顿 加速度 摩擦",
            mode="bm25",
            min_level=2,
            max_level=2,
            top_k=10,
        )
        self.assertTrue(narrowed["hits"])
        self.assertTrue(all(hit["location"]["level"] == 2 for hit in narrowed["hits"]))
        scope_id = narrowed["hits"][0]["location"]["node_id"]
        scoped = search(
            self.db,
            "牛顿 加速度 摩擦",
            mode="bm25",
            scope_node_id=scope_id,
            top_k=10,
        )
        self.assertTrue(
            all(hit["location"]["node_id"] == scope_id for hit in scoped["hits"])
        )
        diverse = search(self.db, "的", mode="bm25", top_k=10, max_per_node=1)
        node_ids = [hit["location"]["node_id"] for hit in diverse["hits"]]
        self.assertEqual(len(node_ids), len(set(node_ids)))
        section = search(
            self.db,
            "牛顿第二定律",
            mode="bm25",
            expand="section",
            top_k=1,
        )
        self.assertIn("公式", section["hits"][0]["chunk"]["text"])
        truncated = search(
            self.db,
            "牛顿第二定律",
            mode="bm25",
            max_chars=10,
            top_k=5,
        )
        self.assertTrue(truncated["truncated"])
        self.assertLessEqual(sum(len(hit["chunk"]["text"]) for hit in truncated["hits"]), 10)

    def test_hierarchy_toc_and_section_read(self):
        response = search(
            self.db,
            "牛顿第二定律",
            mode="bm25",
            top_k=1,
        )
        hierarchy = response["hits"][0]["hierarchy"]
        self.assertEqual(
            response["hits"][0]["location"]["breadcrumb"],
            "第一章 力学基础 > 第一节 牛顿定律",
        )
        self.assertEqual(hierarchy["parent"]["title"], "第一章 力学基础")
        self.assertEqual(hierarchy["children"][0]["title"], "力的方向")
        toc = get_toc(self.db, "synthetic", max_depth=1)
        self.assertEqual(len(toc["nodes"]), 2)
        section = read_section(
            self.db,
            response["hits"][0]["location"]["node_id"],
            max_chars=12000,
        )
        self.assertIn("牛顿第二定律", section["text"])
        self.assertIn("PDF 页", section["text"])
        books = list_books(self.db)
        self.assertEqual(books[0]["book_id"], "synthetic")

    def test_vector_mode_errors_and_hybrid_degrades_without_query_gateway(self):
        vector_only = search(self.db, "牛顿", mode="vector")
        self.assertIn("error", vector_only)
        hybrid = search(self.db, "牛顿", mode="hybrid")
        self.assertIn("warnings", hybrid)
        self.assertTrue(hybrid["warnings"])
        self.assertTrue(hybrid["hits"])
        hierarchical = search(self.db, "牛顿定律", mode="hybrid_hier")
        self.assertTrue(any("降级" in warning for warning in hierarchical["warnings"]))


class MCPServerTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.db = str(Path(self.temporary.name) / "library.db")
        document = json.loads(_FIXTURE.read_text(encoding="utf-8"))
        index_document(
            document,
            source_json=str(_FIXTURE),
            db_path=self.db,
            book_id="synthetic",
            no_embed=True,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_initialize_tools_and_tool_calls(self):
        initialize = handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26"},
            },
            db=self.db,
        )
        self.assertEqual(initialize["result"]["protocolVersion"], "2025-03-26")
        fallback = handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": {"protocolVersion": "1999-01-01"},
            },
            db=self.db,
        )
        self.assertEqual(fallback["result"]["protocolVersion"], "2025-06-18")
        self.assertIsNone(
            handle_message(
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                db=self.db,
            )
        )
        tools = handle_message(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            db=self.db,
        )["result"]["tools"]
        self.assertEqual(
            {tool["name"] for tool in tools},
            {"list_books", "get_toc", "search", "read_section", "route_toc"},
        )
        listing = handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "list_books", "arguments": {}},
            },
            db=self.db,
        )
        self.assertFalse(listing["result"].get("isError"))
        self.assertEqual(
            listing["result"]["structuredContent"]["books"][0]["book_id"],
            "synthetic",
        )
        result = handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "search",
                    "arguments": {"query": "牛顿", "mode": "bm25"},
                },
            },
            db=self.db,
        )
        self.assertFalse(result["result"].get("isError"))
        node_id = result["result"]["structuredContent"]["hits"][0]["location"]["node_id"]
        section = handle_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "read_section",
                    "arguments": {"node_id": node_id},
                },
            },
            db=self.db,
        )
        self.assertIn("牛顿", section["result"]["structuredContent"]["text"])

    def test_route_toc_tool(self):
        class RouterGateway:
            def __init__(self, cache_dir):
                self.config = Config(
                    llm_model="fake",
                    router_cache_dir=cache_dir,
                )

            def _chat_json(self, messages, model, purpose, **kwargs):
                return {
                    "nodes": [
                        {
                            "node_id": "synthetic:2",
                            "reason": "牛顿定律",
                        }
                    ],
                    "confidence": 0.9,
                }

        with tempfile.TemporaryDirectory() as cache_dir:
            backend = SqliteBackend(self.db, create=False)
            try:
                response = handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 9,
                        "method": "tools/call",
                        "params": {
                            "name": "route_toc",
                            "arguments": {
                                "question": "牛顿定律",
                                "book_id": "synthetic",
                            },
                        },
                    },
                    db=self.db,
                    gateway=RouterGateway(cache_dir),
                    backend=backend,
                )
            finally:
                backend.close()
            payload = response["result"]["structuredContent"]
            self.assertEqual(payload["nodes"][0]["node_id"], "synthetic:2")

    def test_parameter_error_unknown_tool_and_unknown_method(self):
        error = handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "search", "arguments": {}},
            },
            db=self.db,
        )
        self.assertTrue(error["result"]["isError"])
        unknown_tool = handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "missing", "arguments": {}},
            },
            db=self.db,
        )
        self.assertTrue(unknown_tool["result"]["isError"])
        unknown = handle_message(
            {"jsonrpc": "2.0", "id": 3, "method": "unknown"},
            db=self.db,
        )
        self.assertEqual(unknown["error"]["code"], -32601)

    def test_stdio_stdout_contains_only_protocol_messages(self):
        messages = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            },
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "list_books", "arguments": {}},
            },
        ]
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "pdfbookparser",
                "mcp",
                "--backend",
                "sqlite",
                "--db",
                self.db,
            ],
            input="\n".join(json.dumps(item) for item in messages) + "\n",
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(process.returncode, 0)
        lines = [line for line in process.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 3)
        responses = [json.loads(line) for line in lines]
        self.assertEqual([item["id"] for item in responses], [1, 2, 3])

    def test_es_backend_returns_clear_tool_error(self):
        from pdfbookparser.retrieval.es_backend import ElasticsearchBackend

        backend = ElasticsearchBackend(
            config=Config(
                es_url="http://127.0.0.1:1",
                es_timeout=1,
            )
        )
        response = handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "list_books", "arguments": {}},
            },
            db=self.db,
            backend=backend,
        )
        self.assertTrue(response["result"]["isError"])
        self.assertIn(
            "Elasticsearch",
            response["result"]["structuredContent"]["error"],
        )


class RetrievalCliTest(unittest.TestCase):
    def test_index_search_library_and_toc_cli(self):
        with tempfile.TemporaryDirectory() as temporary:
            db = str(Path(temporary) / "cli.db")
            index_process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pdfbookparser",
                    "index",
                    "--backend",
                    "sqlite",
                    "--input",
                    str(_FIXTURE),
                    "--book-id",
                    "cli-book",
                    "--db",
                    db,
                    "--no-embed",
                ],
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(index_process.returncode, 0, index_process.stderr)
            self.assertEqual(json.loads(index_process.stdout)["book_id"], "cli-book")
            search_process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pdfbookparser",
                    "search",
                    "牛顿",
                    "--backend",
                    "sqlite",
                    "--db",
                    db,
                    "--mode",
                    "bm25",
                    "--json",
                ],
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(search_process.returncode, 0, search_process.stderr)
            self.assertTrue(json.loads(search_process.stdout)["hits"])
            library_process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pdfbookparser",
                    "library",
                    "--backend",
                    "sqlite",
                    "--db",
                    db,
                ],
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
            self.assertIn("cli-book", library_process.stdout)
            toc_process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pdfbookparser",
                    "toc",
                    "--backend",
                    "sqlite",
                    "--db",
                    db,
                    "--book-id",
                    "cli-book",
                ],
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
            self.assertIn("第一章 力学基础", toc_process.stdout)

    def test_es_backend_cli_fails_clearly(self):
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "pdfbookparser",
                "library",
                "--backend",
                "es",
                "--es-url",
                "http://127.0.0.1:1",
                "--db",
                "/tmp/not-used",
            ],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(process.returncode, 1)
        self.assertIn("Elasticsearch", process.stderr)


if __name__ == "__main__":
    unittest.main()
