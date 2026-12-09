"""Unit tests for Elasticsearch request construction and safety."""

import json
import tempfile
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

import unittest

from pdfbookparser.config import Config
from pdfbookparser.retrieval.backend import QueryInput, select_backend
from pdfbookparser.retrieval.es_backend import (
    ElasticsearchBackend,
    ElasticsearchError,
    ElasticsearchTransport,
)
from pdfbookparser.retrieval.indexer import index_document
from pdfbookparser.retrieval.migration import migrate_sqlite_to_es
from pdfbookparser.retrieval.store import connect_database


class FakeEsTransport:
    def __init__(self, *, plugins=None, available=True):
        self.plugins = list(plugins or [])
        self.available = available
        self.indices = {}
        self.documents = {}
        self.mappings = {}
        self.requests = []

    def request(self, method, path, payload=None, raw_body=None):
        self.requests.append((method, path, payload, raw_body))
        if not self.available:
            raise ElasticsearchError(
                "无法连接 Elasticsearch：http://127.0.0.1:9201（connection refused）",
                url="http://127.0.0.1:9201",
            )
        parsed = urlsplit(path)
        clean = unquote(parsed.path)
        if clean == "/":
            return {"version": {"number": "8.19.23"}}
        if clean == "/_cat/plugins":
            return {"value": [{"component": item} for item in self.plugins]}
        if clean == "/_bulk":
            self._apply_bulk(raw_body)
            return {"errors": False, "items": []}
        if clean.endswith("/_refresh"):
            return {"_shards": {"successful": 1}}
        if clean.endswith("/_delete_by_query"):
            index = clean.split("/")[1]
            book_id = payload["query"]["term"]["book_id"]
            docs = self.documents.setdefault(index, {})
            for doc_id in list(docs):
                if docs[doc_id].get("book_id") == book_id:
                    del docs[doc_id]
            return {"deleted": 1, "failures": []}
        if clean.endswith("/_mapping"):
            index = clean.split("/")[1]
            if method == "PUT":
                self.mappings.setdefault(index, {}).update(payload["properties"])
                return {"acknowledged": True}
            return {
                index: {
                    "mappings": {
                        "properties": dict(self.mappings.get(index, {})),
                        "_meta": (
                            self.indices.get(index, {})
                            .get("mappings", {})
                            .get("_meta", {})
                        ),
                    }
                }
            }
        if clean.endswith("/_search") or clean.endswith("/_count"):
            index = clean.split("/")[1]
            if clean.endswith("/_count"):
                return {"count": len(self.documents.get(index, {}))}
            docs = list(self.documents.get(index, {}).items())
            if payload.get("query", {}).get("ids"):
                values = set(payload["query"]["ids"]["values"])
                docs = [(key, value) for key, value in docs if key in values]
            hits = [
                {
                    "_id": key,
                    "_source": value,
                    "_score": 2.0 - offset * 0.1,
                }
                for offset, (key, value) in enumerate(docs)
            ]
            return {
                "hits": {
                    "total": {"value": len(hits), "relation": "eq"},
                    "hits": hits[:payload.get("size", 10)],
                }
            }
        parts = clean.strip("/").split("/")
        index = parts[0]
        if len(parts) == 1:
            if method == "GET":
                if index not in self.indices:
                    raise ElasticsearchError("missing", status=404)
                return {index: {}}
            if method == "PUT":
                self.indices[index] = payload or {}
                self.documents.setdefault(index, {})
                return {"acknowledged": True}
            if method == "DELETE":
                self.indices.pop(index, None)
                self.documents.pop(index, None)
                return {"acknowledged": True}
        if len(parts) >= 3 and parts[1] == "_doc":
            doc_id = parts[2]
            source = self.documents.get(index, {}).get(doc_id)
            if source is None:
                raise ElasticsearchError("missing", status=404)
            return {"_id": doc_id, "_source": source}
        raise AssertionError("unexpected ES request: %s %s" % (method, path))

    def _apply_bulk(self, raw_body):
        lines = (raw_body or b"").decode("utf-8").splitlines()
        for offset in range(0, len(lines), 2):
            meta = json.loads(lines[offset])
            value = json.loads(lines[offset + 1])
            operation, details = next(iter(meta.items()))
            index = details["_index"]
            doc_id = details["_id"]
            if operation == "update":
                self.documents.setdefault(index, {}).setdefault(doc_id, {}).update(
                    value.get("doc", {})
                )
            else:
                self.documents.setdefault(index, {})[doc_id] = value


class ElasticsearchRequestTest(unittest.TestCase):
    def backend(self, *, plugins=None, analyzer="auto"):
        transport = FakeEsTransport(plugins=plugins)
        config = Config(
            es_index_prefix="pdfbp",
            es_analyzer=analyzer,
        )
        return ElasticsearchBackend(
            transport=transport,
            config=config,
        ), transport

    def test_mapping_auto_ik_and_cjk(self):
        backend, transport = self.backend(plugins=["analysis-ik"])
        backend.ensure_schema()
        chunks_create = next(
            payload
            for method, path, payload, _ in transport.requests
            if method == "PUT" and path == "/pdfbp_chunks"
        )
        title_mapping = chunks_create["mappings"]["properties"]["title_path"]
        self.assertEqual(title_mapping["analyzer"], "ik_max_word")
        self.assertEqual(title_mapping["search_analyzer"], "ik_smart")
        self.assertEqual(
            chunks_create["mappings"]["_meta"]["pdfbookparser"]["analyzer"],
            "ik",
        )
        self.assertEqual(
            chunks_create["mappings"]["_meta"]["pdfbookparser"]["schema_version"],
            2,
        )
        self.assertEqual(
            title_mapping["fields"]["bigram"]["analyzer"],
            "pdfbp_bigram",
        )
        cjk_backend, cjk_transport = self.backend(plugins=[])
        cjk_backend.ensure_schema()
        cjk_create = next(
            payload
            for method, path, payload, _ in cjk_transport.requests
            if method == "PUT" and path == "/pdfbp_chunks"
        )
        self.assertEqual(
            cjk_create["settings"]["analysis"]["analyzer"]["pdfbp_text"]["tokenizer"],
            "standard",
        )
        self.assertIn(
            "cjk_bigram",
            cjk_create["settings"]["analysis"]["analyzer"]["pdfbp_text"]["filter"],
        )
        self.assertIn(
            "pdfbp_bigram",
            cjk_create["settings"]["analysis"]["analyzer"],
        )

    def test_bulk_ndjson_and_vector_mapping(self):
        backend, transport = self.backend(plugins=["analysis-ik"])
        backend.upsert_book(
            {
                "book_id": "book-a",
                "title": "测试书",
                "pdf_sha256": "",
                "source_json": "/tmp/book.json",
                "page_count": 2,
                "parser_version": "test",
                "embed_model": "embed",
                "indexed_at": "2026-01-01T00:00:00+00:00",
            }
        )
        backend.replace_nodes_and_chunks(
            "book-a",
            [
                {
                    "node_id": "book-a:1",
                    "parent_id": None,
                    "seq": 1,
                    "ord": 0,
                    "level": 1,
                    "title": "第一章",
                    "title_prefix": "",
                    "title_path": "第一章",
                    "lead": "牛顿",
                    "path": ["第一章"],
                    "page_start": 1,
                    "page_end": 2,
                    "printed_page": 1,
                    "source": "llm",
                    "is_inferred": False,
                    "chunk_count": 1,
                    "char_count": 4,
                }
            ],
            [
                {
                    "chunk_id": "book-a:1:0",
                    "node_id": "book-a:1",
                    "ord": 0,
                    "text": "牛顿",
                    "page_start": 1,
                    "page_end": 1,
                    "block_types": ["paragraph"],
                    "char_count": 2,
                    "title_path": "第一章",
                }
            ],
        )
        backend.upsert_vectors(
            [
                {
                    "chunk_id": "book-a:1:0",
                    "model": "embed",
                    "vector": [0.1, 0.2, 0.3],
                    "text_hash": "hash",
                }
            ]
        )
        self.assertEqual(
            transport.mappings["pdfbp_chunks"]["vector"]["dims"],
            3,
        )
        self.assertEqual(
            transport.documents["pdfbp_chunks"]["book-a:1:0"]["vector_model"],
            "embed",
        )
        bulk_bodies = [
            raw.decode("utf-8")
            for method, path, payload, raw in transport.requests
            if path == "/_bulk?refresh=false"
        ]
        self.assertTrue(any('"index"' in body and '"doc"' not in body for body in bulk_bodies))
        self.assertTrue(any('"update"' in body for body in bulk_bodies))

    def test_recall_query_bodies_filters_and_raw_text(self):
        backend, transport = self.backend(plugins=["analysis-ik"])
        backend.ensure_schema()
        filters = {
            "book_ids": ["book-a"],
            "scope_node_id": "book-a:2",
            "min_level": 2,
            "max_level": 3,
            "model": "embed",
            "title_weight": 2.0,
            "body_weight": 1.0,
            "lead_weight": 1.0,
        }
        backend.bm25_chunks(
            QueryInput(text="牛顿第二定律", tokens=("牛顿", "第二")),
            filters,
            5,
        )
        bm25_body = next(
            payload
            for method, path, payload, _ in reversed(transport.requests)
            if path == "/pdfbp_chunks/_search"
        )
        multi_match = bm25_body["query"]["bool"]["must"]["multi_match"]
        self.assertEqual(multi_match["query"], "牛顿第二定律")
        self.assertNotIn("minimum_should_match", multi_match)
        filters_body = bm25_body["query"]["bool"]["filter"]
        self.assertIn({"term": {"ancestor_ids": "book-a:2"}}, filters_body)
        self.assertIn({"range": {"level": {"gte": 2, "lte": 3}}}, filters_body)

        backend.vector_chunks([1.0, 0.0], filters, 5)
        knn_body = next(
            payload
            for method, path, payload, _ in reversed(transport.requests)
            if path == "/pdfbp_chunks/_search"
        )
        self.assertEqual(knn_body["knn"]["field"], "vector")
        self.assertEqual(knn_body["knn"]["num_candidates"], 100)
        self.assertIn(
            {"term": {"ancestor_ids": "book-a:2"}},
            knn_body["knn"]["filter"],
        )
        backend.bm25_nodes(
            QueryInput(text="第一章", tokens=("第一", "一章")),
            filters,
            5,
        )
        node_body = next(
            payload
            for method, path, payload, _ in reversed(transport.requests)
            if path == "/pdfbp_nodes/_search"
        )
        self.assertEqual(
            node_body["query"]["bool"]["must"]["multi_match"]["query"],
            "第一章",
        )
        self.assertNotIn(
            "minimum_should_match",
            node_body["query"]["bool"]["must"]["multi_match"],
        )

    def test_bm25_query_variants(self):
        backend, transport = self.backend(plugins=["analysis-ik"])
        backend.ensure_schema()
        filters = {
            "book_ids": ["book-a"],
            "bm25_variant": "ik_max_word",
            "title_weight": 2.0,
            "body_weight": 1.0,
        }
        backend.bm25_chunks(
            QueryInput(text="牛顿为何重要", tokens=("牛顿",)),
            filters,
            5,
        )
        body = next(
            payload
            for method, path, payload, _ in reversed(transport.requests)
            if path == "/pdfbp_chunks/_search"
        )
        self.assertEqual(
            body["query"]["bool"]["must"]["multi_match"]["analyzer"],
            "ik_max_word",
        )
        filters["bm25_variant"] = "bigram"
        backend.bm25_chunks(
            QueryInput(text="牛顿为何重要", tokens=("牛顿",)),
            filters,
            5,
        )
        body = next(
            payload
            for method, path, payload, _ in reversed(transport.requests)
            if path == "/pdfbp_chunks/_search"
        )
        self.assertEqual(
            body["query"]["bool"]["must"]["multi_match"]["fields"],
            ["title_path.bigram^2.0", "text.bigram^1.0"],
        )
        filters["bm25_variant"] = "combined"
        backend.bm25_chunks(
            QueryInput(text="牛顿为何重要", tokens=("牛顿",)),
            filters,
            5,
        )
        body = next(
            payload
            for method, path, payload, _ in reversed(transport.requests)
            if path == "/pdfbp_chunks/_search"
        )
        should = body["query"]["bool"]["must"]["bool"]["should"]
        self.assertEqual(len(should), 2)
        self.assertEqual(
            should[0]["multi_match"]["analyzer"],
            "ik_max_word",
        )

    def test_cjk_bm25_variants_use_configured_analysis(self):
        backend, transport = self.backend(plugins=[], analyzer="cjk")
        backend.ensure_schema()
        filters = {
            "book_ids": ["book-a"],
            "bm25_variant": "ik_max_word",
            "title_weight": 2.0,
            "body_weight": 1.0,
        }
        backend.bm25_chunks(
            QueryInput(text="加速", tokens=("加速",)),
            filters,
            5,
        )
        body = next(
            payload
            for method, path, payload, _ in reversed(transport.requests)
            if path == "/pdfbp_chunks/_search"
        )
        self.assertNotIn(
            "analyzer",
            body["query"]["bool"]["must"]["multi_match"],
        )
        filters["bm25_variant"] = "combined"
        backend.bm25_chunks(
            QueryInput(text="加速", tokens=("加速",)),
            filters,
            5,
        )
        body = next(
            payload
            for method, path, payload, _ in reversed(transport.requests)
            if path == "/pdfbp_chunks/_search"
        )
        should = body["query"]["bool"]["must"]["bool"]["should"]
        self.assertNotIn("analyzer", should[0]["multi_match"])
        self.assertIn("text.bigram^1.0", should[1]["multi_match"]["fields"])

    def test_schema_version_warning(self):
        backend, transport = self.backend(plugins=["analysis-ik"])
        transport.indices["pdfbp_chunks"] = {
            "mappings": {
                "_meta": {
                    "pdfbookparser": {
                        "schema_version": 1,
                    }
                }
            }
        }
        transport.documents["pdfbp_chunks"] = {}
        warnings = backend.schema_warnings()
        self.assertEqual(len(warnings), 1)
        self.assertIn("schema_version=1", warnings[0])
        self.assertIn("migrate", warnings[0])
        self.assertIn("--replace", warnings[0])

    def test_prefix_protection_blocks_non_project_index(self):
        backend, transport = self.backend(plugins=[])
        with self.assertRaisesRegex(ValueError, "拒绝修改"):
            backend.delete_index("conv_topics")
        self.assertFalse(
            any("conv_topics" in path for _, path, _, _ in transport.requests)
        )

    def test_dimension_mismatch_is_clear(self):
        backend, _ = self.backend(plugins=[])
        backend.upsert_vectors(
            [
                {
                    "chunk_id": "a:1:0",
                    "model": "m",
                    "vector": [1.0, 0.0],
                    "text_hash": "a",
                }
            ]
        )
        with self.assertRaisesRegex(ValueError, "--replace"):
            backend.upsert_vectors(
                [
                    {
                        "chunk_id": "a:1:1",
                        "model": "m",
                        "vector": [1.0, 0.0, 0.0],
                        "text_hash": "b",
                    }
                ]
            )

    def test_credentials_are_redacted_from_errors(self):
        transport = ElasticsearchTransport(
            "http://user:secret@127.0.0.1:9200",
            timeout=1,
            api_key="api-secret",
            user="user",
            password="password-secret",
        )
        body = BytesIO(b'{"error":"api-secret password-secret"}')
        error = urllib.error.HTTPError(
            "http://127.0.0.1:9200/x",
            500,
            "error",
            {},
            body,
        )
        class FailingOpener:
            def open(self, request, timeout=None):
                raise error

        with patch.object(
            transport,
            "_opener_for",
            return_value=FailingOpener(),
        ):
            with self.assertRaises(ElasticsearchError) as raised:
                transport.request("GET", "/x")
        message = str(raised.exception)
        self.assertNotIn("api-secret", message)
        self.assertNotIn("password-secret", message)
        self.assertNotIn("user:secret", message)
        self.assertEqual(raised.exception.kind, "http")

    def test_proxy_policy_for_loopback_private_public_and_overrides(self):
        cases = [
            ("auto", "http://127.0.0.1:9200/", False),
            ("auto", "http://localhost:9200/", False),
            ("auto", "http://[::1]:9200/", False),
            ("auto", "http://192.168.1.5:9200/", False),
            ("auto", "http://10.0.0.8:9200/", False),
            ("auto", "https://es.example.com/", True),
            ("true", "http://127.0.0.1:9200/", True),
            ("false", "https://es.example.com/", False),
        ]
        for setting, url, expected in cases:
            with self.subTest(setting=setting, url=url):
                transport = ElasticsearchTransport(
                    url,
                    timeout=1,
                    use_proxy=setting,
                )
                with patch("urllib.request.build_opener") as build:
                    build.return_value = object()
                    transport._opener_for(url + "x")
                self.assertEqual(
                    len(build.call_args.args) == 0,
                    expected,
                )
                if not expected:
                    self.assertIsInstance(
                        build.call_args.args[0],
                        urllib.request.ProxyHandler,
                    )

    def test_network_error_is_not_reported_as_http_status(self):
        transport = ElasticsearchTransport(
            "http://127.0.0.1:1",
            timeout=1,
        )

        class RefusedOpener:
            def open(self, request, timeout=None):
                raise urllib.error.URLError(
                    ConnectionRefusedError(61, "Connection refused")
                )

        with patch.object(
            transport,
            "_opener_for",
            return_value=RefusedOpener(),
        ):
            with self.assertRaises(ElasticsearchError) as raised:
                transport.request("GET", "/")
        self.assertEqual(raised.exception.kind, "network")
        self.assertIn("无法连接 Elasticsearch", str(raised.exception))
        self.assertIn("Connection refused", str(raised.exception))
        self.assertNotIn("HTTP 502", str(raised.exception))

    def test_default_backend_falls_back_but_explicit_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            db = str(Path(temporary) / "fallback.db")
            connect_database(db, create=True).close()
            unavailable = FakeEsTransport(available=False)
            config = Config(
                retrieval_backend="es",
                es_index_prefix="pdfbp",
            )
            selection = select_backend(
                "es",
                db,
                config=config,
                explicit=False,
                create=False,
                transport=unavailable,
            )
            self.assertEqual(selection.kind, "sqlite")
            self.assertIn("自动降级", selection.warning)
            with self.assertRaisesRegex(RuntimeError, "无法连接"):
                select_backend(
                    "es",
                    db,
                    config=config,
                    explicit=True,
                    create=False,
                    transport=FakeEsTransport(available=False),
                )

    def test_migration_copies_existing_vectors_without_embedding(self):
        fixture = (
            Path(__file__).parent
            / "fixtures"
            / "retrieval"
            / "synthetic.json"
        )
        with tempfile.TemporaryDirectory() as temporary:
            sqlite_db = str(Path(temporary) / "source.db")

            class VectorGateway:
                def __init__(self):
                    self.config = Config(embedding_model="fake")
                    self.embedding_available = True
                    self.calls = {"llm": 0, "vlm": 0, "embedding": 0}
                    self.call_records = []

                def embed(self, texts):
                    self.calls["embedding"] += 1
                    return [[float(index + 1), 1.0] for index, _ in enumerate(texts)]

            document = json.loads(fixture.read_text(encoding="utf-8"))
            index_document(
                document,
                source_json=str(fixture),
                db_path=sqlite_db,
                book_id="migration-book",
                config=VectorGateway().config,
                gateway=VectorGateway(),
            )
            transport = FakeEsTransport(plugins=["analysis-ik"])
            es_backend = ElasticsearchBackend(
                config=Config(
                    es_index_prefix="pdfbp_migration_test",
                    es_analyzer="ik",
                ),
                transport=transport,
            )
            with patch(
                "pdfbookparser.llm.ModelGateway.embed",
                side_effect=AssertionError("embedding must not run"),
            ):
                result = migrate_sqlite_to_es(
                    sqlite_db,
                    es_backend,
                    book_ids=["migration-book"],
                )
                rebuilt = migrate_sqlite_to_es(
                    sqlite_db,
                    es_backend,
                    book_ids=["migration-book"],
                    replace=True,
                )
            self.assertEqual(result["books"][0]["vectors"], result["books"][0]["chunks"])
            self.assertEqual(
                rebuilt["books"][0]["vectors"],
                rebuilt["books"][0]["chunks"],
            )
            vector_docs = [
                value
                for value in transport.documents["pdfbp_migration_test_chunks"].values()
                if value.get("vector")
            ]
            self.assertEqual(len(vector_docs), result["books"][0]["vectors"])
            self.assertEqual(
                transport.indices["pdfbp_migration_test_chunks"]["mappings"][
                    "_meta"
                ]["pdfbookparser"]["schema_version"],
                2,
            )


if __name__ == "__main__":
    unittest.main()
