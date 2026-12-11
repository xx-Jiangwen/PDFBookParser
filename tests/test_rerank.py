"""Offline tests for DashScope reranking and hybrid_rerank."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from pdfbookparser.config import Config
from pdfbookparser.llm import ModelGateway
from pdfbookparser.retrieval.backend import SqliteBackend
from pdfbookparser.retrieval.indexer import index_document
from pdfbookparser.retrieval.rerank import (
    probe_rerank,
    rerank_documents,
    rerank_url,
)
from pdfbookparser.retrieval.search import SearchOptions, search


class FakeRerankGateway:
    def __init__(self, config, fail=False):
        self.config = config
        self.fail = fail
        self.calls = {"llm": 0, "vlm": 0, "embedding": 0}
        self.call_records = []
        self.payloads = []
        self.embedding_available = False

    def _post(self, url, payload):
        self.payloads.append((url, payload))
        if self.fail:
            raise RuntimeError("offline rerank failure")
        return {
            "output": {
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.2},
                ]
            },
            "usage": {"total_tokens": 12},
        }


class RerankTest(unittest.TestCase):
    def test_request_watchdog_closes_blocked_stream(self):
        config = Config(
            llm_timeout=1.0,
            llm_stream=True,
        )
        gateway = ModelGateway(config)
        closed = threading.Event()

        class BlockingResponse:
            def read(self):
                closed.wait(3)
                raise TimeoutError("watchdog closed response")

            def close(self):
                closed.set()

        response = BlockingResponse()
        timer = gateway._start_request_watchdog(response)
        started = time.monotonic()
        try:
            with self.assertRaises(TimeoutError):
                response.read()
        finally:
            timer.cancel()
        self.assertTrue(closed.is_set())
        self.assertLess(time.monotonic() - started, 2.0)

    def test_gateway_passes_hard_timeout_to_urlopen(self):
        config = Config(
            llm_base_url="https://example.invalid/v1",
            llm_api_key="secret",
            llm_model="fake",
            llm_timeout=180.0,
        )
        gateway = ModelGateway(config)

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"choices":[],"usage":{}}'

        with patch(
            "pdfbookparser.llm.urllib.request.urlopen",
            return_value=Response(),
        ) as urlopen:
            gateway._post(
                "https://example.invalid/v1/chat/completions",
                {"model": "fake"},
            )
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 180.0)

    def test_rerank_uses_dashscope_payload_and_caches_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Config(
                llm_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                rerank_model="qwen3.7-text-rerank",
                rerank_cache_dir=temporary,
            )
            gateway = FakeRerankGateway(config)
            first = rerank_documents(
                "牛顿",
                ["力学", "牛顿定律"],
                gateway=gateway,
            )
            second = rerank_documents(
                "牛顿",
                ["力学", "牛顿定律"],
                gateway=gateway,
            )
            self.assertFalse(first["fallback"])
            self.assertEqual(first["results"][0]["index"], 1)
            self.assertFalse(first["cache_hit"])
            self.assertTrue(second["cache_hit"])
            self.assertEqual(len(gateway.payloads), 1)
            self.assertIn(
                "/api/v1/services/rerank/text-rerank/text-rerank",
                gateway.payloads[0][0],
            )
            self.assertIn("input", gateway.payloads[0][1])

    def test_rerank_failure_falls_back_and_is_not_cached(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Config(
                llm_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                rerank_cache_dir=temporary,
            )
            gateway = FakeRerankGateway(config, fail=True)
            result = rerank_documents(
                "牛顿",
                ["力学", "牛顿定律"],
                gateway=gateway,
            )
            self.assertTrue(result["fallback"])
            self.assertIn("回退", result["warning"])
            self.assertEqual(
                list(Path(temporary).glob("*.json")),
                [],
            )
            self.assertIn(
                "/api/v1/services/rerank",
                rerank_url(config),
            )

    def test_probe_reports_real_adapter_shape(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Config(
                llm_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                rerank_cache_dir=temporary,
            )
            gateway = FakeRerankGateway(config)
            result = probe_rerank(gateway, cache_dir=temporary)
            self.assertTrue(result["supported"])
            self.assertEqual(result["model"], config.rerank_model)

    def test_hybrid_rerank_mode_uses_requested_candidate_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            db_path = str(Path(temporary) / "library.db")
            fixture = (
                Path(__file__).parent
                / "fixtures"
                / "retrieval"
                / "synthetic.json"
            )
            index_document(
                json.loads(fixture.read_text(encoding="utf-8")),
                source_json=str(fixture),
                db_path=db_path,
                book_id="synthetic",
                no_embed=True,
            )
            backend = SqliteBackend(db_path, create=False)
            config = Config(
                llm_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                rerank_cache_dir=str(Path(temporary) / "rerank"),
            )
            gateway = FakeRerankGateway(config)
            try:
                result = search(
                    "unused",
                    "牛顿",
                    mode="hybrid_rerank",
                    book_ids=["synthetic"],
                    gateway=gateway,
                    backend=backend,
                    top_k=2,
                    options=SearchOptions(
                        rerank_candidates=10,
                        max_per_node=1,
                    ),
                )
            finally:
                backend.close()
            self.assertEqual(result["mode_resolved"], "hybrid_rerank")
            self.assertLessEqual(result["rerank"]["candidates"], 10)
            self.assertGreaterEqual(len(result["hits"]), 1)


if __name__ == "__main__":
    unittest.main()
