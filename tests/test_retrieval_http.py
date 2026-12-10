"""HTTP API tests for the retrieval database."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from pdfbookparser.config import Config
from pdfbookparser.retrieval.indexer import index_document
from pdfbookparser.server import _BookServer

_FIXTURE = Path(__file__).parent / "fixtures" / "retrieval" / "synthetic.json"


class RetrievalHttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.db = str(Path(cls.temporary.name) / "library.db")
        index_document(
            json.loads(_FIXTURE.read_text(encoding="utf-8")),
            source_json=str(_FIXTURE),
            db_path=cls.db,
            book_id="synthetic",
            no_embed=True,
        )
        cls.server = _BookServer(
            ("127.0.0.1", 0),
            Config(retrieval_backend="sqlite"),
            index_db=cls.db,
        )
        cls.thread = threading.Thread(
            target=cls.server.serve_forever,
            daemon=True,
        )
        cls.thread.start()
        cls.base_url = "http://127.0.0.1:%s" % cls.server.server_port

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)
        cls.temporary.cleanup()

    def request_json(self, path):
        with urlopen(self.base_url + path, timeout=3) as response:
            return response.status, json.loads(response.read().decode("utf-8"))

    def test_library_search_toc_and_section(self):
        status, library = self.request_json("/api/library")
        self.assertEqual(status, 200)
        self.assertEqual(library["books"][0]["book_id"], "synthetic")
        query = urlencode(
            {
                "q": "牛顿",
                "mode": "bm25",
                "top_k": 3,
                "book_id": "synthetic",
            }
        )
        status, result = self.request_json("/api/search?" + query)
        self.assertEqual(status, 200)
        self.assertTrue(result["hits"])
        node_id = result["hits"][0]["location"]["node_id"]
        status, toc = self.request_json(
            "/api/toc?" + urlencode({"book_id": "synthetic", "depth": 1})
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(toc["nodes"]), 2)
        status, section = self.request_json(
            "/api/section?" + urlencode({"node_id": node_id})
        )
        self.assertEqual(status, 200)
        self.assertTrue(section["text"])

    def test_parameter_validation(self):
        for path in (
            "/api/search",
            "/api/search?q=x&top_k=99",
            "/api/search?q=x&mode=invalid",
            "/api/toc",
            "/api/toc?book_id=synthetic&depth=-1",
            "/api/section",
        ):
            with self.subTest(path=path):
                with self.assertRaises(HTTPError) as error:
                    urlopen(self.base_url + path, timeout=3)
                self.assertEqual(error.exception.code, 400)

    def test_search_page_is_served(self):
        with urlopen(self.base_url + "/search.html", timeout=3) as response:
            html = response.read().decode("utf-8")
        self.assertIn("结构检索", html)

    def test_ask_api_returns_verified_answer_shape(self):
        payload = json.dumps(
            {"question": "牛顿第二定律是什么", "book_id": "synthetic"}
        ).encode("utf-8")
        fake = {
            "answer": "答案",
            "answerable": True,
            "citations": [{"status": "verified"}],
            "steps": 2,
            "steps_detail": [],
        }
        with patch("pdfbookparser.retrieval.agent.ask", return_value=fake):
            request = Request(
                self.base_url + "/api/ask",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request, timeout=3) as response:
                result = json.loads(response.read().decode("utf-8"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["citations"][0]["status"], "verified")


class MissingRetrievalDatabaseTest(unittest.TestCase):
    def test_missing_database_returns_404(self):
        with tempfile.TemporaryDirectory() as temporary:
            server = _BookServer(
                ("127.0.0.1", 0),
                Config(retrieval_backend="sqlite"),
                index_db=str(Path(temporary) / "missing.db"),
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = "http://127.0.0.1:%s/api/library" % server.server_port
            try:
                with self.assertRaises(HTTPError) as error:
                    urlopen(url, timeout=3)
                self.assertEqual(error.exception.code, 404)
                payload = json.loads(error.exception.read().decode("utf-8"))
                self.assertIn("检索索引不存在", payload["error"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_es_backend_returns_clear_error(self):
        server = _BookServer(
            ("127.0.0.1", 0),
            Config(
                retrieval_backend="es",
                es_url="http://127.0.0.1:1",
                es_timeout=1,
            ),
            index_db="/tmp/es-index-not-required",
            retrieval_backend="es",
            retrieval_backend_explicit=True,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = "http://127.0.0.1:%s/api/library" % server.server_port
        try:
            with self.assertRaises(HTTPError) as error:
                urlopen(url, timeout=3)
            self.assertEqual(error.exception.code, 400)
            payload = json.loads(error.exception.read().decode("utf-8"))
            self.assertIn("Elasticsearch", payload["error"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
