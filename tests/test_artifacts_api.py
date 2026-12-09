"""Tests for the read-only artifacts HTTP API."""

import json
import os
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

from pdfbookparser.config import Config
from pdfbookparser.server import _BookServer


class ArtifactApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.temp_dir.name, "runs")
        self.run_dir = os.path.join(self.root, "book.artifacts")
        os.makedirs(self.run_dir)
        with open(os.path.join(self.run_dir, "summary.md"), "w", encoding="utf-8") as stream:
            stream.write("目录页（PDF 页）：3\n目录条目：2\n匹配：1 / 2\n")
        with open(os.path.join(self.run_dir, "00_run.json"), "w", encoding="utf-8") as stream:
            json.dump({"pdf": "/missing/book.pdf"}, stream)
        with open(os.path.join(self.run_dir, "03_toc_tree.json"), "w", encoding="utf-8") as stream:
            json.dump({"items": [{"title": "条目一"}, {"title": "条目二"}]}, stream)

        self.server = _BookServer(
            ("127.0.0.1", 0), Config(), artifacts_roots=[self.root]
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = "http://127.0.0.1:%s" % self.server.server_port

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp_dir.cleanup()

    def request(self, path):
        return urlopen(self.base_url + path, timeout=3)

    def test_lists_artifact_run_and_whitelisted_file(self):
        with self.request("/api/artifacts") as response:
            payload = json.loads(response.read().decode("utf-8"))
        run = next(item for item in payload["runs"] if item["name"] == "book.artifacts")
        self.assertEqual(run["entry_count"], 2)
        self.assertEqual(run["matched_count"], 1)
        self.assertNotIn(self.temp_dir.name, json.dumps(payload))

        with self.request("/api/artifacts/%s/summary.md" % run["id"]) as response:
            self.assertIn("目录条目", response.read().decode("utf-8"))

    def test_rejects_unlisted_and_traversal_resources(self):
        with self.request("/api/artifacts") as response:
            payload = json.loads(response.read().decode("utf-8"))
        run_id = next(item["id"] for item in payload["runs"] if item["name"] == "book.artifacts")
        for resource in ("../summary.md", "%2e%2e", "%2Fetc%2Fpasswd", "config.local.json"):
            with self.subTest(resource=resource):
                with self.assertRaises(HTTPError) as error:
                    self.request("/api/artifacts/%s/%s" % (run_id, resource))
                self.assertEqual(error.exception.code, 404)

    def test_unknown_run_is_not_found(self):
        with self.assertRaises(HTTPError) as error:
            self.request("/api/artifacts/unknown/summary.md")
        self.assertEqual(error.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
