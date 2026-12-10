"""Offline tests for MinerU cloud/self-hosted adaptation."""

import json
import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
import urllib.request

from pdfbookparser.config import Config
from pdfbookparser.mineru import normalize_mineru
from pdfbookparser.mineru_client import (
    MineruUnavailable,
    canonicalize_local_content,
    parse_pdf_with_mineru,
)


class LocalContentConversionTest(unittest.TestCase):
    def test_local_types_bbox_index_and_page_number_are_canonicalized(self):
        payload = {
            "pages": [
                {
                    "page_idx": 0,
                    "blocks": [
                        {
                            "type": "doc_title",
                            "content": "**书名**",
                            "level": 1,
                            "bbox": [0.1, 0.2, 0.8, 0.3],
                        },
                        {
                            "type": "paragraph_title",
                            "content": "第一章",
                            "level": 2,
                            "bbox": [10, 20, 80, 30],
                        },
                        {
                            "type": "index",
                            "content": "- **第一节** 58\n- 第二节 …… 63",
                        },
                        {
                            "type": "page_number",
                            "content": "5 —",
                        },
                    ],
                }
            ]
        }
        canonical = canonicalize_local_content(payload)
        pages, meta = normalize_mineru(canonical)
        self.assertEqual(meta["title_count"], 2)
        self.assertEqual(pages[0].title_blocks()[0].text, "书名")
        self.assertEqual(
            pages[0].title_blocks()[0].bbox,
            [100, 200, 800, 300],
        )
        index_text = next(
            block.text
            for block in pages[0].blocks
            if "第一节" in block.text
        )
        self.assertIn("........................", index_text)
        self.assertNotIn("**", index_text)
        self.assertTrue(index_text.endswith("63"))
        page_number = next(
            block.text
            for block in pages[0].blocks
            if block.type == "page_number"
        )
        self.assertEqual(page_number, "5")


class ProviderSelectionTest(unittest.TestCase):
    def test_auto_falls_back_to_cloud_when_local_probe_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            pdf = Path(temporary) / "book.pdf"
            pdf.write_bytes(b"%PDF-test")
            config = Config(
                mineru_backend="auto",
                mineru_local_url="http://192.168.1.2:8000",
                mineru_api_token="secret",
            )
            with patch(
                "pdfbookparser.mineru_client.local_health",
                side_effect=MineruUnavailable("offline"),
            ), patch(
                "pdfbookparser.mineru_client.parse_cloud_pdf",
                return_value=([], {"provider": "cloud"}),
            ) as cloud:
                content, info = parse_pdf_with_mineru(
                    str(pdf),
                    "book.pdf",
                    config,
                )
            self.assertEqual(content, [])
            self.assertEqual(info["provider"], "cloud")
            cloud.assert_called_once()

    def test_auto_prefers_reachable_local_provider(self):
        with tempfile.TemporaryDirectory() as temporary:
            pdf = Path(temporary) / "book.pdf"
            pdf.write_bytes(b"%PDF-test")
            config = Config(
                mineru_backend="auto",
                mineru_local_url="http://192.168.1.2:8000",
                mineru_api_token="secret",
            )
            with patch(
                "pdfbookparser.mineru_client.local_health",
                return_value={"status": "ok"},
            ), patch(
                "pdfbookparser.mineru_client.parse_local_pdf",
                return_value=([], {"provider": "local"}),
            ) as local:
                content, info = parse_pdf_with_mineru(
                    str(pdf),
                    "book.pdf",
                    config,
                )
            self.assertEqual(content, [])
            self.assertEqual(info["provider"], "local")
            local.assert_called_once()

    def test_explicit_local_does_not_fall_back(self):
        config = Config(
            mineru_backend="local",
            mineru_local_url="http://127.0.0.1:1",
            mineru_api_token="secret",
        )
        with patch(
            "pdfbookparser.mineru_client.parse_local_pdf",
            side_effect=MineruUnavailable("connection refused"),
        ):
            with self.assertRaisesRegex(MineruUnavailable, "connection refused"):
                parse_pdf_with_mineru("missing.pdf", "missing.pdf", config)

    def test_unconfigured_provider_is_clear(self):
        with self.assertRaisesRegex(MineruUnavailable, "未配置"):
            parse_pdf_with_mineru("missing.pdf", "missing.pdf", Config())

    def test_local_private_hosts_bypass_proxy(self):
        from pdfbookparser.mineru_client import _opener_for_url

        with patch("urllib.request.build_opener") as build:
            build.return_value = object()
            _opener_for_url("http://192.168.110.67:8000/v1/health", True)
        self.assertIsInstance(
            build.call_args.args[0],
            urllib.request.ProxyHandler,
        )


class ArchiveSelectionTest(unittest.TestCase):
    def test_local_zip_selects_structured_content(self):
        from pdfbookparser.mineru_client import _select_local_content

        buffer = BytesIO()
        payload = {
            "pages": [
                [
                    {
                        "type": "paragraph",
                        "content": "正文",
                    }
                ]
            ]
        }
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(
                "structured_content.json",
                json.dumps(payload, ensure_ascii=False),
            )
        with zipfile.ZipFile(BytesIO(buffer.getvalue())) as archive:
            content = _select_local_content(archive)
        self.assertEqual(content[0][0]["type"], "paragraph")


if __name__ == "__main__":
    unittest.main()
