"""Regression tests for the reviewed scan, batching, retry and artifact fixes."""

import json
import os
import tempfile
import unittest
import urllib.error
from io import BytesIO
from unittest.mock import patch

from pdfbookparser.config import Config
from pdfbookparser.llm import ModelGateway, _parse_sse_stream
from pdfbookparser.matcher import TitleMatcher
from pdfbookparser.models import Block, PAGE_NON_TOC, PAGE_TOC, PageData, TocItem
from pdfbookparser.page_classifier import PageClassifier
from pdfbookparser.pipeline import parse_pdf_book
from pdfbookparser.toc import TocBuilder, _deduplicate_chunk_boundary


def _pages(texts):
    return [PageData(index, [Block(index, 0, "paragraph", text)]) for index, text in enumerate(texts)]


class FakeGateway:
    def __init__(self, llm=False, vlm=False, llm_batches=None, image_batches=None, single=None):
        self.llm_available = llm
        self.vlm_available = vlm
        self.degraded = []
        self.llm_batches = list(llm_batches or [])
        self.image_batches = list(image_batches or [])
        self.single = list(single or [])
        self.single_calls = []
        self.batch_calls = []
        self.image_batch_calls = []

    def _normalize_page_result(self, record):
        if record.get("type") not in (PAGE_TOC, PAGE_NON_TOC):
            return None
        return {"type": record["type"], "score": float(record.get("score", 0.9)), "reason": record.get("reason", "fake")}

    def classify_page_text_batch(self, entries):
        self.batch_calls.append(entries)
        return self.llm_batches.pop(0) if self.llm_batches else []

    def classify_page_text(self, previous, current, following, page=None):
        self.single_calls.append((previous, current, following))
        return self.single.pop(0) if self.single else None

    def classify_page_images_batch(self, entries):
        self.image_batch_calls.append(entries)
        return self.image_batches.pop(0) if self.image_batches else []

    def classify_page_image(self, image, page=None):
        return None

    def note(self, message):
        self.degraded.append(message)

    def extract_toc_text(self, text, context=None, pages=None):
        return None

    def extract_toc_images(self, images):
        return None

    def merge_toc(self, text, images, pages=None):
        return None


class FakeRenderer:
    available = True

    def render(self, page_idx):
        return b"image-%d" % page_idx

    def save_pages(self, page_indices, directory):
        return {}


class ScanRangeTests(unittest.TestCase):
    def test_offline_head_hit_avoids_tail_and_outside_pages_are_non_toc(self):
        pages = _pages([
            "Book title", "目录\nAlpha .... 1\nBeta .... 2", "body text",
            "body text", "body text", "body text", "body text", "body text",
        ])
        config = Config(offline=True, toc_scan_pages=3, toc_scan_tail=True)
        result, meta = PageClassifier(config, FakeGateway()).classify(pages)
        self.assertEqual(meta["scan_tail_pages"], [])
        self.assertEqual(result[1].final_type, PAGE_TOC)
        self.assertIn("out_of_scan_range", result[7].degraded)
        self.assertEqual(result[7].final_type, PAGE_NON_TOC)

    def test_head_empty_triggers_tail_and_only_tail_toc_is_selected(self):
        pages = _pages(["ordinary text"] * 4 + ["目录\nLast A .... 7\nLast B .... 8"] * 2)
        config = Config(offline=True, toc_scan_pages=2, toc_scan_tail=True)
        result, meta = PageClassifier(config, FakeGateway()).classify(pages)
        self.assertEqual(meta["scan_tail_pages"], [4, 5])
        self.assertEqual([item.page_idx for item in result if item.final_type == PAGE_TOC], [4, 5])


class PageBatchTests(unittest.TestCase):
    def test_missing_batch_page_retries_single_and_foreign_page_is_ignored(self):
        pages = _pages(["page one ordinary", "page two ordinary"])
        gateway = FakeGateway(
            llm=True,
            llm_batches=[[{"page": 1, "type": PAGE_TOC, "score": 0.9}, {"page": 999, "type": PAGE_TOC}]],
            single=[{"type": PAGE_NON_TOC, "score": 0.8, "reason": "retry"}],
        )
        config = Config(offline=False, llm_base_url="x", llm_api_key="x", llm_model="x", toc_scan_pages=2, toc_scan_tail=False, llm_page_batch_size=2)
        result, _ = PageClassifier(config, gateway).classify(pages)
        self.assertEqual(len(gateway.single_calls), 1)
        self.assertEqual(result[1].reason, "retry")
        self.assertNotEqual(result[1].llm_type, PAGE_TOC)

    def test_text_prompt_has_unique_page_markers_and_context_markers(self):
        config = Config(llm_base_url="x", llm_api_key="x", llm_model="x")
        gateway = ModelGateway(config)
        captured = {}

        def fake_chat_json(messages, model, purpose, **kwargs):
            captured["prompt"] = messages[1]["content"]
            captured["pages"] = kwargs.get("pages")
            return []

        with patch.object(gateway, "_chat_json", side_effect=fake_chat_json):
            gateway.classify_page_text_batch([
                {"page": 4, "text": "four", "prev": "three", "next": "five"},
                {"page": 5, "text": "five", "prev": "four", "next": "six"},
            ])
        self.assertEqual(captured["prompt"].count("<<<PAGE 4>>>"), 1)
        self.assertEqual(captured["prompt"].count("<<<PAGE 5>>>"), 1)
        self.assertIn("<<<CONTEXT_BEFORE 3>>>", captured["prompt"])
        self.assertIn("<<<CONTEXT_AFTER 6>>>", captured["prompt"])
        self.assertEqual(captured["pages"], [4, 5])

    def test_vlm_batch_prompt_labels_each_image_and_reports_page_numbers(self):
        config = Config(llm_base_url="x", llm_api_key="x", llm_model="x", vlm_model="vision")
        gateway = ModelGateway(config)
        captured = {}

        def fake_chat_json(messages, model, purpose, **kwargs):
            captured["content"] = messages[0]["content"]
            captured["pages"] = kwargs.get("pages")
            return []

        with patch.object(gateway, "_chat_json", side_effect=fake_chat_json):
            gateway.classify_page_images_batch([
                {"page": 8, "image": b"first"},
                {"page": 9, "image": b"second"},
            ])
        self.assertEqual(captured["pages"], [8, 9])
        self.assertEqual(captured["content"][1]["text"], "<<<PAGE 8>>>")
        self.assertEqual(captured["content"][3]["text"], "<<<PAGE 9>>>")

    def test_vlm_candidates_are_batched_and_missing_image_result_retried(self):
        pages = _pages(["目录\nOne .... 1\nTwo .... 2"] + ["plain body"] * 7)
        gateway = FakeGateway(llm=False, vlm=True, image_batches=[[{"page": 1, "type": PAGE_TOC, "score": 0.9}]])
        config = Config(llm_base_url="x", llm_api_key="x", llm_model="x", vlm_model="x", toc_scan_pages=5, toc_scan_tail=False, vlm_page_batch_size=2, toc_candidate_threshold=0.25)
        result, meta = PageClassifier(config, gateway, FakeRenderer()).classify(pages)
        self.assertTrue(meta["vlm_candidates"])
        self.assertEqual(meta["vlm_candidates"], [0, 1, 2])
        self.assertGreater(len(gateway.image_batch_calls), 0)
        self.assertTrue(all(len(batch) <= 2 for batch in gateway.image_batch_calls))
        self.assertIn("vlm_batch_missing_retry_failed", result[2].degraded)


class TocChunkTests(unittest.TestCase):
    def test_unprinted_page_number_duplicates_are_preserved(self):
        prior = [TocItem("习题", 1, None)]
        current = [TocItem("习题", 1, None)]
        kept, removed = _deduplicate_chunk_boundary(prior, current)
        self.assertEqual(len(kept), 1)
        self.assertEqual(removed, [])

    def test_only_numbered_adjacent_boundary_duplicate_is_removed(self):
        prior = [TocItem("重复项目", 1, 10)]
        current = [TocItem(" 重复项目 ", 1, 10), TocItem("重复项目", 1, 11)]
        kept, removed = _deduplicate_chunk_boundary(prior, current)
        self.assertEqual([item.page_no for item in kept], [11])
        self.assertEqual(len(removed), 1)

    def test_seven_page_directory_is_chunked_without_truncation(self):
        pages = _pages(["章节 %d .... %d" % (index + 1, index + 10) for index in range(7)])
        gateway = FakeGateway()
        config = Config(offline=True, toc_chunk_pages=2)
        items, _, meta = TocBuilder(config, gateway).build(pages, list(range(7)))
        self.assertEqual(len(meta["chunks"]), 4)
        self.assertEqual(len(items), 7)
        self.assertTrue(meta["chunks"][1]["context"])
        self.assertEqual(meta["toc_text_chars"], sum(len(page.full_text()) for page in pages) + 6)

    def test_long_offline_chunks_dedupe_only_numbered_boundary_entries(self):
        texts = [
            "章节甲 .... 1",
            "边界重复 .... 9",
            "边界重复 .... 9\n习题",
            "章节丁 .... 12",
            "习题\n章节戊 .... 13",
            "章节己 .... 14",
            "章节庚 .... 15",
            "章节辛 .... 16",
        ]
        config = Config(offline=True, toc_chunk_pages=2)
        items, _, meta = TocBuilder(config, FakeGateway()).build(_pages(texts), list(range(8)))
        titles = [item.title for item in items]
        self.assertEqual(titles.count("边界重复"), 1)
        self.assertEqual(titles.count("习题"), 2)
        self.assertEqual(len(meta["deduplicated"]), 1)

    def test_vlm_pages_fill_same_titles_in_order(self):
        from pdfbookparser.toc import _fill_pages_from_image

        items = [
            TocItem("同名小节", 1),
            TocItem("同名小节", 1),
            TocItem("另一节", 1),
        ]
        images = [
            TocItem("同名小节", 1, page_no=10, source="vlm"),
            TocItem("同名小节", 1, page_no=11, source="vlm"),
            TocItem("另一节", 1, page_no=20, source="vlm"),
        ]
        _fill_pages_from_image(items, images)
        self.assertEqual([item.page_no for item in items], [10, 11, 20])
        self.assertEqual(
            [item.page_source for item in items],
            ["image", "image", "image"],
        )

    def test_toc_chunk_records_vlm_page_source(self):
        gateway = FakeGateway()
        gateway.llm_available = True
        gateway.vlm_available = True
        gateway.extract_toc_text = lambda text, context=None, pages=None: {
            "items": [{"title": "第一章 绪论", "level": 1, "page": None}]
        }
        gateway.extract_toc_images = lambda images: {
            "items": [{"title": "第一章 绪论", "level": 1, "page": 6}]
        }
        gateway.merge_toc = lambda text, images, pages=None: {
            "items": [{"title": "第一章 绪论", "level": 1, "page": 6}]
        }
        config = Config(
            llm_base_url="x",
            llm_api_key="x",
            llm_model="x",
            vlm_model="vision",
            toc_chunk_pages=1,
        )
        items, _, meta = TocBuilder(config, gateway, FakeRenderer()).build(
            _pages(["第一章 绪论 ...."]),
            [0],
        )
        self.assertEqual(items[0].page_no, 6)
        self.assertEqual(items[0].page_source, "image")
        self.assertEqual(
            meta["chunks"][0]["page_sources"],
            {"text": 0, "image": 1, "missing": 0},
        )

    def test_matcher_exposes_top_three_scores_without_changing_matches(self):
        pages = [PageData(3, [
            Block(3, 0, "title", "Approximate heading"),
            Block(3, 1, "title", "Another heading"),
            Block(3, 2, "title", "Third heading"),
            Block(3, 3, "title", "Fourth heading"),
        ])]
        config = Config(offline=True, strong_threshold=1.1, weak_threshold=1.1)
        matches, _, stats = TitleMatcher(config, ModelGateway(config)).match(
            [TocItem("No exact title", 1)], pages, set()
        )
        self.assertEqual(matches[0].content_index, -1)
        self.assertEqual(len(stats["unmatched_candidates"][0]), 3)
        self.assertIn("semantic", stats["unmatched_candidates"][0][0])
        self.assertIn("fused", stats["unmatched_candidates"][0][0])


class RetryAndBreakerTests(unittest.TestCase):
    def _gateway(self, retries=1):
        return ModelGateway(Config(llm_base_url="https://example.test/v1", llm_api_key="secret-key", llm_model="test", llm_max_retries=retries))

    def _ok(self):
        return {"choices": [{"message": {"content": "{\"ok\": true}"}}], "usage": {"total_tokens": 4}}

    def test_timeout_retries_then_success(self):
        gateway = self._gateway(1)
        with patch("pdfbookparser.llm.time.sleep"), patch.object(gateway, "_post", side_effect=[TimeoutError("late"), self._ok()]) as post:
            self.assertEqual(gateway._chat([], "test", "test"), '{"ok": true}')
        self.assertEqual(post.call_count, 2)
        self.assertEqual(len(gateway.call_records), 2)
        self.assertIn("error", gateway.call_records[0])

    def test_429_retries_then_success(self):
        gateway = self._gateway(1)
        error = urllib.error.HTTPError("url", 429, "rate", {}, None)
        with patch("pdfbookparser.llm.time.sleep"), patch.object(gateway, "_post", side_effect=[error, self._ok()]) as post:
            gateway._chat([], "test", "test")
        self.assertEqual(post.call_count, 2)

    def test_401_fails_immediately_and_three_failures_break_channel(self):
        gateway = self._gateway(2)
        unauthorized = urllib.error.HTTPError("url", 401, "denied", {}, None)
        with patch.object(gateway, "_post", side_effect=unauthorized) as post:
            gateway._chat([], "test", "test")
        self.assertEqual(post.call_count, 1)
        self.assertFalse(gateway.llm_available)

        gateway = self._gateway(0)
        with patch.object(gateway, "_post", side_effect=TimeoutError("offline")):
            for _ in range(3):
                gateway._chat([], "test", "test")
        self.assertFalse(gateway.llm_available)

    def test_sse_parser_concatenates_chunks_and_keeps_final_usage(self):
        lines = [
            b": keep-alive",
            b'data: {"choices":[{"delta":{"content":"{\\"items\\":"}}]}',
            b"data: not-json",
            b'data: {"choices":[{"delta":{}}]}',
            b'data: {"choices":[{"delta":{"content":"[]}"}}]}',
            b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}',
            b"data: [DONE]",
        ]
        content, usage = _parse_sse_stream(lines)
        self.assertEqual(content, '{"items":[]}')
        self.assertEqual(usage["total_tokens"], 5)

    def test_auto_stream_selects_omni_and_learns_stream_requirement(self):
        gateway = self._gateway()
        self.assertTrue(gateway._should_stream("qwen3.8-omni-flash", "vlm"))
        self.assertFalse(gateway._should_stream("regular-chat", "llm"))

        error_body = BytesIO(b'{"error":"this model only supports stream output"}')
        error = urllib.error.HTTPError(
            "url",
            400,
            "stream required",
            {},
            error_body,
        )
        with patch.object(gateway, "_post", side_effect=error), patch.object(
            gateway,
            "_post_stream",
            return_value=('{"ok": true}', {"total_tokens": 7}),
        ):
            result = gateway._chat([], "regular-chat", "stream fallback")
        self.assertEqual(result, '{"ok": true}')
        self.assertTrue(gateway._should_stream("regular-chat", "llm"))
        self.assertEqual(
            [record["streamed"] for record in gateway.call_records],
            [False, True],
        )

    def test_config_stream_modes_accept_bool_and_text(self):
        self.assertEqual(Config(llm_stream=True).normalize(), None)
        config = Config(llm_stream="AUTO", vlm_stream="false")
        config.normalize()
        self.assertEqual(config.llm_stream, "auto")
        self.assertEqual(config.vlm_stream, "false")
        proxy_config = Config(es_use_proxy="TRUE")
        proxy_config.normalize()
        self.assertEqual(proxy_config.es_use_proxy, "true")

    def test_cli_can_enable_vlm_for_one_run(self):
        from pdfbookparser.cli import _overrides, build_parser

        args = build_parser().parse_args(["--input", "book.json", "--vlm"])
        overrides = _overrides(args)
        self.assertTrue(overrides["enable_vlm"])


class ArtifactRedactionTests(unittest.TestCase):
    def test_pipeline_writes_artifacts_without_api_key(self):
        from test_pipeline import _v2_fixture

        with tempfile.TemporaryDirectory() as directory:
            input_path = os.path.join(directory, "input.json")
            with open(input_path, "w", encoding="utf-8") as stream:
                json.dump(_v2_fixture(), stream)
            artifact_dir = os.path.join(directory, "artifacts")
            key = "do-not-leak-this-key"
            es_key = "do-not-leak-es-key"
            es_password = "do-not-leak-es-password"
            config = Config(
                input_path=input_path,
                output_path=None,
                artifacts_dir=artifact_dir,
                offline=True,
                llm_api_key=key,
                es_api_key=es_key,
                es_user="local-user",
                es_password=es_password,
            )
            parse_pdf_book(config)
            expected = {
                "00_run.json", "01_page_classification.json", "01_page_classification.md",
                "02_toc_chunks.json", "02_toc_chunks.md", "03_toc_tree.json", "03_toc_tree.md",
                "04_matching.json", "04_matching.md", "05_backfill.json", "05_backfill.md",
                "llm_calls.jsonl", "summary.md",
            }
            self.assertTrue(expected.issubset(set(os.listdir(artifact_dir))))
            for name in os.listdir(artifact_dir):
                path = os.path.join(artifact_dir, name)
                if os.path.isfile(path):
                    with open(path, "rb") as stream:
                        content = stream.read()
                        self.assertNotIn(key.encode(), content, name)
                        self.assertNotIn(es_key.encode(), content, name)
                        self.assertNotIn(es_password.encode(), content, name)
                        self.assertNotIn(b"local-user", content, name)


if __name__ == "__main__":
    unittest.main()
