"""离线流水线单元测试（标准库 unittest，无外部依赖）。"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import zipfile
from io import BytesIO
from unittest.mock import patch

from pdfbookparser.backfill import build_content_sections
from pdfbookparser.config import Config
from pdfbookparser.mineru import normalize_mineru
from pdfbookparser.models import PAGE_TOC, PageTypeResult
from pdfbookparser.page_classifier import fuse_toc_pages, heuristic_page_score
from pdfbookparser.pipeline import parse_pdf_book
from pdfbookparser.toc import parse_toc_text


def _v2_fixture():
    return [
        [
            {
                "type": "title",
                "content": {"title_content": [{"type": "text", "content": "测试书"}], "level": 1},
                "bbox": [0, 0, 100, 20],
            },
            {
                "type": "paragraph",
                "content": {"paragraph_content": [{"type": "text", "content": "作者"}]},
            },
        ],
        [
            {
                "type": "title",
                "content": {"title_content": [{"type": "text", "content": "目录"}], "level": 1},
            },
            {
                "type": "paragraph",
                "content": {
                    "paragraph_content": [
                        {
                            "type": "text",
                            "content": "第一章 绪论 . . . 3\n1.1 背景 . . . 3\n第二章 方法 . . . 4",
                        }
                    ]
                },
            },
        ],
        [
            {
                "type": "title",
                "content": {"title_content": [{"type": "text", "content": "第一章 绪论"}], "level": 1},
            },
            {
                "type": "paragraph",
                "content": {"paragraph_content": [{"type": "text", "content": "绪论正文"}]},
            },
        ],
        [
            {
                "type": "paragraph",
                "content": {"paragraph_content": [{"type": "text", "content": "跨页内容"}]},
            },
            {
                "type": "title",
                "content": {"title_content": [{"type": "text", "content": "1.1 背景"}], "level": 2},
            },
            {
                "type": "paragraph",
                "content": {"paragraph_content": [{"type": "text", "content": "背景正文"}]},
            },
        ],
        [
            {
                "type": "title",
                "content": {"title_content": [{"type": "text", "content": "第二章 方法"}], "level": 1},
            },
            {
                "type": "paragraph",
                "content": {"paragraph_content": [{"type": "text", "content": "方法正文"}]},
            },
        ],
    ]


def _v1_fixture():
    return [
        {"type": "text", "text": "测试书", "page_idx": 0, "text_level": 1},
        {"type": "text", "text": "作者", "page_idx": 0},
        {"type": "text", "text": "目录", "page_idx": 1, "text_level": 1},
        {
            "type": "text",
            "text": "第一章 绪论 . . . 3\n1.1 背景 . . . 3\n第二章 方法 . . . 4",
            "page_idx": 1,
        },
        {"type": "text", "text": "第一章 绪论", "page_idx": 2, "text_level": 1},
        {"type": "text", "text": "绪论正文", "page_idx": 2},
        {"type": "text", "text": "跨页内容", "page_idx": 3},
        {"type": "text", "text": "1.1 背景", "page_idx": 3, "text_level": 2},
        {"type": "text", "text": "背景正文", "page_idx": 3},
        {"type": "text", "text": "第二章 方法", "page_idx": 4, "text_level": 1},
        {"type": "text", "text": "方法正文", "page_idx": 4},
    ]


def _gap_fixture():
    flat = [
        {"type": "text", "text": "封面", "page_idx": 0, "text_level": 1},
        {"type": "text", "text": "目录", "page_idx": 1, "text_level": 1},
        {
            "type": "text",
            "text": "第一章 绪论 . . . 3\n第二章 方法 . . . 4",
            "page_idx": 1,
        },
        {"type": "text", "text": "第一章 绪论", "page_idx": 2, "text_level": 1},
        {"type": "text", "text": "绪论正文", "page_idx": 2},
        {"type": "text", "text": "卷八十六", "page_idx": 3},
        {"type": "text", "text": "卷内正文", "page_idx": 3},
        {"type": "text", "text": "第二章 方法", "page_idx": 4, "text_level": 1},
        {"type": "text", "text": "方法正文", "page_idx": 4},
    ]
    pages = []
    for page_idx in range(5):
        page_blocks = []
        for block in flat:
            if block["page_idx"] != page_idx:
                continue
            is_title = bool(block.get("text_level"))
            content_key = "title_content" if is_title else "paragraph_content"
            content = {content_key: [{"type": "text", "content": block["text"]}]}
            if is_title:
                content["level"] = block["text_level"]
            page_blocks.append({"type": "title" if is_title else "paragraph", "content": content})
        pages.append(page_blocks)
    return pages


class MineruFormatTest(unittest.TestCase):
    def test_v1_is_rejected_and_v2_normalizes(self):
        _, meta_v2 = normalize_mineru(_v2_fixture())
        self.assertEqual(meta_v2["format"], "v2")
        with self.assertRaisesRegex(ValueError, "仅支持 MinerU v2"):
            normalize_mineru(_v1_fixture())

    def test_mineru_zip_selects_v2_even_when_v1_is_first(self):
        from pdfbookparser.server import _select_v2_content_list

        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("book_content_list.json", json.dumps(_v1_fixture()))
            archive.writestr("book_content_list_v2.json", json.dumps(_v2_fixture()))
        with zipfile.ZipFile(BytesIO(buffer.getvalue())) as archive:
            result = _select_v2_content_list(archive)
        self.assertEqual(normalize_mineru(result)[1]["format"], "v2")

    def test_mineru_zip_rejects_when_no_v2_result_exists(self):
        from pdfbookparser.server import _select_v2_content_list

        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("book_content_list.json", json.dumps(_v1_fixture()))
        with zipfile.ZipFile(BytesIO(buffer.getvalue())) as archive:
            with self.assertRaisesRegex(RuntimeError, "没有 MinerU v2"):
                _select_v2_content_list(archive)

    def test_v2_nested_content_text(self):
        pages, _ = normalize_mineru(_v2_fixture())
        self.assertEqual(pages[2].title_blocks()[0].text, "第一章 绪论")
        body_blocks = [b for b in pages[2].blocks if not b.is_title]
        self.assertEqual(body_blocks[0].text, "绪论正文")


class PageFusionTest(unittest.TestCase):
    def _results(self, llm_pages, vlm_pages, size=8):
        results = []
        for index in range(size):
            results.append(
                PageTypeResult(
                    page_idx=index,
                    llm_type=PAGE_TOC if index in llm_pages else "non_toc",
                    llm_score=0.9,
                    vlm_type=PAGE_TOC if index in vlm_pages else "non_toc",
                    vlm_score=0.9,
                )
            )
        return results

    def test_intersection_run_selected(self):
        config = Config(toc_density_threshold=0.49)
        results = self._results({2, 3, 4}, {3, 4, 5})
        toc_pages, meta = fuse_toc_pages(results, config)
        self.assertEqual(toc_pages, {3, 4})
        self.assertEqual(meta["mode"], "intersection_density")

    def test_fallback_to_union_when_no_intersection(self):
        config = Config()
        results = self._results({1, 2}, {5, 6})
        toc_pages, meta = fuse_toc_pages(results, config)
        self.assertEqual(toc_pages, {1, 2})
        self.assertEqual(meta["mode"], "fallback_to_union")

    def test_density_is_measured_against_union_candidate_window(self):
        results = self._results({1, 2, 3}, {1, 3})
        toc_pages, meta = fuse_toc_pages(results, Config())
        self.assertEqual(toc_pages, {1, 3})
        self.assertEqual(meta["mode"], "intersection_density")
        self.assertAlmostEqual(meta["candidates"][0]["density"], 2 / 3, places=3)

    def test_heuristic_toc_score(self):
        pages, _ = normalize_mineru(_v2_fixture())
        toc_score, _ = heuristic_page_score(pages[1])
        body_score, _ = heuristic_page_score(pages[2])
        self.assertGreater(toc_score, body_score)
        self.assertGreaterEqual(toc_score, 0.5)


class PageTypeNormalizationTest(unittest.TestCase):
    def test_not_toc_variants_are_non_toc(self):
        from pdfbookparser.llm import normalize_page_type
        from pdfbookparser.models import PAGE_NON_TOC

        for value in ("non_toc", "not_toc", "not-toc", "NOT TOC", "正文页"):
            self.assertEqual(normalize_page_type(value), PAGE_NON_TOC, value)
        self.assertEqual(normalize_page_type("toc"), PAGE_TOC)


class TocTextTest(unittest.TestCase):
    def test_parse_levels_and_pages(self):
        text = "第一章 绪论 . . . 3\n1.1 背景 . . . 3\n第二章 方法 . . . 4"
        items = parse_toc_text(text)
        self.assertEqual([item.title for item in items], ["第一章 绪论", "1.1 背景", "第二章 方法"])
        self.assertEqual([item.level for item in items], [1, 2, 1])
        self.assertEqual([item.page_no for item in items], [3, 3, 4])
        self.assertEqual([item.page_idx for item in items], [None, None, None])

    def test_printed_page_numbers_are_not_assumed_physical_indices(self):
        from pdfbookparser.toc import _normalize_items

        items = _normalize_items({"items": [{"title": "章节", "page": 8}]}, "llm")
        self.assertEqual(items[0].page_no, 8)
        self.assertIsNone(items[0].page_idx)


class MatchingTest(unittest.TestCase):
    def test_strong_and_weak_forward_only(self):
        from pdfbookparser.matcher import TitleMatcher as Matcher
        from pdfbookparser.models import TocItem

        pages, _ = normalize_mineru(_v2_fixture())
        config = Config()
        matcher = Matcher(config, gateway=type("G", (), {"embedding_available": False})())
        catalog_items = [
            TocItem("第一章 绪论", 1),
            TocItem("1.1 研究背景", 2),
            TocItem("第二章 方法", 1),
        ]
        # 修改正文标题以触发弱匹配
        pages[3].title_blocks()[0].text = "研究背景简介"
        matches, content_blocks, stats = matcher.match(catalog_items, pages, {1})
        self.assertEqual(matches[0].kind, "strong")
        self.assertEqual(matches[1].kind, "weak")
        self.assertEqual(matches[2].kind, "strong")
        self.assertEqual(stats["weak_count"], 1)
        self.assertEqual(len({m.content_index for m in matches if m.content_index >= 0}), 3)

    def test_one_to_one(self):
        from pdfbookparser.matcher import TitleMatcher as Matcher
        from pdfbookparser.models import TocItem

        pages, _ = normalize_mineru(_v2_fixture())
        config = Config()
        matcher = Matcher(config, gateway=type("G", (), {"embedding_available": False})())
        catalog_items = [TocItem("第一章 绪论", 1), TocItem("第一章 绪论", 1)]
        matches, _, _ = matcher.match(catalog_items, pages, {1})
        matched = [m for m in matches if m.content_index >= 0]
        self.assertEqual(len(matched), 1)
        self.assertEqual(len({m.content_index for m in matched}), 1)


class BackfillTest(unittest.TestCase):
    def test_cross_page_content_belongs_to_previous_title(self):
        pages, _ = normalize_mineru(_v2_fixture())
        config = Config()
        sections, preamble = build_content_sections(pages[2:], set(), config)
        self.assertEqual(preamble, [])
        self.assertEqual([s.title for s in sections], ["第一章 绪论", "1.1 背景", "第二章 方法"])
        self.assertEqual([b.text for b in sections[0].blocks], ["绪论正文", "跨页内容"])
        self.assertEqual([b.text for b in sections[1].blocks], ["背景正文"])


class TitleExpansionTest(unittest.TestCase):
    def test_expanded_short_heading_and_level(self):
        from pdfbookparser.backfill import infer_heading

        self.assertEqual(infer_heading("卷八十六"), (1, "volume"))
        self.assertEqual(infer_heading("第七章 标题"), (1, "chapter"))
        self.assertEqual(infer_heading("1.2 背景"), (2, "numbered"))
        self.assertEqual(infer_heading("附录一"), (1, "appendix"))
        self.assertIsNone(infer_heading("第七章讨论了很多问题"))
        self.assertIsNone(infer_heading("这是一个普通正文句子。"))

        pages, _ = normalize_mineru(_gap_fixture())
        config = Config(expand_title_candidates=True)
        sections, _ = build_content_sections(pages, {1}, config)
        titles = [section.title for section in sections]
        self.assertIn("卷八十六", titles)
        section = next(item for item in sections if item.title == "卷八十六")
        self.assertEqual(section.level, 1)
        self.assertEqual(section.title_source, "expanded")
        self.assertEqual(section.title_rule, "volume")
        self.assertEqual([block.text for block in section.blocks], ["卷内正文"])

    def test_expansion_can_be_disabled(self):
        pages, _ = normalize_mineru(_gap_fixture())
        config = Config(expand_title_candidates=False)
        sections, _ = build_content_sections(pages, {1}, config)
        self.assertNotIn("卷八十六", [section.title for section in sections])


class CatalogGapFillTest(unittest.TestCase):
    def _parse(self, gap_fill=True):
        with tempfile.TemporaryDirectory() as tmp:
            input_path = os.path.join(tmp, "content_list.json")
            with open(input_path, "w", encoding="utf-8") as fh:
                json.dump(_gap_fixture(), fh, ensure_ascii=False)
            document = parse_pdf_book(
                Config(
                    input_path=input_path,
                    output_path=os.path.join(tmp, "out.json"),
                    offline=True,
                    catalog_gap_fill=gap_fill,
                )
            )
        return document

    def test_gap_fill_inserts_inferred_between_anchors(self):
        document = self._parse(gap_fill=True)
        matching = document["metadata"]["matching"]
        self.assertEqual(matching["catalog_count"], 2)
        self.assertEqual(matching["matched_count"], 2)
        self.assertEqual(matching["inferred_count"], 1)
        self.assertEqual(matching["total_catalog_count"], 3)
        self.assertEqual(matching["unmatched_content_count"], 1)  # 封面在目录页之前
        self.assertEqual([item["title"] for item in document["inferred_sections"]], ["卷八十六"])
        inferred = document["inferred_sections"][0]
        self.assertEqual(inferred["source"], "inferred")
        self.assertEqual(inferred["insert_after"], "第一章 绪论")
        self.assertEqual(inferred["insert_before"], "第二章 方法")

        nodes = []

        def walk(node):
            nodes.append(node)
            for child in node.get("children", []):
                walk(child)

        for child in document["children"]:
            walk(child)
        inferred_node = next(node for node in nodes if node["title"] == "卷八十六")
        self.assertEqual(inferred_node["metadata"]["source"], "inferred")
        self.assertEqual(inferred_node["metadata"]["match_kind"], "inferred")
        self.assertEqual(inferred_node["content"][0]["text"], "卷内正文")
        self.assertEqual(sum(1 for node in nodes if node["metadata"].get("source") != "inferred"), 2)
        record = next(
            item for item in document["section_map"] if item["title"] == "卷八十六"
        )
        self.assertTrue(record["matched"])
        self.assertTrue(record["inferred"])
        self.assertEqual(record["match_source"], "inferred")

    def test_gap_fill_can_be_disabled(self):
        document = self._parse(gap_fill=False)
        matching = document["metadata"]["matching"]
        self.assertEqual(matching["inferred_count"], 0)
        self.assertEqual(matching["total_catalog_count"], 2)
        self.assertEqual(matching["unmatched_content_count"], 2)  # 封面 + 卷八十六
        self.assertEqual(document["inferred_sections"], [])
        self.assertIn("卷八十六", [item["title"] for item in document["unmatched_sections"]])


class EmbeddingBatchTest(unittest.TestCase):
    def test_model_gateway_records_actual_llm_calls(self):
        from pdfbookparser.llm import ModelGateway

        gateway = ModelGateway(
            Config(
                offline=False,
                llm_base_url="http://example.invalid/v1",
                llm_api_key="test",
                llm_model="test-chat",
            )
        )
        gateway._post = lambda _url, _payload: {  # type: ignore[method-assign]
            "choices": [{"message": {"content": "ok"}}]
        }
        response = gateway._chat([], "test-chat", "unit-test")
        self.assertEqual(response, "ok")
        self.assertEqual(gateway.calls["llm"], 1)
        self.assertEqual(gateway.calls["vlm"], 0)

    def test_embedding_requests_are_chunked(self):
        from pdfbookparser.llm import ModelGateway

        config = Config(
            offline=False,
            llm_base_url="http://example.invalid/v1",
            llm_api_key="test",
            llm_model="test-chat",
            embedding_model="test-embedding",
            embedding_batch_size=25,
        )
        gateway = ModelGateway(config)
        calls = []

        def fake_post(_url, payload):
            calls.append(list(payload["input"]))
            return {
                "data": [
                    {"embedding": [float(len(text)), 1.0]} for text in payload["input"]
                ]
            }

        gateway._post = fake_post  # type: ignore[method-assign]
        texts = ["标题%d" % index for index in range(60)]
        with self.assertLogs("pdfbookparser.models", level="INFO") as captured:
            vectors = gateway.embed(texts)
        self.assertIsNotNone(vectors)
        self.assertEqual(len(vectors or []), 60)
        self.assertEqual([len(batch) for batch in calls], [25, 25, 10])
        self.assertIn("embedding batch=3/3 items=10", "\n".join(captured.output))


class EndToEndTest(unittest.TestCase):
    def test_offline_v2_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_path = os.path.join(tmp, "content_list_v2.json")
            output_path = os.path.join(tmp, "out.json")
            with open(input_path, "w", encoding="utf-8") as fh:
                json.dump(_v2_fixture(), fh, ensure_ascii=False)
            config = Config(
                input_path=input_path,
                output_path=output_path,
                offline=True,
            )
            with self.assertLogs("pdfbookparser", level="INFO") as captured:
                document = parse_pdf_book(config)
            self.assertTrue(os.path.exists(output_path))
            self.assertEqual(document["toc_pages"], [1])
            self.assertEqual([child["title"] for child in document["children"]], ["第一章 绪论", "第二章 方法"])
            self.assertEqual(document["children"][0]["children"][0]["title"], "1.1 背景")
            self.assertTrue(document["children"][0]["content"])
            self.assertIn("section_map", document)
            self.assertIn("title_usage_counter", document)
            self.assertFalse(document["metadata"]["model"]["llm_executed"])
            log_text = "\n".join(captured.output)
            self.assertIn("page=002 llm=toc", log_text)
            self.assertIn("fusion mode=", log_text)
            self.assertIn("matching summary", log_text)


class UploadValidationTest(unittest.TestCase):
    def test_rejects_pdf_and_json_together(self):
        from pdfbookparser.server import _parse_uploads

        with self.assertRaisesRegex(ValueError, "只上传 PDF 或"):
            _parse_uploads(
                [("book.pdf", b"%PDF-test"), ("content_list_v2.json", b"[]")],
                Config(offline=True),
            )

    def test_rejects_more_than_one_pdf(self):
        from pdfbookparser.server import _parse_uploads

        with self.assertRaisesRegex(ValueError, "只能上传一个"):
            _parse_uploads(
                [("a.pdf", b"%PDF-a"), ("b.pdf", b"%PDF-b")], Config(offline=True)
            )


class AutomaticCacheTest(unittest.TestCase):
    def test_same_pdf_reuses_full_result_and_new_pdf_misses(self):
        from pdfbookparser.server import _parse_uploads

        with tempfile.TemporaryDirectory() as tmp:
            mineru_dir = os.path.join(tmp, "mineru")
            os.makedirs(mineru_dir)
            config = Config(offline=True, mineru_api_token="test-token")
            pipeline_calls = []

            def fake_pipeline(**_kwargs):
                pipeline_calls.append(1)
                return {
                    "title": "缓存测试书",
                    "children": [],
                    "page_count": 1,
                    "section_map": [],
                    "match_table": [],
                    "metadata": {},
                }

            with patch("pdfbookparser.server._mineru_parse_pdf", return_value=_v2_fixture()) as cloud, patch(
                "pdfbookparser.server._run_pipeline", side_effect=fake_pipeline
            ):
                first, first_source = _parse_uploads(
                    [("a.pdf", b"%PDF-same-a")], config, mineru_dir, cache_dir=tmp
                )
                second, second_source = _parse_uploads(
                    [("renamed.pdf", b"%PDF-same-a")], config, mineru_dir, cache_dir=tmp
                )
                _, intermediate_source = _parse_uploads(
                    [("a.pdf", b"%PDF-same-a")],
                    Config(offline=True, mineru_api_token="test-token", expand_title_candidates=False),
                    mineru_dir,
                    cache_dir=tmp,
                )
                _, third_source = _parse_uploads(
                    [("b.pdf", b"%PDF-different-b")], config, mineru_dir, cache_dir=tmp
                )

            self.assertEqual(first_source, "mineru_api")
            self.assertEqual(second_source, "result_cache")
            self.assertEqual(intermediate_source, "mineru_cache")
            self.assertEqual(third_source, "mineru_api")
            self.assertEqual(first["title"], second["title"])
            self.assertEqual(cloud.call_count, 2)
            self.assertEqual(len(pipeline_calls), 3)

    def test_legacy_artifact_match_uses_pdf_hash_not_size(self):
        from pdfbookparser.server import _find_mineru_artifact

        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "MinerU")
            artifact_dir = os.path.join(root, "book.pdf-test")
            os.makedirs(artifact_dir)
            original = b"%PDF-same-payload"
            upload = os.path.join(tmp, "upload.pdf")
            with open(upload, "wb") as fh:
                fh.write(original)
            with open(os.path.join(artifact_dir, "book_origin.pdf"), "wb") as fh:
                fh.write(original)
            with open(os.path.join(artifact_dir, "book_content_list_v2.json"), "w") as fh:
                json.dump(_v2_fixture(), fh)

            self.assertIsNotNone(_find_mineru_artifact(upload, root))
            with open(upload, "wb") as fh:
                fh.write(b"%PDF-other-payload")
            self.assertIsNone(_find_mineru_artifact(upload, root))


if __name__ == "__main__":
    unittest.main()
