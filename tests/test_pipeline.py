"""离线流水线单元测试（标准库 unittest，无外部依赖）。"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import zipfile
from io import BytesIO
from unittest.mock import patch

from pdfbookparser.artifacts import render_backfill_md, render_toc_tree_md
from pdfbookparser.backfill import build_content_sections
from pdfbookparser.config import Config
from pdfbookparser.mineru import normalize_mineru
from pdfbookparser.models import (
    PAGE_TOC,
    Block,
    ContentSection,
    HeadingMatch,
    PageTypeResult,
    TocItem,
    TocNode,
)
from pdfbookparser.page_classifier import fuse_toc_pages, heuristic_page_score
from pdfbookparser.pipeline import (
    _page_offset_diagnostics,
    _refine_item_levels,
    parse_pdf_book,
)
from pdfbookparser.toc import _infer_level, numbering_level, parse_toc_text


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
        {"type": "text", "text": "补充标题", "page_idx": 3, "text_level": 1},
        {"type": "text", "text": "补充正文", "page_idx": 3},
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


def _recurring_gap_fixture():
    flat = [
        {"type": "text", "text": "封面", "page_idx": 0, "text_level": 1},
        {"type": "text", "text": "目录", "page_idx": 1, "text_level": 1},
        {
            "type": "text",
            "text": "第一章 总论 . . . 3\n第二章 方法 . . . 5",
            "page_idx": 1,
        },
        {"type": "text", "text": "第一章 总论", "page_idx": 2, "text_level": 1},
        {"type": "text", "text": "总论正文", "page_idx": 2},
        {"type": "text", "text": "问题", "page_idx": 2, "text_level": 2},
        {"type": "text", "text": "问题一", "page_idx": 2},
        {"type": "text", "text": "问题", "page_idx": 3, "text_level": 2},
        {"type": "text", "text": "问题二", "page_idx": 3},
        {"type": "text", "text": "补充小节", "page_idx": 3, "text_level": 1},
        {"type": "text", "text": "补充正文", "page_idx": 3},
        {"type": "text", "text": "问题", "page_idx": 4, "text_level": 2},
        {"type": "text", "text": "问题三", "page_idx": 4},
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
            page_blocks.append(
                {
                    "type": "title" if is_title else "paragraph",
                    "content": content,
                }
            )
        pages.append(page_blocks)
    return pages


def _multi_child_gap_fixture():
    flat = [
        {"type": "text", "text": "封面", "page_idx": 0, "text_level": 1},
        {"type": "text", "text": "目录", "page_idx": 1, "text_level": 1},
        {
            "type": "text",
            "text": "第一章 总论 . . . 3\n1. 节 A . . . 3\n2. 节 B . . . 8",
            "page_idx": 1,
        },
        {"type": "text", "text": "第一章 总论", "page_idx": 2, "text_level": 1},
        {"type": "text", "text": "1. 节 A", "page_idx": 2, "text_level": 2},
        {"type": "text", "text": "甲正文", "page_idx": 2},
        {"type": "text", "text": "小标题甲", "page_idx": 3, "text_level": 3},
        {"type": "text", "text": "乙正文", "page_idx": 3},
        {"type": "text", "text": "小标题乙", "page_idx": 4, "text_level": 3},
        {"type": "text", "text": "丙正文", "page_idx": 4},
        {"type": "text", "text": "小标题丙", "page_idx": 5, "text_level": 3},
        {"type": "text", "text": "丁正文", "page_idx": 5},
        {"type": "text", "text": "2. 节 B", "page_idx": 7, "text_level": 2},
        {"type": "text", "text": "节 B 正文", "page_idx": 7},
    ]
    pages = []
    for page_idx in range(8):
        page_blocks = []
        for block in flat:
            if block["page_idx"] != page_idx:
                continue
            is_title = bool(block.get("text_level"))
            content_key = "title_content" if is_title else "paragraph_content"
            content = {content_key: [{"type": "text", "content": block["text"]}]}
            if is_title:
                content["level"] = block["text_level"]
            page_blocks.append(
                {
                    "type": "title" if is_title else "paragraph",
                    "content": content,
                }
            )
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

    def test_numbering_level_recognizes_supported_patterns(self):
        self.assertEqual(numbering_level("第一章 运动的描述"), 1)
        self.assertEqual(numbering_level("第二篇 总论"), 1)
        self.assertEqual(numbering_level("第三部 力学"), 1)
        self.assertEqual(numbering_level("卷三"), 1)
        self.assertEqual(numbering_level("第二节 测量"), 2)
        self.assertEqual(numbering_level("1.2.3 自由落体"), 3)
        self.assertEqual(numbering_level("1. 质点 参考系"), 1)
        self.assertEqual(numbering_level("1. 质点 参考系", True), 2)
        self.assertEqual(numbering_level("2．时间 位移", True), 2)
        self.assertEqual(numbering_level("3、位置变化", True), 2)
        self.assertEqual(numbering_level("4 速度变化", True), 2)
        self.assertEqual(numbering_level("一、绪论"), 1)
        self.assertEqual(numbering_level("一、绪论", True), 2)
        self.assertIsNone(numbering_level("荆轲"))
        self.assertIsNone(numbering_level("2026 年度报告"))

    def test_offline_inference_does_not_accumulate_short_title_depth(self):
        self.assertEqual(_infer_level("荆轲", 2), 1)
        self.assertEqual(
            _infer_level(
                "郭舍人",
                2,
                previous_non_numbered_level=2,
                has_numbering=True,
            ),
            2,
        )

    def test_physical_fallback_levels_are_stable(self):
        text = "\n".join(
            [
                "致同学们",
                "序言 物理学",
                "第一章 运动的描述",
                "1. 质点 参考系",
                "2. 时间 位移",
                "第二章 匀变速直线运动",
                "1. 实验",
                "2. 自由落体运动",
                "课题研究",
                "学生实验",
                "索引",
            ]
        )
        items = parse_toc_text(text)
        self.assertEqual(
            [item.level for item in items],
            [1, 1, 1, 2, 2, 1, 2, 2, 1, 1, 1],
        )

    def test_refine_only_relative_fallback_items(self):
        section_levels = [1, 2, 1, 2, 2]
        sections = [
            ContentSection(
                title="章节%d" % index,
                level=level,
                title_page_idx=index,
                title_block=Block(index, 0, "title", "章节%d" % index, level),
            )
            for index, level in enumerate(section_levels)
        ]
        items = [
            TocItem("第一章", 2, source="llm"),
            TocItem("1. 小节", 1, source="llm"),
            TocItem("孟尝君列传", 1, source="fallback"),
            TocItem("荆轲", 1, source="fallback"),
            TocItem("郭舍人", 1, source="fallback"),
        ]
        matches = [
            HeadingMatch(index, index, 1.0, "strong")
            for index in range(len(items))
        ]
        changes = _refine_item_levels(items, matches, sections)
        self.assertEqual([item.level for item in items], [2, 1, 1, 2, 2])
        self.assertEqual([change["title"] for change in changes], ["荆轲", "郭舍人"])
        self.assertTrue(all(change["reason"] for change in changes))

    def test_page_offset_diagnostics_reports_coverage_median_and_outliers(self):
        items = [
            TocItem("第一章", 1, page_no=3),
            TocItem("第二章", 1, page_no=9),
            TocItem("第三章", 1, page_no=15),
            TocItem("无页码", 1),
        ]
        sections = [
            ContentSection(
                "正文%d" % index,
                1,
                page_idx,
                Block(page_idx, 0, "title", "正文%d" % index),
            )
            for index, page_idx in enumerate([8, 14, 24])
        ]
        matches = [
            HeadingMatch(0, 0, 1.0, "strong"),
            HeadingMatch(1, 1, 1.0, "strong"),
            HeadingMatch(2, 2, 1.0, "strong"),
        ]
        diagnostics = _page_offset_diagnostics(items, matches, sections)
        self.assertEqual(diagnostics["with_page_no"], 3)
        self.assertEqual(diagnostics["coverage"], 0.75)
        self.assertEqual(diagnostics["median"], 6.0)
        self.assertEqual(diagnostics["distribution"], {"6": 2, "10": 1})
        self.assertEqual(diagnostics["outlier_count"], 1)
        self.assertEqual(diagnostics["outliers"][0]["title"], "第三章")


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

    def test_gap_fill_inserts_inferred_and_merges_volume_prefix(self):
        document = self._parse(gap_fill=True)
        matching = document["metadata"]["matching"]
        self.assertEqual(matching["catalog_count"], 2)
        self.assertEqual(matching["matched_count"], 2)
        self.assertEqual(matching["inferred_count"], 1)
        self.assertEqual(matching["total_catalog_count"], 3)
        self.assertEqual(matching["unmatched_content_count"], 1)  # 封面在目录页之前
        self.assertEqual([item["title"] for item in document["inferred_sections"]], ["补充标题"])
        inferred = document["inferred_sections"][0]
        self.assertEqual(inferred["source"], "inferred")
        self.assertEqual(inferred["insert_after"], "第一章 绪论")
        self.assertEqual(inferred["insert_before"], "第二章 方法")
        self.assertEqual(inferred["level"], 2)
        gap_fill = document["metadata"]["gap_fill"]
        self.assertEqual(gap_fill["merged_prefix"][0]["title"], "卷八十六")
        self.assertEqual(gap_fill["merged_prefix"][0]["merged_into"], "第二章 方法")

        nodes = []

        def walk(node):
            nodes.append(node)
            for child in node.get("children", []):
                walk(child)

        for child in document["children"]:
            walk(child)
        inferred_node = next(node for node in nodes if node["title"] == "补充标题")
        self.assertEqual(inferred_node["metadata"]["source"], "inferred")
        self.assertEqual(inferred_node["metadata"]["match_kind"], "inferred")
        self.assertEqual(inferred_node["content"][0]["text"], "补充正文")
        anchor = next(node for node in nodes if node["title"] == "第二章 方法")
        self.assertEqual(anchor["metadata"]["title_prefix"], "卷八十六")
        self.assertEqual(
            [block["text"] for block in anchor["content"][:2]],
            ["卷八十六", "卷内正文"],
        )
        self.assertEqual(sum(1 for node in nodes if node["metadata"].get("source") != "inferred"), 2)
        record = next(
            item for item in document["section_map"] if item["title"] == "补充标题"
        )
        self.assertTrue(record["matched"])
        self.assertTrue(record["inferred"])
        self.assertEqual(record["match_source"], "inferred")
        prefix_record = next(
            item for item in document["section_map"] if item["title"] == "卷八十六"
        )
        self.assertEqual(prefix_record["match_source"], "merged_prefix")
        self.assertEqual(prefix_record["merged_into"], "第二章 方法")

    def test_gap_fill_can_be_disabled(self):
        document = self._parse(gap_fill=False)
        matching = document["metadata"]["matching"]
        self.assertEqual(matching["inferred_count"], 0)
        self.assertEqual(matching["total_catalog_count"], 2)
        self.assertEqual(matching["unmatched_content_count"], 3)
        self.assertEqual(document["inferred_sections"], [])
        self.assertIn("卷八十六", [item["title"] for item in document["unmatched_sections"]])

    def test_recurring_sections_merge_without_losing_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_path = os.path.join(tmp, "content_list.json")
            with open(input_path, "w", encoding="utf-8") as fh:
                json.dump(_recurring_gap_fixture(), fh, ensure_ascii=False)
            document = parse_pdf_book(
                Config(
                    input_path=input_path,
                    output_path=os.path.join(tmp, "out.json"),
                    offline=True,
                    gap_fill_recurring_min=3,
                )
            )

        gap_fill = document["metadata"]["gap_fill"]
        self.assertEqual([item["title"] for item in gap_fill["inserted"]], ["补充小节"])
        self.assertEqual(gap_fill["recurring_titles"], {"问题": 3})
        self.assertEqual(len(gap_fill["merged_recurring"]), 3)
        self.assertEqual(len(gap_fill["merged_prefix"]), 0)
        self.assertFalse(
            any(item["level"] == 1 for item in gap_fill["inserted"])
        )
        recurring_records = [
            item
            for item in document["section_map"]
            if item["title"] == "问题"
        ]
        self.assertEqual(len(recurring_records), 3)
        self.assertEqual(
            [item["merged_into"] for item in recurring_records],
            ["第一章 总论", "第一章 总论", "补充小节"],
        )
        self.assertTrue(
            all(
                item["match_source"] == "merged_into_previous"
                for item in recurring_records
            )
        )

        content_blocks = list(document["front_matter"])
        stack = list(document["children"])
        while stack:
            node = stack.pop()
            content_blocks.extend(node["content"])
            stack.extend(node["children"])
        for section in document["unmatched_sections"]:
            content_blocks.extend(section["content"])

        expected = 6 + 3
        self.assertEqual(len(content_blocks), expected)
        texts = {block["text"] for block in content_blocks}
        self.assertTrue(
            {"总论正文", "问题一", "问题二", "补充正文", "问题三", "方法正文"}
            .issubset(texts)
        )

    def test_inserted_level_is_constrained_relative_to_catalog(self):
        from pdfbookparser.backfill import _insertion_level

        previous = TocNode("第一章", 1)
        unnumbered = ContentSection(
            "补充小节",
            1,
            3,
            Block(3, 0, "title", "补充小节", 1),
        )
        numbered_chapter = ContentSection(
            "第五章 新章",
            2,
            4,
            Block(4, 0, "title", "第五章 新章", 2),
        )
        numbered_section = ContentSection(
            "1. 子节",
            1,
            5,
            Block(5, 0, "title", "1. 子节", 1),
        )
        self.assertEqual(_insertion_level(unnumbered, previous), 2)
        self.assertEqual(_insertion_level(numbered_chapter, previous), 1)
        self.assertEqual(_insertion_level(numbered_section, previous), 2)

    def test_consecutive_same_level_gaps_stay_under_nearest_section(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_path = os.path.join(tmp, "content_list.json")
            with open(input_path, "w", encoding="utf-8") as fh:
                json.dump(_multi_child_gap_fixture(), fh, ensure_ascii=False)
            document = parse_pdf_book(
                Config(
                    input_path=input_path,
                    output_path=os.path.join(tmp, "out.json"),
                    offline=True,
                )
            )

        chapter = next(
            child for child in document["children"]
            if child["title"] == "第一章 总论"
        )
        self.assertEqual(
            [child["title"] for child in chapter["children"]],
            ["1. 节 A", "2. 节 B"],
        )
        section_a = chapter["children"][0]
        self.assertEqual(
            [child["title"] for child in section_a["children"]],
            ["小标题甲", "小标题乙", "小标题丙"],
        )
        self.assertEqual(
            [child["page_start"] for child in section_a["children"]],
            [3, 4, 5],
        )

        rows = []

        def walk(node, depth=0):
            for child in node["children"]:
                rows.append((depth + 1, child["level"], child["page_start"]))
                walk(child, depth + 1)

        walk(document)
        self.assertTrue(all(depth == level for depth, level, _ in rows))
        pages = [page for _, _, page in rows if page is not None]
        self.assertEqual(pages, sorted(pages))
        self.assertEqual(
            document["metadata"]["gap_fill"]["invariant_violations"],
            0,
        )

    def test_tree_invariant_check_detects_depth_and_page_order(self):
        from pdfbookparser.backfill import _with_tree_invariants

        root = TocNode(
            title="根",
            level=0,
            children=[
                TocNode(
                    title="层级错误",
                    level=2,
                    page_start=5,
                    children=[
                        TocNode(title="子节点", level=3, page_start=6),
                    ],
                ),
                TocNode(title="页序倒退", level=2, page_start=4),
            ],
        )
        result = _with_tree_invariants(root, {})
        types = {
            item["type"]
            for item in result["invariant_violation_details"]
        }
        self.assertEqual(result["invariant_violations"], 4)
        self.assertEqual(types, {"depth_level_mismatch", "page_order"})


class ArtifactRenderingTest(unittest.TestCase):
    def test_tree_and_backfill_show_prefix_reason_and_merged_fields(self):
        root = TocNode(
            title="根",
            level=0,
            children=[
                TocNode(
                    title="孟尝君列传 第十五",
                    level=1,
                    metadata={
                        "source": "llm",
                        "title_prefix": "卷七十五",
                    },
                )
            ],
        )
        tree_markdown = render_toc_tree_md(root)
        self.assertIn("[卷七十五] 孟尝君列传 第十五", tree_markdown)

        backfill_markdown = render_backfill_md(
            [
                {
                    "title": "荆轲",
                    "old_level": 1,
                    "new_level": 2,
                    "reason": "正文更深",
                }
            ],
            {
                "inserted": [
                    {
                        "title": "补充小节",
                        "level": 2,
                        "catalog_parent": "第一章",
                        "page_start": 3,
                        "page_end": 3,
                    }
                ],
                "merged_recurring": [
                    {
                        "title": "问题",
                        "merged_into": "第一章",
                        "page_start": 3,
                    }
                ],
                "merged_prefix": [
                    {
                        "title": "卷七十五",
                        "merged_into": "孟尝君列传 第十五",
                        "page_start": 5,
                    }
                ],
                "recurring_titles": {"问题": 3},
                "invariant_violations": 1,
                "invariant_violation_details": [
                    {
                        "type": "depth_level_mismatch",
                        "title": "参考系",
                        "depth": 1,
                        "level": 3,
                        "page_start": 16,
                    }
                ],
            },
        )
        self.assertIn("荆轲：L1 → L2；正文更深", backfill_markdown)
        self.assertIn("并入「第一章」", backfill_markdown)
        self.assertIn("孟尝君列传 第十五」的 title_prefix", backfill_markdown)
        self.assertIn("问题：3 次", backfill_markdown)
        self.assertIn("违反数：1", backfill_markdown)
        self.assertIn("参考系，depth=1，level=3", backfill_markdown)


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
    def test_local_mineru_provider_is_reported(self):
        from pdfbookparser.server import _parse_uploads

        with tempfile.TemporaryDirectory() as tmp:
            config = Config(
                offline=True,
                mineru_backend="local",
                mineru_local_url="http://192.168.1.2:8000",
            )
            document = {
                "title": "本地 MinerU",
                "children": [],
                "page_count": 1,
                "section_map": [],
                "match_table": [],
                "metadata": {},
            }
            with patch(
                "pdfbookparser.server.parse_pdf_with_mineru",
                return_value=(
                    _v2_fixture(),
                    {"provider": "local", "task_id": "local-task"},
                ),
            ), patch(
                "pdfbookparser.server._run_pipeline",
                return_value=document,
            ):
                _, source = _parse_uploads(
                    [("local.pdf", b"%PDF-local-provider")],
                    config,
                    None,
                    cache_dir=tmp,
                )
            self.assertEqual(source, "mineru_local")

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

            with patch(
                "pdfbookparser.server.parse_pdf_with_mineru",
                return_value=(_v2_fixture(), {"provider": "cloud"}),
            ) as cloud, patch(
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
