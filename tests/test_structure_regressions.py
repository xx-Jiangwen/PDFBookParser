"""Regression tests for chapter, appendix, front-matter and tail hierarchy.

All fixtures are synthetic; they reproduce OCR and layout shapes seen in real
textbooks (a dropped ``第``, an ``对录`` misread of ``附录``, roman front-matter
page numbers, untitled tail pages) without reusing any book text.
"""

import json
import os
import tempfile
import unittest

from pdfbookparser.config import Config
from pdfbookparser.llm import ModelGateway
from pdfbookparser.matcher import TitleMatcher
from pdfbookparser.models import Block, PageData, TocItem
from pdfbookparser.pipeline import parse_pdf_book
from pdfbookparser.toc import is_front_back_matter, numbering_level, parse_toc_text


def _content_list(flat, page_count):
    pages = []
    for page_idx in range(page_count):
        page_blocks = []
        for text, block_page, level in flat:
            if block_page != page_idx:
                continue
            key = "title_content" if level else "paragraph_content"
            content = {key: [{"type": "text", "content": text}]}
            if level:
                content["level"] = level
            page_blocks.append({"type": "title" if level else "paragraph", "content": content})
        pages.append(page_blocks)
    return pages


def _parse(flat, page_count):
    with tempfile.TemporaryDirectory() as tmp:
        input_path = os.path.join(tmp, "content_list_v2.json")
        with open(input_path, "w", encoding="utf-8") as fh:
            json.dump(_content_list(flat, page_count), fh, ensure_ascii=False)
        return parse_pdf_book(
            Config(
                input_path=input_path,
                output_path=os.path.join(tmp, "out.json"),
                offline=True,
                document_title="合成教材",
            )
        )


def _rows(document):
    rows = []

    def walk(node, depth, parent):
        for child in node.get("children", []):
            rows.append((depth + 1, child, parent))
            walk(child, depth + 1, child)

    walk(document, 0, document)
    return rows


def _node(document, title):
    for depth, node, parent in _rows(document):
        if node["title"] == title:
            return depth, node, parent
    raise AssertionError("missing node %s" % title)


def _toc(lines):
    return "\n".join("%s . . . %s" % (title, page) for title, page in lines)


# Printed page n is physical page_idx n + 2 in both synthetic books.
def _matched_tail_book():
    toc = _toc(
        [
            ("前言", "iii"),
            ("第1章 基础", 1),
            ("1.1 概念", 1),
            ("1.2 方法", 2),
            ("2章 进阶", 3),
            ("2.1 模型", 3),
            ("2.2 训练", 4),
            ("对录A 推导", 5),
            ("A.1 正向", 5),
            ("A.2 反向", 6),
            ("A.3 小结", 6),
            ("参考文献", 7),
        ]
    )
    flat = [
        ("合成教材", 0, 1),
        ("目录", 1, 1),
        (toc, 1, None),
        ("前言", 2, 1),
        ("前言正文", 2, None),
        ("本书理念", 2, 2),
        ("理念正文", 2, None),
        ("阅读方法", 2, 2),
        ("方法正文", 2, None),
        ("第1章 基础", 3, 1),
        ("基础正文", 3, None),
        ("1.1 概念", 3, 2),
        ("概念正文", 3, None),
        ("1.2 方法", 4, 2),
        ("方法说明", 4, None),
        ("第2章 进阶", 5, 1),
        ("进阶正文", 5, None),
        ("2.1 模型", 5, 2),
        ("模型正文", 5, None),
        ("2.2 训练", 6, 2),
        ("训练正文", 6, None),
        ("附录A 推导", 7, 1),
        ("推导正文", 7, None),
        ("A.1 正向", 7, 2),
        ("正向正文", 7, None),
        ("A.2 反向", 8, 2),
        ("反向正文", 8, None),
        ("A.3 小结", 8, 2),
        ("小结正文", 8, None),
        ("参考文献", 9, 1),
        ("文献说明", 9, None),
        ("数据集", 9, 2),
        ("数据集条目", 9, None),
        ("工具", 9, 2),
        ("工具条目", 9, None),
        ("合成教材", 10, 1),
        ("封底宣传语", 10, None),
    ]
    return flat, 11


def _unmatched_tail_book():
    toc = _toc(
        [
            ("第1章 基础", 1),
            ("1.1 概念", 1),
            ("1.2 方法", 2),
            ("第2章 进阶", 3),
            ("2.1 模型", 3),
            ("附录A 推导", 4),
            ("A.1 正向", 4),
            ("附录C 补充", 5),
            ("C.1 接口", 5),
            ("后记", 6),
            ("参考文献", 7),
        ]
    )
    flat = [
        ("合成教材", 0, 1),
        ("目录", 1, 1),
        (toc, 1, None),
        # Front matter absent from the TOC and tagged one level too deep.
        ("前言", 2, 2),
        ("前言正文", 2, None),
        ("小节一", 2, 2),
        ("小节一正文", 2, None),
        ("小节二", 2, 2),
        ("小节二正文", 2, None),
        ("第1章 基础", 3, 1),
        ("基础正文", 3, None),
        ("1.1 概念", 3, 2),
        ("概念正文", 3, None),
        ("1.2 方法", 4, 2),
        ("方法说明", 4, None),
        ("第2章 进阶", 5, 1),
        ("进阶正文", 5, None),
        ("2.1 模型", 5, 2),
        ("模型正文", 5, None),
        ("附录A 推导", 6, 1),
        ("推导正文", 6, None),
        ("A.1 正向", 6, 2),
        ("正向正文", 6, None),
        # No 附录C, 后记 or 参考文献 heading was extracted from the body.
        ("C.1 接口", 7, 2),
        ("接口正文", 7, None),
        ("致谢", 8, 2),
        ("致谢正文", 8, None),
        ("数据集", 9, 2),
        ("数据集条目", 9, None),
        ("工具", 9, 2),
        ("工具条目", 9, None),
    ]
    return flat, 10


class TocNumberingTests(unittest.TestCase):
    def test_chapter_with_and_without_di_prefix_are_level_one(self):
        self.assertEqual(numbering_level("第3章 网络"), 1)
        self.assertEqual(numbering_level("3章 网络"), 1)
        self.assertEqual(numbering_level("12章 总结"), 1)
        self.assertIsNone(numbering_level("3章节练习说明"))
        items = parse_toc_text(_toc([("第2章 起步", 10), ("2.1 小节", 10), ("3章 网络", 20), ("3.1 小节", 20)]))
        self.assertEqual([(item.title, item.level) for item in items], [
            ("第2章 起步", 1),
            ("2.1 小节", 2),
            ("3章 网络", 1),
            ("3.1 小节", 2),
        ])

    def test_appendix_and_letter_numbering(self):
        self.assertEqual(numbering_level("附录A 推导"), 1)
        self.assertEqual(numbering_level("附录B运行环境"), 1)
        self.assertEqual(numbering_level("A.1 正向"), 2)
        self.assertEqual(numbering_level("B.2.1 细节"), 3)

    def test_ocr_damaged_appendix_label_is_promoted_by_its_children(self):
        items = parse_toc_text(
            _toc(
                [
                    ("8.6 小结", 260),
                    ("对录A 推导", 267),
                    ("A.1 正向", 268),
                    ("A.2 反向", 270),
                    ("A.3 小结", 277),
                    ("参考文献", 279),
                ]
            )
        )
        self.assertEqual([(item.title, item.level) for item in items], [
            ("8.6 小结", 2),
            ("对录A 推导", 1),
            ("A.1 正向", 2),
            ("A.2 反向", 2),
            ("A.3 小结", 2),
            ("参考文献", 1),
        ])

    def test_unrelated_label_does_not_promote(self):
        items = parse_toc_text(_toc([("1.1 概念", 1), ("对录B 推导", 5), ("A.1 正向", 5)]))
        self.assertEqual(items[1].level, 2)

    def test_roman_front_matter_page_is_stripped_from_title(self):
        items = parse_toc_text(_toc([("译者序", "xiii"), ("前言", "xv"), ("第1章 入门", 1)]))
        self.assertEqual([item.title for item in items], ["译者序", "前言", "第1章 入门"])
        self.assertEqual([item.page_no for item in items], [None, None, 1])
        self.assertTrue(is_front_back_matter("后记"))
        self.assertFalse(is_front_back_matter("后记与展望的讨论"))


class PreTocWeakMatchTests(unittest.TestCase):
    def test_weak_match_does_not_land_before_toc_pages(self):
        pages = [
            PageData(0, [Block(0, 0, "title", "译者介绍")]),
            PageData(1, [Block(1, 0, "paragraph", "目录")]),
            PageData(2, [Block(2, 0, "title", "第1章 入门")]),
        ]
        config = Config(offline=True, strong_threshold=0.9, weak_threshold=0.1)
        matches, _, _ = TitleMatcher(config, ModelGateway(config)).match(
            [TocItem("译者序", 1), TocItem("第1章 入门", 1)], pages, {1}
        )
        self.assertEqual(matches[0].content_index, -1)
        self.assertEqual(matches[1].content_index, 1)

    def test_strong_match_before_toc_is_still_allowed(self):
        pages = [
            PageData(0, [Block(0, 0, "title", "前言")]),
            PageData(1, [Block(1, 0, "paragraph", "目录")]),
            PageData(2, [Block(2, 0, "title", "第1章 入门")]),
        ]
        config = Config(offline=True)
        matches, _, _ = TitleMatcher(config, ModelGateway(config)).match(
            [TocItem("前言", 1), TocItem("第1章 入门", 1)], pages, {1}
        )
        self.assertEqual(matches[0].content_index, 0)


class MatchedTailStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = _parse(*_matched_tail_book())

    def test_top_level_titles(self):
        self.assertEqual(
            [child["title"] for child in self.document["children"]],
            ["前言", "第1章 基础", "2章 进阶", "对录A 推导", "参考文献", "合成教材"],
        )

    def test_chapter_without_di_is_not_nested_under_previous_chapter(self):
        depth, node, parent = _node(self.document, "2章 进阶")
        self.assertIs(parent, self.document)
        self.assertEqual((depth, node["level"]), (1, 1))
        self.assertEqual([child["title"] for child in node["children"]], ["2.1 模型", "2.2 训练"])

    def test_ocr_appendix_is_top_level_with_lettered_children(self):
        depth, node, parent = _node(self.document, "对录A 推导")
        self.assertIs(parent, self.document)
        self.assertEqual(
            [(child["title"], child["level"]) for child in node["children"]],
            [("A.1 正向", 2), ("A.2 反向", 2), ("A.3 小结", 2)],
        )

    def test_preface_subsections_are_children_with_consistent_level(self):
        _, preface, parent = _node(self.document, "前言")
        self.assertIs(parent, self.document)
        self.assertEqual(preface["metadata"].get("source"), "fallback")
        self.assertEqual(
            [(child["title"], child["level"]) for child in preface["children"]],
            [("本书理念", 2), ("阅读方法", 2)],
        )

    def test_bibliography_keeps_category_headings_as_content(self):
        _, references, _ = _node(self.document, "参考文献")
        self.assertEqual(references["children"], [])
        texts = [block["text"] for block in references["content"]]
        for text in ("数据集", "数据集条目", "工具", "工具条目"):
            self.assertIn(text, texts)
        self.assertNotIn("封底宣传语", texts)

    def test_back_cover_is_separate_top_level_node(self):
        back = self.document["children"][-1]
        self.assertEqual(back["metadata"].get("role"), "back_cover")
        self.assertEqual(back["level"], 1)
        self.assertEqual([block["text"] for block in back["content"]], ["封底宣传语"])

    def test_no_depth_level_mismatch(self):
        mismatches = [
            node["title"] for depth, node, _ in _rows(self.document) if depth != node["level"]
        ]
        self.assertEqual(mismatches, [])
        self.assertEqual(self.document["metadata"]["gap_fill"]["invariant_violations"], 0)


class UnmatchedTailStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = _parse(*_unmatched_tail_book())

    def test_top_level_titles(self):
        self.assertEqual(
            [child["title"] for child in self.document["children"]],
            ["前言", "第1章 基础", "第2章 进阶", "附录A 推导", "附录C 补充", "后记", "参考文献"],
        )

    def test_untocced_preface_is_a_root_container_with_level_one(self):
        depth, preface, parent = _node(self.document, "前言")
        self.assertIs(parent, self.document)
        self.assertEqual((depth, preface["level"]), (1, 1))
        self.assertEqual(
            [(child["title"], child["level"]) for child in preface["children"]],
            [("小节一", 2), ("小节二", 2)],
        )

    def test_unmatched_appendix_keeps_its_children(self):
        _, appendix, parent = _node(self.document, "附录C 补充")
        self.assertIs(parent, self.document)
        self.assertEqual([child["title"] for child in appendix["children"]], ["C.1 接口"])
        _, interface, _ = _node(self.document, "C.1 接口")
        self.assertEqual(interface["children"], [])

    def test_unmatched_back_matter_is_anchored_by_printed_page(self):
        _, afterword, _ = _node(self.document, "后记")
        self.assertTrue(afterword["metadata"].get("page_estimated"))
        self.assertEqual([child["title"] for child in afterword["children"]], ["致谢"])
        _, references, _ = _node(self.document, "参考文献")
        self.assertEqual(references["children"], [])
        texts = [block["text"] for block in references["content"]]
        self.assertIn("数据集", texts)
        self.assertIn("工具条目", texts)

    def test_no_depth_level_mismatch(self):
        mismatches = [
            node["title"] for depth, node, _ in _rows(self.document) if depth != node["level"]
        ]
        self.assertEqual(mismatches, [])
        self.assertEqual(self.document["metadata"]["gap_fill"]["invariant_violations"], 0)


if __name__ == "__main__":
    unittest.main()
