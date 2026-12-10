"""Offline tests for bookmark-based gold drafts using synthetic PDFs."""

import tempfile
import unittest
from pathlib import Path

from pdfbookparser.outline_gold import build_outline_gold, write_outline_gold

try:
    import fitz
except ImportError:  # pragma: no cover - optional dependency
    fitz = None


def _synthetic_pdf(path, bookmarks):
    document = fitz.open()
    for _ in range(max(page for _, _, page in bookmarks) + 1):
        document.new_page(width=200, height=300)
    document.set_toc(bookmarks)
    document.save(str(path))
    document.close()


@unittest.skipUnless(fitz is not None, "PyMuPDF is optional")
class OutlineGoldTest(unittest.TestCase):
    def test_multilevel_bookmarks_and_toc_page_range(self):
        with tempfile.TemporaryDirectory() as temporary:
            pdf = Path(temporary) / "synthetic.pdf"
            _synthetic_pdf(
                pdf,
                [
                    [1, "封面", 1],
                    [1, "目录", 2],
                    [1, "第一章 合成起点", 4],
                    [2, "合成小节的开始", 4],
                    [3, "合成细节", 5],
                    [1, "后记", 6],
                ],
            )
            gold = build_outline_gold(str(pdf), "synthetic-multilevel")

        self.assertEqual(gold["toc_pdf_pages"], [2, 3])
        self.assertEqual(
            [entry["level"] for entry in gold["entries"]],
            [1, 1, 2, 3, 1],
        )
        self.assertTrue(gold["entries"][0]["outline_only"])
        self.assertFalse(gold["entries"][2]["outline_only"])
        self.assertTrue(
            all(
                entry["level_source"] == "outline"
                for entry in gold["entries"]
            )
        )

    def test_flat_numbered_bookmarks_are_derived(self):
        with tempfile.TemporaryDirectory() as temporary:
            pdf = Path(temporary) / "synthetic.pdf"
            _synthetic_pdf(
                pdf,
                [
                    [1, "目录", 1],
                    [1, "第9章 合成总览", 2],
                    [1, "第9节 合成小节", 3],
                    [1, "一、合成要点", 3],
                    [1, "习题9-1", 4],
                    [1, "总习题九", 5],
                    [1, "附录Ⅰ 合成附录", 6],
                ],
            )
            gold = build_outline_gold(str(pdf), "synthetic-flat")

        self.assertEqual(
            [entry["level"] for entry in gold["entries"]],
            [1, 2, 3, 3, 2, 1],
        )
        self.assertTrue(
            all(
                entry["level_source"] == "derived"
                for entry in gold["entries"]
            )
        )

    def test_printed_page_suffix_is_parsed_and_review_is_written(self):
        with tempfile.TemporaryDirectory() as temporary:
            pdf = Path(temporary) / "synthetic.pdf"
            output = Path(temporary) / "gold.json"
            _synthetic_pdf(
                pdf,
                [
                    [1, "目录", 1],
                    [1, "第1章 合成总览／10", 12],
                    [1, "第1节 合成小节／11", 13],
                    [1, "一、合成要点／12", 14],
                ],
            )
            gold, review_path = write_outline_gold(
                str(pdf),
                "synthetic-pages",
                str(output),
            )
            review = Path(review_path).read_text(encoding="utf-8")

        self.assertEqual(
            [entry["title"] for entry in gold["entries"]],
            ["第1章 合成总览", "第1节 合成小节", "一、合成要点"],
        )
        self.assertEqual(
            [entry["printed_page"] for entry in gold["entries"]],
            [10, 11, 12],
        )
        self.assertEqual(
            [entry["pdf_page"] for entry in gold["entries"]],
            [12, 13, 14],
        )
        self.assertIn("推导层级条目：3", review)
        self.assertIn("分段页码偏移", review)
        self.assertIn("offset 中位数", review)


if __name__ == "__main__":
    unittest.main()
