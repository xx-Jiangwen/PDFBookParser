"""Offline tests for deterministic structure-QA generation and scoring."""

import unittest

from pdfbookparser.retrieval.structqa import (
    _query_intent_valid,
    build_template_questions,
    extract_numbers,
    score_structqa_answer,
)


class StructureBackend:
    def __init__(self):
        self.nodes = {}
        self.sections = {}
        self._add("book:1", None, 1, "第一章 运动", 1, 20)
        self._add("book:2", "book:1", 2, "第一节 牛顿定律", 2, 8)
        self._add("book:3", "book:1", 2, "第二节 牛顿定律应用", 9, 14)
        self._add("book:4", "book:1", 2, "第三节 复习", 15, 20)
        self._add("book:5", None, 1, "第二章 力学", 21, 40)
        self._add("book:6", "book:5", 2, "第一节 加速度", 22, 28)
        self._add("book:7", "book:5", 2, "第二节 牛顿定律", 29, 40)
        self._add("book:8", "book:2", 3, "深入讨论", 3, 4)
        self._text("book:2", "牛顿定律讨论力和加速度。")
        self._text("book:3", "牛顿定律应用包括牛顿第二定律。")
        self._text("book:4", "本章复习。")
        self._text("book:6", "加速度描述速度变化。")
        self._text("book:7", "牛顿定律综合应用。")
        self._text("book:8", "深入讨论牛顿定律。")

    def _add(self, node_id, parent, level, title, start, end):
        self.nodes[node_id] = {
            "node_id": node_id,
            "book_id": "book",
            "parent_id": parent,
            "ord": int(node_id.split(":")[1]) - 1,
            "level": level,
            "title": title,
            "path": (
                [title]
                if parent is None
                else self.nodes[parent]["path"] + [title]
            ),
            "page_start": start,
            "page_end": end,
            "printed_page": start,
            "chunk_count": 1,
            "char_count": 100,
        }

    def _text(self, node_id, text):
        self.sections[node_id] = [
            {
                "chunk_id": node_id + ":0",
                "node_id": node_id,
                "text": text * 10,
                "char_count": len(text) * 10,
                "block_types": ["paragraph"],
                "page_start": self.nodes[node_id]["page_start"],
                "page_end": self.nodes[node_id]["page_start"],
            }
        ]

    def get_all_nodes(self, book_ids=None):
        return self.nodes

    def get_section_chunks(self, node_id, include_descendants=False):
        return self.sections.get(node_id, [])


class StructQATest(unittest.TestCase):
    def test_t5_scope_validation_accepts_title_between_chapter_and_scope(self):
        self.assertTrue(
            _query_intent_valid(
                "T5",
                "在第三章 相互作用——力中，重力如何测量？",
            )
        )
        self.assertFalse(_query_intent_valid("T5", "重力如何测量？"))
        self.assertTrue(
            _query_intent_valid(
                "T5",
                "在《廉颇蔺相如列传 第二十一》中，廉颇为何负荆请罪？",
            )
        )
        self.assertTrue(
            _query_intent_valid(
                "T6",
                "A节和B节在说明测量方法时有什么相同与不同？",
            )
        )

    def test_template_generation_is_deterministic_and_gold_is_computed(self):
        backend = StructureBackend()
        first, dropped = build_template_questions(
            backend,
            "book",
            seed=7,
            per_type=4,
        )
        second, dropped_again = build_template_questions(
            backend,
            "book",
            seed=7,
            per_type=4,
        )
        self.assertEqual(
            [(item["type"], item["text"]) for item in first],
            [(item["type"], item["text"]) for item in second],
        )
        self.assertEqual(dropped, dropped_again)
        t1 = next(item for item in first if item["type"] == "T1")
        self.assertEqual(
            t1["gold"]["titles"],
            ["第一节 牛顿定律", "第二节 牛顿定律应用", "第三节 复习"],
        )
        t2 = next(item for item in first if item["type"] == "T2")
        self.assertIn(t2["gold"]["chapter"], {"第一章 运动", "第二章 力学"})
        t3 = next(item for item in first if item["type"] == "T3")
        self.assertIn(t3["gold"]["count"], {2, 3})
        t4 = next(item for item in first if item["type"] == "T4")
        self.assertEqual(t4["gold"]["node_id"], "book:2")
        self.assertEqual(t4["gold"]["page_start"], 2)

    def test_scoring_f1_page_tolerance_and_number_extraction(self):
        t1 = {
            "type": "T1",
            "gold": {
                "titles": ["1. 重力", "2. 弹力"],
                "known_titles": ["1. 重力", "2. 弹力", "3. 摩擦力"],
                "node_id": "book:1",
                "page_start": 2,
            },
        }
        result = score_structqa_answer(
            t1,
            answer="本章包括重力；弹力。",
            citations=[],
        )
        self.assertEqual(result["t1_f1"], 1.0)
        t2 = {
            "type": "T2",
            "gold": {
                "chapter": "第四章 运动和力",
                "page_start": 99,
                "node_id": "book:2",
            },
        }
        result = score_structqa_answer(
            t2,
            answer="它属于第四章 运动和力，从第100页开始。",
            citations=[],
        )
        self.assertTrue(result["chapter_correct"])
        self.assertFalse(result["page_exact"])
        self.assertTrue(result["page_within_1"])
        self.assertIn(3.0, extract_numbers("共有三节"))
        self.assertIn(12.0, extract_numbers("第十二节"))

    def test_negative_subsection_answers_override_title_mentions(self):
        t1 = {
            "type": "T1",
            "gold": {
                "titles": ["重力", "弹力"],
                "known_titles": ["重力", "弹力"],
                "node_id": "book:1",
                "page_start": 2,
            },
        }
        wrong = score_structqa_answer(
            t1,
            answer="重力和弹力都提到了，但这一节没有小节。",
            citations=[],
        )
        self.assertEqual(wrong["t1_f1"], 0.0)
        correct = score_structqa_answer(
            t1,
            answer="本节包括重力和弹力。",
            citations=[],
        )
        self.assertEqual(correct["t1_f1"], 1.0)
        t3 = {
            "type": "T3",
            "gold": {
                "count": 3,
                "node_id": "book:1",
                "page_start": 2,
            },
        }
        self.assertEqual(
            score_structqa_answer(
                t3,
                answer="共有三节，但没有小节。",
                citations=[],
            )["automatic_score"],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
