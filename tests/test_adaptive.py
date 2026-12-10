"""Offline tests for S4 routing rules, escalation and S1-toc."""

import unittest

from pdfbookparser.retrieval.adaptive import (
    classify_structure_question,
    escalation_reasons,
    run_adaptive,
    toc_prompt_context,
)

from tests.test_structqa import StructureBackend


class AdaptiveTest(unittest.TestCase):
    def test_structure_rule_table_and_escalation_conditions(self):
        for question in (
            "第三章包括哪几节？",
            "《牛顿第二定律》从第几页开始？",
            "‘加速度’最早出现在哪一节？",
            "比较两个时代的思想异同",
            "在第四章中解释这个现象",
        ):
            decision = classify_structure_question(question)
            self.assertTrue(decision["is_structure"])
            self.assertIsNotNone(decision["rule_id"])
        self.assertFalse(
            classify_structure_question("牛顿第二定律是什么？")[
                "is_structure"
            ]
        )
        reasons = escalation_reasons(
            {
                "answerable": False,
                "citations": [{"status": "unverified"}],
                "hits": [{"score": 0.01}],
            },
            score_threshold=0.02,
        )
        self.assertEqual(
            list(reasons),
            [
                "unanswerable",
                "citations_unverified",
                "low_retrieval_score",
            ],
        )

    def test_adaptive_rule_bypasses_s1_and_direct_does_not_escalate(self):
        calls = []

        def agent(**kwargs):
            calls.append(("agent", kwargs["route_decision"]))
            return {"system": "S4", **kwargs}

        def rag():
            calls.append(("rag", None))
            return {
                "answerable": True,
                "citations": [{"status": "verified"}],
                "hits": [{"score": 0.1}],
            }

        rule = run_adaptive(
            "第二章共有几节？",
            single_rag=rag,
            agent=agent,
            score_threshold=0.02,
        )
        self.assertEqual(rule["route_decision"], "rule")
        self.assertEqual(calls, [("agent", "rule")])
        calls.clear()
        direct = run_adaptive(
            "牛顿第二定律是什么？",
            single_rag=rag,
            agent=agent,
            score_threshold=0.02,
        )
        self.assertEqual(direct["route_decision"], "direct")
        self.assertEqual(calls, [("rag", None)])

    def test_s1_toc_truncates_to_two_levels(self):
        backend = StructureBackend()
        result = toc_prompt_context(
            backend,
            "book",
            max_chars=180,
        )
        self.assertTrue(result["truncated"])
        self.assertEqual(result["max_level"], 2)
        self.assertIn("第一节 牛顿定律", result["text"])
        self.assertNotIn("深入讨论", result["text"])
        self.assertLessEqual(len(result["text"]), 180)


if __name__ == "__main__":
    unittest.main()
