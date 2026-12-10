"""Offline tests for gold drafting and evaluation reports."""

import json
import tempfile
import unittest
from pathlib import Path

from pdfbookparser.evaluation import (
    align_sequences,
    evaluate_runs,
    load_gold,
    normalize_eval_title,
    render_report_markdown,
    resolve_run,
    write_gold_draft,
)

_FIXTURES = Path(__file__).parent / "fixtures" / "eval"


class EvaluationAlignmentTest(unittest.TestCase):
    def test_numbered_dot_normalization(self):
        self.assertEqual(
            normalize_eval_title("1. 质点 参考系"),
            normalize_eval_title("1．质点 参考系"),
        )
        self.assertEqual(
            normalize_eval_title("1. 质点 参考系"),
            normalize_eval_title("1 质点 参考系"),
        )

    def test_lcs_handles_missing_extra_and_duplicate_titles(self):
        expected = ["1. 标题", "练习与应用", "练习与应用", "漏抽"]
        predicted = ["1 标题", "误抽", "练习与应用", "练习与应用"]
        pairs = align_sequences(
            expected,
            predicted,
            lambda left, right: (
                normalize_eval_title(left) == normalize_eval_title(right)
            ),
        )
        self.assertEqual(pairs, [(0, 0), (1, 2), (2, 3)])


class EvaluationMetricsTest(unittest.TestCase):
    def setUp(self):
        self.gold = load_gold(str(_FIXTURES / "gold.json"))

    def test_metrics_and_traceable_errors(self):
        report = evaluate_runs(
            self.gold,
            [str(_FIXTURES / "result.json")],
            allow_draft=True,
        )
        run = report["runs"][0]
        self.assertTrue(report["draft_based"])
        self.assertEqual(run["toc_page_detection"]["precision"], 1.0)
        self.assertEqual(run["toc_page_detection"]["recall"], 1.0)
        self.assertEqual(run["entry_extraction"]["matched"], 3)
        self.assertEqual(run["entry_extraction"]["precision"], 0.75)
        self.assertEqual(run["entry_extraction"]["recall"], 1.0)
        self.assertEqual(run["level_accuracy"]["accuracy"], 1.0)
        self.assertEqual(run["printed_page_accuracy"]["accuracy"], 1.0)
        self.assertEqual(run["printed_page_accuracy"]["prediction_coverage"], 0.75)
        self.assertEqual(run["anchor_accuracy"]["exact_accuracy"], 1.0)
        self.assertEqual(run["anchor_accuracy"]["within_one_accuracy"], 1.0)
        self.assertEqual(run["section_fill"]["precision"], 0.5)
        self.assertEqual(run["section_fill"]["recall"], 1.0)
        self.assertEqual(run["structure"]["violations"], 0)
        self.assertEqual(
            [item["title"] for item in run["errors"]["extra_entries"]],
            ["多余条目"],
        )
        self.assertEqual(
            [item["title"] for item in run["errors"]["extra_sections"]],
            ["误抽小节"],
        )

    def test_error_metrics_include_level_page_and_anchor_deviations(self):
        report = evaluate_runs(
            self.gold,
            [str(_FIXTURES / "result_mismatch.json")],
            allow_draft=True,
        )
        run = report["runs"][0]
        self.assertEqual(run["toc_page_detection"]["f1"], 0.0)
        self.assertEqual(len(run["errors"]["level_mismatches"]), 1)
        self.assertEqual(len(run["errors"]["printed_page_mismatches"]), 1)
        self.assertEqual(
            [item["title"] for item in run["errors"]["anchor_deviations_gt1"]],
            ["练习与应用"],
        )

    def test_draft_requires_explicit_allow(self):
        with self.assertRaisesRegex(ValueError, "reviewed=false"):
            evaluate_runs(self.gold, [str(_FIXTURES / "result.json")])

    def test_artifacts_directory_uses_sibling_json_and_cost(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result_path = root / "synthetic.json"
            result_path.write_text(
                (_FIXTURES / "result.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            artifacts = root / "synthetic.artifacts"
            artifacts.mkdir()
            (artifacts / "00_run.json").write_text(
                json.dumps(
                    {
                        "calls": {"llm": 4, "vlm": 2, "embedding": 3},
                        "token_usage": {"total_tokens": 123},
                        "stage_elapsed_seconds": {"total": 9.5},
                    }
                ),
                encoding="utf-8",
            )
            run = resolve_run(str(artifacts))
            self.assertEqual(run["json_path"], str(result_path))
            report = evaluate_runs(self.gold, [str(artifacts)], allow_draft=True)
            cost = report["runs"][0]["cost"]
            self.assertEqual(cost["llm_calls"], 4)
            self.assertEqual(cost["vlm_calls"], 2)
            self.assertEqual(cost["total_tokens"], 123)
            self.assertEqual(cost["elapsed_seconds"], 9.5)

    def test_sections_field_absent_skips_fill_evaluation(self):
        raw_gold = json.loads(
            (_FIXTURES / "gold.json").read_text(encoding="utf-8")
        )
        raw_gold.pop("sections")
        report = evaluate_runs(
            raw_gold,
            [str(_FIXTURES / "result.json")],
            allow_draft=True,
        )
        section_fill = report["runs"][0]["section_fill"]
        self.assertFalse(report["gold"]["sections_declared"])
        self.assertFalse(section_fill["enabled"])
        self.assertIsNone(section_fill["precision"])
        self.assertIsNone(section_fill["recall"])
        self.assertIsNone(section_fill["extra_nodes"])
        self.assertEqual(report["runs"][0]["errors"]["extra_sections"], [])

    def test_declared_empty_sections_penalize_all_inferred_nodes(self):
        raw_gold = json.loads(
            (_FIXTURES / "gold.json").read_text(encoding="utf-8")
        )
        raw_gold["sections"] = []
        report = evaluate_runs(
            raw_gold,
            [str(_FIXTURES / "result.json")],
            allow_draft=True,
        )
        run = report["runs"][0]
        self.assertTrue(report["gold"]["sections_declared"])
        self.assertEqual(run["section_fill"]["precision"], 0.0)
        self.assertIsNone(run["section_fill"]["recall"])
        self.assertEqual(run["section_fill"]["extra_nodes"], 2)
        self.assertEqual(
            [item["title"] for item in run["errors"]["extra_sections"]],
            ["补充小节", "误抽小节"],
        )

    def test_declared_empty_sections_without_predictions_stays_undefined(self):
        raw_gold = json.loads(
            (_FIXTURES / "gold.json").read_text(encoding="utf-8")
        )
        raw_gold["sections"] = []
        report = evaluate_runs(
            raw_gold,
            [str(_FIXTURES / "result_mismatch.json")],
            allow_draft=True,
        )
        section_fill = report["runs"][0]["section_fill"]
        self.assertTrue(section_fill["enabled"])
        self.assertIsNone(section_fill["precision"])
        self.assertIsNone(section_fill["recall"])
        self.assertEqual(section_fill["extra_nodes"], 0)
        self.assertEqual(report["runs"][0]["errors"]["extra_sections"], [])

    def test_outline_only_entries_are_excluded_unless_requested(self):
        raw_gold = json.loads(
            (_FIXTURES / "gold.json").read_text(encoding="utf-8")
        )
        raw_gold["entries"][0]["outline_only"] = True
        default_report = evaluate_runs(
            raw_gold,
            [str(_FIXTURES / "result.json")],
            allow_draft=True,
        )
        included_report = evaluate_runs(
            raw_gold,
            [str(_FIXTURES / "result.json")],
            allow_draft=True,
            include_outline_only=True,
        )
        self.assertEqual(
            default_report["runs"][0]["entry_extraction"]["expected"],
            2,
        )
        self.assertEqual(
            default_report["gold"]["outline_only_excluded"],
            1,
        )
        self.assertEqual(
            included_report["runs"][0]["entry_extraction"]["expected"],
            3,
        )


class EvaluationDraftTest(unittest.TestCase):
    def test_draft_and_review_markdown(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "gold" / "synthetic.json"
            gold, review_path = write_gold_draft(
                str(_FIXTURES / "result_mismatch.json"),
                "synthetic-draft",
                str(output),
            )
            self.assertFalse(gold["reviewed"])
            self.assertTrue(gold["sections_declared"])
            self.assertEqual(len(gold["entries"]), 4)
            self.assertEqual(len(gold["sections"]), 0)
            self.assertEqual(gold["toc_pdf_pages"], [3])
            review = Path(review_path).read_text(encoding="utf-8")
            self.assertIn("金标草稿审核", review)
            self.assertIn("⚠️ 与中位数不同", review)
            self.assertIn("确认无误后", review)

    def test_report_markdown_has_top_comparison_table(self):
        gold = load_gold(str(_FIXTURES / "gold.json"))
        report = evaluate_runs(
            gold,
            [
                str(_FIXTURES / "result.json"),
                str(_FIXTURES / "result_mismatch.json"),
            ],
            allow_draft=True,
        )
        markdown = render_report_markdown(report)
        self.assertIn("（基于未审核草稿）", markdown)
        self.assertIn("## 对比总表", markdown)
        self.assertIn("| 目录条目 F1 | 0.8571 | 0.8571 |", markdown)
        self.assertIn("| 多补节点数 | 1 | 0 |", markdown)
        self.assertIn("online-vlm 自身接近满分", markdown)


if __name__ == "__main__":
    unittest.main()
