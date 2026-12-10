"""Offline tests for artifact replay and greedy matching equivalence."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from pdfbookparser.cli import main as cli_main
from pdfbookparser.replay import compare_matching


def _title(text):
    return {
        "type": "title",
        "content": {
            "title_content": [{"type": "text", "content": text}],
            "level": 1,
        },
    }


def _paragraph(text):
    return {
        "type": "paragraph",
        "content": {
            "paragraph_content": [{"type": "text", "content": text}],
        },
    }


def _write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


class ReplayTest(unittest.TestCase):
    def test_greedy_replay_matches_original_artifact(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            content_path = root / "content_list.json"
            _write_json(
                content_path,
                [
                    [_title("合成书")],
                    [_paragraph("目录")],
                    [_title("第一章 入门"), _paragraph("第一章内容")],
                    [_title("第二章 方法"), _paragraph("第二章内容")],
                ],
            )
            source = root / "source.artifacts"
            source.mkdir()
            run_config = {
                "offline": True,
                "format": "v2",
                "strong_threshold": 0.68,
                "weak_threshold": 0.45,
                "catalog_gap_fill": True,
                "refine_levels": True,
            }
            _write_json(
                source / "00_run.json",
                {
                    "input": str(content_path),
                    "pdf": None,
                    "config": run_config,
                    "stage_elapsed_seconds": {},
                    "calls": {"llm": 0, "vlm": 0, "embedding": 0},
                    "token_usage": {},
                },
            )
            pages = [
                {
                    "page_idx": index,
                    "final_type": "toc" if index == 1 else "non_toc",
                }
                for index in range(4)
            ]
            _write_json(
                source / "01_page_classification.json",
                {"scan": {"toc_pages": [1]}, "pages": pages},
            )
            _write_json(source / "02_toc_chunks.json", [])
            items = [
                {
                    "title": "第一章 入门",
                    "level": 1,
                    "page_no": 1,
                    "page_idx": None,
                    "source": "fallback",
                    "page_source": "text",
                },
                {
                    "title": "第二章 方法",
                    "level": 1,
                    "page_no": 2,
                    "page_idx": None,
                    "source": "fallback",
                    "page_source": "text",
                },
            ]
            _write_json(
                source / "03_toc_tree.json",
                {
                    "items": items,
                    "deduplicated": [],
                    "tree": {"title": "合成书", "children": []},
                },
            )
            _write_json(
                source / "04_matching.json",
                {
                    "toc_titles": ["第一章 入门", "第二章 方法"],
                    "matches": [
                        {
                            "toc_index": 0,
                            "content_index": 1,
                            "kind": "strong",
                        },
                        {
                            "toc_index": 1,
                            "content_index": 2,
                            "kind": "strong",
                        },
                    ],
                },
            )

            target = root / "replay"
            output = StringIO()
            with redirect_stdout(output):
                exit_code = cli_main(
                    [
                        "eval",
                        "replay",
                        "--artifacts",
                        str(source),
                        "--output",
                        str(target),
                        "--matcher",
                        "greedy",
                        "--max-lookahead",
                        "0",
                    ]
                )
            self.assertEqual(exit_code, 0)
            result = json.loads(output.getvalue())
            comparison = compare_matching(
                str(source),
                result["artifacts_dir"],
            )
            self.assertTrue(comparison["equal"], comparison)
            self.assertEqual(
                Path(result["artifacts_dir"]),
                (target / "result.artifacts").resolve(),
            )
            self.assertTrue((target / "result.json").exists())
            self.assertEqual(result["embedding_calls"], 0)


if __name__ == "__main__":
    unittest.main()
