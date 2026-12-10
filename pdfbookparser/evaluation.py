"""Offline gold-standard evaluation for parsed book results."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .backfill import tree_invariant_violations
from .models import TocNode
from .similarity import normalize_title

DEFAULT_GOLD_DIR = Path("output/eval/gold")
_NUMBER_DOT_RE = re.compile(r"(?<=\d)[.．]")


def normalize_eval_title(title: str) -> str:
    """Normalize a title for evaluation, including numbered-dot variants."""
    return normalize_title(_NUMBER_DOT_RE.sub("", title or ""))


def _ratio(numerator: int, denominator: int, empty: float = 0.0) -> float:
    if denominator == 0:
        return empty
    return numerator / float(denominator)


def _prf(matched: int, predicted: int, expected: int) -> Dict[str, Any]:
    precision = _ratio(matched, predicted, 1.0 if expected == 0 else 0.0)
    recall = _ratio(matched, expected, 1.0 if predicted == 0 else 0.0)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return {
        "matched": matched,
        "predicted": predicted,
        "expected": expected,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _section_fill_metrics(
    matched: int,
    predicted: int,
    expected: int,
    declared: bool,
) -> Dict[str, Any]:
    if not declared:
        return {
            "enabled": False,
            "declared": False,
            "matched": 0,
            "predicted": predicted,
            "expected": expected,
            "precision": None,
            "recall": None,
            "f1": None,
            "extra_nodes": None,
        }
    precision = None if predicted == 0 else round(matched / float(predicted), 4)
    recall = None if expected == 0 else round(matched / float(expected), 4)
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )
    return {
        "enabled": True,
        "declared": True,
        "matched": matched,
        "predicted": predicted,
        "expected": expected,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "extra_nodes": predicted - matched,
    }


def align_sequences(
    left: Sequence[Any],
    right: Sequence[Any],
    matcher: Callable[[Any, Any], bool],
) -> List[Tuple[int, int]]:
    """Return deterministic monotonic LCS-aligned index pairs."""
    rows = len(left) + 1
    columns = len(right) + 1
    table = [[0] * columns for _ in range(rows)]
    for left_index in range(1, rows):
        for right_index in range(1, columns):
            if matcher(left[left_index - 1], right[right_index - 1]):
                table[left_index][right_index] = table[left_index - 1][right_index - 1] + 1
            else:
                table[left_index][right_index] = max(
                    table[left_index - 1][right_index],
                    table[left_index][right_index - 1],
                )

    pairs: List[Tuple[int, int]] = []
    left_index = len(left)
    right_index = len(right)
    while left_index > 0 and right_index > 0:
        if (
            matcher(left[left_index - 1], right[right_index - 1])
            and table[left_index][right_index] == table[left_index - 1][right_index - 1] + 1
        ):
            pairs.append((left_index - 1, right_index - 1))
            left_index -= 1
            right_index -= 1
        elif table[left_index - 1][right_index] >= table[left_index][right_index - 1]:
            left_index -= 1
        else:
            right_index -= 1
    pairs.reverse()
    return pairs


def _int_or_none(value: Any) -> Optional[int]:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def validate_gold(gold: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(gold, dict):
        raise ValueError("金标顶层必须是 JSON 对象")
    book_id = gold.get("book_id")
    if not isinstance(book_id, str) or not book_id.strip():
        raise ValueError("金标缺少非空 book_id")
    entries = gold.get("entries")
    if not isinstance(entries, list):
        raise ValueError("金标 entries 必须是数组")
    sections_declared = "sections" in gold
    sections = gold.get("sections", [])
    if not isinstance(sections, list):
        raise ValueError("金标 sections 必须是数组")

    normalized_entries: List[Dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError("entries[%d] 必须是对象" % index)
        title = entry.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("entries[%d] 缺少 title" % index)
        level = _int_or_none(entry.get("level"))
        if level is None or level < 1:
            raise ValueError("entries[%d] 的 level 必须为正整数" % index)
        normalized_entry = {
            "title": title.strip(),
            "level": level,
            "printed_page": _int_or_none(entry.get("printed_page")),
            "pdf_page": _int_or_none(entry.get("pdf_page")),
        }
        if "level_source" in entry:
            normalized_entry["level_source"] = str(
                entry.get("level_source") or "outline"
            )
        if "outline_only" in entry:
            normalized_entry["outline_only"] = bool(entry.get("outline_only"))
        normalized_entries.append(normalized_entry)
        for key in ("printed_page", "pdf_page"):
            value = normalized_entries[-1][key]
            if value is not None and value < 1:
                raise ValueError("entries[%d].%s 必须使用 1 基页码" % (index, key))

    normalized_sections: List[Dict[str, Any]] = []
    for index, section in enumerate(sections):
        if not isinstance(section, dict):
            raise ValueError("sections[%d] 必须是对象" % index)
        title = section.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("sections[%d] 缺少 title" % index)
        normalized_sections.append(
            {
                "title": title.strip(),
                "level": _int_or_none(section.get("level")),
                "pdf_page": _int_or_none(section.get("pdf_page")),
                "parent": section.get("parent"),
            }
        )
        level = normalized_sections[-1]["level"]
        if level is not None and level < 1:
            raise ValueError("sections[%d].level 必须为正整数" % index)
        page = normalized_sections[-1]["pdf_page"]
        if page is not None and page < 1:
            raise ValueError("sections[%d].pdf_page 必须使用 1 基页码" % index)

    return {
        "book_id": book_id.strip(),
        "pdf_sha256": str(gold.get("pdf_sha256") or ""),
        "page_count": _int_or_none(gold.get("page_count")) or 0,
        "reviewed": bool(gold.get("reviewed", False)),
        "reviewer_notes": str(gold.get("reviewer_notes") or ""),
        "toc_pdf_pages": sorted(
            {
                page
                for page in (
                    _int_or_none(value)
                    for value in gold.get("toc_pdf_pages", [])
                )
                if page is not None
            }
        ),
        "entries": normalized_entries,
        "sections": normalized_sections,
        "sections_declared": sections_declared,
    }


def load_gold(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as stream:
        data = json.load(stream)
    return validate_gold(data)


def _sha256_file(path: Optional[str]) -> str:
    if not path or not os.path.exists(path):
        return ""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _node_pdf_page(node: Dict[str, Any], *, section: bool) -> Optional[int]:
    metadata = node.get("metadata") or {}
    if not section:
        content_page = _int_or_none(metadata.get("content_page_start"))
        if content_page is not None:
            return content_page + 1
    page_start = _int_or_none(node.get("page_start"))
    return page_start + 1 if page_start is not None else None


def extract_result_nodes(
    document: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    entries: List[Dict[str, Any]] = []
    sections: List[Dict[str, Any]] = []

    def walk(node: Dict[str, Any], depth: int, entry_parent: Optional[str]) -> None:
        for child in node.get("children", []):
            metadata = child.get("metadata") or {}
            inferred = bool(
                metadata.get("inferred")
                or metadata.get("source") == "inferred"
            )
            next_parent = entry_parent
            if inferred:
                sections.append(
                    {
                        "title": str(child.get("title") or ""),
                        "level": _int_or_none(child.get("level")),
                        "pdf_page": _node_pdf_page(child, section=True),
                        "parent": entry_parent,
                        "depth": depth + 1,
                    }
                )
            else:
                title = str(child.get("title") or "")
                entries.append(
                    {
                        "title": title,
                        "level": _int_or_none(child.get("level")),
                        "printed_page": _int_or_none(metadata.get("toc_page_no")),
                        "pdf_page": _node_pdf_page(child, section=False),
                        "depth": depth + 1,
                    }
                )
                next_parent = title
            walk(child, depth + 1, next_parent)

    walk(document, 0, None)
    return entries, sections


def draft_gold(document: Dict[str, Any], book_id: str) -> Dict[str, Any]:
    entries, sections = extract_result_nodes(document)
    metadata = document.get("metadata") or {}
    source = metadata.get("source") or {}
    pdf_path = source.get("pdf")
    toc_pdf_pages = [
        converted + 1
        for page in document.get("toc_pages", [])
        for converted in [_int_or_none(page)]
        if converted is not None
    ]
    return {
        "book_id": book_id,
        "pdf_sha256": _sha256_file(pdf_path),
        "page_count": _int_or_none(document.get("page_count")) or 0,
        "reviewed": False,
        "reviewer_notes": "",
        "toc_pdf_pages": toc_pdf_pages,
        "entries": [
            {
                "title": entry["title"],
                "level": entry["level"],
                "printed_page": entry["printed_page"],
                "pdf_page": entry["pdf_page"],
            }
            for entry in entries
        ],
        "sections": [
            {
                "title": section["title"],
                "level": section["level"],
                "pdf_page": section["pdf_page"],
                "parent": section["parent"],
            }
            for section in sections
        ],
    }


def render_review_markdown(gold: Dict[str, Any]) -> str:
    rows: List[Dict[str, Any]] = []
    for kind, items in (("entry", gold["entries"]), ("section", gold["sections"])):
        for item in items:
            printed_page = item.get("printed_page")
            pdf_page = item.get("pdf_page")
            offset = (
                pdf_page - printed_page
                if printed_page is not None and pdf_page is not None
                else None
            )
            rows.append(
                {
                    "kind": kind,
                    **item,
                    "offset": offset,
                }
            )
    offsets = [row["offset"] for row in rows if row["offset"] is not None]
    median = float(statistics.median(offsets)) if offsets else None
    lines = [
        "# 金标草稿审核：%s" % gold["book_id"],
        "",
        "- 状态：未审核草稿",
        "- PDF SHA-256：%s" % (gold.get("pdf_sha256") or "未提供"),
        "- 页数：%s" % gold.get("page_count", 0),
        "- 目录页（PDF）：%s" % ", ".join(
            str(page) for page in gold.get("toc_pdf_pages", [])
        ),
        "- offset 中位数：%s" % (median if median is not None else "—"),
        "",
        "| 类型 | 标题 | 层级 | 印刷页 | PDF 页 | 偏移 | 提示 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        warning = (
            "⚠️ 与中位数不同"
            if median is not None
            and row["offset"] is not None
            and row["offset"] != median
            else ""
        )
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s |" % (
                "目录" if row["kind"] == "entry" else "补目",
                row.get("title"),
                row.get("level", "—"),
                row.get("printed_page", "—"),
                row.get("pdf_page", "—"),
                row.get("offset", "—"),
                warning,
            )
        )
    lines.extend(
        [
            "",
            "## 审核方法",
            "",
            "在调试查看器或 PDF 中逐项核对标题、层级、印刷页码和正文起始 PDF 页码。",
            "确认无误后，将 JSON 中的 `reviewed` 改为 `true`，并填写 `reviewer_notes`。",
            "未审核草稿必须通过评测命令的 `--allow-draft` 才能用于报告。",
            "",
        ]
    )
    return "\n".join(lines)


def write_gold_draft(
    result_path: str,
    book_id: str,
    output_path: str,
) -> Tuple[Dict[str, Any], str]:
    with open(result_path, "r", encoding="utf-8") as stream:
        document = json.load(stream)
    gold = validate_gold(draft_gold(document, book_id))
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(gold, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    review_path = out.with_suffix(".review.md")
    review_path.write_text(render_review_markdown(gold), encoding="utf-8")
    return gold, str(review_path)


def _to_toc_node(node: Dict[str, Any]) -> TocNode:
    return TocNode(
        title=str(node.get("title") or ""),
        level=_int_or_none(node.get("level")) or 0,
        page_start=_int_or_none(node.get("page_start")),
        children=[_to_toc_node(child) for child in node.get("children", [])],
    )


def _artifact_run(artifacts_dir: Optional[str]) -> Optional[Dict[str, Any]]:
    if not artifacts_dir:
        return None
    path = Path(artifacts_dir) / "00_run.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    return data if isinstance(data, dict) else None


def resolve_run(path_value: str) -> Dict[str, Any]:
    path = Path(path_value)
    artifacts_dir: Optional[Path] = None
    json_path = path
    if path.is_dir():
        artifacts_dir = path
        suffix = ".artifacts"
        if not path.name.endswith(suffix):
            raise ValueError("--runs 的目录必须是 .artifacts 目录：%s" % path)
        json_path = path.with_name(path.name[: -len(suffix)] + ".json")
        if not json_path.exists():
            raise ValueError(
                "artifacts 目录没有同名结果 JSON：%s" % json_path
            )
    if not json_path.exists():
        raise FileNotFoundError("解析结果不存在：%s" % path_value)
    with json_path.open("r", encoding="utf-8") as stream:
        document = json.load(stream)
    if artifacts_dir is None:
        metadata_artifacts = (document.get("metadata") or {}).get("artifacts_dir")
        if metadata_artifacts and Path(metadata_artifacts).is_dir():
            artifacts_dir = Path(metadata_artifacts)
        else:
            candidate = Path(str(json_path.with_suffix("")) + ".artifacts")
            if candidate.is_dir():
                artifacts_dir = candidate
    artifact_data = _artifact_run(str(artifacts_dir) if artifacts_dir else None)
    return {
        "path": str(path),
        "json_path": str(json_path),
        "artifacts_dir": str(artifacts_dir) if artifacts_dir else None,
        "document": document,
        "artifact_run": artifact_data,
        "label": json_path.stem,
    }


def _cost(run: Dict[str, Any]) -> Dict[str, Any]:
    document = run["document"]
    artifact = run.get("artifact_run") or {}
    model = (document.get("metadata") or {}).get("model") or {}
    calls = artifact.get("calls") or model.get("calls") or {}
    usage = artifact.get("token_usage") or {}
    elapsed = artifact.get("stage_elapsed_seconds") or {}
    return {
        "llm_calls": calls.get("llm"),
        "vlm_calls": calls.get("vlm"),
        "embedding_calls": calls.get("embedding"),
        "total_tokens": usage.get("total_tokens"),
        "elapsed_seconds": elapsed.get("total"),
    }


def _entry_matches(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
    return (
        normalize_eval_title(left.get("title", ""))
        == normalize_eval_title(right.get("title", ""))
    )


def _section_matches(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
    if not _entry_matches(left, right):
        return False
    left_page = _int_or_none(left.get("pdf_page"))
    right_page = _int_or_none(right.get("pdf_page"))
    return (
        left_page is not None
        and right_page is not None
        and abs(left_page - right_page) <= 1
    )


def evaluate_run(
    gold: Dict[str, Any],
    run: Dict[str, Any],
    include_outline_only: bool = False,
) -> Dict[str, Any]:
    document = run["document"]
    predicted_entries, predicted_sections = extract_result_nodes(document)
    gold_entries = [
        entry
        for entry in gold["entries"]
        if include_outline_only or not entry.get("outline_only")
    ]
    pairs = align_sequences(gold_entries, predicted_entries, _entry_matches)
    gold_used = {left for left, _ in pairs}
    predicted_used = {right for _, right in pairs}
    aligned = [
        {
            "gold": gold_entries[left],
            "predicted": predicted_entries[right],
        }
        for left, right in pairs
    ]

    level_correct = sum(
        row["gold"]["level"] == row["predicted"]["level"]
        for row in aligned
    )
    printed_rows = [
        row for row in aligned
        if row["gold"].get("printed_page") is not None
    ]
    printed_correct = sum(
        row["gold"].get("printed_page") == row["predicted"].get("printed_page")
        for row in printed_rows
    )
    anchor_rows = [
        row for row in aligned
        if row["gold"].get("pdf_page") is not None
    ]
    anchor_exact = sum(
        row["gold"].get("pdf_page") == row["predicted"].get("pdf_page")
        for row in anchor_rows
    )
    anchor_within_one = sum(
        row["predicted"].get("pdf_page") is not None
        and abs(row["gold"]["pdf_page"] - row["predicted"]["pdf_page"]) <= 1
        for row in anchor_rows
    )

    predicted_pages = {
        page + 1
        for page in (
            _int_or_none(value)
            for value in document.get("toc_pages", [])
        )
        if page is not None
    }
    expected_pages = set(gold["toc_pdf_pages"])

    section_pairs: List[Tuple[int, int]] = []
    if gold["sections_declared"]:
        section_pairs = align_sequences(
            gold["sections"],
            predicted_sections,
            _section_matches,
        )
    section_gold_used = {left for left, _ in section_pairs}
    section_pred_used = {right for _, right in section_pairs}

    json_tree = {
        "title": document.get("title", ""),
        "level": document.get("level", 0),
        "page_start": document.get("page_start"),
        "children": document.get("children", []),
    }
    violations = tree_invariant_violations(_to_toc_node(json_tree))

    level_errors = [
        {
            "title": row["gold"]["title"],
            "gold_level": row["gold"]["level"],
            "predicted_level": row["predicted"]["level"],
        }
        for row in aligned
        if row["gold"]["level"] != row["predicted"]["level"]
    ]
    printed_errors = [
        {
            "title": row["gold"]["title"],
            "gold_printed_page": row["gold"]["printed_page"],
            "predicted_printed_page": row["predicted"].get("printed_page"),
        }
        for row in printed_rows
        if row["gold"]["printed_page"] != row["predicted"].get("printed_page")
    ]
    anchor_errors = [
        {
            "title": row["gold"]["title"],
            "gold_pdf_page": row["gold"]["pdf_page"],
            "predicted_pdf_page": row["predicted"].get("pdf_page"),
            "deviation": (
                abs(row["gold"]["pdf_page"] - row["predicted"]["pdf_page"])
                if row["predicted"].get("pdf_page") is not None
                else None
            ),
        }
        for row in anchor_rows
        if row["gold"]["pdf_page"] != row["predicted"].get("pdf_page")
    ]

    return {
        "label": run["label"],
        "path": run["path"],
        "resolved_json": run["json_path"],
        "toc_page_detection": {
            **_prf(
                len(predicted_pages & expected_pages),
                len(predicted_pages),
                len(expected_pages),
            ),
            "missing": sorted(expected_pages - predicted_pages),
            "extra": sorted(predicted_pages - expected_pages),
        },
        "entry_extraction": _prf(
            len(aligned),
            len(predicted_entries),
            len(gold_entries),
        ),
        "level_accuracy": {
            "aligned": len(aligned),
            "correct": level_correct,
            "accuracy": round(_ratio(level_correct, len(aligned)), 4),
        },
        "printed_page_accuracy": {
            "evaluated": len(printed_rows),
            "correct": printed_correct,
            "accuracy": round(_ratio(printed_correct, len(printed_rows)), 4),
            "prediction_coverage": round(
                _ratio(
                    sum(item.get("printed_page") is not None for item in predicted_entries),
                    len(predicted_entries),
                ),
                4,
            ),
        },
        "anchor_accuracy": {
            "evaluated": len(anchor_rows),
            "exact": anchor_exact,
            "exact_accuracy": round(_ratio(anchor_exact, len(anchor_rows)), 4),
            "within_one": anchor_within_one,
            "within_one_accuracy": round(
                _ratio(anchor_within_one, len(anchor_rows)),
                4,
            ),
        },
        "section_fill": _section_fill_metrics(
            len(section_pairs),
            len(predicted_sections),
            len(gold["sections"]),
            gold["sections_declared"],
        ),
        "structure": {
            "violations": len(violations),
            "depth_level": sum(
                item["type"] == "depth_level_mismatch"
                for item in violations
            ),
            "page_order": sum(
                item["type"] == "page_order"
                for item in violations
            ),
            "details": violations[:20],
        },
        "cost": _cost(run),
        "errors": {
            "missing_entries": [
                entry
                for index, entry in enumerate(gold_entries)
                if index not in gold_used
            ],
            "extra_entries": [
                entry
                for index, entry in enumerate(predicted_entries)
                if index not in predicted_used
            ],
            "level_mismatches": level_errors,
            "printed_page_mismatches": printed_errors,
            "anchor_deviations_gt1": [
                error
                for error in anchor_errors
                if error["deviation"] is None or error["deviation"] > 1
            ],
            "missing_sections": [
                section
                for index, section in enumerate(gold["sections"])
                if index not in section_gold_used
            ],
            "extra_sections": [
                section
                for index, section in enumerate(predicted_sections)
                if index not in section_pred_used
            ] if gold["sections_declared"] else [],
        },
    }


def evaluate_runs(
    gold: Dict[str, Any],
    run_paths: Sequence[str],
    allow_draft: bool = False,
    include_outline_only: bool = False,
) -> Dict[str, Any]:
    gold = validate_gold(gold)
    if not gold["reviewed"] and not allow_draft:
        raise ValueError(
            "金标尚未审核（reviewed=false）；确认后请改为 true，"
            "或显式使用 --allow-draft。"
        )
    runs = [
        evaluate_run(
            gold,
            resolve_run(path),
            include_outline_only=include_outline_only,
        )
        for path in run_paths
    ]
    outline_only = sum(
        bool(entry.get("outline_only")) for entry in gold["entries"]
    )
    return {
        "metric_version": 1,
        "gold": {
            "book_id": gold["book_id"],
            "reviewed": gold["reviewed"],
            "reviewer_notes": gold["reviewer_notes"],
            "sections_declared": gold["sections_declared"],
            "entry_count": len(gold["entries"]),
            "outline_only_excluded": (
                0 if include_outline_only else outline_only
            ),
        },
        "draft_based": not gold["reviewed"],
        "include_outline_only": include_outline_only,
        "notes": [
            "草稿从 online-vlm 自动生成时，online-vlm 自身接近满分是预期结果，不能单独证明其正确性。"
        ] if not gold["reviewed"] else [],
        "runs": runs,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return ("%." + str(digits) + "f") % value
    return str(value)


def render_report_markdown(report: Dict[str, Any]) -> str:
    runs = report.get("runs", [])
    title = "# 解析评测：%s" % report["gold"]["book_id"]
    if report.get("draft_based"):
        title += "（基于未审核草稿）"
    lines = [title, ""]
    for note in report.get("notes", []):
        lines.append("> %s" % note)
    lines.extend(["", "## 对比总表", ""])
    labels = [run["label"] for run in runs]
    lines.append("| 指标 | %s |" % " | ".join(labels))
    lines.append("|---|%s|" % "|".join("---:" for _ in runs))

    def row(label: str, values: Sequence[Any]) -> None:
        lines.append("| %s | %s |" % (label, " | ".join(_fmt(value) for value in values)))

    row("目录页 P", [run["toc_page_detection"]["precision"] for run in runs])
    row("目录页 R", [run["toc_page_detection"]["recall"] for run in runs])
    row("目录条目 P", [run["entry_extraction"]["precision"] for run in runs])
    row("目录条目 R", [run["entry_extraction"]["recall"] for run in runs])
    row("目录条目 F1", [run["entry_extraction"]["f1"] for run in runs])
    row("层级准确率", [run["level_accuracy"]["accuracy"] for run in runs])
    row("印刷页准确率", [run["printed_page_accuracy"]["accuracy"] for run in runs])
    row("印刷页覆盖率", [run["printed_page_accuracy"]["prediction_coverage"] for run in runs])
    row("锚定精确率", [run["anchor_accuracy"]["exact_accuracy"] for run in runs])
    row("锚定 ±1", [run["anchor_accuracy"]["within_one_accuracy"] for run in runs])
    row("补目 P", [run["section_fill"]["precision"] for run in runs])
    row("补目 R", [run["section_fill"]["recall"] for run in runs])
    row("多补节点数", [run["section_fill"]["extra_nodes"] for run in runs])
    row("结构违反", [run["structure"]["violations"] for run in runs])
    row("LLM 调用", [run["cost"]["llm_calls"] for run in runs])
    row("VLM 调用", [run["cost"]["vlm_calls"] for run in runs])
    row("Embedding 调用", [run["cost"]["embedding_calls"] for run in runs])
    row("Token", [run["cost"]["total_tokens"] for run in runs])
    row("耗时（秒）", [run["cost"]["elapsed_seconds"] for run in runs])

    for run in runs:
        lines.extend(["", "## %s" % run["label"], "", "- 结果：`%s`" % run["path"]])
        detection = run["toc_page_detection"]
        lines.append(
            "- 目录页漏检：%s；误检：%s" % (
                ", ".join(str(page) for page in detection["missing"]) or "无",
                ", ".join(str(page) for page in detection["extra"]) or "无",
            )
        )
        errors = run["errors"]
        lines.extend(["", "### 未对齐金标条目", ""])
        if errors["missing_entries"]:
            for item in errors["missing_entries"]:
                lines.append(
                    "- %s（L%s，印刷页 %s，PDF 页 %s）" % (
                        item["title"],
                        item["level"],
                        _fmt(item.get("printed_page")),
                        _fmt(item.get("pdf_page")),
                    )
                )
        else:
            lines.append("- 无")
        lines.extend(["", "### 多余预测条目", ""])
        if errors["extra_entries"]:
            for item in errors["extra_entries"]:
                lines.append(
                    "- %s（L%s，印刷页 %s，PDF 页 %s）" % (
                        item["title"],
                        _fmt(item.get("level")),
                        _fmt(item.get("printed_page")),
                        _fmt(item.get("pdf_page")),
                    )
                )
        else:
            lines.append("- 无")
        for heading, key, left, right in (
            ("层级不一致", "level_mismatches", "gold_level", "predicted_level"),
            (
                "印刷页不一致",
                "printed_page_mismatches",
                "gold_printed_page",
                "predicted_printed_page",
            ),
            ("锚定偏差 > 1", "anchor_deviations_gt1", "gold_pdf_page", "predicted_pdf_page"),
        ):
            lines.extend(["", "### %s" % heading, ""])
            if errors[key]:
                for item in errors[key]:
                    lines.append(
                        "- %s：%s → %s" % (
                            item["title"],
                            _fmt(item.get(left)),
                            _fmt(item.get(right)),
                        )
                    )
            else:
                lines.append("- 无")
        lines.extend(["", "### 补目未对齐", ""])
        sections = errors["missing_sections"] + errors["extra_sections"]
        if not run["section_fill"]["declared"]:
            lines.append("- 不评估（金标未声明 sections）")
        elif sections:
            for item in sections:
                lines.append(
                    "- %s（PDF 页 %s）" % (
                        item["title"],
                        _fmt(item.get("pdf_page")),
                    )
                )
        else:
            lines.append("- 无")
        lines.extend(["", "### 结构不变量", ""])
        if run["structure"]["details"]:
            for item in run["structure"]["details"]:
                lines.append("- %s：%s" % (item.get("type"), item.get("title")))
        else:
            lines.append("- 无")
    return "\n".join(lines) + "\n"


def write_evaluation_report(
    gold: Dict[str, Any],
    run_paths: Sequence[str],
    output_dir: str,
    allow_draft: bool = False,
    include_outline_only: bool = False,
) -> Dict[str, Any]:
    report = evaluate_runs(
        gold,
        run_paths,
        allow_draft=allow_draft,
        include_outline_only=include_outline_only,
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(
        render_report_markdown(report),
        encoding="utf-8",
    )
    return report


def build_eval_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdfbookparser eval",
        description="离线生成和运行解析金标评测",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    draft = subparsers.add_parser("draft", help="从解析结果生成金标草稿")
    draft.add_argument("--result", required=True, help="解析结果 JSON")
    draft.add_argument("--book-id", required=True)
    draft.add_argument("--out", help="金标 JSON；默认写入 --gold-dir/<book-id>.json")
    draft.add_argument("--gold-dir", default=str(DEFAULT_GOLD_DIR))

    outline = subparsers.add_parser(
        "draft-from-outline",
        help="从 PDF 书签生成金标草稿",
    )
    outline.add_argument("--pdf", required=True, help="原始 PDF")
    outline.add_argument("--book-id", required=True)
    outline.add_argument("--out", help="金标 JSON；默认写入 --gold-dir/<book-id>.json")
    outline.add_argument("--gold-dir", default=str(DEFAULT_GOLD_DIR))

    run = subparsers.add_parser("run", help="对已有解析结果计算指标")
    run.add_argument("--gold", help="金标 JSON")
    run.add_argument("--book-id", help="未提供 --gold 时按 gold-dir 查找")
    run.add_argument("--gold-dir", default=str(DEFAULT_GOLD_DIR))
    run.add_argument("--runs", nargs="+", required=True, help="JSON 或 .artifacts 目录")
    run.add_argument("--allow-draft", action="store_true")
    run.add_argument(
        "--include-outline-only",
        action="store_true",
        help="把标为 outline_only 的封面、版权页等前置内容纳入条目评分",
    )
    run.add_argument("--out", required=True, help="报告输出目录")

    replay = subparsers.add_parser(
        "replay",
        help="从 artifacts 重放标题匹配与内容回填",
    )
    replay.add_argument("--artifacts", required=True, help="原始 .artifacts 目录")
    replay.add_argument("--output", required=True, help="重放输出目录")
    replay.add_argument("--content-list", help="覆盖 00_run.json 中的 content_list")
    replay.add_argument("--config", help="本地模型连接配置，仅用于在线标题向量")
    replay.add_argument("--matcher", choices=["greedy", "dp"])
    replay.add_argument("--dp-window", type=int)
    replay.add_argument("--max-lookahead", type=int)
    return parser


def eval_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_eval_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "replay":
            from .replay import replay_artifacts

            result = replay_artifacts(
                args.artifacts,
                args.output,
                content_list=args.content_list,
                config_path=args.config,
                matcher_mode=args.matcher,
                dp_window=args.dp_window,
                max_lookahead=args.max_lookahead,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "draft":
            output_path = args.out or os.path.join(
                args.gold_dir,
                args.book_id + ".json",
            )
            gold, review_path = write_gold_draft(
                args.result,
                args.book_id,
                output_path,
            )
            print(json.dumps(
                {
                    "book_id": gold["book_id"],
                    "entries": len(gold["entries"]),
                    "sections": len(gold["sections"]),
                    "reviewed": gold["reviewed"],
                    "gold": output_path,
                    "review": review_path,
                },
                ensure_ascii=False,
                indent=2,
            ))
            return 0

        if args.command == "draft-from-outline":
            from .outline_gold import write_outline_gold

            output_path = args.out or os.path.join(
                args.gold_dir,
                args.book_id + ".json",
            )
            gold, review_path = write_outline_gold(
                args.pdf,
                args.book_id,
                output_path,
            )
            print(json.dumps(
                {
                    "book_id": gold["book_id"],
                    "entries": len(gold["entries"]),
                    "derived_levels": gold["outline_summary"][
                        "derived_levels"
                    ],
                    "outline_only": gold["outline_summary"]["outline_only"],
                    "toc_pdf_pages": gold["toc_pdf_pages"],
                    "reviewed": gold["reviewed"],
                    "gold": output_path,
                    "review": review_path,
                },
                ensure_ascii=False,
                indent=2,
            ))
            return 0

        gold_path = args.gold
        if not gold_path:
            if not args.book_id:
                parser.error("eval run 需要 --gold 或 --book-id")
            gold_path = os.path.join(args.gold_dir, args.book_id + ".json")
        gold = load_gold(gold_path)
        report = write_evaluation_report(
            gold,
            args.runs,
            args.out,
            allow_draft=args.allow_draft,
            include_outline_only=args.include_outline_only,
        )
        print(json.dumps(
            {
                "book_id": report["gold"]["book_id"],
                "runs": len(report["runs"]),
                "draft_based": report["draft_based"],
                "out": args.out,
            },
            ensure_ascii=False,
            indent=2,
        ))
        return 0
    except Exception as exc:
        print("评测失败: %s" % exc, file=sys.stderr)
        return 1
