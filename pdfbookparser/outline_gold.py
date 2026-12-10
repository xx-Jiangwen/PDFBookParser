"""Draft evaluation gold from PDF bookmarks.

PyMuPDF is optional: the rest of the parser does not need it.  Bookmarks are
useful structural evidence but are not the same thing as the printed table of
contents, so every generated file remains an unreviewed draft.
"""

from __future__ import annotations

import hashlib
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .similarity import normalize_title

_PRINTED_PAGE_RE = re.compile(r"^(.*?)\s*[/／]\s*(\d{1,4})\s*$")
_CHAPTER_RE = re.compile(
    r"^第\s*([一二三四五六七八九十百千零〇两\d]+)\s*章(?:\s|$|[：:、])"
)
_SECTION_RE = re.compile(
    r"^第\s*[一二三四五六七八九十百千零〇两\d]+\s*节(?:\s|$|[：:、])"
)
_CHINESE_ITEM_RE = re.compile(r"^[一二三四五六七八九十百千零〇两]+、")
_SECTION_EXERCISE_RE = re.compile(
    r"^习题\s*(\d+)\s*[-－—–]\s*(\d+)(?:\s|$|[：:、])"
)
_TOTAL_EXERCISE_RE = re.compile(
    r"^总习题\s*[一二三四五六七八九十百千零〇两\d]+(?:\s|$|[：:、])"
)
_APPENDIX_RE = re.compile(r"^附\s*录")

_TOC_TITLES = {
    "目录",
    "目錄",
    "目 录",
    "contents",
    "tableofcontents",
}
_OUTLINE_ONLY_TITLES = {
    normalize_title(title)
    for title in (
        "封面",
        "书名",
        "扉页",
        "版权",
        "版权页",
        "版权信息",
        "版权声明",
        "数字版权声明",
        "作译者介绍",
        "作者介绍",
        "译者介绍",
        "作者简介",
        "译者简介",
    )
}


def _require_fitz():
    try:
        import fitz  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "从书签生成金标需要可选的 PyMuPDF 依赖："
            "请使用已安装 PyMuPDF 的 Python，或安装 pdfbookparser[pdf]。"
        ) from exc
    return fitz


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_toc_title(title: str) -> bool:
    return normalize_title(title).lower() in _TOC_TITLES


def _is_outline_only(title: str) -> bool:
    normalized = normalize_title(title)
    return (
        normalized in _OUTLINE_ONLY_TITLES
        or "oreilly" in normalized.lower()
    )


def _split_printed_page(title: str) -> Tuple[str, Optional[int]]:
    match = _PRINTED_PAGE_RE.match(title.strip())
    if not match:
        return title.strip(), None
    clean_title = match.group(1).strip()
    if not clean_title:
        return title.strip(), None
    return clean_title, int(match.group(2))


def _outline_number(value: str) -> Optional[int]:
    if value.isdigit():
        return int(value)
    digits = {
        "零": 0,
        "〇": 0,
        "一": 1,
        "二": 2,
        "两": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
    }
    if value in digits:
        return digits[value]
    total = 0
    current = 0
    units = {"十": 10, "百": 100, "千": 1000}
    for char in value:
        if char in digits:
            current = digits[char]
        elif char in units:
            total += (current or 1) * units[char]
            current = 0
        else:
            return None
    return total + current


def _toc_pdf_pages(bookmarks: Sequence[Tuple[int, str, int]]) -> List[int]:
    pages = set()
    for index, (_, title, start_page) in enumerate(bookmarks):
        if not _is_toc_title(title) or start_page < 1:
            continue
        next_page = (
            bookmarks[index + 1][2]
            if index + 1 < len(bookmarks)
            else start_page + 1
        )
        end_page = max(start_page, next_page - 1)
        pages.update(range(start_page, end_page + 1))
    return sorted(pages)


def _derive_single_level(
    title: str,
    active_chapter: Optional[int],
    active_section: Optional[int],
) -> Tuple[int, Optional[int], Optional[int]]:
    """Return level and updated chapter/section labels for a flat outline."""
    match = _SECTION_EXERCISE_RE.match(title)
    if match:
        chapter = int(match.group(1))
        if active_chapter == chapter and active_section is not None:
            return 3, active_chapter, active_section
        return 2, active_chapter, active_section

    if _TOTAL_EXERCISE_RE.match(title):
        return 2, active_chapter, active_section
    chapter_match = _CHAPTER_RE.match(title)
    if chapter_match:
        return 1, _outline_number(chapter_match.group(1)), None
    if _SECTION_RE.match(title):
        return 2, active_chapter, 1
    if _CHINESE_ITEM_RE.match(title):
        return 3, active_chapter, active_section
    if _APPENDIX_RE.match(title):
        return 1, None, None
    # Unnumbered front/back matter remains a top-level outline item.
    return 1, active_chapter, active_section


def _segment_offsets(entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    segments: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    for entry in entries:
        if entry.get("level") == 1 and current is not None:
            segments.append(current)
            current = None
        if current is None:
            current = {
                "title": entry["title"],
                "level": entry["level"],
                "offsets": [],
            }
        printed = entry.get("printed_page")
        pdf_page = entry.get("pdf_page")
        if printed is not None and pdf_page is not None:
            current["offsets"].append(pdf_page - printed)
    if current is not None:
        segments.append(current)

    rows = []
    for segment in segments:
        offsets = segment["offsets"]
        if not offsets:
            continue
        distribution: Dict[str, int] = {}
        for offset in offsets:
            distribution[str(offset)] = distribution.get(str(offset), 0) + 1
        rows.append(
            {
                "title": segment["title"],
                "evaluated": len(offsets),
                "median": float(statistics.median(offsets)),
                "distribution": distribution,
            }
        )
    return rows


def _suspicious_entries(
    entries: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    suspicious: List[Dict[str, Any]] = []
    previous_page: Optional[int] = None
    previous_level: Optional[int] = None
    for index, entry in enumerate(entries):
        page = entry.get("pdf_page")
        level = entry.get("level")
        reasons = []
        if (
            previous_page is not None
            and page is not None
            and page < previous_page
        ):
            reasons.append("页码倒序")
        if (
            previous_level is not None
            and level is not None
            and level > previous_level + 1
        ):
            reasons.append("层级跳级")
        if reasons:
            suspicious.append(
                {
                    "index": index,
                    "title": entry["title"],
                    "pdf_page": page,
                    "level": level,
                    "reasons": reasons,
                }
            )
        if page is not None:
            previous_page = page
        if level is not None:
            previous_level = level
    return suspicious


def render_outline_review_markdown(gold: Dict[str, Any]) -> str:
    entries = gold.get("entries", [])
    derived = [entry for entry in entries if entry.get("level_source") == "derived"]
    offsets = [
        entry["pdf_page"] - entry["printed_page"]
        for entry in entries
        if entry.get("pdf_page") is not None
        and entry.get("printed_page") is not None
    ]
    segments = _segment_offsets(entries)
    suspicious = _suspicious_entries(entries)
    outline_only = sum(bool(entry.get("outline_only")) for entry in entries)
    lines = [
        "# PDF 书签金标草稿审核：%s" % gold["book_id"],
        "",
        "- 状态：未审核草稿",
        "- 条目数：%s（评分默认排除前置内容 %s 条）" % (
            len(entries),
            outline_only,
        ),
        "- 推导层级条目：%s" % len(derived),
        "- 目录页（PDF）：%s" % (
            ", ".join(str(page) for page in gold.get("toc_pdf_pages", []))
            or "—"
        ),
        "- 有印刷页的条目：%s" % len(offsets),
        "- 全局 offset 中位数：%s" % (
            statistics.median(offsets) if offsets else "—"
        ),
        "",
        "## 分段页码偏移",
        "",
        "物理页 − 印刷页，按顶级书签分段取中位数。",
        "",
        "| 段 | 有印刷页条目 | offset 中位数 | 分布 |",
        "|---|---:|---:|---|",
    ]
    if segments:
        for segment in segments:
            distribution = ", ".join(
                "%s×%s" % (offset, count)
                for offset, count in sorted(
                    segment["distribution"].items(),
                    key=lambda item: int(item[0]),
                )
            )
            lines.append(
                "| %s | %s | %s | %s |" % (
                    segment["title"],
                    segment["evaluated"],
                    segment["median"],
                    distribution,
                )
            )
    else:
        lines.append("| — | 0 | — | — |")

    lines.extend(["", "## 可疑条目", ""])
    if suspicious:
        for item in suspicious:
            lines.append(
                "- #%s %s（PDF 页 %s，L%s）：%s" % (
                    item["index"] + 1,
                    item["title"],
                    item["pdf_page"],
                    item["level"],
                    "、".join(item["reasons"]),
                )
            )
    else:
        lines.append("- 无")

    lines.extend(
        [
            "",
            "## 逐项审核",
            "",
            "| 序号 | 标题 | 层级 | 层级来源 | 印刷页 | PDF 页 | 偏移 | 前置内容 |",
            "|---:|---|---:|---|---:|---:|---:|---|",
        ]
    )
    for index, entry in enumerate(entries, 1):
        printed = entry.get("printed_page")
        pdf_page = entry.get("pdf_page")
        offset = (
            pdf_page - printed
            if printed is not None and pdf_page is not None
            else "—"
        )
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                index,
                entry["title"],
                entry.get("level", "—"),
                entry.get("level_source", "outline"),
                printed if printed is not None else "—",
                pdf_page if pdf_page is not None else "—",
                offset,
                "是" if entry.get("outline_only") else "",
            )
        )
    lines.extend(
        [
            "",
            "## 审核方法",
            "",
            "书签页码是 PDF 物理页，不等于书上印刷的目录页码；书签也不等于印刷目录。",
            "请在 PDF 中逐项核对标题、层级、目录页范围、印刷页和正文起始页。",
            "修改 JSON 后填写 `reviewer_notes`，并将 `reviewed` 改为 `true`。",
            "未审核草稿必须显式使用 `--allow-draft`；前置内容默认不参与评分。",
            "",
        ]
    )
    return "\n".join(lines)


def build_outline_gold(pdf_path: str, book_id: str) -> Dict[str, Any]:
    """Extract a P2-compatible gold draft from PDF bookmarks."""
    fitz = _require_fitz()
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError("PDF 不存在：%s" % pdf_path)
    with fitz.open(str(path)) as document:
        raw_bookmarks = document.get_toc(simple=True)
        page_count = document.page_count

    bookmarks = [
        (int(level), str(title).strip(), int(page))
        for level, title, page in raw_bookmarks
        if str(title).strip()
    ]
    all_single_level = bool(bookmarks) and all(
        level == 1 for level, _, _ in bookmarks
    )
    entries: List[Dict[str, Any]] = []
    active_chapter: Optional[int] = None
    active_section: Optional[int] = None

    for outline_level, raw_title, pdf_page in bookmarks:
        if _is_toc_title(raw_title):
            continue
        title, printed_page = _split_printed_page(raw_title)
        if all_single_level:
            level, active_chapter, active_section = _derive_single_level(
                title,
                active_chapter,
                active_section,
            )
            level_source = "derived"
        else:
            level = outline_level
            level_source = "outline"
        entries.append(
            {
                "title": title,
                "level": level,
                "printed_page": printed_page,
                "pdf_page": pdf_page,
                "level_source": level_source,
                "outline_only": _is_outline_only(title),
            }
        )

    return {
        "book_id": book_id,
        "pdf_sha256": _sha256_file(str(path)),
        "page_count": page_count,
        "reviewed": False,
        "reviewer_notes": "",
        "toc_pdf_pages": _toc_pdf_pages(bookmarks),
        "entries": entries,
        "sections": [],
        "outline_summary": {
            "derived_levels": sum(
                entry["level_source"] == "derived" for entry in entries
            ),
            "outline_only": sum(entry["outline_only"] for entry in entries),
            "offset_segments": _segment_offsets(entries),
            "suspicious": _suspicious_entries(entries),
        },
    }


def write_outline_gold(
    pdf_path: str,
    book_id: str,
    output_path: str,
) -> Tuple[Dict[str, Any], str]:
    """Write the draft JSON and companion review markdown."""
    from .evaluation import validate_gold

    raw = build_outline_gold(pdf_path, book_id)
    gold = validate_gold(raw)
    # Preserve outline-only provenance in the validated output.
    gold["outline_summary"] = raw["outline_summary"]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    import json

    out.write_text(
        json.dumps(gold, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    review_path = out.with_suffix(".review.md")
    review_path.write_text(
        render_outline_review_markdown(gold),
        encoding="utf-8",
    )
    return gold, str(review_path)
