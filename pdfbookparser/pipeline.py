"""端到端流水线编排。

获取 PDF / MinerU 数据 → 预处理 → 页面类型识别 → 目录树构建 →
标题匹配 → 内容回填 → 输出以 PDF 为根的嵌套 JSON。
"""

from __future__ import annotations

import json
import logging
import os
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence

from .artifacts import ArtifactWriter, write_run_artifacts
from .backfill import (
    attach_content,
    build_content_sections,
    fill_catalog_gaps,
    identity_matches,
    sections_to_items,
    serialize_node,
)
from .config import Config
from .llm import ModelGateway
from .matcher import TitleMatcher
from .mineru import load_mineru
from .models import (
    PAGE_TOC,
    Block,
    ContentSection,
    HeadingMatch,
    PageData,
    TocItem,
)
from .page_classifier import PageClassifier
from .pdf import PageImageRenderer, guess_pdf_path
from .toc import TocBuilder, items_to_tree, numbering_level
from .version import __version__

_LOG = logging.getLogger("pdfbookparser.pipeline")


def _infer_document_title(pages: List[PageData], pdf_path: Optional[str]) -> str:
    for page in pages[:3]:
        titles = [block.text.strip() for block in page.title_blocks() if block.text.strip()]
        if titles:
            if len(titles) >= 2 and len(titles[0]) <= 12:
                return "·".join(titles[:2])
            return titles[0]
    if pdf_path:
        name = os.path.splitext(os.path.basename(pdf_path))[0]
        return name.replace("_origin", "")
    return "PDF文档"


def _refine_item_levels(
    items: List[TocItem],
    matches: Sequence[HeadingMatch],
    sections: Sequence[ContentSection],
) -> List[Dict[str, Any]]:
    """Refine only untrusted fallback items using relative body-heading depth."""
    changes: List[Dict[str, Any]] = []
    match_by_toc = {match.toc_index: match for match in matches}
    previous_level_one_body_level: Optional[int] = None

    for toc_index, item in enumerate(items):
        match = match_by_toc.get(toc_index)
        has_valid_match = bool(
            match
            and 0 <= match.content_index < len(sections)
        )
        body_level = (
            sections[match.content_index].level
            if match and has_valid_match
            else None
        )

        is_refineable = bool(
            item.source == "fallback"
            and numbering_level(item.title) is None
            and has_valid_match
            and body_level is not None
            and previous_level_one_body_level is not None
            and item.level != 2
            and body_level > previous_level_one_body_level
        )
        if (
            not is_refineable
            and has_valid_match
            and item.level == 1
            and body_level is not None
        ):
            previous_level_one_body_level = body_level
        if not is_refineable:
            continue

        old_level = item.level
        item.level = 2
        changes.append(
            {
                "title": item.title,
                "old_level": old_level,
                "new_level": 2,
                "reason": (
                    "fallback 条目无编号；正文标题层级 L%d 深于上一 L1 目录项的"
                    "正文标题层级 L%d" % (body_level, previous_level_one_body_level)
                ),
                "source": item.source,
                "body_level": body_level,
                "previous_level_one_body_level": previous_level_one_body_level,
            }
        )
    return changes


def _build_match_table(
    items: Sequence[TocItem],
    matches: Sequence[HeadingMatch],
    sections: Sequence[ContentSection],
) -> List[Dict[str, Any]]:
    table = []
    for match in matches:
        if match.content_index < 0:
            continue
        toc_title = items[match.toc_index].title if match.toc_index < len(items) else ""
        content_title = (
            sections[match.content_index].title
            if match.content_index < len(sections)
            else ""
        )
        row = match.to_dict(toc_title=toc_title, content_title=content_title)
        if match.toc_index < len(items):
            row["toc_page_no"] = items[match.toc_index].page_no
            row["toc_page_source"] = items[match.toc_index].page_source
        if 0 <= match.content_index < len(sections):
            row["content_page_idx"] = sections[match.content_index].title_page_idx
        table.append(row)
    return table


def _page_offset_diagnostics(
    items: Sequence[TocItem],
    matches: Sequence[HeadingMatch],
    sections: Sequence[ContentSection],
) -> Dict[str, Any]:
    match_by_toc = {
        match.toc_index: match
        for match in matches
        if match.content_index >= 0
    }
    rows: List[Dict[str, Any]] = []
    for toc_index, item in enumerate(items):
        match = match_by_toc.get(toc_index)
        if match is None or match.content_index >= len(sections):
            continue
        if item.page_no is None:
            continue
        section = sections[match.content_index]
        pdf_page = section.title_page_idx + 1
        rows.append(
            {
                "toc_index": toc_index,
                "title": item.title,
                "page_no": item.page_no,
                "pdf_page": pdf_page,
                "offset": pdf_page - item.page_no,
                "page_source": item.page_source,
            }
        )

    distribution: Dict[str, int] = {}
    for row in rows:
        key = str(row["offset"])
        distribution[key] = distribution.get(key, 0) + 1
    median = float(statistics.median(row["offset"] for row in rows)) if rows else None
    outliers = [
        row
        for row in rows
        if median is not None and abs(row["offset"] - median) > 2
    ]
    with_page_no = sum(1 for item in items if item.page_no is not None)
    return {
        "total_items": len(items),
        "with_page_no": with_page_no,
        "coverage": round(with_page_no / float(len(items)), 4) if items else 0.0,
        "matched_with_page_no": len(rows),
        "offsets": rows,
        "distribution": distribution,
        "median": median,
        "outliers": outliers,
        "outlier_count": len(outliers),
    }


def _serialize_blocks(blocks: Sequence[Block], include_bbox: bool = False) -> List[Dict[str, Any]]:
    return [block.to_content_dict(include_bbox=include_bbox) for block in blocks]


class PDFBookParser:
    def __init__(self, config: Config):
        self.config = config

    def parse(self) -> Dict[str, Any]:
        config = self.config
        if not config.input_path:
            raise ValueError("必须提供 input_path（MinerU content_list JSON）")
        if not os.path.exists(config.input_path):
            raise FileNotFoundError("输入文件不存在: %s" % config.input_path)

        pages, mineru_meta = load_mineru(config.input_path, config.format)

        pdf_path = guess_pdf_path(config.input_path, config.pdf_path)
        renderer = PageImageRenderer(pdf_path, dpi=config.render_dpi)
        gateway = ModelGateway(config)
        if config.offline:
            gateway.note("offline 模式：未调用 LLM / VLM / Embedding")
        elif not config.llm_ready:
            gateway.note("未配置可用的 LLM 接口，使用规则/相似度降级")
        if not renderer.available:
            gateway.note(renderer.error or "页面图像不可用")

        try:
            started = time.monotonic()
            stage_elapsed: Dict[str, float] = {}
            classification_started = time.monotonic()
            classifier = PageClassifier(config, gateway, renderer)
            page_results, classifier_meta = classifier.classify(pages)
            stage_elapsed["page_classification"] = round(time.monotonic() - classification_started, 3)
            toc_pages: List[int] = sorted(
                {item.page_idx for item in page_results if item.final_type == PAGE_TOC}
            )

            title = config.document_title or _infer_document_title(pages, pdf_path)
            sections, preamble = build_content_sections(pages, set(toc_pages), config)

            toc_meta: Dict[str, Any]
            match_stats: Dict[str, Any]
            match_table: List[Dict[str, Any]]
            matches: List[HeadingMatch]
            items: List[TocItem]
            refinements: List[Dict[str, Any]] = []
            toc_started = time.monotonic()
            stage_elapsed["matching"] = 0.0
            backfill_started = time.monotonic()

            if toc_pages:
                builder = TocBuilder(config, gateway, renderer)
                items, root, toc_meta = builder.build(pages, toc_pages)
                stage_elapsed["toc_tree"] = round(time.monotonic() - toc_started, 3)
                if items:
                    matcher = TitleMatcher(config, gateway)
                    matching_started = time.monotonic()
                    matches, content_blocks, match_stats = matcher.match(
                        items, pages, set(toc_pages)
                    )
                    stage_elapsed["matching"] = round(time.monotonic() - matching_started, 3)
                    backfill_started = time.monotonic()
                    if config.refine_levels:
                        refinements = _refine_item_levels(items, matches, sections)
                        toc_meta["refined_levels"] = len(refinements)
                        toc_meta["level_refinements"] = refinements
                        root = items_to_tree(items, title)
                    else:
                        root.title = title
                    attach_meta = attach_content(root, items, matches, content_blocks, sections)
                    match_table = _build_match_table(items, matches, sections)
                else:
                    backfill_started = time.monotonic()
                    items, root, matches, match_stats, match_table = self._build_direct_structure(
                        sections, title
                    )
                    toc_meta["source"] = "fallback_direct_structure"
                    attach_meta = attach_content(root, items, matches, [], sections)
            else:
                backfill_started = time.monotonic()
                items, root, matches, match_stats, match_table = self._build_direct_structure(
                    sections, title
                )
                toc_meta = {
                    "source": "none",
                    "item_count": len(items),
                    "reason": "未识别到目录页，直接使用正文标题构建结构",
                }
                attach_meta = attach_content(root, items, matches, [], sections)
                gateway.note("未识别到目录页，直接按正文标题构建结构")
                stage_elapsed["toc_tree"] = round(time.monotonic() - toc_started, 3)

            gap_meta = fill_catalog_gaps(
                root,
                items,
                matches,
                sections,
                attach_meta,
                config,
                toc_page_indices=toc_pages,
            )
            stage_elapsed["backfill"] = round(time.monotonic() - backfill_started, 3)
            gap_count = int(gap_meta.get("count") or 0)
            match_stats["inferred_count"] = gap_count
            match_stats["total_catalog_count"] = len(items) + gap_count
            match_stats["unmatched_content_count"] = len(
                attach_meta.get("unmatched_sections", [])
            )
            page_offset = _page_offset_diagnostics(items, matches, sections)
            match_stats["page_offset"] = page_offset
            offset_by_toc = {
                row["toc_index"]: row
                for row in page_offset.get("offsets", [])
            }
            for row in match_table:
                diagnostic = offset_by_toc.get(row.get("toc_index"))
                if diagnostic is not None:
                    row["page_offset"] = diagnostic["offset"]
            gap_summary = {key: value for key, value in gap_meta.items() if key != "items"}
            toc_meta["gap_fill"] = gap_summary

            root.title = title
            root.level = 0
            root.page_start = 0 if pages else None
            root.page_end = len(pages) - 1 if pages else None
            root.metadata.update(
                {
                    "role": "pdf_root",
                    "format": mineru_meta.get("format"),
                    "toc_pages": toc_pages,
                    "section_count": len(sections),
                }
            )

            document = serialize_node(root, include_bbox=config.include_bbox)
            document.update(
                {
                    "page_count": len(pages),
                    "toc_pages": toc_pages,
                    "front_matter": _serialize_blocks(preamble, config.include_bbox),
                    "unmatched_sections": attach_meta["unmatched_sections"],
                    "inferred_sections": attach_meta.get("inferred_sections", []),
                    "section_map": attach_meta["section_map"],
                    "title_page_ranges": attach_meta["title_page_ranges"],
                    "title_usage_counter": attach_meta["title_usage_counter"],
                    "match_table": match_table,
                    "page_classification": [item.to_dict() for item in page_results],
                    "metadata": {
                        "parser_version": __version__,
                        "source": {
                            "input": os.path.abspath(config.input_path),
                            "pdf": os.path.abspath(pdf_path) if pdf_path else None,
                            "mineru": mineru_meta,
                        },
                        "model": {
                            "offline": config.offline,
                            "llm_ready": gateway.llm_available,
                            "vlm_ready": gateway.vlm_available,
                            "embedding_ready": gateway.embedding_available,
                            "llm_model": config.llm_model,
                            "vlm_model": config.vlm_model,
                            "embedding_model": config.embedding_model,
                            "calls": dict(gateway.calls),
                            "llm_executed": gateway.calls["llm"] > 0,
                            "vlm_executed": gateway.calls["vlm"] > 0,
                            "embedding_executed": gateway.calls["embedding"] > 0,
                            "degraded": list(gateway.degraded),
                        },
                        "page_classification": {
                            key: value
                            for key, value in classifier_meta.items()
                            if key != "heuristic_scores"
                        },
                        "toc": toc_meta,
                        "matching": match_stats,
                        "gap_fill": gap_summary,
                        "backfill": {
                            "content_blocks": attach_meta["content_blocks"],
                            "section_count": len(sections),
                            "preamble_blocks": len(preamble),
                        },
                    },
                }
            )

            artifacts_dir = config.artifacts_dir
            if artifacts_dir is None and config.output_path:
                artifacts_dir = os.path.splitext(os.path.abspath(config.output_path))[0] + ".artifacts"
            stage_elapsed["total"] = round(time.monotonic() - started, 3)
            if artifacts_dir:
                document.setdefault("metadata", {})["artifacts_dir"] = os.path.abspath(artifacts_dir)
            if artifacts_dir:
                try:
                    writer = ArtifactWriter(
                        artifacts_dir,
                        secrets=[
                            config.llm_api_key,
                            config.mineru_api_token,
                            config.es_api_key,
                            config.es_user,
                            config.es_password,
                        ],
                    )
                    write_run_artifacts(
                        writer=writer,
                        parser_version=__version__,
                        config=config,
                        pdf_path=pdf_path,
                        elapsed=stage_elapsed,
                        gateway=gateway,
                        classifier_meta=classifier_meta,
                        page_results=page_results,
                        toc_meta=toc_meta,
                        items=items,
                        root=root,
                        match_table=match_table,
                        match_stats=match_stats,
                        sections=sections,
                        refinements=refinements,
                        gap_meta=gap_meta,
                        backfill_meta=attach_meta,
                        toc_pages=toc_pages,
                    )
                except Exception:
                    _LOG.exception("artifact generation failed")
            if config.output_path:
                output_dir = os.path.dirname(os.path.abspath(config.output_path))
                os.makedirs(output_dir, exist_ok=True)
                with open(config.output_path, "w", encoding="utf-8") as fh:
                    json.dump(document, fh, ensure_ascii=False, indent=2)
            return document
        finally:
            renderer.close()

    def _build_direct_structure(
        self,
        sections: Sequence[ContentSection],
        title: str,
    ):
        items = sections_to_items(sections)
        root = items_to_tree(items, title)
        matches = identity_matches(len(items))
        stats = {
            "catalog_count": len(items),
            "content_count": len(sections),
            "matched_count": len(matches),
            "unmatched_catalog_count": 0,
            "unmatched_content_count": 0,
            "avg_score": 1.0 if matches else 0.0,
            "strong_count": 0,
            "weak_count": 0,
            "direct_count": len(matches),
            "embedding_used": False,
        }
        return items, root, matches, stats, _build_match_table(items, matches, sections)


def parse_pdf_book(config: Config) -> Dict[str, Any]:
    """对外入口：解析一个 MinerU 结果并返回结构化 JSON 字典。"""
    return PDFBookParser(config).parse()
