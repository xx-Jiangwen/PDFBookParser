"""Re-run parsing stages from saved artifacts without extraction or classification."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .artifacts import ArtifactWriter, write_run_artifacts
from .backfill import (
    attach_content,
    build_content_sections,
    fill_catalog_gaps,
    serialize_node,
)
from .config import Config
from .llm import ModelGateway
from .matcher import TitleMatcher
from .mineru import load_mineru
from .models import PAGE_TOC, PageTypeResult, TocItem
from .pipeline import (
    _build_match_table,
    _page_offset_diagnostics,
    _refine_item_levels,
)
from .toc import items_to_tree
from .version import __version__

_SECRET_FIELDS = {
    "llm_api_key",
    "mineru_api_token",
    "es_api_key",
    "es_user",
    "es_password",
}


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _toc_item(raw: Dict[str, Any]) -> TocItem:
    return TocItem(
        title=str(raw.get("title") or ""),
        level=max(1, int(raw.get("level") or 1)),
        page_no=raw.get("page_no"),
        page_idx=raw.get("page_idx"),
        source=str(raw.get("source") or "fallback"),
        page_source=raw.get("page_source"),
    )


def _page_result(raw: Dict[str, Any]) -> PageTypeResult:
    return PageTypeResult(
        page_idx=int(raw["page_idx"]),
        llm_type=raw.get("llm_type"),
        llm_score=raw.get("llm_score"),
        vlm_type=raw.get("vlm_type"),
        vlm_score=raw.get("vlm_score"),
        final_type=str(raw.get("final_type") or "non_toc"),
        reason=str(raw.get("reason") or ""),
        llm_reason=str(raw.get("llm_reason") or ""),
        vlm_reason=str(raw.get("vlm_reason") or ""),
        degraded=list(raw.get("degraded") or []),
    )


def _replay_config(
    source: Dict[str, Any],
    config_path: Optional[str],
    *,
    matcher_mode: Optional[str],
    dp_window: Optional[int],
    max_lookahead: Optional[int],
) -> Config:
    known = {item.name for item in fields(Config)}
    overrides: Dict[str, Any] = {}
    for key, value in (source.get("config") or {}).items():
        if key not in known:
            continue
        if key in _SECRET_FIELDS and value in ("", "***"):
            continue
        overrides[key] = value
    if matcher_mode is not None:
        overrides["matcher_mode"] = matcher_mode
    if dp_window is not None:
        overrides["dp_window"] = dp_window
    if max_lookahead is not None:
        overrides["max_lookahead"] = max_lookahead
    return Config.load(config_path=config_path, overrides=overrides)


def _embedding_usage(gateway: ModelGateway) -> Dict[str, int]:
    usage: Dict[str, int] = {}
    for record in gateway.call_records:
        if record.get("channel") != "embedding":
            continue
        for key, value in (record.get("usage") or {}).items():
            if isinstance(value, (int, float)):
                usage[key] = usage.get(key, 0) + int(value)
    return usage


def replay_artifacts(
    artifacts_dir: str,
    output_dir: str,
    *,
    content_list: Optional[str] = None,
    config_path: Optional[str] = None,
    matcher_mode: Optional[str] = None,
    dp_window: Optional[int] = None,
    max_lookahead: Optional[int] = None,
    embedding_cache: Optional[Dict[str, List[float]]] = None,
) -> Dict[str, Any]:
    """Re-run title matching, level refinement, content attachment, and gap filling."""
    source_dir = Path(artifacts_dir).resolve()
    run_path = source_dir / "00_run.json"
    tree_path = source_dir / "03_toc_tree.json"
    classification_path = source_dir / "01_page_classification.json"
    for required in (run_path, tree_path, classification_path):
        if not required.exists():
            raise FileNotFoundError("重放缺少 artifact：%s" % required)

    source_run = _read_json(run_path)
    tree_artifact = _read_json(tree_path)
    classification = _read_json(classification_path)
    input_path = content_list or source_run.get("input")
    if not input_path:
        raise ValueError("00_run.json 缺少 input，且未提供 --content-list")
    if not Path(input_path).exists():
        raise FileNotFoundError("content_list 不存在：%s" % input_path)

    config = _replay_config(
        source_run,
        config_path,
        matcher_mode=matcher_mode,
        dp_window=dp_window,
        max_lookahead=max_lookahead,
    )
    config.input_path = str(Path(input_path).resolve())
    target_dir = Path(output_dir).resolve()
    target_artifacts = target_dir / "result.artifacts"
    result_path = target_dir / "result.json"
    target_dir.mkdir(parents=True, exist_ok=True)
    config.artifacts_dir = str(target_artifacts)
    config.output_path = str(result_path)

    started = time.monotonic()
    pages, mineru_meta = load_mineru(config.input_path, config.format)
    page_results = [
        _page_result(row)
        for row in sorted(
            classification.get("pages") or [],
            key=lambda item: int(item["page_idx"]),
        )
    ]
    toc_pages = sorted(
        {item.page_idx for item in page_results if item.final_type == PAGE_TOC}
    )
    classifier_meta = dict(classification.get("scan") or {})
    classifier_meta["toc_pages"] = toc_pages
    gateway = ModelGateway(config)
    if embedding_cache is not None:
        gateway._embedding_cache = embedding_cache

    sections_started = time.monotonic()
    sections, preamble = build_content_sections(pages, set(toc_pages), config)
    section_seconds = time.monotonic() - sections_started

    items: List[TocItem] = [
        _toc_item(raw) for raw in (tree_artifact.get("items") or [])
    ]
    title = str((tree_artifact.get("tree") or {}).get("title") or "PDF文档")
    root = items_to_tree(items, title)

    matching_started = time.monotonic()
    matches, content_blocks, match_stats = TitleMatcher(config, gateway).match(
        items,
        pages,
        set(toc_pages),
    )
    matching_seconds = time.monotonic() - matching_started

    backfill_started = time.monotonic()
    refinements: List[Dict[str, Any]] = []
    if config.refine_levels:
        refinements = _refine_item_levels(items, matches, sections)
        root = items_to_tree(items, title)
    attach_meta = attach_content(
        root,
        items,
        matches,
        content_blocks,
        sections,
    )
    match_table = _build_match_table(items, matches, sections)
    gap_meta = fill_catalog_gaps(
        root,
        items,
        matches,
        sections,
        attach_meta,
        config,
        toc_page_indices=toc_pages,
    )
    gap_count = int(gap_meta.get("count") or 0)
    match_stats["inferred_count"] = gap_count
    match_stats["total_catalog_count"] = len(items) + gap_count
    match_stats["unmatched_content_count"] = len(
        attach_meta.get("unmatched_sections", [])
    )
    page_offset = _page_offset_diagnostics(items, matches, sections)
    match_stats["page_offset"] = page_offset
    offset_by_toc = {
        row["toc_index"]: row for row in page_offset.get("offsets", [])
    }
    for row in match_table:
        diagnostic = offset_by_toc.get(row.get("toc_index"))
        if diagnostic is not None:
            row["page_offset"] = diagnostic["offset"]

    gap_summary = {key: value for key, value in gap_meta.items() if key != "items"}
    toc_meta = {
        "source": "replay",
        "item_count": len(items),
        "chunks": source_run.get("toc_chunks") or [],
        "deduplicated": tree_artifact.get("deduplicated") or [],
        "refined_levels": len(refinements),
        "level_refinements": refinements,
        "gap_fill": gap_summary,
    }
    chunks_path = source_dir / "02_toc_chunks.json"
    if chunks_path.exists():
        chunks = _read_json(chunks_path)
        if isinstance(chunks, list):
            toc_meta["chunks"] = chunks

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
            "front_matter": [
                block.to_content_dict(include_bbox=config.include_bbox)
                for block in preamble
            ],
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
                    "pdf": source_run.get("pdf"),
                    "mineru": mineru_meta,
                    "replayed_from": str(source_dir),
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
                "artifacts_dir": str(target_artifacts),
            },
        }
    )

    elapsed = {
        "page_classification": 0.0,
        "toc_tree": 0.0,
        "sections": round(section_seconds, 3),
        "matching": round(matching_seconds, 3),
        "backfill": round(time.monotonic() - backfill_started, 3),
        "total": round(time.monotonic() - started, 3),
    }
    writer = ArtifactWriter(
        str(target_artifacts),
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
        pdf_path=source_run.get("pdf"),
        elapsed=elapsed,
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
    _write_json(result_path, document)

    if gateway.calls["llm"] or gateway.calls["vlm"]:
        raise RuntimeError("重放意外调用了 LLM/VLM")
    return {
        "result_json": str(result_path),
        "artifacts_dir": str(target_artifacts),
        "matcher_mode": config.matcher_mode,
        "dp_window": config.dp_window,
        "max_lookahead": config.max_lookahead,
        "catalog_count": len(items),
        "content_count": len(content_blocks),
        "matches": sum(match.content_index >= 0 for match in matches),
        "strong": match_stats["strong_count"],
        "weak": match_stats["weak_count"],
        "inferred": gap_count,
        "invariant_violations": gap_meta.get("invariant_violations", 0),
        "elapsed_seconds": elapsed["total"],
        "embedding_calls": gateway.calls["embedding"],
        "embedding_usage": _embedding_usage(gateway),
    }


def compare_matching(
    original_artifacts: str,
    replayed_artifacts: str,
) -> Dict[str, Any]:
    """Compare every catalog item's matched content index and kind."""

    def rows(directory: str) -> Dict[int, Tuple[int, str]]:
        data = _read_json(Path(directory) / "04_matching.json")
        matched = {
            int(row["toc_index"]): (
                int(row.get("content_index", -1)),
                str(row.get("kind") or "none"),
            )
            for row in data.get("matches") or []
        }
        return {
            index: matched.get(index, (-1, "none"))
            for index in range(len(data.get("toc_titles") or []))
        }

    expected = rows(original_artifacts)
    actual = rows(replayed_artifacts)
    differences = []
    for index in sorted(set(expected) | set(actual)):
        left = expected.get(index, (-1, "none"))
        right = actual.get(index, (-1, "none"))
        if left != right:
            differences.append(
                {
                    "toc_index": index,
                    "original_content_index": left[0],
                    "original_kind": left[1],
                    "replay_content_index": right[0],
                    "replay_kind": right[1],
                }
            )
    return {
        "catalog_count": len(expected),
        "equal": not differences,
        "differences": differences,
    }


def build_replay_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdfbookparser eval replay",
        description="从已保存 artifacts 重放标题匹配与内容回填",
    )
    parser.add_argument("--artifacts", required=True, help="原始 .artifacts 目录")
    parser.add_argument("--output", required=True, help="重放输出目录")
    parser.add_argument("--content-list", help="覆盖 00_run.json 中的 content_list")
    parser.add_argument("--config", help="本地模型连接配置，仅用于在线标题向量")
    parser.add_argument("--matcher", choices=["greedy", "dp"])
    parser.add_argument("--dp-window", type=int)
    parser.add_argument("--max-lookahead", type=int)
    return parser


def replay_main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_replay_parser().parse_args(
        list(argv) if argv is not None else None
    )
    try:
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
    except Exception as exc:
        print("重放失败: %s" % exc, file=sys.stderr)
        return 1
