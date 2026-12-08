"""端到端流水线编排。

获取 PDF / MinerU 数据 → 预处理 → 页面类型识别 → 目录树构建 →
标题匹配 → 内容回填 → 输出以 PDF 为根的嵌套 JSON。
"""

from __future__ import annotations

import json
import os
import time
import logging
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence

from .version import __version__
from .backfill import (
    attach_content,
    build_content_sections,
    fill_catalog_gaps,
    identity_matches,
    sections_to_items,
    serialize_node,
)
from .artifacts import ArtifactWriter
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
from .toc import TocBuilder, items_to_tree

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
) -> int:
    changed = 0
    for item, match in zip(items, matches):
        if match.content_index < 0 or match.content_index >= len(sections):
            continue
        level = sections[match.content_index].level
        if level and 1 <= level <= 6 and level != item.level:
            item.level = level
            changed += 1
    return changed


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
        table.append(match.to_dict(toc_title=toc_title, content_title=content_title))
    return table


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
            classifier = PageClassifier(config, gateway, renderer)
            page_results, classifier_meta = classifier.classify(pages)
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

            if toc_pages:
                builder = TocBuilder(config, gateway, renderer)
                items, root, toc_meta = builder.build(pages, toc_pages)
                if items:
                    matcher = TitleMatcher(config, gateway)
                    matches, content_blocks, match_stats = matcher.match(
                        items, pages, set(toc_pages)
                    )
                    if config.refine_levels:
                        refined = _refine_item_levels(items, matches, sections)
                        toc_meta["refined_levels"] = refined
                        root = items_to_tree(items, title)
                    else:
                        root.title = title
                    attach_meta = attach_content(root, items, matches, content_blocks, sections)
                    match_table = _build_match_table(items, matches, sections)
                else:
                    items, root, matches, match_stats, match_table = self._build_direct_structure(
                        sections, title
                    )
                    toc_meta["source"] = "fallback_direct_structure"
                    attach_meta = attach_content(root, items, matches, [], sections)
            else:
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
            match_stats["unmatched_content_count"] = max(
                0, int(match_stats.get("unmatched_content_count") or 0) - gap_count
            )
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

            if config.output_path:
                output_dir = os.path.dirname(os.path.abspath(config.output_path))
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                with open(config.output_path, "w", encoding="utf-8") as fh:
                    json.dump(document, fh, ensure_ascii=False, indent=2)
            artifacts_dir = config.artifacts_dir
            if artifacts_dir is None and config.output_path:
                artifacts_dir = os.path.splitext(os.path.abspath(config.output_path))[0] + ".artifacts"
            if artifacts_dir:
                try:
                    writer = ArtifactWriter(artifacts_dir)
                    safe_config = asdict(config); safe_config["llm_api_key"] = "***" if config.llm_api_key else ""
                    by_channel_purpose={}
                    token_usage={}
                    for call in gateway.call_records:
                        key=call["channel"]+":"+call["purpose"];by_channel_purpose[key]=by_channel_purpose.get(key,0)+1
                        for usage_key,value in (call.get("usage") or {}).items():
                            if isinstance(value,(int,float)): token_usage[usage_key]=token_usage.get(usage_key,0)+value
                    writer.write_json("00_run.json", {"parser_version":__version__,"input":os.path.abspath(config.input_path),"pdf":os.path.abspath(pdf_path) if pdf_path else None,"config":safe_config,"elapsed_seconds":round(time.monotonic()-started,3),"calls":gateway.calls,"calls_by_channel_and_purpose":by_channel_purpose,"token_usage":token_usage,"degraded":gateway.degraded})
                    classification={"scan":classifier_meta,"pages":[dict(x.to_dict(),heuristic=classifier_meta.get("heuristic_scores",{}).get(str(x.page_idx)),vlm_candidate=x.page_idx in classifier_meta.get("vlm_candidates",[])) for x in page_results]}
                    writer.write_json("01_page_classification.json",classification)
                    rows=["| 页 | 分数 | LLM | VLM | 最终 | 降级 |","|---:|---:|---|---|---|---|"]
                    for x in page_results: rows.append("| %d | %s | %s/%s | %s/%s | %s | %s |"%(x.page_idx+1,(classifier_meta.get("heuristic_scores",{}).get(str(x.page_idx),{}) or {}).get("score",""),x.llm_type,x.llm_score,x.vlm_type,x.vlm_score,x.final_type,", ".join(x.degraded)))
                    writer.write_text("01_page_classification.md","\n".join(rows)+"\n")
                    writer.write_json("02_toc_chunks.json",toc_meta.get("chunks",[]))
                    tree_data={"items":[i.to_dict() for i in items],"deduplicated":toc_meta.get("deduplicated",[]),"tree":document}
                    writer.write_json("03_toc_tree.json",tree_data)
                    writer.write_text("03_toc_tree.md","\n".join("  "*(i.level-1)+"- [L%d] %s（%s）"%(i.level,i.title,i.page_no if i.page_no is not None else "?") for i in items)+"\n")
                    match_data={"toc_titles":[i.title for i in items],"body_titles":[{"title":s.title,"page_idx":s.title_page_idx} for s in sections],"matches":match_table,"stats":match_stats}
                    writer.write_json("04_matching.json",match_data)
                    writer.write_text("04_matching.md","| 目录项 | 正文项 | 类型 | 分数 | 正文页 |\n|---|---|---|---:|---:|\n"+"\n".join("| %s | %s | %s | %s | %s |"%(m.get("toc_title",""),m.get("content_title",""),m.get("kind",""),m.get("score",""),m.get("content_page_idx","")) for m in match_table)+"\n")
                    writer.write_json("05_backfill.json",{"levels_refined":toc_meta.get("refined_levels",0),"gap_fill":gap_meta,"section_map":attach_meta.get("section_map"),"page_ranges":attach_meta.get("title_page_ranges")})
                    writer.write_text("05_backfill.md",json.dumps({"levels_refined":toc_meta.get("refined_levels",0),"gap_fill":gap_meta},ensure_ascii=False,indent=2)+"\n")
                    writer.write_text("llm_calls.jsonl","".join(json.dumps(x,ensure_ascii=False)+"\n" for x in gateway.call_records))
                    writer.write_text("summary.md","# 解析摘要\n\n- 目录页：%s\n- 目录条目：%d\n- 匹配数：%s\n- 模型调用：%s\n- 总耗时：%.2f 秒\n- 降级：%s\n"%(toc_pages,len(items),match_stats.get("matched_count"),gateway.calls, time.monotonic()-started, gateway.degraded))
                    document.setdefault("metadata",{})["artifacts_dir"]=os.path.abspath(artifacts_dir)
                except Exception:
                    _LOG.exception("artifact generation failed")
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
