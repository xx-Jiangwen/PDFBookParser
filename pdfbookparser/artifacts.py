"""Best-effort intermediate artifact output for human review."""

import json
import logging
import os
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence

_LOG = logging.getLogger("pdfbookparser.artifacts")


class ArtifactWriter:
    def __init__(self, directory: str, secrets: Optional[Sequence[str]] = None):
        self.directory = directory
        self.secrets = [secret for secret in (secrets or []) if secret]
        os.makedirs(directory, exist_ok=True)

    def _redact(self, value: Any) -> Any:
        if isinstance(value, str):
            for secret in self.secrets:
                value = value.replace(secret, "[REDACTED]")
            return value
        if isinstance(value, list):
            return [self._redact(item) for item in value]
        if isinstance(value, tuple):
            return [self._redact(item) for item in value]
        if isinstance(value, dict):
            return {key: self._redact(item) for key, item in value.items()}
        return value

    def write_json(self, name: str, data: Any) -> None:
        try:
            with open(os.path.join(self.directory, name), "w", encoding="utf-8") as stream:
                json.dump(self._redact(data), stream, ensure_ascii=False, indent=2)
        except Exception:
            _LOG.exception("artifact write failed: %s", name)

    def write_text(self, name: str, text: str) -> None:
        try:
            with open(os.path.join(self.directory, name), "w", encoding="utf-8") as stream:
                stream.write(self._redact(text))
        except Exception:
            _LOG.exception("artifact write failed: %s", name)


def _toc_item_dict(item: Any) -> Dict[str, Any]:
    result = item.to_dict()
    result["pdf_page"] = item.page_idx + 1 if item.page_idx is not None else None
    return result


def _minimal_tree(node: Any) -> Dict[str, Any]:
    metadata = getattr(node, "metadata", {}) or {}
    page_idx = metadata.get("toc_page_idx", node.page_start)
    return {
        "title": node.title,
        "level": node.level,
        "page_no": metadata.get("toc_page_no"),
        "page_idx": page_idx,
        "pdf_page": page_idx + 1 if page_idx is not None else None,
        "source": metadata.get("source"),
        "title_prefix": metadata.get("title_prefix"),
        "children": [_minimal_tree(child) for child in node.children],
    }


def render_page_classification_md(classifier_meta: Dict[str, Any], page_results: Sequence[Any]) -> str:
    head_count = classifier_meta.get("scan_head_pages", 0)
    tail_pages = classifier_meta.get("scan_tail_pages", [])
    candidate_pages = set(classifier_meta.get("vlm_candidates", []))
    fusion = classifier_meta.get("fusion", {})
    tail_text = "是，PDF 第 %s 页" % ", ".join(str(index + 1) for index in tail_pages) if tail_pages else "否"
    lines = [
        "# 页面分类",
        "",
        "- 扫描范围：PDF 第 1–%d 页（头部 %d 页）。" % (head_count, head_count),
        "- 书末回扫：%s；原因：%s。" % (tail_text, classifier_meta.get("scan_tail_reason", "未知")),
        "- VLM 候选页（PDF 页）：%s。" % ", ".join(str(index + 1) for index in sorted(candidate_pages)),
        "- 融合模式：%s；最终目录页（PDF 页）：%s。" % (
            fusion.get("mode", "unknown"),
            ", ".join(str(index + 1) for index in classifier_meta.get("toc_pages", [])),
        ),
        "",
        "| PDF 页 | 扫描 | 启发式 | VLM 候选 | LLM | LLM 理由 | LLM 批次 | VLM | VLM 批次 | 最终 | 降级 |",
        "|---:|:---:|---:|:---:|---|---|---:|---|---:|---|---|",
    ]
    scanned = set(classifier_meta.get("scanned_pages", []))
    for item in page_results:
        if item.page_idx not in scanned:
            continue
        heuristic = classifier_meta.get("heuristic_scores", {}).get(str(item.page_idx), {})
        reason = (item.llm_reason or "").replace("|", "\\|")[:40]
        lines.append(
            "| %d | 是 | %s | %s | %s / %s | %s | %s | %s / %s | %s | %s | %s |"
            % (
                item.page_idx + 1,
                heuristic.get("score", ""),
                "是" if item.page_idx in candidate_pages else "否",
                item.llm_type or "—",
                item.llm_score if item.llm_score is not None else "—",
                reason,
                classifier_meta.get("llm_batch_ids", {}).get(str(item.page_idx), "—"),
                item.vlm_type or "—",
                item.vlm_score if item.vlm_score is not None else "—",
                classifier_meta.get("vlm_batch_ids", {}).get(str(item.page_idx), "—"),
                item.final_type,
                ", ".join(item.degraded) or "—",
            )
        )
    outside = [item.page_idx for item in page_results if item.page_idx not in scanned]
    if outside:
        lines.append(
            "| PDF 第 %d–%d 页 | 否 | — | — | — | — | — | — | — | non_toc | out_of_scan_range |"
            % (outside[0] + 1, outside[-1] + 1)
        )
    return "\n".join(lines) + "\n"


def render_toc_chunks_md(chunks: Sequence[Dict[str, Any]]) -> str:
    lines = ["# 目录抽取分块", ""]
    for number, chunk in enumerate(chunks, 1):
        pages = [index + 1 for index in chunk.get("pages", [])]
        page_range = "%d–%d" % (min(pages), max(pages)) if pages else "无页"
        context = chunk.get("context", [])
        lines.extend([
            "## 块 %d：PDF 第 %s 页" % (number, page_range),
            "",
            "- 携带前文条目：%s" % (json.dumps(context, ensure_ascii=False) if context else "无"),
            "- 来源条目数：LLM %d；VLM %d；融合后 %d；离线规则 %d。" % (
                len(chunk.get("text_items", [])), len(chunk.get("vlm_items", [])),
                len(chunk.get("merged_items", [])), len(chunk.get("fallback_items", []))),
            "- 块内融合来源：%s。" % chunk.get("fusion_source", "unknown"),
            "- 页码来源：文本 %d；图像 %d；缺失 %d。" % (
                (chunk.get("page_sources") or {}).get("text", 0),
                (chunk.get("page_sources") or {}).get("image", 0),
                (chunk.get("page_sources") or {}).get("missing", 0),
            ),
            "",
        ])
    return "\n".join(lines)


def render_toc_tree_md(root: Any) -> str:
    lines = ["# 最终目录树", ""]

    def walk(node: Any, depth: int) -> None:
        if node.level > 0:
            metadata = node.metadata or {}
            page_no = metadata.get("toc_page_no")
            prefix = metadata.get("title_prefix")
            display_title = "[%s] %s" % (prefix, node.title) if prefix else node.title
            lines.append("%s- [L%d] %s（印刷页码：%s；来源：%s）" % (
                "  " * (depth - 1), node.level, display_title,
                page_no if page_no is not None else "—", metadata.get("source", "unknown")))
        for child in node.children:
            walk(child, depth + (1 if node.level > 0 else 0))

    walk(root, 0)
    return "\n".join(lines) + "\n"


def render_matching_md(
    items: Sequence[Any],
    match_table: Sequence[Dict[str, Any]],
    matching: Dict[str, Any],
    sections: Sequence[Any],
) -> str:
    lines = [
        "# 标题匹配",
        "",
        "| 目录项 | 印刷页 | 正文标题 | 类型 | Fused | Semantic | Text | 正文 PDF 页 | 偏移 |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    by_toc = {entry.get("toc_index"): entry for entry in match_table}
    candidates = matching.get("unmatched_candidates", {})
    for index, item in enumerate(items):
        match = by_toc.get(index)
        printed_page = (
            match.get("toc_page_no")
            if match is not None
            else item.page_no
        )
        offset = match.get("page_offset") if match else None
        if match:
            icon = "✅" if match.get("kind") == "strong" else ("⚠️" if match.get("kind") == "weak" else "✅")
            page_idx = match.get("content_page_idx")
            lines.append("| %s %s | %s | %s | %s | %.3f | %.3f | %.3f | %s | %s |" % (
                icon, item.title, printed_page if printed_page is not None else "—",
                match.get("content_title", ""), match.get("kind", ""),
                match.get("score", 0), match.get("semantic", 0), match.get("text", 0),
                page_idx + 1 if isinstance(page_idx, int) else "—",
                offset if offset is not None else "—"))
        else:
            lines.append(
                "| ❌ %s | %s | 未匹配 | none | — | — | — | — | — |"
                % (item.title, printed_page if printed_page is not None else "—")
            )
            for candidate in candidates.get(str(index), candidates.get(index, [])):
                lines.append("| ↳ 候选：%s | — | — | — | %.3f | %.3f | %.3f | %s | — |" % (
                    candidate.get("title", ""), candidate.get("fused", 0),
                    candidate.get("semantic", 0), candidate.get("text", 0),
                    candidate.get("page_idx", -1) + 1))
    page_offset = matching.get("page_offset") or {}
    lines.extend(["", "## 页码 offset", ""])
    lines.append(
        "- 覆盖率：%d / %d（%.1f%%）。" % (
            page_offset.get("with_page_no", 0),
            page_offset.get("total_items", len(items)),
            float(page_offset.get("coverage") or 0.0) * 100,
        )
    )
    median = page_offset.get("median")
    lines.append("- offset 中位数：%s。" % (median if median is not None else "—"))
    lines.append(
        "- offset 分布：%s。" % json.dumps(
            page_offset.get("distribution", {}),
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    lines.append(
        "- 偏离中位数超过 2：%d 条。" % page_offset.get("outlier_count", 0)
    )
    for outlier in page_offset.get("outliers", []):
        lines.append(
            "- %s：印刷页 %s，PDF 页 %s，offset %s。" % (
                outlier.get("title"),
                outlier.get("page_no"),
                outlier.get("pdf_page"),
                outlier.get("offset"),
            )
        )
    used = {match.get("content_index") for match in match_table}
    lines.extend(["", "## 未匹配正文标题", ""])
    for index, section in enumerate(sections):
        if index not in used:
            lines.append("- %s（PDF 第 %d 页）" % (section.title, section.title_page_idx + 1))
    return "\n".join(lines) + "\n"


def render_backfill_md(refinements: Sequence[Dict[str, Any]], gap_meta: Dict[str, Any]) -> str:
    def page_label(page_idx: Any) -> str:
        if not isinstance(page_idx, int):
            return "PDF 页未知"
        return "PDF 第 %d 页" % (page_idx + 1)

    lines = ["# 层级修正", ""]
    change_lines = [
        "- %s：L%s → L%s；%s" % (
            change["title"],
            change["old_level"],
            change["new_level"],
            change.get("reason", "未记录原因"),
        )
        for change in refinements
    ]
    lines.extend(change_lines or ["- 无层级修正"])
    lines.extend(["", "# 补目插入", ""])
    inserted = gap_meta.get("inserted", gap_meta.get("items", []))
    if not inserted:
        lines.append("- 无补目")
    for item in inserted:
        if item.get("catalog_parent"):
            location = "插入到「%s」之下" % item["catalog_parent"]
        else:
            location = "插入到根节点"
        if item.get("insert_after"):
            location += "，位于「%s」之后" % item["insert_after"]
        start_page = item.get("page_start")
        end_page = item.get("page_end")
        if start_page is not None and end_page is not None:
            page_range = "PDF 第 %d–%d 页" % (start_page + 1, end_page + 1)
        else:
            page_range = "PDF 页未知"
        lines.append(
            "- %s：L%s，%s（%s）" % (
                item["title"],
                item.get("level"),
                location,
                page_range,
            )
        )

    lines.extend(["", "# 并入上一节点的栏目", ""])
    merged_recurring = gap_meta.get("merged_recurring", [])
    if not merged_recurring:
        lines.append("- 无栏目并入")
    for item in merged_recurring:
        lines.append(
            "- %s → 并入「%s」（%s）" % (
                item.get("title"),
                item.get("merged_into"),
                page_label(item.get("page_start")),
            )
        )

    lines.extend(["", "# 卷号前缀合并", ""])
    merged_prefix = gap_meta.get("merged_prefix", [])
    if not merged_prefix:
        lines.append("- 无卷号前缀合并")
    for item in merged_prefix:
        lines.append(
            "- %s → 「%s」的 title_prefix（%s）" % (
                item.get("title"),
                item.get("merged_into"),
                page_label(item.get("page_start")),
            )
        )

    lines.extend(["", "# 重复栏目统计", ""])
    recurring_titles = gap_meta.get("recurring_titles", {})
    if not recurring_titles:
        lines.append("- 无重复栏目")
    for title, count in recurring_titles.items():
        lines.append("- %s：%s 次" % (title, count))

    lines.extend(["", "# 树不变量", ""])
    violation_count = int(gap_meta.get("invariant_violations") or 0)
    lines.append("- 违反数：%d" % violation_count)
    for violation in gap_meta.get("invariant_violation_details", []):
        if violation.get("type") == "depth_level_mismatch":
            lines.append(
                "- 深度/层级不一致：%s，depth=%s，level=%s，%s" % (
                    violation.get("title"),
                    violation.get("depth"),
                    violation.get("level"),
                    page_label(violation.get("page_start")),
                )
            )
        elif violation.get("type") == "page_order":
            lines.append(
                "- 页序倒退：%s（%s）→ %s（%s）" % (
                    violation.get("previous_title"),
                    page_label(violation.get("previous_page_start")),
                    violation.get("title"),
                    page_label(violation.get("page_start")),
                )
            )
    return "\n".join(lines) + "\n"


def write_run_artifacts(
    writer: ArtifactWriter,
    parser_version: str,
    config: Any,
    pdf_path: Optional[str],
    elapsed: Dict[str, float],
    gateway: Any,
    classifier_meta: Dict[str, Any],
    page_results: Sequence[Any],
    toc_meta: Dict[str, Any],
    items: Sequence[Any],
    root: Any,
    match_table: Sequence[Dict[str, Any]],
    match_stats: Dict[str, Any],
    sections: Sequence[Any],
    refinements: Sequence[Dict[str, Any]],
    gap_meta: Dict[str, Any],
    backfill_meta: Dict[str, Any],
    toc_pages: Sequence[int],
) -> None:
    safe_config = asdict(config)
    safe_config["llm_api_key"] = "***" if config.llm_api_key else ""
    safe_config["mineru_api_token"] = "***" if config.mineru_api_token else ""
    safe_config["es_api_key"] = "***" if config.es_api_key else ""
    safe_config["es_user"] = "***" if config.es_user else ""
    safe_config["es_password"] = "***" if config.es_password else ""
    calls_by_purpose: Dict[str, int] = {}
    token_usage: Dict[str, int] = {}
    for call in gateway.call_records:
        label = "%s:%s" % (call.get("channel"), call.get("purpose"))
        calls_by_purpose[label] = calls_by_purpose.get(label, 0) + 1
        for key, value in (call.get("usage") or {}).items():
            if isinstance(value, (int, float)):
                token_usage[key] = token_usage.get(key, 0) + value
    writer.write_json("00_run.json", {
        "parser_version": parser_version,
        "input": os.path.abspath(config.input_path),
        "pdf": os.path.abspath(pdf_path) if pdf_path else None,
        "config": safe_config,
        "stage_elapsed_seconds": elapsed,
        "calls": gateway.calls,
        "calls_by_channel_and_purpose": calls_by_purpose,
        "token_usage": token_usage,
        "degraded": gateway.degraded,
    })

    page_json = []
    for result in page_results:
        row = result.to_dict()
        row["pdf_page"] = result.page_idx + 1
        row["heuristic"] = classifier_meta.get("heuristic_scores", {}).get(str(result.page_idx))
        row["vlm_candidate"] = result.page_idx in classifier_meta.get("vlm_candidates", [])
        row["llm_batch"] = classifier_meta.get("llm_batch_ids", {}).get(str(result.page_idx))
        row["vlm_batch"] = classifier_meta.get("vlm_batch_ids", {}).get(str(result.page_idx))
        page_json.append(row)
    writer.write_json("01_page_classification.json", {"scan": classifier_meta, "pages": page_json})
    writer.write_text("01_page_classification.md", render_page_classification_md(classifier_meta, page_results))

    writer.write_json("02_toc_chunks.json", toc_meta.get("chunks", []))
    writer.write_text("02_toc_chunks.md", render_toc_chunks_md(toc_meta.get("chunks", [])))
    flat_items = []
    for item in items:
        row = item.to_dict()
        row["pdf_page"] = item.page_idx + 1 if item.page_idx is not None else None
        flat_items.append(row)
    writer.write_json(
        "03_toc_tree.json",
        {
            "items": flat_items,
            "deduplicated": toc_meta.get("deduplicated", []),
            "tree": _minimal_tree(root),
        },
    )
    writer.write_text("03_toc_tree.md", render_toc_tree_md(root))

    match_records = []
    for row in match_table:
        copied = dict(row)
        page_idx = copied.get("content_page_idx")
        copied["content_pdf_page"] = page_idx + 1 if isinstance(page_idx, int) else None
        match_records.append(copied)
    body_titles = [
        {
            "title": section.title,
            "page_idx": section.title_page_idx,
            "pdf_page": section.title_page_idx + 1,
        }
        for section in sections
    ]
    unmatched_indices = set(match_stats.get("unmatched_content_indices", []))
    matching_json = {
        "toc_titles": [item.title for item in items],
        "body_titles": body_titles,
        "matches": match_records,
        "unmatched_candidates": match_stats.get("unmatched_candidates", {}),
        "unmatched_body_titles": [body_titles[index] for index in unmatched_indices if index < len(body_titles)],
        "stats": match_stats,
    }
    writer.write_json("04_matching.json", matching_json)
    writer.write_text("04_matching.md", render_matching_md(items, match_records, match_stats, sections))

    gap_fill_json = dict(gap_meta)
    def add_pdf_pages(item: Dict[str, Any]) -> Dict[str, Any]:
        copied = dict(item)
        copied["page_start_idx"] = item.get("page_start")
        copied["page_end_idx"] = item.get("page_end")
        copied["page_start_pdf_page"] = (
            item["page_start"] + 1 if item.get("page_start") is not None else None
        )
        copied["page_end_pdf_page"] = (
            item["page_end"] + 1 if item.get("page_end") is not None else None
        )
        return copied

    gap_fill_json["items"] = [
        add_pdf_pages(item)
        for item in gap_meta.get("items", [])
    ]
    gap_fill_json["inserted"] = [
        add_pdf_pages(item)
        for item in gap_meta.get("inserted", gap_meta.get("items", []))
    ]
    gap_fill_json["merged_recurring"] = [
        add_pdf_pages(item)
        for item in gap_meta.get("merged_recurring", [])
    ]
    gap_fill_json["merged_prefix"] = [
        add_pdf_pages(item)
        for item in gap_meta.get("merged_prefix", [])
    ]

    page_ranges = backfill_meta.get("title_page_ranges") or {}
    page_ranges_pdf = {
        title: [
            {
                "page_start_idx": start,
                "page_end_idx": end,
                "page_start_pdf_page": start + 1,
                "page_end_pdf_page": end + 1,
            }
            for start, end in spans
        ]
        for title, spans in page_ranges.items()
    }
    writer.write_json(
        "05_backfill.json",
        {
            "level_refinements": list(refinements),
            "gap_fill": gap_fill_json,
            "section_map": backfill_meta.get("section_map"),
            "page_ranges": page_ranges,
            "page_ranges_pdf": page_ranges_pdf,
        },
    )
    writer.write_text("05_backfill.md", render_backfill_md(refinements, gap_meta))
    calls_jsonl = "".join(
        json.dumps(call, ensure_ascii=False) + "\n" for call in gateway.call_records
    )
    writer.write_text("llm_calls.jsonl", calls_jsonl)
    invariant_lines = [
        "- 树不变量违反：%s" % gap_meta.get("invariant_violations", 0)
    ]
    for violation in gap_meta.get("invariant_violation_details", [])[:5]:
        if violation.get("type") == "depth_level_mismatch":
            invariant_lines.append(
                "- 树不变量：%s depth=%s level=%s" % (
                    violation.get("title"),
                    violation.get("depth"),
                    violation.get("level"),
                )
            )
        elif violation.get("type") == "page_order":
            invariant_lines.append(
                "- 树不变量：%s 页序 %s → %s" % (
                    violation.get("previous_title"),
                    violation.get("previous_page_start"),
                    violation.get("page_start"),
                )
            )
    summary = [
        "# 解析摘要", "",
        "- 目录页（PDF 页）：%s" % ", ".join(str(index + 1) for index in toc_pages),
        "- 目录条目：%d" % len(items),
        "- 匹配：%s / %s" % (match_stats.get("matched_count", 0), match_stats.get("catalog_count", 0)),
        "- 页码覆盖：%s / %s（%.1f%%）" % (
            (match_stats.get("page_offset") or {}).get("with_page_no", 0),
            len(items),
            float((match_stats.get("page_offset") or {}).get("coverage") or 0.0) * 100,
        ),
        "- 页码 offset 中位数：%s；离群：%s" % (
            (match_stats.get("page_offset") or {}).get("median", "—"),
            (match_stats.get("page_offset") or {}).get("outlier_count", 0),
        ),
        "- 模型调用：%s" % json.dumps(gateway.calls, ensure_ascii=False),
        "- 阶段耗时（秒）：%s" % json.dumps(elapsed, ensure_ascii=False), "", "## 文件", "",
    ]
    filenames = [
        "00_run.json",
        "01_page_classification.md",
        "02_toc_chunks.md",
        "03_toc_tree.md",
        "04_matching.md",
        "05_backfill.md",
        "llm_calls.jsonl",
    ]
    for filename in filenames:
        summary.append("- [%s](%s)" % (filename, filename))
    summary.extend([
        "", "## 需要人工关注", "",
        "- 弱匹配：%s" % match_stats.get("weak_count", 0),
        "- 未匹配目录项：%s" % match_stats.get("unmatched_catalog_count", 0),
    ] + invariant_lines + [
        "- 降级原因：%s" % ("；".join(gateway.degraded) if gateway.degraded else "无"),
        "- 跨块去重：%d 条" % len(toc_meta.get("deduplicated", [])), "",
    ])
    writer.write_text("summary.md", "\n".join(summary))
