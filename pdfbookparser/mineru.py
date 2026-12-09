"""MinerU 解析结果适配。

仅支持 MinerU v2 ``content_list`` 分页结构：

    [
      [
        {"type": "title", "content": {"title_content": [...], "level": 1}, "bbox": [...]},
        {"type": "paragraph", "content": {"paragraph_content": [...]}, "bbox": [...]}
      ],
      ...
    ]

两者统一归一化为 ``PageData`` 列表，后续流水线不再关心原始格式。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from .models import (
    TYPE_EQUATION,
    TYPE_IMAGE,
    TYPE_LIST,
    TYPE_OTHER,
    TYPE_PAGE_FOOTER,
    TYPE_PAGE_FOOTNOTE,
    TYPE_PAGE_HEADER,
    TYPE_PAGE_NUMBER,
    TYPE_PARAGRAPH,
    TYPE_TABLE,
    TYPE_TITLE,
    Block,
    PageData,
)

_TYPE_MAP = {
    "title": TYPE_TITLE,
    "doc_title": TYPE_TITLE,
    "paragraph_title": TYPE_TITLE,
    "paragraph": TYPE_PARAGRAPH,
    "text": TYPE_PARAGRAPH,
    "index": TYPE_PARAGRAPH,
    "page_header": TYPE_PAGE_HEADER,
    "header": TYPE_PAGE_HEADER,
    "page_footer": TYPE_PAGE_FOOTER,
    "footer": TYPE_PAGE_FOOTER,
    "page_number": TYPE_PAGE_NUMBER,
    "page_footnote": TYPE_PAGE_FOOTNOTE,
    "table": TYPE_TABLE,
    "image": TYPE_IMAGE,
    "figure": TYPE_IMAGE,
    "list": TYPE_LIST,
    "equation": TYPE_EQUATION,
    "interline_equation": TYPE_EQUATION,
    "equation_interline": TYPE_EQUATION,
}

_CONTENT_KEYS = (
    "title_content",
    "paragraph_content",
    "page_header_content",
    "page_footer_content",
    "page_number_content",
    "list_content",
    "table_content",
    "image_caption",
    "image_footnote",
    "equation_content",
    "content",
)


def detect_format(data: Any) -> str:
    """识别 MinerU v2 分页结构；旧扁平结构直接拒绝。"""
    if isinstance(data, dict):
        for key in ("pages", "content_list", "data"):
            if key in data:
                return detect_format(data[key])
        if isinstance(data.get("content"), (dict, list)) and "page_idx" in data:
            return "v2"
        return "v1"

    if isinstance(data, list):
        if not data:
            return "v1"
        if any(isinstance(item, list) for item in data):
            return "v2"
        if all(isinstance(item, dict) for item in data):
            if any(isinstance(item.get("blocks"), list) for item in data):
                return "v2"
            if any(isinstance(item.get("content"), (dict, list)) for item in data):
                return "v2"
            return "v1"
    return "v1"


def _join_content(value: Any) -> str:
    """递归拼接 v2 嵌套 content 中的文本。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts = [_join_content(item) for item in value]
        return "".join(part for part in parts if part)
    if isinstance(value, dict):
        if "html" in value and isinstance(value["html"], str):
            return value["html"]
        if "content" in value:
            return _join_content(value["content"])
        if "text" in value:
            return _join_content(value["text"])
        parts = []
        for key in ("caption", "body", "items", "spans"):
            if key in value:
                parts.append(_join_content(value[key]))
        return "".join(parts)
    return ""


def _v2_block_text(block: Dict[str, Any]) -> str:
    content = block.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, dict):
        for key in _CONTENT_KEYS:
            if key in content:
                text = _join_content(content[key]).strip()
                if text:
                    return text
        # 兜底：扫描 content 中所有叶子 content/text 字段
        return _join_content(content).strip()
    if isinstance(content, list):
        return _join_content(content).strip()
    for key in ("text", "html"):
        if isinstance(block.get(key), str):
            return block[key].strip()
    return ""


def _to_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _v2_block(block: Dict[str, Any], page_idx: int, order: int) -> Optional[Block]:
    raw_type = str(block.get("type") or "").strip()
    content = block.get("content") if isinstance(block.get("content"), dict) else {}
    text = _v2_block_text(block)
    level = _to_int(content.get("level")) or _to_int(block.get("level"))

    if not raw_type:
        if "title_content" in content:
            raw_type = "title"
        elif "paragraph_content" in content:
            raw_type = "paragraph"

    norm_type = _TYPE_MAP.get(raw_type.lower(), TYPE_OTHER)
    if norm_type == TYPE_PARAGRAPH and level and level > 0:
        norm_type = TYPE_TITLE
    if not text and norm_type not in {TYPE_IMAGE, TYPE_TABLE}:
        return None

    bbox = block.get("bbox")
    return Block(
        page_idx=page_idx,
        order=order,
        type=norm_type,
        text=text,
        level=level if level and level > 0 else None,
        bbox=bbox if isinstance(bbox, list) else None,
        raw_type=raw_type,
    )


def _unwrap_pages(data: Any) -> Any:
    if isinstance(data, dict):
        for key in ("pages", "content_list", "data"):
            if key in data:
                return data[key]
    return data


def _group_v2_pages(data: Any) -> List[Tuple[int, List[Dict[str, Any]]]]:
    data = _unwrap_pages(data)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError("MinerU v2 数据顶层必须是数组")

    grouped: Dict[int, List[Dict[str, Any]]] = {}

    for index, page in enumerate(data):
        if isinstance(page, list):
            page_idx = index
            blocks = page
        elif isinstance(page, dict):
            if isinstance(page.get("blocks"), list):
                value = _to_int(page.get("page_idx"))
                page_idx = index if value is None else value
                blocks = page["blocks"]
            elif isinstance(page.get("content"), (dict, list)) and "type" in page:
                value = _to_int(page.get("page_idx"))
                page_idx = index if value is None else value
                blocks = [page]
            else:
                value = _to_int(page.get("page_idx"))
                page_idx = index if value is None else value
                blocks = []
        else:
            continue
        grouped.setdefault(page_idx, []).extend(
            [item for item in blocks if isinstance(item, dict)]
        )

    return sorted(grouped.items(), key=lambda kv: kv[0])


def normalize_mineru(data: Any, fmt: str = "auto") -> Tuple[List[PageData], Dict[str, Any]]:
    """把 MinerU 原始 JSON 归一化为按页码排列的 PageData 列表。"""
    actual = detect_format(data) if fmt == "auto" else fmt
    if actual != "v2":
        raise ValueError("仅支持 MinerU v2 分页格式的 content_list；请提供 v2 JSON。")
    grouped = _group_v2_pages(data)
    block_factory = _v2_block

    max_page = max((page_idx for page_idx, _ in grouped), default=-1)
    pages: List[PageData] = [PageData(page_idx=i) for i in range(max_page + 1)]

    block_count = 0
    title_count = 0
    noise_count = 0
    for page_idx, raw_blocks in grouped:
        page = pages[page_idx]
        for order, raw in enumerate(raw_blocks):
            block = block_factory(raw, page_idx, order)
            if block is None:
                continue
            block_count += 1
            if block.is_title:
                title_count += 1
            if block.is_noise:
                noise_count += 1
            page.blocks.append(block)

    meta = {
        "format": actual,
        "page_count": len(pages),
        "block_count": block_count,
        "title_count": title_count,
        "noise_count": noise_count,
    }
    return pages, meta


def load_mineru(path: str, fmt: str = "auto") -> Tuple[List[PageData], Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return normalize_mineru(data, fmt)
