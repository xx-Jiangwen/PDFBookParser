"""内容回填。

对应专利步骤 D50~D60：

* 同一页内，相邻两个标题项之间的内容归第一个标题项；
* 跨页时，后一页第一个标题项之前的内容归前一页最后一个标题项；
* 生成 section_map、标题到页面范围的反向索引、标题使用计数器；
* 最终输出以 PDF 为根的嵌套 JSON。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .config import Config
from .models import (
    TYPE_PARAGRAPH,
    TYPE_TITLE,
    Block,
    ContentSection,
    HeadingMatch,
    PageData,
    TocItem,
    TocNode,
)
from .similarity import normalize_title

_MAX_EXPANDED_TITLE_CHARS = 40
_HEADING_PATTERNS: Tuple[Tuple[re.Pattern[str], str, int], ...] = (
    (re.compile(r"^第\s*[一二三四五六七八九十百千零〇两\d]+\s*[章篇卷部编](?:\s|$)"), "chapter", 1),
    (re.compile(r"^第\s*[一二三四五六七八九十百千零〇两\d]+\s*节(?:\s|$)"), "section", 2),
    (re.compile(r"^卷\s*[一二三四五六七八九十百千零〇两\d]+(?:\s|$)"), "volume", 1),
    (re.compile(r"^附录\s*[A-Za-z一二三四五六七八九十\d]*(?:\s|$)"), "appendix", 1),
    (re.compile(r"^\d+(?:\.\d+){1,3}\s+\S"), "numbered", 0),
    (re.compile(r"^(序言|前言|后记|跋|致谢|参考文献|索引|凡例|出版说明|导读)$"), "front_back", 1),
)


def infer_heading(text: str) -> Optional[Tuple[int, str]]:
    """从短行推断标题层级；返回 ``(level, rule)``，不是标题则返回 None。"""
    value = (text or "").strip()
    if not value or "\n" in value or len(value) > _MAX_EXPANDED_TITLE_CHARS:
        return None
    if value[-1] in "。！？；：.!?;:":
        return None
    for pattern, rule, fixed_level in _HEADING_PATTERNS:
        if not pattern.search(value):
            continue
        if rule == "numbered":
            level = min(6, max(1, value.split(" ", 1)[0].count(".") + 1))
        else:
            level = fixed_level
        return level, rule
    return None


def _promote_heading(block: Block, config: Config) -> bool:
    """把满足短行/正则条件的段落提升为标题块，并记录推断来源。"""
    if block.is_title:
        if block.level is None:
            inferred = infer_heading(block.text)
            if inferred:
                block.level = inferred[0]
                block.title_rule = inferred[1]
        return True
    if not config.expand_title_candidates or block.type != TYPE_PARAGRAPH:
        return False
    inferred = infer_heading(block.text)
    if inferred is None:
        return False
    block.type = TYPE_TITLE
    block.level = inferred[0]
    block.title_inferred = True
    block.title_rule = inferred[1]
    return True



def build_content_sections(
    pages: List[PageData],
    toc_page_indices: Set[int],
    config: Config,
) -> Tuple[List[ContentSection], List[Block]]:
    """按标题切分正文，返回章节列表与首个标题前的导言内容。"""
    sections: List[ContentSection] = []
    preamble: List[Block] = []
    current: Optional[ContentSection] = None
    after_toc = False
    pending_after_toc: List[Block] = []

    for page in pages:
        if page.page_idx in toc_page_indices:
            # 目录页是结构边界：目录之后、第一个正文标题之前的内容归入下一标题
            current = None
            after_toc = True
            continue

        for block in page.blocks:
            if not block.text.strip():
                continue
            if block.is_noise and not config.include_noise:
                continue

            if _promote_heading(block, config):
                section = ContentSection(
                    title=block.text.strip(),
                    level=block.level,
                    title_page_idx=block.page_idx,
                    title_block=block,
                    title_source="expanded" if block.title_inferred else "title",
                    title_rule=block.title_rule,
                )
                if after_toc and pending_after_toc:
                    section.blocks.extend(pending_after_toc)
                    pending_after_toc = []
                sections.append(section)
                current = section
                after_toc = False
            elif current is not None:
                current.blocks.append(block)
            elif after_toc:
                pending_after_toc.append(block)
            else:
                preamble.append(block)

    # 文档末尾仍处于目录后待定状态的内容，作为导言保留
    if pending_after_toc:
        preamble.extend(pending_after_toc)
    return sections, preamble


def attach_content(
    root: TocNode,
    items: Sequence[TocItem],
    matches: Sequence[HeadingMatch],
    content_blocks: Sequence[Block],
    sections: Sequence[ContentSection],
) -> Dict[str, Any]:
    """把匹配到的章节内容挂到目录树节点下，并生成辅助索引。"""
    nodes = root.walk()[1:]  # 去掉合成根节点
    usage_counter: Dict[str, int] = {}
    matched_content_indices = set()

    for match in matches:
        if match.content_index < 0:
            continue
        if match.toc_index >= len(nodes) or match.content_index >= len(sections):
            continue
        node = nodes[match.toc_index]
        section = sections[match.content_index]
        matched_content_indices.add(match.content_index)

        node.content = list(section.blocks)
        node.page_start = section.page_start
        node.page_end = section.page_end
        node.metadata.update(
            {
                "match_score": round(match.score, 4),
                "match_kind": match.kind,
                "match_semantic": round(match.semantic, 4),
                "match_text": round(match.text, 4),
                "content_index": match.content_index,
                "content_title": section.title,
                "content_page_start": section.page_start,
                "content_page_end": section.page_end,
            }
        )

    # 标题使用计数器：按内容起始页从低到高分配
    ordered = sorted(
        [match for match in matches if match.content_index >= 0],
        key=lambda item: (
            sections[item.content_index].page_start if item.content_index < len(sections) else 0,
            item.content_index,
        ),
    )
    for match in ordered:
        if match.toc_index >= len(nodes) or match.content_index >= len(sections):
            continue
        node = nodes[match.toc_index]
        key = normalize_title(sections[match.content_index].title)
        usage_counter[key] = usage_counter.get(key, 0) + 1
        node.metadata["title_usage"] = usage_counter[key]
        node.metadata["title_usage_key"] = key

    _fill_node_pages(root)

    section_map: List[Dict[str, Any]] = []
    title_page_ranges: Dict[str, List[List[int]]] = {}
    unmatched_sections: List[Dict[str, Any]] = []
    match_by_content = {
        match.content_index: match for match in matches if match.content_index >= 0
    }
    for index, section in enumerate(sections):
        match = match_by_content.get(index)
        record = {
            "content_index": index,
            "title": section.title,
            "level": section.level,
            "title_source": section.title_source,
            "title_rule": section.title_rule,
            "page_start": section.page_start,
            "page_end": section.page_end,
            "content_count": len(section.blocks),
            "matched": index in matched_content_indices,
            "match_source": match.kind if match else "none",
            "inferred": False,
        }
        section_map.append(record)
        title_page_ranges.setdefault(section.title, []).append(
            [section.page_start, section.page_end]
        )
        if index not in matched_content_indices:
            unmatched_sections.append(
                {
                    "content_index": index,
                    "title": section.title,
                    "level": section.level,
                    "title_source": section.title_source,
                    "title_rule": section.title_rule,
                    "page_start": section.page_start,
                    "page_end": section.page_end,
                    "content": [block.to_content_dict() for block in section.blocks],
                }
            )

    return {
        "section_map": section_map,
        "title_page_ranges": title_page_ranges,
        "unmatched_sections": unmatched_sections,
        "inferred_sections": [],
        "title_usage_counter": usage_counter,
        "content_blocks": len(content_blocks),
    }


def fill_catalog_gaps(
    root: TocNode,
    items: Sequence[TocItem],
    matches: Sequence[HeadingMatch],
    sections: Sequence[ContentSection],
    attach_meta: Dict[str, Any],
    config: Config,
    toc_page_indices: Sequence[int] = (),
) -> Dict[str, Any]:
    """把未匹配正文标题按位置补进原目录节点之间或两端。

    补入节点使用 ``metadata.source = "inferred"``，不改动原目录节点及其
    匹配关系；目录页之前的前置内容不补入，避免把封面/出版说明当成章。
    """
    if not config.catalog_gap_fill:
        return {"enabled": False, "count": 0, "items": []}

    nodes = root.walk()[1:]
    if len(nodes) != len(items):
        return {
            "enabled": True,
            "count": 0,
            "items": [],
            "skipped_reason": "catalog_tree_mismatch",
        }

    parent_map: Dict[int, TocNode] = {}
    for parent in root.walk():
        for child in parent.children:
            parent_map[id(child)] = parent

    matched_content = {match.content_index for match in matches if match.content_index >= 0}
    anchors = [
        {
            "toc_index": match.toc_index,
            "content_index": match.content_index,
            "node": nodes[match.toc_index],
        }
        for match in matches
        if match.content_index >= 0 and 0 <= match.toc_index < len(nodes)
    ]
    anchors.sort(key=lambda item: item["content_index"])
    if not anchors:
        return {
            "enabled": True,
            "count": 0,
            "items": [],
            "skipped_no_anchor": len(sections) - len(matched_content),
        }

    first_content = anchors[0]["content_index"]
    last_content = anchors[-1]["content_index"]
    front_boundary = max(toc_page_indices) if toc_page_indices else -1
    candidates: List[int] = []
    skipped_front_matter = 0
    for index in range(len(sections)):
        if index in matched_content:
            continue
        if index < first_content and sections[index].title_page_idx <= front_boundary:
            skipped_front_matter += 1
            continue
        candidates.append(index)

    def direct_child_containing(parent: TocNode, node: TocNode) -> Optional[TocNode]:
        current: Optional[TocNode] = node
        while current is not None and parent_map.get(id(current)) is not parent:
            current = parent_map.get(id(current))
        return current if current is not None and parent_map.get(id(current)) is parent else None

    def parent_for_level(node: TocNode, level: int) -> TocNode:
        parent = parent_map.get(id(node)) or root
        while parent is not root and parent.level >= level:
            parent = parent_map.get(id(parent)) or root
        return parent

    inserted: List[Dict[str, Any]] = []
    last_inferred: Optional[TocNode] = None
    last_gap: Optional[Tuple[Any, Any]] = None

    for content_index in sorted(candidates):
        section = sections[content_index]
        prev_anchor = None
        next_anchor = None
        for anchor in anchors:
            if anchor["content_index"] < content_index:
                prev_anchor = anchor
            elif anchor["content_index"] > content_index:
                next_anchor = anchor
                break

        gap: Tuple[Any, Any] = (
            prev_anchor["toc_index"] if prev_anchor else "__before__",
            next_anchor["toc_index"] if next_anchor else "__after__",
        )
        if gap != last_gap:
            last_inferred = None
            last_gap = gap
        previous: Optional[TocNode] = (
            last_inferred if last_inferred is not None else (
                prev_anchor["node"] if prev_anchor else None
            )
        )
        next_node: Optional[TocNode] = next_anchor["node"] if next_anchor else None
        level = int(section.level or 1)
        level = max(1, min(6, level))

        node = TocNode(
            title=section.title,
            level=level,
            page_start=section.page_start,
            page_end=section.page_end,
            content=list(section.blocks),
            metadata={
                "source": "inferred",
                "inferred": True,
                "inferred_reason": "catalog_gap_fill",
                "match_kind": "inferred",
                "content_index": content_index,
                "content_title": section.title,
                "content_page_start": section.page_start,
                "content_page_end": section.page_end,
                "title_source": section.title_source,
                "title_rule": section.title_rule,
                "insert_after": previous.title if previous else None,
                "insert_before": next_node.title if next_node else None,
            },
        )

        if previous is None and next_node is not None:
            parent = parent_for_level(next_node, level)
            child = direct_child_containing(parent, next_node)
            insert_at = parent.children.index(child) if child is not None else 0
        elif previous is not None and next_node is None:
            if level > previous.level:
                parent = previous
                insert_at = len(parent.children)
            else:
                parent = parent_for_level(previous, level)
                child = direct_child_containing(parent, previous)
                insert_at = (
                    parent.children.index(child) + 1
                    if child is not None
                    else len(parent.children)
                )
        elif previous is not None and next_node is not None:
            if level > previous.level:
                parent = previous
                child = direct_child_containing(previous, next_node)
                insert_at = (
                    previous.children.index(child)
                    if child is not None
                    else len(previous.children)
                )
            else:
                parent = parent_for_level(previous, level)
                next_child = direct_child_containing(parent, next_node)
                prev_child = direct_child_containing(parent, previous)
                if next_child is not None:
                    insert_at = parent.children.index(next_child)
                elif prev_child is not None:
                    insert_at = parent.children.index(prev_child) + 1
                else:
                    insert_at = len(parent.children)
        else:
            parent = root
            insert_at = len(parent.children)

        parent.children.insert(insert_at, node)
        node.metadata["catalog_parent"] = parent.title if parent is not root else None

        for record in attach_meta.get("section_map", []):
            if record.get("content_index") == content_index:
                record["matched"] = True
                record["match_source"] = "inferred"
                record["inferred"] = True
                break
        attach_meta["unmatched_sections"] = [
            item
            for item in attach_meta.get("unmatched_sections", [])
            if item.get("content_index") != content_index
        ]
        inserted.append(
            {
                "title": section.title,
                "level": level,
                "page_start": section.page_start,
                "page_end": section.page_end,
                "content_index": content_index,
                "content_count": len(section.blocks),
                "title_source": section.title_source,
                "title_rule": section.title_rule,
                "insert_after": node.metadata["insert_after"],
                "insert_before": node.metadata["insert_before"],
                "catalog_parent": node.metadata["catalog_parent"],
                "source": "inferred",
            }
        )
        last_inferred = node

    _fill_node_pages(root)
    attach_meta["inferred_sections"] = inserted
    return {
        "enabled": True,
        "count": len(inserted),
        "items": inserted,
        "skipped_front_matter": skipped_front_matter,
    }


def _fill_node_pages(root: TocNode) -> None:
    for node in reversed(root.walk()):
        pages: List[int] = []
        if node.page_start is not None:
            pages.append(node.page_start)
        if node.page_end is not None:
            pages.append(node.page_end)
        for child in node.children:
            if child.page_start is not None:
                pages.append(child.page_start)
            if child.page_end is not None:
                pages.append(child.page_end)
        if pages:
            node.page_start = min(pages)
            node.page_end = max(pages)


def serialize_node(node: TocNode, include_bbox: bool = False) -> Dict[str, Any]:
    return {
        "title": node.title,
        "level": node.level,
        "page_start": node.page_start,
        "page_end": node.page_end,
        "content": [
            block.to_content_dict(include_bbox=include_bbox) for block in node.content
        ],
        "children": [
            serialize_node(child, include_bbox=include_bbox) for child in node.children
        ],
        "metadata": node.metadata,
    }


def sections_to_items(sections: Sequence[ContentSection]) -> List[TocItem]:
    """无目录页时，直接用正文标题构造目录项。"""
    return [
        TocItem(
            title=section.title,
            level=section.level or 1,
            page_no=section.page_start,
            page_idx=section.page_start,
            source="content",
        )
        for section in sections
    ]


def identity_matches(count: int) -> List[HeadingMatch]:
    return [
        HeadingMatch(
            toc_index=index,
            content_index=index,
            score=1.0,
            kind="direct",
            semantic=1.0,
            text=1.0,
        )
        for index in range(count)
    ]
