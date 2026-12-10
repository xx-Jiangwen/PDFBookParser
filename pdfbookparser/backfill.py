"""内容回填。

对应专利步骤 D50~D60：

* 同一页内，相邻两个标题项之间的内容归第一个标题项；
* 跨页时，后一页第一个标题项之前的内容归前一页最后一个标题项；
* 生成 section_map、标题到页面范围的反向索引、标题使用计数器；
* 最终输出以 PDF 为根的嵌套 JSON。
"""

from __future__ import annotations

import re
from collections import Counter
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
from .toc import is_front_back_matter, numbering_level

_MAX_EXPANDED_TITLE_CHARS = 40
# Back matter whose internal headings are listing categories, not catalog
# structure: unmatched headings after it are kept as its content.
_TERMINAL_MATTER_TITLES = {
    normalize_title(title)
    for title in ("参考文献", "索引", "references", "bibliography", "index")
}
_VOLUME_ONLY_RE = re.compile(
    r"^卷\s*[一二三四五六七八九十百千零〇两\d]+$"
)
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


def _recurring_section_titles(
    sections: Sequence[ContentSection],
    items: Sequence[TocItem],
    minimum: int,
) -> Tuple[Dict[str, int], Dict[str, str]]:
    counts: Counter[str] = Counter()
    displays: Dict[str, str] = {}
    for section in sections:
        key = normalize_title(section.title)
        counts[key] += 1
        displays.setdefault(key, section.title)

    catalog_titles = {normalize_title(item.title) for item in items}
    recurring = {
        key: count
        for key, count in counts.items()
        if count >= minimum and key not in catalog_titles
    }
    return recurring, {
        key: displays[key]
        for key in recurring
    }


def _merge_section_into_node(
    node: TocNode,
    section: ContentSection,
    reason: str,
    content_index: int,
    prepend: bool = False,
) -> None:
    blocks = [section.title_block] + list(section.blocks)
    if prepend:
        node.content = blocks + node.content
    else:
        node.content.extend(blocks)
    node.page_start = (
        section.page_start
        if node.page_start is None
        else min(node.page_start, section.page_start)
    )
    node.page_end = (
        section.page_end
        if node.page_end is None
        else max(node.page_end, section.page_end)
    )
    merged = node.metadata.setdefault("merged_sections", [])
    merged.append(
        {
            "title": section.title,
            "reason": reason,
            "content_index": content_index,
            "page_start": section.page_start,
            "page_end": section.page_end,
        }
    )


def _mark_section(
    attach_meta: Dict[str, Any],
    content_index: int,
    source: str,
    target: Optional[TocNode],
    reason: str,
) -> None:
    for record in attach_meta.get("section_map", []):
        if record.get("content_index") != content_index:
            continue
        record["matched"] = True
        record["match_source"] = source
        record["merged_into"] = target.title if target is not None else None
        record["merge_reason"] = reason
        if source == "inferred":
            record["inferred"] = True
        break
    attach_meta["unmatched_sections"] = [
        item
        for item in attach_meta.get("unmatched_sections", [])
        if item.get("content_index") != content_index
    ]


def _insertion_level(
    section: ContentSection,
    previous_catalog: Optional[TocNode],
) -> int:
    numbered_level = numbering_level(section.title, True)
    inferred_level = numbered_level or int(section.level or 1)
    inferred_level = max(1, min(6, inferred_level))
    if previous_catalog is None:
        return inferred_level
    if numbered_level == 1:
        return 1
    return min(6, max(inferred_level, previous_catalog.level + 1))


def _estimated_anchor_positions(
    items: Sequence[TocItem],
    matches: Sequence[HeadingMatch],
    sections: Sequence[ContentSection],
    candidates: Sequence[int],
) -> Dict[int, float]:
    """Place unmatched page-numbered catalog items by their printed page.

    The printed-to-physical page offset is taken from matched items. An
    unmatched item is positioned just before the first unmatched candidate
    section, between its matched catalog neighbours, whose page reaches the
    estimated physical page. Returns ``toc_index -> fractional content index``.
    """
    match_by_toc = {
        match.toc_index: match.content_index
        for match in matches
        if match.content_index >= 0 and match.content_index < len(sections)
    }
    offsets = [
        sections[content_index].title_page_idx - items[toc_index].page_no
        for toc_index, content_index in match_by_toc.items()
        if toc_index < len(items) and items[toc_index].page_no is not None
    ]
    if len(offsets) < 3:
        return {}
    offsets.sort()
    median = offsets[len(offsets) // 2]
    stable = sum(1 for offset in offsets if abs(offset - median) <= 2)
    if stable < 0.8 * len(offsets):
        return {}

    candidate_set = set(candidates)
    positions: Dict[int, float] = {}
    last_position = -1.0
    for toc_index, item in enumerate(items):
        if toc_index in match_by_toc:
            last_position = float(match_by_toc[toc_index])
            continue
        if item.page_no is None:
            continue
        upper = len(sections)
        for later in range(toc_index + 1, len(items)):
            if later in match_by_toc:
                upper = match_by_toc[later]
                break
        estimated_page = item.page_no + median
        for content_index in range(int(last_position) + 1, upper):
            if content_index not in candidate_set:
                continue
            if sections[content_index].title_page_idx >= estimated_page:
                position = max(content_index - 0.5, last_position + 0.001)
                positions[toc_index] = position
                last_position = position
                break
    return positions


def _cover_titles(
    root: TocNode,
    sections: Sequence[ContentSection],
    first_content: int,
    front_boundary: int,
) -> Set[str]:
    titles = {normalize_title(root.title)} if root.title else set()
    for section in sections[:first_content]:
        if section.title_page_idx <= front_boundary:
            titles.add(normalize_title(section.title))
    titles.discard("")
    return titles


def _is_terminal_matter(node: Optional[TocNode]) -> bool:
    return node is not None and normalize_title(node.title) in _TERMINAL_MATTER_TITLES


def _is_structural_heading(title: str) -> bool:
    inferred = infer_heading(title)
    return bool(
        numbering_level(title) is not None
        or (inferred is not None and inferred[1] in {"chapter", "appendix", "numbered"})
        or is_front_back_matter(title)
    )


def tree_invariant_violations(root: TocNode) -> List[Dict[str, Any]]:
    violations: List[Dict[str, Any]] = []
    rows: List[Tuple[int, TocNode]] = []

    def walk(node: TocNode, depth: int) -> None:
        for child in node.children:
            child_depth = depth + 1
            if child_depth != child.level:
                violations.append(
                    {
                        "type": "depth_level_mismatch",
                        "title": child.title,
                        "depth": child_depth,
                        "level": child.level,
                        "page_start": child.page_start,
                    }
                )
            rows.append((child_depth, child))
            walk(child, child_depth)

    walk(root, 0)
    for (_, previous), (_, current) in zip(rows, rows[1:]):
        if (
            previous.page_start is not None
            and current.page_start is not None
            and current.page_start < previous.page_start
        ):
            violations.append(
                {
                    "type": "page_order",
                    "previous_title": previous.title,
                    "previous_page_start": previous.page_start,
                    "title": current.title,
                    "page_start": current.page_start,
                }
            )
    return violations


def _with_tree_invariants(
    root: TocNode,
    result: Dict[str, Any],
) -> Dict[str, Any]:
    violations = tree_invariant_violations(root)
    result["invariant_violations"] = len(violations)
    result["invariant_violation_details"] = violations[:20]
    return result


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
        return _with_tree_invariants(
            root,
            {
                "enabled": False,
                "count": 0,
                "items": [],
                "inserted": [],
                "merged_recurring": [],
                "merged_prefix": [],
                "recurring_titles": {},
            },
        )

    nodes = root.walk()[1:]
    if len(nodes) != len(items):
        return _with_tree_invariants(
            root,
            {
                "enabled": True,
                "count": 0,
                "items": [],
                "inserted": [],
                "merged_recurring": [],
                "merged_prefix": [],
                "recurring_titles": {},
                "skipped_reason": "catalog_tree_mismatch",
            },
        )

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
        return _with_tree_invariants(
            root,
            {
                "enabled": True,
                "count": 0,
                "items": [],
                "inserted": [],
                "merged_recurring": [],
                "merged_prefix": [],
                "recurring_titles": {},
                "skipped_no_anchor": len(sections) - len(matched_content),
            },
        )

    first_content = anchors[0]["content_index"]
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

    estimated_positions = _estimated_anchor_positions(items, matches, sections, candidates)
    for toc_index, position in estimated_positions.items():
        node = nodes[toc_index]
        node.metadata["page_estimated"] = True
        node.metadata["estimated_anchor_position"] = position
        anchors.append({"toc_index": toc_index, "content_index": position, "node": node})
    anchors.sort(key=lambda item: item["content_index"])
    last_content = anchors[-1]["content_index"]
    cover_titles = _cover_titles(root, sections, first_content, front_boundary)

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

    recurring_counts, recurring_displays = _recurring_section_titles(
        sections,
        items,
        config.gap_fill_recurring_min,
    )
    inserted: List[Dict[str, Any]] = []
    merged_recurring: List[Dict[str, Any]] = []
    merged_prefix: List[Dict[str, Any]] = []
    merged_terminal: List[Dict[str, Any]] = []
    back_cover: List[Dict[str, Any]] = []
    last_inferred: Optional[TocNode] = None
    last_gap: Optional[Tuple[Any, Any]] = None
    previous_node: Optional[TocNode] = None
    node_by_content = {
        match.content_index: nodes[match.toc_index]
        for match in matches
        if match.content_index >= 0 and 0 <= match.toc_index < len(nodes)
    }

    for content_index in range(len(sections)):
        if content_index in matched_content:
            previous_node = node_by_content.get(content_index)
            continue
        if content_index not in candidates:
            continue

        section = sections[content_index]
        prev_anchor = None
        next_anchor = None
        for anchor in anchors:
            if anchor["content_index"] < content_index:
                prev_anchor = anchor
            elif anchor["content_index"] > content_index:
                next_anchor = anchor
                break

        if (
            _VOLUME_ONLY_RE.fullmatch(section.title.strip())
            and len(section.blocks) <= 1
            and next_anchor is not None
            and next_anchor["node"].page_start is not None
            and abs(section.title_page_idx - next_anchor["node"].page_start) <= 1
        ):
            target = next_anchor["node"]
            prefix = section.title.strip()
            existing = target.metadata.get("title_prefix")
            if existing:
                target.metadata["title_prefix"] = "%s %s" % (existing, prefix)
            else:
                target.metadata["title_prefix"] = prefix
            _merge_section_into_node(
                target,
                section,
                "纯卷号且紧邻下一目录锚点",
                content_index,
                prepend=True,
            )
            _mark_section(
                attach_meta,
                content_index,
                "merged_prefix",
                target,
                "纯卷号并入下一目录锚点",
            )
            merged_prefix.append(
                {
                    "title": section.title,
                    "title_prefix": prefix,
                    "merged_into": target.title,
                    "page_start": section.page_start,
                    "page_end": section.page_end,
                    "content_index": content_index,
                    "content_count": len(section.blocks) + 1,
                }
            )
            continue

        # 末个目录锚点之后重复出现封面书名：封底/宣传页，不并入上一节点。
        is_back_cover = bool(
            next_anchor is None
            and content_index > last_content
            and normalize_title(section.title) in cover_titles
        )
        recurring_key = normalize_title(section.title)
        if recurring_key in recurring_counts and not is_back_cover:
            if previous_node is not None:
                _merge_section_into_node(
                    previous_node,
                    section,
                    "重复栏目并入上一节点",
                    content_index,
                )
                _mark_section(
                    attach_meta,
                    content_index,
                    "merged_into_previous",
                    previous_node,
                    "重复栏目并入上一节点",
                )
                merged_recurring.append(
                    {
                        "title": section.title,
                        "normalized_title": recurring_key,
                        "count": recurring_counts[recurring_key],
                        "merged_into": previous_node.title,
                        "page_start": section.page_start,
                        "page_end": section.page_end,
                        "content_index": content_index,
                        "content_count": len(section.blocks) + 1,
                    }
                )
            continue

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
        previous_catalog = prev_anchor["node"] if prev_anchor else None
        if (
            not is_back_cover
            and last_inferred is None
            and _is_terminal_matter(previous)
            and not _is_structural_heading(section.title)
        ):
            # 参考文献/索引内部的分类小标题不是目录结构，保留为其正文内容。
            _merge_section_into_node(
                previous,  # type: ignore[arg-type]
                section,
                "参考文献/索引内部标题并入该节点",
                content_index,
            )
            _mark_section(
                attach_meta,
                content_index,
                "merged_into_terminal",
                previous,
                "参考文献/索引内部标题并入该节点",
            )
            merged_terminal.append(
                {
                    "title": section.title,
                    "merged_into": previous.title,  # type: ignore[union-attr]
                    "page_start": section.page_start,
                    "page_end": section.page_end,
                    "content_index": content_index,
                    "content_count": len(section.blocks) + 1,
                }
            )
            previous_node = previous
            continue
        if is_back_cover:
            # 尾部重复书名（封底/宣传页）另起顶层，不挂到最后一个目录节点下。
            level = 1
            previous = None
            next_node = None
        else:
            level = _insertion_level(section, previous_catalog)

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

        if is_back_cover:
            parent = root
            insert_at = len(parent.children)
        elif previous is None and next_node is not None:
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

        # 父节点之下只能深一层，保证 level 与树深度一致。
        level = min(level, parent.level + 1 if parent is not root else 1)
        node.level = level
        if is_back_cover:
            node.metadata["role"] = "back_cover"
            back_cover.append({"title": section.title, "content_index": content_index})
        parent.children.insert(insert_at, node)
        parent_map[id(node)] = parent
        node.metadata["catalog_parent"] = parent.title if parent is not root else None

        _mark_section(
            attach_meta,
            content_index,
            "inferred",
            node,
            "正文标题位于相邻目录锚点之间",
        )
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
        previous_node = node

    _fill_node_pages(root)
    attach_meta["inferred_sections"] = inserted
    return _with_tree_invariants(
        root,
        {
            "enabled": True,
            "count": len(inserted),
            "items": inserted,
            "inserted": inserted,
            "merged_recurring": merged_recurring,
            "merged_prefix": merged_prefix,
            "merged_terminal": merged_terminal,
            "back_cover": back_cover,
            "estimated_anchors": [
                {"title": items[toc_index].title, "position": position}
                for toc_index, position in sorted(estimated_positions.items())
            ],
            "recurring_titles": {
                recurring_displays[key]: count
                for key, count in sorted(
                    recurring_counts.items(),
                    key=lambda item: (-item[1], item[0]),
                )
            },
            "skipped_front_matter": skipped_front_matter,
        },
    )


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
            page_source="text",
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
