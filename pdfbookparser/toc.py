"""目录树构建。

对应专利步骤 S40：文本 LLM 抽取 + 页面图像 VLM 抽取 + 提示词融合。
模型不可用时，使用目录文本的行级规则抽取作为降级路径。
"""

from __future__ import annotations

import re
import logging
from collections import Counter, defaultdict, deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import Config
from .llm import ModelGateway
from .models import PageData, TocItem, TocNode
from .pdf import PageImageRenderer
from .similarity import normalize_title

_LOG = logging.getLogger("pdfbookparser.toc")

_LEADER_RE = re.compile(r"(?:\s*[.．·…]\s*){2,}")
_TRAILING_PAGE_RE = re.compile(r"^(.*?)(?:\s+|[.．·…]+)\s*(\d{1,4})\s*$")
_CHAPTER_RE = re.compile(
    r"^(?:第\s*[一二三四五六七八九十百千零〇两\d]+\s*[章篇部卷编]|\d{1,3}\s*[章篇](?!节))"
)
_APPENDIX_RE = re.compile(r"^附\s*录(?:$|[\sA-Za-z\d一二三四五六七八九十:：])")
_LETTER_NUMBER_RE = re.compile(r"^([A-Z](?:[.．]\d+)+)(?=\s|[^\w.．]|[\u4e00-\u9fff]|$)")
_TRAILING_ROMAN_RE = re.compile(r"^(.*?\S)\s+([ivxlcdm]{1,7})$")
# A short label at the start of a title: optional prefix word (``第``, ``附录``,
# ``Chapter`` or a 1-3 character OCR variant of them) followed by a chapter
# number or an appendix letter. Used to recognise a parent from its children.
_LEADING_LABEL_RE = re.compile(
    r"^(?:[^\sA-Za-z\d.．]{1,3}\s*|[A-Za-z]+\s+)?([A-Z]|\d{1,3})"
    r"(?=$|\s|[\u4e00-\u9fff:：、])"
)
_CHILD_LABEL_RE = re.compile(r"^([A-Z]|\d{1,3})[.．]\d")
_MATTER_TITLES = {
    normalize_title(title)
    for title in (
        "序", "序言", "前言", "译者序", "推荐序", "自序",
        "后记", "跋", "致谢", "参考文献", "索引", "术语表",
        "preface", "foreword", "acknowledgments", "acknowledgements",
        "references", "bibliography", "index", "afterword", "glossary",
    )
}
_SECTION_RE = re.compile(r"^第\s*[一二三四五六七八九十百千零〇两\d]+\s*节")
_VOLUME_RE = re.compile(r"^卷\s*[一二三四五六七八九十百千零〇两\d]+(?:$|\s)")
_MULTI_NUMBER_RE = re.compile(r"^(\d+(?:[.．]\d+){1,})")
_SINGLE_NUMBER_RE = re.compile(r"^([1-9])(?:[.．、]\s*|\s+)(?=\D)")
_CHINESE_NUMBER_RE = re.compile(r"^([一二三四五六七八九十百千零〇两]+)[、.．]\s*(?=\D)")


def _clean_title(text: str) -> str:
    text = _LEADER_RE.sub(" ", text or "")
    text = re.sub(r"\s+", " ", text).strip(" .．·…\t")
    return text


def numbering_level(
    title: str,
    has_previous_level_one: bool = False,
) -> Optional[int]:
    """Return a level derived only from a title's numbering pattern.

    Single Arabic and Chinese number markers are relative: without a previous
    level-one numbered entry they start at level one, otherwise they mark a
    subsection. Model and MinerU levels are deliberately not consulted.
    """
    title = title.strip()
    if _SECTION_RE.match(title):
        return 2
    if _CHAPTER_RE.match(title) or _VOLUME_RE.match(title) or _APPENDIX_RE.match(title):
        return 1

    numbered = _LETTER_NUMBER_RE.match(title)
    if numbered:
        separators = re.findall(r"[.．]", numbered.group(1))
        return min(6, len(separators) + 1)

    numbered = _MULTI_NUMBER_RE.match(title)
    if numbered:
        separators = re.findall(r"[.．]", numbered.group(1))
        return min(6, len(separators) + 1)

    numbered = _SINGLE_NUMBER_RE.match(title)
    if numbered:
        return 2 if has_previous_level_one else 1

    if _CHINESE_NUMBER_RE.match(title):
        return 2 if has_previous_level_one else 1
    return None


def is_front_back_matter(title: str) -> bool:
    """Whether a title names book-level front or back matter (前言, 参考文献...)."""
    return normalize_title(title) in _MATTER_TITLES


def _leading_label(title: str) -> Optional[str]:
    match = _LEADING_LABEL_RE.match(title.strip())
    return match.group(1) if match else None


def _promote_labelled_parents(items: List[TocItem]) -> None:
    """Lift an unrecognised entry whose label owns the following numbered entry.

    ``3章 神经网络`` followed by ``3.1 ...`` or an OCR-damaged ``对录A ...``
    followed by ``A.1 ...`` is the parent of that numbered entry, so its level
    is one above the child's level regardless of its damaged prefix.
    """
    for index, item in enumerate(items[:-1]):
        if numbering_level(item.title) is not None:
            continue
        label = _leading_label(item.title)
        if label is None:
            continue
        following = items[index + 1].title.strip()
        child = _CHILD_LABEL_RE.match(following)
        if child is None or child.group(1) != label:
            continue
        child_level = numbering_level(following, True)
        if child_level is None or child_level < 2:
            continue
        item.level = child_level - 1


def _infer_level(
    title: str,
    previous_level: Optional[int],
    previous_non_numbered_level: Optional[int] = None,
    previous_item_numbering_level: Optional[int] = None,
    has_numbering: bool = False,
    has_previous_level_one: bool = False,
) -> int:
    """Infer a fallback TOC level without cumulative short-title depth."""
    level = numbering_level(title, has_previous_level_one)
    if level is not None:
        return level
    if is_front_back_matter(title):
        return 1

    if not has_numbering:
        return 1
    if previous_item_numbering_level == 1 and previous_level == 1:
        return 2
    return previous_non_numbered_level or previous_level or 1


def _clean_toc_lines(text: str) -> List[Tuple[str, Optional[int]]]:
    lines: List[Tuple[str, Optional[int]]] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or re.fullmatch(r"\d+", line):
            continue
        if normalize_title(line) in {"目录", "contents", "tableofcontents"}:
            continue

        line = _LEADER_RE.sub(" ", line)
        line = re.sub(r"\s+", " ", line).strip()

        page_no: Optional[int] = None
        match = _TRAILING_PAGE_RE.match(line)
        if match:
            title_part = _clean_title(match.group(1))
            number = int(match.group(2))
            # 标题部分必须包含非数字字符，避免把纯编号当条目
            if title_part and re.search(r"[^\d]", title_part):
                line = title_part
                page_no = number
        else:
            # Front matter is usually printed with lower-case roman page numbers
            # (``前言 xiii``); they are not physical-page evidence, only noise.
            roman = _TRAILING_ROMAN_RE.match(line)
            if roman and re.search(r"[^\x00-\x7f]", roman.group(1)):
                line = roman.group(1)
        line = _clean_title(line)
        if not line or re.fullmatch(r"\d+", line):
            continue
        lines.append((line, page_no))
    return lines


def parse_toc_text(text: str) -> List[TocItem]:
    """目录文本降级抽取：逐行识别标题、层级与印刷页码。"""
    items: List[TocItem] = []
    previous_level: Optional[int] = None
    previous_non_numbered_level: Optional[int] = None
    previous_item_numbering_level: Optional[int] = None
    lines = _clean_toc_lines(text)
    has_numbering = any(numbering_level(line) is not None for line, _ in lines)
    has_previous_level_one = False

    for line, page_no in lines:
        item_numbering_level = numbering_level(line, has_previous_level_one)
        level = _infer_level(
            line,
            previous_level,
            previous_non_numbered_level=previous_non_numbered_level,
            previous_item_numbering_level=previous_item_numbering_level,
            has_numbering=has_numbering,
            has_previous_level_one=has_previous_level_one,
        )
        if item_numbering_level is None:
            previous_non_numbered_level = level
        elif item_numbering_level == 1:
            has_previous_level_one = True
        previous_level = level
        previous_item_numbering_level = item_numbering_level
        # Printed numbering cannot identify the PDF physical page when covers,
        # roman-numbered front matter, or inserted pages exist. Keep it as evidence
        # and leave physical page resolution to matched body headings.
        page_idx = None
        items.append(
            TocItem(
                title=line,
                level=level,
                page_no=page_no,
                page_idx=page_idx,
                source="fallback",
                page_source="text" if page_no is not None else None,
            )
        )
    _promote_labelled_parents(items)
    return items


def _extract_items(raw: Any) -> List[Any]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("items", "toc", "catalog", "titles", "children", "data"):
            value = raw.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                nested = _extract_items(value)
                if nested:
                    return nested
        # 单节点
        if any(key in raw for key in ("title", "name", "heading", "text")):
            return [raw]
    return []


def _normalize_items(raw: Any, source: str) -> List[TocItem]:
    items: List[TocItem] = []
    for entry in _extract_items(raw):
        if not isinstance(entry, dict):
            continue
        title = entry.get("title") or entry.get("name") or entry.get("heading") or entry.get("text")
        if not isinstance(title, str):
            continue
        title = _clean_title(title)
        if not title:
            continue

        level = entry.get("level", entry.get("lvl", entry.get("depth", 1)))
        try:
            level = int(level)
        except (TypeError, ValueError):
            level = 1
        level = max(1, min(6, level))

        page_no = entry.get("page", entry.get("page_no", entry.get("page_number")))
        try:
            page_no = int(page_no) if page_no is not None else None
        except (TypeError, ValueError):
            page_no = None

        page_idx = entry.get("page_idx")
        try:
            page_idx = int(page_idx) if page_idx is not None else None
        except (TypeError, ValueError):
            page_idx = None
        # A caller-provided physical page_idx is trusted; deriving it from a
        # printed page number assumes away front matter and is unsafe.

        items.append(
            TocItem(
                title=title,
                level=level,
                page_no=page_no,
                page_idx=page_idx,
                source=source,
                page_source=(
                    "image"
                    if page_no is not None and source == "vlm"
                    else (
                        "text"
                        if page_no is not None and source in {"llm", "fallback"}
                        else None
                    )
                ),
            )
        )
    return items


def _items_by_title(items: Sequence[TocItem]) -> Dict[str, Any]:
    grouped = defaultdict(deque)
    for item in items:
        grouped[normalize_title(item.title)].append(item)
    return grouped


def _merge_fallback(text_items: List[TocItem], image_items: List[TocItem]) -> List[TocItem]:
    """无 LLM 融合时的本地合并：文本为主，图像补页码/补条目。"""
    if not text_items:
        return image_items
    if not image_items:
        return text_items

    image_by_title = _items_by_title(image_items)
    merged: List[TocItem] = []
    used_images = set()
    for item in text_items:
        key = normalize_title(item.title)
        candidates = image_by_title.get(key)
        counterpart = candidates.popleft() if candidates else None
        page_no = item.page_no
        page_idx = item.page_idx
        page_source = item.page_source
        if counterpart is not None:
            used_images.add(id(counterpart))
            page_no = page_no if page_no is not None else counterpart.page_no
            page_idx = page_idx if page_idx is not None else counterpart.page_idx
            if page_source is None and counterpart.page_no is not None:
                page_source = "image"
        merged.append(
            TocItem(
                title=item.title,
                level=item.level,
                page_no=page_no,
                page_idx=page_idx,
                source="merged",
                page_source=page_source,
            )
        )

    # 文本结果明显少于图像结果时，追加图像中未出现的条目
    if len(image_items) > len(text_items) * 1.5:
        for item in image_items:
            if id(item) not in used_images:
                merged.append(
                    TocItem(
                        title=item.title,
                        level=item.level,
                        page_no=item.page_no,
                        page_idx=item.page_idx,
                        source="vlm",
                        page_source=item.page_source,
                    )
                )
    return merged


def _fill_pages_from_image(items: List[TocItem], image_items: List[TocItem]) -> None:
    if not image_items:
        return
    image_by_title = _items_by_title(image_items)
    for item in items:
        if item.page_no is not None:
            continue
        candidates = image_by_title.get(normalize_title(item.title))
        counterpart = candidates.popleft() if candidates else None
        if counterpart is not None and counterpart.page_no is not None:
            item.page_no = counterpart.page_no
            item.page_idx = counterpart.page_idx
            item.page_source = "image"


def _fill_pages(items: List[TocItem], fallback: List[TocItem]) -> None:
    if not fallback:
        return
    fallback_by_title = _items_by_title(fallback)
    for item in items:
        if item.page_no is None:
            candidates = fallback_by_title.get(normalize_title(item.title))
            counterpart = candidates.popleft() if candidates else None
            if counterpart is not None:
                item.page_no = counterpart.page_no
                item.page_idx = counterpart.page_idx
                if counterpart.page_no is not None:
                    item.page_source = "text"


def _label_merged_page_sources(
    items: List[TocItem],
    text_items: Sequence[TocItem],
    image_items: Sequence[TocItem],
) -> None:
    text_by_title = _items_by_title(text_items)
    image_by_title = _items_by_title(image_items)
    for item in items:
        key = normalize_title(item.title)
        text_candidates = text_by_title.get(key)
        image_candidates = image_by_title.get(key)
        text_item = text_candidates.popleft() if text_candidates else None
        image_item = image_candidates.popleft() if image_candidates else None
        if item.page_no is None or item.page_source is not None:
            continue
        if image_item is not None and image_item.page_no == item.page_no:
            item.page_source = "image"
        elif text_item is not None and text_item.page_no is not None:
            item.page_source = "text"
        elif image_item is not None and image_item.page_no is not None:
            item.page_source = "image"
        else:
            item.page_source = "text"


def _page_source_stats(items: Sequence[TocItem]) -> Dict[str, int]:
    stats = {"text": 0, "image": 0, "missing": 0}
    for item in items:
        if item.page_no is None:
            stats["missing"] += 1
        elif item.page_source == "image":
            stats["image"] += 1
        else:
            stats["text"] += 1
    return stats


def _deduplicate_chunk_boundary(
    previous: Sequence[TocItem], current: Sequence[TocItem], boundary_size: int = 5
) -> Tuple[List[TocItem], List[Dict[str, Any]]]:
    """Remove only matching, page-numbered entries at adjacent chunk edges."""
    previous_keys = {
        (normalize_title(item.title), item.page_no)
        for item in previous[-boundary_size:]
        if item.page_no is not None
    }
    kept: List[TocItem] = []
    removed: List[Dict[str, Any]] = []
    for index, item in enumerate(current):
        key = (normalize_title(item.title), item.page_no)
        if index < boundary_size and item.page_no is not None and key in previous_keys:
            removed.append(item.to_dict())
        else:
            kept.append(item)
    return kept, removed


def items_to_tree(items: Sequence[TocItem], root_title: str = "__root__") -> TocNode:
    """把扁平目录项按 level 组装为树；异常层级自动夹逼。"""
    root = TocNode(title=root_title, level=0)
    stack: List[TocNode] = [root]
    for item in items:
        level = max(1, item.level)
        if len(stack) > 1:
            level = min(level, stack[-1].level + 1)
        while len(stack) > 1 and stack[-1].level >= level:
            stack.pop()
        node = TocNode(
            title=item.title,
            level=level,
            page_start=item.page_idx,
            page_end=item.page_idx,
            metadata={
                "toc_page_no": item.page_no,
                "toc_page_idx": item.page_idx,
                "toc_page_source": item.page_source,
                "source": item.source,
            },
        )
        stack[-1].add_child(node)
        stack.append(node)
    return root


class TocBuilder:
    def __init__(
        self,
        config: Config,
        gateway: ModelGateway,
        renderer: Optional[PageImageRenderer] = None,
    ):
        self.config = config
        self.gateway = gateway
        self.renderer = renderer

    def build(
        self,
        pages: List[PageData],
        toc_page_indices: Sequence[int],
    ) -> Tuple[List[TocItem], TocNode, Dict[str, Any]]:
        toc_pages = [pages[i] for i in sorted(set(toc_page_indices)) if 0 <= i < len(pages)]
        toc_text = "\n".join(page.full_text() for page in toc_pages)
        images: List[Any] = []
        image_paths: Dict[int, str] = {}
        can_render = bool(self.renderer and self.renderer.available)
        if can_render and (self.gateway.vlm_available or self.config.images_dir):
            if self.gateway.vlm_available:
                for page in toc_pages:
                    data = self.renderer.render(page.page_idx)  # type: ignore[union-attr]
                    if data:
                        images.append((page.page_idx, data))
            if self.config.images_dir:
                image_paths = self.renderer.save_pages(  # type: ignore[union-attr]
                    [page.page_idx for page in toc_pages], self.config.images_dir
                )

        fallback_items = parse_toc_text(toc_text)

        chunk_n = max(1, int(self.config.toc_chunk_pages))
        chunks = [
            toc_pages[start : start + chunk_n]
            for start in range(0, len(toc_pages), chunk_n)
        ] or [[]]
        all_items: List[TocItem] = []
        previous_chunk_items: List[TocItem] = []
        chunk_details=[]
        dedupe=[]
        for chunk_number, chunk in enumerate(chunks):
            text = "\n".join(p.full_text() for p in chunk)
            fallback = parse_toc_text(text)
            context = [
                {"title": item.title, "level": item.level, "page": item.page_no}
                for item in all_items[-5:]
            ]
            chunk_pages = [page.page_idx + 1 for page in chunk]
            text_raw = (
                self.gateway.extract_toc_text(text, context, pages=chunk_pages)
                if self.gateway.llm_available
                else None
            )
            chunk_images = [
                entry for entry in images
                if any(page.page_idx == entry[0] for page in chunk)
            ]
            image_raw = self.gateway.extract_toc_images(chunk_images) if chunk_images else None
            text_items = _normalize_items(text_raw, "llm")
            image_items = _normalize_items(image_raw, "vlm")
            merged_raw = None
            if text_items and image_items and self.gateway.llm_available:
                merged_raw = self.gateway.merge_toc(text_raw, image_raw, pages=chunk_pages)
            merged = _normalize_items(merged_raw, "merged")
            if merged:
                combined = merged
                fusion_source = "llm+vlm+merge"
            elif text_items and image_items:
                combined = _merge_fallback(text_items, image_items)
                fusion_source = "llm+vlm+heuristic_merge"
            elif text_items:
                combined = text_items
                fusion_source = "llm"
            elif image_items:
                combined = image_items
                fusion_source = "vlm"
            else:
                combined = fallback
                fusion_source = "fallback"
            if fusion_source == "llm+vlm+merge":
                _label_merged_page_sources(combined, text_items, image_items)
            _fill_pages_from_image(combined, image_items)
            _fill_pages(combined, fallback)
            filtered = combined
            if chunk_number:
                filtered, removed = _deduplicate_chunk_boundary(previous_chunk_items, combined, 5)
                for item in removed:
                    dedupe.append({
                        "item": item,
                        "previous_chunk": chunk_number - 1,
                        "current_chunk": chunk_number,
                    })
            chunk_details.append({
                "pages": [p.page_idx for p in chunk],
                "pdf_pages": [p.page_idx + 1 for p in chunk],
                "context": context,
                "text_items": [i.to_dict() for i in text_items],
                "vlm_items": [i.to_dict() for i in image_items],
                "merged_items": [i.to_dict() for i in filtered],
                "fallback_items": [i.to_dict() for i in fallback],
                "fusion_source": fusion_source,
                "page_sources": _page_source_stats(filtered),
            })
            previous_chunk_items = combined
            all_items.extend(filtered)
        items = all_items
        fallback_items = parse_toc_text(toc_text)
        text_items = [item for d in chunk_details for item in _normalize_items(d["text_items"], "llm")]
        image_items = [item for d in chunk_details for item in _normalize_items(d["vlm_items"], "vlm")]
        merged_items = []

        source = "chunked" if any(d["text_items"] or d["vlm_items"] for d in chunk_details) else "fallback"
        if source == "fallback":
            duplicate_counts = Counter(
                (normalize_title(entry["item"]["title"]), entry["item"].get("page_no"))
                for entry in dedupe
            )
            retained_counts = Counter()
            items = []
            for item in fallback_items:
                key = (normalize_title(item.title), item.page_no)
                if item.page_no is not None and retained_counts[key] >= 1 and duplicate_counts[key] > 0:
                    duplicate_counts[key] -= 1
                    continue
                retained_counts[key] += 1
                items.append(item)

        root = items_to_tree(items)
        meta = {
            "source": source,
            "item_count": len(items),
            "fallback_item_count": len(fallback_items),
            "llm_item_count": len(text_items),
            "vlm_item_count": len(image_items),
            "merged_item_count": len(merged_items),
            "toc_text_chars": len(toc_text),
            "images_rendered": len(images),
            "image_paths": image_paths,
            "degraded": list(self.gateway.degraded),
            "chunks": chunk_details, "deduplicated": dedupe,
        }
        _LOG.info(
            "toc extraction source=%s items=%d fallback=%d llm=%d vlm=%d merged=%d toc_pages=%s",
            source, len(items), len(fallback_items), len(text_items), len(image_items),
            len(merged_items), [page.page_idx + 1 for page in toc_pages],
        )
        return items, root, meta
