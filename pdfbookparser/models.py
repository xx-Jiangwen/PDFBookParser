"""流水线内部数据模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# 统一后的块类型
TYPE_TITLE = "title"
TYPE_PARAGRAPH = "paragraph"
TYPE_TABLE = "table"
TYPE_IMAGE = "image"
TYPE_LIST = "list"
TYPE_EQUATION = "equation"
TYPE_PAGE_HEADER = "page_header"
TYPE_PAGE_FOOTER = "page_footer"
TYPE_PAGE_FOOTNOTE = "page_footnote"
TYPE_PAGE_NUMBER = "page_number"
TYPE_OTHER = "other"

NOISE_TYPES = {
    TYPE_PAGE_HEADER,
    TYPE_PAGE_FOOTER,
    TYPE_PAGE_FOOTNOTE,
    TYPE_PAGE_NUMBER,
}

# 目录页 / 非目录页
PAGE_TOC = "toc"
PAGE_NON_TOC = "non_toc"


@dataclass
class Block:
    """归一化后的 MinerU 内容块。"""

    page_idx: int
    order: int
    type: str
    text: str
    level: Optional[int] = None
    bbox: Optional[List[float]] = None
    raw_type: Optional[str] = None
    title_inferred: bool = False
    title_rule: Optional[str] = None

    @property
    def is_title(self) -> bool:
        return self.type == TYPE_TITLE

    @property
    def is_noise(self) -> bool:
        return self.type in NOISE_TYPES

    def to_content_dict(self, include_bbox: bool = False) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "type": self.type,
            "text": self.text,
            "page_idx": self.page_idx,
        }
        if include_bbox and self.bbox:
            item["bbox"] = self.bbox
        if self.title_inferred:
            item["title_inferred"] = True
            if self.title_rule:
                item["title_rule"] = self.title_rule
        return item


@dataclass
class PageData:
    """一个页面对应的待处理数据集。"""

    page_idx: int
    blocks: List[Block] = field(default_factory=list)

    def title_blocks(self) -> List[Block]:
        return [b for b in self.blocks if b.is_title and b.text.strip()]

    def content_blocks(self, include_noise: bool = False) -> List[Block]:
        return [
            b
            for b in self.blocks
            if b.text.strip() and (include_noise or not b.is_noise)
        ]

    def full_text(self, max_chars: Optional[int] = None, include_noise: bool = False) -> str:
        parts = [b.text.strip() for b in self.content_blocks(include_noise) if b.text.strip()]
        text = "\n".join(parts)
        if max_chars and len(text) > max_chars:
            return text[:max_chars]
        return text

    def title_text(self) -> str:
        return " ".join(b.text.strip() for b in self.title_blocks())

    def is_empty(self) -> bool:
        return not any(b.text.strip() for b in self.blocks)


@dataclass
class PageTypeResult:
    """单页的 LLM/VLM 判定与融合结果。"""

    page_idx: int
    llm_type: Optional[str] = None
    llm_score: Optional[float] = None
    vlm_type: Optional[str] = None
    vlm_score: Optional[float] = None
    final_type: str = PAGE_NON_TOC
    reason: str = ""
    llm_reason: str = ""
    vlm_reason: str = ""
    degraded: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_idx": self.page_idx,
            "llm_type": self.llm_type,
            "llm_score": self.llm_score,
            "vlm_type": self.vlm_type,
            "vlm_score": self.vlm_score,
            "final_type": self.final_type,
            "reason": self.reason,
            "llm_reason": self.llm_reason,
            "vlm_reason": self.vlm_reason,
            "degraded": list(self.degraded),
        }


@dataclass
class TocItem:
    """从目录页抽取出的扁平目录项。"""

    title: str
    level: int
    page_no: Optional[int] = None
    page_idx: Optional[int] = None
    source: str = "fallback"
    page_source: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "level": self.level,
            "page_no": self.page_no,
            "page_idx": self.page_idx,
            "source": self.source,
            "page_source": self.page_source,
        }


@dataclass
class HeadingMatch:
    """目录标题与正文标题的一对一匹配。"""

    toc_index: int
    content_index: int
    score: float
    kind: str  # strong / weak
    semantic: float = 0.0
    text: float = 0.0

    def to_dict(self, toc_title: str = "", content_title: str = "") -> Dict[str, Any]:
        return {
            "toc_index": self.toc_index,
            "toc_title": toc_title,
            "content_index": self.content_index,
            "content_title": content_title,
            "score": round(self.score, 4),
            "semantic": round(self.semantic, 4),
            "text": round(self.text, 4),
            "kind": self.kind,
        }


@dataclass
class ContentSection:
    """正文中的一个标题及其下属内容。"""

    title: str
    level: Optional[int]
    title_page_idx: int
    title_block: Block
    blocks: List[Block] = field(default_factory=list)
    title_source: str = "title"
    title_rule: Optional[str] = None

    @property
    def page_start(self) -> int:
        return self.title_page_idx

    @property
    def page_end(self) -> int:
        pages = [self.title_page_idx] + [b.page_idx for b in self.blocks]
        return max(pages) if pages else self.title_page_idx

    @property
    def content_dicts(self) -> List[Dict[str, Any]]:
        return [b.to_content_dict() for b in self.blocks]


@dataclass
class TocNode:
    """目录树节点。"""

    title: str
    level: int
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    content: List[Block] = field(default_factory=list)
    children: List["TocNode"] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_child(self, child: "TocNode") -> None:
        self.children.append(child)

    def walk(self) -> List["TocNode"]:
        result = [self]
        for child in self.children:
            result.extend(child.walk())
        return result
