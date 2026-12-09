"""Chunk parsed node content without crossing node boundaries."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_SENTENCE_RE = re.compile(r".+?(?:[。！？；.!?]+|$)", re.DOTALL)
_MERGED_TYPES = {"paragraph", "list"}
_DEFAULT_CHUNK_CHARS = 500
_MAX_CHUNK_CHARS = 900


@dataclass
class Chunk:
    """A page-aware text chunk within one directory node."""

    text: str
    page_start: Optional[int]
    page_end: Optional[int]
    block_types: List[str] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return len(self.text)


def _block_page(block: Dict[str, Any]) -> Optional[int]:
    try:
        page_idx = block.get("page_idx")
        return int(page_idx) + 1 if page_idx is not None else None
    except (TypeError, ValueError):
        return None


def _with_heading(heading: Optional[str], text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    return "【%s】%s" % (heading, text) if heading else text


def _split_sentences(text: str, limit: int) -> List[str]:
    if limit <= 0 or len(text) <= limit:
        return [text]
    parts = [part.strip() for part in _SENTENCE_RE.findall(text) if part.strip()]
    if not parts:
        return [text[index : index + limit] for index in range(0, len(text), limit)]
    chunks: List[str] = []
    current = ""
    for part in parts:
        if not current:
            current = part
        elif len(current) + len(part) <= limit:
            current += part
        else:
            chunks.append(current)
            current = part
        while len(current) > limit:
            chunks.append(current[:limit])
            current = current[limit:]
    if current:
        chunks.append(current)
    return chunks


def chunk_node_content(
    content: Sequence[Dict[str, Any]],
    *,
    chunk_chars: int = _DEFAULT_CHUNK_CHARS,
) -> List[Chunk]:
    """Split one node's content into ordered chunks."""
    target = max(80, min(_MAX_CHUNK_CHARS, int(chunk_chars)))
    chunks: List[Chunk] = []
    heading: Optional[str] = None
    buffer_text = ""
    buffer_pages: List[int] = []
    buffer_types: List[str] = []

    def flush() -> None:
        nonlocal buffer_text, buffer_pages, buffer_types
        text = buffer_text.strip()
        if not text:
            buffer_text = ""
            buffer_pages = []
            buffer_types = []
            return
        chunks.append(
            Chunk(
                text=text,
                page_start=min(buffer_pages) if buffer_pages else None,
                page_end=max(buffer_pages) if buffer_pages else None,
                block_types=list(dict.fromkeys(buffer_types)),
            )
        )
        buffer_text = ""
        buffer_pages = []
        buffer_types = []

    def append_text(text: str, page: Optional[int], block_type: str) -> None:
        nonlocal buffer_text
        if not (text or "").strip():
            return
        prefix = "【%s】" % heading if heading else ""
        available = max(1, target - len(prefix))
        pieces = _split_sentences(text.strip(), available)
        for raw_piece in pieces:
            piece = prefix + raw_piece
            if buffer_text and len(buffer_text) + 1 + len(piece) > target:
                flush()
            if buffer_text:
                buffer_text += "\n" + piece
            else:
                buffer_text = piece
            if page is not None:
                buffer_pages.append(page)
            buffer_types.append(block_type)

    for block in content:
        block_type = str(block.get("type") or "other")
        text = str(block.get("text") or "").strip()
        page = _block_page(block)
        if block_type == "title":
            if text:
                flush()
                heading = text
            continue
        if block_type in _MERGED_TYPES:
            append_text(text, page, block_type)
            continue
        if block_type == "table":
            if not text:
                continue
            flush()
            table_text = _with_heading(heading, text)
            chunks.append(
                Chunk(
                    text=table_text,
                    page_start=page,
                    page_end=page,
                    block_types=["table"],
                )
            )
            continue
        if block_type == "image":
            if text:
                append_text(text, page, block_type)
            continue
        if text:
            append_text(text, page, block_type)

    flush()
    return chunks


def chunk_stats(chunks: Sequence[Chunk]) -> Tuple[int, int]:
    """Return chunk count and total character count."""
    return len(chunks), sum(chunk.char_count for chunk in chunks)
