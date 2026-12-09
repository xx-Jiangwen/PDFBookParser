"""Build the SQLite lexical and vector index from parsed book JSON."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..config import Config
from ..llm import ModelGateway
from .backend import RetrievalBackend, create_backend
from .chunker import chunk_node_content
from .tokenizer import tokenized_text

_BOOK_ID_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def derive_book_id(title: str, source_json: str) -> str:
    """Derive a stable, readable book ID when the caller does not provide one."""
    base = _BOOK_ID_RE.sub("-", (title or "").strip()).strip("-._").lower()
    if base:
        return base[:80]
    digest = hashlib.sha256(source_json.encode("utf-8")).hexdigest()[:12]
    return "book-" + digest


def _sha256_file(path: Optional[str]) -> str:
    if not path or not os.path.isfile(path):
        return ""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _page_index_to_number(value: Any) -> Optional[int]:
    try:
        return int(value) + 1 if value is not None else None
    except (TypeError, ValueError):
        return None


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _walk_nodes(document: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    sequence = 0
    placeholder = "__book__"

    def walk_with_ids(
        node: Dict[str, Any],
        parent_id: Optional[str],
        parent_path: Sequence[str],
        parent_depth: int,
        sibling_order: int,
    ) -> None:
        nonlocal sequence
        sequence += 1
        metadata = node.get("metadata") or {}
        title = str(node.get("title") or "")
        path = list(parent_path) + ([title] if title else [])
        depth = parent_depth + 1
        node_id = "%s:%d" % (placeholder, sequence)
        rows.append(
            {
                "sequence": sequence,
                "node_id": node_id,
                "parent_id": parent_id,
                "sibling_order": sibling_order,
                "depth": depth,
                "level": int(node.get("level") or depth),
                "title": title,
                "title_prefix": metadata.get("title_prefix"),
                "path": path,
                "node": node,
            }
        )
        for index, child in enumerate(node.get("children", [])):
            walk_with_ids(child, node_id, path, depth, index)

    for index, child in enumerate(document.get("children", [])):
        walk_with_ids(child, None, [], 0, index)
    return rows


def index_document(
    document: Dict[str, Any],
    *,
    source_json: str,
    db_path: str,
    book_id: Optional[str] = None,
    title: Optional[str] = None,
    replace: bool = False,
    no_embed: bool = False,
    embed_batch_size: Optional[int] = None,
    config: Optional[Config] = None,
    gateway: Optional[Any] = None,
    backend: Optional[RetrievalBackend] = None,
    chunk_chars: int = 500,
) -> Dict[str, Any]:
    """Index one parsed document and return a summary."""
    started = time.monotonic()
    config = config or Config()
    book_title = title or str(document.get("title") or "未命名书籍")
    book_id = book_id or derive_book_id(book_title, source_json)
    owned_backend = backend is None
    backend = backend or create_backend("sqlite", db_path, create=True)
    warnings: List[str] = []
    embed_model = config.embedding_model if not no_embed else ""
    try:
        if backend.get_book(book_id) is not None and not replace:
            raise ValueError("book_id 已存在：%s；如需重建请显式使用 --replace" % book_id)
        existing_vectors = (
            backend.get_existing_vectors(book_id, embed_model)
            if replace
            else {}
        )
        if replace:
            backend.delete_book(book_id)

        metadata = document.get("metadata") or {}
        source = metadata.get("source") or {}
        pdf_sha256 = _sha256_file(source.get("pdf"))
        indexed_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        node_rows = _walk_nodes(document)
        id_map = {
            row["node_id"]: row["node_id"].replace("__book__", book_id, 1)
            for row in node_rows
        }
        all_chunks: List[Dict[str, Any]] = []
        node_summaries: List[Dict[str, Any]] = []

        for row in node_rows:
            node = row["node"]
            node_id = id_map[row["node_id"]]
            parent_id = id_map.get(row["parent_id"]) if row["parent_id"] else None
            chunks = chunk_node_content(
                node.get("content", []),
                chunk_chars=chunk_chars,
            )
            node_chars = sum(chunk.char_count for chunk in chunks)
            node_summaries.append(
                {
                    **row,
                    "node_id": node_id,
                    "parent_id": parent_id,
                    "chunks": chunks,
                    "char_count": node_chars,
                }
            )
            for chunk_order, chunk in enumerate(chunks):
                chunk_id = "%s:%d" % (node_id, chunk_order)
                all_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "book_id": book_id,
                        "node_id": node_id,
                        "order": chunk_order,
                        "chunk": chunk,
                        "title_path": " > ".join(row["path"]),
                    }
                )

        vectors_by_text: Dict[str, List[float]] = {}
        pending: List[Tuple[str, str]] = []
        reused_vectors = 0
        stored_vectors = 0
        for chunk_row in all_chunks:
            text = chunk_row["title_path"] + "\n" + chunk_row["chunk"].text
            digest = _text_hash(text)
            existing = existing_vectors.get((chunk_row["chunk_id"], digest))
            if existing is not None:
                vectors_by_text[text] = list(existing["vector"])
                reused_vectors += 1
            else:
                pending.append((chunk_row["chunk_id"], text))

        if not no_embed and embed_model and pending:
            gateway = gateway or ModelGateway(config)
            if embed_batch_size:
                config.embedding_batch_size = max(1, int(embed_batch_size))
            if gateway.embedding_available:
                vectors = gateway.embed([text for _, text in pending])
                if vectors is None:
                    warnings.append("Embedding 调用失败，仅写入词法索引")
                else:
                    for (_, text), vector in zip(pending, vectors):
                        vectors_by_text[text] = vector
            else:
                warnings.append("Embedding 模型不可用，仅写入词法索引")
        elif not no_embed and not embed_model:
            warnings.append("未配置 Embedding 模型，仅写入词法索引")

        # A model that produced no vectors is not recorded as the book's vector model.
        stored_model = embed_model if vectors_by_text else ""
        backend.upsert_book(
            {
                "book_id": book_id,
                "title": book_title,
                "pdf_sha256": pdf_sha256,
                "source_json": os.path.abspath(source_json),
                "page_count": int(document.get("page_count") or 0),
                "parser_version": str(metadata.get("parser_version") or ""),
                "embed_model": stored_model,
                "indexed_at": indexed_at,
            }
        )

        node_records: List[Dict[str, Any]] = []
        for row in node_summaries:
            node = row["node"]
            node_meta = node.get("metadata") or {}
            lead = " ".join(chunk.text for chunk in row["chunks"])[:200]
            node_records.append(
                {
                    "node_id": row["node_id"],
                    "book_id": book_id,
                    "parent_id": row["parent_id"],
                    "seq": row["sequence"],
                    "ord": row["sibling_order"],
                    "level": row["level"],
                    "title": row["title"],
                    "title_prefix": str(row["title_prefix"] or ""),
                    "title_path": " > ".join(row["path"]),
                    "path": row["path"],
                    "page_start": _page_index_to_number(node.get("page_start")),
                    "page_end": _page_index_to_number(node.get("page_end")),
                    "printed_page": (
                        int(node_meta["toc_page_no"])
                        if node_meta.get("toc_page_no") is not None
                        else None
                    ),
                    "source": str(node_meta.get("source") or ""),
                    "is_inferred": bool(
                        node_meta.get("inferred")
                        or node_meta.get("source") == "inferred"
                    ),
                    "chunk_count": len(row["chunks"]),
                    "char_count": row["char_count"],
                    "fts_title_path": tokenized_text(" > ".join(row["path"])),
                    "lead": lead,
                    "fts_lead": tokenized_text(lead),
                }
            )

        chunk_records: List[Dict[str, Any]] = []
        vector_records: List[Dict[str, Any]] = []
        for chunk_row in all_chunks:
            chunk = chunk_row["chunk"]
            chunk_records.append(
                {
                    "chunk_id": chunk_row["chunk_id"],
                    "book_id": book_id,
                    "node_id": chunk_row["node_id"],
                    "ord": chunk_row["order"],
                    "text": chunk.text,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "block_types": chunk.block_types,
                    "char_count": chunk.char_count,
                    "title_path": chunk_row["title_path"],
                    "fts_title_path": tokenized_text(chunk_row["title_path"]),
                    "fts_body": tokenized_text(chunk.text),
                }
            )
            text = chunk_row["title_path"] + "\n" + chunk.text
            vector = vectors_by_text.get(text)
            if vector is not None:
                vector_records.append(
                    {
                        "chunk_id": chunk_row["chunk_id"],
                        "model": stored_model,
                        "vector": vector,
                        "text_hash": _text_hash(text),
                    }
                )
                stored_vectors += 1

        backend.replace_nodes_and_chunks(book_id, node_records, chunk_records)
        backend.upsert_vectors(vector_records)
        embed_calls = (
            int(gateway.calls.get("embedding", 0))
            if gateway is not None and pending
            else 0
        )
        embedding_tokens = 0
        if gateway is not None:
            for record in gateway.call_records:
                if record.get("channel") != "embedding":
                    continue
                embedding_tokens += int(
                    (record.get("usage") or {}).get("total_tokens") or 0
                )
        return {
            "book_id": book_id,
            "title": book_title,
            "backend": backend.__class__.__name__,
            "db": os.path.abspath(db_path),
            "nodes": len(node_summaries),
            "chunks": len(all_chunks),
            "vectors": stored_vectors,
            "reused_vectors": reused_vectors,
            "embedding_calls": embed_calls,
            "embedding_tokens": embedding_tokens,
            "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
            "warnings": warnings,
        }
    except Exception:
        raise
    finally:
        if owned_backend and hasattr(backend, "close"):
            backend.close()


def index_file(
    result_path: str,
    *,
    db_path: str,
    book_id: Optional[str] = None,
    title: Optional[str] = None,
    replace: bool = False,
    no_embed: bool = False,
    embed_batch_size: Optional[int] = None,
    config: Optional[Config] = None,
    backend: Optional[RetrievalBackend] = None,
) -> Dict[str, Any]:
    """Load a result JSON and index it."""
    with open(result_path, "r", encoding="utf-8") as stream:
        document = json.load(stream)
    return index_document(
        document,
        source_json=result_path,
        db_path=db_path,
        book_id=book_id,
        title=title,
        replace=replace,
        no_embed=no_embed,
        embed_batch_size=embed_batch_size,
        config=config,
        backend=backend,
    )
