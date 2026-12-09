"""Copy an existing SQLite retrieval index into Elasticsearch."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

from .backend import SqliteBackend


def migrate_sqlite_to_es(
    sqlite_db: str,
    es_backend: Any,
    *,
    book_ids: Optional[Sequence[str]] = None,
    replace: bool = False,
) -> Dict[str, Any]:
    """Copy books, nodes, chunks and existing vectors without embedding."""
    started = time.monotonic()
    source = SqliteBackend(sqlite_db, create=False)
    try:
        selected = list(book_ids or [])
        if not selected:
            selected = [
                book["book_id"]
                for book in source.list_books()
            ]
        error = es_backend.availability_error()
        if error:
            raise RuntimeError(error)
        existing_ids = {
            book["book_id"]
            for book in es_backend.list_books()
        }
        if replace and existing_ids:
            if set(selected) != existing_ids:
                raise ValueError(
                    "--replace 重建共享索引时必须迁移现有全部书籍：%s"
                    % ", ".join(sorted(existing_ids))
                )
            es_backend.rebuild_schema()
        copied = []
        for book_id in selected:
            exported = source.export_book(book_id)
            if es_backend.get_book(book_id) is not None:
                if not replace:
                    raise ValueError(
                        "ES 中已存在 book_id=%s；如需覆盖请使用 --replace"
                        % book_id
                    )
                es_backend.delete_book(book_id)
            es_backend.upsert_book(exported["book"])
            es_backend.replace_nodes_and_chunks(
                book_id,
                exported["nodes"],
                exported["chunks"],
            )
            es_backend.upsert_vectors(exported["vectors"])
            copied.append(
                {
                    "book_id": book_id,
                    "nodes": len(exported["nodes"]),
                    "chunks": len(exported["chunks"]),
                    "vectors": len(exported["vectors"]),
                }
            )
        return {
            "from": "sqlite",
            "to": "es",
            "books": copied,
            "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
        }
    finally:
        source.close()
