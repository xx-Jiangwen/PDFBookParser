"""SQLite storage for books, hierarchy nodes, chunks, FTS and vectors."""

from __future__ import annotations

import array
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_DB = "output/index/library.db"


def initialize_database(connection: sqlite3.Connection) -> None:
    """Create retrieval tables and FTS indexes if they do not exist."""
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS books (
            book_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            pdf_sha256 TEXT,
            source_json TEXT NOT NULL,
            page_count INTEGER,
            parser_version TEXT,
            embed_model TEXT,
            indexed_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS nodes (
            node_id TEXT PRIMARY KEY,
            book_id TEXT NOT NULL,
            parent_id TEXT,
            ord INTEGER NOT NULL,
            level INTEGER NOT NULL,
            title TEXT NOT NULL,
            title_prefix TEXT,
            path_json TEXT NOT NULL,
            page_start INTEGER,
            page_end INTEGER,
            printed_page INTEGER,
            source TEXT,
            is_inferred INTEGER NOT NULL DEFAULT 0,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            char_count INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE,
            FOREIGN KEY (parent_id) REFERENCES nodes(node_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            book_id TEXT NOT NULL,
            node_id TEXT NOT NULL,
            ord INTEGER NOT NULL,
            text TEXT NOT NULL,
            page_start INTEGER,
            page_end INTEGER,
            block_types_json TEXT NOT NULL,
            char_count INTEGER NOT NULL,
            FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE,
            FOREIGN KEY (node_id) REFERENCES nodes(node_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS vectors (
            chunk_id TEXT NOT NULL,
            model TEXT NOT NULL,
            dim INTEGER NOT NULL,
            vec BLOB NOT NULL,
            text_hash TEXT NOT NULL,
            PRIMARY KEY (chunk_id, model),
            FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            chunk_id UNINDEXED,
            book_id UNINDEXED,
            title_path,
            body,
            tokenize = 'unicode61'
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
            node_id UNINDEXED,
            book_id UNINDEXED,
            title_path,
            lead,
            tokenize = 'unicode61'
        );

        CREATE INDEX IF NOT EXISTS idx_nodes_book_parent_ord
            ON nodes(book_id, parent_id, ord);
        CREATE INDEX IF NOT EXISTS idx_nodes_book_level
            ON nodes(book_id, level);
        CREATE INDEX IF NOT EXISTS idx_chunks_book_node_ord
            ON chunks(book_id, node_id, ord);
        CREATE INDEX IF NOT EXISTS idx_vectors_model
            ON vectors(model);
        """
    )
    connection.execute("PRAGMA user_version = 1")
    connection.commit()


def connect_database(path: str = DEFAULT_DB, *, create: bool = True) -> sqlite3.Connection:
    """Open a retrieval database and optionally create its schema."""
    if not create and not Path(path).is_file():
        raise FileNotFoundError("检索索引不存在：%s" % path)
    if create:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    if create:
        initialize_database(connection)
    return connection


def book_exists(connection: sqlite3.Connection, book_id: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM books WHERE book_id = ?",
        (book_id,),
    ).fetchone()
    return row is not None


def delete_book(connection: sqlite3.Connection, book_id: str) -> None:
    """Delete all retrieval rows for a book, including FTS rows."""
    connection.execute("DELETE FROM chunks_fts WHERE book_id = ?", (book_id,))
    connection.execute("DELETE FROM nodes_fts WHERE book_id = ?", (book_id,))
    connection.execute("DELETE FROM chunks WHERE book_id = ?", (book_id,))
    connection.execute("DELETE FROM nodes WHERE book_id = ?", (book_id,))
    connection.execute("DELETE FROM books WHERE book_id = ?", (book_id,))


def insert_book(
    connection: sqlite3.Connection,
    *,
    book_id: str,
    title: str,
    pdf_sha256: str,
    source_json: str,
    page_count: Optional[int],
    parser_version: str,
    embed_model: str,
    indexed_at: str,
) -> None:
    connection.execute(
        """
        INSERT INTO books(
            book_id, title, pdf_sha256, source_json, page_count,
            parser_version, embed_model, indexed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            book_id,
            title,
            pdf_sha256,
            source_json,
            page_count,
            parser_version,
            embed_model,
            indexed_at,
        ),
    )


def insert_node(
    connection: sqlite3.Connection,
    *,
    node_id: str,
    book_id: str,
    parent_id: Optional[str],
    order: int,
    level: int,
    title: str,
    title_prefix: str,
    path: Sequence[str],
    page_start: Optional[int],
    page_end: Optional[int],
    printed_page: Optional[int],
    source: str,
    is_inferred: bool,
    chunk_count: int,
    char_count: int,
    fts_title_path: str,
    lead: str,
) -> None:
    connection.execute(
        """
        INSERT INTO nodes(
            node_id, book_id, parent_id, ord, level, title, title_prefix,
            path_json, page_start, page_end, printed_page, source,
            is_inferred, chunk_count, char_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            node_id,
            book_id,
            parent_id,
            order,
            level,
            title,
            title_prefix,
            json_dumps(list(path)),
            page_start,
            page_end,
            printed_page,
            source,
            1 if is_inferred else 0,
            chunk_count,
            char_count,
        ),
    )
    connection.execute(
        """
        INSERT INTO nodes_fts(node_id, book_id, title_path, lead)
        VALUES (?, ?, ?, ?)
        """,
        (node_id, book_id, fts_title_path, lead),
    )


def insert_chunk(
    connection: sqlite3.Connection,
    *,
    chunk_id: str,
    book_id: str,
    node_id: str,
    order: int,
    text: str,
    page_start: Optional[int],
    page_end: Optional[int],
    block_types: Sequence[str],
    char_count: int,
    fts_title_path: str,
    fts_body: str,
) -> None:
    connection.execute(
        """
        INSERT INTO chunks(
            chunk_id, book_id, node_id, ord, text, page_start, page_end,
            block_types_json, char_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            chunk_id,
            book_id,
            node_id,
            order,
            text,
            page_start,
            page_end,
            json_dumps(list(block_types)),
            char_count,
        ),
    )
    connection.execute(
        """
        INSERT INTO chunks_fts(chunk_id, book_id, title_path, body)
        VALUES (?, ?, ?, ?)
        """,
        (chunk_id, book_id, fts_title_path, fts_body),
    )


def json_dumps(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def vector_to_blob(vector: Sequence[float]) -> bytes:
    return array.array("f", (float(value) for value in vector)).tobytes()


def blob_to_vector(blob: bytes) -> List[float]:
    values = array.array("f")
    values.frombytes(blob)
    return list(values)


def store_vector(
    connection: sqlite3.Connection,
    *,
    chunk_id: str,
    model: str,
    vector: Sequence[float],
    text_hash: str,
) -> None:
    connection.execute(
        """
        INSERT OR REPLACE INTO vectors(chunk_id, model, dim, vec, text_hash)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            chunk_id,
            model,
            len(vector),
            vector_to_blob(vector),
            text_hash,
        ),
    )


def list_books(connection: sqlite3.Connection) -> List[Dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT b.*,
               (SELECT COUNT(*) FROM nodes n WHERE n.book_id = b.book_id) AS node_count,
               (SELECT COUNT(*) FROM chunks c WHERE c.book_id = b.book_id) AS chunk_count,
               (SELECT COUNT(*) FROM vectors v
                  JOIN chunks c ON c.chunk_id = v.chunk_id
                 WHERE c.book_id = b.book_id) AS vector_count
          FROM books b
         ORDER BY b.title, b.book_id
        """
    ).fetchall()
    return [dict(row) for row in rows]
