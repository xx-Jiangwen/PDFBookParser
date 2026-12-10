"""Storage backend contract and SQLite/Elasticsearch implementations."""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union

from ..config import Config
from .store import (
    blob_to_vector,
    connect_database,
    json_dumps,
    vector_to_blob,
)
from .store import (
    delete_book as sqlite_delete_book,
)
from .store import (
    list_books as sqlite_list_books,
)
from .tokenizer import fts_query_tokens


@dataclass(frozen=True)
class RecallHit:
    """A backend recall result with a high-is-better raw score."""

    item_id: str
    score: float


@dataclass
class BackendSelection:
    """Selected backend plus any automatic degradation warning."""

    backend: "RetrievalBackend"
    kind: str
    warning: Optional[str] = None


@dataclass(frozen=True)
class QueryInput:
    """Original query text plus SQLite-style pre-tokenization."""

    text: str
    tokens: Tuple[str, ...]


class RetrievalBackend(Protocol):
    """Backend-neutral storage and recall contract."""

    def upsert_book(self, book: Mapping[str, Any]) -> None: ...

    def get_book(self, book_id: str) -> Optional[Dict[str, Any]]: ...

    def replace_nodes_and_chunks(
        self,
        book_id: str,
        nodes: Sequence[Mapping[str, Any]],
        chunks: Sequence[Mapping[str, Any]],
    ) -> None: ...

    def upsert_vectors(self, vectors: Sequence[Mapping[str, Any]]) -> None: ...

    def delete_book(self, book_id: str) -> None: ...

    def get_existing_vectors(
        self,
        book_id: str,
        model: str,
    ) -> Dict[Tuple[str, str], Dict[str, Any]]: ...

    def list_books(self) -> List[Dict[str, Any]]: ...

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]: ...

    def get_children(
        self,
        book_id: str,
        parent_id: Optional[str],
    ) -> List[Dict[str, Any]]: ...

    def get_toc(
        self,
        book_id: str,
        node_id: Optional[str] = None,
        max_depth: Optional[int] = None,
    ) -> Dict[str, Any]: ...

    def get_chunk_neighbors(
        self,
        chunk_id: str,
        n: int,
    ) -> Dict[str, List[Dict[str, Any]]]: ...

    def get_section_chunks(
        self,
        node_id: str,
        include_descendants: bool = False,
    ) -> List[Dict[str, Any]]: ...

    def bm25_chunks(
        self,
        query: Union[QueryInput, Sequence[str]],
        filters: Mapping[str, Any],
        size: int,
    ) -> List[RecallHit]: ...

    def vector_chunks(
        self,
        query_vec: Sequence[float],
        filters: Mapping[str, Any],
        size: int,
    ) -> List[RecallHit]: ...

    def bm25_nodes(
        self,
        query: Union[QueryInput, Sequence[str]],
        filters: Mapping[str, Any],
        size: int,
    ) -> List[RecallHit]: ...

    def get_chunks(self, chunk_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]: ...

    def get_nodes(self, node_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]: ...

    def get_all_nodes(
        self,
        book_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, Any]]: ...

    def has_vectors(
        self,
        model: str,
        book_ids: Optional[Sequence[str]] = None,
    ) -> bool: ...

    def get_books(self, book_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]: ...


def _node_dict(row: sqlite3.Row) -> Dict[str, Any]:
    import json

    return {
        "node_id": row["node_id"],
        "book_id": row["book_id"],
        "parent_id": row["parent_id"],
        "ord": row["ord"],
        "level": row["level"],
        "title": row["title"],
        "title_prefix": row["title_prefix"],
        "path": json.loads(row["path_json"] or "[]"),
        "page_start": row["page_start"],
        "page_end": row["page_end"],
        "printed_page": row["printed_page"],
        "source": row["source"],
        "is_inferred": bool(row["is_inferred"]),
        "chunk_count": row["chunk_count"],
        "char_count": row["char_count"],
        "rowid": row["rowid"] if "rowid" in row.keys() else None,
    }


def _chunk_dict(row: sqlite3.Row) -> Dict[str, Any]:
    import json

    return {
        "chunk_id": row["chunk_id"],
        "book_id": row["book_id"],
        "node_id": row["node_id"],
        "ord": row["ord"],
        "text": row["text"],
        "page_start": row["page_start"],
        "page_end": row["page_end"],
        "block_types": json.loads(row["block_types_json"] or "[]"),
        "char_count": row["char_count"],
    }


class SqliteBackend:
    """Default zero-dependency SQLite backend."""

    def __init__(self, db_path: str, *, create: bool = True):
        self.db_path = db_path
        self.connection = connect_database(db_path, create=create)

    def close(self) -> None:
        self.connection.close()

    def commit(self) -> None:
        self.connection.commit()

    def upsert_book(self, book: Mapping[str, Any]) -> None:
        self.connection.execute(
            """
            INSERT INTO books(
                book_id, title, pdf_sha256, source_json, page_count,
                parser_version, embed_model, indexed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(book_id) DO UPDATE SET
                title=excluded.title,
                pdf_sha256=excluded.pdf_sha256,
                source_json=excluded.source_json,
                page_count=excluded.page_count,
                parser_version=excluded.parser_version,
                embed_model=excluded.embed_model,
                indexed_at=excluded.indexed_at
            """,
            (
                book["book_id"],
                book["title"],
                book.get("pdf_sha256", ""),
                book["source_json"],
                book.get("page_count"),
                book.get("parser_version", ""),
                book.get("embed_model", ""),
                book["indexed_at"],
            ),
        )
        self.connection.commit()

    def get_book(self, book_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            "SELECT * FROM books WHERE book_id = ?",
            (book_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def replace_nodes_and_chunks(
        self,
        book_id: str,
        nodes: Sequence[Mapping[str, Any]],
        chunks: Sequence[Mapping[str, Any]],
    ) -> None:
        self.connection.execute("DELETE FROM chunks_fts WHERE book_id = ?", (book_id,))
        self.connection.execute("DELETE FROM nodes_fts WHERE book_id = ?", (book_id,))
        self.connection.execute("DELETE FROM chunks WHERE book_id = ?", (book_id,))
        self.connection.execute("DELETE FROM nodes WHERE book_id = ?", (book_id,))
        for node in nodes:
            self.connection.execute(
                """
                INSERT INTO nodes(
                    node_id, book_id, parent_id, ord, level, title,
                    title_prefix, path_json, page_start, page_end,
                    printed_page, source, is_inferred, chunk_count, char_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node["node_id"],
                    book_id,
                    node.get("parent_id"),
                    node["ord"],
                    node["level"],
                    node["title"],
                    node.get("title_prefix", ""),
                    json_dumps(node.get("path", [])),
                    node.get("page_start"),
                    node.get("page_end"),
                    node.get("printed_page"),
                    node.get("source", ""),
                    1 if node.get("is_inferred") else 0,
                    node.get("chunk_count", 0),
                    node.get("char_count", 0),
                ),
            )
            self.connection.execute(
                """
                INSERT INTO nodes_fts(node_id, book_id, title_path, lead)
                VALUES (?, ?, ?, ?)
                """,
                (
                    node["node_id"],
                    book_id,
                    node.get("fts_title_path", ""),
                    node.get("fts_lead", node.get("lead", "")),
                ),
            )
        for chunk in chunks:
            self.connection.execute(
                """
                INSERT INTO chunks(
                    chunk_id, book_id, node_id, ord, text, page_start,
                    page_end, block_types_json, char_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk["chunk_id"],
                    book_id,
                    chunk["node_id"],
                    chunk["ord"],
                    chunk["text"],
                    chunk.get("page_start"),
                    chunk.get("page_end"),
                    json_dumps(chunk.get("block_types", [])),
                    chunk.get("char_count", len(chunk["text"])),
                ),
            )
            self.connection.execute(
                """
                INSERT INTO chunks_fts(chunk_id, book_id, title_path, body)
                VALUES (?, ?, ?, ?)
                """,
                (
                    chunk["chunk_id"],
                    book_id,
                    chunk.get("fts_title_path", ""),
                    chunk.get("fts_body", ""),
                ),
            )
        self.connection.commit()

    def upsert_vectors(self, vectors: Sequence[Mapping[str, Any]]) -> None:
        for vector in vectors:
            values = [float(value) for value in vector["vector"]]
            self.connection.execute(
                """
                INSERT OR REPLACE INTO vectors(
                    chunk_id, model, dim, vec, text_hash
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    vector["chunk_id"],
                    vector["model"],
                    len(values),
                    vector_to_blob(values),
                    vector["text_hash"],
                ),
            )
        self.connection.commit()

    def delete_book(self, book_id: str) -> None:
        sqlite_delete_book(self.connection, book_id)
        self.connection.commit()

    def get_existing_vectors(
        self,
        book_id: str,
        model: str,
    ) -> Dict[Tuple[str, str], Dict[str, Any]]:
        if not model:
            return {}
        rows = self.connection.execute(
            """
            SELECT v.chunk_id, v.dim, v.vec, v.text_hash
              FROM vectors v
              JOIN chunks c ON c.chunk_id = v.chunk_id
             WHERE c.book_id = ? AND v.model = ?
            """,
            (book_id, model),
        ).fetchall()
        return {
            (row["chunk_id"], row["text_hash"]): {
                "dim": row["dim"],
                "vector": blob_to_vector(bytes(row["vec"])),
                "text_hash": row["text_hash"],
            }
            for row in rows
        }

    def list_books(self) -> List[Dict[str, Any]]:
        return sqlite_list_books(self.connection)

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            "SELECT rowid, * FROM nodes WHERE node_id = ?",
            (node_id,),
        ).fetchone()
        return _node_dict(row) if row is not None else None

    def get_children(
        self,
        book_id: str,
        parent_id: Optional[str],
    ) -> List[Dict[str, Any]]:
        if parent_id is None:
            rows = self.connection.execute(
                """
                SELECT rowid, * FROM nodes
                 WHERE book_id = ? AND parent_id IS NULL
                 ORDER BY ord
                """,
                (book_id,),
            ).fetchall()
        else:
            rows = self.connection.execute(
                """
                SELECT rowid, * FROM nodes
                 WHERE book_id = ? AND parent_id = ?
                 ORDER BY ord
                """,
                (book_id, parent_id),
            ).fetchall()
        return [_node_dict(row) for row in rows]

    def get_toc(
        self,
        book_id: str,
        node_id: Optional[str] = None,
        max_depth: Optional[int] = None,
    ) -> Dict[str, Any]:
        book = self.get_book(book_id)
        if book is None:
            raise ValueError("未找到书籍：%s" % book_id)
        if node_id is not None:
            root = self.get_node(node_id)
            if root is None or root["book_id"] != book_id:
                raise ValueError("未找到节点：%s" % node_id)
        else:
            root = None

        def build(parent: Optional[str], depth: int) -> List[Dict[str, Any]]:
            if max_depth is not None and depth > max_depth:
                return []
            result = []
            for node in self.get_children(book_id, parent):
                item = {
                    "node_id": node["node_id"],
                    "title": node["title"],
                    "level": node["level"],
                    "page_start": node["page_start"],
                    "page_end": node["page_end"],
                    "printed_page": node["printed_page"],
                    "chunk_count": node["chunk_count"],
                }
                item["children"] = build(node["node_id"], depth + 1)
                result.append(item)
            return result

        if root is None:
            return {
                "book": {"book_id": book_id, "title": book["title"]},
                "nodes": build(None, 0),
            }
        item = {
            "node_id": root["node_id"],
            "title": root["title"],
            "level": root["level"],
            "page_start": root["page_start"],
            "page_end": root["page_end"],
            "printed_page": root["printed_page"],
            "chunk_count": root["chunk_count"],
            "children": build(root["node_id"], 1),
        }
        return {
            "book": {"book_id": book_id, "title": book["title"]},
            "node": item,
        }

    def get_chunk_neighbors(
        self,
        chunk_id: str,
        n: int,
    ) -> Dict[str, List[Dict[str, Any]]]:
        chunk = self.connection.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        if chunk is None:
            return {"before": [], "after": []}
        before = self.connection.execute(
            """
            SELECT * FROM chunks
             WHERE node_id = ? AND ord < ?
             ORDER BY ord DESC LIMIT ?
            """,
            (chunk["node_id"], chunk["ord"], max(0, n)),
        ).fetchall()
        after = self.connection.execute(
            """
            SELECT * FROM chunks
             WHERE node_id = ? AND ord > ?
             ORDER BY ord ASC LIMIT ?
            """,
            (chunk["node_id"], chunk["ord"], max(0, n)),
        ).fetchall()
        return {
            "before": [_chunk_dict(row) for row in reversed(before)],
            "after": [_chunk_dict(row) for row in after],
        }

    def get_section_chunks(
        self,
        node_id: str,
        include_descendants: bool = False,
    ) -> List[Dict[str, Any]]:
        if include_descendants:
            rows = self.connection.execute(
                """
                WITH RECURSIVE subtree(node_id) AS (
                    SELECT ?
                    UNION ALL
                    SELECT n.node_id FROM nodes n
                    JOIN subtree s ON n.parent_id = s.node_id
                )
                SELECT c.*
                  FROM chunks c
                  JOIN nodes n ON n.node_id = c.node_id
                 WHERE c.node_id IN (SELECT node_id FROM subtree)
                 ORDER BY n.rowid, c.ord
                """,
                (node_id,),
            ).fetchall()
        else:
            rows = self.connection.execute(
                "SELECT * FROM chunks WHERE node_id = ? ORDER BY ord",
                (node_id,),
            ).fetchall()
        return [_chunk_dict(row) for row in rows]

    def _filters(
        self,
        filters: Mapping[str, Any],
    ) -> Tuple[str, str, List[Any], List[Any]]:
        scope = filters.get("scope_node_id")
        cte = ""
        cte_params: List[Any] = []
        if scope:
            cte = """
                WITH RECURSIVE scope_nodes(node_id) AS (
                    SELECT ?
                    UNION ALL
                    SELECT n.node_id FROM nodes n
                    JOIN scope_nodes s ON n.parent_id = s.node_id
                )
            """
            cte_params.append(scope)
        clauses: List[str] = []
        params: List[Any] = []
        book_ids = filters.get("book_ids")
        if book_ids:
            placeholders = ",".join("?" for _ in book_ids)
            clauses.append("n.book_id IN (%s)" % placeholders)
            params.extend(book_ids)
        if scope:
            clauses.append("n.node_id IN (SELECT node_id FROM scope_nodes)")
        if filters.get("min_level") is not None:
            clauses.append("n.level >= ?")
            params.append(filters["min_level"])
        if filters.get("max_level") is not None:
            clauses.append("n.level <= ?")
            params.append(filters["max_level"])
        return (
            cte,
            (" AND " + " AND ".join(clauses)) if clauses else "",
            cte_params,
            params,
        )

    def bm25_chunks(
        self,
        query: Union[QueryInput, Sequence[str]],
        filters: Mapping[str, Any],
        size: int,
    ) -> List[RecallHit]:
        query_tokens = query.tokens if isinstance(query, QueryInput) else query
        expression = fts_query_tokens(query_tokens)
        if not expression or size <= 0:
            return []
        cte, where, cte_params, filter_params = self._filters(filters)
        rows = self.connection.execute(
            cte
            + """
            SELECT c.chunk_id,
                   bm25(chunks_fts, 0, 0, %.6f, %.6f) AS raw_score
              FROM chunks_fts
              JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
              JOIN nodes n ON n.node_id = c.node_id
             WHERE chunks_fts MATCH ?
            """ % (
                float(filters.get("title_weight", 2.0)),
                float(filters.get("body_weight", 1.0)),
            )
            + where
            + " ORDER BY raw_score ASC, c.chunk_id ASC LIMIT ?",
            cte_params + [expression] + filter_params + [size],
        ).fetchall()
        return [RecallHit(row["chunk_id"], -float(row["raw_score"])) for row in rows]

    def vector_chunks(
        self,
        query_vec: Sequence[float],
        filters: Mapping[str, Any],
        size: int,
    ) -> List[RecallHit]:
        model = str(filters.get("model") or "")
        if not model or size <= 0:
            return []
        cte, where, cte_params, filter_params = self._filters(filters)
        rows = self.connection.execute(
            cte
            + """
            SELECT c.chunk_id, v.vec
              FROM vectors v
              JOIN chunks c ON c.chunk_id = v.chunk_id
              JOIN nodes n ON n.node_id = c.node_id
             WHERE v.model = ?
            """
            + where,
            cte_params + [model] + filter_params,
        ).fetchall()
        query_norm = math.sqrt(sum(float(value) ** 2 for value in query_vec))
        if query_norm == 0:
            return []
        scored = []
        for row in rows:
            vector = blob_to_vector(bytes(row["vec"]))
            if len(vector) != len(query_vec):
                continue
            norm = math.sqrt(sum(value * value for value in vector))
            if norm == 0:
                continue
            score = sum(a * b for a, b in zip(query_vec, vector)) / (query_norm * norm)
            scored.append(RecallHit(row["chunk_id"], score))
        scored.sort(key=lambda item: (-item.score, item.item_id))
        return scored[:size]

    def bm25_nodes(
        self,
        query: Union[QueryInput, Sequence[str]],
        filters: Mapping[str, Any],
        size: int,
    ) -> List[RecallHit]:
        query_tokens = query.tokens if isinstance(query, QueryInput) else query
        expression = fts_query_tokens(query_tokens)
        if not expression or size <= 0:
            return []
        cte, where, cte_params, filter_params = self._filters(filters)
        rows = self.connection.execute(
            cte
            + """
            SELECT n.node_id,
                   bm25(nodes_fts, 0, 0, %.6f, %.6f) AS raw_score
              FROM nodes_fts
              JOIN nodes n ON n.node_id = nodes_fts.node_id
             WHERE nodes_fts MATCH ?
            """ % (
                float(filters.get("title_weight", 2.0)),
                float(filters.get("lead_weight", 1.0)),
            )
            + where
            + " ORDER BY raw_score ASC, n.node_id ASC LIMIT ?",
            cte_params + [expression] + filter_params + [size],
        ).fetchall()
        return [RecallHit(row["node_id"], -float(row["raw_score"])) for row in rows]

    def get_chunks(self, chunk_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = self.connection.execute(
            "SELECT * FROM chunks WHERE chunk_id IN (%s)" % placeholders,
            list(chunk_ids),
        ).fetchall()
        return {row["chunk_id"]: _chunk_dict(row) for row in rows}

    def get_nodes(self, node_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        if not node_ids:
            return {}
        placeholders = ",".join("?" for _ in node_ids)
        rows = self.connection.execute(
            "SELECT rowid, * FROM nodes WHERE node_id IN (%s)" % placeholders,
            list(node_ids),
        ).fetchall()
        return {row["node_id"]: _node_dict(row) for row in rows}

    def get_all_nodes(
        self,
        book_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        sql = "SELECT rowid, * FROM nodes"
        params: List[Any] = []
        if book_ids:
            placeholders = ",".join("?" for _ in book_ids)
            sql += " WHERE book_id IN (%s)" % placeholders
            params.extend(book_ids)
        sql += " ORDER BY rowid"
        rows = self.connection.execute(sql, params).fetchall()
        return {row["node_id"]: _node_dict(row) for row in rows}

    def has_vectors(
        self,
        model: str,
        book_ids: Optional[Sequence[str]] = None,
    ) -> bool:
        sql = """
            SELECT 1 FROM vectors v
            JOIN chunks c ON c.chunk_id = v.chunk_id
            WHERE v.model = ?
        """
        params: List[Any] = [model]
        if book_ids:
            placeholders = ",".join("?" for _ in book_ids)
            sql += " AND c.book_id IN (%s)" % placeholders
            params.extend(book_ids)
        return self.connection.execute(sql + " LIMIT 1", params).fetchone() is not None

    def get_books(self, book_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        if not book_ids:
            return {}
        placeholders = ",".join("?" for _ in book_ids)
        rows = self.connection.execute(
            "SELECT * FROM books WHERE book_id IN (%s)" % placeholders,
            list(book_ids),
        ).fetchall()
        return {row["book_id"]: dict(row) for row in rows}

    def export_book(self, book_id: str) -> Dict[str, Any]:
        """Export one SQLite book without changing or re-embedding it."""
        book_row = self.connection.execute(
            "SELECT * FROM books WHERE book_id = ?",
            (book_id,),
        ).fetchone()
        if book_row is None:
            raise ValueError("SQLite 中未找到书籍：%s" % book_id)
        node_rows = self.connection.execute(
            "SELECT rowid, * FROM nodes WHERE book_id = ? ORDER BY rowid",
            (book_id,),
        ).fetchall()
        chunk_rows = self.connection.execute(
            """
            SELECT * FROM chunks
             WHERE book_id = ?
             ORDER BY node_id, ord
            """,
            (book_id,),
        ).fetchall()
        chunks = [_chunk_dict(row) for row in chunk_rows]
        chunks_by_node: Dict[str, List[Dict[str, Any]]] = {}
        for chunk in chunks:
            chunks_by_node.setdefault(chunk["node_id"], []).append(chunk)
        nodes = []
        for row in node_rows:
            node = _node_dict(row)
            lead = " ".join(
                chunk["text"]
                for chunk in chunks_by_node.get(node["node_id"], [])
            )[:200]
            nodes.append(
                {
                    **node,
                    "seq": row["rowid"],
                    "title_path": " > ".join(node["path"]),
                    "lead": lead,
                }
            )
        vector_rows = self.connection.execute(
            """
            SELECT v.* FROM vectors v
              JOIN chunks c ON c.chunk_id = v.chunk_id
             WHERE c.book_id = ?
            """,
            (book_id,),
        ).fetchall()
        vectors = [
            {
                "chunk_id": row["chunk_id"],
                "model": row["model"],
                "vector": blob_to_vector(bytes(row["vec"])),
                "text_hash": row["text_hash"],
            }
            for row in vector_rows
        ]
        return {
            "book": dict(book_row),
            "nodes": nodes,
            "chunks": chunks,
            "vectors": vectors,
        }


def create_backend(
    kind: str,
    db_path: str,
    *,
    create: bool = True,
    config: Optional[Config] = None,
    transport: Optional[Any] = None,
) -> RetrievalBackend:
    """Create a backend by name."""
    normalized = (kind or "sqlite").strip().lower()
    if normalized == "sqlite":
        return SqliteBackend(db_path, create=create)
    if normalized == "es":
        from .es_backend import ElasticsearchBackend

        return ElasticsearchBackend(
            db_path,
            config=config,
            transport=transport,
        )
    raise ValueError("未知检索后端：%s" % kind)


def select_backend(
    kind: str,
    db_path: str,
    *,
    config: Optional[Config] = None,
    explicit: bool = False,
    create: bool = False,
    transport: Optional[Any] = None,
) -> BackendSelection:
    """Select a backend, auto-degrading ES to SQLite only when implicit."""
    normalized = (kind or "es").strip().lower()
    if normalized == "sqlite":
        return BackendSelection(
            create_backend(
                "sqlite",
                db_path,
                create=create,
                config=config,
            ),
            "sqlite",
        )
    if normalized != "es":
        raise ValueError("未知检索后端：%s" % kind)
    backend = create_backend(
        "es",
        db_path,
        create=create,
        config=config,
        transport=transport,
    )
    availability_error = getattr(backend, "availability_error", None)
    error = availability_error() if availability_error else None
    if error is None:
        return BackendSelection(backend, "es")
    if explicit:
        raise RuntimeError(error)
    sqlite_backend = create_backend(
        "sqlite",
        db_path,
        create=create,
        config=config,
    )
    return BackendSelection(
        sqlite_backend,
        "sqlite",
        "Elasticsearch 不可达，已自动降级到 SQLite：%s" % error,
    )
