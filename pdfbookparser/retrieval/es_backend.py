"""Elasticsearch implementation of the retrieval backend protocol."""

from __future__ import annotations

import base64
import ipaddress
import json
import math
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ..config import Config
from .backend import QueryInput, RecallHit

_PREFIX_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
SCHEMA_VERSION = 2
_BIGRAM_ANALYZER = "pdfbp_bigram"


class ElasticsearchError(RuntimeError):
    """Clear Elasticsearch request failure without credentials."""

    def __init__(
        self,
        message: str,
        *,
        status: Optional[int] = None,
        url: Optional[str] = None,
        kind: str = "http",
    ):
        super().__init__(message)
        self.status = status
        self.url = url
        self.kind = kind


def _safe_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = "[%s]" % host
    try:
        port = parsed.port
    except ValueError:
        port = None
    netloc = host + ((":%d" % port) if port else "")
    return urllib.parse.urlunsplit(
        (parsed.scheme, netloc, parsed.path, "", "")
    )


class ElasticsearchTransport:
    """Small standard-library JSON/NDJSON HTTP transport."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float,
        api_key: str = "",
        user: str = "",
        password: str = "",
        use_proxy: Union[str, bool] = "auto",
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.secrets = [value for value in (api_key, user, password) if value]
        self.use_proxy_setting = use_proxy
        self._openers: Dict[bool, Any] = {}
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = "ApiKey " + api_key
        elif user or password:
            token = base64.b64encode(
                ("%s:%s" % (user, password)).encode("utf-8")
            ).decode("ascii")
            self.headers["Authorization"] = "Basic " + token

    def _sanitize(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, "[REDACTED]")
        return text

    def should_use_proxy(self, url: str) -> bool:
        setting = self.use_proxy_setting
        if isinstance(setting, bool):
            return setting
        normalized = str(setting or "auto").strip().lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
        host = urllib.parse.urlsplit(url).hostname or ""
        if host.lower() == "localhost":
            return False
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            return True
        return not (address.is_loopback or address.is_private)

    def _opener_for(self, url: str) -> Any:
        use_proxy = self.should_use_proxy(url)
        if use_proxy not in self._openers:
            self._openers[use_proxy] = (
                urllib.request.build_opener()
                if use_proxy
                else urllib.request.build_opener(
                    urllib.request.ProxyHandler({})
                )
            )
        return self._openers[use_proxy]

    def request(
        self,
        method: str,
        path: str,
        *,
        payload: Optional[Mapping[str, Any]] = None,
        raw_body: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        url = self.base_url + path
        data = raw_body
        headers = dict(self.headers)
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if raw_body is not None:
            headers["Content-Type"] = "application/x-ndjson"
        request = urllib.request.Request(
            url,
            data=data,
            method=method.upper(),
            headers=headers,
        )
        safe_url = _safe_url(url)
        try:
            with self._opener_for(url).open(
                request,
                timeout=self.timeout,
            ) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            detail = self._sanitize(detail)[:1000]
            raise ElasticsearchError(
                "Elasticsearch HTTP 错误：HTTP %s %s%s" % (
                    exc.code,
                    safe_url,
                    (": " + detail) if detail else "",
                ),
                status=exc.code,
                url=safe_url,
                kind="http",
            ) from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout, socket.gaierror) as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, ConnectionRefusedError):
                reason_text = "Connection refused"
            elif isinstance(reason, socket.timeout):
                reason_text = "连接超时"
            elif isinstance(reason, socket.gaierror):
                reason_text = "DNS 解析失败：%s" % reason
            else:
                reason_text = str(reason)
            raise ElasticsearchError(
                "无法连接 Elasticsearch：%s（%s）" % (
                    safe_url,
                    self._sanitize(reason_text),
                ),
                url=safe_url,
                kind="network",
            ) from exc
        except Exception as exc:
            raise ElasticsearchError(
                "Elasticsearch 请求失败：%s（%s）" % (
                    safe_url,
                    self._sanitize(str(exc)),
                ),
                url=safe_url,
                kind="request",
            ) from exc
        if not raw.strip():
            return {}
        try:
            value = json.loads(raw)
        except ValueError as exc:
            raise ElasticsearchError(
                "Elasticsearch 返回非 JSON 响应：%s" % safe_url,
                url=safe_url,
            ) from exc
        return value if isinstance(value, dict) else {"value": value}


class ElasticsearchBackend:
    """Shared-index Elasticsearch backend with PDFBP-only write protection."""

    def __init__(
        self,
        db_path: str = "",
        *,
        config: Optional[Config] = None,
        transport: Optional[Any] = None,
        index_prefix: Optional[str] = None,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        analyzer: Optional[str] = None,
        use_proxy: Optional[Union[str, bool]] = None,
        timeout: Optional[float] = None,
        bulk_size: int = 500,
    ):
        self.db_path = db_path
        self.config = config or Config()
        self.prefix = (index_prefix or self.config.es_index_prefix).strip().lower()
        if not _PREFIX_RE.match(self.prefix):
            raise ValueError("非法 es_index_prefix：%r" % self.prefix)
        self.url = (url or self.config.es_url).rstrip("/")
        self.api_key = api_key if api_key is not None else self.config.es_api_key
        self.user = user if user is not None else self.config.es_user
        self.password = (
            password if password is not None else self.config.es_password
        )
        self.analyzer_setting = (
            analyzer or self.config.es_analyzer
        ).strip().lower()
        self.use_proxy_setting = (
            use_proxy
            if use_proxy is not None
            else self.config.es_use_proxy
        )
        self.timeout = float(timeout or self.config.es_timeout)
        self.bulk_size = max(1, int(bulk_size))
        self.transport = transport or ElasticsearchTransport(
            self.url,
            timeout=self.timeout,
            api_key=self.api_key,
            user=self.user,
            password=self.password,
            use_proxy=self.use_proxy_setting,
        )
        self.books_index = self.prefix + "_books"
        self.nodes_index = self.prefix + "_nodes"
        self.chunks_index = self.prefix + "_chunks"
        self._analyzer: Optional[Dict[str, str]] = None
        self._schema_warning_cache: Optional[List[str]] = None

    def close(self) -> None:
        return None

    def ping(self) -> bool:
        return self.availability_error() is None

    def availability_error(self) -> Optional[str]:
        try:
            self.transport.request("GET", "/")
            return None
        except Exception as exc:
            return str(exc)

    def _assert_owned(self, index: str) -> None:
        if not index.startswith(self.prefix + "_"):
            raise ValueError(
                "拒绝修改非本前缀索引：%s（要求前缀 %s_）" % (
                    index,
                    self.prefix,
                )
            )

    def _index_exists(self, index: str) -> bool:
        try:
            self.transport.request("GET", "/" + urllib.parse.quote(index))
            return True
        except ElasticsearchError as exc:
            if exc.status == 404:
                return False
            raise

    def _detect_analyzer(self) -> Dict[str, str]:
        if self._analyzer is not None:
            return self._analyzer
        kind = self.analyzer_setting
        if kind == "auto":
            response = self.transport.request(
                "GET",
                "/_cat/plugins?format=json&h=component",
            )
            rows = (
                response
                if isinstance(response, list)
                else response.get("value", [])
            )
            if not rows:
                rows = response.get("plugins", []) if isinstance(response, dict) else []
            has_ik = any(
                str(row.get("component", "")).lower() == "analysis-ik"
                for row in rows
                if isinstance(row, dict)
            )
            kind = "ik" if has_ik else "cjk"
        if kind == "ik":
            self._analyzer = {
                "kind": "ik",
                "index": "ik_max_word",
                "search": "ik_smart",
            }
        elif kind == "cjk":
            self._analyzer = {
                "kind": "cjk",
                "index": "pdfbp_text",
                "search": "pdfbp_text",
            }
        else:
            raise ValueError("es_analyzer 必须是 auto、ik 或 cjk")
        return self._analyzer

    def _index_settings(self) -> Dict[str, Any]:
        analyzer = self._detect_analyzer()
        settings: Dict[str, Any] = {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "analysis": {
                "analyzer": {
                    _BIGRAM_ANALYZER: {
                        "type": "custom",
                        "tokenizer": "standard",
                        "filter": ["cjk_width", "lowercase", "cjk_bigram"],
                    }
                }
            },
        }
        if analyzer["kind"] == "cjk":
            settings["analysis"]["analyzer"].update(
                {
                    "pdfbp_text": {
                        "type": "custom",
                        "tokenizer": "standard",
                        "filter": ["cjk_width", "lowercase", "cjk_bigram"],
                    }
                }
            )
        return settings

    def _text_fields(self) -> Dict[str, Any]:
        analyzer = self._detect_analyzer()
        return {
            "type": "text",
            "analyzer": analyzer["index"],
            "search_analyzer": analyzer["search"],
            "fields": {
                "bigram": {
                    "type": "text",
                    "analyzer": _BIGRAM_ANALYZER,
                    "search_analyzer": _BIGRAM_ANALYZER,
                }
            },
        }

    def _create_index(self, index: str, mappings: Dict[str, Any]) -> None:
        self._assert_owned(index)
        if self._index_exists(index):
            return
        analyzer = self._detect_analyzer()
        self.transport.request(
            "PUT",
            "/" + urllib.parse.quote(index),
            payload={
                "settings": self._index_settings(),
                "mappings": {
                    **mappings,
                    "_meta": {
                        "pdfbookparser": {
                            "index_prefix": self.prefix,
                            "schema_version": SCHEMA_VERSION,
                            "analyzer": analyzer["kind"],
                            "index_analyzer": analyzer["index"],
                            "search_analyzer": analyzer["search"],
                        }
                    }
                },
            },
        )

    def _index_meta(self, index: str) -> Dict[str, Any]:
        if not self._index_exists(index):
            return {}
        response = self.transport.request(
            "GET",
            "/%s/_mapping" % urllib.parse.quote(index),
        )
        mappings = response.get(index, {}).get("mappings", {})
        metadata = mappings.get("_meta", {}).get("pdfbookparser", {})
        return metadata if isinstance(metadata, dict) else {}

    def schema_warnings(self) -> List[str]:
        """Warn when an existing project index predates the current mapping."""
        if self._schema_warning_cache is not None:
            return list(self._schema_warning_cache)
        warnings = []
        for index in (self.books_index, self.nodes_index, self.chunks_index):
            metadata = self._index_meta(index)
            if not metadata:
                continue
            version = int(metadata.get("schema_version") or 0)
            if version != SCHEMA_VERSION:
                warnings.append(
                    "%s 的映射 schema_version=%s，当前需要 %s；"
                    "请使用 migrate --from sqlite --to es --replace 重建索引"
                    % (index, version or "unknown", SCHEMA_VERSION)
                )
        self._schema_warning_cache = list(warnings)
        return warnings

    def rebuild_schema(self) -> None:
        """Delete and recreate all project-owned retrieval indices."""
        for index in (self.books_index, self.nodes_index, self.chunks_index):
            self.delete_index(index)
        self._schema_warning_cache = None
        self.ensure_schema()

    def ensure_schema(self) -> None:
        text = self._text_fields()
        self._create_index(
            self.books_index,
            {
                "dynamic": False,
                "properties": {
                    "book_id": {"type": "keyword"},
                    "title": text,
                    "pdf_sha256": {"type": "keyword"},
                    "source_json": {"type": "keyword", "index": False},
                    "page_count": {"type": "integer"},
                    "parser_version": {"type": "keyword"},
                    "embed_model": {"type": "keyword"},
                    "indexed_at": {"type": "date"},
                },
            },
        )
        self._create_index(
            self.nodes_index,
            {
                "dynamic": False,
                "properties": {
                    "book_id": {"type": "keyword"},
                    "node_id": {"type": "keyword"},
                    "parent_id": {"type": "keyword"},
                    "seq": {"type": "integer"},
                    "ord": {"type": "integer"},
                    "level": {"type": "integer"},
                    "title": text,
                    "title_prefix": {"type": "keyword"},
                    "title_path": text,
                    "lead": text,
                    "path": {"type": "keyword"},
                    "page_start": {"type": "integer"},
                    "page_end": {"type": "integer"},
                    "printed_page": {"type": "integer"},
                    "source": {"type": "keyword"},
                    "is_inferred": {"type": "boolean"},
                    "chunk_count": {"type": "integer"},
                    "char_count": {"type": "integer"},
                    "ancestor_ids": {"type": "keyword"},
                },
            },
        )
        self._create_index(
            self.chunks_index,
            {
                "dynamic": False,
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "book_id": {"type": "keyword"},
                    "node_id": {"type": "keyword"},
                    "ord": {"type": "integer"},
                    "level": {"type": "integer"},
                    "ancestor_ids": {"type": "keyword"},
                    "title_path": text,
                    "text": text,
                    "page_start": {"type": "integer"},
                    "page_end": {"type": "integer"},
                    "block_types": {"type": "keyword"},
                    "char_count": {"type": "integer"},
                    "node_seq": {"type": "integer"},
                    "vector_model": {"type": "keyword"},
                    "vector_hash": {"type": "keyword"},
                },
            },
        )

    def _vector_dimension(self) -> Optional[int]:
        try:
            response = self.transport.request(
                "GET",
                "/%s/_mapping" % urllib.parse.quote(self.chunks_index),
            )
        except ElasticsearchError as exc:
            if exc.status == 404:
                return None
            raise
        index_mapping = response.get(self.chunks_index, {})
        return (
            index_mapping.get("mappings", {})
            .get("properties", {})
            .get("vector", {})
            .get("dims")
        )

    def _ensure_vector_mapping(self, dims: int) -> None:
        self.ensure_schema()
        current = self._vector_dimension()
        if current is not None:
            if int(current) != int(dims):
                raise ValueError(
                    "现有 ES chunks 向量维度为 %s，新向量为 %s；"
                    "请使用 --replace 重建索引。" % (current, dims)
                )
            return
        self._assert_owned(self.chunks_index)
        self.transport.request(
            "PUT",
            "/%s/_mapping" % urllib.parse.quote(self.chunks_index),
            payload={
                "properties": {
                    "vector": {
                        "type": "dense_vector",
                        "dims": int(dims),
                        "index": True,
                        "similarity": "cosine",
                    }
                }
            },
        )

    def _refresh(self, *indices: str) -> None:
        for index in indices:
            self._assert_owned(index)
        if indices:
            self.transport.request(
                "POST",
                "/%s/_refresh" % ",".join(
                    urllib.parse.quote(index) for index in indices
                ),
            )

    def _bulk(self, actions: Sequence[Dict[str, Any]]) -> None:
        if not actions:
            return
        for start in range(0, len(actions), self.bulk_size):
            batch = actions[start : start + self.bulk_size]
            lines: List[str] = []
            for action in batch:
                index = action["_index"]
                self._assert_owned(index)
                operation = action.get("_operation", "index")
                meta = {operation: {"_index": index, "_id": action["_id"]}}
                lines.append(json.dumps(meta, ensure_ascii=False))
                lines.append(json.dumps(action["_source"], ensure_ascii=False))
            raw = ("\n".join(lines) + "\n").encode("utf-8")
            response = self.transport.request(
                "POST",
                "/_bulk?refresh=false",
                raw_body=raw,
            )
            if response.get("errors"):
                failures = []
                for item in response.get("items", []):
                    for operation in item.values():
                        if operation.get("error"):
                            failures.append({
                                "_id": operation.get("_id"),
                                "status": operation.get("status"),
                                "error": operation.get("error"),
                            })
                raise ElasticsearchError(
                    "ES bulk 写入失败：%s" % json.dumps(
                        failures[:10],
                        ensure_ascii=False,
                    )
                )

    def _delete_by_query(self, index: str, query: Dict[str, Any]) -> None:
        self._assert_owned(index)
        if not self._index_exists(index):
            return
        response = self.transport.request(
            "POST",
            "/%s/_delete_by_query?conflicts=proceed&refresh=false"
            % urllib.parse.quote(index),
            payload={"query": query},
        )
        if response.get("failures"):
            raise ElasticsearchError(
                "ES delete_by_query 失败：%s"
                % json.dumps(response["failures"][:10], ensure_ascii=False)
            )

    @staticmethod
    def _ancestor_ids(
        node_id: str,
        parents: Mapping[str, Optional[str]],
    ) -> List[str]:
        result: List[str] = []
        current: Optional[str] = node_id
        seen = set()
        while current and current not in seen:
            seen.add(current)
            result.append(current)
            current = parents.get(current)
        return result

    def upsert_book(self, book: Mapping[str, Any]) -> None:
        self.ensure_schema()
        source = {
            key: book.get(key)
            for key in (
                "book_id",
                "title",
                "pdf_sha256",
                "source_json",
                "page_count",
                "parser_version",
                "embed_model",
                "indexed_at",
            )
        }
        self._bulk([
            {
                "_index": self.books_index,
                "_id": book["book_id"],
                "_source": source,
            }
        ])
        self._refresh(self.books_index)

    def replace_nodes_and_chunks(
        self,
        book_id: str,
        nodes: Sequence[Mapping[str, Any]],
        chunks: Sequence[Mapping[str, Any]],
    ) -> None:
        self.ensure_schema()
        self._delete_by_query(self.chunks_index, {"term": {"book_id": book_id}})
        self._delete_by_query(self.nodes_index, {"term": {"book_id": book_id}})
        parents = {
            str(node["node_id"]): node.get("parent_id")
            for node in nodes
        }
        actions: List[Dict[str, Any]] = []
        for order, node in enumerate(nodes):
            ancestor_ids = self._ancestor_ids(node["node_id"], parents)
            source = {
                "book_id": book_id,
                "node_id": node["node_id"],
                "parent_id": node.get("parent_id"),
                "seq": node.get("seq", order + 1),
                "ord": node.get("ord", 0),
                "level": node.get("level", 1),
                "title": node.get("title", ""),
                "title_prefix": node.get("title_prefix", ""),
                "title_path": node.get(
                    "title_path",
                    " > ".join(node.get("path", [])),
                ),
                "lead": node.get("lead", ""),
                "path": list(node.get("path", [])),
                "page_start": node.get("page_start"),
                "page_end": node.get("page_end"),
                "printed_page": node.get("printed_page"),
                "source": node.get("source", ""),
                "is_inferred": bool(node.get("is_inferred")),
                "chunk_count": node.get("chunk_count", 0),
                "char_count": node.get("char_count", 0),
                "ancestor_ids": ancestor_ids,
            }
            actions.append({
                "_index": self.nodes_index,
                "_id": node["node_id"],
                "_source": source,
            })
        node_by_id = {node["node_id"]: node for node in nodes}
        for chunk in chunks:
            node = node_by_id.get(chunk["node_id"], {})
            ancestor_ids = self._ancestor_ids(chunk["node_id"], parents)
            source = {
                "chunk_id": chunk["chunk_id"],
                "book_id": book_id,
                "node_id": chunk["node_id"],
                "ord": chunk.get("ord", 0),
                "level": node.get("level", 1),
                "ancestor_ids": ancestor_ids,
                "title_path": chunk.get(
                    "title_path",
                    node.get("title_path", " > ".join(node.get("path", []))),
                ),
                "text": chunk.get("text", ""),
                "page_start": chunk.get("page_start"),
                "page_end": chunk.get("page_end"),
                "block_types": list(chunk.get("block_types", [])),
                "char_count": chunk.get("char_count", len(chunk.get("text", ""))),
                "node_seq": node.get("seq", 0),
            }
            actions.append({
                "_index": self.chunks_index,
                "_id": chunk["chunk_id"],
                "_source": source,
            })
        self._bulk(actions)
        self._refresh(self.nodes_index, self.chunks_index)

    def upsert_vectors(self, vectors: Sequence[Mapping[str, Any]]) -> None:
        if not vectors:
            return
        dims = len(vectors[0]["vector"])
        for vector in vectors[1:]:
            if len(vector["vector"]) != dims:
                raise ValueError("同一批向量维度不一致")
        self._ensure_vector_mapping(dims)
        actions = [
            {
                "_index": self.chunks_index,
                "_id": vector["chunk_id"],
                "_operation": "update",
                "_source": {
                    "doc": {
                        "vector": [float(value) for value in vector["vector"]],
                        "vector_model": vector["model"],
                        "vector_hash": vector["text_hash"],
                    }
                },
            }
            for vector in vectors
        ]
        self._bulk(actions)
        self._refresh(self.chunks_index)

    def delete_book(self, book_id: str) -> None:
        if self._index_exists(self.books_index):
            self._delete_by_query(self.books_index, {"term": {"book_id": book_id}})
        self._delete_by_query(self.chunks_index, {"term": {"book_id": book_id}})
        self._delete_by_query(self.nodes_index, {"term": {"book_id": book_id}})
        self._refresh(self.books_index, self.nodes_index, self.chunks_index)

    def delete_index(self, index: str) -> None:
        self._assert_owned(index)
        try:
            self.transport.request("DELETE", "/" + urllib.parse.quote(index))
        except ElasticsearchError as exc:
            if exc.status != 404:
                raise

    def _search(self, index: str, body: Dict[str, Any]) -> Dict[str, Any]:
        self._assert_owned(index)
        return self.transport.request(
            "POST",
            "/%s/_search" % urllib.parse.quote(index),
            payload=body,
        )

    def _search_all(
        self,
        index: str,
        body: Dict[str, Any],
        *,
        page_size: int = 1000,
        max_results: int = 100000,
    ) -> List[Dict[str, Any]]:
        offset = 0
        results: List[Dict[str, Any]] = []
        total: Optional[int] = None
        while total is None or offset < total:
            page_body = dict(body)
            page_body["from"] = offset
            page_body["size"] = page_size
            page_body["track_total_hits"] = True
            response = self._search(index, page_body)
            hit_block = response.get("hits", {})
            total_block = hit_block.get("total", {})
            total = int(
                total_block.get("value", 0)
                if isinstance(total_block, dict)
                else total_block or 0
            )
            if total > max_results:
                raise ElasticsearchError(
                    "ES 查询结果 %d 条超过分页上限 %d" % (total, max_results)
                )
            hits = hit_block.get("hits", [])
            if not hits:
                break
            results.extend(
                {"_id": hit.get("_id"), "_source": hit.get("_source", {})}
                for hit in hits
            )
            offset += len(hits)
        return results

    def _get_source(self, index: str, doc_id: str) -> Optional[Dict[str, Any]]:
        self._assert_owned(index)
        try:
            response = self.transport.request(
                "GET",
                "/%s/_doc/%s" % (
                    urllib.parse.quote(index),
                    urllib.parse.quote(doc_id, safe=""),
                ),
            )
        except ElasticsearchError as exc:
            if exc.status == 404:
                return None
            raise
        source = response.get("_source")
        return source if isinstance(source, dict) else None

    def get_book(self, book_id: str) -> Optional[Dict[str, Any]]:
        return self._get_source(self.books_index, book_id)

    def list_books(self) -> List[Dict[str, Any]]:
        if not self._index_exists(self.books_index):
            return []
        rows = self._search_all(
            self.books_index,
            {"query": {"match_all": {}}, "sort": [{"book_id": "asc"}]},
        )
        result = []
        for hit in rows:
            book = dict(hit["_source"])
            book_id = book["book_id"]
            book["node_count"] = self._count(
                self.nodes_index,
                {"term": {"book_id": book_id}},
            )
            book["chunk_count"] = self._count(
                self.chunks_index,
                {"term": {"book_id": book_id}},
            )
            book["vector_count"] = self._count(
                self.chunks_index,
                {
                    "bool": {
                        "filter": [
                            {"term": {"book_id": book_id}},
                            {"exists": {"field": "vector"}},
                        ]
                    }
                },
            )
            result.append(book)
        return result

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        return self._get_source(self.nodes_index, node_id)

    def get_children(
        self,
        book_id: str,
        parent_id: Optional[str],
    ) -> List[Dict[str, Any]]:
        filters: List[Dict[str, Any]] = [{"term": {"book_id": book_id}}]
        filters.append(
            {"term": {"parent_id": parent_id}}
            if parent_id
            else {"bool": {"must_not": [{"exists": {"field": "parent_id"}}]}}
        )
        rows = self._search_all(
            self.nodes_index,
            {
                "query": {"bool": {"filter": filters}},
                "sort": [{"ord": "asc"}],
            },
        )
        return [dict(row["_source"]) for row in rows]

    def get_toc(
        self,
        book_id: str,
        node_id: Optional[str] = None,
        max_depth: Optional[int] = None,
    ) -> Dict[str, Any]:
        book = self.get_book(book_id)
        if book is None:
            raise ValueError("未找到书籍：%s" % book_id)
        root = self.get_node(node_id) if node_id else None
        if node_id and (root is None or root["book_id"] != book_id):
            raise ValueError("未找到节点：%s" % node_id)
        rows = self._search_all(
            self.nodes_index,
            {
                "query": {
                    "bool": {
                        "filter": [{"term": {"book_id": book_id}}]
                    }
                },
                "sort": [{"seq": "asc"}],
            },
        )
        nodes = [dict(row["_source"]) for row in rows]
        by_parent: Dict[Optional[str], List[Dict[str, Any]]] = {}
        for item in nodes:
            by_parent.setdefault(item.get("parent_id"), []).append(item)

        def build(parent: Optional[str], depth: int) -> List[Dict[str, Any]]:
            if max_depth is not None and depth > max_depth:
                return []
            return [
                {
                    "node_id": item["node_id"],
                    "title": item["title"],
                    "level": item["level"],
                    "page_start": item.get("page_start"),
                    "page_end": item.get("page_end"),
                    "printed_page": item.get("printed_page"),
                    "chunk_count": item.get("chunk_count", 0),
                    "children": build(item["node_id"], depth + 1),
                }
                for item in by_parent.get(parent, [])
            ]

        if root is None:
            return {
                "book": {"book_id": book_id, "title": book["title"]},
                "nodes": build(None, 0),
            }
        return {
            "book": {"book_id": book_id, "title": book["title"]},
            "node": {
                "node_id": root["node_id"],
                "title": root["title"],
                "level": root["level"],
                "page_start": root.get("page_start"),
                "page_end": root.get("page_end"),
                "printed_page": root.get("printed_page"),
                "chunk_count": root.get("chunk_count", 0),
                "children": build(root["node_id"], 1),
            },
        }

    def get_chunk_neighbors(
        self,
        chunk_id: str,
        n: int,
    ) -> Dict[str, List[Dict[str, Any]]]:
        chunk = self._get_source(self.chunks_index, chunk_id)
        if chunk is None:
            return {"before": [], "after": []}
        before = (
            self._search(
                self.chunks_index,
                {
                    "size": max(1, n),
                    "query": {
                        "bool": {
                            "filter": [
                                {"term": {"node_id": chunk["node_id"]}},
                                {"range": {"ord": {"lt": chunk["ord"]}}},
                            ]
                        }
                    },
                    "sort": [{"ord": "desc"}],
                },
            ).get("hits", {}).get("hits", [])
            if n > 0
            else []
        )
        after = (
            self._search(
                self.chunks_index,
                {
                    "size": max(1, n),
                    "query": {
                        "bool": {
                            "filter": [
                                {"term": {"node_id": chunk["node_id"]}},
                                {"range": {"ord": {"gt": chunk["ord"]}}},
                            ]
                        }
                    },
                    "sort": [{"ord": "asc"}],
                },
            ).get("hits", {}).get("hits", [])
            if n > 0
            else []
        )
        return {
            "before": [dict(row["_source"]) for row in reversed(before)],
            "after": [dict(row["_source"]) for row in after],
        }

    def get_section_chunks(
        self,
        node_id: str,
        include_descendants: bool = False,
    ) -> List[Dict[str, Any]]:
        query = (
            {"term": {"ancestor_ids": node_id}}
            if include_descendants
            else {"term": {"node_id": node_id}}
        )
        rows = self._search_all(
            self.chunks_index,
            {
                "query": {"bool": {"filter": [query]}},
                "sort": [{"node_seq": "asc"}, {"ord": "asc"}],
            },
        )
        return [dict(row["_source"]) for row in rows]

    @staticmethod
    def _query(query: Union[QueryInput, Sequence[str]]) -> Tuple[str, Sequence[str]]:
        if isinstance(query, QueryInput):
            return query.text, query.tokens
        return " ".join(str(token) for token in query), query

    @staticmethod
    def _filter_clauses(filters: Mapping[str, Any]) -> List[Dict[str, Any]]:
        clauses: List[Dict[str, Any]] = []
        if filters.get("book_ids"):
            clauses.append({"terms": {"book_id": list(filters["book_ids"])}})
        if filters.get("scope_node_id"):
            clauses.append({"term": {"ancestor_ids": filters["scope_node_id"]}})
        level_range = {}
        if filters.get("min_level") is not None:
            level_range["gte"] = int(filters["min_level"])
        if filters.get("max_level") is not None:
            level_range["lte"] = int(filters["max_level"])
        if level_range:
            clauses.append({"range": {"level": level_range}})
        return clauses

    @staticmethod
    def _bigram_fields(fields: Sequence[str]) -> List[str]:
        result = []
        for field in fields:
            if "^" in field:
                name, boost = field.split("^", 1)
                result.append(name + ".bigram^" + boost)
            else:
                result.append(field + ".bigram")
        return result

    def _bm25_must(
        self,
        text: str,
        fields: Sequence[str],
        variant: str,
    ) -> Dict[str, Any]:
        base = {
            "query": text,
            "fields": list(fields),
            "type": "best_fields",
        }
        bigram = {
            "query": text,
            "fields": self._bigram_fields(fields),
            "type": "best_fields",
        }
        if variant == "bigram":
            return {"multi_match": bigram}
        if variant == "combined":
            should = [{"multi_match": base}, {"multi_match": bigram}]
            if self._detect_analyzer()["kind"] == "ik":
                should[0]["multi_match"]["analyzer"] = "ik_max_word"
            return {"bool": {"should": should, "minimum_should_match": 1}}
        if variant == "ik_max_word" and self._detect_analyzer()["kind"] == "ik":
            base["analyzer"] = "ik_max_word"
        return {"multi_match": base}

    def bm25_chunks(
        self,
        query: Union[QueryInput, Sequence[str]],
        filters: Mapping[str, Any],
        size: int,
    ) -> List[RecallHit]:
        text, _tokens = self._query(query)
        title_weight = float(filters.get("title_weight", 2.0))
        body_weight = float(filters.get("body_weight", 1.0))
        variant = str(filters.get("bm25_variant") or "ik_smart")
        body = {
            "size": int(size),
            "track_total_hits": False,
            "_source": ["chunk_id"],
            "query": {
                "bool": {
                    "must": self._bm25_must(
                        text,
                        [
                            "title_path^%s" % title_weight,
                            "text^%s" % body_weight,
                        ],
                        variant,
                    ),
                    "filter": self._filter_clauses(filters),
                }
            },
            "sort": [{"_score": "desc"}, {"chunk_id": "asc"}],
        }
        response = self._search(self.chunks_index, body)
        return [
            RecallHit(hit["_id"], float(hit.get("_score") or 0.0))
            for hit in response.get("hits", {}).get("hits", [])
        ]

    def vector_chunks(
        self,
        query_vec: Sequence[float],
        filters: Mapping[str, Any],
        size: int,
    ) -> List[RecallHit]:
        body = {
            "size": int(size),
            "track_total_hits": False,
            "_source": ["chunk_id"],
            "knn": {
                "field": "vector",
                "query_vector": [float(value) for value in query_vec],
                "k": int(size),
                "num_candidates": max(int(size) * 5, 100),
                "filter": self._filter_clauses(filters),
            },
        }
        response = self._search(self.chunks_index, body)
        return [
            RecallHit(hit["_id"], float(hit.get("_score") or 0.0))
            for hit in response.get("hits", {}).get("hits", [])
        ]

    def bm25_nodes(
        self,
        query: Union[QueryInput, Sequence[str]],
        filters: Mapping[str, Any],
        size: int,
    ) -> List[RecallHit]:
        text, _tokens = self._query(query)
        title_weight = float(filters.get("title_weight", 2.0))
        lead_weight = float(filters.get("lead_weight", 1.0))
        variant = str(filters.get("bm25_variant") or "ik_smart")
        body = {
            "size": int(size),
            "track_total_hits": False,
            "_source": ["node_id"],
            "query": {
                "bool": {
                    "must": self._bm25_must(
                        text,
                        [
                            "title_path^%s" % title_weight,
                            "lead^%s" % lead_weight,
                        ],
                        variant,
                    ),
                    "filter": self._filter_clauses(filters),
                }
            },
            "sort": [{"_score": "desc"}, {"node_id": "asc"}],
        }
        response = self._search(self.nodes_index, body)
        return [
            RecallHit(hit["_id"], float(hit.get("_score") or 0.0))
            for hit in response.get("hits", {}).get("hits", [])
        ]

    def get_chunks(self, chunk_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        return self._get_sources_by_ids(self.chunks_index, chunk_ids)

    def get_nodes(self, node_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        return self._get_sources_by_ids(self.nodes_index, node_ids)

    def _get_sources_by_ids(
        self,
        index: str,
        ids: Sequence[str],
    ) -> Dict[str, Dict[str, Any]]:
        if not ids:
            return {}
        rows = self._search_all(
            index,
            {
                "query": {"ids": {"values": list(ids)}},
                "sort": [
                    {
                        (
                            "book_id"
                            if index == self.books_index
                            else ("chunk_id" if index == self.chunks_index else "node_id")
                        ): "asc"
                    }
                ],
            },
            page_size=min(1000, max(1, len(ids))),
            max_results=max(1000, len(ids)),
        )
        return {
            str(row["_id"]): dict(row["_source"])
            for row in rows
        }

    def get_all_nodes(
        self,
        book_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        query: Dict[str, Any] = {"match_all": {}}
        if book_ids:
            query = {"terms": {"book_id": list(book_ids)}}
        rows = self._search_all(
            self.nodes_index,
            {"query": query, "sort": [{"seq": "asc"}]},
        )
        return {
            row["_source"]["node_id"]: dict(row["_source"])
            for row in rows
        }

    def has_vectors(
        self,
        model: str,
        book_ids: Optional[Sequence[str]] = None,
    ) -> bool:
        filters = [{"exists": {"field": "vector"}}]
        if model:
            filters.append({"term": {"vector_model": model}})
        if book_ids:
            filters.append({"terms": {"book_id": list(book_ids)}})
        return self._count(
            self.chunks_index,
            {"bool": {"filter": filters}},
        ) > 0

    def get_books(self, book_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        return self._get_sources_by_ids(self.books_index, book_ids)

    def get_existing_vectors(
        self,
        book_id: str,
        model: str,
    ) -> Dict[Tuple[str, str], Dict[str, Any]]:
        if not model or not self._index_exists(self.chunks_index):
            return {}
        rows = self._search_all(
            self.chunks_index,
            {
                "query": {
                    "bool": {
                        "filter": [
                            {"term": {"book_id": book_id}},
                            {"term": {"vector_model": model}},
                            {"exists": {"field": "vector"}},
                        ]
                    }
                },
                "sort": [{"chunk_id": "asc"}],
            },
        )
        result = {}
        for row in rows:
            source = row["_source"]
            result[(source["chunk_id"], source["vector_hash"])] = {
                "dim": len(source["vector"]),
                "vector": source["vector"],
                "text_hash": source["vector_hash"],
            }
        return result

    def _count(self, index: str, query: Dict[str, Any]) -> int:
        if not self._index_exists(index):
            return 0
        self._assert_owned(index)
        response = self.transport.request(
            "POST",
            "/%s/_count" % urllib.parse.quote(index),
            payload={"query": query},
        )
        return int(response.get("count") or 0)
