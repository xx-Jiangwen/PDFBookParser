"""Backend-neutral RRF, hierarchy boosting and response shaping."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .backend import QueryInput, RecallHit, RetrievalBackend, create_backend
from .rerank import rerank_documents
from .tokenizer import tokenize, unique_query_terms

RRF_K = 60
MODES = {
    "bm25",
    "vector",
    "hybrid",
    "hybrid_hier",
    "hybrid_rerank",
    "route_hybrid",
    "route_only",
}


@dataclass(frozen=True)
class SearchOptions:
    """Optional ablation knobs with values matching current defaults."""

    title_boost: float = 2.0
    body_weight: float = 1.0
    section_weight: float = 0.0
    rrf_k: int = RRF_K
    max_per_node: int = 2
    bm25_variant: str = "combined"
    section_mode: str = "rank"
    section_scope: str = "ancestor_best"
    ancestor_decay: float = 1.0
    section_confidence: float = 0.0
    section_top_k: int = 0
    route_k: int = 3
    rerank_candidates: Optional[int] = None


def _get_backend(
    db: str,
    backend: Optional[RetrievalBackend],
    *,
    create: bool = False,
) -> Tuple[RetrievalBackend, bool]:
    if backend is not None:
        return backend, False
    return create_backend("sqlite", db, create=create), True


def _close_backend(backend: RetrievalBackend, owned: bool) -> None:
    if owned and hasattr(backend, "close"):
        backend.close()


def list_books(
    db: str,
    *,
    backend: Optional[RetrievalBackend] = None,
) -> List[Dict[str, Any]]:
    """List indexed books and their index counts."""
    store, owned = _get_backend(db, backend)
    try:
        return store.list_books()
    finally:
        _close_backend(store, owned)


def _book_summary(
    node: Mapping[str, Any],
    books: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    book = books.get(node["book_id"])
    return {
        "book_id": node["book_id"],
        "title": book["title"] if book is not None else node["book_id"],
    }


def _node_hierarchy(
    backend: RetrievalBackend,
    node: Mapping[str, Any],
) -> Dict[str, Any]:
    parent = (
        backend.get_node(node["parent_id"])
        if node.get("parent_id")
        else None
    )
    siblings = backend.get_children(node["book_id"], node.get("parent_id"))
    previous = None
    following = None
    for index, sibling in enumerate(siblings):
        if sibling["node_id"] != node["node_id"]:
            continue
        if index > 0:
            previous = {
                "node_id": siblings[index - 1]["node_id"],
                "title": siblings[index - 1]["title"],
            }
        if index + 1 < len(siblings):
            following = {
                "node_id": siblings[index + 1]["node_id"],
                "title": siblings[index + 1]["title"],
            }
        break
    children = [
        {
            "node_id": child["node_id"],
            "title": child["title"],
            "page_start": child["page_start"],
        }
        for child in backend.get_children(node["book_id"], node["node_id"])
    ]
    return {
        "depth": len(node.get("path", [])),
        "parent": (
            {
                "node_id": parent["node_id"],
                "title": parent["title"],
                "level": parent["level"],
            }
            if parent is not None
            else None
        ),
        "prev": previous,
        "next": following,
        "children": children,
    }


def _best_ancestor_rank(
    node_id: str,
    nodes: Mapping[str, Mapping[str, Any]],
    node_ranks: Mapping[str, int],
) -> Optional[int]:
    best: Optional[int] = None
    current: Optional[str] = node_id
    seen: Set[str] = set()
    while current and current not in seen:
        seen.add(current)
        rank = node_ranks.get(current)
        if rank is not None:
            best = rank if best is None else min(best, rank)
        node = nodes.get(current)
        current = node.get("parent_id") if node is not None else None
    return best


def _best_parent_rank(
    node_id: str,
    nodes: Mapping[str, Mapping[str, Any]],
    node_ranks: Mapping[str, int],
) -> Optional[int]:
    best: Optional[int] = None
    node = nodes.get(node_id)
    current = node.get("parent_id") if node is not None else None
    seen = set()
    while current and current not in seen:
        seen.add(current)
        rank = node_ranks.get(current)
        if rank is not None:
            best = rank if best is None else min(best, rank)
        parent = nodes.get(current)
        current = parent.get("parent_id") if parent is not None else None
    return best


def _evidence_node_ranks(
    bm25_ranks: Mapping[str, int],
    vector_ranks: Mapping[str, int],
    chunks: Mapping[str, Mapping[str, Any]],
    *,
    rrf_k: int,
    aggregate: str,
) -> List[str]:
    scores: Dict[str, List[float]] = {}
    for chunk_id in set(bm25_ranks) | set(vector_ranks):
        chunk = chunks.get(chunk_id)
        if chunk is None:
            continue
        score = 0.0
        if chunk_id in bm25_ranks:
            score += 1.0 / (rrf_k + bm25_ranks[chunk_id])
        if chunk_id in vector_ranks:
            score += 1.0 / (rrf_k + vector_ranks[chunk_id])
        scores.setdefault(chunk["node_id"], []).append(score)
    node_scores = {}
    for node_id, values in scores.items():
        ordered = sorted(values, reverse=True)
        node_scores[node_id] = (
            ordered[0]
            if aggregate == "best"
            else sum(ordered[:2])
        )
    return [
        node_id
        for node_id, _score in sorted(
            node_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]


def _rank_map(hits: Sequence[RecallHit]) -> Dict[str, int]:
    return {
        hit.item_id: rank
        for rank, hit in enumerate(hits, 1)
    }


def _drop_nested_routed_nodes(
    nodes: Sequence[Mapping[str, Any]],
    hierarchy: Mapping[str, Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    selected_ids = {
        str(node["node_id"])
        for node in nodes
    }
    kept = []
    dropped = []
    for node in nodes:
        node_id = str(node["node_id"])
        parent = str(
            hierarchy.get(node_id, {}).get("parent_id") or ""
        )
        has_selected_ancestor = False
        seen = set()
        while parent and parent not in seen:
            if parent in selected_ids:
                has_selected_ancestor = True
                break
            seen.add(parent)
            parent = str(
                hierarchy.get(parent, {}).get("parent_id") or ""
            )
        if has_selected_ancestor:
            dropped.append(node_id)
        else:
            kept.append(dict(node))
    return kept, dropped


def _query_vector(gateway: Optional[Any], query: str) -> Optional[List[float]]:
    if gateway is None:
        return None
    vectors = gateway.embed([query])
    if not vectors:
        return None
    return [float(value) for value in vectors[0]]


def _empty_response(query: str, mode: str, started: float) -> Dict[str, Any]:
    return {
        "query": query,
        "mode": mode,
        "mode_resolved": (
            "hybrid" if mode == "hybrid_hier" else mode
        ),
        "took_ms": int((time.monotonic() - started) * 1000),
        "truncated": False,
        "warnings": [],
        "hits": [],
    }


def _merge_route_results(
    *,
    response: Dict[str, Any],
    global_result: Optional[Mapping[str, Any]],
    scoped_results: Sequence[Mapping[str, Any]],
    route_result: Mapping[str, Any],
    mode: str,
    top_k: int,
    max_per_node: int,
    max_chars: int,
    rrf_k: int,
) -> Dict[str, Any]:
    source_hits = []
    if global_result is not None:
        source_hits.append(list(global_result.get("hits", [])))
    for result in scoped_results:
        source_hits.append(list(result.get("hits", [])))
    rank_scores: Dict[str, float] = {}
    hit_map: Dict[str, Dict[str, Any]] = {}
    for hits in source_hits:
        for rank, hit in enumerate(hits, 1):
            chunk_id = hit["chunk"]["chunk_id"]
            rank_scores[chunk_id] = rank_scores.get(chunk_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )
            hit_map.setdefault(chunk_id, hit)
    per_node: Dict[str, int] = {}
    selected = []
    for chunk_id, _score in sorted(
        rank_scores.items(),
        key=lambda item: (-item[1], item[0]),
    ):
        hit = hit_map[chunk_id]
        node_id = hit["location"]["node_id"]
        if per_node.get(node_id, 0) >= max_per_node:
            continue
        per_node[node_id] = per_node.get(node_id, 0) + 1
        selected.append((chunk_id, hit))
        if len(selected) >= max(top_k * 2, top_k):
            break
    remaining = max(0, max_chars)
    response["hits"] = []
    for chunk_id, hit in selected[:top_k]:
        current = json.loads(json.dumps(hit, ensure_ascii=False))
        text = current.get("chunk", {}).get("text", "")
        if len(text) > remaining:
            current["chunk"]["text"] = text[:remaining]
            response["truncated"] = True
            text = current["chunk"]["text"]
        remaining -= len(text)
        current["rank"] = len(response["hits"]) + 1
        current["score"] = round(rank_scores[chunk_id], 6)
        response["hits"].append(current)
        if remaining <= 0:
            response["truncated"] = True
            break
    response["mode_resolved"] = mode
    response["route"] = dict(route_result)
    return response


def _filters(
    *,
    book_ids: Optional[Sequence[str]],
    scope_node_id: Optional[str],
    min_level: Optional[int],
    max_level: Optional[int],
    model: str,
    title_weight: float,
    body_weight: float,
) -> Dict[str, Any]:
    return {
        "book_ids": list(book_ids or []),
        "scope_node_id": scope_node_id,
        "min_level": min_level,
        "max_level": max_level,
        "model": model,
        "title_weight": title_weight,
        "body_weight": body_weight,
        "lead_weight": body_weight,
        "bm25_variant": "combined",
    }


def _rerank_response(
    response: Mapping[str, Any],
    rerank_result: Mapping[str, Any],
    *,
    top_k: int,
    max_chars: int,
    max_per_node: int,
    started: float,
) -> Dict[str, Any]:
    hits = [dict(hit) for hit in response.get("hits") or []]
    results = rerank_result.get("results") or []
    order = [
        int(item.get("index"))
        for item in results
        if isinstance(item, dict)
        and isinstance(item.get("index"), int)
        and 0 <= int(item.get("index")) < len(hits)
    ]
    order.extend(index for index in range(len(hits)) if index not in order)
    scores = {
        int(item["index"]): float(item.get("relevance_score") or 0.0)
        for item in results
        if isinstance(item, dict)
        and isinstance(item.get("index"), int)
    }
    selected = []
    per_node: Dict[str, int] = {}
    remaining = max(1, int(max_chars))
    for index in order:
        hit = hits[index]
        node_id = str((hit.get("location") or {}).get("node_id") or "")
        if node_id and per_node.get(node_id, 0) >= max_per_node:
            continue
        chunk = dict(hit.get("chunk") or {})
        context = hit.get("context") or {}
        before = list(context.get("before") or [])
        after = list(context.get("after") or [])
        text = str(chunk.get("text") or "")
        content_length = len(text) + sum(
            len(str(value)) for value in before + after
        )
        truncated = False
        if content_length > remaining:
            text = text[:remaining]
            before = []
            after = []
            truncated = True
        if not text and selected:
            break
        remaining -= len(text)
        chunk["text"] = text
        hit["chunk"] = chunk
        hit["context"] = {"before": before, "after": after}
        hit["score"] = round(
            scores.get(index, float(hit.get("score") or 0.0)),
            6,
        )
        match = dict(hit.get("match") or {})
        match["rerank_score"] = hit["score"]
        match["rerank_rank"] = len(selected) + 1
        hit["match"] = match
        hit["rank"] = len(selected) + 1
        selected.append(hit)
        if node_id:
            per_node[node_id] = per_node.get(node_id, 0) + 1
        if truncated:
            response = {**response, "truncated": True}
        if len(selected) >= top_k or remaining <= 0:
            break
    payload = {
        **response,
        "hits": selected,
        "took_ms": int((time.monotonic() - started) * 1000),
    }
    payload["rerank"] = {
        "model": rerank_result.get("model"),
        "candidates": len(hits),
        "cache_hit": bool(rerank_result.get("cache_hit")),
        "usage": dict(rerank_result.get("usage") or {}),
        "fallback": bool(rerank_result.get("fallback")),
        "warning": rerank_result.get("warning"),
    }
    if rerank_result.get("fallback"):
        payload["mode_resolved"] = "hybrid"
        payload.setdefault("warnings", []).append(
            str(rerank_result.get("warning") or "重排失败，已回退为 hybrid")
        )
    else:
        payload["mode_resolved"] = "hybrid_rerank"
    return payload


def search(
    db: str,
    query: str,
    *,
    top_k: int = 5,
    mode: str = "hybrid",
    book_ids: Optional[Sequence[str]] = None,
    scope_node_id: Optional[str] = None,
    min_level: Optional[int] = None,
    max_level: Optional[int] = None,
    context_chunks: int = 1,
    expand: str = "chunk",
    max_chars: int = 6000,
    include_hierarchy: bool = True,
    gateway: Optional[Any] = None,
    title_weight: float = 2.0,
    body_weight: float = 1.0,
    max_per_node: int = 2,
    backend: Optional[RetrievalBackend] = None,
    options: Optional[SearchOptions] = None,
) -> Dict[str, Any]:
    """Search through a backend and perform all fusion client-side."""
    started = time.monotonic()
    if mode not in MODES:
        return {
            **_empty_response(query, mode, started),
            "error": (
                "mode 必须是 bm25、vector、hybrid、hybrid_hier、"
                "hybrid_rerank、route_hybrid 或 route_only"
            ),
        }
    if expand not in {"chunk", "section"}:
        return {
            **_empty_response(query, mode, started),
            "error": "expand 必须是 chunk 或 section",
        }
    store, owned = _get_backend(db, backend)
    try:
        response = _empty_response(query, mode, started)
        schema_warnings = getattr(store, "schema_warnings", None)
        if callable(schema_warnings):
            response["warnings"].extend(schema_warnings())
        query_tokens = tokenize(query)
        if not query_tokens:
            response["warnings"].append("查询没有可用检索词")
            return response
        effective = options or SearchOptions(
            title_boost=title_weight,
            body_weight=body_weight,
            section_weight=0.0,
            rrf_k=RRF_K,
            max_per_node=max_per_node,
            bm25_variant="combined",
        )
        response["mode_resolved"] = (
            "hybrid" if mode == "hybrid_hier" else mode
        )
        if mode == "hybrid_rerank":
            configured_candidates = (
                effective.rerank_candidates
                if effective.rerank_candidates is not None
                else getattr(
                    getattr(gateway, "config", None),
                    "rerank_candidates",
                    max(20, top_k),
                )
            )
            candidate_n = max(1, int(configured_candidates), top_k)
            fallback = search(
                db,
                query,
                top_k=candidate_n,
                mode="hybrid",
                book_ids=book_ids,
                scope_node_id=scope_node_id,
                min_level=min_level,
                max_level=max_level,
                context_chunks=0,
                expand=expand,
                max_chars=10_000_000,
                include_hierarchy=include_hierarchy,
                gateway=gateway,
                backend=store,
                options=effective,
            )
            fallback["mode"] = mode
            if fallback.get("error"):
                return fallback
            if gateway is None:
                rerank_result = {
                    "results": [],
                    "usage": {},
                    "cache_hit": False,
                    "model": "",
                    "fallback": True,
                    "warning": (
                        "重排需要可用的模型网关，已回退为 hybrid"
                    ),
                }
            else:
                documents = [
                    "%s\n%s"
                    % (
                        hit.get("location", {}).get("breadcrumb", ""),
                        str(hit.get("chunk", {}).get("text") or "")[:6000],
                    )
                    for hit in fallback.get("hits") or []
                ]
                rerank_result = rerank_documents(
                    query,
                    documents,
                    gateway=gateway,
                )
            reranked = _rerank_response(
                fallback,
                rerank_result,
                top_k=top_k,
                max_chars=max_chars,
                max_per_node=effective.max_per_node,
                started=started,
            )
            reranked["query"] = query
            reranked["mode"] = mode
            reranked["warnings"] = (
                list(fallback.get("warnings") or [])
                + list(response.get("warnings") or [])
            )
            if rerank_result.get("warning"):
                reranked["warnings"].append(
                    str(rerank_result["warning"])
                )
            return reranked
        if mode in {"route_hybrid", "route_only"}:
            if gateway is None or len(book_ids or []) != 1:
                response["warnings"].append(
                    "目录路由需要单一书籍和可用模型，已回退为 hybrid"
                )
                fallback = search(
                    db,
                    query,
                    top_k=top_k,
                    mode="hybrid",
                    book_ids=book_ids,
                    scope_node_id=scope_node_id,
                    min_level=min_level,
                    max_level=max_level,
                    context_chunks=context_chunks,
                    expand=expand,
                    max_chars=max_chars,
                    include_hierarchy=include_hierarchy,
                    gateway=gateway,
                    backend=store,
                    options=effective,
                )
                fallback["mode"] = mode
                fallback["mode_resolved"] = "hybrid"
                fallback.setdefault("warnings", []).extend(response["warnings"])
                return fallback
            from .router import route

            routed = route(
                query,
                str(book_ids[0]),
                backend=store,
                gateway=gateway,
                config=gateway.config,
                k=max(1, int(effective.route_k)),
            )
            threshold = float(
                getattr(gateway.config, "router_min_confidence", 0.0)
            )
            if not routed.nodes or routed.confidence < threshold:
                response["warnings"].extend(routed.warnings)
                response["warnings"].append(
                    "路由为空或置信度不足，已回退为 hybrid"
                )
                fallback = search(
                    db,
                    query,
                    top_k=top_k,
                    mode="hybrid",
                    book_ids=book_ids,
                    scope_node_id=scope_node_id,
                    min_level=min_level,
                    max_level=max_level,
                    context_chunks=context_chunks,
                    expand=expand,
                    max_chars=max_chars,
                    include_hierarchy=include_hierarchy,
                    gateway=gateway,
                    backend=store,
                    options=effective,
                )
                fallback["mode"] = mode
                fallback["mode_resolved"] = "hybrid"
                fallback["route"] = routed.to_dict()
                fallback.setdefault("warnings", []).extend(response["warnings"])
                return fallback
            all_nodes = store.get_all_nodes(book_ids)
            routed_nodes, dropped_nested = _drop_nested_routed_nodes(
                routed.nodes,
                all_nodes,
            )
            route_payload = routed.to_dict()
            route_payload["dropped_nested_nodes"] = dropped_nested
            common = dict(
                db=db,
                query=query,
                top_k=max(top_k * 2, 10),
                mode="hybrid",
                book_ids=book_ids,
                min_level=min_level,
                max_level=max_level,
                context_chunks=context_chunks,
                expand=expand,
                max_chars=1000000,
                include_hierarchy=include_hierarchy,
                gateway=gateway,
                backend=store,
                options=effective,
            )
            global_result = (
                search(scope_node_id=scope_node_id, **common)
                if mode == "route_hybrid"
                else None
            )
            scoped_results = [
                search(scope_node_id=node["node_id"], **common)
                for node in routed_nodes
            ]
            if mode == "route_only" and not any(
                result.get("hits") for result in scoped_results
            ):
                fallback = search(
                    scope_node_id=scope_node_id,
                    **{**common, "max_chars": max_chars, "top_k": top_k},
                )
                fallback["mode"] = mode
                fallback["mode_resolved"] = "hybrid"
                fallback["route"] = route_payload
                fallback["warnings"] = response["warnings"] + routed.warnings
                fallback["warnings"].append("路由子树没有命中，已回退为 hybrid")
                return fallback
            merged = _merge_route_results(
                response=response,
                global_result=global_result,
                scoped_results=scoped_results,
                route_result=route_payload,
                mode=mode,
                top_k=top_k,
                max_per_node=effective.max_per_node,
                max_chars=max_chars,
                rrf_k=effective.rrf_k,
            )
            merged["warnings"].extend(routed.warnings)
            merged["took_ms"] = int((time.monotonic() - started) * 1000)
            return merged
        model = str(
            getattr(getattr(gateway, "config", None), "embedding_model", "") or ""
        )
        filters = _filters(
            book_ids=book_ids,
            scope_node_id=scope_node_id,
            min_level=min_level,
            max_level=max_level,
            model=model,
            title_weight=effective.title_boost,
            body_weight=effective.body_weight,
        )
        filters["bm25_variant"] = effective.bm25_variant
        query_input = QueryInput(text=query, tokens=tuple(query_tokens))
        has_vectors = bool(model) and store.has_vectors(model, book_ids)
        query_vector: Optional[List[float]] = None
        vector_error: Optional[str] = None
        if mode in {"vector", "hybrid", "hybrid_hier"}:
            if gateway is None or not getattr(gateway, "embedding_available", False):
                vector_error = (
                    "查询向量不可用：缺少可用的 Embedding 网关；"
                    "请通过 --config 传入包含 Embedding 配置的 JSON 文件"
                )
            elif not has_vectors:
                vector_error = "索引中没有可用的块向量"
            else:
                query_vector = _query_vector(gateway, query)
                if query_vector is None:
                    vector_error = "查询向量化失败"
        if mode == "vector" and vector_error:
            response["error"] = vector_error
            return response
        if mode == "hybrid" and vector_error:
            response["warnings"].append(vector_error + "，已降级为 bm25")
            effective_mode = "bm25"
        elif (
            mode == "hybrid_hier"
            and vector_error
            and effective.section_weight > 0
        ):
            response["warnings"].append(
                vector_error + "，已降级为 bm25 + 章节信号"
            )
            effective_mode = "bm25_hier"
        elif mode == "hybrid_hier" and vector_error:
            response["warnings"].append(vector_error + "，已降级为 bm25")
            effective_mode = "bm25"
        else:
            effective_mode = mode

        size = max(100, top_k * 30)
        bm25_hits: List[RecallHit] = []
        vector_hits: List[RecallHit] = []
        node_hits: List[RecallHit] = []
        use_node_hits = (
            effective.section_weight > 0
            and effective.section_mode in {"rank", "confidence"}
        )
        if effective_mode != "vector":
            bm25_hits = store.bm25_chunks(query_input, filters, size)
        if effective_mode in {"vector", "hybrid", "hybrid_hier"} and query_vector:
            vector_hits = store.vector_chunks(query_vector, filters, size)
        if effective_mode in {"hybrid_hier", "bm25_hier"} and use_node_hits:
            node_hits = store.bm25_nodes(query_input, filters, size)

        bm25_ranks = _rank_map(bm25_hits)
        vector_ranks = _rank_map(vector_hits)
        node_ranks = _rank_map(node_hits)
        candidate_ids = set(bm25_ranks) | set(vector_ranks)
        if effective_mode in {"hybrid_hier", "bm25_hier"} and use_node_hits:
            for node_id in list(node_ranks)[:50]:
                subtree_chunks = store.get_section_chunks(
                    node_id,
                    include_descendants=True,
                )
                candidate_ids.update(
                    chunk["chunk_id"]
                    for chunk in subtree_chunks[:20]
                )
        if not candidate_ids:
            return response

        chunk_map = store.get_chunks(list(candidate_ids))
        node_ids = [chunk["node_id"] for chunk in chunk_map.values()]
        local_nodes = store.get_nodes(node_ids)
        all_nodes = store.get_all_nodes(book_ids)
        book_map = store.get_books(
            list({chunk["book_id"] for chunk in chunk_map.values()})
        )
        confidence_ok = True
        if (
            effective.section_mode == "confidence"
            and len(node_hits) > 1
            and float(node_hits[1].score or 0.0) > 0
        ):
            confidence_ok = (
                float(node_hits[0].score or 0.0)
                / float(node_hits[1].score)
                >= effective.section_confidence
            )
        evidence_ranks: Dict[str, int] = {}
        evidence_top_nodes = set()
        if effective.section_mode in {
            "evidence_best",
            "evidence_top2",
            "evidence_topk",
        }:
            evidence_nodes = _evidence_node_ranks(
                bm25_ranks,
                vector_ranks,
                chunk_map,
                rrf_k=effective.rrf_k,
                aggregate=(
                    "best"
                    if effective.section_mode == "evidence_best"
                    else "top2"
                ),
            )
            evidence_ranks = {
                node_id: rank
                for rank, node_id in enumerate(evidence_nodes, 1)
            }
            if effective.section_mode == "evidence_topk":
                evidence_top_nodes = set(
                    evidence_nodes[: max(1, effective.section_top_k)]
                )
        scored: List[Dict[str, Any]] = []
        bm25_scores = {hit.item_id: hit.score for hit in bm25_hits}
        vector_scores = {hit.item_id: hit.score for hit in vector_hits}
        for chunk_id in candidate_ids:
            chunk = chunk_map.get(chunk_id)
            node = local_nodes.get(chunk["node_id"]) if chunk is not None else None
            if chunk is None or node is None:
                continue
            ranks: Dict[str, int] = {}
            if chunk_id in bm25_ranks:
                ranks["bm25"] = bm25_ranks[chunk_id]
            if chunk_id in vector_ranks:
                ranks["vector"] = vector_ranks[chunk_id]
            section_rank = None
            if node_ranks and confidence_ok:
                if effective.section_scope == "self":
                    section_rank = node_ranks.get(chunk["node_id"])
                elif effective.section_scope != "ancestor_decay":
                    section_rank = _best_ancestor_rank(
                        chunk["node_id"],
                        all_nodes,
                        node_ranks,
                    )
                else:
                    section_rank = node_ranks.get(chunk["node_id"])
            if effective.section_mode in {
                "evidence_best",
                "evidence_top2",
                "evidence_topk",
            }:
                section_rank = evidence_ranks.get(chunk["node_id"])
            if section_rank is not None:
                ranks["section"] = section_rank
            parent_rank = None
            if (
                node_ranks
                and confidence_ok
                and effective.section_scope == "ancestor_decay"
            ):
                parent_rank = _best_parent_rank(
                    chunk["node_id"],
                    all_nodes,
                    node_ranks,
                )
                if parent_rank is not None:
                    ranks["section_parent"] = parent_rank
            if effective_mode == "bm25":
                score = bm25_scores.get(chunk_id, 0.0)
            elif effective_mode == "vector":
                score = vector_scores.get(chunk_id, 0.0)
            else:
                score = sum(
                    (
                        effective.section_weight
                        if signal == "section"
                        else (
                            effective.section_weight * effective.ancestor_decay
                            if signal == "section_parent"
                            else 1.0
                        )
                    )
                    / (effective.rrf_k + rank)
                    for signal, rank in ranks.items()
                )
                if (
                    effective.section_mode == "evidence_topk"
                    and chunk["node_id"] in evidence_top_nodes
                ):
                    score += 10.0 + effective.section_weight
            if not ranks and effective_mode not in {"hybrid_hier", "bm25_hier"}:
                continue
            scored.append(
                {
                    "chunk": chunk,
                    "node": node,
                    "score": float(score),
                    "ranks": ranks,
                }
            )
        scored.sort(key=lambda item: (-item["score"], item["chunk"]["chunk_id"]))

        per_node: Dict[str, int] = {}
        selected = []
        for item in scored:
            node_id = item["node"]["node_id"]
            if per_node.get(node_id, 0) >= effective.max_per_node:
                continue
            per_node[node_id] = per_node.get(node_id, 0) + 1
            selected.append(item)
            if len(selected) >= top_k:
                break

        remaining = max(0, int(max_chars))
        terms = unique_query_terms(query)
        for item in selected:
            chunk = item["chunk"]
            node = item["node"]
            before: List[str] = []
            after: List[str] = []
            text = chunk["text"]
            page_start = chunk["page_start"]
            page_end = chunk["page_end"]
            if expand == "section":
                section_chunks = store.get_section_chunks(node["node_id"])
                text = "\n\n".join(value["text"] for value in section_chunks)
                pages = [
                    page
                    for value in section_chunks
                    for page in (value["page_start"], value["page_end"])
                    if page is not None
                ]
                page_start = min(pages) if pages else node["page_start"]
                page_end = max(pages) if pages else node["page_end"]
            else:
                neighbors = store.get_chunk_neighbors(chunk["chunk_id"], context_chunks)
                before = [value["text"] for value in neighbors["before"]]
                after = [value["text"] for value in neighbors["after"]]
            content_length = len(text) + sum(len(value) for value in before + after)
            if content_length > remaining:
                text = text[:remaining]
                before = []
                after = []
                content_length = len(text)
                response["truncated"] = True
            remaining -= content_length
            if not text and response["hits"]:
                response["truncated"] = True
                break
            response["hits"].append(
                {
                    "rank": len(response["hits"]) + 1,
                    "score": round(float(item["score"]), 6),
                    "book": _book_summary(node, book_map),
                    "chunk": {
                        "chunk_id": chunk["chunk_id"],
                        "text": text,
                        "page_start": page_start,
                        "page_end": page_end,
                    },
                    "location": {
                        "node_id": node["node_id"],
                        "title": node["title"],
                        "level": node["level"],
                        "path": node["path"],
                        "breadcrumb": " > ".join(node["path"]),
                        "page_range": [node["page_start"], node["page_end"]],
                        "printed_page": node["printed_page"],
                    },
                    "hierarchy": (
                        _node_hierarchy(store, node)
                        if include_hierarchy
                        else {}
                    ),
                    "context": {"before": before, "after": after},
                    "match": {"ranks": item["ranks"], "terms": terms},
                }
            )
            if remaining <= 0:
                response["truncated"] = True
                break
        response["took_ms"] = int((time.monotonic() - started) * 1000)
        return response
    except Exception as exc:
        return {
            **_empty_response(query, mode, started),
            "error": str(exc),
        }
    finally:
        _close_backend(store, owned)


def get_toc(
    db: str,
    book_id: str,
    *,
    node_id: Optional[str] = None,
    max_depth: Optional[int] = None,
    backend: Optional[RetrievalBackend] = None,
) -> Dict[str, Any]:
    """Return a book TOC or a subtree through the selected backend."""
    store, owned = _get_backend(db, backend)
    try:
        return store.get_toc(book_id, node_id=node_id, max_depth=max_depth)
    finally:
        _close_backend(store, owned)


def read_section(
    db: str,
    node_id: str,
    *,
    include_descendants: bool = False,
    max_chars: int = 12000,
    backend: Optional[RetrievalBackend] = None,
) -> Dict[str, Any]:
    """Read one section, optionally including descendant sections."""
    store, owned = _get_backend(db, backend)
    try:
        node = store.get_node(node_id)
        if node is None:
            raise ValueError("未找到节点：%s" % node_id)
        chunks = store.get_section_chunks(
            node_id,
            include_descendants=include_descendants,
        )
        parts: List[str] = []
        remaining = max(0, int(max_chars))
        truncated = False
        output_chunks: List[Dict[str, Any]] = []
        for chunk in chunks:
            label = (
                "[PDF 页 %s]" % chunk["page_start"]
                if chunk["page_start"] is not None
                else ""
            )
            piece = (label + "\n" if label else "") + chunk["text"]
            if len(piece) > remaining:
                piece = piece[:remaining]
                truncated = True
            if piece:
                parts.append(piece)
                remaining -= len(piece)
            output_chunks.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "node_id": chunk["node_id"],
                    "page_start": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "text": piece,
                }
            )
            if remaining <= 0:
                truncated = True
                break
        return {
            "node": {
                "node_id": node["node_id"],
                "book_id": node["book_id"],
                "title": node["title"],
                "level": node["level"],
                "path": node["path"],
                "breadcrumb": " > ".join(node["path"]),
                "page_start": node["page_start"],
                "page_end": node["page_end"],
                "printed_page": node["printed_page"],
            },
            "text": "\n\n".join(parts),
            "chunks": output_chunks,
            "truncated": truncated,
        }
    finally:
        _close_backend(store, owned)
