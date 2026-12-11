"""Zero-shot LLM-assisted routing over compact book tables of contents."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..config import Config
from ..similarity import normalize_title
from .backend import RetrievalBackend

PROMPT_VERSION = "p3c-router-v2"
LEGACY_PROMPT_VERSION = "p3c-router-v1"
ROUTER_MAX_K = 5


@dataclass
class RouteResult:
    """One constrained routing result."""

    nodes: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    toc_chars: int = 0
    toc_tokens: int = 0
    two_stage: bool = False
    invalid_ids: List[str] = field(default_factory=list)
    corrected_ids: List[Dict[str, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": self.nodes,
            "confidence": self.confidence,
            "toc_chars": self.toc_chars,
            "toc_tokens": self.toc_tokens,
            "two_stage": self.two_stage,
            "invalid_ids": self.invalid_ids,
            "corrected_ids": self.corrected_ids,
            "warnings": self.warnings,
        }


def estimate_tokens(text: str) -> int:
    """Cheap deterministic token estimate for routing budgets."""
    return int(math.ceil(len(text) / 2.0))


def compact_toc(
    backend: RetrievalBackend,
    book_id: str,
    *,
    node_id: Optional[str] = None,
    max_level: Optional[int] = None,
    outline: bool = False,
    relative_level: bool = False,
    include_child_count: bool = False,
) -> str:
    """Render ``node_id | indented path | pages`` without body evidence."""
    nodes = backend.get_all_nodes([book_id])
    if node_id:
        root = nodes.get(node_id)
        if root is None:
            return ""
        selected = {
            key: value
            for key, value in nodes.items()
            if _is_in_subtree(key, node_id, nodes)
        }
    else:
        selected = nodes
    lines = []
    root_level = (
        int(nodes[node_id].get("level") or 1)
        if node_id and node_id in nodes
        else 1
    )
    children: Dict[str, int] = {}
    if include_child_count:
        for value in nodes.values():
            parent_id = value.get("parent_id")
            if parent_id:
                children[str(parent_id)] = (
                    children.get(str(parent_id), 0) + 1
                )
    for value in sorted(
        selected.values(),
        key=lambda item: (
            int(item.get("seq") or 0),
            str(item.get("node_id")),
        ),
    ):
        level = int(value.get("level") or 1)
        depth_level = (
            level - root_level + 1 if relative_level else level
        )
        if max_level is not None and depth_level > max_level:
            continue
        path = " > ".join(str(part) for part in value.get("path", []))
        if outline:
            indent_level = (
                level - root_level if relative_level else level
            )
            title = str(value.get("title") or path)
            suffix = ""
            if include_child_count:
                suffix = " | children=%d" % children.get(
                    str(value["node_id"]),
                    0,
                )
            lines.append(
                "%s | %s%s | %s-%s%s"
                % (
                    value["node_id"],
                    "  " * max(0, indent_level - 1),
                    title,
                    value.get("page_start"),
                    value.get("page_end"),
                    suffix,
                )
            )
        else:
            lines.append(
                "%s | %s%s | %s-%s"
                % (
                    value["node_id"],
                    "  " * max(0, level - 1),
                    path,
                    value.get("page_start"),
                    value.get("page_end"),
                )
            )
    return "\n".join(lines)


def _is_in_subtree(
    node_id: str,
    root_id: str,
    nodes: Mapping[str, Mapping[str, Any]],
) -> bool:
    current: Optional[str] = node_id
    seen = set()
    while current and current not in seen:
        if current == root_id:
            return True
        seen.add(current)
        node = nodes.get(current)
        current = str(node.get("parent_id")) if node and node.get("parent_id") else None
    return False


def _routing_toc(
    backend: RetrievalBackend,
    book_id: str,
    max_chars: int,
) -> Tuple[str, int]:
    """Choose the deepest TOC rendering that fits the router budget."""
    for max_level in (2, 1):
        compact = compact_toc(backend, book_id, max_level=max_level)
        if len(compact) <= max_chars:
            return compact, max_level
    lines = compact_toc(backend, book_id, max_level=1).splitlines()
    kept = []
    used = 0
    for line in lines:
        extra = len(line) + (1 if kept else 0)
        if used + extra > max_chars:
            break
        kept.append(line)
        used += extra
    return "\n".join(kept), 1


def toc_fingerprint(compact: str) -> str:
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def _prompt(
    question: str,
    compact: str,
    k: int,
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "你是书籍目录路由器。只能从给定目录中选择最可能回答问题的节点。"
                "不要猜测不存在的 node_id。只输出 JSON："
                "{\"nodes\":[{\"node_id\":\"...\",\"reason\":\"...\"}],"
                "\"confidence\":0到1}。最多选择 %d 个节点。" % k
            ),
        },
        {
            "role": "user",
            "content": "问题：%s\n\n目录：\n%s" % (question, compact),
        },
    ]


class RouterCache:
    """Persist only successfully parsed routing responses."""

    def __init__(self, directory: str):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def key(
        self,
        model: str,
        question: str,
        fingerprint: str,
        prompt_version: str = PROMPT_VERSION,
    ) -> str:
        value = json.dumps(
            [model, prompt_version, question, fingerprint],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        path = self.directory / (key + ".json")
        if not path.exists():
            return None
        try:
            parsed = json.loads(path.read_text(encoding="utf-8")).get("parsed")
        except (OSError, ValueError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def put(self, key: str, parsed: Any) -> None:
        if not isinstance(parsed, dict):
            return
        path = self.directory / (key + ".json")
        path.write_text(
            json.dumps({"parsed": parsed}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def cached_route_parsed(
    cache: RouterCache,
    *,
    model: str,
    question: str,
    compact: str,
) -> Optional[Dict[str, Any]]:
    """Read the canonical k5 entry or the legacy v1:k5 entry."""
    fingerprint = toc_fingerprint(compact)
    parsed = cache.get(cache.key(model, question, fingerprint))
    if parsed is not None:
        return parsed
    legacy_key = cache.key(
        model,
        question,
        fingerprint,
        prompt_version="%s:k%d"
        % (LEGACY_PROMPT_VERSION, ROUTER_MAX_K),
    )
    return cache.get(legacy_key)


def _constrain_nodes(
    parsed: Any,
    *,
    nodes: Mapping[str, Mapping[str, Any]],
    k: int,
) -> Tuple[List[Dict[str, Any]], List[str], List[Dict[str, str]]]:
    rows = parsed.get("nodes") if isinstance(parsed, dict) else None
    if not isinstance(rows, list):
        return [], [], []
    titles: Dict[str, List[Mapping[str, Any]]] = {}
    for node in nodes.values():
        title = normalize_title(str(node.get("title") or ""))
        if title:
            titles.setdefault(title, []).append(node)
    by_title = {
        title: values[0]
        for title, values in titles.items()
        if len(values) == 1
    }
    valid = []
    invalid = []
    corrected = []
    seen = set()
    for row in rows:
        if isinstance(row, str):
            candidate = row
            reason = ""
        elif isinstance(row, dict):
            candidate = str(row.get("node_id") or "").strip()
            reason = str(row.get("reason") or "")[:160]
        else:
            continue
        node = nodes.get(candidate)
        if node is None:
            node = by_title.get(normalize_title(candidate))
            if node is not None:
                corrected.append(
                    {"from": candidate, "to": str(node["node_id"])}
                )
        if node is None:
            invalid.append(candidate)
            continue
        node_id = str(node["node_id"])
        if node_id in seen:
            continue
        seen.add(node_id)
        valid.append({"node_id": node_id, "reason": reason})
        if len(valid) >= k:
            break
    return valid, invalid, corrected


def _cached_call(
    *,
    gateway: Any,
    model: str,
    question: str,
    compact: str,
    cache: RouterCache,
) -> Any:
    parsed = cached_route_parsed(
        cache,
        model=model,
        question=question,
        compact=compact,
    )
    if parsed is not None:
        return parsed
    parsed = gateway._chat_json(
        _prompt(question, compact, ROUTER_MAX_K),
        model,
        "目录路由",
    )
    if isinstance(parsed, dict):
        cache.put(
            cache.key(
                model,
                question,
                toc_fingerprint(compact),
            ),
            parsed,
        )
    return parsed


def route(
    question: str,
    book_id: str,
    *,
    backend: RetrievalBackend,
    gateway: Any,
    config: Config,
    k: int = 3,
) -> RouteResult:
    """Route a question to legal TOC nodes with two-stage long-TOC support."""
    nodes = backend.get_all_nodes([book_id])
    compact = compact_toc(backend, book_id)
    requested_k = max(1, min(ROUTER_MAX_K, int(k)))
    result = RouteResult(
        toc_chars=len(compact),
        toc_tokens=estimate_tokens(compact),
    )
    if not compact or gateway is None:
        result.warnings.append("目录为空或模型不可用")
        return result
    cache = RouterCache(config.router_cache_dir)
    model = config.llm_model
    if len(compact) <= config.router_max_toc_chars:
        first = _cached_call(
            gateway=gateway,
            model=model,
            question=question,
            compact=compact,
            cache=cache,
        )
        if not isinstance(first, dict):
            result.warnings.append("路由调用失败或返回无法解析")
            return result
        selected, invalid, corrected = _constrain_nodes(
            first,
            nodes=nodes,
            k=ROUTER_MAX_K,
        )
        result.invalid_ids.extend(invalid)
        result.corrected_ids.extend(corrected)
        try:
            result.confidence = max(
                0.0,
                min(1.0, float(first.get("confidence") or 0.0)),
            )
        except (TypeError, ValueError):
            result.confidence = 0.0
        result.nodes = selected[:requested_k]
        if not result.nodes:
            result.warnings.append("路由结果全部非法，已回退全书检索")
        return result

    result.two_stage = True
    initial, initial_level = _routing_toc(
        backend,
        book_id,
        config.router_max_toc_chars,
    )
    if not initial:
        result.warnings.append("两级路由的顶层目录为空")
        return result
    if initial_level == 1:
        result.warnings.append("两级路由目录过长，第一阶段仅使用一级分支")
    first = _cached_call(
        gateway=gateway,
        model=model,
        question=question,
        compact=initial,
        cache=cache,
    )
    if not isinstance(first, dict):
        result.warnings.append("两级路由第一阶段失败")
        return result
    branch_nodes, invalid, corrected = _constrain_nodes(
        first,
        nodes=nodes,
        k=ROUTER_MAX_K,
    )
    result.invalid_ids.extend(invalid)
    result.corrected_ids.extend(corrected)
    subtrees = [
        compact_toc(backend, book_id, node_id=item["node_id"])
        for item in branch_nodes
    ]
    branch_ids = [item["node_id"] for item in branch_nodes]
    allowed_nodes = {
        node_id: node
        for node_id, node in nodes.items()
        if any(
            _is_in_subtree(node_id, branch_id, nodes)
            for branch_id in branch_ids
        )
    }
    second_text = "\n".join(item for item in subtrees if item)
    if len(second_text) > config.router_max_toc_chars:
        second_text = second_text[: config.router_max_toc_chars]
        result.warnings.append("两级路由第二阶段目录超过上限，已截断")
    second = _cached_call(
        gateway=gateway,
        model=model,
        question=question,
        compact=second_text,
        cache=cache,
    )
    if not isinstance(second, dict):
        result.nodes = branch_nodes[:requested_k]
        try:
            result.confidence = max(
                0.0,
                min(1.0, float(first.get("confidence") or 0.0)),
            )
        except (TypeError, ValueError):
            result.confidence = 0.0
        result.warnings.append(
            "两级路由第二阶段失败，已回退第一阶段分支"
        )
        return result
    selected, invalid, corrected = _constrain_nodes(
        second,
        nodes=allowed_nodes,
        k=ROUTER_MAX_K,
    )
    result.invalid_ids.extend(invalid)
    result.corrected_ids.extend(corrected)
    try:
        result.confidence = max(
            0.0,
            min(1.0, float(second.get("confidence") or 0.0)),
        )
    except (TypeError, ValueError):
        result.confidence = 0.0
    result.nodes = selected[:requested_k]
    if not result.nodes:
        result.nodes = branch_nodes[:requested_k]
        try:
            result.confidence = max(
                0.0,
                min(1.0, float(first.get("confidence") or 0.0)),
            )
        except (TypeError, ValueError):
            result.confidence = 0.0
        result.warnings.append(
            "两级路由第二阶段无合法节点，已回退第一阶段分支"
        )
    return result
