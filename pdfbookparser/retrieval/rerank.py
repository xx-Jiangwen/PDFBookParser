"""DashScope text-rerank adapter with persistent successful-response caching."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..config import Config

RERANK_INSTRUCT = (
    "Given a book-search query, retrieve relevant passages that answer the query."
)
_CACHE_LOCK = threading.Lock()


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def rerank_url(config: Config) -> str:
    """Derive the DashScope text-rerank endpoint from the compatible chat URL."""
    base = (config.llm_base_url or "").rstrip("/")
    if base.endswith("/services/rerank/text-rerank/text-rerank"):
        return base
    marker = "/compatible-mode/"
    if marker in base:
        root = base.split(marker, 1)[0]
    elif base.endswith("/api/v1"):
        root = base[: -len("/api/v1")]
    elif base.endswith("/v1"):
        root = base[: -len("/v1")]
    else:
        root = base
    return root + "/api/v1/services/rerank/text-rerank/text-rerank"


def _cache_key(
    model: str,
    query: str,
    documents: Sequence[str],
    instruct: str,
) -> str:
    payload = {
        "model": model,
        "query": query,
        "documents": list(documents),
        "instruct": instruct,
    }
    return _sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True)
    )


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
            )
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _record(
    gateway: Any,
    *,
    query: str,
    documents: Sequence[str],
    model: str,
    response: Any = None,
    parsed: Any = None,
    usage: Optional[Mapping[str, Any]] = None,
    error: Optional[str] = None,
    cache_hit: bool = False,
) -> None:
    calls = getattr(gateway, "calls", None)
    if isinstance(calls, dict) and not cache_hit:
        calls["rerank"] = int(calls.get("rerank", 0)) + 1
    records = getattr(gateway, "call_records", None)
    if not isinstance(records, list):
        return
    records.append(
        {
            "time": datetime.now(timezone.utc).isoformat(),
            "channel": "rerank",
            "purpose": "DashScope 文本重排",
            "model": model,
            "query": query,
            "documents": list(documents),
            "response": response,
            "parsed": parsed,
            "usage": dict(usage or {}),
            "cache_hit": cache_hit,
            **({"error": error} if error else {}),
        }
    )


def rerank_documents(
    query: str,
    documents: Sequence[str],
    *,
    gateway: Any,
    cache_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Return ranked document indexes; failures are warnings rather than errors."""
    config = getattr(gateway, "config", None)
    if not isinstance(config, Config) or not config.rerank_model:
        return {
            "results": [],
            "usage": {},
            "cache_hit": False,
            "model": "",
            "fallback": True,
            "warning": "未配置 rerank_model，重排回退为 hybrid",
        }
    if not documents:
        return {
            "results": [],
            "usage": {},
            "cache_hit": False,
            "model": config.rerank_model,
            "fallback": False,
            "warning": None,
        }
    key = _cache_key(
        config.rerank_model,
        query,
        documents,
        RERANK_INSTRUCT,
    )
    directory = Path(cache_dir or config.rerank_cache_dir)
    path = directory / (key + ".json")
    if path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            results = cached.get("results")
            if isinstance(results, list) and results:
                usage = cached.get("usage") or {}
                _record(
                    gateway,
                    query=query,
                    documents=documents,
                    model=config.rerank_model,
                    response=None,
                    parsed=results,
                    usage=usage,
                    cache_hit=True,
                )
                return {
                    "results": results,
                    "usage": usage,
                    "cache_hit": True,
                    "model": config.rerank_model,
                    "fallback": False,
                    "warning": None,
                }
        except (OSError, ValueError):
            pass

    payload = {
        "model": config.rerank_model,
        "input": {
            "query": query,
            "documents": list(documents),
        },
        "parameters": {
            "instruct": RERANK_INSTRUCT,
            "return_documents": False,
        },
    }
    post = getattr(gateway, "_post", None)
    if not callable(post):
        warning = "模型网关不支持 DashScope 重排，已回退为 hybrid"
        _record(
            gateway,
            query=query,
            documents=documents,
            model=config.rerank_model,
            error=warning,
        )
        return {
            "results": [],
            "usage": {},
            "cache_hit": False,
            "model": config.rerank_model,
            "fallback": True,
            "warning": warning,
        }
    try:
        response = post(rerank_url(config), payload)
        output = response.get("output") or {}
        raw_results = output.get("results") or response.get("results") or []
        results: List[Dict[str, Any]] = []
        count = len(documents)
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            try:
                index = int(item.get("index"))
                score = float(item.get("relevance_score"))
            except (TypeError, ValueError):
                continue
            if 0 <= index < count:
                results.append(
                    {
                        "index": index,
                        "relevance_score": score,
                    }
                )
        if not results:
            raise ValueError("重排响应缺少有效 results")
        results.sort(
            key=lambda item: (
                -float(item["relevance_score"]),
                int(item["index"]),
            )
        )
        usage = response.get("usage") or {}
        with _CACHE_LOCK:
            _write_json_atomic(
                path,
                {
                    "model": config.rerank_model,
                    "query": query,
                    "documents": list(documents),
                    "results": results,
                    "usage": usage,
                },
            )
        _record(
            gateway,
            query=query,
            documents=documents,
            model=config.rerank_model,
            response=response,
            parsed=results,
            usage=usage,
        )
        return {
            "results": results,
            "usage": usage,
            "cache_hit": False,
            "model": config.rerank_model,
            "fallback": False,
            "warning": None,
        }
    except Exception as exc:
        secret = str(getattr(config, "llm_api_key", "") or "")
        detail = str(exc)
        if secret:
            detail = detail.replace(secret, "[REDACTED]")
        warning = "DashScope 重排失败，已回退为 hybrid：%s" % detail
        _record(
            gateway,
            query=query,
            documents=documents,
            model=config.rerank_model,
            error=detail,
        )
        return {
            "results": [],
            "usage": {},
            "cache_hit": False,
            "model": config.rerank_model,
            "fallback": True,
            "warning": warning,
        }


def probe_rerank(
    gateway: Any,
    *,
    cache_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one real small rerank request to verify endpoint and model access."""
    result = rerank_documents(
        "牛顿第二定律与加速度有什么关系？",
        [
            "牛顿第二定律说明合外力等于质量乘加速度。",
            "光合作用把光能转化为化学能。",
        ],
        gateway=gateway,
        cache_dir=cache_dir,
    )
    return {
        "model": result.get("model"),
        "supported": not bool(result.get("fallback")),
        "cache_hit": bool(result.get("cache_hit")),
        "results": result.get("results") or [],
        "usage": result.get("usage") or {},
        "warning": result.get("warning"),
    }
