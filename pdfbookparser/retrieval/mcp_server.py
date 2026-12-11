"""Minimal stdio MCP server exposing the retrieval library."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any, Dict, Optional

from ..config import Config
from ..llm import ModelGateway
from .backend import RetrievalBackend, select_backend
from .search import get_toc, list_books, read_section, search
from .store import DEFAULT_DB

_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
_LOG = logging.getLogger("pdfbookparser.retrieval.mcp")


def _tool(name: str, description: str, properties: Dict[str, Any], required: list) -> Dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


TOOLS = [
    _tool(
        "list_books",
        "何时用：需要先确认索引中有哪些书以及 book_id 时。参数：无。",
        {},
        [],
    ),
    _tool(
        "get_toc",
        "何时用：开始检索或阅读前，先查看目录并决定要读哪一节。参数：book_id 必填；node_id 可查看子树；max_depth 可限制深度。",
        {
            "book_id": {"type": "string", "description": "书籍 ID"},
            "node_id": {"type": "string", "description": "可选子树根节点 ID"},
            "max_depth": {"type": "integer", "minimum": 0, "description": "最大返回深度"},
        },
        ["book_id"],
    ),
    _tool(
        "search",
        "何时用：查找正文并从结构和页码定位内容。参数：query 为查询；book_id 限制书；scope_node_id 限制子树；top_k 控制结果数；mode 选择检索模式；expand 选择块或整节。",
        {
            "query": {"type": "string", "minLength": 1},
            "book_id": {"type": "string"},
            "scope_node_id": {"type": "string"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 50},
            "mode": {
                "type": "string",
                "enum": [
                    "bm25",
                    "vector",
                    "hybrid",
                    "hybrid_hier",
                    "hybrid_rerank",
                    "route_hybrid",
                    "route_only",
                ],
            },
            "expand": {"type": "string", "enum": ["chunk", "section"]},
        },
        ["query"],
    ),
    _tool(
        "read_section",
        "何时用：已从目录或检索结果确定 node_id，需要读取该节正文时。参数：node_id 必填；include_descendants 是否包含子节；max_chars 限制字符数。",
        {
            "node_id": {"type": "string"},
            "include_descendants": {"type": "boolean"},
            "max_chars": {"type": "integer", "minimum": 1},
        },
        ["node_id"],
    ),
    _tool(
        "route_toc",
        "何时用：不确定应该查看哪些章节时，让目录路由器从紧凑目录中选出候选 node_id；调用方仍需自行检索和阅读。",
        {
            "question": {"type": "string", "minLength": 1},
            "book_id": {"type": "string"},
            "k": {"type": "integer", "minimum": 1, "maximum": 10},
        },
        ["question", "book_id"],
    ),
]


def _tool_error(message: str) -> Dict[str, Any]:
    payload = {"error": message}
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        "structuredContent": payload,
        "isError": True,
    }


def _tool_result(payload: Any) -> Dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, ensure_ascii=False),
            }
        ],
        "structuredContent": payload,
    }


def _require_string(arguments: Dict[str, Any], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("%s 必须是非空字符串" % key)
    return value.strip()


def _call_tool(
    name: str,
    arguments: Dict[str, Any],
    *,
    db: str,
    gateway: Optional[ModelGateway],
    backend: Optional[RetrievalBackend],
    backend_warning: Optional[str],
) -> Dict[str, Any]:
    try:
        if name == "list_books":
            return _tool_result({
                "books": list_books(db, backend=backend),
                "warnings": [backend_warning] if backend_warning else [],
            })
        if name == "get_toc":
            result = get_toc(
                    db,
                    _require_string(arguments, "book_id"),
                    node_id=arguments.get("node_id"),
                    max_depth=arguments.get("max_depth"),
                    backend=backend,
                )
            if backend_warning:
                result["warnings"] = [backend_warning]
            return _tool_result(result)
        if name == "search":
            query = _require_string(arguments, "query")
            book_id = arguments.get("book_id")
            top_k = int(arguments.get("top_k", 5))
            if top_k < 1 or top_k > 50:
                raise ValueError("top_k 必须在 1–50 之间")
            result = search(
                db,
                query,
                top_k=top_k,
                mode=str(
                    arguments.get("mode")
                    or (
                        gateway.config.retrieval_default_mode
                        if gateway is not None
                        else "hybrid"
                    )
                ),
                book_ids=[book_id] if book_id else None,
                scope_node_id=arguments.get("scope_node_id"),
                expand=str(arguments.get("expand") or "chunk"),
                gateway=gateway,
                backend=backend,
            )
            if result.get("error"):
                raise ValueError(result["error"])
            if backend_warning:
                result.setdefault("warnings", []).insert(0, backend_warning)
            return _tool_result(result)
        if name == "route_toc":
            if gateway is None:
                raise ValueError("目录路由需要可用的模型网关")
            from .router import route

            result = route(
                _require_string(arguments, "question"),
                _require_string(arguments, "book_id"),
                backend=backend,
                gateway=gateway,
                config=gateway.config,
                k=max(1, min(10, int(arguments.get("k") or 3))),
            )
            payload = result.to_dict()
            if backend_warning:
                payload.setdefault("warnings", []).insert(0, backend_warning)
            return _tool_result(payload)
        if name == "read_section":
            result = read_section(
                    db,
                    _require_string(arguments, "node_id"),
                    include_descendants=bool(
                        arguments.get("include_descendants", False)
                    ),
                    max_chars=int(arguments.get("max_chars", 12000)),
                    backend=backend,
                )
            if backend_warning:
                result["warnings"] = [backend_warning]
            return _tool_result(result)
        return _tool_error("未知工具：%s" % name)
    except Exception as exc:
        return _tool_error(str(exc))


def handle_message(
    message: Dict[str, Any],
    *,
    db: str = DEFAULT_DB,
    gateway: Optional[ModelGateway] = None,
    backend: Optional[RetrievalBackend] = None,
    backend_warning: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Handle one JSON-RPC message and return a response when required."""
    if not isinstance(message, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request"},
        }
    method = message.get("method")
    request_id = message.get("id")
    if method == "notifications/initialized":
        return None
    if method == "initialize":
        requested = (message.get("params") or {}).get("protocolVersion")
        protocol = (
            requested
            if requested in _PROTOCOL_VERSIONS
            else _PROTOCOL_VERSIONS[0]
        )
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": protocol,
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": "pdfbookparser-retrieval",
                    "version": "0.1.0",
                },
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {"tools": TOOLS},
        }
    if method == "tools/call":
        params = message.get("params") or {}
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str):
            result = _tool_error("tools/call 缺少工具名")
        elif not isinstance(arguments, dict):
            result = _tool_error("工具参数必须是对象")
        else:
            result = _call_tool(
                name,
                arguments,
                db=db,
                gateway=gateway,
                backend=backend,
                backend_warning=backend_warning,
            )
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": result,
        }
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32601, "message": "Method not found"},
    }


def serve_stdio(
    db: str,
    config: Config,
    backend_name: str = "es",
    *,
    explicit_backend: bool = False,
) -> int:
    """Serve newline-delimited JSON-RPC on stdin/stdout."""
    gateway = ModelGateway(config)
    try:
        selection = select_backend(
            backend_name,
            db,
            config=config,
            explicit=explicit_backend,
            create=False,
        )
    except Exception as exc:
        print("MCP 启动失败: %s" % exc, file=sys.stderr)
        return 1
    backend = selection.backend
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError as exc:
                response = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error: %s" % exc},
                }
            else:
                try:
                    response = handle_message(
                        message,
                        db=db,
                        gateway=gateway,
                        backend=backend,
                        backend_warning=selection.warning,
                    )
                except Exception as exc:
                    _LOG.exception("MCP message handling failed")
                    response = {
                        "jsonrpc": "2.0",
                        "id": message.get("id") if isinstance(message, dict) else None,
                        "error": {"code": -32603, "message": str(exc)},
                    }
            if response is not None:
                print(json.dumps(response, ensure_ascii=False), flush=True)
    finally:
        if hasattr(backend, "close"):
            backend.close()
    return 0


def mcp_main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pdfbookparser mcp",
        description="通过 stdio 提供结构感知检索 MCP 服务",
    )
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--backend", choices=["sqlite", "es"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--es-url")
    parser.add_argument("--es-api-key")
    parser.add_argument("--es-user")
    parser.add_argument("--es-password")
    parser.add_argument("--es-index-prefix")
    parser.add_argument("--es-analyzer", choices=["auto", "ik", "cjk"])
    parser.add_argument("--es-use-proxy", choices=["auto", "true", "false"])
    parser.add_argument("--es-timeout", type=float)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s %(name)s %(message)s",
    )
    config = Config.load(
        config_path=args.config,
        overrides={
            "es_url": args.es_url,
            "es_api_key": args.es_api_key,
            "es_user": args.es_user,
            "es_password": args.es_password,
            "es_index_prefix": args.es_index_prefix,
            "es_analyzer": args.es_analyzer,
            "es_use_proxy": args.es_use_proxy,
            "es_timeout": args.es_timeout,
        },
    )
    return serve_stdio(
        args.db,
        config,
        backend_name=args.backend or config.retrieval_backend,
        explicit_backend=args.backend is not None,
    )
