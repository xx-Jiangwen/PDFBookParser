"""命令行入口。

示例::

    python -m pdfbookparser \
        --input "史记..._content_list_v2.json" \
        --pdf "史记..._origin.pdf" \
        --output output/史记.json \
        --offline
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, Optional

from .config import Config
from .pipeline import parse_pdf_book
from .retrieval.backend import create_backend, select_backend
from .retrieval.indexer import index_document
from .retrieval.search import get_toc, list_books, search
from .retrieval.store import DEFAULT_DB
from .version import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdfbookparser",
        description="将 MinerU 解析结果还原为以 PDF 为根的嵌套结构化 JSON",
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.add_argument("--config", help="JSON 配置文件路径")
    parser.add_argument("--input", dest="input_path", help="MinerU content_list JSON")
    parser.add_argument("--output", dest="output_path", help="输出 JSON 路径")
    parser.add_argument("--pdf", dest="pdf_path", help="原始 PDF 路径")
    parser.add_argument("--format", choices=["auto", "v2"], help="MinerU v2 数据格式")
    parser.add_argument("--document-title", help="输出根节点标题")
    parser.add_argument("--images-dir", help="保存目录页渲染图片的目录")
    parser.add_argument("--artifacts-dir", help="中间结果目录")
    parser.add_argument("--index-db", help="解析完成后自动写入的检索索引数据库")
    parser.add_argument("--no-artifacts", dest="artifacts_dir", action="store_const", const="", help="关闭中间结果落盘")
    parser.add_argument("--toc-scan-pages", type=int, help="目录页识别扫描页数，0 为自动")
    parser.add_argument("--llm-page-batch-size", type=int)
    parser.add_argument("--vlm-page-batch-size", type=int)
    parser.add_argument("--toc-candidate-threshold", type=float)
    parser.add_argument("--max-concurrency", type=int)
    parser.add_argument("--llm-max-retries", type=int)
    parser.add_argument("--toc-chunk-pages", type=int)
    parser.add_argument("--offline", action="store_true", default=None, help="强制离线规则/相似度路径")

    parser.add_argument("--llm-base-url", help="OpenAI 兼容接口根地址")
    parser.add_argument("--llm-api-key", help="接口密钥")
    parser.add_argument("--llm-model", help="语言模型名")
    parser.add_argument("--vlm-model", help="视觉语言模型名")
    parser.add_argument(
        "--llm-stream",
        choices=["auto", "true", "false"],
        help="LLM 流式策略（auto/true/false）",
    )
    parser.add_argument(
        "--vlm-stream",
        choices=["auto", "true", "false"],
        help="VLM 流式策略（auto/true/false）",
    )
    parser.add_argument("--embedding-model", help="Embedding 模型名")
    parser.add_argument("--embedding-batch-size", type=int, help="单次 Embedding 最大文本数")
    parser.add_argument(
        "--llm",
        dest="enable_llm",
        action="store_true",
        default=None,
        help="显式启用 LLM",
    )
    parser.add_argument(
        "--vlm",
        "--enable-vlm",
        dest="enable_vlm",
        action="store_true",
        default=None,
        help="显式启用 VLM",
    )
    parser.add_argument("--no-llm", dest="enable_llm", action="store_false", default=None)
    parser.add_argument("--no-vlm", dest="enable_vlm", action="store_false", default=None)
    parser.add_argument(
        "--no-embeddings", dest="enable_embeddings", action="store_false", default=None
    )

    parser.add_argument("--strong-threshold", type=float)
    parser.add_argument("--weak-threshold", type=float)
    parser.add_argument("--alpha", type=float, help="语义相似度权重")
    parser.add_argument("--beta", type=float, help="文本相似度权重")
    parser.add_argument("--toc-density-threshold", type=float)
    parser.add_argument("--toc-continuity-gap", type=int)
    parser.add_argument("--toc-min-confidence", type=float)
    parser.add_argument("--page-heuristic-threshold", type=float)
    parser.add_argument("--page-number-base", type=int)
    parser.add_argument("--max-lookahead", type=int)
    parser.add_argument("--matcher-mode", choices=["greedy", "dp"])
    parser.add_argument("--dp-window", type=int)
    parser.add_argument("--max-page-chars", type=int)
    parser.add_argument("--max-llm-pages", type=int)
    parser.add_argument("--dpi", dest="render_dpi", type=int)
    parser.add_argument("--include-noise", action="store_true", default=None)
    parser.add_argument("--include-bbox", action="store_true", default=None)
    parser.add_argument("--no-refine-levels", dest="refine_levels", action="store_false", default=None)
    parser.add_argument(
        "--no-catalog-gap-fill",
        dest="catalog_gap_fill",
        action="store_false",
        default=None,
        help="关闭补目：不把未匹配正文标题插入目录树",
    )
    parser.add_argument(
        "--no-expand-title-candidates",
        dest="expand_title_candidates",
        action="store_false",
        default=None,
        help="关闭短行标题扩展，只使用 type=title 的块",
    )
    parser.add_argument("--quiet", action="store_true", default=None)
    parser.add_argument("--debug", action="store_true", default=None)
    return parser


def _overrides(args: argparse.Namespace) -> Dict[str, Any]:
    values = vars(args)
    skip = {"config", "quiet", "debug", "index_db"}
    return {
        key: value
        for key, value in values.items()
        if key not in skip and value is not None
    }


def build_retrieval_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdfbookparser",
        description="建立和查询结构感知书籍索引",
    )
    subparsers = parser.add_subparsers(dest="retrieval_command", required=True)

    index_parser = subparsers.add_parser("index", help="索引一份解析结果")
    index_parser.add_argument("--input", required=True)
    index_parser.add_argument("--config")
    index_parser.add_argument("--book-id")
    index_parser.add_argument("--title")
    index_parser.add_argument("--db", default=DEFAULT_DB)
    index_parser.add_argument("--backend", choices=["sqlite", "es", "both"])
    index_parser.add_argument("--replace", action="store_true")
    index_parser.add_argument("--no-embed", action="store_true")
    index_parser.add_argument("--embed-batch", type=int)
    index_parser.add_argument("--chunk-chars", type=int, default=500)

    search_parser = subparsers.add_parser("search", help="检索正文")
    search_parser.add_argument("query")
    search_parser.add_argument("--config")
    search_parser.add_argument("--db", default=DEFAULT_DB)
    search_parser.add_argument("--backend", choices=["sqlite", "es"])
    search_parser.add_argument("--top-k", type=int, default=5)
    search_parser.add_argument(
        "--mode",
        choices=[
            "bm25",
            "vector",
            "hybrid",
            "hybrid_hier",
            "hybrid_rerank",
            "route_hybrid",
            "route_only",
        ],
        default=None,
    )
    search_parser.add_argument("--book-id", action="append")
    search_parser.add_argument("--scope")
    search_parser.add_argument("--min-level", type=int)
    search_parser.add_argument("--max-level", type=int)
    search_parser.add_argument("--context-chunks", type=int, default=1)
    search_parser.add_argument(
        "--expand",
        choices=["chunk", "section"],
        default="chunk",
    )
    search_parser.add_argument("--max-chars", type=int, default=6000)
    search_parser.add_argument("--max-per-node", type=int, default=2)
    search_parser.add_argument("--json", action="store_true")

    ask_parser = subparsers.add_parser("ask", help="使用带引用的检索 Agent 回答问题")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--config")
    ask_parser.add_argument("--db", default=DEFAULT_DB)
    ask_parser.add_argument("--backend", choices=["sqlite", "es"])
    ask_parser.add_argument("--book-id")
    ask_parser.add_argument(
        "--protocol",
        choices=["auto", "tools", "json"],
        default="auto",
    )
    ask_parser.add_argument(
        "--trace-dir",
        default="output/traces/agent",
    )
    ask_parser.add_argument("--json", action="store_true")

    library_parser = subparsers.add_parser("library", help="列出已索引书籍")
    library_parser.add_argument("--db", default=DEFAULT_DB)
    library_parser.add_argument("--config")
    library_parser.add_argument("--backend", choices=["sqlite", "es"])
    library_parser.add_argument("--json", action="store_true")

    toc_parser = subparsers.add_parser("toc", help="查看书籍目录")
    toc_parser.add_argument("--db", default=DEFAULT_DB)
    toc_parser.add_argument("--config")
    toc_parser.add_argument("--backend", choices=["sqlite", "es"])
    toc_parser.add_argument("--book-id", required=True)
    toc_parser.add_argument("--node-id")
    toc_parser.add_argument("--depth", type=int)

    mcp_parser = subparsers.add_parser("mcp", help="启动检索 MCP stdio 服务")
    mcp_parser.add_argument("--db", default=DEFAULT_DB)
    mcp_parser.add_argument("--backend", choices=["sqlite", "es"])
    mcp_parser.add_argument("--config")
    migrate_parser = subparsers.add_parser("migrate", help="迁移 SQLite 索引到 ES")
    migrate_parser.add_argument("--from", dest="source_backend", choices=["sqlite"], default="sqlite")
    migrate_parser.add_argument("--to", dest="target_backend", choices=["es"], default="es")
    migrate_parser.add_argument("--book-id", action="append")
    migrate_parser.add_argument("--sqlite-db", default=DEFAULT_DB)
    migrate_parser.add_argument("--replace", action="store_true")
    migrate_parser.add_argument("--config")
    for command_parser in (
        index_parser,
        search_parser,
        ask_parser,
        library_parser,
        toc_parser,
        mcp_parser,
        migrate_parser,
    ):
        command_parser.add_argument("--es-url")
        command_parser.add_argument("--es-api-key")
        command_parser.add_argument("--es-user")
        command_parser.add_argument("--es-password")
        command_parser.add_argument("--es-index-prefix")
        command_parser.add_argument(
            "--es-analyzer",
            choices=["auto", "ik", "cjk"],
        )
        command_parser.add_argument(
            "--es-use-proxy",
            choices=["auto", "true", "false"],
        )
        command_parser.add_argument("--es-timeout", type=float)
    return parser


def _load_runtime_config(args: argparse.Namespace) -> Config:
    overrides = {
        "es_url": getattr(args, "es_url", None),
        "es_api_key": getattr(args, "es_api_key", None),
        "es_user": getattr(args, "es_user", None),
        "es_password": getattr(args, "es_password", None),
        "es_index_prefix": getattr(args, "es_index_prefix", None),
        "es_analyzer": getattr(args, "es_analyzer", None),
        "es_use_proxy": getattr(args, "es_use_proxy", None),
        "es_timeout": getattr(args, "es_timeout", None),
    }
    return Config.load(
        config_path=getattr(args, "config", None),
        overrides=overrides,
    )


def _print_search_human(result: Dict[str, Any]) -> None:
    print("检索：%s · %s · %sms" % (
        result.get("query"),
        result.get("mode"),
        result.get("took_ms"),
    ))
    if result.get("error"):
        print("错误：%s" % result["error"])
        return
    for warning in result.get("warnings", []):
        print("提示：%s" % warning)
    for hit in result.get("hits", []):
        location = hit["location"]
        page = hit["chunk"].get("page_start")
        print(
            "\n%d. %s%s" % (
                hit["rank"],
                location.get("breadcrumb"),
                " · PDF 页 %s" % page if page is not None else "",
            )
        )
        print(hit["chunk"].get("text", ""))
        before = hit.get("context", {}).get("before", [])
        after = hit.get("context", {}).get("after", [])
        if before:
            print("前文：%s" % before[-1][:120])
        if after:
            print("后文：%s" % after[0][:120])
    if result.get("truncated"):
        print("\n结果已按 max_chars 截断。")


def _select_runtime_backend(
    args: argparse.Namespace,
    config: Config,
    *,
    create: bool,
):
    kind = args.backend or config.retrieval_backend
    return select_backend(
        kind,
        args.db,
        config=config,
        explicit=args.backend is not None,
        create=create,
    )


def _run_retrieval_command(arguments: list) -> int:
    parser = build_retrieval_parser()
    args = parser.parse_args(arguments)
    command = args.retrieval_command
    try:
        if command == "index":
            config = _load_runtime_config(args)
            kind = args.backend or config.retrieval_backend
            with open(args.input, "r", encoding="utf-8") as stream:
                document = json.load(stream)
            from .llm import ModelGateway

            gateway = ModelGateway(config)
            backends = []
            warnings = []
            if kind == "both":
                es_backend = create_backend(
                    "es",
                    args.db,
                    create=True,
                    config=config,
                )
                error = es_backend.availability_error()
                if error:
                    raise RuntimeError(error)
                backends.append(("es", es_backend))
                backends.append((
                    "sqlite",
                    create_backend(
                        "sqlite",
                        args.db,
                        create=True,
                        config=config,
                    ),
                ))
            else:
                selection = _select_runtime_backend(
                    args,
                    config,
                    create=True,
                )
                backends.append((selection.kind, selection.backend))
                if selection.warning:
                    warnings.append(selection.warning)
            summaries = []
            try:
                for backend_kind, backend in backends:
                    summary = index_document(
                        document,
                        source_json=args.input,
                        db_path=args.db,
                        book_id=args.book_id,
                        title=args.title,
                        replace=args.replace,
                        no_embed=args.no_embed,
                        embed_batch_size=args.embed_batch,
                        config=config,
                        gateway=gateway,
                        backend=backend,
                        chunk_chars=args.chunk_chars,
                    )
                    summary["backend"] = backend_kind
                    summaries.append(summary)
            finally:
                for _, backend in backends:
                    if hasattr(backend, "close"):
                        backend.close()
            summary = (
                summaries[0]
                if len(summaries) == 1
                else {"backends": summaries}
            )
            summary["warnings"] = warnings + list(summary.get("warnings") or [])
            if warnings:
                for warning in warnings:
                    print("提示：%s" % warning, file=sys.stderr)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        if command == "search":
            config = _load_runtime_config(args)
            from .llm import ModelGateway

            gateway = ModelGateway(config)
            selection = _select_runtime_backend(args, config, create=False)
            backend = selection.backend
            try:
                result = search(
                    args.db,
                    args.query,
                    top_k=max(1, min(50, args.top_k)),
                    mode=args.mode or config.retrieval_default_mode,
                    book_ids=args.book_id,
                    scope_node_id=args.scope,
                    min_level=args.min_level,
                    max_level=args.max_level,
                    context_chunks=max(0, args.context_chunks),
                    expand=args.expand,
                    max_chars=max(1, args.max_chars),
                    gateway=gateway,
                    max_per_node=max(1, args.max_per_node),
                    backend=backend,
                )
            finally:
                if hasattr(backend, "close"):
                    backend.close()
            if selection.warning:
                result.setdefault("warnings", []).insert(0, selection.warning)
                print("提示：%s" % selection.warning, file=sys.stderr)
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                _print_search_human(result)
            return 0 if not result.get("error") else 1
        if command == "ask":
            config = _load_runtime_config(args)
            from .llm import ModelGateway
            from .retrieval.agent import ask

            selection = _select_runtime_backend(args, config, create=False)
            gateway = ModelGateway(config)
            try:
                result = ask(
                    args.question,
                    db=args.db,
                    backend=selection.backend,
                    gateway=gateway,
                    config=config,
                    book_id=args.book_id,
                    protocol=args.protocol,
                    trace_dir=args.trace_dir,
                )
            finally:
                if hasattr(selection.backend, "close"):
                    selection.backend.close()
            if selection.warning:
                result.setdefault("warnings", []).insert(0, selection.warning)
                print("提示：%s" % selection.warning, file=sys.stderr)
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print("答案：%s" % result.get("answer"))
                print(
                    "可回答：%s · 步数 %s · %sms"
                    % (
                        "是" if result.get("answerable") else "否",
                        result.get("steps"),
                        result.get("elapsed_ms"),
                    )
                )
                for index, citation in enumerate(
                    result.get("citations") or [],
                    1,
                ):
                    print(
                        "[%d] %s · PDF 页 %s-%s · %s"
                        % (
                            index,
                            citation.get("node_id"),
                            citation.get("page_start"),
                            citation.get("page_end"),
                            citation.get("status"),
                        )
                    )
                    print("引用：%s" % citation.get("quote"))
            return 0
        if command == "library":
            config = _load_runtime_config(args)
            selection = _select_runtime_backend(args, config, create=False)
            backend = selection.backend
            if selection.warning:
                print("提示：%s" % selection.warning, file=sys.stderr)
            try:
                books = list_books(args.db, backend=backend)
            finally:
                if hasattr(backend, "close"):
                    backend.close()
            if args.json:
                print(json.dumps({"books": books}, ensure_ascii=False, indent=2))
            elif not books:
                print("索引中没有书籍。")
            else:
                for book in books:
                    print(
                        "%s\t%s\t节点 %s\t块 %s\t向量 %s" % (
                            book["book_id"],
                            book["title"],
                            book["node_count"],
                            book["chunk_count"],
                            book["vector_count"],
                        )
                    )
            return 0
        if command == "toc":
            config = _load_runtime_config(args)
            selection = _select_runtime_backend(args, config, create=False)
            backend = selection.backend
            if selection.warning:
                print("提示：%s" % selection.warning, file=sys.stderr)
            try:
                result = get_toc(
                    args.db,
                    args.book_id,
                    node_id=args.node_id,
                    max_depth=args.depth,
                    backend=backend,
                )
            finally:
                if hasattr(backend, "close"):
                    backend.close()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if command == "mcp":
            from .retrieval.mcp_server import mcp_main

            mcp_args = ["--db", args.db]
            if args.backend:
                mcp_args.extend(["--backend", args.backend])
            if args.config:
                mcp_args.extend(["--config", args.config])
            for name in (
                "es_url",
                "es_api_key",
                "es_user",
                "es_password",
                "es_index_prefix",
                "es_analyzer",
                "es_use_proxy",
                "es_timeout",
            ):
                value = getattr(args, name)
                if value is not None:
                    mcp_args.extend([
                        "--" + name.replace("_", "-"),
                        str(value),
                    ])
            return mcp_main(mcp_args)
        if command == "migrate":
            from .retrieval.migration import migrate_sqlite_to_es

            config = _load_runtime_config(args)
            es_backend = create_backend(
                "es",
                args.sqlite_db,
                create=False,
                config=config,
            )
            try:
                summary = migrate_sqlite_to_es(
                    args.sqlite_db,
                    es_backend,
                    book_ids=args.book_id,
                    replace=args.replace,
                )
            finally:
                es_backend.close()
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
    except Exception as exc:
        print("检索命令失败: %s" % exc, file=sys.stderr)
        return 1
    return 1


def main(argv: Optional[list] = None) -> int:
    arguments = list(argv) if argv is not None else list(sys.argv[1:])
    if arguments[:2] == ["eval", "structqa"]:
        from .structqa_evaluation import structqa_eval_main

        return structqa_eval_main(arguments[2:])
    if arguments[:2] == ["eval", "agent"]:
        from .retrieval_agent_evaluation import agent_eval_main

        return agent_eval_main(arguments[2:])
    if arguments[:1] == ["eval"]:
        from .evaluation import eval_main

        return eval_main(arguments[1:])
    if arguments[:1] == ["eval-retrieval"]:
        from .retrieval_evaluation import retrieval_eval_main

        return retrieval_eval_main(arguments[1:])
    if arguments[:1] == ["eval-retrieval-p3b2"]:
        from .retrieval_experiments import p3b2_main

        return p3b2_main(arguments[1:])
    if arguments[:1] == ["retrieval"]:
        return _run_retrieval_command(arguments[1:])
    if arguments[:1] and arguments[0] in {
        "index",
        "search",
        "ask",
        "library",
        "toc",
        "mcp",
        "migrate",
    }:
        return _run_retrieval_command(arguments)

    parser = build_parser()
    args = parser.parse_args(arguments)
    if not args.input_path and not args.config:
        parser.error("必须提供 --input 或 --config")

    try:
        config = Config.load(config_path=args.config, overrides=_overrides(args))
    except Exception as exc:
        print("配置错误: %s" % exc, file=sys.stderr)
        return 2

    if not config.input_path:
        print("配置错误: 缺少 input_path", file=sys.stderr)
        return 2

    try:
        document = parse_pdf_book(config)
    except Exception as exc:
        if args.debug:
            raise
        print("解析失败: %s" % exc, file=sys.stderr)
        return 1

    if not args.quiet:
        metadata = document.get("metadata", {})
        summary = {
            "title": document.get("title"),
            "page_count": document.get("page_count"),
            "toc_pages": document.get("toc_pages"),
            "children": len(document.get("children", [])),
            "sections": len(document.get("section_map", [])),
            "matched": metadata.get("matching", {}).get("matched_count"),
            "inferred": metadata.get("matching", {}).get("inferred_count"),
            "unmatched_content": metadata.get("matching", {}).get("unmatched_content_count"),
            "toc_source": metadata.get("toc", {}).get("source"),
            "degraded": metadata.get("model", {}).get("degraded", []),
            "output": config.output_path,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.index_db:
        try:
            index_summary = index_document(
                document,
                source_json=config.output_path or config.input_path,
                db_path=args.index_db,
                book_id=config.document_title,
                config=config,
            )
            document.setdefault("metadata", {})["index"] = index_summary
        except Exception as exc:
            print("自动索引失败: %s" % exc, file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
