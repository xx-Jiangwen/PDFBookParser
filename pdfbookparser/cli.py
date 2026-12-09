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

from .version import __version__
from .config import Config
from .pipeline import parse_pdf_book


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
    skip = {"config", "quiet", "debug"}
    return {
        key: value
        for key, value in values.items()
        if key not in skip and value is not None
    }


def main(argv: Optional[list] = None) -> int:
    arguments = list(argv) if argv is not None else list(sys.argv[1:])
    if arguments[:1] == ["eval"]:
        from .evaluation import eval_main

        return eval_main(arguments[1:])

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
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
