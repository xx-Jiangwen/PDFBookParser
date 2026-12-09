"""本地阅读服务。

启动一个仅监听本机的轻量 HTTP 服务，把 ``pdfbookparser`` 的离线流水线
接到浏览器页面上。除了标准库之外不引入新的运行时依赖；PyMuPDF 仅作为
可选的 PDF 文本抽取兜底。

用法::

    python3 -m pdfbookparser.server
    python3 -m pdfbookparser.server --port 8765 --open

接口::

    GET  /                 项目展示与演示页面
    GET  /static/<file>    静态资源（兼容旧路径）
    GET  /data/<file>      随页面打包的示例数据
    GET  /vendor/<file>    随页面打包的第三方资源（pdf.js 等）
    GET  /api/health       服务状态与模型就绪情况
    GET  /api/sample       载入项目内置示例
    POST /api/parse        上传 PDF / MinerU content_list JSON 并解析

原 CLI 与 ``parse_pdf_book`` Python API 均保持不变。
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import Future, ThreadPoolExecutor
import json
import logging
import os
import re
import tempfile
import time
import traceback
import urllib.error
import urllib.request
import uuid
import zipfile
from io import BytesIO
import webbrowser
from dataclasses import replace
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence, Tuple
from threading import Lock
from urllib.parse import parse_qs, unquote, urlparse

from .config import Config
from .llm import ModelGateway
from .mineru import detect_format
from .pipeline import parse_pdf_book
from .retrieval.backend import create_backend, select_backend
from .retrieval.search import get_toc, list_books, read_section, search
from .retrieval.store import DEFAULT_DB
from .version import __version__

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_PACKAGE_DIR)
_STATIC_DIR = os.path.join(_PACKAGE_DIR, "static")
_DEFAULT_SAMPLE = os.path.join(_PROJECT_ROOT, "output", "史记人物列传选.json")
_ARTIFACT_FILES = {
    "00_run.json",
    "01_page_classification.json",
    "01_page_classification.md",
    "02_toc_chunks.json",
    "02_toc_chunks.md",
    "03_toc_tree.json",
    "03_toc_tree.md",
    "04_matching.json",
    "04_matching.md",
    "05_backfill.json",
    "05_backfill.md",
    "llm_calls.jsonl",
    "summary.md",
}
_MAX_UPLOAD_BYTES = 200 * 1024 * 1024
_MINERU_API = "https://mineru.net/api/v4"
_JOB_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pdfbp-parse")
_JOBS: Dict[str, Future] = {}
_JOBS_LOCK = Lock()
_LOG = logging.getLogger("pdfbookparser.server")


class _MinerUUploadRequest(urllib.request.Request):
    """保持 MinerU 文档示例的原始 PUT 行为，不自动附加表单 Content-Type。"""

    def has_header(self, header_name: str) -> bool:
        if header_name.lower() == "content-type":
            return True
        return super().has_header(header_name)


def _mineru_request(path: str, token: str, *, method: str = "GET", payload: Any = None) -> Dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        _MINERU_API + path,
        data=body,
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError("MinerU API 请求失败（HTTP %s）。" % exc.code) from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError("无法连接 MinerU API，请检查网络后重试。") from exc
    if not isinstance(result, dict) or result.get("code") != 0:
        message = result.get("msg", "未知错误") if isinstance(result, dict) else "响应格式错误"
        raise RuntimeError("MinerU API 返回错误：%s" % message)
    return result


def _select_v2_content_list(archive: zipfile.ZipFile) -> Any:
    """从 MinerU ZIP 中优先选择 v2 文件，并校验内容确实是分页结构。"""
    archive_names = archive.namelist()
    names = [name for name in archive_names if name.endswith("_content_list_v2.json")]
    names += [
        name for name in archive_names
        if name.endswith("_content_list.json") and name not in names
    ]
    if not names:
        raise RuntimeError("MinerU 结果压缩包中没有 content_list JSON。")
    for name in names:
        try:
            content = json.loads(archive.read(name).decode("utf-8-sig"))
        except (UnicodeDecodeError, ValueError):
            continue
        if detect_format(content) == "v2":
            _LOG.info("MinerU ZIP selected v2 content_list=%s", name)
            return content
    raise RuntimeError(
        "MinerU 结果压缩包中没有 MinerU v2 分页格式的 content_list JSON；"
        "请确认 ZIP 中包含 *_content_list_v2.json。"
    )


def _mineru_parse_pdf(pdf_path: str, pdf_name: str, token: str) -> Any:
    """上传本地 PDF 至 MinerU，轮询并返回 ZIP 中的 content_list JSON。"""
    request_result = _mineru_request(
        "/file-urls/batch",
        token,
        method="POST",
        payload={
            "files": [{"name": pdf_name, "data_id": uuid.uuid4().hex}],
            "model_version": os.environ.get("PDFBP_MINERU_MODEL_VERSION", "vlm"),
        },
    )
    data = request_result.get("data") or {}
    batch_id = data.get("batch_id")
    urls = data.get("file_urls") or []
    if not batch_id or not urls:
        raise RuntimeError("MinerU 未返回上传地址或批次编号。")

    with open(pdf_path, "rb") as source:
        upload_body = source.read()
    upload_request = _MinerUUploadRequest(urls[0], data=upload_body, method="PUT")
    try:
        with urllib.request.urlopen(upload_request, timeout=120) as response:
            if response.status < 200 or response.status >= 300:
                raise RuntimeError("PDF 上传 MinerU 失败（HTTP %s）。" % response.status)
    except urllib.error.HTTPError as exc:
        raise RuntimeError("PDF 上传 MinerU 失败（HTTP %s）。" % exc.code) from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError("PDF 上传 MinerU 失败，请检查网络后重试。") from exc

    deadline = time.monotonic() + 20 * 60
    result: Optional[Dict[str, Any]] = None
    last_progress: Optional[Tuple[str, Optional[int], Optional[int]]] = None
    while time.monotonic() < deadline:
        poll = _mineru_request("/extract-results/batch/" + str(batch_id), token)
        rows = (poll.get("data") or {}).get("extract_result") or []
        if isinstance(rows, dict):
            rows = [rows]
        result = next((row for row in rows if row.get("file_name") == pdf_name), None)
        if result is None and rows:
            result = rows[0]
        if result and result.get("state") == "done":
            _LOG.info("MinerU task completed file=%s", pdf_name)
            break
        if result and result.get("state") == "failed":
            _LOG.error("MinerU task failed file=%s", pdf_name)
            raise RuntimeError("MinerU 解析失败：%s" % (result.get("err_msg") or "未知错误"))
        if result:
            progress = result.get("extract_progress") or {}
            current_progress = (
                str(result.get("state") or "unknown"),
                progress.get("extracted_pages"),
                progress.get("total_pages"),
            )
            if current_progress != last_progress:
                _LOG.info(
                    "MinerU task state=%s pages=%s/%s",
                    current_progress[0], current_progress[1] or "?", current_progress[2] or "?",
                )
                last_progress = current_progress
        time.sleep(3)
    else:
        raise RuntimeError("等待 MinerU 解析超时，请稍后重试。")

    zip_url = (result or {}).get("full_zip_url")
    if not zip_url:
        raise RuntimeError("MinerU 解析完成，但没有返回结果压缩包。")
    try:
        with urllib.request.urlopen(zip_url, timeout=120) as response:
            archive = zipfile.ZipFile(BytesIO(response.read()))
    except (urllib.error.URLError, zipfile.BadZipFile) as exc:
        raise RuntimeError("下载或读取 MinerU 结果失败，请稍后重试。") from exc
    return _select_v2_content_list(archive)

_STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".pdf": "application/pdf",
    ".bcmap": "application/octet-stream",
    ".pfb": "application/octet-stream",
    ".map": "application/json; charset=utf-8",
}

_CJK_RE = re.compile(r"[\u3400-\u9fff\u3000-\u303f\uff00-\uffef]")
_PAGE_NO_RE = re.compile(
    r"^[\s—–\-·.．]*\d{1,5}[\s—–\-·.．]*$|^第\s*\d+\s*页$", re.IGNORECASE
)


# --------------------------------------------------------------------- 通用


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _safe_name(name: str) -> str:
    return os.path.basename((name or "").replace("\\", "/")).strip() or "upload"


def _cache_root(cache_dir: Optional[str] = None) -> str:
    return os.path.abspath(
        cache_dir
        or os.environ.get("PDFBP_CACHE_DIR")
        or os.path.join(os.path.expanduser("~"), ".cache", "pdfbookparser")
    )


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _result_cache_key(pdf_sha256: str, config: Config) -> str:
    """绑定 PDF 内容与解析配置；凭据只参与哈希，不写进缓存。"""
    from dataclasses import asdict

    values = asdict(config)
    for key in ("input_path", "output_path", "pdf_path", "mineru_api_token"):
        values.pop(key, None)
    api_key = values.pop("llm_api_key", "")
    values["llm_api_key_fingerprint"] = hashlib.sha256(str(api_key).encode("utf-8")).hexdigest()
    material = json.dumps(
        {
            "parser_version": __version__,
            "mineru_model_version": os.environ.get("PDFBP_MINERU_MODEL_VERSION", "vlm"),
            "pdf_sha256": pdf_sha256,
            "config": values,
        },
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _mineru_intermediate_cache_key(pdf_sha256: str) -> str:
    model_version = os.environ.get("PDFBP_MINERU_MODEL_VERSION", "vlm")
    return hashlib.sha256((pdf_sha256 + ":" + model_version).encode("utf-8")).hexdigest()


def _read_mineru_cache(pdf_sha256: str, cache_dir: Optional[str] = None) -> Optional[Any]:
    key = _mineru_intermediate_cache_key(pdf_sha256)
    path = os.path.join(_cache_root(cache_dir), "mineru-v2", key + ".json")
    try:
        with open(path, "r", encoding="utf-8") as source:
            data = json.load(source)
    except (OSError, ValueError):
        return None
    if detect_format(data) != "v2":
        _LOG.warning("ignoring invalid MinerU cache key=%s", key[:12])
        return None
    return data


def _write_json_cache(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + "." + uuid.uuid4().hex + ".tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as target:
            json.dump(data, target, ensure_ascii=False)
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _store_mineru_cache(pdf_sha256: str, data: Any, cache_dir: Optional[str] = None) -> None:
    if detect_format(data) != "v2":
        raise ValueError("只允许把 MinerU v2 content_list 写入缓存。")
    key = _mineru_intermediate_cache_key(pdf_sha256)
    path = os.path.join(_cache_root(cache_dir), "mineru-v2", key + ".json")
    _write_json_cache(path, data)
    _LOG.info("stored MinerU v2 cache key=%s", key[:12])


def _read_result_cache(
    cache_key: str, pdf_sha256: str, cache_dir: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    path = os.path.join(_cache_root(cache_dir), "results", cache_key + ".json")
    try:
        with open(path, "r", encoding="utf-8") as source:
            entry = json.load(source)
    except (OSError, ValueError):
        return None
    if (
        isinstance(entry, dict)
        and entry.get("pdf_sha256") == pdf_sha256
        and entry.get("cache_key") == cache_key
        and _looks_like_document(entry.get("document"))
    ):
        return entry["document"]
    _LOG.warning("ignoring invalid structured-result cache key=%s", cache_key[:12])
    return None


def _store_result_cache(
    cache_key: str, pdf_sha256: str, document: Dict[str, Any], cache_dir: Optional[str] = None
) -> None:
    path = os.path.join(_cache_root(cache_dir), "results", cache_key + ".json")
    _write_json_cache(
        path,
        {"cache_key": cache_key, "pdf_sha256": pdf_sha256, "document": document},
    )
    _LOG.info("stored structured-result cache key=%s", cache_key[:12])


def _has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


def _smart_join(parts: Sequence[str]) -> str:
    """拼接 PDF 文本行：中文直接相连，西文补空格。"""
    out = ""
    for raw in parts:
        part = (raw or "").strip()
        if not part:
            continue
        # PDF 字距常被抽成空格，去掉 CJK 字符之间以及间隔号两侧的空白
        part = re.sub(
            r"(?<=[\u3400-\u9fff\u3000-\u303f\uff00-\uffef])\s+(?=[\u3400-\u9fff\u3000-\u303f\uff00-\uffef])",
            "",
            part,
        )
        part = re.sub(r"\s*·\s*", "·", part)
        if not out:
            out = part
        elif _has_cjk(out[-1]) or _has_cjk(part[0]):
            out += part
        else:
            out += " " + part
    return out


def _compact_leaders(text: str) -> str:
    """把目录中的长引导点压缩为省略号，便于目录页启发式与条目抽取。"""
    return re.sub(r"(?:\s*[.．·]\s*){3,}", " …… ", text or "")


def _tidy_title(text: str) -> str:
    text = re.sub(
        r"(?<=[\u3400-\u9fff\u3000-\u303f\uff00-\uffef])\s+(?=[\u3400-\u9fff\u3000-\u303f\uff00-\uffef])",
        "",
        text or "",
    )
    return re.sub(r"\s*·\s*", "·", text).strip()


def _looks_like_document(data: Any) -> bool:
    return (
        isinstance(data, dict)
        and isinstance(data.get("children"), list)
        and ("page_count" in data or "section_map" in data or "match_table" in data)
    )


def _sample_path() -> Optional[str]:
    env_path = os.environ.get("PDFBP_SAMPLE")
    if env_path and os.path.isfile(env_path):
        return env_path
    if os.path.isfile(_DEFAULT_SAMPLE):
        return _DEFAULT_SAMPLE
    output_dir = os.path.join(_PROJECT_ROOT, "output")
    if os.path.isdir(output_dir):
        for name in sorted(os.listdir(output_dir)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(output_dir, name)
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    if _looks_like_document(json.load(fh)):
                        return path
            except (OSError, ValueError):
                continue
    return None


# --------------------------------------------------------------- PDF 兜底抽取


def _page_lines(page: Any) -> Tuple[List[Dict[str, Any]], float]:
    data = page.get_text("dict")
    height = float(page.rect.height)
    lines: List[Dict[str, Any]] = []
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(span.get("text", "") for span in spans).strip()
            if not text:
                continue
            sizes = [
                float(span.get("size") or 0)
                for span in spans
                if (span.get("text") or "").strip()
            ]
            bbox = line.get("bbox") or [0, 0, 0, 0]
            lines.append(
                {
                    "text": text,
                    "size": max(sizes) if sizes else 0.0,
                    "bbox": [float(value) for value in bbox],
                }
            )
    return lines, height


def _body_font_size(lines: Sequence[Dict[str, Any]], height: float) -> float:
    counts: Dict[float, int] = {}
    for item in lines:
        if item["bbox"][1] < height * 0.085 or item["bbox"][3] > height * 0.90:
            continue
        key = round(float(item["size"]), 1)
        counts[key] = counts.get(key, 0) + len(item["text"])
    if not counts:
        return 10.0
    return max(counts.items(), key=lambda pair: pair[1])[0]


def _is_noise_line(item: Dict[str, Any], height: float, body_size: float) -> bool:
    text = item["text"].strip()
    top = item["bbox"][1]
    bottom = item["bbox"][3]
    if top < height * 0.085 and item["size"] <= body_size * 0.92:
        return True
    if bottom > height * 0.90 and (_PAGE_NO_RE.match(text) or len(text) <= 6):
        return True
    if _PAGE_NO_RE.match(text) and len(text) <= 8:
        return True
    return False


def _pdf_to_content_list(pdf_path: str) -> Dict[str, Any]:
    """用 PyMuPDF 文本层生成 MinerU v1 形状的 content_list。

    这条路只在找不到 MinerU 产物时兜底使用：按字号识别标题、按行距合并
    段落、按版面位置去除页眉页脚，然后仍交给原有离线流水线处理。
    """
    try:
        import fitz  # type: ignore
    except Exception as exc:  # pragma: no cover - 取决于运行环境
        raise RuntimeError(
            "未找到 MinerU 解析产物，且当前环境未安装 PyMuPDF，无法直接解析 PDF。"
            "请同时上传对应的 content_list JSON，或安装 PyMuPDF。"
        ) from exc

    content: List[Dict[str, Any]] = []
    doc = fitz.open(pdf_path)
    try:
        for page_idx in range(doc.page_count):
            page = doc.load_page(page_idx)
            lines, height = _page_lines(page)
            if not lines:
                continue
            body_size = _body_font_size(lines, height)
            kept = [
                item
                for item in lines
                if not _is_noise_line(item, height, body_size)
            ]
            kept.sort(key=lambda item: (round(item["bbox"][1], 1), item["bbox"][0]))

            blocks: List[Dict[str, Any]] = []
            paragraph: List[Dict[str, Any]] = []
            previous: Optional[Dict[str, Any]] = None

            def flush() -> None:
                nonlocal paragraph
                if paragraph:
                    text = _compact_leaders(
                        _smart_join([item["text"] for item in paragraph])
                    )
                    if text:
                        blocks.append({"type": "paragraph", "text": text})
                    paragraph = []

            for item in kept:
                text = item["text"]
                is_title = (
                    item["size"] >= body_size * 1.22
                    and len(text) <= 70
                    and not _PAGE_NO_RE.match(text)
                )
                if is_title:
                    flush()
                    level = 1 if item["size"] >= body_size * 1.55 else 2
                    blocks.append({"type": "title", "text": text, "level": level})
                    previous = None
                    continue

                if paragraph and previous is not None:
                    gap = item["bbox"][1] - previous["bbox"][3]
                    same_size = abs(
                        round(item["size"], 1) - round(previous["size"], 1)
                    ) <= 0.6
                    same_line = abs(item["bbox"][1] - previous["bbox"][1]) < body_size * 0.6
                    horizontal_gap = item["bbox"][0] - previous["bbox"][2]
                    if same_line and horizontal_gap > body_size * 1.5:
                        flush()
                    elif gap > body_size * 1.05 or not same_size:
                        flush()
                paragraph.append(item)
                previous = item
            flush()

            for order, block in enumerate(blocks):
                entry: Dict[str, Any] = {
                    "type": "text",
                    "text": block["text"],
                    "page_idx": page_idx,
                    "order": order,
                }
                if block["type"] == "title":
                    entry["text_level"] = block["level"]
                content.append(entry)
    finally:
        doc.close()

    if not content:
        raise RuntimeError(
            "PDF 未检测到可抽取的文本层，无法离线兜底解析。"
            "请上传 MinerU content_list JSON（可包含 OCR 结果）。"
        )

    return {"format": "v1", "blocks": content, "source": "pdf_text_fallback"}


def _mineru_roots(explicit: Optional[str] = None) -> List[str]:
    candidate = (
        explicit
        or os.environ.get("PDFBP_MINERU_DIR")
        or os.path.expanduser("~/MinerU")
    )
    return [os.path.abspath(candidate)] if candidate and os.path.isdir(candidate) else []


def _find_mineru_artifact(
    pdf_path: str, mineru_dir: Optional[str] = None
) -> Optional[Tuple[str, str]]:
    """按源 PDF SHA-256 查找准确对应的本机 MinerU content_list。"""
    try:
        upload_size = os.path.getsize(pdf_path)
        upload_digest = _sha256_file(pdf_path)
    except OSError:
        upload_size = -1
        upload_digest = ""

    candidates: List[Tuple[str, str]] = []
    for root in _mineru_roots(mineru_dir):
        for dirpath, dirnames, filenames in os.walk(root):
            depth = dirpath[len(root) :].count(os.sep)
            if depth > 3:
                dirnames[:] = []
                continue
            dirnames[:] = [name for name in dirnames if not name.startswith(".")]

            json_files = [
                name
                for name in filenames
                if name.endswith(".json") and "content_list" in name
            ]
            if not json_files:
                continue
            json_files.sort(key=lambda name: (0 if "v2" in name else 1, name))

            matching_pdf = None
            for name in filenames:
                if not name.lower().endswith(".pdf"):
                    continue
                candidate_pdf = os.path.join(dirpath, name)
                try:
                    if (
                        os.path.getsize(candidate_pdf) == upload_size
                        and _sha256_file(candidate_pdf) == upload_digest
                    ):
                        matching_pdf = candidate_pdf
                        break
                except OSError:
                    continue

            if matching_pdf:
                candidates.append((os.path.join(dirpath, json_files[0]), dirpath))

    if not candidates:
        _LOG.info("local MinerU artifact cache miss pdf_sha256=%s", upload_digest[:12])
        return None

    candidates.sort(key=lambda pair: (0 if "v2" in pair[0] else 1, len(pair[0])))
    json_path, directory = candidates[0]
    pdf_files = sorted(
        name for name in os.listdir(directory) if name.lower().endswith(".pdf")
    )
    pdf_files.sort(key=lambda name: (0 if "origin" in name else 1, name))
    origin_pdf = os.path.join(directory, pdf_files[0]) if pdf_files else pdf_path
    _LOG.info("local MinerU artifact cache hit pdf_sha256=%s content_list=%s", upload_digest[:12], json_path)
    return json_path, origin_pdf


# ------------------------------------------------------------------ 解析入口


def _tidy_tree_titles(document: Dict[str, Any]) -> None:
    def walk(node: Dict[str, Any]) -> None:
        if isinstance(node.get("title"), str):
            node["title"] = _tidy_title(node["title"])
        for child in node.get("children", []):
            if isinstance(child, dict):
                walk(child)

    walk(document)
    for section in document.get("unmatched_sections", []):
        if isinstance(section, dict) and isinstance(section.get("title"), str):
            section["title"] = _tidy_title(section["title"])
    for row in document.get("match_table", []):
        if not isinstance(row, dict):
            continue
        for key in ("toc_title", "content_title"):
            if isinstance(row.get(key), str):
                row[key] = _tidy_title(row[key])


def _sanitize_document(
    document: Dict[str, Any],
    input_name: str,
    pdf_name: Optional[str],
    mode: str,
    degraded_note: Optional[str] = None,
) -> Dict[str, Any]:
    metadata = document.setdefault("metadata", {})
    source = metadata.setdefault("source", {})
    source["input"] = input_name
    source["pdf"] = pdf_name if pdf_name else None
    source["mode"] = mode
    if degraded_note:
        model = metadata.setdefault("model", {})
        notes = model.setdefault("degraded", [])
        if degraded_note not in notes:
            notes.append(degraded_note)
    if mode == "pdf_text_fallback":
        _tidy_tree_titles(document)
    return document


def _run_pipeline(
    input_path: str,
    pdf_path: Optional[str],
    base_config: Config,
    input_name: str,
    pdf_name: Optional[str],
    mode: str,
    degraded_note: Optional[str] = None,
    page_heuristic_threshold: Optional[float] = None,
    artifacts_dir: Optional[str] = None,
) -> Dict[str, Any]:
    started = time.monotonic()
    _LOG.info("pipeline start mode=%s input=%s pdf=%s offline=%s", mode, os.path.basename(input_name), os.path.basename(pdf_name) if pdf_name else "-", base_config.offline)
    config = replace(
        base_config,
        input_path=input_path,
        output_path=None,
        pdf_path=pdf_path,
        artifacts_dir=base_config.artifacts_dir or artifacts_dir or (input_path + ".artifacts"),
    )
    if page_heuristic_threshold is not None:
        config.page_heuristic_threshold = page_heuristic_threshold
    document = parse_pdf_book(config)
    document = _sanitize_document(
        document, input_name, pdf_name, mode, degraded_note=degraded_note
    )
    metadata = document.get("metadata") or {}
    matching = metadata.get("matching") or {}
    _LOG.info(
        "pipeline done mode=%s pages=%s toc_pages=%s catalog=%s matched=%s inferred=%s unmatched=%s elapsed=%.1fs",
        mode, document.get("page_count"), document.get("toc_pages"),
        matching.get("catalog_count"), matching.get("matched_count"),
        matching.get("inferred_count"), matching.get("unmatched_content_count"),
        time.monotonic() - started,
    )
    return document


def _run_parse_job(
    files: Sequence[Tuple[str, bytes]], base_config: Config,
    mineru_dir: Optional[str], force_mineru: bool,
) -> Tuple[Dict[str, Any], str]:
    started = time.monotonic()
    _LOG.info(
        "parse job start files=%s force_mineru=%s online=%s",
        [name for name, _ in files], force_mineru, not base_config.offline,
    )
    try:
        result = _parse_uploads(files, base_config, mineru_dir, force_mineru)
    except Exception:
        _LOG.exception("parse job failed elapsed=%.1fs", time.monotonic() - started)
        raise
    _LOG.info("parse job finished source=%s elapsed=%.1fs", result[1], time.monotonic() - started)
    return result


def _parse_uploads(
    files: Sequence[Tuple[str, bytes]],
    base_config: Config,
    mineru_dir: Optional[str] = None,
    force_mineru: bool = False,
    cache_dir: Optional[str] = None,
) -> Tuple[Dict[str, Any], str]:
    """处理上传文件，返回 (document, source_mode)。"""
    if not files:
        raise ValueError("没有收到文件，请上传 PDF 或 MinerU content_list JSON。")

    pdf_file: Optional[Tuple[str, bytes]] = None
    json_file: Optional[Tuple[str, bytes]] = None
    pdf_count = 0
    json_count = 0
    for filename, payload in files:
        lower = filename.lower()
        if lower.endswith(".pdf") or payload[:4] == b"%PDF":
            pdf_count += 1
            pdf_file = (filename, payload)
        elif lower.endswith(".json") or payload.lstrip()[:1] in (b"{", b"["):
            json_count += 1
            if json_file is None or "content_list" in lower:
                json_file = (filename, payload)

    if pdf_count > 1 or json_count > 1:
        raise ValueError("每次请求只能上传一个 PDF 或一个 MinerU v2 content_list JSON。")
    if pdf_file and json_file:
        raise ValueError("请只上传 PDF 或 MinerU v2 content_list JSON 其中一种，避免解析来源不明确。")

    with tempfile.TemporaryDirectory(prefix="pdfbookparser-") as tmp:
        pdf_path: Optional[str] = None
        pdf_name: Optional[str] = None
        pdf_sha256: Optional[str] = None
        if pdf_file:
            pdf_name = _safe_name(pdf_file[0])
            pdf_path = os.path.join(tmp, pdf_name)
            with open(pdf_path, "wb") as fh:
                fh.write(pdf_file[1])
            pdf_sha256 = _sha256_file(pdf_path)

        if json_file:
            json_name = _safe_name(json_file[0])
            try:
                data = json.loads(json_file[1].decode("utf-8-sig"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise ValueError("JSON 无法解析：%s" % exc) from exc

            if _looks_like_document(data):
                return (
                    _sanitize_document(
                        data, json_name, pdf_name, "parsed_result"
                    ),
                    "parsed_result",
                )

            input_path = os.path.join(tmp, json_name)
            with open(input_path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False)
            document = _run_pipeline(
                input_path=input_path,
                pdf_path=pdf_path,
                base_config=base_config,
                input_name=json_name,
                pdf_name=pdf_name,
                mode="mineru_json",
            )
            return document, "mineru_json"

        if pdf_path is None:
            raise ValueError("仅支持 PDF 或 JSON 文件。")

        assert pdf_sha256 is not None
        final_key = _result_cache_key(pdf_sha256, base_config)

        def save_final(document: Dict[str, Any]) -> Dict[str, Any]:
            try:
                _store_result_cache(final_key, pdf_sha256, document, cache_dir)
            except OSError:
                _LOG.exception("could not persist structured-result cache key=%s", final_key[:12])
            return document

        def process_content(content: Any, input_name: str, mode: str) -> Dict[str, Any]:
            input_path = os.path.join(tmp, "content_list_v2.json")
            with open(input_path, "w", encoding="utf-8") as fh:
                json.dump(content, fh, ensure_ascii=False)
            return _run_pipeline(
                input_path=input_path,
                pdf_path=pdf_path,
                base_config=base_config,
                input_name=input_name,
                pdf_name=pdf_name,
                mode=mode,
                artifacts_dir=os.path.join(_cache_root(cache_dir), "results", final_key + ".artifacts"),
            )

        if not force_mineru:
            cached_document = _read_result_cache(final_key, pdf_sha256, cache_dir)
            if cached_document is not None:
                _LOG.info("structured-result cache hit pdf_sha256=%s key=%s", pdf_sha256[:12], final_key[:12])
                return (
                    _sanitize_document(cached_document, pdf_name or "upload.pdf", pdf_name, "result_cache"),
                    "result_cache",
                )
            _LOG.info("structured-result cache miss pdf_sha256=%s key=%s", pdf_sha256[:12], final_key[:12])

            cached_content = _read_mineru_cache(pdf_sha256, cache_dir)
            if cached_content is not None:
                _LOG.info("MinerU intermediate cache hit pdf_sha256=%s", pdf_sha256[:12])
                document = process_content(cached_content, (pdf_name or "upload.pdf") + "_content_list_v2.json", "mineru_cache")
                return save_final(document), "mineru_cache"
            _LOG.info("MinerU intermediate cache miss pdf_sha256=%s", pdf_sha256[:12])

            artifact = _find_mineru_artifact(pdf_path, mineru_dir=mineru_dir)
            if artifact:
                json_path, _origin_pdf = artifact
                try:
                    with open(json_path, "r", encoding="utf-8-sig") as fh:
                        content = json.load(fh)
                except (OSError, ValueError) as exc:
                    raise RuntimeError("本机 MinerU 缓存 JSON 无法读取。") from exc
                if detect_format(content) == "v2":
                    try:
                        _store_mineru_cache(pdf_sha256, content, cache_dir)
                    except OSError:
                        _LOG.exception("could not persist local MinerU artifact cache")
                    document = process_content(content, os.path.basename(json_path), "mineru_artifact")
                    return save_final(document), "mineru_artifact"
                _LOG.warning("ignoring local MinerU artifact with non-v2 format file=%s", json_path)

        if force_mineru and not base_config.mineru_api_token:
            raise ValueError(
                "强制重新解析需要 MinerU API Token；请在 config.local.json 配置 mineru_api_token 并重启服务。"
            )

        if base_config.mineru_api_token:
            content = _mineru_parse_pdf(
                pdf_path, pdf_name or "upload.pdf", base_config.mineru_api_token
            )
            try:
                _store_mineru_cache(pdf_sha256, content, cache_dir)
            except OSError:
                _LOG.exception("could not persist MinerU API cache pdf_sha256=%s", pdf_sha256[:12])
            document = process_content(content, (pdf_name or "upload.pdf") + "_content_list_v2.json", "mineru_api")
            return save_final(document), "mineru_api"

        raise ValueError("未配置 MinerU API，也未找到 v2 解析产物；纯 PDF 文本降级已关闭，请配置 PDFBP_MINERU_API_TOKEN。")


# ------------------------------------------------------------------ HTTP 服务


class _Handler(BaseHTTPRequestHandler):
    server_version = "pdfbookparser/" + __version__
    protocol_version = "HTTP/1.1"

    # 由 _BookServer 注入
    offline = True
    mineru_dir: Optional[str] = None
    sample_path: Optional[str] = None
    base_config: Config = Config()

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        if self.path.startswith("/api/jobs/"):
            return  # 前端定期查询任务状态；任务本身另有开始/结束日志。
        print("[pdfbookparser] %s - %s" % (self.address_string(), fmt % args))

    # ----------------------------------------------------------------- GET
    def do_GET(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        try:
            if path == "/api/artifacts":
                self._serve_artifact_list()
            elif path.startswith("/api/artifacts/"):
                self._serve_artifact_resource(path)
            elif path == "/api/library":
                self._serve_library()
            elif path == "/api/search":
                self._serve_search()
            elif path == "/api/toc":
                self._serve_toc()
            elif path == "/api/section":
                self._serve_section()
            elif path in ("/", "/index.html"):
                self._serve_static("index.html")
            elif path in (
                "/debug.html",
                "/debug.js",
                "/debug.css",
                "/search.html",
                "/search.js",
                "/search.css",
            ):
                self._serve_static(path.lstrip("/"))
            elif path.startswith("/static/"):
                self._serve_static(path[len("/static/") :])
            elif path == "/api/sample":
                self._serve_sample()
            elif path == "/api/health":
                config = self.base_config
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "version": __version__,
                        "offline": self.offline,
                        "sample": bool(self.sample_path),
                        "llm_ready": config.llm_ready,
                        "vlm_ready": config.vlm_ready,
                        "embedding_ready": config.embedding_ready,
                        "llm_base_url": config.llm_base_url,
                        "llm_model": config.llm_model,
                        "vlm_model": config.vlm_model,
                        "embedding_model": config.embedding_model,
                        "enable_vlm": config.enable_vlm,
                        "catalog_gap_fill": config.catalog_gap_fill,
                        "expand_title_candidates": config.expand_title_candidates,
                        "key_configured": bool(
                            config.llm_base_url and config.llm_api_key
                        ),
                        "mineru_api_configured": bool(config.mineru_api_token),
                    },
                )
            elif path.startswith("/api/jobs/"):
                job_id = path.rsplit("/", 1)[-1]
                self._serve_job(job_id)
            elif path.startswith("/data/") or path in ("/styles.css", "/app.js"):
                self._serve_static(path.lstrip("/"))
            elif path.startswith("/vendor/"):
                self._serve_static(path.lstrip("/"))
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
        except Exception as exc:  # pragma: no cover - 本地服务兜底
            self._send_error(exc)

    def _artifact_runs(self) -> List[Dict[str, Any]]:
        roots = [_PROJECT_ROOT + os.sep + "output", os.path.join(_cache_root(), "results")]
        roots.extend(getattr(self.server, "artifacts_roots", []))
        seen = set()
        runs = []
        self.server.artifacts_by_id = {}
        for root in roots:
            root = os.path.abspath(root)
            if not os.path.isdir(root):
                continue
            for current, directories, files in os.walk(root):
                directories[:] = [name for name in directories if not name.startswith(".")]
                if not current.endswith(".artifacts"):
                    continue
                if "summary.md" not in files and "00_run.json" not in files:
                    continue
                real_path = os.path.realpath(current)
                if real_path in seen:
                    continue
                seen.add(real_path)
                identifier = hashlib.sha256(real_path.encode("utf-8")).hexdigest()[:20]
                self.server.artifacts_by_id[identifier] = real_path
                try:
                    relative = os.path.relpath(current, root)
                except ValueError:
                    relative = os.path.basename(current)
                display_name = relative if relative != "." else os.path.basename(current)
                modified = os.path.getmtime(current)
                run = self._artifact_run_info(current, files)
                runs.append({
                    "id": identifier,
                    "name": display_name,
                    "modified": modified,
                    "toc_pages": run.get("toc_pages"),
                    "entry_count": run.get("entry_count"),
                    "matched_count": run.get("matched_count"),
                })
        runs.sort(key=lambda item: item["modified"], reverse=True)
        return runs

    @staticmethod
    def _artifact_run_info(directory: str, files: Sequence[str]) -> Dict[str, Any]:
        info: Dict[str, Any] = {}
        if "01_page_classification.json" in files:
            try:
                with open(os.path.join(directory, "01_page_classification.json"), "r", encoding="utf-8") as stream:
                    classification = json.load(stream)
                info["toc_pages"] = classification.get("scan", {}).get("toc_pdf_pages")
            except (OSError, ValueError, TypeError):
                pass
        if "03_toc_tree.json" in files:
            try:
                with open(os.path.join(directory, "03_toc_tree.json"), "r", encoding="utf-8") as stream:
                    tree = json.load(stream)
                info["entry_count"] = len(tree.get("items", []))
            except (OSError, ValueError, TypeError):
                pass
        if "04_matching.json" in files:
            try:
                with open(os.path.join(directory, "04_matching.json"), "r", encoding="utf-8") as stream:
                    matching = json.load(stream)
                info["matched_count"] = matching.get("stats", {}).get("matched_count")
                info.setdefault("entry_count", matching.get("stats", {}).get("catalog_count"))
            except (OSError, ValueError, TypeError):
                pass
        if "summary.md" in files:
            try:
                with open(os.path.join(directory, "summary.md"), "r", encoding="utf-8") as stream:
                    summary = stream.read()
                if "toc_pages" not in info:
                    match = re.search(r"目录页（PDF 页）：([^\n]*)", summary)
                    if match:
                        info["toc_pages"] = [
                            int(value) for value in re.findall(r"\d+", match.group(1))
                        ]
                if "entry_count" not in info:
                    match = re.search(r"目录条目：\s*(\d+)", summary)
                    if match:
                        info["entry_count"] = int(match.group(1))
                if "matched_count" not in info:
                    match = re.search(r"匹配：\s*(\d+)\s*/", summary)
                    if match:
                        info["matched_count"] = int(match.group(1))
            except OSError:
                pass
        return info

    def _serve_artifact_list(self) -> None:
        self._send_json(HTTPStatus.OK, {"ok": True, "runs": self._artifact_runs()})

    def _serve_artifact_resource(self, path: str) -> None:
        parts = path.split("/")
        if len(parts) != 5 or parts[:3] != ["", "api", "artifacts"]:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
            return
        identifier, resource = parts[3], parts[4]
        directory = getattr(self.server, "artifacts_by_id", {}).get(identifier)
        if not directory:
            # 服务重启后浏览器可能直接带着旧 id 请求，先重建索引再查一次
            self._artifact_runs()
            directory = self.server.artifacts_by_id.get(identifier)
        if not directory:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Unknown artifact run"})
            return
        if resource == "pdf":
            run_path = os.path.join(directory, "00_run.json")
            try:
                with open(run_path, "r", encoding="utf-8") as stream:
                    pdf_path = json.load(stream).get("pdf")
            except (OSError, ValueError, TypeError):
                pdf_path = None
            if (
                not pdf_path
                or not str(pdf_path).lower().endswith(".pdf")
                or not os.path.isfile(pdf_path)
            ):
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "PDF 不可用"})
                return
            self._send_file(pdf_path, "application/pdf")
            return
        if resource not in _ARTIFACT_FILES:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Artifact file not allowed"})
            return
        target = os.path.join(directory, resource)
        if not os.path.isfile(target):
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Artifact file not found"})
            return
        content_type = "application/json; charset=utf-8" if resource.endswith(".json") else "text/plain; charset=utf-8"
        self._send_file(target, content_type)

    def _index_database(self) -> Optional[str]:
        path = getattr(
            self.server,
            "index_db",
            os.path.join(_PROJECT_ROOT, DEFAULT_DB),
        )
        backend_name = getattr(self.server, "retrieval_backend", "es")
        if (
            backend_name == "sqlite"
            and (not path or not os.path.isfile(path))
        ):
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"ok": False, "error": "检索索引不存在：%s" % path},
            )
            return None
        return path

    def _query_params(self) -> Dict[str, str]:
        parsed = parse_qs(urlparse(self.path).query, keep_blank_values=True)
        return {
            key: values[-1]
            for key, values in parsed.items()
            if values
        }

    def _serve_library(self) -> None:
        db = self._index_database()
        if db is None:
            return
        try:
            selection = select_backend(
                getattr(self.server, "retrieval_backend", "es"),
                db,
                config=self.base_config,
                explicit=getattr(
                    self.server,
                    "retrieval_backend_explicit",
                    False,
                ),
                create=False,
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": str(exc)},
            )
            return
        backend = selection.backend
        try:
            books = list_books(db, backend=backend)
        except Exception as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": str(exc)},
            )
            return
        finally:
            if hasattr(backend, "close"):
                backend.close()
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "books": books,
                "warnings": [selection.warning] if selection.warning else [],
            },
        )

    def _serve_search(self) -> None:
        db = self._index_database()
        if db is None:
            return
        params = self._query_params()
        try:
            selection = select_backend(
                getattr(self.server, "retrieval_backend", "es"),
                db,
                config=self.base_config,
                explicit=getattr(
                    self.server,
                    "retrieval_backend_explicit",
                    False,
                ),
                create=False,
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": str(exc)},
            )
            return
        backend = selection.backend
        try:
            query = (params.get("q") or "").strip()
            if not query:
                raise ValueError("参数 q 不能为空")
            top_k = int(params.get("top_k") or 5)
            if top_k < 1 or top_k > 50:
                raise ValueError("top_k 必须在 1–50 之间")
            mode = params.get("mode") or "hybrid_hier"
            if mode not in {"bm25", "vector", "hybrid", "hybrid_hier"}:
                raise ValueError("mode 参数非法")
            expand = params.get("expand") or "chunk"
            if expand not in {"chunk", "section"}:
                raise ValueError("expand 参数非法")
            book_id = params.get("book_id") or None
            gateway = ModelGateway(self.base_config)
            result = search(
                db,
                query,
                top_k=top_k,
                mode=mode,
                book_ids=[book_id] if book_id else None,
                scope_node_id=params.get("scope") or None,
                expand=expand,
                gateway=gateway,
                backend=backend,
            )
        except (TypeError, ValueError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": str(exc)},
            )
            return
        finally:
            if hasattr(backend, "close"):
                backend.close()
        if result.get("error"):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, **result},
            )
            return
        if selection.warning:
            result.setdefault("warnings", []).insert(0, selection.warning)
        self._send_json(HTTPStatus.OK, {"ok": True, **result})

    def _serve_toc(self) -> None:
        db = self._index_database()
        if db is None:
            return
        params = self._query_params()
        try:
            selection = select_backend(
                getattr(self.server, "retrieval_backend", "es"),
                db,
                config=self.base_config,
                explicit=getattr(
                    self.server,
                    "retrieval_backend_explicit",
                    False,
                ),
                create=False,
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": str(exc)},
            )
            return
        backend = selection.backend
        try:
            book_id = (params.get("book_id") or "").strip()
            if not book_id:
                raise ValueError("参数 book_id 不能为空")
            depth_value = params.get("depth")
            depth = int(depth_value) if depth_value not in (None, "") else None
            if depth is not None and (depth < 0 or depth > 50):
                raise ValueError("depth 必须在 0–50 之间")
            result = get_toc(
                db,
                book_id,
                node_id=params.get("node_id") or None,
                max_depth=depth,
                backend=backend,
            )
        except (TypeError, ValueError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": str(exc)},
            )
            return
        finally:
            if hasattr(backend, "close"):
                backend.close()
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                **result,
                "warnings": [selection.warning] if selection.warning else [],
            },
        )

    def _serve_section(self) -> None:
        db = self._index_database()
        if db is None:
            return
        params = self._query_params()
        try:
            selection = select_backend(
                getattr(self.server, "retrieval_backend", "es"),
                db,
                config=self.base_config,
                explicit=getattr(
                    self.server,
                    "retrieval_backend_explicit",
                    False,
                ),
                create=False,
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": str(exc)},
            )
            return
        backend = selection.backend
        try:
            node_id = (params.get("node_id") or "").strip()
            if not node_id:
                raise ValueError("参数 node_id 不能为空")
            max_chars = int(params.get("max_chars") or 12000)
            if max_chars < 1 or max_chars > 200000:
                raise ValueError("max_chars 必须在 1–200000 之间")
            result = read_section(
                db,
                node_id,
                include_descendants=(
                    (params.get("descendants") or "").lower()
                    in {"1", "true", "yes"}
                ),
                max_chars=max_chars,
                backend=backend,
            )
        except (TypeError, ValueError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": str(exc)},
            )
            return
        finally:
            if hasattr(backend, "close"):
                backend.close()
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                **result,
                "warnings": [selection.warning] if selection.warning else [],
            },
        )

    def _send_file(self, path: str, content_type: str) -> None:
        with open(path, "rb") as stream:
            data = stream.read()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    # ----------------------------------------------------------------- POST
    def do_POST(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        if path != "/api/parse":
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                raise ValueError("请求内容为空。")
            if length > _MAX_UPLOAD_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"ok": False, "error": "文件过大，请控制在 200 MB 以内。"},
                )
                return

            body = self.rfile.read(length)
            files, _fields = self._parse_multipart(body)
            force_mineru = _fields.get("force_mineru", "").lower() in {"1", "true", "yes"}
            with _JOBS_LOCK:
                # Completed futures hold full parsed documents in memory; discard them
                # when a new upload arrives, and bound concurrent uploads to the worker count.
                for old_id in [key for key, job in _JOBS.items() if job.done()]:
                    del _JOBS[old_id]
                if sum(not job.done() for job in _JOBS.values()) >= 2:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "当前解析任务已满，请稍后重试。"})
                    return
                job_id = uuid.uuid4().hex
                future = _JOB_EXECUTOR.submit(
                    _run_parse_job, files, self.base_config, self.mineru_dir, force_mineru
                )
                _JOBS[job_id] = future
            _LOG.info("accepted parse job id=%s files=%s", job_id[:8], [name for name, _ in files])
            self._send_json(
                HTTPStatus.ACCEPTED,
                {"ok": True, "job_id": job_id, "status": "queued"},
            )
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:  # pragma: no cover - 本地服务兜底
            self._send_error(exc)

    # ------------------------------------------------------------- helpers
    def _serve_job(self, job_id: str) -> None:
        with _JOBS_LOCK:
            future = _JOBS.get(job_id)
        if future is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "解析任务不存在或已过期。"})
            return
        if not future.done():
            self._send_json(HTTPStatus.OK, {"ok": True, "status": "running"})
            return
        try:
            document, mode = future.result()
            self._send_json(HTTPStatus.OK, {"ok": True, "status": "done", "document": document, "source": mode})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "status": "failed", "error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "status": "failed", "error": "解析失败：%s" % exc})

    def _parse_multipart(
        self, body: bytes
    ) -> Tuple[List[Tuple[str, bytes]], Dict[str, str]]:
        content_type = self.headers.get("Content-Type") or ""
        if "multipart/form-data" not in content_type:
            raise ValueError("请使用 multipart/form-data 上传文件。")

        raw = (
            b"Content-Type: "
            + content_type.encode("utf-8")
            + b"\r\nMIME-Version: 1.0\r\n\r\n"
            + body
        )
        message = BytesParser(policy=policy.default).parsebytes(raw)
        files: List[Tuple[str, bytes]] = []
        fields: Dict[str, str] = {}
        if not message.is_multipart():
            raise ValueError("上传内容不是有效的 multipart 表单。")

        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if filename:
                files.append((_safe_name(filename), payload))
            elif name:
                charset = part.get_content_charset() or "utf-8"
                fields[name] = payload.decode(charset, errors="replace")
        return files, fields

    def _serve_static(self, relative: str) -> None:
        static_root = os.path.realpath(_STATIC_DIR)
        path = os.path.realpath(os.path.join(static_root, relative.lstrip("/")))
        try:
            inside = os.path.commonpath([static_root, path]) == static_root
        except ValueError:
            inside = False
        if not inside or not os.path.isfile(path):
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
            return
        content_type = _STATIC_TYPES.get(
            os.path.splitext(path)[1].lower(), "application/octet-stream"
        )
        with open(path, "rb") as fh:
            data = fh.read()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _serve_sample(self) -> None:
        path = self.sample_path
        if not path or not os.path.isfile(path):
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {
                    "ok": False,
                    "error": "未找到内置示例。请上传 PDF 或 MinerU content_list JSON。",
                },
            )
            return
        with open(path, "r", encoding="utf-8") as fh:
            document = json.load(fh)
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "document": document,
                "source": "sample",
                "elapsed_ms": 0,
            },
        )

    def _send_json(self, status: HTTPStatus, payload: Any) -> None:
        data = _json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_error(self, exc: Exception) -> None:
        traceback.print_exc()
        self._send_json(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            {
                "ok": False,
                "error": "解析失败：%s" % exc,
                "detail": exc.__class__.__name__,
            },
        )


class _BookServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: Tuple[str, int],
        base_config: Config,
        mineru_dir: Optional[str] = None,
        sample_path: Optional[str] = None,
        artifacts_roots: Optional[Sequence[str]] = None,
        index_db: Optional[str] = None,
        retrieval_backend: Optional[str] = None,
        retrieval_backend_explicit: bool = False,
    ):
        super().__init__(address, _Handler)
        _Handler.offline = base_config.offline
        _Handler.base_config = base_config
        _Handler.mineru_dir = mineru_dir
        _Handler.sample_path = sample_path
        self.artifacts_roots = [os.path.abspath(root) for root in (artifacts_roots or [])]
        self.artifacts_by_id: Dict[str, str] = {}
        self.index_db = os.path.abspath(
            index_db or os.path.join(_PROJECT_ROOT, DEFAULT_DB)
        )
        self.retrieval_backend = (
            retrieval_backend or base_config.retrieval_backend
        )
        self.retrieval_backend_explicit = retrieval_backend_explicit


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pdfbookparser.server",
        description="启动 PDFBookParser 展示与解析服务",
    )
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=8765, help="端口，默认 8765")
    parser.add_argument(
        "--config",
        default=None,
        help="JSON 配置文件；未指定时读取 PDFBP_* 环境变量",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="允许调用已配置的 LLM/VLM，默认强制离线规则路径",
    )
    parser.add_argument(
        "--mineru-dir",
        default=None,
        help="MinerU 产物目录，默认读取 ~/MinerU 或 PDFBP_MINERU_DIR",
    )
    parser.add_argument(
        "--artifacts-root",
        action="append",
        default=[],
        help="额外扫描的 artifacts 根目录（可重复指定）",
    )
    parser.add_argument(
        "--index-db",
        default=os.path.join(_PROJECT_ROOT, DEFAULT_DB),
        help="结构化检索 SQLite 索引路径",
    )
    parser.add_argument(
        "--backend",
        choices=["sqlite", "es"],
        default=None,
        help="结构化检索后端",
    )
    parser.add_argument("--es-url")
    parser.add_argument("--es-api-key")
    parser.add_argument("--es-user")
    parser.add_argument("--es-password")
    parser.add_argument("--es-index-prefix")
    parser.add_argument("--es-analyzer", choices=["auto", "ik", "cjk"])
    parser.add_argument("--es-use-proxy", choices=["auto", "true", "false"])
    parser.add_argument("--es-timeout", type=float)
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = parser.parse_args(argv)

    log_level = os.environ.get("PDFBP_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%H:%M:%S",
    )

    base_config = Config.load(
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
    base_config.offline = not args.online

    sample = _sample_path()
    server = _BookServer(
        (args.host, args.port),
        base_config=base_config,
        mineru_dir=args.mineru_dir,
        sample_path=sample,
        artifacts_roots=args.artifacts_root,
        index_db=args.index_db,
        retrieval_backend=args.backend,
        retrieval_backend_explicit=args.backend is not None,
    )
    url = "http://%s:%d/" % (args.host, args.port)
    mode = "在线模型可用" if (base_config.llm_ready or base_config.vlm_ready) else "离线规则路径"
    if not base_config.offline and not (base_config.llm_ready or base_config.vlm_ready):
        mode = "离线降级（未检测到完整模型配置）"
    print("PDFBookParser %s" % __version__)
    print("  展示页面: %s" % url)
    print("  解析模式: %s" % mode)
    print("  示例书卷: %s" % (os.path.basename(sample) if sample else "未找到"))
    print("  按 Ctrl+C 停止")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
