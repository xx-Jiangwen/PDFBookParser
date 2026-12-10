"""MinerU cloud/self-hosted clients with one canonical v2 result format."""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from .config import Config
from .mineru import detect_format

CLOUD_API = "https://mineru.net/api/v4"
class MineruUnavailable(RuntimeError):
    """A MinerU provider cannot be reached before accepting a task."""


class _FileUploadRequest(urllib.request.Request):
    def has_header(self, header_name: str) -> bool:
        if header_name.lower() == "content-type" and not self.headers.get(
            "Content-type"
        ):
            return True
        return super().has_header(header_name)


def _error_detail(exc: Exception) -> str:
    if isinstance(exc, urllib.error.URLError):
        return str(exc.reason)
    return str(exc)


def _opener_for_url(url: str, bypass_proxy: bool):
    if bypass_proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return None


def _json_request(
    url: str,
    *,
    method: str = "GET",
    payload: Optional[Mapping[str, Any]] = None,
    headers: Optional[Mapping[str, str]] = None,
    timeout: float = 60,
    bypass_proxy: bool = False,
) -> Any:
    body = (
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if payload is not None
        else None
    )
    request = urllib.request.Request(
        url,
        data=body,
        headers=dict(headers or {}),
        method=method,
    )
    try:
        opener = _opener_for_url(url, bypass_proxy)
        open_call = opener.open if opener is not None else urllib.request.urlopen
        with open_call(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError("MinerU 请求失败（HTTP %s）：%s" % (exc.code, url)) from exc
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        raise MineruUnavailable(
            "无法连接 MinerU：%s（%s）" % (url, _error_detail(exc))
        ) from exc
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError("MinerU 返回非 JSON 响应：%s" % url) from exc
    return value


def _put_file(
    url: str,
    data: bytes,
    *,
    headers: Optional[Mapping[str, str]] = None,
    timeout: float = 120,
    bypass_proxy: bool = False,
) -> None:
    if bypass_proxy:
        parsed = urllib.parse.urlsplit(url)
        connection_class = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        connection = connection_class(parsed.hostname, port, timeout=timeout)
        path = urllib.parse.urlunsplit(
            ("", "", parsed.path or "/", parsed.query, "")
        )
        try:
            connection.putrequest(
                "PUT",
                path,
                skip_accept_encoding=True,
            )
            for name, value in (headers or {}).items():
                connection.putheader(name, value)
            connection.putheader("Content-Length", str(len(data)))
            connection.endheaders()
            connection.send(data)
            response = connection.getresponse()
            response.read()
            if response.status < 200 or response.status >= 300:
                raise RuntimeError(
                    "MinerU 文件上传失败（HTTP %s）" % response.status
                )
        except (OSError, socket.timeout) as exc:
            raise MineruUnavailable(
                "MinerU 文件上传连接失败：%s" % _error_detail(exc)
            ) from exc
        finally:
            connection.close()
        return
    request = _FileUploadRequest(
        url,
        data=data,
        headers=dict(headers or {}),
        method="PUT",
    )
    try:
        opener = _opener_for_url(url, bypass_proxy)
        open_call = opener.open if opener is not None else urllib.request.urlopen
        with open_call(request, timeout=timeout) as response:
            if response.status < 200 or response.status >= 300:
                raise RuntimeError(
                    "MinerU 文件上传失败（HTTP %s）" % response.status
                )
    except urllib.error.HTTPError as exc:
        raise RuntimeError("MinerU 文件上传失败（HTTP %s）" % exc.code) from exc
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        raise MineruUnavailable(
            "MinerU 文件上传连接失败：%s" % _error_detail(exc)
        ) from exc


def _read_url(
    url: str,
    *,
    timeout: float = 120,
    bypass_proxy: bool = False,
) -> bytes:
    try:
        opener = _opener_for_url(url, bypass_proxy)
        open_call = opener.open if opener is not None else urllib.request.urlopen
        with open_call(url, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError("MinerU 结果下载失败（HTTP %s）" % exc.code) from exc
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        raise RuntimeError("MinerU 结果下载连接失败：%s" % _error_detail(exc)) from exc


def select_cloud_content(archive: zipfile.ZipFile) -> Any:
    names = [
        name
        for name in archive.namelist()
        if name.endswith("_content_list_v2.json")
    ]
    names += [
        name
        for name in archive.namelist()
        if name.endswith("_content_list.json") and name not in names
    ]
    for name in names:
        try:
            content = json.loads(archive.read(name).decode("utf-8-sig"))
        except (UnicodeDecodeError, ValueError):
            continue
        if detect_format(content) == "v2":
            return content
    raise RuntimeError("MinerU 结果压缩包中没有 MinerU v2 content_list JSON")


def _local_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(
            text for text in (_local_text(item) for item in value) if text
        ).strip()
    if isinstance(value, dict):
        for key in ("content", "text"):
            if key in value:
                return _local_text(value[key])
    return ""


def _normalize_index_text(text: str) -> str:
    lines = []
    for raw_line in text.splitlines():
        line = re.sub(r"^\s*[-*]\s*", "", raw_line).strip()
        if not line:
            continue
        line = line.replace("**", "").strip()
        match = re.match(r"^(.*?)(?:\s*[…\.·\s]+)?\s*(\d+)\s*$", line)
        if match:
            title = match.group(1).rstrip(" .·")
            line = "%s %s %s" % (title, "." * 24, match.group(2))
        lines.append(line)
    return "\n".join(lines)


def _scale_bbox(value: Any) -> Any:
    if not isinstance(value, list) or len(value) != 4:
        return value
    try:
        numbers = [float(item) for item in value]
    except (TypeError, ValueError):
        return value
    if numbers and max(numbers) <= 1.0:
        return [round(number * 1000) for number in numbers]
    return value


def canonicalize_local_content(data: Mapping[str, Any]) -> Any:
    """Convert MinerU 4 self-hosted middle JSON to project v2 content lists."""
    raw_pages = data.get("pages")
    if not isinstance(raw_pages, list):
        raise ValueError("本地 MinerU 结果缺少 pages")
    type_map = {
        "doc_title": "title",
        "paragraph_title": "title",
        "text": "paragraph",
        "index": "paragraph",
        "figure": "image",
        "equation_interline": "interline_equation",
        "chart": "image",
        "footnote": "page_footnote",
    }
    pages = []
    for page in raw_pages:
        raw_blocks = page if isinstance(page, list) else page.get("blocks", [])
        blocks = []
        for raw in raw_blocks:
            if not isinstance(raw, dict):
                continue
            raw_type = str(raw.get("type") or "")
            block_type = type_map.get(raw_type, raw_type)
            text = _local_text(raw.get("content"))
            if block_type == "title":
                text = text.replace("**", "").strip()
            if raw_type == "index":
                text = _normalize_index_text(text)
            elif block_type == "page_number":
                text = re.sub(r"\s*[—–-]\s*$", "", text).strip()
            block = {
                "type": block_type,
                "content": text,
                "bbox": _scale_bbox(raw.get("bbox")),
            }
            if isinstance(raw.get("level"), int):
                block["level"] = raw["level"]
            if text or block_type in {
                "image",
                "table",
                "interline_equation",
            }:
                blocks.append(block)
        pages.append(blocks)
    return pages


def _select_local_content(archive: zipfile.ZipFile) -> Any:
    for name in ("structured_content.json", "middle_json.json"):
        if name not in archive.namelist():
            continue
        try:
            data = json.loads(archive.read(name).decode("utf-8-sig"))
        except (UnicodeDecodeError, ValueError):
            continue
        if isinstance(data, dict):
            return canonicalize_local_content(data)
    raise RuntimeError(
        "本地 MinerU 结果中没有受支持的 structured_content/middle_json"
    )


def local_health(config: Config) -> Dict[str, Any]:
    if not config.mineru_local_url:
        raise MineruUnavailable("未配置 mineru_local_url")
    try:
        data = _json_request(
            config.mineru_local_url + "/v1/health",
            timeout=min(8.0, config.mineru_timeout),
            bypass_proxy=True,
        )
    except RuntimeError as exc:
        raise MineruUnavailable("本地 MinerU health 失败：%s" % exc) from exc
    if not isinstance(data, dict) or data.get("status") != "ok":
        raise MineruUnavailable("本地 MinerU health 响应异常")
    return data


def parse_local_pdf(
    pdf_path: str,
    pdf_name: str,
    config: Config,
) -> Tuple[Any, Dict[str, Any]]:
    """Submit one PDF to self-hosted MinerU and canonicalize the result."""
    health = local_health(config)
    raw = Path(pdf_path).read_bytes()
    payload = {
        "tier": config.mineru_tier,
        "ocr_mode": "auto",
        "output_formats": ["default"],
        "files": [
            {
                "file_name": pdf_name,
                "bytes": len(raw),
                "sha256sum": hashlib.sha256(raw).hexdigest(),
                "page_range": config.mineru_page_range or None,
            }
        ],
    }
    created = _json_request(
        config.mineru_local_url + "/v1/tasks",
        method="POST",
        payload=payload,
        headers={"Content-Type": "application/json"},
        timeout=60,
        bypass_proxy=True,
    )
    if not isinstance(created, dict) or not created.get("task_id"):
        raise RuntimeError("本地 MinerU 未返回 task_id")
    task_id = str(created["task_id"])
    file_row = (created.get("files") or [{}])[0]
    upload = file_row.get("upload")
    if isinstance(upload, dict) and upload.get("url"):
        _put_file(
            str(upload["url"]),
            raw,
            headers=upload.get("headers") or {},
            timeout=120,
            bypass_proxy=True,
        )

    deadline = time.monotonic() + config.mineru_timeout
    result_row: Dict[str, Any] = {}
    while time.monotonic() < deadline:
        status = _json_request(
            config.mineru_local_url + "/v1/tasks/" + task_id,
            timeout=60,
            bypass_proxy=True,
        )
        rows = status.get("files") if isinstance(status, dict) else []
        result_row = rows[0] if isinstance(rows, list) and rows else {}
        state = result_row.get("status")
        if state == "completed":
            break
        if state == "failed":
            raise RuntimeError(
                "本地 MinerU 解析失败：%s"
                % (result_row.get("error") or "未知错误")
            )
        time.sleep(2)
    else:
        raise RuntimeError("等待本地 MinerU 解析超时")

    result_url = result_row.get("result_url")
    if not result_url:
        raise RuntimeError("本地 MinerU 完成但未返回 result_url")
    result_url = urllib.parse.urljoin(config.mineru_local_url + "/", str(result_url))
    raw_zip = _read_url(result_url, bypass_proxy=True)
    try:
        archive = zipfile.ZipFile(BytesIO(raw_zip))
    except zipfile.BadZipFile as exc:
        raise RuntimeError("本地 MinerU 返回的 ZIP 无法读取") from exc
    content = _select_local_content(archive)
    return content, {
        "provider": "local",
        "task_id": task_id,
        "tier": config.mineru_tier,
        "parser_version": health.get("version"),
    }


def parse_cloud_pdf(
    pdf_path: str,
    pdf_name: str,
    config: Config,
) -> Tuple[Any, Dict[str, Any]]:
    """Submit one PDF to official MinerU cloud and return canonical v2 JSON."""
    if not config.mineru_api_token:
        raise MineruUnavailable("官方 MinerU 云端未配置 mineru_api_token")
    headers = {
        "Authorization": "Bearer " + config.mineru_api_token,
        "Content-Type": "application/json",
    }
    file_spec: Dict[str, Any] = {
        "name": pdf_name,
        "data_id": uuid.uuid4().hex,
    }
    if config.mineru_page_range:
        file_spec["page_ranges"] = config.mineru_page_range
    result = _json_request(
        CLOUD_API + "/file-urls/batch",
        method="POST",
        payload={
            "files": [file_spec],
            "model_version": "vlm",
        },
        headers=headers,
        timeout=60,
    )
    if not isinstance(result, dict) or result.get("code") != 0:
        message = result.get("msg") if isinstance(result, dict) else "响应格式错误"
        raise RuntimeError("MinerU 云端返回错误：%s" % message)
    data = result.get("data") or {}
    batch_id = data.get("batch_id")
    urls = data.get("file_urls") or []
    if not batch_id or not urls:
        raise RuntimeError("MinerU 云端未返回上传地址或批次编号")
    _put_file(
        str(urls[0]),
        Path(pdf_path).read_bytes(),
        timeout=120,
        bypass_proxy=True,
    )

    deadline = time.monotonic() + config.mineru_timeout
    row: Dict[str, Any] = {}
    while time.monotonic() < deadline:
        polled = _json_request(
            CLOUD_API + "/extract-results/batch/" + str(batch_id),
            headers={"Authorization": "Bearer " + config.mineru_api_token},
            timeout=60,
        )
        rows = (polled.get("data") or {}).get("extract_result") or []
        if isinstance(rows, dict):
            rows = [rows]
        row = next(
            (item for item in rows if item.get("file_name") == pdf_name),
            rows[0] if rows else {},
        )
        if row.get("state") == "done":
            break
        if row.get("state") == "failed":
            raise RuntimeError(
                "MinerU 云端解析失败：%s" % (row.get("err_msg") or "未知错误")
            )
        time.sleep(3)
    else:
        raise RuntimeError("等待 MinerU 云端解析超时")

    zip_url = row.get("full_zip_url")
    if not zip_url:
        raise RuntimeError("MinerU 云端完成但未返回结果 ZIP")
    raw_zip = _read_url(str(zip_url))
    try:
        archive = zipfile.ZipFile(BytesIO(raw_zip))
    except zipfile.BadZipFile as exc:
        raise RuntimeError("MinerU 云端返回的 ZIP 无法读取") from exc
    return select_cloud_content(archive), {
        "provider": "cloud",
        "batch_id": batch_id,
    }


def parse_pdf_with_mineru(
    pdf_path: str,
    pdf_name: str,
    config: Config,
) -> Tuple[Any, Dict[str, Any]]:
    """Parse with local/cloud selection and automatic local-first fallback."""
    backend = config.mineru_backend
    if backend == "local":
        return parse_local_pdf(pdf_path, pdf_name, config)
    if backend == "cloud":
        return parse_cloud_pdf(pdf_path, pdf_name, config)
    if config.mineru_local_url:
        try:
            local_health(config)
        except MineruUnavailable as local_error:
            if not config.mineru_api_token:
                raise MineruUnavailable(str(local_error)) from local_error
        else:
            return parse_local_pdf(pdf_path, pdf_name, config)
    if config.mineru_api_token:
        return parse_cloud_pdf(pdf_path, pdf_name, config)
    raise MineruUnavailable("未配置可用的本地 MinerU 或云端 MinerU Token")


def mineru_configured(config: Config) -> bool:
    """Return whether local or cloud MinerU is configured."""
    return bool(config.mineru_local_url or config.mineru_api_token)
