"""LLM / VLM / Embedding 调用与离线降级。

使用 OpenAI 兼容的 ``/chat/completions`` 与 ``/embeddings`` 接口，仅依赖标准库。
密钥缺失、接口不可用或返回无法解析时，调用方自动使用规则/相似度降级路径。
"""

from __future__ import annotations

import base64
import datetime
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .config import Config
from .models import PAGE_NON_TOC, PAGE_TOC

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_TOC_WORDS = {"toc", "catalog", "contents", "目录", "目录页", "目錄"}
_NON_TOC_WORDS = {
    "non_toc", "nontoc", "non-toc", "not_toc", "not-toc", "nottoc", "not toc",
    "content", "body", "非目录", "非目录页", "正文", "正文页",
}
_LOG = logging.getLogger("pdfbookparser.models")


def extract_json(text: str) -> Optional[Any]:
    """从模型输出中尽力提取 JSON 对象或数组。"""
    if not text:
        return None
    candidate = text.strip()
    fenced = _JSON_BLOCK_RE.search(candidate)
    if fenced:
        candidate = fenced.group(1).strip()

    try:
        return json.loads(candidate)
    except Exception:
        pass

    for opener, closer in (("{", "}"), ("[", "]")):
        start = candidate.find(opener)
        if start < 0:
            continue
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(candidate)):
            ch = candidate[index]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(candidate[start : index + 1])
                    except Exception:
                        break
    return None


def _to_score(value: Any, default: float = 0.6) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, score))


def normalize_page_type(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text in _TOC_WORDS or text.startswith("toc") or "目录页" in text:
        return PAGE_TOC
    if text in _NON_TOC_WORDS or "非目录" in text or "正文" in text:
        return PAGE_NON_TOC
    return None


def _parse_sse_stream(stream: Iterable[Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Parse OpenAI-compatible SSE data lines into content and final usage."""
    parts: List[str] = []
    usage: Optional[Dict[str, Any]] = None
    for raw_line in stream:
        if isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="replace")
        else:
            line = str(raw_line)
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data_text = line[5:].strip()
        if not data_text:
            continue
        if data_text == "[DONE]":
            break
        try:
            data = json.loads(data_text)
        except (TypeError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        error = data.get("error")
        if error:
            raise ValueError("stream error: %s" % error)
        chunk_usage = data.get("usage")
        if isinstance(chunk_usage, dict):
            usage = chunk_usage
        for choice in data.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            content = delta.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                parts.extend(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                )
    return "".join(parts), usage


class ModelGateway:
    """模型能力网关，统一处理提示词、JSON 解析与降级标记。"""

    def __init__(self, config: Config):
        self.config = config
        self.degraded: List[str] = []
        self._llm_failed = False
        self._vlm_failed = False
        self._embedding_failed = False
        self.quota_exhausted = False
        self._embedding_cache: Dict[str, List[float]] = {}
        self.calls = {"llm": 0, "vlm": 0, "embedding": 0}
        self._lock = threading.RLock()
        self._channel_errors = {"llm": 0, "vlm": 0}
        self._model_stream_required: Dict[str, bool] = {}
        self.call_records: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ 能力
    @property
    def llm_available(self) -> bool:
        return self.config.llm_ready and not self._llm_failed

    @property
    def vlm_available(self) -> bool:
        return self.config.vlm_ready and not self._vlm_failed

    @property
    def embedding_available(self) -> bool:
        return self.config.embedding_ready and not self._embedding_failed

    def note(self, message: str) -> None:
        with self._lock:
            if message not in self.degraded:
                self.degraded.append(message)

    # ------------------------------------------------------------------ HTTP
    def _post(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer %s" % self.config.llm_api_key,
            },
        )
        with urllib.request.urlopen(request, timeout=self.config.llm_timeout) as response:
            timer = self._start_request_watchdog(response)
            try:
                raw = response.read().decode("utf-8", errors="replace")
            finally:
                timer.cancel()
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("模型接口返回非 JSON 对象")
        return data

    def _post_stream(
        self,
        url: str,
        payload: Dict[str, Any],
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        stream_payload = dict(payload)
        stream_payload["stream"] = True
        stream_payload["stream_options"] = {"include_usage": True}
        body = json.dumps(stream_payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer %s" % self.config.llm_api_key,
            },
        )
        with urllib.request.urlopen(request, timeout=self.config.llm_timeout) as response:
            timer = self._start_request_watchdog(response)
            try:
                return _parse_sse_stream(response)
            finally:
                timer.cancel()

    def _start_request_watchdog(self, response: Any) -> threading.Timer:
        """Close a response after the configured hard wall-clock limit."""
        def abort() -> None:
            try:
                descriptor = os.dup(response.fileno())
                duplicate = socket.socket(
                    response.fp.raw._sock.family
                    if getattr(getattr(response, "fp", None), "raw", None)
                    else socket.AF_INET,
                    socket.SOCK_STREAM,
                    fileno=descriptor,
                )
                try:
                    duplicate.shutdown(socket.SHUT_RDWR)
                finally:
                    duplicate.close()
            except Exception:
                pass
            try:
                raw = getattr(getattr(response, "fp", None), "raw", None)
                sock = getattr(raw, "_sock", None)
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        sock.close()
                    except OSError:
                        pass
            except Exception:
                pass
            try:
                response.close()
            except Exception:
                pass

        timer = threading.Timer(
            max(1.0, float(self.config.llm_timeout)),
            abort,
        )
        timer.daemon = True
        timer.start()
        return timer

    def _chat_url(self) -> str:
        base = self.config.llm_base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    def _embedding_url(self) -> str:
        base = self.config.llm_base_url.rstrip("/")
        if base.endswith("/embeddings"):
            return base
        return base + "/embeddings"

    def _chat(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        purpose: str,
        channel: str = "llm",
        pages: Optional[List[int]] = None,
    ) -> Optional[str]:
        started = time.monotonic()
        payload = {
            "model": model,
            "messages": messages,
            "temperature": self.config.llm_temperature,
        }
        stream_setting = getattr(
            self.config,
            "vlm_stream" if channel == "vlm" else "llm_stream",
            "auto",
        )
        streamed = self._should_stream(model, channel)
        stream_switched = False
        retries = max(0, int(getattr(self.config, "llm_max_retries", 2)))
        attempt = 0
        while True:
            try:
                with self._lock:
                    self.calls["vlm" if channel == "vlm" else "llm"] += 1
                if streamed:
                    content, usage = self._post_stream(self._chat_url(), payload)
                else:
                    data = self._post(self._chat_url(), payload)
                    choices = data.get("choices") or []
                    message = choices[0].get("message") if choices else None
                    content = message.get("content") if isinstance(message, dict) else None
                    if isinstance(content, list):
                        content = "".join(
                            part.get("text", "") if isinstance(part, dict) else str(part)
                            for part in content
                        )
                    usage = data.get("usage")
                with self._lock:
                    self._channel_errors[channel] = 0
                if not isinstance(content, str) or not content.strip():
                    self._record_failure(
                        messages, model, purpose, channel, pages, attempt,
                        "empty response", time.monotonic() - started,
                        streamed=streamed,
                    )
                    self.note("%s 返回空内容" % purpose)
                    _LOG.warning(
                        "chat channel=%s task=%s status=empty stream=%s elapsed=%.1fs",
                        channel, purpose, streamed, time.monotonic() - started,
                    )
                    return None
                self._record_call(
                    messages, model, purpose, channel, pages, attempt, content,
                    usage,
                    elapsed=time.monotonic() - started,
                    streamed=streamed,
                )
                _LOG.info(
                    "chat channel=%s task=%s status=ok stream=%s elapsed=%.1fs",
                    channel, purpose, streamed, time.monotonic() - started,
                )
                return content
            except urllib.error.HTTPError as exc:
                if exc.code == 403:
                    with self._lock:
                        self.quota_exhausted = True
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                if self.config.llm_api_key:
                    detail = detail.replace(self.config.llm_api_key, "[REDACTED]")
                self._record_failure(
                    messages, model, purpose, channel, pages, attempt,
                    "HTTP %s %s" % (exc.code, detail),
                    time.monotonic() - started,
                    streamed=streamed,
                )
                self.note("%s 调用失败(HTTP %s)%s" % (purpose, exc.code, (": " + detail) if detail else ""))
                _LOG.warning(
                    "chat channel=%s task=%s status=http_%s stream=%s elapsed=%.1fs",
                    channel, purpose, exc.code, streamed, time.monotonic() - started,
                )
                if exc.code in (401, 403, 404):
                    self._mark_failed(channel)
                    return None
                if (
                    stream_setting == "auto"
                    and not streamed
                    and not stream_switched
                    and "stream" in detail.lower()
                ):
                    with self._lock:
                        self._model_stream_required[model] = True
                    streamed = True
                    stream_switched = True
                    self.note("%s 接口要求流式，已自动切换并记住模型 %s" % (purpose, model))
                    continue
                if exc.code == 429 or exc.code >= 500:
                    if attempt < retries:
                        time.sleep(min(8, 0.5 * (2 ** attempt)))
                        attempt += 1
                        continue
                with self._lock:
                    self._channel_errors[channel] += 1
                    if self._channel_errors[channel] >= 3:
                        self._mark_failed(channel)
                return None
            except Exception as exc:
                self._record_failure(
                    messages, model, purpose, channel, pages, attempt,
                    "%s: %s" % (type(exc).__name__, exc),
                    time.monotonic() - started,
                    streamed=streamed,
                )
                self.note("%s 调用失败: %s" % (purpose, exc))
                _LOG.exception(
                    "chat channel=%s task=%s status=error stream=%s elapsed=%.1fs",
                    channel, purpose, streamed, time.monotonic() - started,
                )
                retryable = isinstance(exc, (TimeoutError, ConnectionError, socket.timeout, urllib.error.URLError))
                if retryable and attempt < retries:
                    time.sleep(min(8, 0.5 * (2 ** attempt)))
                    attempt += 1
                    continue
                with self._lock:
                    self._channel_errors[channel] += 1
                    if self._channel_errors[channel] >= 3:
                        self._mark_failed(channel)
                return None

    def _should_stream(self, model: str, channel: str) -> bool:
        setting = getattr(
            self.config,
            "vlm_stream" if channel == "vlm" else "llm_stream",
            "auto",
        )
        if isinstance(setting, bool):
            return setting
        setting = str(setting).strip().lower()
        if setting == "true":
            return True
        if setting == "false":
            return False
        if "omni" in (model or "").lower():
            return True
        with self._lock:
            return bool(self._model_stream_required.get(model))

    def _mark_failed(self, channel: str) -> None:
        with self._lock:
            if channel == "vlm": self._vlm_failed = True
            else: self._llm_failed = True

    def _record_call(
        self, messages, model, purpose, channel, pages, retries, response,
        usage=None, error=None, parsed=None, elapsed=0.0, streamed=False,
    ):
        safe_messages = json.loads(json.dumps(messages, ensure_ascii=False))
        for message in safe_messages:
            content = message.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        part["image_url"] = "[图片占位符]"
        record = {
            "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "channel": channel,
            "purpose": purpose,
            "pages": pages or self._pages_from_messages(messages),
            "model": model,
            "prompt": safe_messages,
            "response": (
                response.replace(self.config.llm_api_key, "[REDACTED]")
                if response and self.config.llm_api_key else response
            ),
            "parsed": parsed if parsed is not None else (extract_json(response) is not None if response else False),
            "retries": retries,
            "streamed": bool(streamed),
            "elapsed_seconds": round(elapsed, 3),
            "usage": usage,
        }
        if error:
            record["error"] = (
                error.replace(self.config.llm_api_key, "[REDACTED]")
                if self.config.llm_api_key else error
            )
        elif response and extract_json(response) is None:
            record["error"] = "JSON parse failure"
        with self._lock:
            self.call_records.append(record)

    def _record_failure(
        self,
        messages,
        model,
        purpose,
        channel,
        pages,
        retries,
        error,
        elapsed,
        streamed=False,
    ):
        self._record_call(
            messages,
            model,
            purpose,
            channel,
            pages,
            retries,
            None,
            error=error,
            elapsed=elapsed,
            streamed=streamed,
        )

    @staticmethod
    def _pages_from_messages(messages: List[Dict[str, Any]]) -> List[int]:
        text = json.dumps(messages, ensure_ascii=False)
        return [int(value) for value in re.findall(r"<<<PAGE\s+(\d+)>>>", text)]

    def _chat_json(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        purpose: str,
        channel: str = "llm",
        pages: Optional[List[int]] = None,
    ) -> Optional[Any]:
        content = self._chat(messages, model, purpose, channel=channel, pages=pages)
        if content is None:
            return None
        parsed = extract_json(content)
        if parsed is None:
            # 解析失败时追加一次“只输出 JSON”的纠正提示
            repair_messages = list(messages) + [
                {
                    "role": "user",
                    "content": "上一条回复无法解析为 JSON。请只输出合法 JSON，不要输出 Markdown 代码块或解释。",
                }
            ]
            repaired = self._chat(
                repair_messages, model, purpose + "（JSON 修复）", channel=channel, pages=pages
            )
            parsed = extract_json(repaired or "")
        if parsed is None:
            self.note("%s 返回内容无法解析为 JSON" % purpose)
        return parsed

    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        tool_choice: Any = "auto",
    ) -> Optional[Dict[str, Any]]:
        """Call an OpenAI-compatible model with native tool definitions."""
        selected_model = model or self.config.llm_model
        if not self.llm_available:
            return None
        started = time.monotonic()
        payload = {
            "model": selected_model,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
            "temperature": self.config.llm_temperature,
        }
        try:
            data = self._post(self._chat_url(), payload)
        except Exception as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 403:
                with self._lock:
                    self.quota_exhausted = True
            self._record_failure(
                messages,
                selected_model,
                "检索 Agent 工具调用",
                "llm",
                None,
                0,
                "%s: %s" % (type(exc).__name__, exc),
                time.monotonic() - started,
            )
            self.note("检索 Agent 工具调用失败: %s" % exc)
            return None
        choices = data.get("choices") or []
        message = choices[0].get("message") if choices else None
        if not isinstance(message, dict):
            return None
        usage = data.get("usage")
        self._record_call(
            messages,
            selected_model,
            "检索 Agent 工具调用",
            "llm",
            None,
            0,
            json.dumps(message, ensure_ascii=False),
            usage,
            parsed=True,
            elapsed=time.monotonic() - started,
        )
        return {
            "message": message,
            "content": message.get("content"),
            "tool_calls": message.get("tool_calls") or [],
            "usage": usage or {},
        }

    # ------------------------------------------------------------------ 页面分类
    def classify_page_text(
        self,
        prev_text: str,
        current_text: str,
        next_text: str,
        page: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.llm_available:
            return None
        system = (
            "你是PDF版面分类器。你会看到同一PDF中上一页、当前页、下一页的文本。"
            "请只判断“当前页”是否为目录页。目录页特征包括：页首有“目录/目 录/Contents”标题，"
            "大量由“标题 + 引导点 + 页码”组成的短条目，条目排列密集。"
        )
        user = (
            "上一页文本：\n<<<PREV\n%s\nPREV>>>\n\n"
            "当前页文本：\n<<<CURRENT\n%s\nCURRENT>>>\n\n"
            "下一页文本：\n<<<NEXT\n%s\nNEXT>>>\n\n"
            "只输出 JSON：{\"type\":\"toc\"或\"non_toc\",\"score\":0到1的置信度,\"reason\":\"简短理由\"}"
        ) % (prev_text, current_text, next_text)
        result = self._chat_json(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            self.config.llm_model,
            "页面文本分类",
            pages=[page] if page is not None else None,
        )
        return self._normalize_page_result(result)

    def classify_page_text_batch(self, entries: List[Dict[str, Any]]) -> Optional[Any]:
        if not self.llm_available or not entries:
            return None
        system = (
            "你是 PDF 目录页分类器。只判断标记页，按页号返回 JSON 数组 "
            "[{page,type,score,reason}]；type 只能是 \"toc\" 或 \"non_toc\"。"
        )
        chunks = []
        if entries[0].get("prev"):
            chunks.append(
                "<<<CONTEXT_BEFORE %d>>>\n%s\n<<<END CONTEXT>>>"
                % (entries[0]["page"] - 1, entries[0]["prev"])
            )
        for entry in entries:
            chunks.append("<<<PAGE %d>>>\n%s\n<<<END PAGE>>>" % (entry["page"], entry.get("text", "")))
        if entries[-1].get("next"):
            chunks.append(
                "<<<CONTEXT_AFTER %d>>>\n%s\n<<<END CONTEXT>>>"
                % (entries[-1]["page"] + 1, entries[-1]["next"])
            )
        user = "\n\n".join(chunks) + "\n\n"
        user += "上下文仅供参考，不需判断，不要输出上下文页号。"
        user += "只判断 PAGE 标记页并输出 JSON 数组。"
        return self._chat_json(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            self.config.llm_model, "页面文本批量分类", pages=[entry["page"] for entry in entries]
        )

    def classify_page_images_batch(self, entries: List[Dict[str, Any]]) -> Optional[Any]:
        if not self.vlm_available or not entries:
            return None
        content: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": "判断每张图片是否为目录页。逐页按页号输出 JSON 数组 "
                "[{page,type,score,reason}]；type 只能是 \"toc\" 或 \"non_toc\"。",
            }
        ]
        for entry in entries:
            content.append({"type": "text", "text": "<<<PAGE %d>>>" % entry["page"]})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,%s"
                        % base64.b64encode(entry["image"]).decode("ascii")
                    },
                }
            )
        return self._chat_json(
            [{"role": "user", "content": content}], self.config.vlm_model,
            "页面图像批量分类", channel="vlm", pages=[entry["page"] for entry in entries]
        )

    def classify_page_image(self, image_png: bytes, page: Optional[int] = None) -> Optional[Dict[str, Any]]:
        if not self.vlm_available or not image_png:
            return None
        prompt = (
            "你是文档版面分析专家。请判断这张PDF页面是否为目录页。"
            "目录页通常有“目录/Contents”标题、密集的条目、引导点和右侧页码。"
            "只输出 JSON：{\"type\":\"toc\"或\"non_toc\",\"score\":0到1的置信度,\"reason\":\"简短理由\"}"
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,%s"
                            % base64.b64encode(image_png).decode("ascii")
                        },
                    },
                ],
            }
        ]
        result = self._chat_json(messages, self.config.vlm_model, "页面图像分类", channel="vlm", pages=[page] if page is not None else None)
        return self._normalize_page_result(result)

    def _normalize_page_result(self, result: Any) -> Optional[Dict[str, Any]]:
        if isinstance(result, list) and result:
            result = result[0]
        if not isinstance(result, dict):
            return None
        page_type = normalize_page_type(result.get("type") or result.get("page_type"))
        if page_type is None:
            return None
        return {
            "type": page_type,
            "score": _to_score(result.get("score", result.get("confidence"))),
            "reason": str(result.get("reason") or ""),
        }

    # ------------------------------------------------------------------ 目录抽取
    def extract_toc_text(
        self,
        toc_text: str,
        context: Optional[List[Dict[str, Any]]] = None,
        pages: Optional[List[int]] = None,
    ) -> Optional[Any]:
        if not self.llm_available:
            return None
        system = (
            "你是目录结构抽取器。请从目录页文本中抽取所有标题项，恢复层级关系。"
            "标题后可能有引导点和页码；页码是印刷页码。"
        )
        context_text = ""
        if context:
            context_text = "已抽取的前文（仅供层级衔接，不要重复输出）：\n" + json.dumps(context, ensure_ascii=False) + "\n\n"
        user = context_text + (
            "目录页文本：\n<<<TOC\n%s\nTOC>>>\n\n"
            "只输出 JSON：{\"items\":[{\"title\":\"标题\",\"level\":1,\"page\":6}]}。"
            "level 从 1 开始，1 为最高层；page 为目录中标注的页码，没有则填 null。"
            "不要合并或改写标题文本，不要遗漏条目。"
        ) % toc_text
        return self._chat_json(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            self.config.llm_model,
            "目录文本抽取",
            pages=pages,
        )

    def extract_toc_images(self, images: List[Any]) -> Optional[Any]:
        if not self.vlm_available or not images:
            return None
        prompt = (
            "你是目录结构抽取器。下面按顺序给出目录页图像。请抽取所有标题项，恢复层级关系。"
            "请逐项读取标题右对齐的印刷页码；页码以图像中的实际数字为准。"
            "只输出 JSON：{\"items\":[{\"title\":\"标题\",\"level\":1,\"page\":6}]}。"
            "level 从 1 开始，1 为最高层；page 为目录中标注的页码，没有则填 null。"
            "不要遗漏任何可辨认的页码。"
        )
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for entry in images:
            page, image = entry if isinstance(entry, tuple) else (None, entry)
            if page is not None:
                content.append({"type":"text", "text":"目录页 PDF 第 %d 页" % (page + 1)})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,%s"
                        % base64.b64encode(image).decode("ascii")
                    },
                }
            )
        messages = [{"role": "user", "content": content}]
        page_numbers = [entry[0] + 1 for entry in images if isinstance(entry, tuple)]
        return self._chat_json(messages, self.config.vlm_model, "目录图像抽取", channel="vlm", pages=page_numbers)

    def merge_toc(self, text_result: Any, image_result: Any, pages: Optional[List[int]] = None) -> Optional[Any]:
        if not self.llm_available:
            return None
        system = (
            "你是目录结构融合器。你会收到同一份目录的两份抽取结果：一份来自文本，一份来自页面图像。"
            "请融合为一份更完整、层级更合理的目录，补全缺失条目和页码，纠正 OCR/排版误差。"
            "页码以图像结果为准；文本结果缺页码时必须使用图像结果的页码。"
        )
        user = (
            "文本抽取结果：\n%s\n\n图像抽取结果：\n%s\n\n"
            "只输出 JSON：{\"items\":[{\"title\":\"标题\",\"level\":1,\"page\":6}]}。"
            "保留图像结果中的印刷页码，不要因为文本结果缺页码而输出 null。"
        ) % (
            json.dumps(text_result, ensure_ascii=False),
            json.dumps(image_result, ensure_ascii=False),
        )
        return self._chat_json(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            self.config.llm_model,
            "目录融合",
            pages=pages,
        )

    # ------------------------------------------------------------------ Embedding
    def embed(self, texts: List[str]) -> Optional[List[List[float]]]:
        if not self.embedding_available:
            return None
        with self._lock:
            missing = [text for text in texts if text not in self._embedding_cache]
        batch_size = max(1, int(self.config.embedding_batch_size))
        _LOG.info(
            "embedding start input=%d uncached=%d batch_size=%d model=%s",
            len(texts), len(missing), batch_size, self.config.embedding_model,
        )
        try:
            for start in range(0, len(missing), batch_size):
                batch = missing[start : start + batch_size]
                if not batch:
                    continue
                with self._lock: self.calls["embedding"] += 1
                payload = {"model": self.config.embedding_model, "input": batch}
                call_started = time.monotonic()
                try:
                    data = self._post(self._embedding_url(), payload)
                except Exception as exc:
                    with self._lock:
                        self.call_records.append({
                            "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            "channel": "embedding",
                            "purpose": "标题语义嵌入",
                            "pages": [],
                            "model": self.config.embedding_model,
                            "prompt": {"input": batch},
                            "response": None,
                            "parsed": False,
                            "retries": 0,
                            "elapsed_seconds": round(time.monotonic() - call_started, 3),
                            "usage": None,
                            "error": "%s: %s" % (type(exc).__name__, str(exc).replace(self.config.llm_api_key, "[REDACTED]")),
                        })
                    raise
                with self._lock:
                    self.call_records.append({
                        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        "channel": "embedding",
                        "purpose": "标题语义嵌入",
                        "pages": [],
                        "model": self.config.embedding_model,
                        "prompt": {"input": batch},
                        "response": "[embedding vectors omitted]",
                        "parsed": True,
                        "retries": 0,
                        "elapsed_seconds": round(time.monotonic() - call_started, 3),
                        "usage": data.get("usage"),
                    })
                items = data.get("data")
                if not isinstance(items, list) or len(items) != len(batch):
                    raise ValueError("Embedding 返回数量与输入不一致")
                for text, item in zip(batch, items):
                    vector = item.get("embedding") if isinstance(item, dict) else None
                    if not isinstance(vector, list):
                        raise ValueError("Embedding 向量格式非法")
                    with self._lock: self._embedding_cache[text] = [float(v) for v in vector]
                dimension = len(self._embedding_cache[batch[0]]) if batch else 0
                _LOG.info(
                    "embedding batch=%d/%d items=%d dimensions=%d status=ok",
                    start // batch_size + 1,
                    (len(missing) + batch_size - 1) // batch_size,
                    len(batch), dimension,
                )
        except Exception as exc:
            _LOG.exception("embedding request failed after %d cached texts", len(self._embedding_cache))
            self.note("Embedding 调用失败，语义相似度使用字符 n-gram 降级: %s" % exc)
            self._embedding_failed = True
            return None
        with self._lock: return [self._embedding_cache[text] for text in texts]
