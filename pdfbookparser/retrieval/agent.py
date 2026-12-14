"""ReAct retrieval agent with deterministic citation verification."""

from __future__ import annotations

import json
import re
import time
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..config import Config
from .backend import RetrievalBackend
from .router import compact_toc, estimate_tokens, route
from .search import search

_WHITESPACE_RE = re.compile(r"\s+")
_PAGE_MARKER_RE = re.compile(
    r"\[PDF\s*页\s*\d+(?:\s*[-–]\s*\d+)?\]",
    re.IGNORECASE,
)


TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_toc",
            "description": (
                "查看目录 outline；浅层通常到第 2 层，"
                "可用 node_id 逐层展开子树。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "book_id": {"type": "string"},
                    "node_id": {"type": "string"},
                    "depth": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "相对深度；省略时浅目录默认 2 层",
                    },
                },
                "required": ["book_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "route",
            "description": "根据问题从目录中选择候选章节。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "book_id": {"type": "string"},
                    "k": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["question", "book_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "使用结构混合检索在全书或指定节点集合内查找正文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "book_id": {"type": "string"},
                    "node_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                    },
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
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_section",
            "description": "读取一节正文，可指定页码范围。",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string"},
                    "page_start": {"type": "integer", "minimum": 1},
                    "page_end": {"type": "integer", "minimum": 1},
                    "max_chars": {
                        "type": "integer",
                        "minimum": 200,
                        "maximum": 20000,
                    },
                },
                "required": ["node_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "结束检索并提交答案、引用和是否可回答。",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "answerable": {"type": "boolean"},
                    "citations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "node_id": {"type": "string"},
                                "page_start": {"type": "integer"},
                                "page_end": {"type": "integer"},
                                "quote": {"type": "string"},
                            },
                            "required": [
                                "node_id",
                                "page_start",
                                "page_end",
                                "quote",
                            ],
                        },
                    },
                },
                "required": ["answer", "answerable", "citations"],
            },
        },
    },
]
FINISH_TOOL = next(
    tool
    for tool in TOOLS
    if tool["function"]["name"] == "finish"
)
_TOOL_SCHEMAS = {
    tool["function"]["name"]: tool["function"]["parameters"]
    for tool in TOOLS
}
_JSON_TOOL_SCHEMA_TEXT = json.dumps(
    _TOOL_SCHEMAS,
    ensure_ascii=False,
    separators=(",", ":"),
)
_TOOL_SCHEMA_TOKENS = estimate_tokens(
    json.dumps(TOOLS, ensure_ascii=False)
)
_JSON_TOOL_SCHEMA_TOKENS = estimate_tokens(_JSON_TOOL_SCHEMA_TEXT)


def _normalize_text(value: str) -> str:
    normalized = unicodedata.normalize(
        "NFKC",
        _PAGE_MARKER_RE.sub("", value or ""),
    )
    return _WHITESPACE_RE.sub("", normalized).lower()


def _bigrams(value: str) -> set:
    if len(value) < 2:
        return {value} if value else set()
    return {value[index : index + 2] for index in range(len(value) - 1)}


def verify_citation(
    citation: Mapping[str, Any],
    *,
    backend: RetrievalBackend,
) -> Dict[str, Any]:
    """Verify one citation against node text and its declared page range."""
    result = dict(citation)
    node_id = str(citation.get("node_id") or "")
    quote = str(citation.get("quote") or "")
    try:
        page_start = int(citation.get("page_start"))
        page_end = int(citation.get("page_end"))
    except (TypeError, ValueError):
        page_start = 0
        page_end = 0
    node = backend.get_node(node_id)
    if node is None:
        result.update(
            {
                "status": "unverified",
                "page_in_node": False,
                "coverage": 0.0,
                "reason": "节点不存在",
            }
        )
        return result
    if citation.get("source") == "toc":
        result.update(
            {
                "status": "verified",
                "page_in_node": True,
                "coverage": 1.0,
                "reason": "目录节点存在",
            }
        )
        return result
    node_start = int(node.get("page_start") or 0)
    node_end = int(node.get("page_end") or node_start)
    pages_valid = (
        page_start > 0
        and page_end >= page_start
        and page_start >= node_start
        and page_end <= node_end
    )
    chunks = backend.get_section_chunks(node_id)
    eligible = []
    for chunk in chunks:
        chunk_start = int(chunk.get("page_start") or 0)
        chunk_end = int(chunk.get("page_end") or chunk_start)
        if page_start and page_end and chunk_end >= page_start and chunk_start <= page_end:
            eligible.append(chunk)
    source = _normalize_text(
        "\n".join(str(chunk.get("text") or "") for chunk in eligible)
    )
    normalized_quote = _normalize_text(quote)
    if normalized_quote and normalized_quote in source:
        status = "verified"
        coverage = 1.0
        reason = "归一化后为引用范围内正文子串"
    else:
        quote_grams = _bigrams(normalized_quote)
        source_grams = _bigrams(source)
        coverage = (
            len(quote_grams & source_grams) / float(len(quote_grams))
            if quote_grams
            else 0.0
        )
        if coverage >= 0.8:
            status = "partial"
            reason = "字二元组覆盖率不低于 0.8"
        else:
            status = "unverified"
            reason = "引用不是正文子串且字二元组覆盖率低于 0.8"
    if not eligible:
        status = "unverified"
        reason = "引用页码范围内没有该节点正文"
    result.update(
        {
            "status": status,
            "page_in_node": pages_valid,
            "coverage": round(coverage, 4),
            "reason": reason,
        }
    )
    return result


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    suffix = "\n[已截断，可用 read_section 继续读]"
    return text[: max(0, limit - len(suffix))] + suffix


class RetrievalAgent:
    """A bounded ReAct loop over the existing retrieval backend."""

    def __init__(
        self,
        *,
        db: str,
        backend: RetrievalBackend,
        gateway: Any,
        config: Config,
        protocol: str = "auto",
        trace_dir: Optional[str] = None,
    ):
        if protocol not in {"auto", "tools", "json"}:
            raise ValueError("protocol 必须是 auto、tools 或 json")
        self.db = db
        self.backend = backend
        self.gateway = gateway
        self.config = config
        self.protocol = protocol
        self.trace_dir = trace_dir
        self.evidence: Dict[str, Dict[str, Any]] = {}
        self.evidence_hits: Dict[str, int] = {}
        self.evidence_recency: Dict[str, int] = {}
        self._evidence_clock = 0
        self.seen_reads = set()
        self.transcript: List[Dict[str, Any]] = []
        self.steps_detail: List[Dict[str, Any]] = []
        self.action_count = 0
        self.compressions = 0
        self.tokens = 0
        self.llm_calls = 0
        self.trace_path: Optional[str] = None
        self._trace_handle = None
        self.route_decision = "direct"
        self.route_reason = ""
        self.used_actions = set()

    def ask(
        self,
        question: str,
        *,
        book_id: Optional[str] = None,
        route_decision: str = "direct",
        route_reason: str = "",
    ) -> Dict[str, Any]:
        started = time.monotonic()
        self.route_decision = route_decision
        self.route_reason = route_reason
        self._open_trace()
        self._trace(
            {
                "type": "route_decision",
                "route_decision": route_decision,
                "route_reason": route_reason,
                "evidence_nodes": sorted(self.evidence),
            }
        )
        protocol = self.protocol
        force_reason = ""
        final: Optional[Dict[str, Any]] = None
        for step_number in range(1, self.config.agent_max_steps + 1):
            projected_tokens = self._input_tokens(
                self._messages(question, book_id),
                protocol,
            )
            finish_reserve = self._input_tokens(
                self._forced_finish_messages(question),
                protocol,
            )
            over_budget = (
                self.tokens + projected_tokens + finish_reserve
                > self.config.agent_max_tokens
            )
            if over_budget and self._compress_transcript():
                projected_tokens = self._input_tokens(
                    self._messages(question, book_id),
                    protocol,
                )
                self._trace(
                    {
                        "type": "compression",
                        "step": step_number,
                        "compressions": self.compressions,
                        "tokens": self.tokens,
                    }
                )
                over_budget = (
                    self.tokens + projected_tokens + finish_reserve
                    > self.config.agent_max_tokens
                )
            if self.tokens >= self.config.agent_max_tokens or over_budget:
                force_reason = "累计输入 token 预算用尽"
                final = self._forced_finish(
                    question,
                    step_number,
                    force_reason,
                    protocol=protocol,
                )
                break
            action, args, call_record = self._next_action(
                question,
                book_id=book_id,
                protocol=protocol,
            )
            if call_record.get("used_json"):
                protocol = "json"
            if action == "finish":
                final = self._finish(args, forced=False, step=step_number)
                break
            step_started = time.monotonic()
            observation = self._run_tool(action, args, question=question, book_id=book_id)
            serialized = json.dumps(observation, ensure_ascii=False)
            clipped = (
                serialized
                if action == "get_toc"
                else _clip(
                    serialized,
                    self.config.agent_observation_chars,
                )
            )
            assistant_message = call_record.get("assistant_message")
            tool_call_id = call_record.get("tool_call_id")
            if assistant_message and tool_call_id:
                self.transcript.append(dict(assistant_message))
                self.transcript.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": clipped,
                    }
                )
            else:
                self.transcript.append(
                    {
                        "role": "user",
                        "content": "动作：%s\n参数：%s\n观察：%s"
                        % (
                            action,
                            json.dumps(args, ensure_ascii=False),
                            clipped,
                        ),
                    }
                )
            self.action_count += 1
            self._trace(
                {
                    "type": "step",
                    "step": step_number,
                    "action": action,
                    "args": args,
                    "observation": _clip(clipped, 500),
                    "tokens": self.tokens,
                    "elapsed_ms": int(
                        (time.monotonic() - step_started) * 1000
                    ),
                    "protocol": call_record.get("protocol", protocol),
                }
            )
            self.steps_detail.append(
                {
                    "step": step_number,
                    "action": action,
                    "args": args,
                    "observation": _clip(clipped, 300),
                    "tokens": self.tokens,
                }
            )
        if final is None:
            final = self._forced_finish(
                question,
                self.config.agent_max_steps + 1,
                "达到最大步数",
                protocol=protocol,
            )
        final.update(
            {
                "question": question,
                "book_id": book_id,
                "steps": self.action_count,
                "tokens": self.tokens,
                "llm_calls": self.llm_calls,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "trace_path": self.trace_path,
                "steps_detail": self.steps_detail,
                "protocol": protocol,
                "protocol_fallback": bool(
                    self.protocol == "auto" and protocol == "json"
                ),
                "compressions": self.compressions,
                "route_decision": route_decision,
                "route_reason": route_reason,
            }
        )
        if final["protocol_fallback"]:
            final.setdefault("warnings", []).append(
                "原生 tools transcript 不可用，已回退 JSON 动作协议"
            )
        self._trace({"type": "summary", **final})
        self._close_trace()
        return final

    def _open_trace(self) -> None:
        trace_dir = self.trace_dir or "output/traces/agent"
        directory = Path(trace_dir)
        directory.mkdir(parents=True, exist_ok=True)
        name = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            + "-"
            + uuid.uuid4().hex[:8]
            + ".jsonl"
        )
        path = directory / name
        self.trace_path = str(path)
        self._trace_handle = path.open("w", encoding="utf-8")

    def _trace(self, record: Mapping[str, Any]) -> None:
        if self._trace_handle is None:
            return
        self._trace_handle.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )
        self._trace_handle.flush()

    def _close_trace(self) -> None:
        if self._trace_handle is not None:
            self._trace_handle.close()
            self._trace_handle = None

    def _evidence_table(self) -> str:
        if not self.evidence:
            return "（尚无已读证据）"
        lines = []
        for node_id, evidence in self.evidence.items():
            summary = _WHITESPACE_RE.sub(
                " ",
                str(evidence.get("text") or ""),
            ).strip()[:80]
            lines.append(
                "%s | 页 %s-%s | %s"
                % (
                    node_id,
                    evidence.get("page_start"),
                    evidence.get("page_end"),
                    summary,
                )
            )
        return "\n".join(lines)

    def _touch_evidence(self, node_id: str) -> None:
        self._evidence_clock += 1
        self.evidence_hits[node_id] = self.evidence_hits.get(node_id, 0) + 1
        self.evidence_recency[node_id] = self._evidence_clock

    def _finish_evidence_text(self) -> str:
        ranked = sorted(
            self.evidence,
            key=lambda node_id: (
                -self.evidence_hits.get(node_id, 0),
                -self.evidence_recency.get(node_id, 0),
            ),
        )
        parts = []
        remaining = self.config.agent_finish_evidence_chars
        for node_id in ranked:
            evidence = self.evidence[node_id]
            header = (
                "node_id=%s | PDF 页 %s-%s\n[PDF 页 %s-%s]\n"
                % (
                    node_id,
                    evidence.get("page_start"),
                    evidence.get("page_end"),
                    evidence.get("page_start"),
                    evidence.get("page_end"),
                )
            )
            text = str(evidence.get("text") or "")
            piece = header + text
            if len(piece) > remaining:
                piece = piece[:remaining]
            if piece:
                parts.append(piece)
                remaining -= len(piece)
            if remaining <= 0:
                break
        return "\n\n".join(parts)

    def _messages(self, question: str, book_id: Optional[str]) -> List[Dict[str, str]]:
        system = (
            "你是书籍检索 Agent。先看目录，再选择章节、检索和阅读，最后给出可核对答案。"
            "只能依据观察中的正文作答；没有证据必须拒答。回答必须调用 finish。"
            "引用 quote 必须逐字来自所引节点和页码范围。"
            "结构题（某节包含哪些子节、某节在哪一章、起始页、子节数量、"
            "词语首次出现位置）应先调用 get_toc 查看浅层目录，再用返回的 "
            "node_id 逐层展开相关子树；目录被截断不代表没有内容，不得据此"
            "回答“没有”。缩进直接位于某节下一级的行就是它的直接子节。"
            "已读证据表如下，不要重复读取同一范围：\n%s"
            % self._evidence_table()
        )
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": "问题：%s\n目标书籍：%s"
                % (question, book_id or "未指定"),
            },
        ]
        messages.extend(self.transcript)
        return messages

    def _input_tokens(
        self,
        messages: Sequence[Mapping[str, Any]],
        protocol: str,
    ) -> int:
        tokens = estimate_tokens(
            json.dumps(messages, ensure_ascii=False)
        )
        if protocol in {"auto", "tools"}:
            tokens += _TOOL_SCHEMA_TOKENS
        else:
            tokens += _JSON_TOOL_SCHEMA_TOKENS
        return tokens

    def _forced_finish_messages(
        self,
        question: str,
    ) -> List[Dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "推理预算已耗尽。现在只允许调用 finish；"
                    "只能依据已读证据作答，没有足够证据时 answerable=false。"
                    "引用 quote 必须逐字来自证据文本。完整证据：\n%s"
                    % self._finish_evidence_text()
                ),
            },
            {"role": "user", "content": "问题：%s" % question},
        ]

    def _compress_transcript(self) -> bool:
        groups = []
        index = 0
        while index < len(self.transcript):
            message = self.transcript[index]
            if message.get("role") == "tool":
                start = index - 1
                if (
                    start >= 0
                    and self.transcript[start].get("role") == "assistant"
                    and self.transcript[start].get("tool_calls")
                ):
                    groups.append((start, index + 1))
                else:
                    groups.append((index, index + 1))
                index += 1
                continue
            if (
                message.get("role") == "user"
                and str(message.get("content") or "").startswith("动作：")
            ):
                groups.append((index, index + 1))
            index += 1
        if len(groups) <= 2:
            return False
        dropped = {
            value
            for start, end in groups[:-2]
            for value in range(start, end)
        }
        compressed = []
        inserted = False
        for index, message in enumerate(self.transcript):
            if index not in dropped:
                compressed.append(message)
                continue
            if not inserted:
                compressed.append(
                    {
                        "role": "user",
                        "content": (
                            "较早的工具观察已压缩为已读证据表中的摘要；"
                            "最近两次观察保留原文。"
                        ),
                    }
                )
                inserted = True
        self.transcript = compressed
        self.compressions += 1
        return True

    def _next_action(
        self,
        question: str,
        *,
        book_id: Optional[str],
        protocol: str,
    ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        messages = self._messages(question, book_id)
        if protocol in {"auto", "tools"}:
            response = self.gateway.chat_with_tools(messages, TOOLS)
            self.llm_calls += 1
            if response is not None:
                self._consume_usage(response.get("usage"))
                tool_calls = response.get("tool_calls") or []
                if tool_calls:
                    tool_call = tool_calls[0]
                    function = tool_calls[0].get("function") or {}
                    name = str(function.get("name") or "")
                    raw_args = function.get("arguments") or "{}"
                    try:
                        args = (
                            json.loads(raw_args)
                            if isinstance(raw_args, str)
                            else dict(raw_args)
                        )
                    except (TypeError, ValueError):
                        args = {}
                    assistant_message = dict(response.get("message") or {})
                    assistant_message["role"] = "assistant"
                    assistant_message["tool_calls"] = tool_calls
                    return (
                        name,
                        args,
                        {
                            "protocol": "tools",
                            "assistant_message": assistant_message,
                            "tool_call_id": str(tool_call.get("id") or ""),
                        },
                    )
                content = response.get("content")
                parsed = self._parse_action(content)
                if parsed is not None:
                    assistant_message = dict(response.get("message") or {})
                    assistant_message["role"] = "assistant"
                    return (
                        parsed[0],
                        parsed[1],
                        {
                            "protocol": "tools",
                            "assistant_message": assistant_message,
                        },
                    )
            if protocol == "tools":
                return "", {}, {"protocol": "tools"}
        json_messages = list(messages)
        json_messages[0] = {
            "role": "system",
            "content": (
                json_messages[0]["content"]
                + "\n每步只输出 JSON：{\"thought\":\"...\",\"action\":\"工具名\","
                "\"args\":{...}}。工具名只能是 get_toc、route、search、"
                "read_section、finish。参数必须严格遵循以下 JSON Schema："
                + _JSON_TOOL_SCHEMA_TEXT
                + "\n结构题（某节包含哪些子节、某节在哪一章、从第几页开始、"
                "某章有几节等）可直接使用 get_toc 的观察回答，并在 finish "
                "中引用目录 node_id；finish 字段固定为 "
                "answer、answerable、citations，引用元素包含 "
                "node_id、page_start、page_end、quote。目录结构引用可使用 "
                "{\"source\":\"toc\",\"node_id\":\"...\"}。search 的参数名是 "
                "query；同时兼容 keyword/q。"
            ),
        }
        parsed = self.gateway._chat_json(
            json_messages,
            self.config.llm_model,
            "检索 Agent（JSON 动作）",
        )
        self.llm_calls += 1
        self.tokens += sum(
            estimate_tokens(str(message.get("content") or ""))
            for message in json_messages
        )
        if isinstance(parsed, dict):
            return (
                str(parsed.get("action") or ""),
                parsed.get("args") if isinstance(parsed.get("args"), dict) else {},
                {"protocol": "json", "used_json": True},
            )
        return "", {}, {"protocol": "json", "used_json": True}

    @staticmethod
    def _parse_action(content: Any) -> Optional[Tuple[str, Dict[str, Any]]]:
        if not isinstance(content, str):
            return None
        try:
            parsed = json.loads(content)
        except (TypeError, ValueError):
            from ..llm import extract_json

            parsed = extract_json(content)
        if not isinstance(parsed, dict):
            return None
        action = str(parsed.get("action") or "")
        args = parsed.get("args")
        if not action or not isinstance(args, dict):
            return None
        return action, args

    def _consume_usage(self, usage: Any) -> None:
        if isinstance(usage, dict):
            value = usage.get("prompt_tokens", usage.get("input_tokens"))
            if value is not None:
                try:
                    self.tokens += int(value)
                    return
                except (TypeError, ValueError):
                    pass
        self.tokens += 1000

    def _run_tool(
        self,
        action: str,
        args: Mapping[str, Any],
        *,
        question: str,
        book_id: Optional[str],
    ) -> Any:
        if action in {"get_toc", "route", "search", "read_section"}:
            self.used_actions.add(action)
        if action == "get_toc":
            selected_book = str(
                args.get("book_id") or args.get("book") or book_id or ""
            )
            if not selected_book:
                return {"error": "get_toc 需要 book_id"}
            return self._toc_observation(
                selected_book,
                node_id=args.get("node_id"),
                depth=args.get("depth"),
            )
        if action == "route":
            selected_book = str(
                args.get("book_id") or args.get("book") or book_id or ""
            )
            if not selected_book:
                return {"error": "route 需要 book_id"}
            result = route(
                str(args.get("question") or question),
                selected_book,
                backend=self.backend,
                gateway=self.gateway,
                config=self.config,
                k=max(1, min(10, int(args.get("k") or 3))),
            )
            return result.to_dict()
        if action == "search":
            query = str(
                args.get("query")
                or args.get("keyword")
                or args.get("q")
                or question
            )
            selected_book = str(
                args.get("book_id") or args.get("book") or book_id or ""
            )
            node_ids = [
                str(value)
                for value in args.get("node_ids") or []
                if isinstance(value, str)
            ]
            top_k = max(1, min(20, int(args.get("top_k") or 5)))
            mode = str(
                args.get("mode")
                or getattr(
                    self.config,
                    "retrieval_default_mode",
                    "hybrid",
                )
            )
            scopes: Sequence[Optional[str]] = node_ids or [None]
            results = []
            for scope in scopes:
                results.append(
                    search(
                        self.db,
                        query,
                        top_k=top_k,
                        mode=mode,
                        book_ids=[selected_book] if selected_book else None,
                        scope_node_id=scope,
                        max_chars=50000,
                        gateway=self.gateway,
                        backend=self.backend,
                    )
                )
            merged: List[Dict[str, Any]] = []
            seen = set()
            for offset in range(top_k):
                for result in results:
                    hits = result.get("hits") or []
                    if offset >= len(hits):
                        continue
                    hit = hits[offset]
                    chunk_id = hit["chunk"]["chunk_id"]
                    if chunk_id in seen:
                        continue
                    seen.add(chunk_id)
                    merged.append(hit)
            self._record_hits(merged)
            return {
                "hits": [
                    {
                        "rank": index,
                        "node_id": hit["location"]["node_id"],
                        "breadcrumb": hit["location"]["breadcrumb"],
                        "page_start": hit["chunk"]["page_start"],
                        "page_end": hit["chunk"]["page_end"],
                        "text": hit["chunk"]["text"],
                    }
                    for index, hit in enumerate(merged[:top_k], 1)
                ],
                "warnings": [
                    warning
                    for result in results
                    for warning in result.get("warnings") or []
                ],
            }
        if action == "read_section":
            return self._read_section(args)
        if action == "finish":
            return {"error": "finish 必须由主循环处理"}
        return {"error": "未知动作：%s" % action}

    def _toc_observation(
        self,
        book_id: str,
        *,
        node_id: Optional[str] = None,
        depth: Any = None,
    ) -> Dict[str, Any]:
        budget = max(1000, int(self.config.agent_toc_chars))
        requested_depth = (
            max(1, int(depth)) if depth is not None else None
        )
        full_depth = requested_depth
        full = compact_toc(
            self.backend,
            book_id,
            node_id=node_id,
            max_level=full_depth,
            outline=True,
            relative_level=bool(node_id),
        )
        if len(full) <= budget:
            return {
                "toc": full,
                "toc_tokens": estimate_tokens(full),
                "truncated": False,
                "shown_depth": full_depth,
            }

        fallback_depth = requested_depth or 2
        candidates = sorted(
            {fallback_depth, 1},
            reverse=True,
        )
        for shown_depth in candidates:
            note = (
                "目录过长，只显示到第 %d 层；"
                "用 get_toc(node_id=<节点>) 展开该子树"
                % shown_depth
            )
            content_budget = max(0, budget - len(note) - 1)
            outline = compact_toc(
                self.backend,
                book_id,
                node_id=node_id,
                max_level=shown_depth,
                outline=True,
                relative_level=bool(node_id),
                include_child_count=True,
            )
            if len(outline) <= content_budget:
                toc = outline + "\n" + note
                return {
                    "toc": toc,
                    "toc_tokens": estimate_tokens(toc),
                    "truncated": True,
                    "shown_depth": shown_depth,
                }
        # Extremely wide level-1 TOCs still must be cut only between lines.
        note_depth = 1
        note = (
            "目录过长，只显示到第 %d 层；"
            "用 get_toc(node_id=<节点>) 展开该子树"
            % note_depth
        )
        kept = []
        used = 0
        for line in full.splitlines():
            extra = len(line) + (1 if kept else 0)
            if used + extra + 1 + len(note) > budget:
                break
            kept.append(line)
            used += extra
        toc = "\n".join(kept + [note])
        return {
            "toc": toc,
            "toc_tokens": estimate_tokens(toc),
            "truncated": True,
            "shown_depth": note_depth,
        }

    def _record_hits(self, hits: Sequence[Mapping[str, Any]]) -> None:
        for hit in hits:
            location = hit.get("location") or {}
            chunk = hit.get("chunk") or {}
            node_id = str(location.get("node_id") or "")
            if not node_id:
                continue
            self._touch_evidence(node_id)
            current = self.evidence.get(node_id)
            text = str(chunk.get("text") or "")
            if current is None:
                self.evidence[node_id] = {
                    "node_id": node_id,
                    "page_start": chunk.get("page_start"),
                    "page_end": chunk.get("page_end"),
                    "text": text,
                }
            elif text not in str(current.get("text") or ""):
                current["text"] = str(current.get("text") or "") + "\n" + text
                starts = [
                    value
                    for value in (
                        current.get("page_start"),
                        chunk.get("page_start"),
                    )
                    if value is not None
                ]
                ends = [
                    value
                    for value in (
                        current.get("page_end"),
                        chunk.get("page_end"),
                    )
                    if value is not None
                ]
                current["page_start"] = min(starts) if starts else None
                current["page_end"] = max(ends) if ends else None

    def _read_section(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        node_id = str(args.get("node_id") or "")
        if not node_id:
            return {"error": "read_section 需要 node_id"}
        page_start = args.get("page_start")
        page_end = args.get("page_end")
        key = (node_id, page_start, page_end)
        if key in self.seen_reads:
            return {
                "duplicate": True,
                "message": "该节点和页码范围已读，请使用已读证据表。",
            }
        node = self.backend.get_node(node_id)
        if node is None:
            return {"error": "节点不存在：%s" % node_id}
        max_chars = max(
            200,
            min(20000, int(args.get("max_chars") or 12000)),
        )
        chunks = self.backend.get_section_chunks(node_id)
        selected = []
        for chunk in chunks:
            start = int(chunk.get("page_start") or 0)
            end = int(chunk.get("page_end") or start)
            if page_start is not None and end < int(page_start):
                continue
            if page_end is not None and start > int(page_end):
                continue
            selected.append(chunk)
        parts = []
        evidence_parts = []
        remaining = max_chars
        for chunk in selected:
            label = "[PDF 页 %s]\n" % chunk.get("page_start")
            raw_text = str(chunk.get("text") or "")
            content_limit = max(0, remaining - len(label))
            raw_piece = raw_text[:content_limit]
            piece = label + raw_piece
            if len(raw_text) > len(raw_piece):
                piece = piece[:remaining]
            if piece:
                parts.append(piece)
                evidence_parts.append(raw_piece)
                remaining -= len(piece)
            if remaining <= 0:
                break
        text = "\n\n".join(parts)
        evidence_text = "\n\n".join(evidence_parts)
        self.seen_reads.add(key)
        self._touch_evidence(node_id)
        existing_text = str(
            self.evidence.get(node_id, {}).get("text") or ""
        )
        if evidence_text and evidence_text not in existing_text:
            self.evidence[node_id] = {
                "node_id": node_id,
                "page_start": page_start or node.get("page_start"),
                "page_end": page_end or node.get("page_end"),
                "text": (
                    existing_text
                    + ("\n" if existing_text else "")
                    + evidence_text
                ),
            }
        return {
            "node_id": node_id,
            "breadcrumb": " > ".join(node.get("path") or []),
            "page_start": page_start or node.get("page_start"),
            "page_end": page_end or node.get("page_end"),
            "text": text,
            "truncated": remaining <= 0,
        }

    def _finish(
        self,
        args: Mapping[str, Any],
        *,
        forced: bool,
        step: int,
    ) -> Dict[str, Any]:
        normalized, repaired, repair_fields = self._normalize_finish_args(args)
        answer = normalized["answer"]
        answerable = normalized["answerable"]
        citations = normalized["citations"]
        used_toc = "get_toc" in self.used_actions
        used_body = bool(
            self.evidence
            or {"search", "read_section"} & self.used_actions
        )
        if not used_toc and not used_body:
            answerable = False
            answer = "没有检索到足以回答问题的正文证据。"
            citations = []
        verified = [
            verify_citation(citation, backend=self.backend)
            for citation in citations
        ]
        return {
            "answer": answer
            or "没有检索到足以回答问题的正文证据。",
            "answerable": answerable,
            "citations": verified,
            "forced_finish": forced,
            "finish_step": step,
            "finish_args_repaired": repaired,
            "finish_repaired_fields": repair_fields,
            "evidence_nodes": sorted(self.evidence),
        }

    def _normalize_finish_args(
        self,
        args: Mapping[str, Any],
    ) -> Tuple[Dict[str, Any], bool, List[str]]:
        answer = str(args.get("answer") or "").strip()
        repaired_fields = []
        raw_citations = (
            args.get("citations")
            if "citations" in args
            else (
                args.get("references")
                if "references" in args
                else args.get("citation")
            )
        )
        if raw_citations is None:
            raw_citations = []
        if "citations" not in args:
            repaired_fields.append("citations")
        if isinstance(raw_citations, (str, dict)):
            raw_citations = [raw_citations]
        citations = []
        for item in raw_citations:
            if isinstance(item, str):
                citations.append(
                    {"node_id": item, "source": "toc"}
                )
                repaired_fields.append("citation_node_string")
                continue
            if not isinstance(item, dict):
                continue
            citation = dict(item)
            if not citation.get("node_id"):
                node_id = (
                    citation.get("reference")
                    or citation.get("node")
                )
                if node_id:
                    citation["node_id"] = str(node_id)
                    repaired_fields.append("citation_node_id")
            citations.append(citation)
        if not citations:
            reference = (
                args.get("reference")
                or args.get("node_id")
                or args.get("node")
            )
            quote = args.get("quote")
            if reference or quote:
                citation = {}
                if reference:
                    citation["node_id"] = str(reference)
                if quote:
                    citation["quote"] = str(quote)
                if citation:
                    citations.append(citation)
                    repaired_fields.append("top_level_citation")
        for citation in citations:
            node_id = str(citation.get("node_id") or "")
            node = self.backend.get_node(node_id) if node_id else None
            if node is not None:
                if citation.get("page_start") is None:
                    citation["page_start"] = node.get("page_start")
                    repaired_fields.append("page_start")
                if citation.get("page_end") is None:
                    citation["page_end"] = node.get("page_end")
                    repaired_fields.append("page_end")
            if not citation.get("quote"):
                citation["source"] = str(
                    citation.get("source") or "toc"
                )
        if "answerable" in args:
            answerable = bool(args.get("answerable"))
        else:
            answerable = bool(answer) and bool(
                "get_toc" in self.used_actions or self.evidence
            )
            repaired_fields.append("answerable")
        return (
            {
                "answer": answer,
                "answerable": answerable,
                "citations": citations,
            },
            bool(repaired_fields),
            sorted(set(repaired_fields)),
        )

    def _forced_finish(
        self,
        question: str,
        step: int,
        reason: str,
        *,
        protocol: str,
    ) -> Dict[str, Any]:
        messages = self._forced_finish_messages(question)
        args: Optional[Dict[str, Any]] = None
        self.llm_calls += 1
        if protocol in {"auto", "tools"}:
            response = self.gateway.chat_with_tools(
                messages,
                [FINISH_TOOL],
                tool_choice={
                    "type": "function",
                    "function": {"name": "finish"},
                },
            )
            if response is not None:
                self._consume_usage(response.get("usage"))
                for tool_call in response.get("tool_calls") or []:
                    function = tool_call.get("function") or {}
                    if function.get("name") != "finish":
                        continue
                    raw_args = function.get("arguments") or "{}"
                    try:
                        parsed = (
                            json.loads(raw_args)
                            if isinstance(raw_args, str)
                            else dict(raw_args)
                        )
                    except (TypeError, ValueError):
                        parsed = None
                    if isinstance(parsed, dict):
                        args = parsed
                        break
        else:
            json_messages = list(messages)
            json_messages[0] = {
                "role": "system",
                "content": (
                    json_messages[0]["content"]
                    + "\n只输出 JSON：{\"action\":\"finish\",\"args\":{"
                    "\"answer\":\"...\",\"answerable\":true,"
                    "\"citations\":[{\"node_id\":\"...\","
                    "\"page_start\":1,\"page_end\":1,\"quote\":\"...\"}]}}。"
                    "目录结构题可引用 {\"source\":\"toc\","
                    "\"node_id\":\"...\"}。参数 Schema："
                    + json.dumps(
                        FINISH_TOOL["function"]["parameters"],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                ),
            }
            parsed = self.gateway._chat_json(
                json_messages,
                self.config.llm_model,
                "检索 Agent（强制 finish）",
            )
            self.tokens += sum(
                estimate_tokens(str(message.get("content") or ""))
                for message in json_messages
            )
            if (
                isinstance(parsed, dict)
                and parsed.get("action") == "finish"
                and isinstance(parsed.get("args"), dict)
            ):
                args = parsed["args"]
        if args is None:
            result = {
                "answer": "预算耗尽，且模型未返回可用的 finish 结果。",
                "answerable": False,
                "citations": [],
                "forced_finish": True,
                "finish_step": step,
                "finish_reason": reason,
                "finish_protocol": protocol,
                "finish_args_repaired": False,
                "finish_repaired_fields": [],
                "evidence_nodes": sorted(self.evidence),
            }
        else:
            result = self._finish(args, forced=True, step=step)
            result["finish_reason"] = reason
            result["finish_protocol"] = protocol
        result["finish_reason"] = reason
        self._trace(
            {
                "type": "forced_finish",
                "step": step,
                "reason": reason,
                "evidence_nodes": list(self.evidence),
                "protocol": protocol,
                "answerable": result["answerable"],
                "llm_calls": self.llm_calls,
            }
        )
        return result


def ask(
    question: str,
    *,
    db: str,
    backend: RetrievalBackend,
    gateway: Any,
    config: Config,
    book_id: Optional[str] = None,
    protocol: str = "auto",
    trace_dir: Optional[str] = None,
    route_decision: str = "direct",
    route_reason: str = "",
) -> Dict[str, Any]:
    """Answer one question with the bounded retrieval agent."""
    agent = RetrievalAgent(
        db=db,
        backend=backend,
        gateway=gateway,
        config=config,
        protocol=protocol,
        trace_dir=trace_dir,
    )
    return agent.ask(
        question,
        book_id=book_id,
        route_decision=route_decision,
        route_reason=route_reason,
    )
