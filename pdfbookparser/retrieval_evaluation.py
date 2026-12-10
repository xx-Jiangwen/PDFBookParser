"""Synthetic-question retrieval evaluation and failure analysis."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .config import Config
from .llm import ModelGateway, extract_json
from .retrieval.backend import RetrievalBackend, select_backend
from .retrieval.search import SearchOptions, search
from .retrieval.tokenizer import tokenize
from .similarity import normalize_title

PROMPT_VERSION = "v1"
DEFAULT_SEED = 20261209
DEFAULT_OUTPUT = "output/eval/retrieval"
DEFAULT_TARGETS = {"physics-1": 120, "shiji-selected": 60}
MODES = ["bm25", "vector", "hybrid", "hybrid_hier"]
_CONTEXT_RE = re.compile(
    r"本节|本页|本文|这一段|上文|下文|如图|图\s*\d+(?:[.-]\d+)*",
    re.IGNORECASE,
)
_TITLE_NUMBER_RE = re.compile(
    r"^\s*(?:"
    r"第[一二三四五六七八九十百零〇两\d]+[章节篇卷部分]"
    r"|\d+(?:[.．]\d+)*[.．、]?"
    r"|[一二三四五六七八九十]+[、.．]"
    r")\s*"
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chapter_for_node(
    node: Mapping[str, Any],
    nodes: Mapping[str, Mapping[str, Any]],
) -> str:
    current = node
    seen = set()
    chapter = node["node_id"]
    while current and current["node_id"] not in seen:
        seen.add(current["node_id"])
        if int(current.get("level") or 0) == 1:
            chapter = current["node_id"]
        parent_id = current.get("parent_id")
        current = nodes.get(parent_id) if parent_id else None
    return chapter


def collect_book_chunks(
    backend: RetrievalBackend,
    book_id: str,
    min_chunk_chars: int = 100,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return all chunks and deterministic eligibility metadata for one book."""
    nodes = backend.get_all_nodes([book_id])
    chunks: List[Dict[str, Any]] = []
    eligible: List[Dict[str, Any]] = []
    for node in nodes.values():
        for chunk in backend.get_section_chunks(node["node_id"]):
            row = {
                **chunk,
                "path": list(node.get("path", [])),
                "printed_page": node.get("printed_page"),
                "level": node.get("level"),
                "chapter_id": _chapter_for_node(node, nodes),
                "chapter_title": (
                    nodes.get(_chapter_for_node(node, nodes), {}).get("title")
                    or node.get("title")
                ),
            }
            chunks.append(row)
            types = set(chunk.get("block_types") or [])
            if (
                int(chunk.get("char_count") or len(chunk.get("text", "")))
                < min_chunk_chars
            ):
                continue
            if types == {"table"}:
                continue
            eligible.append(row)
    return chunks, eligible


def index_fingerprint(chunks: Sequence[Mapping[str, Any]]) -> str:
    """Hash sorted node/chunk/text identities for one book."""
    identities = sorted(
        (
            str(chunk["node_id"]),
            str(chunk["chunk_id"]),
            _sha256(str(chunk.get("text") or "")),
        )
        for chunk in chunks
    )
    return _sha256(
        json.dumps(identities, ensure_ascii=False, separators=(",", ":"))
    )


def stable_split(chunk_id: str) -> str:
    """Assign one chunk and all of its questions to a deterministic split."""
    return "dev" if hashlib.sha256(chunk_id.encode("utf-8")).digest()[0] % 2 == 0 else "test"


def sample_chunks_by_chapter(
    eligible: Sequence[Mapping[str, Any]],
    target: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Deterministically sample chunks proportionally by top-level chapter."""
    if target <= 0 or not eligible:
        return []
    if target >= len(eligible):
        return sorted(
            (dict(chunk) for chunk in eligible),
            key=lambda chunk: str(chunk["chunk_id"]),
        )
    by_chapter: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for chunk in eligible:
        by_chapter.setdefault(str(chunk["chapter_id"]), {}).setdefault(
            str(chunk["node_id"]),
            [],
        ).append(dict(chunk))
    chapter_ids = sorted(by_chapter)
    totals = {
        chapter: sum(len(items) for items in by_chapter[chapter].values())
        for chapter in chapter_ids
    }
    total = sum(totals.values())
    raw_quotas = {
        chapter: target * totals[chapter] / float(total)
        for chapter in chapter_ids
    }
    quotas = {
        chapter: int(math.floor(value))
        for chapter, value in raw_quotas.items()
    }
    remaining = target - sum(quotas.values())
    for chapter in sorted(
        chapter_ids,
        key=lambda value: (-(raw_quotas[value] - quotas[value]), value),
    )[:remaining]:
        quotas[chapter] += 1

    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []
    selected_ids = set()
    for chapter in chapter_ids:
        node_ids = sorted(by_chapter[chapter])
        rng.shuffle(node_ids)
        candidates: List[Dict[str, Any]] = []
        for node_id in node_ids:
            node_chunks = list(by_chapter[chapter][node_id])
            rng.shuffle(node_chunks)
            candidates.extend(node_chunks[:2])
        rng.shuffle(candidates)
        for chunk in candidates[: quotas[chapter]]:
            selected.append(chunk)
            selected_ids.add(chunk["chunk_id"])

    if len(selected) < min(target, len(eligible)):
        leftovers = [
            dict(chunk)
            for chunk in eligible
            if chunk["chunk_id"] not in selected_ids
        ]
        rng.shuffle(leftovers)
        per_node: Dict[str, int] = {}
        for chunk in selected:
            per_node[chunk["node_id"]] = per_node.get(chunk["node_id"], 0) + 1
        for chunk in leftovers:
            if per_node.get(chunk["node_id"], 0) >= 2:
                continue
            selected.append(chunk)
            per_node[chunk["node_id"]] = per_node.get(chunk["node_id"], 0) + 1
            if len(selected) >= target:
                break
    return selected


def question_overlap(question: str, chunk_text: str) -> float:
    """Character-token Jaccard between question and gold chunk."""
    left = set(tokenize(question))
    right = set(tokenize(chunk_text))
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return round(len(left & right) / float(len(left | right)), 4)


def _normalized_question(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text or "").lower()


def _title_leaks_into_question(title: str, normalized_question: str) -> bool:
    title_body = _TITLE_NUMBER_RE.sub("", title or "").strip()
    candidates = {
        _normalized_question(title),
        _normalized_question(title_body),
        normalize_title(title),
        normalize_title(title_body),
    }
    return any(
        len(candidate) >= 2 and candidate in normalized_question
        for candidate in candidates
        if candidate
    )


def _contains_four_char_copy(question: str, source: str) -> bool:
    normalized_question = _normalized_question(question)
    normalized_source = _normalized_question(source)
    return any(
        normalized_question[index : index + 4] in normalized_source
        for index in range(max(0, len(normalized_question) - 3))
    )


def _rule_status(
    question: Mapping[str, Any],
    chunk: Mapping[str, Any],
    seen: set,
) -> Optional[str]:
    qtype = question.get("type")
    text = question.get("text")
    if qtype not in {"keyword", "natural", "paraphrase"}:
        return "rule"
    if not isinstance(text, str):
        return "rule"
    text = text.strip()
    if len(text) < 3:
        return "rule"
    if qtype == "keyword" and len(text) > 12:
        return "rule"
    if qtype != "keyword" and len(text) > 120:
        return "rule"
    if _CONTEXT_RE.search(text):
        return "rule"
    normalized = _normalized_question(text)
    if normalized in seen:
        return "duplicate"
    seen.add(normalized)
    for title in chunk.get("path", []):
        if _title_leaks_into_question(str(title), normalized):
            return "rule"
    if qtype == "paraphrase" and _contains_four_char_copy(
        text,
        str(chunk.get("text") or ""),
    ):
        return "rule"
    return None


class PromptCache:
    """SHA-256 keyed cache for generation, validation and judge calls."""

    def __init__(self, directory: str, gateway: ModelGateway):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.gateway = gateway
        self.cache_hits = 0
        self.cache_misses = 0
        self._lock = threading.Lock()

    def key(self, model: str, messages: Sequence[Mapping[str, Any]]) -> str:
        payload = json.dumps(
            {"model": model, "messages": messages},
            ensure_ascii=False,
            sort_keys=True,
        )
        return _sha256(payload)

    @staticmethod
    def _cacheable(parsed: Any, purpose: str) -> bool:
        if not isinstance(parsed, dict):
            return False
        if purpose == "检索评测问题生成":
            questions = parsed.get("questions")
            if not isinstance(questions, list) or len(questions) != 3:
                return False
            return all(
                isinstance(question, dict)
                and question.get("type")
                in {"keyword", "natural", "paraphrase"}
                and isinstance(question.get("text"), str)
                for question in questions
            )
        if purpose == "检索评测问题校验":
            results = parsed.get("results")
            return isinstance(results, list) and bool(results)
        if purpose == "检索评测失败判官":
            return isinstance(parsed.get("answers_question"), bool)
        if purpose.startswith("P3c ") and purpose.endswith("作答"):
            return (
                isinstance(parsed.get("answer"), str)
                and isinstance(parsed.get("answerable"), bool)
                and isinstance(parsed.get("citations"), list)
            )
        if purpose == "P3c 答案判官":
            try:
                score = int(parsed.get("score"))
            except (TypeError, ValueError):
                return False
            return 0 <= score <= 2
        if purpose.startswith("P3d T") and purpose.endswith("结构问题生成"):
            value = parsed.get("question") or parsed.get("text")
            return isinstance(value, str) and bool(value.strip())
        if purpose.startswith("P3d T") and purpose.endswith("结构问题校验"):
            return (
                isinstance(parsed.get("answerable"), bool)
                and isinstance(parsed.get("self_contained"), bool)
                and isinstance(parsed.get("intent_valid"), bool)
                and 1 <= int(parsed.get("specific") or 0) <= 3
            )
        if purpose == "P3d 结构问答判官":
            try:
                score = int(parsed.get("score"))
            except (TypeError, ValueError):
                return False
            return 0 <= score <= 2
        return True

    def get_or_create(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        purpose: str,
    ) -> Tuple[Any, Dict[str, Any]]:
        key = self.key(model, messages)
        path = self.directory / (key + ".json")
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("parsed") is not None:
                with self._lock:
                    self.cache_hits += 1
                return cached.get("parsed"), {
                    "cache_hit": True,
                    "purpose": purpose,
                    "model": model,
                    "prompt": messages,
                    "response": cached.get("parsed"),
                    "usage": cached.get("usage") or {},
                    "error": None,
                }
        with self._lock:
            self.cache_misses += 1
        records_before = len(self.gateway.call_records)
        parsed = self.gateway._chat_json(
            messages,
            model,
            purpose,
        )
        usage: Dict[str, int] = {}
        response_text = None
        error = None
        for record in reversed(self.gateway.call_records[records_before:]):
            if (
                record.get("purpose") == purpose
                and record.get("prompt") == messages
            ):
                usage = record.get("usage") or {}
                response_text = record.get("response")
                error = record.get("error")
                break
        if self._cacheable(parsed, purpose):
            path.write_text(
                json.dumps(
                    {
                        "model": model,
                        "parsed": parsed,
                        "usage": usage,
                        "response": response_text,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return parsed, {
            "cache_hit": False,
            "purpose": purpose,
            "model": model,
            "prompt": messages,
            "response": response_text,
            "usage": usage,
            "error": error,
        }


def _generation_messages(chunk: Mapping[str, Any]) -> List[Dict[str, str]]:
    breadcrumb = " > ".join(chunk.get("path", []))
    return [
        {
            "role": "system",
            "content": (
                "你是书籍检索评测的问题编写者。只能使用给定段落中可回答的信息。"
                "问题不得出现“本节、本页、本文、这一段、上文、下文、如图、图 X.X”"
                "等依赖上下文的指代。不得让问题依赖章节标题；面包屑只用于理解语境，"
                "问题中不得复述章节标题措辞。keyword 是≤12字搜索关键词且不含疑问词；"
                "natural 是完整具体的自然语言问题；paraphrase 不得照抄原文连续4字以上，"
                "《史记》等古文必须改写为现代汉语问题。"
                "只输出 JSON：{\"questions\":[{\"type\":\"keyword\",\"text\":\"...\"},"
                "{\"type\":\"natural\",\"text\":\"...\"},"
                "{\"type\":\"paraphrase\",\"text\":\"...\"}]}"
            ),
        },
        {
            "role": "user",
            "content": "面包屑（仅语境）：%s\n\n段落：\n%s" % (
                breadcrumb,
                chunk.get("text", ""),
            ),
        },
    ]


def _validation_messages(
    chunk: Mapping[str, Any],
    questions: Sequence[Mapping[str, Any]],
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "你是严格的检索问题审核员。对每个问题判断："
                "answerable 是否仅凭段落可回答；self_contained 是否脱离上下文仍清楚；"
                "specific 为1-3，1表示过于泛泛，2表示较具体，3表示只有该段落能回答。"
                "只输出 JSON：{\"results\":[{\"index\":0,\"answerable\":true,"
                "\"self_contained\":true,\"specific\":3,\"reason\":\"简短理由\"}]}"
            ),
        },
        {
            "role": "user",
            "content": "段落：\n%s\n\n问题：\n%s" % (
                chunk.get("text", ""),
                json.dumps(questions, ensure_ascii=False),
            ),
        },
    ]


def _validation_map(parsed: Any, count: int) -> Dict[int, Dict[str, Any]]:
    rows = parsed.get("results") if isinstance(parsed, dict) else parsed
    if not isinstance(rows, list):
        return {}
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            index = int(row.get("index"))
        except (TypeError, ValueError):
            continue
        if 0 <= index < count:
            result[index] = row
    return result


def generate_dataset(
    *,
    backend: RetrievalBackend,
    backend_name: str,
    gateway: ModelGateway,
    config: Config,
    book_id: str,
    target_chunks: int,
    seed: int,
    cache_dir: str,
    out_path: str,
    min_chunk_chars: int = 100,
    max_concurrency: int = 4,
    gen_temperature: Optional[float] = 0.5,
) -> Dict[str, Any]:
    """Generate and validate a synthetic retrieval dataset."""
    if gen_temperature is not None:
        config.llm_temperature = float(gen_temperature)
    chunks, eligible = collect_book_chunks(
        backend,
        book_id,
        min_chunk_chars=min_chunk_chars,
    )
    sampled = sample_chunks_by_chapter(eligible, target_chunks, seed)
    sampled_ids = {chunk["chunk_id"] for chunk in sampled}
    previous: Dict[str, Any] = {}
    previous_path = Path(out_path)
    if previous_path.exists():
        loaded_previous = json.loads(previous_path.read_text(encoding="utf-8"))
        if (
            isinstance(loaded_previous, dict)
            and loaded_previous.get("book_id") == book_id
        ):
            previous = loaded_previous
    previous_model = str(
        previous.get("generation_model")
        or previous.get("model")
        or ""
    )
    resumed_retained = []
    resumed_chunks = set()
    for question in previous.get("questions", []):
        chunk_id = (question.get("gold") or {}).get("chunk_id")
        if (
            not chunk_id
            or chunk_id not in sampled_ids
            or question.get("status") == "rejected"
        ):
            continue
        item = json.loads(json.dumps(question, ensure_ascii=False))
        item["generation_model"] = (
            item.get("generation_model") or previous_model
        )
        item["validation_model"] = (
            item.get("validation_model")
            or previous.get("validation_model")
            or previous_model
        )
        resumed_retained.append(item)
        resumed_chunks.add(chunk_id)
    previous_stats = previous.get("stats") or {}
    previous_complete = (
        bool(previous_stats)
        and not previous_stats.get("incomplete", False)
        and int(previous.get("min_chunk_chars") or 100) == min_chunk_chars
        and int(previous_stats.get("sampled_chunks") or 0) == len(sampled)
    )
    fingerprint = index_fingerprint(chunks)
    cache = PromptCache(cache_dir, gateway)

    def process_chunk(chunk: Mapping[str, Any]) -> List[Dict[str, Any]]:
        generated, generation_call = cache.get_or_create(
            model=config.llm_model,
            messages=_generation_messages(chunk),
            purpose="检索评测问题生成",
        )
        questions = (
            generated.get("questions")
            if isinstance(generated, dict)
            else generated
        )
        if not isinstance(questions, list):
            return [
                {
                    "chunk": dict(chunk),
                    "calls": [generation_call],
                    "questions": [],
                    "failed": True,
                }
            ]
        normalized_questions = [
            question
            for question in questions
            if isinstance(question, dict)
        ][:3]
        if not normalized_questions:
            return [
                {
                    "chunk": dict(chunk),
                    "calls": [generation_call],
                    "questions": [],
                    "generated_count": 0,
                    "failed": True,
                }
            ]
        validation, validation_call = cache.get_or_create(
            model=config.llm_model,
            messages=_validation_messages(chunk, normalized_questions),
            purpose="检索评测问题校验",
        )
        validations = _validation_map(validation, len(normalized_questions))
        validation_failed = not validations
        seen: set = set()
        kept = []
        for index, question in enumerate(normalized_questions):
            rule = _rule_status(question, chunk, seen)
            validation_row = validations.get(index, {})
            kept.append(
                {
                    "question": question,
                    "rule": rule,
                    "validation": validation_row,
                }
            )
        return [
            {
                "chunk": dict(chunk),
                "calls": [generation_call, validation_call],
                "questions": kept,
                "generated_count": len(normalized_questions),
                "failed": (
                    validation_failed
                    or len(normalized_questions) < 3
                ),
            }
        ]

    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, max_concurrency)) as executor:
        futures = {
            executor.submit(process_chunk, chunk): chunk
            for chunk in sampled
            if chunk["chunk_id"] not in resumed_chunks
        }
        for future in as_completed(futures):
            results.extend(future.result())

    chunk_order = {
        chunk["chunk_id"]: index
        for index, chunk in enumerate(sampled)
    }
    results.sort(key=lambda item: chunk_order[item["chunk"]["chunk_id"]])
    new_retained: List[Dict[str, Any]] = []
    dropped_names = (
        "not_answerable",
        "not_self_contained",
        "too_generic",
        "rule",
        "duplicate",
    )
    dropped = (
        {
            name: int((previous_stats.get("dropped_by") or {}).get(name) or 0)
            for name in dropped_names
        }
        if previous_complete
        else {name: 0 for name in dropped_names}
    )
    generated = (
        int(previous_stats.get("generated") or len(resumed_retained))
        if previous_complete
        else len(resumed_retained)
    )
    failed_responses = 0
    for result in results:
        chunk = result["chunk"]
        if not previous_complete and result.get("failed"):
            failed_responses += 1
        if not previous_complete:
            generated += result.get("generated_count", len(result["questions"]))
        for row in result["questions"]:
            question = row["question"]
            rule = row["rule"]
            validation = row["validation"]
            if rule == "duplicate":
                if not previous_complete:
                    dropped["duplicate"] += 1
                continue
            if rule:
                if not previous_complete:
                    dropped["rule"] += 1
                continue
            if not validation.get("answerable", False):
                if not previous_complete:
                    dropped["not_answerable"] += 1
                continue
            if not validation.get("self_contained", False):
                if not previous_complete:
                    dropped["not_self_contained"] += 1
                continue
            try:
                specific = int(validation.get("specific"))
            except (TypeError, ValueError):
                specific = 0
            if specific < 2:
                if not previous_complete:
                    dropped["too_generic"] += 1
                continue
            new_retained.append(
                {
                    "type": question["type"],
                    "text": question["text"].strip(),
                    "gold": {
                        "chunk_id": chunk["chunk_id"],
                        "node_id": chunk["node_id"],
                        "path": list(chunk.get("path", [])),
                        "page_start": chunk.get("page_start"),
                        "page_end": chunk.get("page_end"),
                        "toc_page_start": chunk.get("printed_page"),
                    },
                    "gold_text": str(chunk.get("text") or ""),
                    "specific": specific,
                    "overlap": question_overlap(
                        question["text"],
                        str(chunk.get("text") or ""),
                    ),
                    "status": "auto",
                    "generation_model": config.llm_model,
                    "validation_model": config.llm_model,
                }
            )
    retained = resumed_retained + new_retained
    retained.sort(
        key=lambda item: chunk_order[item["gold"]["chunk_id"]]
    )
    for index, question in enumerate(retained, 1):
        question["qid"] = "%s:q%04d" % (book_id, index)
    error_text = " ".join(
        str(record.get("error") or "")
        for record in gateway.call_records
    )
    incomplete_reason = None
    if "AllocationQuota.FreeTierOnly" in error_text:
        incomplete_reason = "AllocationQuota.FreeTierOnly"
    elif failed_responses:
        incomplete_reason = "模型调用失败或返回内容不完整"
    generation_models = sorted(
        {
            str(question.get("generation_model") or "")
            for question in retained
            if question.get("generation_model")
        }
    )
    validation_models = sorted(
        {
            str(question.get("validation_model") or "")
            for question in retained
            if question.get("validation_model")
        }
    )
    dataset = {
        "book_id": book_id,
        "backend": backend_name,
        "min_chunk_chars": min_chunk_chars,
        "index_fingerprint": fingerprint,
        "seed": seed,
        "model": config.llm_model,
        "generation_model": config.llm_model,
        "validation_model": config.llm_model,
        "generation_models": generation_models,
        "validation_models": validation_models,
        "prompt_version": PROMPT_VERSION,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "stats": {
            "sampled_chunks": len(sampled),
            "eligible_chunks": len(eligible),
            "generated": generated,
            "kept": len(retained),
            "type_counts": {
                qtype: sum(1 for item in retained if item["type"] == qtype)
                for qtype in ("keyword", "natural", "paraphrase")
            },
            "dropped_by": dropped,
            "cache_hits": cache.cache_hits,
            "cache_misses": cache.cache_misses,
            "failed_responses": failed_responses,
            "resumed_chunks": len(resumed_chunks),
            "resumed_questions": len(resumed_retained),
            "incomplete": incomplete_reason is not None,
            "incomplete_reason": incomplete_reason,
        },
        "questions": retained,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    calls = [
        {**record, "cache_hit": False}
        for record in gateway.call_records
    ]
    calls.extend(
        record
        for result in results
        for record in result.get("calls", [])
        if record.get("cache_hit")
    )
    calls_path = out.with_suffix(".llm_calls.jsonl")
    calls_path.write_text(
        "".join(json.dumps(call, ensure_ascii=False) + "\n" for call in calls),
        encoding="utf-8",
    )
    return dataset


def review_dataset(
    dataset: Mapping[str, Any],
    *,
    sample: int,
    seed: int,
) -> Tuple[str, Dict[str, Any]]:
    """Render a stratified review worksheet and review summary."""
    questions = list(dataset.get("questions", []))
    accepted = sum(item.get("status") == "accepted" for item in questions)
    rejected = sum(item.get("status") == "rejected" for item in questions)
    summary = {
        "total": len(questions),
        "accepted": accepted,
        "rejected": rejected,
        "auto": len(questions) - accepted - rejected,
        "acceptance_rate": (
            round(accepted / float(accepted + rejected), 4)
            if accepted + rejected
            else None
        ),
        "by_type": {},
    }
    for qtype in ("keyword", "natural", "paraphrase"):
        typed = [item for item in questions if item.get("type") == qtype]
        type_accepted = sum(item.get("status") == "accepted" for item in typed)
        type_rejected = sum(item.get("status") == "rejected" for item in typed)
        summary["by_type"][qtype] = {
            "total": len(typed),
            "accepted": type_accepted,
            "rejected": type_rejected,
            "auto": len(typed) - type_accepted - type_rejected,
            "acceptance_rate": (
                round(
                    type_accepted / float(type_accepted + type_rejected),
                    4,
                )
                if type_accepted + type_rejected
                else None
            ),
        }
    rng = random.Random(seed)
    grouped = {
        qtype: [
            item
            for item in questions
            if item.get("type") == qtype
        ]
        for qtype in ("keyword", "natural", "paraphrase")
    }
    per_type = max(1, sample // 3) if sample else 0
    chosen = []
    for qtype in grouped:
        shuffled = list(grouped[qtype])
        rng.shuffle(shuffled)
        chosen.extend(shuffled[:per_type])
    if sample and len(chosen) < sample:
        remaining = [
            item for item in questions
            if item.get("qid") not in {chosen_item.get("qid") for chosen_item in chosen}
        ]
        rng.shuffle(remaining)
        chosen.extend(remaining[: sample - len(chosen)])
    lines = [
        "# 检索评测数据集审核：%s" % dataset.get("book_id"),
        "",
        "- 数据集：%s" % dataset.get("book_id"),
        "- 问题数：%d" % len(questions),
        "- 已接受 / 已拒绝 / 未审核：%d / %d / %d" % (
            accepted,
            rejected,
            len(questions) - accepted - rejected,
        ),
        "",
    ]
    for item in chosen:
        gold = item.get("gold", {})
        lines.extend(
            [
                "## %s · %s" % (item.get("qid"), item.get("type")),
                "",
                "- 问题：%s" % item.get("text"),
                "- 面包屑：%s" % " > ".join(gold.get("path", [])),
                "- 页码：PDF %s–%s；印刷页 %s" % (
                    gold.get("page_start"),
                    gold.get("page_end"),
                    gold.get("toc_page_start"),
                ),
                "- 校验：specific=%s，overlap=%s，status=%s" % (
                    item.get("specific"),
                    item.get("overlap"),
                    item.get("status"),
                ),
                "- 金标块：%s" % str(
                    item.get("gold_text")
                    or gold.get("text")
                    or "（数据集未内嵌原文，请在索引中按 chunk_id 查看）"
                )[:200],
                "",
            ]
        )
    lines.extend(
        [
            "## 审核方法",
            "",
            "逐题核对是否能由金标块回答、是否脱离上下文清楚、是否足够具体。",
            "核对后把数据集 JSON 中该题的 `status` 改为 `accepted` 或 `rejected`。",
            "",
        ]
    )
    return "\n".join(lines), summary


def _dataset_questions(
    dataset: Mapping[str, Any],
    *,
    include_unreviewed: bool,
) -> Tuple[List[Dict[str, Any]], bool]:
    selected = []
    has_auto = False
    for question in dataset.get("questions", []):
        status = question.get("status", "auto")
        if status == "rejected":
            continue
        if status == "auto":
            has_auto = True
            if not include_unreviewed:
                continue
        selected.append(dict(question))
    return selected, has_auto


def _dedup_section_ranking(hits: Sequence[Mapping[str, Any]]) -> List[str]:
    result = []
    seen = set()
    for hit in hits:
        node_id = hit.get("location", {}).get("node_id")
        if node_id and node_id not in seen:
            seen.add(node_id)
            result.append(node_id)
    return result


def _page_overlap(
    hit: Mapping[str, Any],
    gold: Mapping[str, Any],
) -> bool:
    start = hit.get("chunk", {}).get("page_start")
    end = hit.get("chunk", {}).get("page_end")
    gold_start = gold.get("page_start")
    gold_end = gold.get("page_end")
    if None in (start, end, gold_start, gold_end):
        return False
    return int(start) - 1 <= int(gold_end) and int(gold_start) - 1 <= int(end)


def evaluate_rankings(
    question: Mapping[str, Any],
    hits: Sequence[Mapping[str, Any]],
    *,
    hierarchy: Mapping[str, Mapping[str, Any]],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> Dict[str, Any]:
    """Compute section/page/block hits and near-miss for one query."""
    gold = question["gold"]
    section_ranking = _dedup_section_ranking(hits)
    gold_node = gold["node_id"]
    section_rank = (
        section_ranking.index(gold_node) + 1
        if gold_node in section_ranking
        else None
    )
    page_rank = next(
        (
            index
            for index, hit in enumerate(hits, 1)
            if _page_overlap(hit, gold)
        ),
        None,
    )
    block_rank = next(
        (
            index
            for index, hit in enumerate(hits, 1)
            if hit.get("chunk", {}).get("chunk_id") == gold["chunk_id"]
        ),
        None,
    )
    gold_node_data = hierarchy.get(gold_node, {})
    gold_parent = gold_node_data.get("parent_id")
    related = {gold_parent} if gold_parent else set()
    if gold_parent:
        related.update(
            node_id
            for node_id, node in hierarchy.items()
            if node.get("parent_id") == gold_parent and node_id != gold_node
        )
    related.update(
        node_id
        for node_id, node in hierarchy.items()
        if node.get("parent_id") == gold_node
    )
    ancestors = set()
    current = gold_node
    seen = set()
    while current and current not in seen:
        seen.add(current)
        ancestors.add(current)
        node = hierarchy.get(current, {})
        current = node.get("parent_id")
    top_nodes = {}
    for node_id, node in hierarchy.items():
        current = node_id
        seen = set()
        while current and current not in seen:
            seen.add(current)
            parent = hierarchy.get(current, {}).get("parent_id")
            if not parent:
                break
            current = parent
        top_nodes[node_id] = current
    near_miss = (
        section_rank is None
        and any(
            node_id in related
            for node_id in section_ranking[:3]
        )
    )
    return {
        "section_rank": section_rank,
        "section_recall": {
            "recall@%d" % k: bool(section_rank and section_rank <= k)
            for k in ks
        },
        "mrr@10": 1.0 / section_rank if section_rank and section_rank <= 10 else 0.0,
        "ndcg@3": (
            1.0 / math.log2(section_rank + 1)
            if section_rank and section_rank <= 3
            else 0.0
        ),
        "page_rank": page_rank,
        "page_recall": {
            "recall@%d" % k: bool(page_rank and page_rank <= k)
            for k in (1, 3)
        },
        "block_rank": block_rank,
        "near_miss@3": near_miss,
        "ancestor_hit@3": any(
            node_id in ancestors
            for node_id in section_ranking[:3]
        ),
        "chapter_hit@3": any(
            top_nodes.get(node_id) == top_nodes.get(gold_node)
            for node_id in section_ranking[:3]
        ),
    }


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return round(sum(values) / float(len(values)), 4) if values else 0.0


def aggregate_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-query retrieval metrics into section/page/block groups."""
    if not rows:
        return {
            "count": 0,
            "section": {},
            "page": {},
            "block": {},
            "mrr@10": 0.0,
            "ndcg@3": 0.0,
            "near_miss@3": 0.0,
            "ancestor_hit@3": 0.0,
            "chapter_hit@3": 0.0,
        }
    return {
        "count": len(rows),
        "section": {
            "recall@%d" % k: _mean(
                row["metrics"]["section_recall"]["recall@%d" % k]
                for row in rows
            )
            for k in (1, 3, 5, 10)
        },
        "page": {
            "recall@%d" % k: _mean(
                row["metrics"]["page_recall"]["recall@%d" % k]
                for row in rows
            )
            for k in (1, 3)
        },
        "block": {
            "recall@%d" % k: _mean(
                bool(
                    row["metrics"]["block_rank"]
                    and row["metrics"]["block_rank"] <= k
                )
                for row in rows
            )
            for k in (1, 3)
        },
        "mrr@10": _mean(row["metrics"]["mrr@10"] for row in rows),
        "ndcg@3": _mean(row["metrics"]["ndcg@3"] for row in rows),
        "near_miss@3": _mean(
            bool(row["metrics"]["near_miss@3"])
            for row in rows
        ),
        "ancestor_hit@3": _mean(
            bool(row["metrics"].get("ancestor_hit@3"))
            for row in rows
        ),
        "chapter_hit@3": _mean(
            bool(row["metrics"].get("chapter_hit@3"))
            for row in rows
        ),
    }


def bootstrap_pair(
    left: Sequence[float],
    right: Sequence[float],
    *,
    seed: int,
    iterations: int = 2000,
) -> Dict[str, Any]:
    """Estimate the paired mean difference and its bootstrap confidence interval."""
    if len(left) != len(right) or not left:
        return {"diff": 0.0, "ci95": [0.0, 0.0], "left_only": 0, "right_only": 0}
    rng = random.Random(seed)
    diffs = []
    count = len(left)
    for _ in range(iterations):
        indexes = [rng.randrange(count) for _ in range(count)]
        diff = sum(
            left[index] - right[index]
            for index in indexes
        ) / float(count)
        diffs.append(diff)
    diffs.sort()
    low = diffs[int(iterations * 0.025)]
    high = diffs[min(iterations - 1, int(iterations * 0.975))]
    return {
        "diff": round(sum(a - b for a, b in zip(left, right)) / count, 4),
        "ci95": [round(low, 4), round(high, 4)],
        "left_only": sum(a > 0 and b == 0 for a, b in zip(left, right)),
        "right_only": sum(b > 0 and a == 0 for a, b in zip(left, right)),
    }


def _judge_messages(
    question: Mapping[str, Any],
    hit: Mapping[str, Any],
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "判断返回片段是否能回答用户问题。只输出 JSON："
                "{\"answers_question\":true,\"reason\":\"简短理由\"}"
            ),
        },
        {
            "role": "user",
            "content": "问题：%s\n\n面包屑：%s\n\n片段：%s" % (
                question["text"],
                hit.get("location", {}).get("breadcrumb", ""),
                hit.get("chunk", {}).get("text", ""),
            ),
        },
    ]


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        max(0, int(round((len(ordered) - 1) * percentile))),
    )
    return round(ordered[index], 1)


def _metric_table(
    runs: Mapping[str, Sequence[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    return [
        {"name": name, **aggregate_metrics(rows)}
        for name, rows in runs.items()
    ]


def _ablation_variants() -> List[Tuple[str, SearchOptions]]:
    variants = []
    for value in (1.0, 2.0, 4.0):
        variants.append(
            ("title_boost=%g" % value, SearchOptions(title_boost=value))
        )
    for value in (0.0, 0.5, 1.0, 2.0):
        variants.append(
            ("section_weight=%g" % value, SearchOptions(section_weight=value))
        )
    for value in (20, 60, 100):
        variants.append(("rrf_k=%d" % value, SearchOptions(rrf_k=value)))
    for value in (1, 2, 5):
        variants.append(("max_per_node=%d" % value, SearchOptions(max_per_node=value)))
    return variants


def _node_hierarchy_map(backend: RetrievalBackend, book_id: str):
    return backend.get_all_nodes([book_id])


def run_evaluation(
    datasets: Sequence[Mapping[str, Any]],
    *,
    backends: Mapping[str, RetrievalBackend],
    gateway: ModelGateway,
    modes: Sequence[str],
    include_unreviewed: bool,
    ablation: bool,
    judge_failures: bool,
    judge_cap: int,
    seed: int,
    bootstrap_iterations: int,
    output_dir: str,
    cache_dir: str,
) -> Dict[str, Any]:
    """Evaluate datasets, write JSON/Markdown/JSONL and return the report."""
    started = time.monotonic()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset_info = []
    evaluation_datasets = []
    for dataset in datasets:
        questions, has_auto = _dataset_questions(
            dataset,
            include_unreviewed=include_unreviewed,
        )
        incomplete = bool((dataset.get("stats") or {}).get("incomplete"))
        if not incomplete:
            evaluation_datasets.append(dataset)
        dataset_info.append(
            {
                "book_id": dataset["book_id"],
                "questions": len(questions),
                "has_unreviewed": has_auto,
                "included_in_comparison": not incomplete,
                "incomplete": incomplete,
                "incomplete_reason": (
                    dataset.get("stats") or {}
                ).get("incomplete_reason"),
                "fingerprint": dataset.get("index_fingerprint"),
                "model": dataset.get("model"),
                "generation_model": dataset.get(
                    "generation_model",
                    dataset.get("model"),
                ),
                "validation_model": dataset.get(
                    "validation_model",
                    dataset.get("model"),
                ),
                "generation_models": dataset.get(
                    "generation_models",
                    [dataset.get("model")],
                ),
                "validation_models": dataset.get(
                    "validation_models",
                    [dataset.get("model")],
                ),
                "seed": dataset.get("seed"),
                "prompt_version": dataset.get("prompt_version"),
                "generation_stats": dataset.get("stats") or {},
            }
        )
    if not evaluation_datasets:
        raise ValueError("没有完整数据集可用于检索评测")
    rows_by_run: Dict[str, List[Dict[str, Any]]] = {}
    all_rows: List[Dict[str, Any]] = []
    for backend_name, backend in backends.items():
        for dataset in datasets:
            chunks, _eligible = collect_book_chunks(
                backend,
                dataset["book_id"],
            )
            current_fingerprint = index_fingerprint(chunks)
            if current_fingerprint != dataset.get("index_fingerprint"):
                raise ValueError(
                    "索引指纹不一致：%s；请重新生成数据集"
                    % dataset["book_id"]
                )
    gateway_calls_before = dict(gateway.calls)
    call_records_before = len(gateway.call_records)
    query_took: List[float] = []
    node_cache: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    query_texts = sorted(
        {
            question["text"]
            for dataset in evaluation_datasets
            for question in _dataset_questions(
                dataset,
                include_unreviewed=include_unreviewed,
            )[0]
        }
    )
    embed_queries = getattr(gateway, "embed", None)
    if query_texts and callable(embed_queries):
        embed_queries(query_texts)
    for backend_name, backend in backends.items():
        for dataset in evaluation_datasets:
            questions, _ = _dataset_questions(
                dataset,
                include_unreviewed=include_unreviewed,
            )
            key = (backend_name, dataset["book_id"])
            if key not in node_cache:
                node_cache[key] = _node_hierarchy_map(
                    backend,
                    dataset["book_id"],
                )
            for mode in modes:
                run_name = "%s:%s" % (backend_name, mode)
                run_rows = rows_by_run.setdefault(run_name, [])
                for question in questions:
                    result = search(
                        "",
                        question["text"],
                        top_k=10,
                        mode=mode,
                        book_ids=[dataset["book_id"]],
                        gateway=gateway,
                        backend=backend,
                    )
                    query_took.append(float(result.get("took_ms") or 0))
                    metrics = evaluate_rankings(
                        question,
                        result.get("hits", []),
                        hierarchy=node_cache[key],
                    )
                    row = {
                        "backend": backend_name,
                        "mode": mode,
                        "book_id": dataset["book_id"],
                        "qid": question["qid"],
                        "split": stable_split(
                            question.get("gold", {}).get("chunk_id", "")
                        ),
                        "type": question["type"],
                        "overlap": question["overlap"],
                        "chapter": (
                            question.get("gold", {}).get("path") or [""]
                        )[0],
                        "question": question,
                        "hits": result.get("hits", []),
                        "metrics": metrics,
                        "took_ms": result.get("took_ms"),
                    }
                    run_rows.append(row)
                    all_rows.append(row)
    main_tables = _metric_table(rows_by_run)
    by_book = {}
    run_latency = {}
    for run_name, rows in rows_by_run.items():
        book_ids = sorted({row["book_id"] for row in rows})
        by_book[run_name] = {
            book_id: aggregate_metrics(
                [row for row in rows if row["book_id"] == book_id]
            )
            for book_id in book_ids
        }
        run_latency[run_name] = {
            "p50_ms": _percentile(
                [float(row.get("took_ms") or 0) for row in rows],
                0.5,
            ),
            "p95_ms": _percentile(
                [float(row.get("took_ms") or 0) for row in rows],
                0.95,
            ),
        }
    significance = []
    baseline_rows = {
        (row["backend"], row["qid"]): row
        for row in all_rows
        if row["mode"] == "hybrid"
    }
    comparisons = (
        ("hybrid_hier", "hybrid"),
        ("hybrid", "bm25"),
        ("hybrid", "vector"),
    )
    for left_mode, right_mode in comparisons:
        for backend_name in backends:
            left_rows = {
                row["qid"]: row
                for row in all_rows
                if row["backend"] == backend_name and row["mode"] == left_mode
            }
            right_rows = {
                row["qid"]: row
                for row in all_rows
                if row["backend"] == backend_name and row["mode"] == right_mode
            }
            qids = sorted(set(left_rows) & set(right_rows))
            for metric in ("recall@3", "ndcg@3"):
                left_values = []
                right_values = []
                for qid in qids:
                    if metric == "recall@3":
                        left_values.append(
                            float(
                                left_rows[qid]["metrics"]["section_recall"][metric]
                            )
                        )
                        right_values.append(
                            float(
                                right_rows[qid]["metrics"]["section_recall"][metric]
                            )
                        )
                    else:
                        left_values.append(float(left_rows[qid]["metrics"][metric]))
                        right_values.append(float(right_rows[qid]["metrics"][metric]))
                stat = bootstrap_pair(
                    left_values,
                    right_values,
                    seed=seed,
                    iterations=bootstrap_iterations,
                )
                significance.append(
                    {
                        "backend": backend_name,
                        "comparison": "%s vs %s" % (left_mode, right_mode),
                        "metric": metric,
                        **stat,
                        "significant": not (
                            stat["ci95"][0] <= 0 <= stat["ci95"][1]
                        ),
                    }
                )

    group_tables = {}
    for group_name, getter in (
        ("type", lambda row: row["type"]),
        (
            "overlap",
            lambda row: (
                "<0.15"
                if row["overlap"] < 0.15
                else ("0.15-0.35" if row["overlap"] < 0.35 else ">=0.35")
            ),
        ),
        ("chapter", lambda row: row["chapter"]),
    ):
        group_tables[group_name] = {}
        for value in sorted({getter(row) for row in all_rows}):
            group_tables[group_name][str(value)] = {}
            for backend_name in backends:
                for mode in modes:
                    grouped = [
                        row
                        for row in rows_by_run["%s:%s" % (backend_name, mode)]
                        if getter(row) == value
                    ]
                    group_tables[group_name][str(value)][
                        "%s:%s" % (backend_name, mode)
                    ] = aggregate_metrics(grouped)

    ablation_tables = {}
    if ablation:
        for backend_name, backend in backends.items():
            rows = []
            for name, options in _ablation_variants():
                option_rows = []
                for dataset in evaluation_datasets:
                    questions, _ = _dataset_questions(
                        dataset,
                        include_unreviewed=include_unreviewed,
                    )
                    hierarchy = node_cache[(backend_name, dataset["book_id"])]
                    for question in questions:
                        result = search(
                            "",
                            question["text"],
                            top_k=10,
                            mode="hybrid_hier",
                            book_ids=[dataset["book_id"]],
                            gateway=gateway,
                            backend=backend,
                            options=options,
                        )
                        option_rows.append(
                            {
                                "metrics": evaluate_rankings(
                                    question,
                                    result.get("hits", []),
                                    hierarchy=hierarchy,
                                )
                            }
                        )
                rows.append(
                    {
                        "name": name,
                        "options": {
                            "title_boost": options.title_boost,
                            "section_weight": options.section_weight,
                            "rrf_k": options.rrf_k,
                            "max_per_node": options.max_per_node,
                        },
                        **aggregate_metrics(option_rows),
                    }
                )
            ablation_tables[backend_name] = rows

    judge_results = {}
    judge_calls: List[Dict[str, Any]] = []
    if judge_failures:
        cache = PromptCache(cache_dir, gateway)
        judge_blocked_reason = None
        for backend_name in backends:
            for mode in ("bm25", "hybrid_hier"):
                if mode not in modes:
                    continue
                calls = 0
                rows = rows_by_run["%s:%s" % (backend_name, mode)]
                strict_values = [
                    float(row["metrics"]["section_recall"]["recall@3"])
                    for row in rows
                ]
                loose_values = list(strict_values)
                missing = [
                    (index, row)
                    for index, (row, value) in enumerate(zip(rows, strict_values))
                    if not value and row["hits"]
                ]
                computed = True
                reason = None
                if judge_blocked_reason:
                    computed = False
                    reason = judge_blocked_reason
                elif judge_cap == 0 and missing:
                    computed = False
                    reason = "judge_cap_reached"
                else:
                    pending = missing[: max(0, judge_cap - calls)]
                    if len(pending) < len(missing):
                        reason = "judge_cap_reached"

                    def judge_one(item):
                        index, row = item
                        parsed, record = cache.get_or_create(
                            model=gateway.config.llm_model,
                            messages=_judge_messages(
                                row["question"],
                                row["hits"][0],
                            ),
                            purpose="检索评测失败判官",
                        )
                        return index, row, parsed, record

                    def apply_judge_result(result) -> bool:
                        nonlocal calls, computed, reason, judge_blocked_reason
                        index, row, parsed, record = result
                        calls += 1
                        judge_calls.append(record)
                        if (
                            not isinstance(parsed, dict)
                            or not isinstance(
                                parsed.get("answers_question"),
                                bool,
                            )
                        ):
                            computed = False
                            error = str(record.get("error") or "")
                            reason = (
                                "AllocationQuota.FreeTierOnly"
                                if "AllocationQuota.FreeTierOnly" in error
                                else "judge_unavailable"
                            )
                            judge_blocked_reason = reason
                            return False
                        row["judge"] = parsed
                        if parsed.get("answers_question"):
                            loose_values[index] = 1.0
                        return True

                    if pending:
                        available = apply_judge_result(
                            judge_one(pending[0])
                        )
                        if available and len(pending) > 1:
                            with ThreadPoolExecutor(
                                max_workers=min(8, len(pending) - 1)
                            ) as executor:
                                futures = [
                                    executor.submit(judge_one, item)
                                    for item in pending[1:]
                                ]
                                for future in as_completed(futures):
                                    apply_judge_result(future.result())
                judge_results["%s:%s" % (backend_name, mode)] = {
                    "strict_recall@3": _mean(strict_values),
                    "loose_recall@3": _mean(loose_values) if computed else None,
                    "loose_status": (
                        "not_computed"
                        if not computed
                        else ("capped" if reason else "computed")
                    ),
                    "reason": reason,
                    "judge_calls": calls,
                }

    gateway_calls_after = dict(gateway.calls)
    run_call_records = gateway.call_records[call_records_before:]
    embedding_calls = (
        gateway_calls_after.get("embedding", 0)
        - gateway_calls_before.get("embedding", 0)
    )
    embedding_tokens = sum(
        int((record.get("usage") or {}).get("total_tokens") or 0)
        for record in run_call_records
        if record.get("channel") == "embedding"
    )
    llm_calls = (
        gateway_calls_after.get("llm", 0)
        - gateway_calls_before.get("llm", 0)
    )
    vlm_calls = (
        gateway_calls_after.get("vlm", 0)
        - gateway_calls_before.get("vlm", 0)
    )
    llm_tokens = sum(
        int((record.get("usage") or {}).get("total_tokens") or 0)
        for record in run_call_records
        if record.get("channel") == "llm"
    )
    vlm_tokens = sum(
        int((record.get("usage") or {}).get("total_tokens") or 0)
        for record in run_call_records
        if record.get("channel") == "vlm"
    )
    report = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": seed,
        "datasets": dataset_info,
        "judge_model": gateway.config.llm_model,
        "include_unreviewed": include_unreviewed,
        "main": main_tables,
        "by_book": by_book,
        "significance": significance,
        "groups": group_tables,
        "ablations": ablation_tables,
        "backend_equivalence": {
            mode: {
                backend_name: aggregate_metrics(
                    rows_by_run.get("%s:%s" % (backend_name, mode), [])
                )
                for backend_name in backends
            }
            for mode in modes
        },
        "judge": judge_results,
        "cost": {
            "llm_calls": llm_calls,
            "vlm_calls": vlm_calls,
            "embedding_calls": embedding_calls,
            "llm_tokens": llm_tokens,
            "vlm_tokens": vlm_tokens,
            "embedding_tokens": embedding_tokens,
            "judge_cache_hits": sum(
                bool(record.get("cache_hit"))
                for record in judge_calls
            ),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        },
        "latency": {
            "p50_ms": _percentile(query_took, 0.5),
            "p95_ms": _percentile(query_took, 0.95),
            "by_run": run_latency,
        },
    }
    report = report
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(
        render_retrieval_report(report),
        encoding="utf-8",
    )
    (out / "failures.md").write_text(
        render_failures(report, rows_by_run),
        encoding="utf-8",
    )
    with (out / "per_query.jsonl").open("w", encoding="utf-8") as stream:
        for row in all_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    if judge_calls or run_call_records:
        calls = [
            {**record, "cache_hit": False}
            for record in run_call_records
        ]
        calls.extend(
            record
            for record in judge_calls
            if record.get("cache_hit")
        )
        (out / "llm_calls.jsonl").write_text(
            "".join(json.dumps(call, ensure_ascii=False) + "\n" for call in calls),
            encoding="utf-8",
        )
    return report


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return ("%." + str(digits) + "f") % value
    return str(value)


def render_retrieval_report(report: Mapping[str, Any]) -> str:
    """Render the retrieval comparison report as Markdown."""
    unreviewed = any(item.get("has_unreviewed") for item in report["datasets"])
    title = "# 检索评测"
    if unreviewed:
        title += "（基于未审核数据集）"
    main = report.get("main", [])
    question_count = sum(
        int(item.get("questions") or 0)
        for item in report.get("datasets", [])
        if item.get("included_in_comparison", True)
    )
    excluded = [
        item
        for item in report.get("datasets", [])
        if not item.get("included_in_comparison", True)
    ]
    lines = [
        title,
        "",
        "- 种子：%s；失败判官模型：%s" % (
            report.get("seed"),
            report.get("judge_model") or "—",
        ),
        "- 提示词版本：%s" % (
            " / ".join(
                sorted(
                    {
                        str(item.get("prompt_version"))
                        for item in report.get("datasets", [])
                        if item.get("prompt_version")
                    }
                )
            )
            or "—"
        ),
        "",
    ]
    for item in report.get("datasets", []):
        stats = item.get("generation_stats") or {}
        generated = int(stats.get("generated") or 0)
        kept = int(stats.get("kept") or item.get("questions") or 0)
        dropped = sum(
            int(value or 0)
            for value in (stats.get("dropped_by") or {}).values()
        )
        kept_ratio = kept / float(generated) if generated else None
        lines.append(
            "- %s：保留 %d / 生成 %d（%s），丢弃 %d；生成模型 %s；校验模型 %s；%s" % (
                item.get("book_id"),
                kept,
                generated,
                _fmt(kept_ratio, 3),
                dropped,
                " / ".join(
                    str(model)
                    for model in (item.get("generation_models") or [])
                    if model
                )
                or "—",
                " / ".join(
                    str(model)
                    for model in (item.get("validation_models") or [])
                    if model
                )
                or "—",
                (
                    "不完整，已排除：%s" % item.get("incomplete_reason")
                    if item.get("incomplete")
                    else (
                        "含未审核题"
                        if item.get("has_unreviewed")
                        else "已审核题"
                    )
                ),
            )
        )
    if report.get("datasets"):
        lines.append("")
    lines.extend(["## 摘要结论", ""])
    if excluded:
        lines.extend(
            [
                "以下数据集不完整，未纳入主表、显著性检验、消融和失败统计：%s。" % "、".join(
                    str(item.get("book_id"))
                    for item in excluded
                ),
                "",
            ]
        )
    if main:
        best = max(
            main,
            key=lambda row: float(row.get("section", {}).get("recall@3") or 0),
        )
        recall_comparisons = [
            row
            for row in report.get("significance", [])
            if row.get("metric") == "recall@3"
        ]
        significant = sum(bool(row.get("significant")) for row in recall_comparisons)
        lines.append(
            "本次评估 %d 道题，合并结果中 %s 的节 Recall@3 最高，为 %s。" % (
                question_count,
                best["name"],
                _fmt(best.get("section", {}).get("recall@3")),
            )
        )
        lines.append(
            "Recall@3 的配对比较共有 %d 组，其中 %d 组的 95%% 置信区间不包含 0。" % (
                len(recall_comparisons),
                significant,
            )
        )
        near_miss = max(
            main,
            key=lambda row: float(row.get("near_miss@3") or 0),
        )
        lines.append(
            "近失率最高的是 %s，为 %s；该指标只统计未命中金标节但 top-3 命中父、兄弟或子节点的情况。" % (
                near_miss["name"],
                _fmt(near_miss.get("near_miss@3")),
            )
        )
    else:
        lines.append("本次运行没有可用于汇总的问题。")
    if unreviewed:
        lines.append("本题集仍包含未审核题目，结论仅作方法比较，不能替代人工确认。")
    lines.append("")
    lines.extend(
        [
            "数据集问题数：%d；后端方式数：%d。" % (question_count, len(main)),
            "",
        ]
    )
    by_book = report.get("by_book", {})
    if by_book:
        book_ids = sorted(
            {
                book_id
                for values in by_book.values()
                for book_id in values
            }
        )
        lines.extend(
            [
                "## 分书结果（主视图）",
                "",
                "| 方式 | 书 | 节 R@1 | 节 R@3 | 页 R@3 | 块 R@3 | 近失@3 |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in main:
            for book_id in book_ids:
                metrics = by_book.get(row["name"], {}).get(book_id)
                if not metrics:
                    continue
                lines.append(
                    "| %s | %s | %s | %s | %s | %s | %s |" % (
                        row["name"],
                        book_id,
                        _fmt(metrics["section"].get("recall@1")),
                        _fmt(metrics["section"].get("recall@3")),
                        _fmt(metrics["page"].get("recall@3")),
                        _fmt(metrics["block"].get("recall@3")),
                        _fmt(metrics.get("near_miss@3")),
                    )
                )
        lines.append("")
    generator_names = sorted(
        {
            str(model)
            for item in report.get("datasets", [])
            if item.get("included_in_comparison", True)
            for model in (item.get("generation_models") or [])
            if model
        }
    )
    lines.extend(["## 合并主表", ""])
    if len(generator_names) > 1:
        lines.extend(
            [
                "> 此表混合了不同生成模型：%s；跨书比较应优先参考上面的分书结果。"
                % "、".join(generator_names),
                "",
            ]
        )
    run_names = [row["name"] for row in main]
    for section_title, metrics in (
        ("节命中", ("recall@1", "recall@3", "recall@5", "recall@10", "mrr@10", "ndcg@3")),
        ("页命中", ("recall@1", "recall@3")),
        ("严格块命中", ("recall@1", "recall@3")),
    ):
        lines.extend(
            [
                "### %s" % section_title,
                "",
                "| 指标 | %s |" % " | ".join(run_names),
                "|---|%s|" % "|".join("---:" for _ in run_names),
            ]
        )
        for metric in metrics:
            values = []
            for row in main:
                group = (
                    row.get("section", {})
                    if section_title == "节命中"
                    else (
                        row.get("page", {})
                        if section_title == "页命中"
                        else row.get("block", {})
                    )
                )
                if section_title == "节命中" and metric in ("mrr@10", "ndcg@3"):
                    value = row.get(metric)
                else:
                    value = group.get(metric)
                values.append(_fmt(value))
            lines.append("| %s | %s |" % (metric, " | ".join(values)))
        if section_title == "节命中":
            lines.append(
                "| near_miss@3 | %s |" % " | ".join(
                    _fmt(row.get("near_miss@3"))
                    for row in main
                )
            )
            for metric in ("ancestor_hit@3", "chapter_hit@3"):
                lines.append(
                    "| %s | %s |" % (
                        metric,
                        " | ".join(
                            _fmt(row.get(metric))
                            for row in main
                        ),
                    )
                )
        lines.append("")

    lines.extend(
        [
            "## 显著性",
            "",
            "配对 bootstrap 对问题重采样；95% 置信区间包含 0 时标记为差异不显著。",
            "",
            "| 后端 | 对比 | 指标 | 差值 | 95% CI | A-only | B-only | 判断 |",
            "|---|---|---|---:|---|---:|---:|---|",
        ]
    )
    for row in report.get("significance", []):
        lines.append(
            "| %s | %s | %s | %s | [%s, %s] | %d | %d | %s |" % (
                row["backend"],
                row["comparison"],
                row["metric"],
                _fmt(row["diff"]),
                _fmt(row["ci95"][0]),
                _fmt(row["ci95"][1]),
                row["left_only"],
                row["right_only"],
                "显著" if row["significant"] else "差异不显著",
            )
        )

    groups = report.get("groups", {})
    if groups:
        lines.extend(["", "## 分组结果", ""])
        for group_name, title_text in (
            ("type", "按问题类型"),
            ("overlap", "按词汇重合度"),
            ("chapter", "按金标所在章"),
        ):
            table = groups.get(group_name, {})
            if not table:
                continue
            columns = sorted(
                {
                    run_name
                    for values in table.values()
                    for run_name in values
                }
            )
            lines.extend(
                [
                    "### %s" % title_text,
                    "",
                    "| 分组 | 指标 | %s |" % " | ".join(columns),
                    "|---|---|%s|" % "|".join("---:" for _ in columns),
                ]
            )
            for value in sorted(table):
                for metric in ("section R@3", "page R@3", "nDCG@3"):
                    values = []
                    for column in columns:
                        metrics = table[value].get(column, {})
                        if metric == "section R@3":
                            current = metrics.get("section", {}).get("recall@3")
                        elif metric == "page R@3":
                            current = metrics.get("page", {}).get("recall@3")
                        else:
                            current = metrics.get("ndcg@3")
                        values.append(_fmt(current))
                    lines.append(
                        "| %s | %s | %s |" % (
                            value,
                            metric,
                            " | ".join(values),
                        )
                    )
            lines.append("")

    ablations = report.get("ablations", {})
    if ablations:
        lines.extend(
            [
                "## 消融",
                "",
                "| 后端 | 变体 | 节 R@1 | 节 R@3 | MRR@10 | nDCG@3 | 近失@3 |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for backend_name in sorted(ablations):
            for row in ablations[backend_name]:
                lines.append(
                    "| %s | %s | %s | %s | %s | %s | %s |" % (
                        backend_name,
                        row["name"],
                        _fmt(row["section"].get("recall@1")),
                        _fmt(row["section"].get("recall@3")),
                        _fmt(row.get("mrr@10")),
                        _fmt(row.get("ndcg@3")),
                        _fmt(row.get("near_miss@3")),
                    )
                )
        lines.append("")

    equivalence = report.get("backend_equivalence", {})
    lines.extend(
        [
            "## 后端对等性",
            "",
            "| 模式 | 后端 | 节 R@3 | 页 R@3 | nDCG@3 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for mode in sorted(equivalence):
        for backend_name in sorted(equivalence[mode]):
            row = equivalence[mode][backend_name]
            lines.append(
                "| %s | %s | %s | %s | %s |" % (
                    mode,
                    backend_name,
                    _fmt(row.get("section", {}).get("recall@3")),
                    _fmt(row.get("page", {}).get("recall@3")),
                    _fmt(row.get("ndcg@3")),
                )
            )
    if "es" in equivalence.get("hybrid_hier", {}) and (
        "sqlite" in equivalence.get("hybrid_hier", {})
    ):
        es_row = equivalence["hybrid_hier"]["es"]
        sqlite_row = equivalence["hybrid_hier"]["sqlite"]
        section_diff = (
            float(es_row["section"].get("recall@3") or 0)
            - float(sqlite_row["section"].get("recall@3") or 0)
        )
        page_diff = (
            float(es_row["page"].get("recall@3") or 0)
            - float(sqlite_row["page"].get("recall@3") or 0)
        )
        lines.extend(
            [
                "",
                "hybrid_hier 的 ES 减 SQLite：节 R@3 = %s，页 R@3 = %s。" % (
                    _fmt(section_diff),
                    _fmt(page_diff),
                ),
            ]
        )
    lines.extend(["", "## 成本与耗时", ""])
    cost = report.get("cost", {})
    lines.extend(
        [
            "- LLM 调用：%s；token：%s" % (
                cost.get("llm_calls", "—"),
                cost.get("llm_tokens", "—"),
            ),
            "- VLM 调用：%s；token：%s" % (
                cost.get("vlm_calls", "—"),
                cost.get("vlm_tokens", "—"),
            ),
            "- Embedding 调用：%s；token：%s" % (
                cost.get("embedding_calls", "—"),
                cost.get("embedding_tokens", "—"),
            ),
            "- 判官缓存命中：%s" % cost.get("judge_cache_hits", 0),
            "- 查询 P50 / P95：%s / %s ms" % (
                report["latency"].get("p50_ms"),
                report["latency"].get("p95_ms"),
            ),
            "- 总耗时：%s 秒" % cost.get("elapsed_seconds", "—"),
            "",
            "| 运行 | P50 | P95 |",
            "|---|---:|---:|",
        ]
    )
    for run_name, values in sorted(report["latency"].get("by_run", {}).items()):
        lines.append(
            "| %s | %s ms | %s ms |" % (
                run_name,
                values.get("p50_ms"),
                values.get("p95_ms"),
            )
        )
    if report.get("judge"):
        lines.extend(
            [
                "",
                "## 失败判官",
                "",
                "> 宽松 Recall 是含 LLM 判官偏差的上界。",
                "",
                "```json",
                json.dumps(report["judge"], ensure_ascii=False, indent=2),
                "```",
            ]
        )
    return "\n".join(lines) + "\n"


def render_failures(
    _report: Mapping[str, Any],
    rows_by_run: Mapping[str, Sequence[Mapping[str, Any]]],
) -> str:
    """Render failures with BM25 and hierarchy results side by side."""
    lines = ["# 检索失败明细", ""]
    backend_names = sorted(
        {
            row["backend"]
            for values in rows_by_run.values()
            for row in values
        }
    )
    for backend_name in backend_names:
        modes = {
            mode: rows_by_run.get("%s:%s" % (backend_name, mode), [])
            for mode in ("bm25", "hybrid_hier")
        }
        rows_by_qid = {
            mode: {row["qid"]: row for row in rows}
            for mode, rows in modes.items()
        }
        failed_qids = sorted(
            {
                row["qid"]
                for mode_rows in modes.values()
                for row in mode_rows
                if not row["metrics"]["section_recall"]["recall@3"]
            }
        )
        lines.extend(["## %s" % backend_name, ""])
        if not failed_qids:
            lines.extend(["- BM25 与 hybrid_hier 均无 top-3 节命中失败。", ""])
            continue
        for qid in failed_qids:
            available = [
                rows_by_qid[mode][qid]
                for mode in ("bm25", "hybrid_hier")
                if qid in rows_by_qid[mode]
            ]
            if not available:
                continue
            question = available[0]["question"]
            gold = question["gold"]
            lines.extend(
                [
                    "### %s · %s" % (qid, question["type"]),
                    "",
                    "- 问题：%s" % question["text"],
                    "- 金标：%s（PDF %s–%s；印刷页 %s）" % (
                        " > ".join(gold.get("path", [])),
                        gold.get("page_start"),
                        gold.get("page_end"),
                        gold.get("toc_page_start"),
                    ),
                ]
            )
            for mode in ("bm25", "hybrid_hier"):
                row = rows_by_qid[mode].get(qid)
                if not row:
                    lines.append("- %s：本次未运行" % mode)
                    continue
                hit = bool(row["metrics"]["section_recall"]["recall@3"])
                lines.append(
                    "- %s：%s；近失@3：%s" % (
                        mode,
                        "top-3 节命中" if hit else "top-3 未命中",
                        "是" if row["metrics"]["near_miss@3"] else "否",
                    )
                )
                for result in row["hits"][:3]:
                    lines.append(
                        "  - Top %s：%s · PDF %s · %s" % (
                            result["rank"],
                            result["location"]["breadcrumb"],
                            result["chunk"].get("page_start"),
                            str(result["chunk"].get("text") or "")[:40].replace(
                                "\n",
                                " ",
                            ),
                        )
                    )
                judge = row.get("judge")
                if judge:
                    lines.append(
                        "  - 判官：%s；%s" % (
                            judge.get("answers_question"),
                            judge.get("reason"),
                        )
                    )
            lines.append("")
    return "\n".join(lines) + "\n"


def retrieval_eval_main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the ``eval-retrieval`` command-line interface."""
    parser = argparse.ArgumentParser(
        prog="pdfbookparser eval-retrieval",
        description="合成问答检索评测",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    gen = subparsers.add_parser("gen")
    gen.add_argument("--book-id", required=True)
    gen.add_argument("--chunks-per-book", type=int)
    gen.add_argument("--min-chunk-chars", type=int, default=100)
    gen.add_argument("--seed", type=int, default=DEFAULT_SEED)
    gen.add_argument("--backend", choices=["es", "sqlite"])
    gen.add_argument("--out")
    gen.add_argument("--config")
    gen.add_argument("--llm-model")
    gen.add_argument("--llm-stream", choices=["auto", "true", "false"])
    gen.add_argument("--gen-temperature", type=float, default=0.5)
    gen.add_argument("--max-concurrency", type=int, default=4)
    gen.add_argument("--db", default="output/index/library.db")
    _add_es_args(gen)

    review = subparsers.add_parser("review")
    review.add_argument("--dataset", required=True)
    review.add_argument("--sample", type=int, default=40)
    review.add_argument("--seed", type=int, default=DEFAULT_SEED)
    review.add_argument("--summary", action="store_true")

    run = subparsers.add_parser("run")
    run.add_argument("--dataset", nargs="+", required=True)
    run.add_argument(
        "--modes",
        default=",".join(MODES),
    )
    run.add_argument("--backend", choices=["es", "sqlite", "both"], default="es")
    run.add_argument("--ablation", action="store_true")
    run.add_argument("--judge-failures", action="store_true")
    run.add_argument("--judge-cap", type=int, default=150)
    run.add_argument("--include-unreviewed", action="store_true")
    run.add_argument("--out", required=True)
    run.add_argument("--config")
    run.add_argument("--llm-model")
    run.add_argument("--llm-stream", choices=["auto", "true", "false"])
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument("--bootstrap-iterations", type=int, default=2000)
    run.add_argument("--db", default="output/index/library.db")
    _add_es_args(run)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "review":
            dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
            markdown, summary = review_dataset(
                dataset,
                sample=args.sample,
                seed=args.seed,
            )
            if args.summary:
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            else:
                path = str(Path(args.dataset).with_suffix(".review.md"))
                Path(path).write_text(markdown, encoding="utf-8")
                print(json.dumps({
                    "review": path,
                    "summary": summary,
                }, ensure_ascii=False, indent=2))
            return 0
        config = _config(args)
        gateway = ModelGateway(config)
        if args.command == "gen":
            selection = select_backend(
                args.backend or config.retrieval_backend,
                args.db,
                config=config,
                explicit=args.backend is not None,
                create=False,
            )
            backend = selection.backend
            try:
                out_path = args.out or os.path.join(
                    DEFAULT_OUTPUT,
                    args.book_id + ".qa.json",
                )
                target = args.chunks_per_book or DEFAULT_TARGETS.get(
                    args.book_id,
                    60,
                )
                dataset = generate_dataset(
                    backend=backend,
                    backend_name=selection.kind,
                    gateway=gateway,
                    config=config,
                    book_id=args.book_id,
                    target_chunks=target,
                    seed=args.seed,
                    cache_dir=os.path.join(DEFAULT_OUTPUT, "cache"),
                    out_path=out_path,
                    min_chunk_chars=max(0, args.min_chunk_chars),
                    max_concurrency=args.max_concurrency,
                    gen_temperature=args.gen_temperature,
                )
            finally:
                if hasattr(backend, "close"):
                    backend.close()
            print(json.dumps(dataset["stats"], ensure_ascii=False, indent=2))
            return 0
        datasets = [
            json.loads(Path(path).read_text(encoding="utf-8"))
            for path in args.dataset
        ]
        backend_names = (
            ["es", "sqlite"]
            if args.backend == "both"
            else [args.backend]
        )
        backends = {}
        try:
            for name in backend_names:
                selection = select_backend(
                    name,
                    args.db,
                    config=config,
                    explicit=True,
                    create=False,
                )
                backends[name] = selection.backend
            modes = [
                value.strip()
                for value in args.modes.split(",")
                if value.strip()
            ]
            report = run_evaluation(
                datasets,
                backends=backends,
                gateway=gateway,
                modes=modes,
                include_unreviewed=args.include_unreviewed,
                ablation=args.ablation,
                judge_failures=args.judge_failures,
                judge_cap=max(0, args.judge_cap),
                seed=args.seed,
                bootstrap_iterations=max(1, args.bootstrap_iterations),
                output_dir=args.out,
                cache_dir=os.path.join(DEFAULT_OUTPUT, "cache"),
            )
        finally:
            for backend in backends.values():
                if hasattr(backend, "close"):
                    backend.close()
        print(json.dumps({
            "report": os.path.join(args.out, "report.md"),
            "questions": sum(item["questions"] for item in report["datasets"]),
        }, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print("检索评测失败: %s" % exc, file=sys.stderr)
        return 1


def _add_es_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--es-url")
    parser.add_argument("--es-api-key")
    parser.add_argument("--es-user")
    parser.add_argument("--es-password")
    parser.add_argument("--es-index-prefix")
    parser.add_argument("--es-analyzer", choices=["auto", "ik", "cjk"])
    parser.add_argument("--es-use-proxy", choices=["auto", "true", "false"])
    parser.add_argument("--es-timeout", type=float)


def _config(args: argparse.Namespace) -> Config:
    return Config.load(
        config_path=args.config,
        overrides={
            "llm_model": args.llm_model,
            "llm_stream": args.llm_stream,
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
