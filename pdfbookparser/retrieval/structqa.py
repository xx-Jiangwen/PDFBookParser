"""Deterministic P3d structure-QA construction and scoring."""

from __future__ import annotations

import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..config import Config
from ..similarity import normalize_title
from .backend import RetrievalBackend
PROMPT_VERSION = "p3d-structqa-v1"
TEMPLATE_TARGET = 7
LLM_TARGET = 6
_NON_BODY_RE = re.compile(
    r"目录|索引|版权|封面|封底|前言|序言|致同学|扉页|插图目录",
    re.IGNORECASE,
)
_TITLE_NUMBER_RE = re.compile(
    r"^\s*(?:"
    r"第[一二三四五六七八九十百零〇两\d]+[章节篇卷部分]"
    r"|\d+(?:[.．]\d+)*[.．、]?"
    r"|[一二三四五六七八九十]+[、.．]"
    r")\s*"
)
_HAN_RE = re.compile(r"[\u3400-\u9fff]")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_CN_NUMBER_RE = re.compile(r"[零〇一二三四五六七八九十百两]+")
_PAGE_RE = re.compile(r"(?:PDF\s*)?第?\s*(\d+)\s*页", re.IGNORECASE)
_NEGATIVE_SUBSECTION_RE = re.compile(
    r"(?:没有|无|不含|不包含)(?:任何)?(?:直接)?(?:子节|小节)"
    r"|未列出(?:任何)?(?:子节|小节)"
    r"|(?:子节|小节)(?:数量)?(?:为|是)?\s*(?:0|零)(?:个|节)?"
)
_TRIVIAL_TITLE_RE = re.compile(
    r"^(?:[A-D]\s*组|做一做|章小结|研究方法|实验工具|整理与提升|【例题)",
    re.IGNORECASE,
)
_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

T1_TEMPLATES = (
    "{chapter}包含哪些小节？",
    "请列出{chapter}下面各节的标题。",
    "{chapter}由哪几节组成？",
    "查看目录，{chapter}下分为哪些节？",
)
T2_TEMPLATES = (
    "《{title}》位于哪一章，起始 PDF 页码是多少？",
    "请定位《{title}》：它属于哪一章节，从第几页开始？",
    "在目录中找到《{title}》，报告所属章节和起始页。",
    "《{title}》归在哪一章？该节从 PDF 第几页开始？",
)
T3_TEMPLATES = (
    "{chapter}共有几节？",
    "数一数{chapter}下面直接包含多少个小节。",
    "{chapter}的直接子节数量是多少？",
    "{chapter}下面列出的小节一共有多少个？",
)
T4_TEMPLATES = (
    "“{term}”一词在全书中最早出现在哪一节？",
    "首次提到“{term}”的是哪一个节？",
    "按全书顺序检索，“{term}”第一处落在哪一节？",
    "哪一节最先出现“{term}”这个词？",
)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _node_order(node: Mapping[str, Any]) -> Tuple[int, str]:
    node_id = str(node.get("node_id") or "")
    try:
        return int(node_id.rsplit(":", 1)[-1]), node_id
    except ValueError:
        return int(node.get("ord") or 0), node_id


def _rng(seed: int, *parts: str) -> random.Random:
    value = ":".join([str(seed)] + list(parts))
    return random.Random(int(_sha256(value)[:16], 16))


def _is_body_node(node: Mapping[str, Any]) -> bool:
    title = str(node.get("title") or "").strip()
    if (
        not title
        or _NON_BODY_RE.search(title)
        or _TRIVIAL_TITLE_RE.search(title)
        or title.startswith(("●", "•", "·"))
    ):
        return False
    return (
        int(node.get("chunk_count") or 0) > 0
        or int(node.get("char_count") or 0) > 0
    )


def _section_chunks(
    backend: RetrievalBackend,
    node_id: str,
) -> List[Dict[str, Any]]:
    return list(backend.get_section_chunks(node_id))


def _section_text(
    backend: RetrievalBackend,
    node_id: str,
    *,
    limit: Optional[int] = None,
) -> str:
    text = "\n".join(
        str(chunk.get("text") or "")
        for chunk in _section_chunks(backend, node_id)
    )
    return text if limit is None else text[:limit]


def _chapter_node(
    node: Mapping[str, Any],
    nodes: Mapping[str, Mapping[str, Any]],
) -> Optional[Mapping[str, Any]]:
    current: Optional[Mapping[str, Any]] = node
    chapter: Optional[Mapping[str, Any]] = None
    seen = set()
    while current and current.get("node_id") not in seen:
        seen.add(current.get("node_id"))
        if int(current.get("level") or 0) == 1:
            chapter = current
        parent = current.get("parent_id")
        current = nodes.get(parent) if parent else None
    return chapter


def _question_base(
    qtype: str,
    text: str,
    gold: Mapping[str, Any],
    *,
    generator: str,
    source: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "type": qtype,
        "text": text,
        "gold": dict(gold),
        "generator": generator,
        "status": "auto",
        **({"source_question": dict(source)} if source else {}),
    }


def _candidate_title_terms(
    nodes: Sequence[Mapping[str, Any]],
) -> List[Tuple[str, int]]:
    counts: Dict[str, int] = {}
    for node in nodes:
        title = _TITLE_NUMBER_RE.sub("", str(node.get("title") or ""))
        title = re.sub(
            r"\s*第[一二三四五六七八九十百零〇两\d]+$",
            "",
            title,
        )
        segments = re.split(
            r"[^\u3400-\u9fffA-Za-z0-9]+|"
            r"(?:的|与|和|及|之|其)",
            title,
        )
        for segment in segments:
            term = re.sub(r"[A-Za-z0-9]+", "", segment).strip()
            candidates = [term] if 2 <= len(term) <= 6 else []
            if len(term) > 6:
                candidates.extend(
                    [
                        term[:4],
                        term[-4:],
                        term[:2],
                        term[-2:],
                    ]
                )
            for candidate in candidates:
                if (
                    len(candidate) < 2
                    or len(candidate) > 6
                    or not _HAN_RE.search(candidate)
                    or candidate
                    in {
                        "这一节",
                        "它们的",
                        "以及",
                        "如果",
                        "研究",
                        "问题",
                        "方法",
                        "内容",
                        "小结",
                        "应用",
                        "运动",
                    }
                    or all(
                        char in _CN_DIGITS or char == "十"
                        for char in candidate
                    )
                ):
                    continue
                counts[candidate] = counts.get(candidate, 0) + 1
    return sorted(
        (
            (term, count)
            for term, count in counts.items()
            if count >= 2
        ),
        key=lambda item: (-len(item[0]), -item[1], item[0]),
    )


def build_template_questions(
    backend: RetrievalBackend,
    book_id: str,
    *,
    seed: int,
    per_type: int = TEMPLATE_TARGET,
    total_target: int = 26,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Build T1-T4 directly from the indexed TOC and chunk sequence."""
    nodes = sorted(
        backend.get_all_nodes([book_id]).values(),
        key=_node_order,
    )
    node_map = {node["node_id"]: node for node in nodes}
    children: Dict[str, List[Dict[str, Any]]] = {}
    for node in nodes:
        parent_id = node.get("parent_id")
        if parent_id:
            children.setdefault(str(parent_id), []).append(node)
    body = [node for node in nodes if _is_body_node(node)]
    parents = [
        node
        for node in body
        if len(
            [
                child
                for child in children.get(node["node_id"], [])
                if _is_body_node(child)
            ]
        )
        >= 2
    ]
    questions: List[Dict[str, Any]] = []
    dropped = {
        "too_few_children": 0,
        "no_qualified_term": 0,
        "ambiguous_first_occurrence": 0,
    }

    def choose(items: Sequence[Mapping[str, Any]], qtype: str) -> List[Mapping[str, Any]]:
        shuffled = list(items)
        _rng(seed, book_id, qtype).shuffle(shuffled)
        return shuffled[: max(0, per_type)]

    for node in choose(parents, "T1"):
        child_nodes = [
            child
            for child in children.get(node["node_id"], [])
            if _is_body_node(child)
        ]
        titles = [str(child["title"]) for child in child_nodes]
        if not titles:
            dropped["too_few_children"] += 1
            continue
        template = T1_TEMPLATES[
            _rng(seed, book_id, "T1p", node["node_id"]).randrange(
                len(T1_TEMPLATES)
            )
        ]
        questions.append(
            _question_base(
                "T1",
                template.format(chapter=node["title"]),
                {
                    "node_id": node["node_id"],
                    "title": node["title"],
                    "page_start": node.get("page_start"),
                    "titles": titles,
                    "known_titles": [
                        str(child["title"])
                        for child in children.get(node["node_id"], [])
                    ],
                },
                generator="template",
            )
        )

    locatable = [
        node
        for node in body
        if node.get("parent_id") and node.get("page_start") is not None
    ]
    for node in choose(locatable, "T2"):
        chapter = _chapter_node(node, node_map)
        if chapter is None:
            continue
        parent = node_map.get(str(node.get("parent_id") or ""))
        template = T2_TEMPLATES[
            _rng(seed, book_id, "T2p", node["node_id"]).randrange(
                len(T2_TEMPLATES)
            )
        ]
        questions.append(
            _question_base(
                "T2",
                template.format(title=node["title"]),
                {
                    "node_id": node["node_id"],
                    "title": node["title"],
                    "chapter_id": chapter["node_id"],
                    "chapter": chapter["title"],
                    "parent_id": parent.get("node_id") if parent else None,
                    "parent_title": parent.get("title") if parent else None,
                    "page_start": node["page_start"],
                },
                generator="template",
            )
        )

    for node in choose(parents, "T3"):
        child_nodes = [
            child
            for child in children.get(node["node_id"], [])
            if _is_body_node(child)
        ]
        template = T3_TEMPLATES[
            _rng(seed, book_id, "T3p", node["node_id"]).randrange(
                len(T3_TEMPLATES)
            )
        ]
        questions.append(
            _question_base(
                "T3",
                template.format(chapter=node["title"]),
                {
                    "node_id": node["node_id"],
                    "title": node["title"],
                    "page_start": node.get("page_start"),
                    "count": len(child_nodes),
                },
                generator="template",
            )
        )

    section_cache = {
        node["node_id"]: _section_chunks(backend, node["node_id"])
        for node in body
    }
    roots_with_children = {
        str(node["node_id"])
        for node in nodes
        if children.get(str(node["node_id"]))
    }
    occurrence_nodes = [
        node
        for node in body
        if not (
            int(node.get("level") or 0) == 1
            and str(node["node_id"]) in roots_with_children
        )
    ]
    term_rows = []
    for term, title_count in _candidate_title_terms(body):
        matches = []
        for node in occurrence_nodes:
            chunks = section_cache[node["node_id"]]
            hit = next(
                (
                    chunk
                    for chunk in chunks
                    if term in str(chunk.get("text") or "")
                ),
                None,
            )
            if hit is None:
                continue
            page = hit.get("page_start")
            if page is None:
                continue
            matches.append((node, hit, int(page)))
        if not matches:
            continue
        first_page = min(item[2] for item in matches)
        earliest = [item for item in matches if item[2] == first_page]
        if len(earliest) != 1:
            dropped["ambiguous_first_occurrence"] += 1
            continue
        term_rows.append(
            {
                "term": term,
                "title_count": title_count,
                "node": earliest[0][0],
                "chunk": earliest[0][1],
                "page_start": first_page,
            }
        )
    if not term_rows:
        dropped["no_qualified_term"] += 1
    _rng(seed, book_id, "T4terms").shuffle(term_rows)
    seen_terms = set()
    chosen_t4_rows = []
    for row in term_rows:
        term = row["term"]
        if any(term in previous or previous in term for previous in seen_terms):
            continue
        seen_terms.add(term)
        node = row["node"]
        chunk = row["chunk"]
        template = T4_TEMPLATES[
            _rng(seed, book_id, "T4p", term).randrange(
                len(T4_TEMPLATES)
            )
        ]
        questions.append(
            _question_base(
                "T4",
                template.format(term=term),
                {
                    "node_id": node["node_id"],
                    "title": node["title"],
                    "chapter": (
                        _chapter_node(node, node_map) or node
                    ).get("title"),
                    "page_start": row["page_start"],
                    "chunk_id": chunk["chunk_id"],
                    "term": term,
                },
                generator="template",
            )
        )
        chosen_t4_rows.append(
            {
                "row": row,
                "template_index": (
                    T4_TEMPLATES.index(template)
                    if template in T4_TEMPLATES
                    else 0
                ),
            }
        )
        if len(
            [
                item
                for item in questions
                if item["type"] == "T4"
            ]
        ) >= per_type:
            break
    if (
        selected_t4_count := sum(
            question["type"] == "T4" for question in questions
        )
    ) < per_type:
        existing_t4_text = {
            question["text"]
            for question in questions
            if question["type"] == "T4"
        }
        added = 0
        for chosen in chosen_t4_rows:
            row = chosen["row"]
            for offset in range(1, len(T4_TEMPLATES)):
                template = T4_TEMPLATES[
                    (chosen["template_index"] + offset)
                    % len(T4_TEMPLATES)
                ]
                text = template.format(term=row["term"])
                if text in existing_t4_text:
                    continue
                node = row["node"]
                chunk = row["chunk"]
                question = _question_base(
                    "T4",
                    text,
                    {
                        "node_id": node["node_id"],
                        "title": node["title"],
                        "chapter": (
                            _chapter_node(node, node_map) or node
                        ).get("title"),
                        "page_start": row["page_start"],
                        "chunk_id": chunk["chunk_id"],
                        "term": row["term"],
                    },
                    generator="template",
                )
                question["variant_of_term"] = row["term"]
                questions.append(question)
                existing_t4_text.add(text)
                added += 1
                if selected_t4_count + added >= per_type:
                    break
            if selected_t4_count + added >= per_type:
                break
    existing_text = {question["text"] for question in questions}
    fill_nodes = list(locatable)
    _rng(seed, book_id, "fill-locators").shuffle(fill_nodes)
    for node in fill_nodes:
        if len(questions) >= total_target:
            break
        chapter = _chapter_node(node, node_map)
        if chapter is None:
            continue
        parent = node_map.get(str(node.get("parent_id") or ""))
        for offset in range(len(T2_TEMPLATES)):
            template = T2_TEMPLATES[
                (
                    _rng(seed, book_id, "T2p", node["node_id"]).randrange(
                        len(T2_TEMPLATES)
                    )
                    + offset
                )
                % len(T2_TEMPLATES)
            ]
            text = template.format(title=node["title"])
            if text in existing_text:
                continue
            questions.append(
                _question_base(
                    "T2",
                    text,
                    {
                        "node_id": node["node_id"],
                        "title": node["title"],
                        "chapter_id": chapter["node_id"],
                        "chapter": chapter["title"],
                        "parent_id": (
                            parent.get("node_id") if parent else None
                        ),
                        "parent_title": (
                            parent.get("title") if parent else None
                        ),
                        "page_start": node["page_start"],
                    },
                    generator="template",
                )
            )
            existing_text.add(text)
            break
    return questions, dropped


def _query_intent_valid(qtype: str, question: str) -> bool:
    text = str(question or "").strip()
    if len(text) < 8 or len(text) > 180:
        return False
    if qtype == "T5":
        return bool(
            re.search(
                r"章[^。！？\n]{0,30}(?:中|里|内)",
                text,
            )
            or re.search(
                r"在《[^》]+》[^。！？\n]{0,20}(?:中|里|内)",
                text,
            )
        )
    if qtype == "T6":
        return bool(
            re.search(
                r"比较|异同|对比|共同点|不同点|相同|不同|区别",
                text,
            )
        )
    return False


def _t5_messages(
    chapter: Mapping[str, Any],
    source: Mapping[str, Any],
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "你是结构问答题改写器。把给定原问题改写成明确带章级范围前缀的自足问题，"
                "必须保留原问题的信息需求，不得增加该章证据无法回答的内容，"
                "不得出现“本节、上文、如图”。输出 JSON："
                "{\"question\":\"在……章中，……？\"}"
            ),
        },
        {
            "role": "user",
            "content": (
                "章：%s\n范围：PDF %s-%s\n原问题：%s\n"
                "原金标节：%s\n证据：%s"
                % (
                    chapter.get("title"),
                    chapter.get("page_start"),
                    chapter.get("page_end"),
                    source.get("text"),
                    (source.get("gold") or {}).get("path"),
                    str(source.get("gold_text") or "")[:3000],
                )
            ),
        },
    ]


def _t6_messages(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    left_text: str,
    right_text: str,
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "你是结构综合题编写者。基于两节正文提出一个必须同时阅读两节才能回答的"
                "比较问题，问法与角度要有变化，不得只问其中一节，不得泄露答案。"
                "输出 JSON：{\"question\":\"……？\"}"
            ),
        },
        {
            "role": "user",
            "content": (
                "A节：%s（PDF %s-%s）\n%s\n\n"
                "B节：%s（PDF %s-%s）\n%s"
                % (
                    left.get("title"),
                    left.get("page_start"),
                    left.get("page_end"),
                    left_text[:2400],
                    right.get("title"),
                    right.get("page_start"),
                    right.get("page_end"),
                    right_text[:2400],
                )
            ),
        },
    ]


def _validation_messages(
    qtype: str,
    question: str,
    references: Sequence[Mapping[str, Any]],
) -> List[Dict[str, str]]:
    reference_text = "\n\n".join(
        "节点：%s\n正文：%s"
        % (
            ref.get("node_id"),
            str(ref.get("text") or "")[:3500],
        )
        for ref in references
    )
    return [
        {
            "role": "system",
            "content": (
                "你是严格的数据集审核员。判断问题是否仅依据参考正文可回答、"
                "脱离上下文是否清楚、是否足够具体（1-3），并检查题型的意图。"
                "T5 必须是限定在一章内的问题；T6 必须要求比较两节。"
                "只输出 JSON：{\"answerable\":true,\"self_contained\":true,"
                "\"specific\":2,\"intent_valid\":true,\"reason\":\"简短理由\"}"
            ),
        },
        {
            "role": "user",
            "content": "题型：%s\n问题：%s\n\n参考正文：\n%s"
            % (qtype, question, reference_text),
        },
    ]


def _parse_generated_question(parsed: Any) -> str:
    if isinstance(parsed, dict):
        value = parsed.get("question") or parsed.get("text")
        if isinstance(value, str):
            return value.strip()
    if isinstance(parsed, list) and parsed:
        return _parse_generated_question(parsed[0])
    return ""


def generate_llm_questions(
    backend: RetrievalBackend,
    book_id: str,
    *,
    p3b_questions: Sequence[Mapping[str, Any]],
    gateway: Any,
    config: Config,
    cache: Any,
    generation_model: Optional[str] = None,
    seed: int,
    target: int = LLM_TARGET,
    max_concurrency: int = 4,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Generate and independently validate T5 and T6 with one shared model."""
    nodes = {
        node["node_id"]: node
        for node in backend.get_all_nodes([book_id]).values()
    }
    body = sorted(
        [node for node in nodes.values() if _is_body_node(node)],
        key=_node_order,
    )
    dropped = {
        "generation_failed": 0,
        "invalid_intent": 0,
        "not_answerable": 0,
        "not_self_contained": 0,
        "too_generic": 0,
        "missing_llm_candidates": 0,
    }
    selected_generation_model = generation_model or config.llm_model

    t5_candidates = []
    for question in sorted(
        p3b_questions,
        key=lambda item: _sha256(str(item.get("qid") or "")),
    ):
        gold = question.get("gold") or {}
        node = nodes.get(str(gold.get("node_id") or ""))
        if node is None:
            continue
        chapter = _chapter_node(node, nodes)
        if chapter is None:
            continue
        t5_candidates.append((chapter, question))
    t5_candidates = t5_candidates[: max(target + 3, 9)]

    sibling_pairs = []
    by_parent: Dict[str, List[Mapping[str, Any]]] = {}
    for node in body:
        if node.get("parent_id"):
            by_parent.setdefault(str(node["parent_id"]), []).append(node)
    for siblings in by_parent.values():
        siblings = sorted(siblings, key=_node_order)
        for index in range(len(siblings) - 1):
            sibling_pairs.append((siblings[index], siblings[index + 1]))
    chapters = sorted(
        [node for node in body if int(node.get("level") or 0) == 1],
        key=_node_order,
    )
    for index in range(len(chapters) - 1):
        sibling_pairs.append((chapters[index], chapters[index + 1]))
    _rng(seed, book_id, "T6pairs").shuffle(sibling_pairs)
    sibling_pairs = sibling_pairs[: max(target + 1, 6)]

    def run_one(kind: str, payload: Any) -> Optional[Dict[str, Any]]:
        if kind == "T5":
            chapter, source = payload
            generator = "llm_rewrite"
            messages = _t5_messages(chapter, source)
            references = [
                {
                    "node_id": (source.get("gold") or {}).get("node_id"),
                    "text": source.get("gold_text") or "",
                }
            ]
            gold = dict(source.get("gold") or {})
            gold["chapter_id"] = chapter["node_id"]
            gold["chapter"] = chapter["title"]
            gold["page_start"] = gold.get("page_start") or chapter.get("page_start")
            source_question = {
                "qid": source.get("qid"),
                "text": source.get("text"),
                "node_id": (source.get("gold") or {}).get("node_id"),
            }
        else:
            left, right = payload
            generator = "llm_compare"
            left_text = _section_text(backend, left["node_id"])
            right_text = _section_text(backend, right["node_id"])
            messages = _t6_messages(
                left,
                right,
                left_text,
                right_text,
            )
            references = [
                {"node_id": left["node_id"], "text": left_text},
                {"node_id": right["node_id"], "text": right_text},
            ]
            gold = {
                "node_ids": [left["node_id"], right["node_id"]],
                "titles": [left["title"], right["title"]],
                "page_starts": [
                    left.get("page_start"),
                    right.get("page_start"),
                ],
                "node_id": left["node_id"],
                "page_start": left.get("page_start"),
                "page_end": left.get("page_end"),
            }
            source_question = None
        generated, _record = cache.get_or_create(
            model=selected_generation_model,
            messages=messages,
            purpose="P3d %s 结构问题生成" % kind,
        )
        question_text = _parse_generated_question(generated)
        if not question_text:
            return {"drop": "generation_failed"}
        if not _query_intent_valid(kind, question_text):
            return {"drop": "invalid_intent"}
        validation, _record = cache.get_or_create(
            model=selected_generation_model,
            messages=_validation_messages(
                kind,
                question_text,
                references,
            ),
            purpose="P3d %s 结构问题校验" % kind,
        )
        if not isinstance(validation, dict):
            return {"drop": "generation_failed"}
        if not validation.get("answerable", False):
            return {"drop": "not_answerable"}
        if not validation.get("self_contained", False):
            return {"drop": "not_self_contained"}
        try:
            specificity = int(validation.get("specific") or 0)
        except (TypeError, ValueError):
            specificity = 0
        if specificity < 2:
            return {"drop": "too_generic"}
        if not validation.get("intent_valid", False):
            return {"drop": "invalid_intent"}
        question = _question_base(
            kind,
            question_text,
            gold,
            generator=generator,
            source=source_question,
        )
        if kind == "T5":
            question["gold_text"] = str(
                (payload[1] if kind == "T5" else {}).get("gold_text") or ""
            )
        else:
            question["gold_texts"] = [
                reference["text"] for reference in references
            ]
            question["gold_text"] = "\n\n".join(
                reference["text"] for reference in references
            )
        return {
            "question": question
        }

    tasks = [("T5", payload) for payload in t5_candidates]
    tasks.extend(("T6", payload) for payload in sibling_pairs)
    with ThreadPoolExecutor(max_workers=max(1, max_concurrency)) as executor:
        results = list(
            executor.map(
                lambda task: (task[0], run_one(task[0], task[1])),
                tasks,
            )
        )
    kept = {"T5": [], "T6": []}
    for kind, result in results:
        if len(kept[kind]) >= target:
            continue
        if not result:
            dropped["generation_failed"] += 1
        elif result.get("drop"):
            dropped[str(result["drop"])] += 1
        else:
            kept[kind].append(result["question"])
    for kind in ("T5", "T6"):
        if not kept[kind]:
            dropped["missing_llm_candidates"] += 1
    return kept["T5"] + kept["T6"], dropped


def stable_qid_split(qid: str) -> str:
    """Assign the final qid to a reproducible dev/test side."""
    return (
        "dev"
        if hashlib.sha256(qid.encode("utf-8")).digest()[0] % 2 == 0
        else "test"
    )


def assign_qids_and_splits(
    questions: Sequence[Mapping[str, Any]],
    book_id: str,
) -> List[Dict[str, Any]]:
    """Sort deterministically, then assign qid and the stable qid split."""
    ordered = sorted(
        (dict(question) for question in questions),
        key=lambda item: (
            int(str(item.get("type") or "T9")[1:2] or 9),
            _sha256(
                "%s|%s|%s"
                % (
                    item.get("type"),
                    item.get("text"),
                    json.dumps(item.get("gold"), ensure_ascii=False, sort_keys=True),
                )
            ),
        ),
    )
    result = []
    for index, question in enumerate(ordered, 1):
        question["qid"] = "%s:q%04d" % (book_id, index)
        question["split"] = stable_qid_split(question["qid"])
        result.append(question)
    return result


def _known_heading_mentions(
    answer: str,
    titles: Sequence[str],
) -> set:
    normalized = normalize_title(answer)
    mentions = set()
    for title in titles:
        body = _TITLE_NUMBER_RE.sub("", str(title or "")).strip()
        variants = {
            normalize_title(str(title or "")),
            normalize_title(body),
        }
        if any(
            len(variant) >= 2 and variant in normalized
            for variant in variants
            if variant
        ):
            mentions.add(normalize_title(body))
    return mentions


def _cn_to_int(text: str) -> Optional[int]:
    if not text:
        return None
    if "百" in text:
        left, _, right = text.partition("百")
        hundreds = _cn_to_int(left or "一") or 0
        remainder = _cn_to_int(right) if right else 0
        return hundreds * 100 + int(remainder or 0)
    if "十" in text:
        left, _, right = text.partition("十")
        tens = _cn_to_int(left or "一") or 0
        ones = _cn_to_int(right) if right else 0
        return tens * 10 + int(ones or 0)
    value = 0
    for char in text:
        if char not in _CN_DIGITS:
            return None
        value = value * 10 + _CN_DIGITS[char]
    return value


def extract_numbers(text: str) -> List[float]:
    """Extract Arabic and common Chinese number forms from an answer."""
    values = [float(value) for value in _NUMBER_RE.findall(text or "")]
    for token in _CN_NUMBER_RE.findall(text or ""):
        value = _cn_to_int(token)
        if value is not None:
            values.append(float(value))
    return values


def _citation_spans(
    citations: Sequence[Mapping[str, Any]],
) -> List[Tuple[str, int, int]]:
    result = []
    for citation in citations:
        try:
            start = int(citation.get("page_start"))
            end = int(citation.get("page_end"))
        except (TypeError, ValueError):
            continue
        result.append((str(citation.get("node_id") or ""), start, max(start, end)))
    return result


def _node_evidence_hit(
    citations: Sequence[Mapping[str, Any]],
    node_id: str,
    page_start: Optional[int],
) -> bool:
    for cited_node, start, end in _citation_spans(citations):
        if cited_node == node_id:
            return True
        if page_start is not None and start - 1 <= int(page_start) <= end + 1:
            return True
    return False


def score_structqa_answer(
    question: Mapping[str, Any],
    *,
    answer: str,
    citations: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compute deterministic type-specific scoring and evidence recall."""
    qtype = str(question.get("type") or "")
    gold = question.get("gold") or {}
    result: Dict[str, Any] = {
        "automatic_score": 0.0,
        "evidence_recall": 0.0,
    }
    if qtype == "T1":
        if _NEGATIVE_SUBSECTION_RE.search(answer or ""):
            result.update(
                {
                    "t1_f1": 0.0,
                    "t1_precision": 0.0,
                    "t1_recall": 0.0,
                    "negative_subsection_claim": True,
                    "automatic_score": 0.0,
                    "evidence_recall": 0.0,
                }
            )
            return result
        titles = [str(value) for value in gold.get("titles") or []]
        gold_set = {
            normalize_title(_TITLE_NUMBER_RE.sub("", value))
            for value in titles
        }
        found_gold = _known_heading_mentions(answer, titles)
        known = [
            str(value)
            for value in gold.get("known_titles") or titles
        ]
        found_all = _known_heading_mentions(answer, known)
        precision = (
            len(found_all & gold_set) / float(len(found_all))
            if found_all
            else 0.0
        )
        recall = (
            len(found_gold & gold_set) / float(len(gold_set))
            if gold_set
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        result.update(
            {
                "t1_f1": round(f1, 4),
                "t1_precision": round(precision, 4),
                "t1_recall": round(recall, 4),
                "automatic_score": round(f1, 4),
                "evidence_recall": round(
                    _node_evidence_hit(
                        citations,
                        str(gold.get("node_id") or ""),
                        gold.get("page_start"),
                    ),
                    4,
                ),
            }
        )
        return result
    if qtype == "T2":
        chapter_correct = bool(
            _known_heading_mentions(
                answer,
                [str(gold.get("chapter") or "")],
            )
        )
        target = int(gold.get("page_start"))
        pages = {
            int(value)
            for value in extract_numbers(answer)
            if float(value).is_integer()
        }
        exact = target in pages
        within_one = any(abs(value - target) <= 1 for value in pages)
        result.update(
            {
                "chapter_correct": chapter_correct,
                "page_exact": exact,
                "page_within_1": within_one,
                "automatic_score": round(
                    0.5 * float(chapter_correct) + 0.5 * float(exact),
                    4,
                ),
                "evidence_recall": round(
                    _node_evidence_hit(
                        citations,
                        str(gold.get("node_id") or ""),
                        gold.get("page_start"),
                    ),
                    4,
                ),
            }
        )
        return result
    if qtype == "T3":
        if _NEGATIVE_SUBSECTION_RE.search(answer or ""):
            result.update(
                {
                    "count_exact": False,
                    "negative_subsection_claim": True,
                    "automatic_score": 0.0,
                    "evidence_recall": 0.0,
                }
            )
            return result
        expected = float(gold.get("count") or 0)
        exact = any(value == expected for value in extract_numbers(answer))
        result.update(
            {
                "count_exact": exact,
                "automatic_score": float(exact),
                "evidence_recall": round(
                    _node_evidence_hit(
                        citations,
                        str(gold.get("node_id") or ""),
                        gold.get("page_start"),
                    ),
                    4,
                ),
            }
        )
        return result
    if qtype == "T4":
        node_correct = bool(
            _known_heading_mentions(
                answer,
                [str(gold.get("title") or "")],
            )
            or _node_evidence_hit(
                citations,
                str(gold.get("node_id") or ""),
                gold.get("page_start"),
            )
        )
        target = int(gold.get("page_start"))
        page_correct = target in {
            int(value)
            for value in extract_numbers(answer)
            if float(value).is_integer()
        } or any(start <= target <= end for _, start, end in _citation_spans(citations))
        result.update(
            {
                "node_correct": node_correct,
                "page_correct": page_correct,
                "automatic_score": float(node_correct or page_correct),
                "evidence_recall": float(node_correct or page_correct),
            }
        )
        return result
    if qtype == "T5":
        evidence = float(
            _node_evidence_hit(
                citations,
                str(gold.get("node_id") or ""),
                gold.get("page_start"),
            )
        )
        result.update(
            {
                "evidence_recall": evidence,
                "automatic_score": evidence,
            }
        )
        return result
    if qtype == "T6":
        node_ids = [str(value) for value in gold.get("node_ids") or []]
        pages = [int(value) for value in gold.get("page_starts") or []]
        hits = sum(
            _node_evidence_hit(
                citations,
                node_id,
                pages[index] if index < len(pages) else None,
            )
            for index, node_id in enumerate(node_ids)
        )
        recall = hits / float(len(node_ids)) if node_ids else 0.0
        result.update(
            {
                "evidence_recall": round(recall, 4),
                "automatic_score": round(recall, 4),
            }
        )
        return result
    return result


def structqa_index_fingerprint(
    backend: RetrievalBackend,
    book_id: str,
) -> str:
    identities = []
    for node in backend.get_all_nodes([book_id]).values():
        for chunk in backend.get_section_chunks(node["node_id"]):
            identities.append(
                (
                    str(chunk["node_id"]),
                    str(chunk["chunk_id"]),
                    _sha256(str(chunk.get("text") or "")),
                )
            )
    return _sha256(
        json.dumps(
            sorted(identities),
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )


def generate_structqa_dataset(
    backend: RetrievalBackend,
    *,
    book_id: str,
    p3b_questions: Sequence[Mapping[str, Any]],
    gateway: Any,
    config: Config,
    cache: Any,
    seed: int,
    out_path: str,
    max_concurrency: int = 4,
    deterministic_only: bool = False,
    generation_model: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Generate one book's T1-T6 dataset and its review worksheet."""
    template_questions, template_dropped = build_template_questions(
        backend,
        book_id,
        seed=seed,
    )
    llm_questions: List[Dict[str, Any]] = []
    llm_dropped = {
        "generation_failed": 0,
        "invalid_intent": 0,
        "not_answerable": 0,
        "not_self_contained": 0,
        "too_generic": 0,
        "missing_llm_candidates": 0,
    }
    if not deterministic_only:
        llm_questions, llm_dropped = generate_llm_questions(
            backend,
            book_id,
            p3b_questions=p3b_questions,
            gateway=gateway,
            config=config,
            cache=cache,
            generation_model=generation_model,
            seed=seed,
            max_concurrency=max_concurrency,
        )
    questions = assign_qids_and_splits(
        template_questions + llm_questions,
        book_id,
    )
    type_counts = {
        qtype: sum(
            question.get("type") == qtype for question in questions
        )
        for qtype in ("T1", "T2", "T3", "T4", "T5", "T6")
    }
    split_counts = {
        split: sum(question.get("split") == split for question in questions)
        for split in ("dev", "test")
    }
    dataset = {
        "book_id": book_id,
        "generator": "p3d-structqa",
        "generator_version": PROMPT_VERSION,
        "index_fingerprint": structqa_index_fingerprint(backend, book_id),
        "seed": seed,
        "model": generation_model or config.llm_model,
        "generation_model": generation_model or config.llm_model,
        "validation_model": generation_model or config.llm_model,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stats": {
            "questions": len(questions),
            "type_counts": type_counts,
            "split_counts": split_counts,
            "template_dropped": template_dropped,
            "llm_dropped": llm_dropped,
            "deterministic_only": deterministic_only,
            "incomplete": bool(
                type_counts["T5"] < 6 or type_counts["T6"] < 6
            ),
            "incomplete_reason": (
                "T5/T6 实时生成尚未执行"
                if deterministic_only
                else (
                    None
                    if type_counts["T5"] >= 6 and type_counts["T6"] >= 6
                    else "T5/T6 有效题少于 6"
                )
            ),
        },
        "questions": questions,
    }
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    review_text = render_structqa_review(dataset)
    path.with_suffix(".review.md").write_text(
        review_text,
        encoding="utf-8",
    )
    return dataset, dataset["stats"]


def render_structqa_review(
    dataset: Mapping[str, Any],
    *,
    sample: Optional[int] = None,
) -> str:
    """Render all (or a deterministic stratified sample of) generated items."""
    questions = list(dataset.get("questions") or [])
    if sample is not None:
        selected = []
        per_type = max(1, int(sample) // 6)
        for qtype in ("T1", "T2", "T3", "T4", "T5", "T6"):
            grouped = [
                question
                for question in questions
                if question.get("type") == qtype
            ]
            _rng(
                int(dataset.get("seed") or 0),
                str(dataset.get("book_id") or ""),
                "review",
                qtype,
            ).shuffle(grouped)
            selected.extend(grouped[:per_type])
        questions = selected[:sample]
    lines = [
        "# P3d 结构问答审核：%s" % dataset.get("book_id"),
        "",
        "- 问题数：%d" % len(dataset.get("questions") or []),
        "- 开发 / 测试：%d / %d"
        % (
            int((dataset.get("stats") or {}).get("split_counts", {}).get("dev", 0)),
            int((dataset.get("stats") or {}).get("split_counts", {}).get("test", 0)),
        ),
        "- 索引指纹：%s" % dataset.get("index_fingerprint"),
        "- 生成模型：%s" % dataset.get("generation_model"),
        "- 校验模型：%s" % dataset.get("validation_model"),
        "",
    ]
    for question in questions:
        gold = question.get("gold") or {}
        lines.extend(
            [
                "## %s · %s · %s"
                % (
                    question.get("qid"),
                    question.get("type"),
                    question.get("split"),
                ),
                "",
                "- 问题：%s" % question.get("text"),
                "- 金标：`%s`"
                % json.dumps(gold, ensure_ascii=False),
                "- 生成器：%s" % question.get("generator"),
                "- 状态：%s" % question.get("status"),
                "",
            ]
        )
    lines.extend(
        [
            "## 审核方法",
            "",
            "T1-T4 应逐项对照目录树、页码范围或首现顺序；T5 核对章范围与原金标节；",
            "T6 核对问题是否必须同时使用两个参考节。审核后将 `status` 改为",
            "`accepted` 或 `rejected`。",
            "",
        ]
    )
    return "\n".join(lines)
