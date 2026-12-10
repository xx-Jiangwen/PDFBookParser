"""Deterministic structure-question routing and adaptive escalation."""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from .backend import RetrievalBackend
from .router import compact_toc


STRUCTURE_RULES = (
    {
        "id": "chapter",
        "pattern": re.compile(r"第[一二三四五六七八九十百零〇两\d]+章|章(?:节|末|首)|哪一章|本章"),
        "reason": "询问章级结构",
    },
    {
        "id": "section",
        "pattern": re.compile(r"第[一二三四五六七八九十百零〇两\d]+节|哪几节|几节|这一节|该节"),
        "reason": "询问节级结构",
    },
    {
        "id": "page",
        "pattern": re.compile(r"(?:哪|第)几?页|页码|起始页|从第.+页"),
        "reason": "询问PDF页码",
    },
    {
        "id": "enumeration",
        "pattern": re.compile(r"哪几(?:个|节|章)|有哪些(?:节|章)|包括哪些|由哪些"),
        "reason": "要求跨多个目录节点列举",
    },
    {
        "id": "first_occurrence",
        "pattern": re.compile(r"最早|首次|最先|第一次出现"),
        "reason": "要求按全书阅读顺序定位首次出现",
    },
    {
        "id": "comparison",
        "pattern": re.compile(r"比较|异同|对比|分别.+和|共同点|不同点"),
        "reason": "要求跨节比较或综合",
    },
    {
        "id": "scoped",
        "pattern": re.compile(r"在《?.+?》?(?:这一)?章中|在.+章中"),
        "reason": "问题包含章级范围限定",
    },
)


def classify_structure_question(question: str) -> Dict[str, Any]:
    """Apply the fixed, ordered structure/multi-hop rule table."""
    text = str(question or "").strip()
    for rule in STRUCTURE_RULES:
        match = rule["pattern"].search(text)
        if match:
            return {
                "is_structure": True,
                "rule_id": rule["id"],
                "matched": match.group(0),
                "reason": rule["reason"],
            }
    return {
        "is_structure": False,
        "rule_id": None,
        "matched": "",
        "reason": "",
    }


def toc_prompt_context(
    backend: RetrievalBackend,
    book_id: str,
    *,
    max_chars: int,
) -> Dict[str, Any]:
    """Render S1-toc context, falling back to the first two TOC levels."""
    full = compact_toc(backend, book_id)
    if len(full) <= max_chars:
        return {
            "text": full,
            "truncated": False,
            "max_level": None,
            "chars": len(full),
            "warning": None,
        }
    first_two = compact_toc(backend, book_id, max_level=2)
    if len(first_two) <= max_chars:
        return {
            "text": first_two,
            "truncated": True,
            "max_level": 2,
            "chars": len(first_two),
            "warning": "目录超出预算，S1-toc 仅附前两级",
        }
    kept = []
    used = 0
    for line in first_two.splitlines():
        extra = len(line) + (1 if kept else 0)
        if used + extra > max_chars:
            break
        kept.append(line)
        used += extra
    return {
        "text": "\n".join(kept),
        "truncated": True,
        "max_level": 2,
        "chars": used,
        "warning": "目录前两级仍超出预算，已按整行截断",
    }


def escalation_reasons(
    rag_result: Mapping[str, Any],
    *,
    score_threshold: float,
) -> Sequence[str]:
    """Return deterministic reasons to upgrade an S1 answer to the Agent."""
    reasons = []
    if not bool(rag_result.get("answerable")):
        reasons.append("unanswerable")
    citations = [
        citation
        for citation in rag_result.get("citations") or []
        if isinstance(citation, Mapping)
    ]
    if not citations or all(
        citation.get("status") == "unverified"
        for citation in citations
    ):
        reasons.append("citations_unverified")
    hits = rag_result.get("hits") or []
    top_score = None
    if hits:
        try:
            top_score = float(hits[0].get("score") or 0.0)
        except (TypeError, ValueError):
            top_score = 0.0
    if (
        top_score is not None
        and top_score < max(0.0, float(score_threshold))
    ):
        reasons.append("low_retrieval_score")
    return reasons


def run_adaptive(
    question: str,
    *,
    single_rag: Callable[[], Dict[str, Any]],
    agent: Callable[..., Dict[str, Any]],
    score_threshold: float,
) -> Dict[str, Any]:
    """Run S4: direct Agent for rules, otherwise S1 with bounded escalation."""
    rule = classify_structure_question(question)
    if rule["is_structure"]:
        result = agent(
            route_decision="rule",
            route_reason=rule["reason"],
        )
        result["adaptive_rule"] = rule
        return result
    rag = single_rag()
    reasons = escalation_reasons(
        rag,
        score_threshold=score_threshold,
    )
    if reasons:
        result = agent(
            route_decision="escalated",
            route_reason=",".join(reasons),
        )
        result["adaptive_initial"] = {
            "answerable": bool(rag.get("answerable")),
            "citation_statuses": [
                citation.get("status")
                for citation in rag.get("citations") or []
            ],
            "top_score": (
                float((rag.get("hits") or [{}])[0].get("score") or 0.0)
                if rag.get("hits")
                else None
            ),
        }
        result["adaptive_rule"] = rule
        return result
    rag["route_decision"] = "direct"
    rag["route_reason"] = "S1 answerable, citations verified, score above threshold"
    rag["adaptive_rule"] = rule
    return rag
