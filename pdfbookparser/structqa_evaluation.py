"""P3d structure-QA, reranking and adaptive-policy evaluation."""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from .config import Config
from .llm import ModelGateway
from .retrieval.adaptive import (
    classify_structure_question,
    run_adaptive,
    toc_prompt_context,
)
from .retrieval.agent import RetrievalAgent, verify_citation
from .retrieval.backend import RetrievalBackend, select_backend
from .retrieval.rerank import probe_rerank
from .retrieval.router import compact_toc, estimate_tokens
from .retrieval.search import SearchOptions, search
from .retrieval.structqa import (
    generate_structqa_dataset,
    score_structqa_answer,
)
from .retrieval_agent_evaluation import (
    _evidence_hit,
    _percentile,
    _write_call_log,
    _write_per_query,
    probe_native_tools,
    prompt_cache_models,
    stable_split_sample,
)
from .retrieval_evaluation import (
    PromptCache,
    aggregate_metrics,
    bootstrap_pair,
    evaluate_rankings,
)

DEFAULT_STRUCTQA_DIR = "output/eval/structqa"
DEFAULT_P3B_DATASETS = (
    "output/eval/retrieval/physics-1.qa.json",
    "output/eval/retrieval/shiji-selected.qa.json",
)
SYSTEMS = ("S1", "S1-toc", "S3", "S4")
DROPPED_SYSTEMS = (
    {
        "system": "S2",
        "reason": (
            "P3c 已显示 route_hybrid 相对 hybrid 无稳定收益；Agent 仍可通过 "
            "route 工具使用目录路由，为避免重复且控制样本成本，P3d 不再单列 S2。"
        ),
    },
)


class QuotaExceeded(RuntimeError):
    """Stop immediately after a quota/auth failure."""


class RequestFailure(RuntimeError):
    """Stop after excessive transport failure without mixing models."""


def _llm_failure_stats(gateway: ModelGateway) -> Dict[str, Any]:
    records = [
        record
        for record in gateway.call_records
        if record.get("channel") == "llm"
    ]
    failed = sum(bool(record.get("error")) for record in records)
    return {
        "calls_recorded": len(records),
        "failed_attempts": failed,
        "failure_rate": round(
            failed / float(len(records)),
            4,
        ) if records else 0.0,
    }


def _mean(values: Iterable[Any]) -> float:
    materialized = list(values)
    if not materialized:
        return 0.0
    return round(
        sum(float(value or 0) for value in materialized)
        / float(len(materialized)),
        4,
    )


def _dataset_questions(
    dataset: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    return [
        dict(question)
        for question in dataset.get("questions") or []
        if question.get("status") != "rejected"
    ]


def _question_reference(question: Mapping[str, Any]) -> str:
    if question.get("type") == "T6":
        texts = question.get("gold_texts") or []
        return "\n\n".join(str(text) for text in texts)
    return str(question.get("gold_text") or "")


def _stratified_test_sample(
    questions: Sequence[Mapping[str, Any]],
    count: int,
) -> List[Dict[str, Any]]:
    """Round-robin across types so a small core sample keeps every T1-T6."""
    buckets = {}
    for qtype in ("T1", "T2", "T3", "T4", "T5", "T6"):
        values = [
            dict(question)
            for question in questions
            if question.get("type") == qtype
            and question.get("split") == "test"
        ]
        values.sort(
            key=lambda question: hashlib.sha256(
                str(question.get("qid") or "").encode("utf-8")
            ).hexdigest()
        )
        buckets[qtype] = values
    selected = []
    while len(selected) < max(0, count):
        added = False
        for qtype in ("T1", "T2", "T3", "T4", "T5", "T6"):
            if buckets[qtype] and len(selected) < count:
                selected.append(buckets[qtype].pop(0))
                added = True
        if not added:
            break
    return selected


def _rag_messages(
    question: Mapping[str, Any],
    hits: Sequence[Mapping[str, Any]],
    *,
    toc: str = "",
) -> List[Dict[str, str]]:
    evidence = []
    for hit in hits[:5]:
        location = hit.get("location") or {}
        chunk = hit.get("chunk") or {}
        evidence.append(
            "node_id=%s\n面包屑=%s\nPDF页=%s-%s\n正文=%s"
            % (
                location.get("node_id"),
                location.get("breadcrumb"),
                chunk.get("page_start"),
                chunk.get("page_end"),
                str(chunk.get("text") or "")[:1800],
            )
        )
    system = (
        "你是书籍问答系统。只能依据提供的目录和证据回答；证据不足时"
        " answerable=false。引用必须给出合法 node_id、页码和逐字 quote。"
        "列表题应完整列出，定位题应同时回答章节和 PDF 起始页。只输出 JSON："
        "{\"answer\":\"...\",\"answerable\":true,"
        "\"citations\":[{\"node_id\":\"...\",\"page_start\":1,"
        "\"page_end\":1,\"quote\":\"...\"}]}"
    )
    user = "问题：%s\n\n" % question["text"]
    if toc:
        user += "紧凑目录：\n%s\n\n" % toc
    user += "证据：\n%s" % ("\n\n".join(evidence) or "（无）")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _judge_messages(
    question: Mapping[str, Any],
    answer: str,
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "你是严格答案判官。只依据参考文本，给答案打 0/1/2："
                "0=错误或答非所问，1=部分正确或遗漏，2=正确且关键信息完整。"
                "只输出 JSON：{\"score\":0或1或2,\"reason\":\"简短理由\"}"
            ),
        },
        {
            "role": "user",
            "content": "问题：%s\n\n参考文本：\n%s\n\n待判断答案：\n%s"
            % (
                question["text"],
                _question_reference(question)[:7000],
                answer,
            ),
        },
    ]


def _citations(
    parsed: Mapping[str, Any],
    backend: RetrievalBackend,
) -> List[Dict[str, Any]]:
    return [
        verify_citation(citation, backend=backend)
        for citation in parsed.get("citations") or []
        if isinstance(citation, dict)
    ]


def _run_rag_answer(
    system: str,
    question: Mapping[str, Any],
    *,
    dataset: Mapping[str, Any],
    backend: RetrievalBackend,
    gateway: Any,
    config: Config,
    db: str,
    cache: PromptCache,
    include_toc: bool = False,
) -> Dict[str, Any]:
    if isinstance(gateway, ModelGateway) and not gateway.llm_available:
        raise QuotaExceeded("模型额度耗尽，停止安排后续回答调用")
    started = time.monotonic()
    mode = "route_hybrid" if system in {"S2", "S4-S2"} else "hybrid"
    result = search(
        db,
        question["text"],
        top_k=5,
        mode=mode,
        book_ids=[dataset["book_id"]],
        gateway=gateway,
        backend=backend,
    )
    toc = None
    if include_toc:
        toc = toc_prompt_context(
            backend,
            str(dataset["book_id"]),
            max_chars=config.toc_prompt_max_chars,
        )
    messages = _rag_messages(
        question,
        result.get("hits") or [],
        toc=str((toc or {}).get("text") or ""),
    )
    parsed, record = cache.get_or_create(
        model=config.llm_model,
        messages=messages,
        purpose="P3d %s 作答" % system,
    )
    parsed = parsed if isinstance(parsed, dict) else {}
    citations = _citations(parsed, backend)
    usage = record.get("usage") or {}
    return {
        "system": system,
        "model": config.llm_model,
        "answer": str(parsed.get("answer") or ""),
        "answerable": bool(parsed.get("answerable", False)),
        "citations": citations,
        "steps": 1,
        "tokens": int(
            usage.get("prompt_tokens") or usage.get("input_tokens") or 0
        ),
        "output_tokens": int(
            usage.get("completion_tokens") or usage.get("output_tokens") or 0
        ),
        "llm_calls": 0 if record.get("cache_hit") else 1,
        "cache_hit": bool(record.get("cache_hit")),
        "elapsed_ms": int((time.monotonic() - started) * 1000),
        "trace_path": None,
        "hits": result.get("hits") or [],
        "search_result": {
            "mode": result.get("mode"),
            "mode_resolved": result.get("mode_resolved"),
            "warnings": result.get("warnings") or [],
            "took_ms": result.get("took_ms"),
            "route": result.get("route"),
            "rerank": result.get("rerank"),
        },
        "toc_context": toc,
        "route_decision": "direct",
        "forced_finish": False,
        "compressions": 0,
        "protocol_fallback": False,
    }


def _run_agent_answer(
    question: Mapping[str, Any],
    *,
    dataset: Mapping[str, Any],
    backend: RetrievalBackend,
    gateway: Any,
    config: Config,
    db: str,
    trace_dir: str,
    route_decision: str = "direct",
    route_reason: str = "",
) -> Dict[str, Any]:
    if isinstance(gateway, ModelGateway) and not gateway.llm_available:
        raise QuotaExceeded("模型额度耗尽，停止安排后续 Agent 调用")
    agent = RetrievalAgent(
        db=db,
        backend=backend,
        gateway=gateway,
        config=config,
        protocol=(
            "json"
            if config.agent_protocol == "json"
            or config.llm_stream is True
            or str(config.llm_stream).lower() == "true"
            else "auto"
        ),
        trace_dir=trace_dir,
    )
    result = agent.ask(
        question["text"],
        book_id=str(dataset["book_id"]),
        route_decision=route_decision,
        route_reason=route_reason,
    )
    result["system"] = "S3"
    return result


def _run_system_answer(
    system: str,
    question: Mapping[str, Any],
    *,
    dataset: Mapping[str, Any],
    backend: RetrievalBackend,
    gateway: Any,
    config: Config,
    db: str,
    cache: PromptCache,
    trace_dir: str,
) -> Dict[str, Any]:
    if system in {"S1", "S1-toc", "S2"}:
        return _run_rag_answer(
            system,
            question,
            dataset=dataset,
            backend=backend,
            gateway=gateway,
            config=config,
            db=db,
            cache=cache,
            include_toc=system == "S1-toc",
        )
    if system == "S3":
        return _run_agent_answer(
            question,
            dataset=dataset,
            backend=backend,
            gateway=gateway,
            config=config,
            db=db,
            trace_dir=trace_dir,
        )
    if system != "S4":
        raise ValueError("未知系统：%s" % system)

    def single_rag() -> Dict[str, Any]:
        return _run_rag_answer(
            "S1",
            question,
            dataset=dataset,
            backend=backend,
            gateway=gateway,
            config=config,
            db=db,
            cache=cache,
        )

    def agent(
        *,
        route_decision: str,
        route_reason: str,
    ) -> Dict[str, Any]:
        return _run_agent_answer(
            question,
            dataset=dataset,
            backend=backend,
            gateway=gateway,
            config=config,
            db=db,
            trace_dir=trace_dir,
            route_decision=route_decision,
            route_reason=route_reason,
        )

    result = run_adaptive(
        question["text"],
        single_rag=single_rag,
        agent=agent,
        score_threshold=config.adaptive_score_threshold,
    )
    result["system"] = "S4"
    return result


def _write_system_trace(
    trace_dir: str,
    *,
    system: str,
    dataset: Mapping[str, Any],
    question: Mapping[str, Any],
    result: Mapping[str, Any],
) -> str:
    directory = Path(trace_dir)
    directory.mkdir(parents=True, exist_ok=True)
    name = "%s-%s-%s-%s.jsonl" % (
        datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y%m%dT%H%M%S%fZ"
        ),
        str(system).replace("/", "-"),
        str(dataset.get("book_id") or "book"),
        uuid.uuid4().hex[:8],
    )
    path = directory / name
    payload = {
        "type": "system_summary",
        "system": system,
        "book_id": dataset.get("book_id"),
        "qid": question.get("qid"),
        "question": question.get("text"),
        "result": result,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return str(path)


def _citation_counts(
    citations: Sequence[Mapping[str, Any]],
) -> Dict[str, int]:
    return {
        "count": len(citations),
        "verified": sum(
            citation.get("status") == "verified" for citation in citations
        ),
        "partial": sum(
            citation.get("status") == "partial" for citation in citations
        ),
        "unverified": sum(
            citation.get("status") == "unverified" for citation in citations
        ),
    }


def _score_structqa_result(
    dataset: Mapping[str, Any],
    question: Mapping[str, Any],
    system: str,
    result: Mapping[str, Any],
    *,
    backend: RetrievalBackend,
    gateway: Any,
    config: Config,
    cache: PromptCache,
    trace_dir: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    scores = score_structqa_answer(
        question,
        answer=str(result.get("answer") or ""),
        citations=result.get("citations") or [],
    )
    judge_score = None
    judge_record = None
    if question.get("type") in {"T5", "T6"}:
        judge, judge_record = cache.get_or_create(
            model=config.llm_model,
            messages=_judge_messages(
                question,
                str(result.get("answer") or ""),
            ),
            purpose="P3d 结构问答判官",
        )
        judge_score = (
            max(0, min(2, int(judge.get("score", 0))))
            if isinstance(judge, dict)
            else 0
        )
    trace_path = _write_system_trace(
        trace_dir,
        system=system,
        dataset=dataset,
        question=question,
        result=result,
    )
    row = {
        "book_id": dataset["book_id"],
        "qid": question["qid"],
        "split": question.get("split"),
        "type": question.get("type"),
        "system": system,
        "model": result.get("model") or config.llm_model,
        "automatic_score": scores["automatic_score"],
        "scores": scores,
        "judge_score": judge_score,
        "answerable": bool(result.get("answerable")),
        "forced_finish": bool(result.get("forced_finish")),
        "finish_args_repaired": bool(
            result.get("finish_args_repaired")
        ),
        "steps": int(result.get("steps") or 0),
        "tokens": int(result.get("tokens") or 0),
        "output_tokens": int(result.get("output_tokens") or 0),
        "llm_calls": int(result.get("llm_calls") or 0),
        "elapsed_ms": int(result.get("elapsed_ms") or 0),
        "route_decision": result.get("route_decision") or "direct",
        "route_reason": result.get("route_reason"),
        "adaptive_rule": result.get("adaptive_rule"),
        "reused": bool(result.get("reused")),
        "reused_from": result.get("reused_from"),
        "citations": _citation_counts(result.get("citations") or []),
        "trace_path": trace_path,
        "agent_trace_path": result.get("trace_path"),
        "evidence_nodes": list(result.get("evidence_nodes") or []),
        "question": question,
        "result": result,
    }
    records = [judge_record] if judge_record else []
    if result.get("cache_hit"):
        records.append(
            {
                "purpose": "P3d %s 作答" % system,
                "cache_hit": True,
                "usage": {},
            }
        )
    return row, records


def _evaluate_structqa_task(
    task: Tuple[Mapping[str, Any], Mapping[str, Any], str],
    *,
    backend: RetrievalBackend,
    gateway: Any,
    config: Config,
    db: str,
    cache: PromptCache,
    trace_dir: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    dataset, question, system = task
    result = _run_system_answer(
        system,
        question,
        dataset=dataset,
        backend=backend,
        gateway=gateway,
        config=config,
        db=db,
        cache=cache,
        trace_dir=trace_dir,
    )
    return _score_structqa_result(
        dataset,
        question,
        system,
        result,
        backend=backend,
        gateway=gateway,
        config=config,
        cache=cache,
        trace_dir=trace_dir,
    )


def _s4_from_precomputed(
    question: Mapping[str, Any],
    *,
    s1_result: Mapping[str, Any],
    s3_result: Mapping[str, Any],
    threshold: float,
) -> Dict[str, Any]:
    def single_rag() -> Dict[str, Any]:
        result = copy.deepcopy(dict(s1_result))
        result["reused"] = True
        result["reused_from"] = "S1"
        return result

    def agent(
        *,
        route_decision: str,
        route_reason: str,
    ) -> Dict[str, Any]:
        result = copy.deepcopy(dict(s3_result))
        result.update(
            {
                "reused": True,
                "reused_from": "S3",
                "route_decision": route_decision,
                "route_reason": route_reason,
            }
        )
        return result

    result = run_adaptive(
        str(question["text"]),
        single_rag=single_rag,
        agent=agent,
        score_threshold=threshold,
    )
    result["system"] = "S4"
    return result


def _evaluate_structqa_question(
    dataset: Mapping[str, Any],
    question: Mapping[str, Any],
    *,
    backend: RetrievalBackend,
    gateway: Any,
    config: Config,
    db: str,
    cache: PromptCache,
    trace_dir: str,
    selected_systems: Sequence[str] = SYSTEMS,
) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    results = {}
    required_systems = set(selected_systems)
    if "S4" in required_systems:
        required_systems.add("S1")
        required_systems.add("S3")
    for system in ("S1", "S1-toc", "S3"):
        if system in required_systems:
            results[system] = _run_system_answer(
                system,
                question,
                dataset=dataset,
                backend=backend,
                gateway=gateway,
                config=config,
                db=db,
                cache=cache,
                trace_dir=trace_dir,
            )
    results["S4"] = _s4_from_precomputed(
        question,
        s1_result=results["S1"],
        s3_result=results["S3"],
        threshold=config.adaptive_score_threshold,
    )
    return [
        _score_structqa_result(
            dataset,
            question,
            system,
            results[system],
            backend=backend,
            gateway=gateway,
            config=config,
            cache=cache,
            trace_dir=trace_dir,
        )
        for system in selected_systems
    ]


def _summarize_structqa(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for system in SYSTEMS:
        for book_id in sorted(
            {str(row["book_id"]) for row in rows}
        ) + ["combined"]:
            selected = [
                row
                for row in rows
                if row["system"] == system
                and (
                    book_id == "combined"
                    or row["book_id"] == book_id
                )
            ]
            if not selected:
                continue
            citations = [
                row["citations"] for row in selected
            ]
            citation_count = sum(item["count"] for item in citations)
            by_type = {}
            for qtype in ("T1", "T2", "T3", "T4", "T5", "T6"):
                typed = [
                    row for row in selected if row["type"] == qtype
                ]
                metrics: Dict[str, Any] = {
                    "count": len(typed),
                    "models": sorted(
                        {
                            str(row.get("model") or "")
                            for row in typed
                            if row.get("model")
                        }
                    ),
                    "automatic_score": _mean(
                        row["automatic_score"] for row in typed
                    ),
                    "evidence_recall": _mean(
                        row["scores"].get("evidence_recall") for row in typed
                    ),
                    "judge_score": (
                        _mean(
                            row["judge_score"]
                            for row in typed
                            if row.get("judge_score") is not None
                        )
                        if any(row.get("judge_score") is not None for row in typed)
                        else None
                    ),
                    "forced_finish_rate": _mean(
                        row["forced_finish"] for row in typed
                    ),
                }
                if qtype == "T1":
                    metrics["t1_f1"] = _mean(
                        row["scores"].get("t1_f1") for row in typed
                    )
                elif qtype == "T2":
                    metrics["chapter_correct"] = _mean(
                        row["scores"].get("chapter_correct") for row in typed
                    )
                    metrics["page_exact"] = _mean(
                        row["scores"].get("page_exact") for row in typed
                    )
                    metrics["page_within_1"] = _mean(
                        row["scores"].get("page_within_1") for row in typed
                    )
                elif qtype == "T3":
                    metrics["count_exact"] = _mean(
                        row["scores"].get("count_exact") for row in typed
                    )
                elif qtype == "T4":
                    metrics["node_correct"] = _mean(
                        row["scores"].get("node_correct") for row in typed
                    )
                    metrics["page_correct"] = _mean(
                        row["scores"].get("page_correct") for row in typed
                    )
                by_type[qtype] = metrics
            summary.setdefault(system, {})[book_id] = {
                "count": len(selected),
                "automatic_score": _mean(
                    row["automatic_score"] for row in selected
                ),
                "evidence_recall": _mean(
                    row["scores"].get("evidence_recall") for row in selected
                ),
                "judge_score": (
                    _mean(
                        row["judge_score"]
                        for row in selected
                        if row.get("judge_score") is not None
                    )
                    if any(row.get("judge_score") is not None for row in selected)
                    else None
                ),
                "verified_rate": round(
                    sum(item["verified"] for item in citations)
                    / float(citation_count),
                    4,
                )
                if citation_count
                else 0.0,
                "partial_rate": round(
                    sum(item["partial"] for item in citations)
                    / float(citation_count),
                    4,
                )
                if citation_count
                else 0.0,
                "unverified_rate": round(
                    sum(item["unverified"] for item in citations)
                    / float(citation_count),
                    4,
                )
                if citation_count
                else 0.0,
                "forced_finish_rate": _mean(
                    row["forced_finish"] for row in selected
                ),
                "answerable_rate": _mean(
                    row["answerable"] for row in selected
                ),
                "finish_repaired_rate": _mean(
                    row.get("finish_args_repaired") for row in selected
                ),
                "models": sorted(
                    {
                        str(row.get("model") or "")
                        for row in selected
                        if row.get("model")
                    }
                ),
                "average_steps": _mean(
                    row["steps"] for row in selected
                ),
                "input_tokens": sum(row["tokens"] for row in selected),
                "output_tokens": sum(
                    row["output_tokens"] for row in selected
                ),
                "llm_calls": sum(row["llm_calls"] for row in selected),
                "p50_ms": _percentile(
                    [row["elapsed_ms"] for row in selected],
                    0.5,
                ),
                "p95_ms": _percentile(
                    [row["elapsed_ms"] for row in selected],
                    0.95,
                ),
                "route_decisions": {
                    name: sum(
                        row["route_decision"] == name
                        for row in selected
                    )
                    for name in ("rule", "escalated", "direct")
                },
                "upgrade_rate": _mean(
                    row["route_decision"] == "escalated"
                    for row in selected
                ),
                "reuse_rate": _mean(
                    row.get("reused") for row in selected
                ),
                "by_type": by_type,
            }
    return summary


def rescore_reference_s1_rows(
    baseline_report: Mapping[str, Any],
) -> Dict[str, Any]:
    """Rescore run-1 S1/S1-toc rows with the current automatic scorer."""
    model = str(
        (baseline_report.get("provenance") or {}).get(
            "answer_model",
            "",
        )
    )
    rows = []
    for original in (baseline_report.get("structqa") or {}).get(
        "rows",
        [],
    ):
        if original.get("system") not in {"S1", "S1-toc"}:
            continue
        row = copy.deepcopy(dict(original))
        question = row["question"]
        result = row.get("result") or {}
        scores = score_structqa_answer(
            question,
            answer=str(result.get("answer") or ""),
            citations=result.get("citations") or [],
        )
        row["scores"] = scores
        row["automatic_score"] = scores["automatic_score"]
        row["model"] = row.get("model") or model
        rows.append(row)
    return {
        "rows": rows,
        "summary": _summarize_structqa(rows),
        "source": "run-1 S1/S1-toc rows rescored with fixed automatic scorer",
    }


def _bootstrap_answer_systems(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    iterations: int,
) -> List[Dict[str, Any]]:
    result = []
    for left_system, right_system in (
        ("S3", "S1"),
        ("S1-toc", "S1"),
        ("S4", "S1"),
    ):
        for book_id in sorted({str(row["book_id"]) for row in rows}) + ["combined"]:
            left = {
                row["qid"]: row
                for row in rows
                if row["system"] == left_system
                and (
                    book_id == "combined"
                    or row["book_id"] == book_id
                )
            }
            right = {
                row["qid"]: row
                for row in rows
                if row["system"] == right_system
                and (
                    book_id == "combined"
                    or row["book_id"] == book_id
                )
            }
            qids = sorted(set(left) & set(right))
            for metric in (
                "automatic_score",
                "evidence_recall",
                "judge_score",
            ):
                left_values = []
                right_values = []
                for qid in qids:
                    if metric == "evidence_recall":
                        left_values.append(
                            float(left[qid]["scores"].get("evidence_recall") or 0)
                        )
                        right_values.append(
                            float(right[qid]["scores"].get("evidence_recall") or 0)
                        )
                    elif metric == "judge_score":
                        if (
                            left[qid].get("judge_score") is None
                            or right[qid].get("judge_score") is None
                        ):
                            continue
                        left_values.append(left[qid]["judge_score"] / 2.0)
                        right_values.append(right[qid]["judge_score"] / 2.0)
                    else:
                        left_values.append(
                            float(left[qid]["automatic_score"] or 0)
                        )
                        right_values.append(
                            float(right[qid]["automatic_score"] or 0)
                        )
                stat = bootstrap_pair(
                    left_values,
                    right_values,
                    seed=seed,
                    iterations=iterations,
                )
                result.append(
                    {
                        "book_id": book_id,
                        "comparison": "%s vs %s"
                        % (left_system, right_system),
                        "metric": metric,
                        **stat,
                        "significant": not (
                            stat["ci95"][0] <= 0 <= stat["ci95"][1]
                        ),
                    }
                )
    return result


def evaluate_structqa_systems(
    datasets: Sequence[Mapping[str, Any]],
    *,
    backend: RetrievalBackend,
    gateway: ModelGateway,
    config: Config,
    db: str,
    cache_dir: str,
    output_dir: str,
    sample: int,
    workers: int,
    seed: int,
    bootstrap_iterations: int,
    selected_systems: Sequence[str] = SYSTEMS,
) -> Dict[str, Any]:
    cache = PromptCache(cache_dir, gateway)
    samples = {}
    tasks = []
    for dataset in datasets:
        questions = _stratified_test_sample(
            _dataset_questions(dataset),
            sample,
        )
        samples[str(dataset["book_id"])] = [
            question["qid"] for question in questions
        ]
        for question in questions:
            tasks.append((dataset, question))
    task_function = lambda task: _evaluate_structqa_question(
        *task,
        backend=backend,
        gateway=gateway,
        config=config,
        db=db,
        cache=cache,
        trace_dir=os.path.join(output_dir, "traces"),
        selected_systems=selected_systems,
    )
    if workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            evaluated = list(executor.map(task_function, tasks))
    else:
        evaluated = [task_function(task) for task in tasks]
    if gateway.quota_exhausted:
        raise QuotaExceeded("结构问答评测期间检测到额度耗尽")
    flattened = [
        item
        for question_rows in evaluated
        for item in question_rows
    ]
    rows = [row for row, _records in flattened]
    cached_records = [
        record
        for _row, records in flattened
        for record in records
        if record.get("cache_hit")
    ]
    return {
        "rows": rows,
        "summary": _summarize_structqa(rows),
        "significance": _bootstrap_answer_systems(
            rows,
            seed=seed,
            iterations=bootstrap_iterations,
        ),
        "samples": samples,
        "cached_records": cached_records,
    }


def _retrieval_metric_row(
    *,
    mode: str,
    dataset: Mapping[str, Any],
    question: Mapping[str, Any],
    split: str,
    result: Mapping[str, Any],
    hierarchy: Mapping[str, Mapping[str, Any]],
    candidates: int,
) -> Dict[str, Any]:
    return {
        "mode": mode,
        "book_id": dataset["book_id"],
        "qid": question["qid"],
        "split": split,
        "type": question.get("type"),
        "candidates": candidates,
        "metrics": evaluate_rankings(
            question,
            result.get("hits") or [],
            hierarchy=hierarchy,
        ),
        "warnings": result.get("warnings") or [],
        "rerank": result.get("rerank"),
        "took_ms": int(result.get("took_ms") or 0),
    }


def evaluate_reranking(
    datasets: Sequence[Mapping[str, Any]],
    *,
    backend: RetrievalBackend,
    gateway: ModelGateway,
    config: Config,
    db: str,
    seed: int,
    bootstrap_iterations: int,
    dev_sample: int = 40,
    test_sample: int = 40,
) -> Dict[str, Any]:
    samples = {}
    rows = []
    hierarchies = {}
    for dataset in datasets:
        book_id = str(dataset["book_id"])
        questions = _dataset_questions(dataset)
        dev = stable_split_sample(questions, dev_sample, "dev")
        test = stable_split_sample(questions, test_sample, "test")
        samples[book_id] = {
            "dev": [question["qid"] for question in dev],
            "test": [question["qid"] for question in test],
        }
        hierarchies[book_id] = backend.get_all_nodes([book_id])
        for split, selected in (("dev", dev), ("test", test)):
            variants = (
                [("hybrid", "hybrid", 0)]
                + [
                    ("hybrid_rerank_n%d" % value, "hybrid_rerank", value)
                    for value in (10, 20)
                ]
            ) if split == "dev" else []
            if split == "test":
                continue
            for question in selected:
                for name, mode, candidates in variants:
                    result = search(
                        db,
                        question["text"],
                        top_k=10,
                        mode=mode,
                        book_ids=[book_id],
                        gateway=gateway,
                        backend=backend,
                        options=SearchOptions(
                            rerank_candidates=candidates or None
                        ),
                    )
                    rows.append(
                        _retrieval_metric_row(
                            mode=name,
                            dataset=dataset,
                            question=question,
                            split=split,
                            result=result,
                            hierarchy=hierarchies[book_id],
                            candidates=candidates,
                        )
                    )
    dev_names = (
        "hybrid",
        "hybrid_rerank_n10",
        "hybrid_rerank_n20",
    )
    dev_scores = {
        name: aggregate_metrics(
            [row for row in rows if row["mode"] == name]
        )
        for name in dev_names
    }
    selected_name = max(
        dev_names[1:],
        key=lambda name: (
            float(dev_scores[name]["section"].get("recall@3") or 0),
            float(dev_scores[name].get("mrr@10") or 0),
            -int(name.rsplit("n", 1)[1]),
        ),
    )
    selected_candidates = int(selected_name.rsplit("n", 1)[1])
    for dataset in datasets:
        book_id = str(dataset["book_id"])
        questions = [
            question
            for question in _dataset_questions(dataset)
            if question["qid"] in samples[book_id]["test"]
        ]
        for question in questions:
            for name, mode, candidates in (
                ("hybrid", "hybrid", 0),
                (
                    selected_name,
                    "hybrid_rerank",
                    selected_candidates,
                ),
            ):
                result = search(
                    db,
                    question["text"],
                    top_k=10,
                    mode=mode,
                    book_ids=[book_id],
                    gateway=gateway,
                    backend=backend,
                    options=SearchOptions(
                        rerank_candidates=candidates or None
                    ),
                )
                rows.append(
                    _retrieval_metric_row(
                        mode=name,
                        dataset=dataset,
                        question=question,
                        split="test",
                        result=result,
                        hierarchy=hierarchies[book_id],
                        candidates=candidates,
                    )
                )
    aggregate = {}
    for name in set(row["mode"] for row in rows):
        aggregate[name] = {
            split: aggregate_metrics(
                [
                    row
                    for row in rows
                    if row["mode"] == name and row["split"] == split
                ]
            )
            for split in ("dev", "test")
        }
    comparisons = []
    for split in ("dev", "test"):
        for metric in ("recall@3", "mrr@10", "ndcg@3"):
            left = {
                row["qid"]: row
                for row in rows
                if row["mode"] == selected_name and row["split"] == split
            }
            right = {
                row["qid"]: row
                for row in rows
                if row["mode"] == "hybrid" and row["split"] == split
            }
            qids = sorted(set(left) & set(right))
            left_values = []
            right_values = []
            for qid in qids:
                if metric == "recall@3":
                    left_values.append(
                        float(
                            left[qid]["metrics"]["section_recall"]["recall@3"]
                        )
                    )
                    right_values.append(
                        float(
                            right[qid]["metrics"]["section_recall"]["recall@3"]
                        )
                    )
                else:
                    key = "mrr@10" if metric == "mrr@10" else "ndcg@3"
                    left_values.append(float(left[qid]["metrics"].get(key) or 0))
                    right_values.append(float(right[qid]["metrics"].get(key) or 0))
            stat = bootstrap_pair(
                left_values,
                right_values,
                seed=seed,
                iterations=bootstrap_iterations,
            )
            comparisons.append(
                {
                    "split": split,
                    "comparison": "%s vs hybrid" % selected_name,
                    "metric": metric,
                    **stat,
                    "significant": not (
                        stat["ci95"][0] <= 0 <= stat["ci95"][1]
                    ),
                }
            )
    test_recall = float(
        aggregate[selected_name]["test"]["section"].get("recall@3") or 0
    )
    test_mrr = float(
        aggregate[selected_name]["test"].get("mrr@10") or 0
    )
    hybrid_recall = float(
        aggregate["hybrid"]["test"]["section"].get("recall@3") or 0
    )
    hybrid_mrr = float(
        aggregate["hybrid"]["test"].get("mrr@10") or 0
    )
    recall_ci = next(
        (
            item
            for item in comparisons
            if item["split"] == "test" and item["metric"] == "recall@3"
        ),
        {"ci95": [-1, 1]},
    )
    mrr_ci = next(
        (
            item
            for item in comparisons
            if item["split"] == "test" and item["metric"] == "mrr@10"
        ),
        {"ci95": [-1, 1]},
    )
    improved = bool(
        (
            test_recall > hybrid_recall
            and float(recall_ci["ci95"][0]) >= 0
        )
        or (
            test_mrr > hybrid_mrr
            and float(mrr_ci["ci95"][0]) >= 0
        )
    )
    return {
        "rows": rows,
        "samples": samples,
        "aggregate": aggregate,
        "significance": comparisons,
        "selected_on_dev": selected_name,
        "selected_candidates": selected_candidates,
        "decision": {
            "improved": improved,
            "default_mode": "hybrid_rerank" if improved else "hybrid",
            "test_recall@3": test_recall,
            "hybrid_test_recall@3": hybrid_recall,
            "test_mrr@10": test_mrr,
            "hybrid_test_mrr@10": hybrid_mrr,
            "statement": (
                "测试集上 R@3 或 MRR 的点估计更高且置信区间下界不低于 0，"
                "hybrid_rerank 可设为默认模式。"
                if improved
                else "测试集未同时满足点估计更高与置信区间下界非负，"
                "默认模式保持 hybrid，hybrid_rerank 仅作为可选项。"
            ),
        },
        "rerank_cache_hits": sum(
            bool((row.get("rerank") or {}).get("cache_hit"))
            for row in rows
        ),
    }


def _p3b_rows(
    datasets: Sequence[Mapping[str, Any]],
    *,
    backend: RetrievalBackend,
    gateway: ModelGateway,
    config: Config,
    db: str,
    cache: PromptCache,
    trace_dir: str,
    split: str,
    sample: int,
    systems: Sequence[str],
    workers: int,
) -> List[Dict[str, Any]]:
    tasks = []
    for dataset in datasets:
        selected = stable_split_sample(
            _dataset_questions(dataset),
            sample,
            split,
        )
        for question in selected:
            tasks.append((dataset, question))

    def run(task):
        dataset, question = task
        results = {}
        if "S1" in systems:
            results["S1"] = _run_system_answer(
                "S1",
                question,
                dataset=dataset,
                backend=backend,
                gateway=gateway,
                config=config,
                db=db,
                cache=cache,
                trace_dir=trace_dir,
            )
        if "S4" in systems:
            def single_rag():
                if "S1" in results:
                    result = copy.deepcopy(dict(results["S1"]))
                    result["reused"] = True
                    result["reused_from"] = "S1"
                    return result
                return _run_rag_answer(
                    "S1",
                    question,
                    dataset=dataset,
                    backend=backend,
                    gateway=gateway,
                    config=config,
                    db=db,
                    cache=cache,
                )

            def agent(
                *,
                route_decision: str,
                route_reason: str,
            ):
                return _run_agent_answer(
                    question,
                    dataset=dataset,
                    backend=backend,
                    gateway=gateway,
                    config=config,
                    db=db,
                    trace_dir=trace_dir,
                    route_decision=route_decision,
                    route_reason=route_reason,
                )

            results["S4"] = run_adaptive(
                str(question["text"]),
                single_rag=single_rag,
                agent=agent,
                score_threshold=config.adaptive_score_threshold,
            )
            results["S4"]["system"] = "S4"
        rows = []
        for system in systems:
            result = results[system]
            trace_path = _write_system_trace(
                trace_dir,
                system=system,
                dataset=dataset,
                question=question,
                result=result,
            )
            hits = result.get("hits") or []
            rows.append(
                {
                    "book_id": dataset["book_id"],
                    "qid": question["qid"],
                    "split": split,
                    "system": system,
                    "model": config.llm_model,
                    "evidence_hit": _evidence_hit(
                        result.get("citations") or [],
                        question,
                    ),
                    "top_score": (
                        float(hits[0].get("score") or 0.0)
                        if hits
                        else None
                    ),
                    "answerable": bool(result.get("answerable")),
                    "finish_args_repaired": bool(
                        result.get("finish_args_repaired")
                    ),
                    "route_decision": (
                        result.get("route_decision") or "direct"
                    ),
                    "route_reason": result.get("route_reason"),
                    "reused": bool(result.get("reused")),
                    "reused_from": result.get("reused_from"),
                    "steps": int(result.get("steps") or 0),
                    "tokens": int(result.get("tokens") or 0),
                    "elapsed_ms": int(result.get("elapsed_ms") or 0),
                    "trace_path": trace_path,
                    "question": question,
                    "result": result,
                }
            )
        return rows

    if workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            rows = [
                row
                for question_rows in executor.map(run, tasks)
                for row in question_rows
            ]
    else:
        rows = [
            row
            for task in tasks
            for row in run(task)
        ]
    if gateway.quota_exhausted:
        raise QuotaExceeded("P3b 单点问题检查期间检测到额度耗尽")
    return rows


def select_adaptive_threshold(
    dev_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Choose the single RRF-score threshold using development evidence only."""
    eligible = [
        row
        for row in dev_rows
        if row["system"] == "S1"
        and not classify_structure_question(row["question"]["text"])[
            "is_structure"
        ]
        and row.get("top_score") is not None
    ]
    scores = sorted({float(row["top_score"]) for row in eligible})
    candidates = sorted(
        set([0.0, 0.01, 0.02, 0.03, 0.05] + scores)
    )
    rows = []
    for threshold in candidates:
        caught = 0
        false_upgrades = 0
        for row in eligible:
            low = float(row["top_score"]) < threshold
            bad = not bool(row["evidence_hit"])
            if low and bad:
                caught += 1
            elif low and not bad:
                false_upgrades += 1
        rows.append(
            {
                "threshold": round(threshold, 6),
                "caught_s1_misses": caught,
                "false_upgrades": false_upgrades,
                "objective": caught - 0.5 * false_upgrades,
            }
        )
    selected = max(
        rows,
        key=lambda row: (
            row["objective"],
            -row["threshold"],
        ),
    )
    return {
        "selected_threshold": selected["threshold"],
        "method": (
            "在 P3b 开发集的非结构 S1 题上，最大化"
            " caught_s1_misses - 0.5 * false_upgrades；并列时取较低阈值"
        ),
        "candidates": rows,
    }


def _summarize_p3b(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    summary = {}
    for system in ("S1", "S4"):
        for book_id in sorted({str(row["book_id"]) for row in rows}) + ["combined"]:
            selected = [
                row
                for row in rows
                if row["system"] == system
                and (
                    book_id == "combined"
                    or row["book_id"] == book_id
                )
            ]
            if not selected:
                continue
            summary.setdefault(system, {})[book_id] = {
                "count": len(selected),
                "evidence_hit": _mean(
                    row["evidence_hit"] for row in selected
                ),
                "answerable_rate": _mean(
                    row["answerable"] for row in selected
                ),
                "upgrade_rate": _mean(
                    row["route_decision"] == "escalated"
                    for row in selected
                ),
                "rule_rate": _mean(
                    row["route_decision"] == "rule"
                    for row in selected
                ),
                "reuse_rate": _mean(
                    row.get("reused") for row in selected
                ),
                "finish_repaired_rate": _mean(
                    row.get("finish_args_repaired") for row in selected
                ),
                "models": sorted(
                    {
                        str(row.get("model") or "")
                        for row in selected
                        if row.get("model")
                    }
                ),
                "average_steps": _mean(
                    row["steps"] for row in selected
                ),
                "input_tokens": sum(
                    row["tokens"] for row in selected
                ),
                "p50_ms": _percentile(
                    [row["elapsed_ms"] for row in selected],
                    0.5,
                ),
                "p95_ms": _percentile(
                    [row["elapsed_ms"] for row in selected],
                    0.95,
                ),
            }
    return summary


def _p3b_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    iterations: int,
) -> List[Dict[str, Any]]:
    result = []
    for book_id in sorted({str(row["book_id"]) for row in rows}) + ["combined"]:
        left = {
            row["qid"]: row
            for row in rows
            if row["system"] == "S4"
            and (
                book_id == "combined"
                or row["book_id"] == book_id
            )
        }
        right = {
            row["qid"]: row
            for row in rows
            if row["system"] == "S1"
            and (
                book_id == "combined"
                or row["book_id"] == book_id
            )
        }
        qids = sorted(set(left) & set(right))
        stat = bootstrap_pair(
            [float(left[qid]["evidence_hit"]) for qid in qids],
            [float(right[qid]["evidence_hit"]) for qid in qids],
            seed=seed,
            iterations=iterations,
        )
        result.append(
            {
                "book_id": book_id,
                "comparison": "S4 vs S1",
                "metric": "evidence_hit",
                **stat,
                "significant": not (
                    stat["ci95"][0] <= 0 <= stat["ci95"][1]
                ),
            }
        )
    return result


def evaluate_p3b_single_point(
    datasets: Sequence[Mapping[str, Any]],
    *,
    backend: RetrievalBackend,
    gateway: ModelGateway,
    config: Config,
    db: str,
    cache_dir: str,
    output_dir: str,
    threshold_dev_sample: int,
    test_sample: int,
    workers: int,
    seed: int,
    bootstrap_iterations: int,
    agent_only: bool = False,
    threshold_override: Optional[float] = None,
) -> Dict[str, Any]:
    cache = PromptCache(cache_dir, gateway)
    trace_dir = os.path.join(output_dir, "traces")
    if agent_only:
        dev_rows = []
        if threshold_override is not None:
            config.adaptive_score_threshold = float(threshold_override)
        threshold = {
            "selected_threshold": config.adaptive_score_threshold,
            "source": "baseline report",
            "method": "复用 run 1 开发集选择的单参数阈值",
            "candidates": [],
        }
        systems = ("S4",)
    else:
        dev_rows = _p3b_rows(
            datasets,
            backend=backend,
            gateway=gateway,
            config=config,
            db=db,
            cache=cache,
            trace_dir=trace_dir,
            split="dev",
            sample=threshold_dev_sample,
            systems=("S1",),
            workers=workers,
        )
        threshold = select_adaptive_threshold(dev_rows)
        config.adaptive_score_threshold = float(
            threshold["selected_threshold"]
        )
        systems = ("S1", "S4")
    test_rows = _p3b_rows(
        datasets,
        backend=backend,
        gateway=gateway,
        config=config,
        db=db,
        cache=cache,
        trace_dir=trace_dir,
        split="test",
        sample=test_sample,
        systems=systems,
        workers=workers,
    )
    return {
        "threshold_selection": threshold,
        "dev_rows": dev_rows,
        "test_rows": test_rows,
        "summary": _summarize_p3b(test_rows),
        "significance": _p3b_bootstrap(
            test_rows,
            seed=seed,
            iterations=bootstrap_iterations,
        ),
    }


def estimate_agent_fix_tokens(
    baseline_report: Mapping[str, Any],
) -> Dict[str, Any]:
    """Estimate rerun input from run-1 observed S3/S4 usage plus schema overhead."""
    rows = list((baseline_report.get("structqa") or {}).get("rows") or [])
    observed = sum(
        int(row.get("tokens") or 0)
        for row in rows
        if row.get("system") == "S3"
    )
    llm_calls = sum(
        int(row.get("llm_calls") or 0)
        for row in rows
        if row.get("system") == "S3"
    )
    p3b_rows = list(
        (baseline_report.get("p3b") or {}).get("test_rows") or []
    )
    observed += sum(
        int(row.get("tokens") or 0)
        for row in p3b_rows
        if row.get("system") == "S4"
    )
    llm_calls += sum(
        1
        for row in p3b_rows
        if row.get("system") == "S4"
        and int(row.get("steps") or 0) > 0
    )
    schema_overhead = llm_calls * 1200
    return {
        "estimated_input_tokens": observed + schema_overhead,
        "observed_run1_tokens": observed,
        "estimated_schema_overhead_tokens": schema_overhead,
        "estimate_method": (
            "run-1 实际 S3 输入 token + P3b S4 实际输入 token，"
            "再按每次 LLM 调用增加 1200 token 的完整 JSON schema 余量"
        ),
        "limit": 400000,
        "within_limit": observed + schema_overhead <= 400000,
    }


def estimate_tocnav_run_tokens(
    baseline_report: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    if baseline_report is None:
        return {
            "estimated_input_tokens": 0,
            "estimated_output_tokens": 0,
            "estimated_rerank_tokens": 0,
            "within_limit": False,
            "estimate_method": (
                "需要 --baseline-report 以复用上一轮实际 token 成本"
            ),
        }
    cost = baseline_report.get("cost") or {}
    observed_input = int(cost.get("llm_input_tokens") or 0)
    observed_output = int(cost.get("llm_output_tokens") or 0)
    estimated_input = int(round(observed_input * 1.10))
    return {
        "estimated_input_tokens": estimated_input,
        "estimated_output_tokens": observed_output,
        "estimated_rerank_tokens": 0,
        "observed_baseline_input_tokens": observed_input,
        "observed_baseline_output_tokens": observed_output,
        "estimate_method": (
            "上一轮实际 LLM 输入增加 10% 目录导航/扩展开销；"
            "重排跳过，因此重排估算为 0"
        ),
        "limit": 400000,
        "within_limit": estimated_input <= 400000,
    }


def _agent_fix_comparison(
    baseline_report: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    p3b: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    old_rows = list((baseline_report.get("structqa") or {}).get("rows") or [])
    result = []
    for system in ("S3", "S4"):
        old = [row for row in old_rows if row.get("system") == system]
        new = [row for row in rows if row.get("system") == system]
        for name, getter in (
            ("automatic_score", lambda row: row.get("automatic_score", 0)),
            (
                "evidence_recall",
                lambda row: (row.get("scores") or {}).get("evidence_recall", 0),
            ),
            ("judge_score", lambda row: row.get("judge_score", 0)),
            ("answerable_rate", lambda row: bool(row.get("answerable"))),
            (
                "finish_repaired_rate",
                lambda row: bool(row.get("finish_args_repaired")),
            ),
        ):
            result.append(
                {
                    "system": system,
                    "metric": name,
                    "run1": _mean(
                        float(getter(row) or 0)
                        for row in old
                        if row.get("judge_score") is not None
                        or name != "judge_score"
                    ),
                    "run2": _mean(
                        float(getter(row) or 0)
                        for row in new
                        if row.get("judge_score") is not None
                        or name != "judge_score"
                    ),
                }
            )
    old_p3b = list(
        (baseline_report.get("p3b") or {}).get("test_rows") or []
    )
    new_p3b = list((p3b or {}).get("test_rows") or [])
    result.append(
        {
            "system": "P3b-S4",
            "metric": "evidence_hit",
            "run1": _mean(
                row.get("evidence_hit")
                for row in old_p3b
                if row.get("system") == "S4"
            ),
            "run2": _mean(
                row.get("evidence_hit")
                for row in new_p3b
                if row.get("system") == "S4"
            ),
        }
    )
    return result


def run_agent_fix_evaluation(
    structqa_datasets: Sequence[Mapping[str, Any]],
    p3b_datasets: Sequence[Mapping[str, Any]],
    baseline_report: Mapping[str, Any],
    *,
    backend: RetrievalBackend,
    gateway: ModelGateway,
    config: Config,
    db: str,
    output_dir: str,
    cache_dir: str,
    sample: int,
    p3b_test_sample: int,
    workers: int,
    seed: int,
    bootstrap_iterations: int,
    dry_run: bool,
) -> Dict[str, Any]:
    estimate = estimate_agent_fix_tokens(baseline_report)
    if dry_run:
        return {
            "dry_run": True,
            "only_s3_s4": True,
            "model": config.llm_model,
            "agent_protocol": "json",
            "sample": sample,
            "p3b_test_sample": p3b_test_sample,
            "token_estimate": estimate,
        }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        if not gateway.llm_available:
            raise QuotaExceeded("模型不可用或额度耗尽")
        structqa = evaluate_structqa_systems(
            structqa_datasets,
            backend=backend,
            gateway=gateway,
            config=config,
            db=db,
            cache_dir=cache_dir,
            output_dir=str(out),
            sample=sample,
            workers=workers,
            seed=seed,
            bootstrap_iterations=bootstrap_iterations,
            selected_systems=("S3", "S4"),
        )
        baseline_threshold = float(
            (baseline_report.get("p3b") or {})
            .get("threshold_selection", {})
            .get("selected_threshold", 0.0)
        )
        p3b = evaluate_p3b_single_point(
            p3b_datasets,
            backend=backend,
            gateway=gateway,
            config=config,
            db=db,
            cache_dir=cache_dir,
            output_dir=str(out),
            threshold_dev_sample=0,
            test_sample=p3b_test_sample,
            workers=workers,
            seed=seed,
            bootstrap_iterations=bootstrap_iterations,
            agent_only=True,
            threshold_override=baseline_threshold,
        )
    except Exception as exc:
        if gateway.quota_exhausted or isinstance(
            exc,
            (QuotaExceeded, RequestFailure),
        ):
            path = _write_partial(
                output_dir,
                stage="agentfix",
                reason=str(exc),
                estimate=estimate,
                calls=gateway.call_records,
            )
            raise QuotaExceeded("%s；PARTIAL=%s" % (exc, path))
        raise
    old_rows = list(
        (baseline_report.get("structqa") or {}).get("rows") or []
    )
    kept_rows = [
        row for row in old_rows if row.get("system") in {"S1", "S1-toc"}
    ]
    merged_rows = kept_rows + list(structqa["rows"])
    old_p3b_rows = list(
        (baseline_report.get("p3b") or {}).get("test_rows") or []
    )
    merged_p3b_rows = [
        row for row in old_p3b_rows if row.get("system") == "S1"
    ] + list(p3b["test_rows"])
    p3b_summary = _summarize_p3b(merged_p3b_rows)
    report = copy.deepcopy(dict(baseline_report))
    report.update(
        {
            "created_at": datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat(),
            "status": "complete",
            "agentfix": {
                "description": (
                    "修复 JSON 动作协议缺少参数 schema 和 finish 输出契约；"
                    "仅重跑 S3/S4 与 P3b-S4。"
                ),
                "estimate": estimate,
                "comparison": _agent_fix_comparison(
                    baseline_report,
                    merged_rows,
                    p3b,
                ),
            },
            "token_estimate_rerun": estimate,
            "structqa": {
                **structqa,
                "rows": merged_rows,
                "summary": _summarize_structqa(merged_rows),
                "significance": _bootstrap_answer_systems(
                    merged_rows,
                    seed=seed,
                    iterations=bootstrap_iterations,
                ),
            },
            "p3b": {
                **p3b,
                "test_rows": merged_p3b_rows,
                "summary": p3b_summary,
                "significance": _p3b_bootstrap(
                    merged_p3b_rows,
                    seed=seed,
                    iterations=bootstrap_iterations,
                ),
            },
            "llm_failure_stats": _llm_failure_stats(gateway),
            "cost": _cost(gateway, started),
        }
    )
    report["failures"] = _select_failures(merged_rows)
    report["unexpected"] = _unexpected_findings(report)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(
        render_structqa_report(report),
        encoding="utf-8",
    )
    _write_per_query(
        out / "per_query.jsonl",
        merged_rows
        + merged_p3b_rows
        + list((report.get("rerank") or {}).get("rows") or []),
    )
    _write_call_log(
        out / "llm_calls.jsonl",
        list(gateway.call_records),
    )
    (out / "failures.md").write_text(
        render_structqa_failures(report["failures"]),
        encoding="utf-8",
    )
    return report


def _prompt_cache_input_tokens(directory: str, model: str) -> int:
    total = 0
    for path in Path(directory).glob("*.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if value.get("model") != model:
            continue
        usage = value.get("usage") or {}
        total += int(
            usage.get("prompt_tokens")
            or usage.get("input_tokens")
            or 0
        )
    return total


def _rerank_cache_input_tokens(directory: str, model: str) -> int:
    total = 0
    for path in Path(directory).glob("*.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if value.get("model") != model:
            continue
        usage = value.get("usage") or {}
        total += int(
            usage.get("input_tokens")
            or usage.get("prompt_tokens")
            or usage.get("total_tokens")
            or 0
        )
    return total


def estimate_p3d_tokens(
    *,
    structqa_datasets: Sequence[Mapping[str, Any]],
    p3b_datasets: Sequence[Mapping[str, Any]],
    backend: RetrievalBackend,
    config: Config,
    generation_model: str,
    cache_dir: str,
    sample: int,
    generation_target: int = 7,
    rerank_dev_sample: int = 20,
    rerank_test_sample: int = 20,
    threshold_dev_sample: int = 1,
    p3b_test_sample: int = 6,
) -> Dict[str, Any]:
    """Conservative dry-run estimate; this function performs no model calls."""
    chunk_tokens = []
    for dataset in list(structqa_datasets) + list(p3b_datasets):
        hierarchy = backend.get_all_nodes([str(dataset["book_id"])])
        for node in hierarchy.values():
            for chunk in backend.get_section_chunks(node["node_id"]):
                chunk_tokens.append(
                    estimate_tokens(str(chunk.get("text") or ""))
                )
    average_chunk = (
        int(sum(chunk_tokens) / len(chunk_tokens))
        if chunk_tokens
        else 250
    )
    toc_tokens = [
        estimate_tokens(compact_toc(backend, str(dataset["book_id"])))
        for dataset in structqa_datasets
    ]
    average_toc = int(sum(toc_tokens) / len(toc_tokens)) if toc_tokens else 0
    reference_tokens = []
    for dataset in structqa_datasets:
        for question in _dataset_questions(dataset):
            if question.get("type") in {"T5", "T6"}:
                reference_tokens.append(
                    estimate_tokens(_question_reference(question))
                )
    average_reference = (
        int(sum(reference_tokens) / len(reference_tokens))
        if reference_tokens
        else min(6000, average_chunk * 4)
    )
    book_count = len(structqa_datasets)
    candidate_prompts_per_book = (
        max(generation_target + 3, 9)
        + max(generation_target + 1, 6)
    )
    generation_input = book_count * candidate_prompts_per_book * (
        average_reference + 700
    )
    generation_output = book_count * candidate_prompts_per_book * 220
    answer_queries = book_count * sample
    rag_tokens = 5 * average_chunk + 800
    toc_answer_tokens = rag_tokens + min(
        average_toc,
        config.toc_prompt_max_chars // 2,
    )
    route_tokens = answer_queries * (average_toc + 300)
    judge_calls = int(answer_queries * 0.35) * (len(SYSTEMS) - 1)
    judge_tokens = judge_calls * (average_reference + 600)
    rerank_doc_tokens = average_chunk + 120
    rerank_work = len(p3b_datasets) * (
        rerank_dev_sample * (10 + 20)
        + rerank_test_sample * 20
    )
    rerank_tokens = rerank_work * rerank_doc_tokens
    threshold_tokens = len(p3b_datasets) * threshold_dev_sample * rag_tokens
    p3b_test_count = len(p3b_datasets) * p3b_test_sample
    p3b_tokens = p3b_test_count * (
        rag_tokens + config.agent_max_tokens + rag_tokens
    )
    probes = 2000
    planned_input = int(
        generation_input
        + answer_queries * (rag_tokens + toc_answer_tokens)
        + answer_queries * config.agent_max_tokens
        + route_tokens
        + judge_tokens
        + rerank_tokens
        + threshold_tokens
        + p3b_tokens
        + probes
    )
    planned_output = int(
        generation_output
        + answer_queries * len(SYSTEMS) * 300
        + p3b_test_count * 2 * 500
        + 500
    )
    estimated_llm_input = planned_input - rerank_tokens
    prompt_cache_tokens = _prompt_cache_input_tokens(
        cache_dir,
        config.llm_model,
    )
    rerank_cache_tokens = _rerank_cache_input_tokens(
        config.rerank_cache_dir,
        config.rerank_model,
    )
    known_cached = prompt_cache_tokens + rerank_cache_tokens
    return {
        "model": config.llm_model,
        "generation_model": generation_model,
        "rerank_model": config.rerank_model,
        "same_model_for_answers_agent_judge": True,
        "cache_key_ignores_stream_transport": True,
        "average_chunk_tokens": average_chunk,
        "average_toc_tokens": average_toc,
        "estimated_generation_input_tokens": int(generation_input),
        "estimated_generation_output_tokens": int(generation_output),
        "estimated_rerank_input_tokens": int(rerank_tokens),
        "estimated_system_input_tokens": int(
            answer_queries * (rag_tokens + toc_answer_tokens)
            + answer_queries * config.agent_max_tokens
        ),
        "estimated_judge_input_tokens": int(judge_tokens),
        "estimated_p3b_check_tokens": int(
            threshold_tokens + p3b_tokens
        ),
        "estimated_input_tokens": planned_input,
        "estimated_output_tokens": planned_output,
        "estimated_total_tokens": planned_input + planned_output,
        "estimated_llm_input_tokens": estimated_llm_input,
        "estimated_llm_output_tokens": planned_output,
        "estimated_llm_tokens": estimated_llm_input + planned_output,
        "estimated_rerank_tokens": rerank_tokens,
        "prompt_cache_entries_by_model": prompt_cache_models(cache_dir),
        "known_cached_input_tokens": known_cached,
        "estimated_new_input_tokens": max(0, planned_input - known_cached),
        "estimate_is_conservative": True,
        "notes": [
            "S4 复用 S3 结果，LLM 系统估算只包含一次 Agent 预算",
            "结构评测不单列 S2 route_hybrid；Agent 仍可把 route 当工具调用",
            "生成按每本 T5 候选 target+3、T6 候选 target+1 及独立校验估算",
            "重排开发集同时估算 N=10 与 N=20，测试集按 N=20",
            "不调用 LLM、Embedding 或重排接口，不写报告产物",
        ],
    }


def _render_rerank_table(report: Mapping[str, Any]) -> List[str]:
    rerank = report["rerank"]
    lines = [
        "## D2 重排",
        "",
        "- 重排模型：%s" % report["rerank_probe"]["model"],
        "- 探测：%s" % (
            "成功" if report["rerank_probe"]["supported"] else "失败，已记录回退"
        ),
        "- 开发集选择：N=%s" % rerank["selected_candidates"],
        "",
        "| 方式 | 划分 | R@1 | R@3 | R@5 | MRR | nDCG@3 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name in (
        "hybrid",
        "hybrid_rerank_n10",
        "hybrid_rerank_n20",
    ):
        for split in ("dev", "test"):
            metrics = rerank["aggregate"].get(name, {}).get(split, {})
            if not metrics.get("count"):
                continue
            lines.append(
                "| %s | %s | %.4f | %.4f | %.4f | %.4f | %.4f |"
                % (
                    name,
                    split,
                    metrics["section"].get("recall@1", 0),
                    metrics["section"].get("recall@3", 0),
                    metrics["section"].get("recall@5", 0),
                    metrics.get("mrr@10", 0),
                    metrics.get("ndcg@3", 0),
                )
            )
    lines.extend(
        [
            "",
            "决策：%s" % rerank["decision"]["statement"],
            "",
            "| 划分 | 指标 | 差值 | 95% CI | A-only | B-only |",
            "|---|---|---:|---|---:|---:|",
        ]
    )
    for row in rerank["significance"]:
        lines.append(
            "| %s | %s | %.4f | [%.4f, %.4f] | %d | %d |"
            % (
                row["split"],
                row["metric"],
                row["diff"],
                row["ci95"][0],
                row["ci95"][1],
                row["left_only"],
                row["right_only"],
            )
        )
    lines.append("")
    return lines


def _run_rerank_only(
    datasets: Sequence[Mapping[str, Any]],
    *,
    backend: RetrievalBackend,
    gateway: ModelGateway,
    config: Config,
    db: str,
    output_dir: str,
    seed: int,
    bootstrap_iterations: int,
    dev_sample: int,
    test_sample: int,
    estimate: Mapping[str, Any],
    dry_run: bool,
) -> Dict[str, Any]:
    base = {
        "dry_run": dry_run,
        "only_rerank": True,
        "model": config.rerank_model,
        "sample": {"dev": dev_sample, "test": test_sample},
        "token_estimate": {
            "rerank_model": config.rerank_model,
            "estimated_rerank_tokens": estimate.get(
                "estimated_rerank_tokens",
                0,
            ),
        },
    }
    if dry_run:
        return base
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    probe = probe_rerank(
        gateway,
        cache_dir=config.rerank_cache_dir,
    )
    if not probe.get("supported"):
        raise RequestFailure(
            "qwen3-rerank 探测失败：%s" % probe.get("warning")
        )
    rerank = evaluate_reranking(
        datasets,
        backend=backend,
        gateway=gateway,
        config=config,
        db=db,
        seed=seed,
        bootstrap_iterations=bootstrap_iterations,
        dev_sample=dev_sample,
        test_sample=test_sample,
    )
    report = {
        "created_at": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "status": "complete",
        "dry_run": False,
        "only_rerank": True,
        "provenance": {
            "answer_model": None,
            "agent_model": None,
            "routing_model": None,
            "judge_model": None,
            "question_generation_model": None,
            "rerank_model": config.rerank_model,
        },
        "rerank_probe": probe,
        "token_estimate": base["token_estimate"],
        "sample": base["sample"],
        "rerank": rerank,
        "cost": _cost(gateway, started),
        # 重排单独评测没有系统作答行，因此没有导航定点检查。
        "navigation_checks": [],
    }
    lines = [
        "# P3d 重排单独评测",
        "",
        "- 状态：complete",
        "- 重排模型：%s" % config.rerank_model,
        "- 探测：成功；探测结果为真实 API 返回",
        "- 开发 / 测试：每本 %d / %d 题" % (dev_sample, test_sample),
        "- dry-run 重排估算：%s token"
        % base["token_estimate"]["estimated_rerank_tokens"],
        "- 只运行检索重排，不运行作答系统、Agent、判官或 P3b 单点检查。",
        "",
    ]
    lines.extend(_render_rerank_table(report))
    if report.get("rerank_secondary"):
        secondary = report["rerank_secondary"]
        lines.extend(
            [
                "### 次级重排结果（额度已耗尽）",
                "",
                "- 模型：%s" % secondary.get("model"),
                "- 真实结果 / 回退：%d / %d"
                % (
                    secondary.get("real_queries", 0),
                    secondary.get("fallback_queries", 0),
                ),
                "- 该模型不计入主表，仅用于说明额度耗尽前的旧结果。",
                "",
            ]
        )
    lines.extend(
        [
            "## 成本",
            "",
            "- 重排调用：%d；输入 token：%d；缓存命中：%d"
            % (
                report["cost"]["rerank_calls"],
                report["cost"]["rerank_input_tokens"],
                report["cost"]["rerank_cache_hits"],
            ),
            "- Embedding 调用：%d；耗时：%.1f 秒"
            % (
                report["cost"]["embedding_calls"],
                report["cost"]["elapsed_seconds"],
            ),
            "",
        ]
    )
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "failures.md").write_text(
        "# 重排失败说明\n\n"
        + (
            "无重排回退。"
            if sum(
                bool((row.get("rerank") or {}).get("fallback"))
                for row in rerank["rows"]
            )
            == 0
            else "存在重排回退，详见 report.json 的 warnings。"
        )
        + "\n",
        encoding="utf-8",
    )
    _write_per_query(out / "per_query.jsonl", rerank["rows"])
    _write_call_log(
        out / "llm_calls.jsonl",
        list(gateway.call_records),
    )
    return report


def _render_system_table(report: Mapping[str, Any]) -> List[str]:
    summary = report["structqa"]["summary"]
    lines = [
        "## D4 结构问答主表",
        "",
        "| 系统 | 模型 | 范围 | 题数 | 自动分 | 证据召回 | 判官分/2 | verified | forced finish | repaired finish | 平均步数 | 输入 token | P50 | P95 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for system in SYSTEMS:
        for scope in sorted(summary.get(system, {})):
            row = summary[system][scope]
            lines.append(
                "| %s | %s | %s | %d | %.4f | %.4f | %s | %.4f | %.4f | %.4f | %.2f | %d | %.1f | %.1f |"
                % (
                    system,
                    ", ".join(row.get("models") or []),
                    scope,
                    row["count"],
                    row["automatic_score"],
                    row["evidence_recall"],
                    (
                        "%.4f" % row["judge_score"]
                        if row.get("judge_score") is not None
                        else "—"
                    ),
                    row["verified_rate"],
                    row["forced_finish_rate"],
                    row["finish_repaired_rate"],
                    row["average_steps"],
                    row["input_tokens"],
                    row["p50_ms"],
                    row["p95_ms"],
                )
            )
    lines.extend(
        [
            "",
            "### 按题型",
            "",
            "| 系统 | 模型 | 范围 | 类型 | 题数 | 自动分 | 证据召回 | 判官分 | 专项指标 |",
            "|---|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for system in SYSTEMS:
        for scope in sorted(summary.get(system, {})):
            for qtype in ("T1", "T2", "T3", "T4", "T5", "T6"):
                row = summary[system][scope]["by_type"].get(qtype, {})
                if not row.get("count"):
                    continue
                detail = {}
                for key in (
                    "t1_f1",
                    "chapter_correct",
                    "page_exact",
                    "page_within_1",
                    "count_exact",
                    "node_correct",
                    "page_correct",
                ):
                    if key in row:
                        detail[key] = row[key]
                lines.append(
                    "| %s | %s | %s | %s | %d | %.4f | %.4f | %s | `%s` |"
                    % (
                        system,
                        ", ".join(row.get("models") or []),
                        scope,
                        qtype,
                        row["count"],
                        row["automatic_score"],
                        row["evidence_recall"],
                        (
                            "%.4f" % row["judge_score"]
                            if row.get("judge_score") is not None
                            else "—"
                        ),
                        json.dumps(detail, ensure_ascii=False),
                    )
                )
    lines.append("")
    return lines


def _render_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    *,
    include_book: bool = True,
) -> List[str]:
    lines = [
        "| 对比 | 范围 | 指标 | 差值 | 95% CI | A-only | B-only |",
        "|---|---|---|---:|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| %s | %s | %s | %.4f | [%.4f, %.4f] | %d | %d |"
            % (
                row["comparison"],
                row.get("book_id") if include_book else row.get("split"),
                row["metric"],
                row["diff"],
                row["ci95"][0],
                row["ci95"][1],
                row["left_only"],
                row["right_only"],
            )
        )
    lines.append("")
    return lines


def _select_failures(
    rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    result = []
    for system in SYSTEMS:
        candidates = [
            row for row in rows if row["system"] == system
        ]
        candidates.sort(
            key=lambda row: (
                float(row["automatic_score"]),
                int(row.get("judge_score") or 3),
                not bool(row["forced_finish"]),
                row["qid"],
            )
        )
        result.extend(candidates[:3])
    return result


def render_structqa_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# P3d 结构感知问答、重排与自适应策略评测",
        "",
        "- 状态：%s" % report["status"],
        "- 作答 / Agent / 判官模型：%s / %s / %s"
        % (
            report["provenance"]["answer_model"],
            report["provenance"]["agent_model"],
            report["provenance"]["judge_model"],
        ),
        "- T5/T6 生成与校验模型：%s"
        % report["provenance"]["question_generation_model"],
        "- 重排模型：%s" % report["rerank_probe"]["model"],
        "- 结构问答测试抽样：每本 %s 题；P3b 单点测试：每本 %s 题"
        % (report["sample"], report["p3b_test_sample"]),
        "- 预计新增输入 token：%s；实际 LLM 输入 token：%s"
        % (
            report["token_estimate"].get(
                "estimated_new_input_tokens",
                report["token_estimate"].get(
                    "estimated_input_tokens",
                    0,
                ),
            ),
            report["cost"]["llm_input_tokens"],
        ),
        "- LLM 记录调用 %d 次，失败 %d 次，失败率 %.4f"
        % (
            report.get("llm_failure_stats", {}).get("calls_recorded", 0),
            report.get("llm_failure_stats", {}).get("failed_attempts", 0),
            report.get("llm_failure_stats", {}).get("failure_rate", 0),
        ),
        "- 所有作答、Agent、路由和判官使用同一模型；重排是独立检索模型。",
        "- 流式传输：%s；PromptCache 键只含模型和消息，不含 stream 开关。"
        % (
            "是"
            if report.get("llm_stream") is True
            or str(report.get("llm_stream")).lower() == "true"
            else "否"
        ),
        "- 系统：S1、S1-toc、S3、S4；%s"
        % " ".join(
            "%s 未运行：%s" % (item["system"], item["reason"])
            for item in report["provenance"]["dropped_systems"]
        ),
        "",
        "## 数据集",
        "",
    ]
    for dataset in report["datasets"]:
        lines.append(
            "- %s：%d 题，生成器 %s，dev/test=%d/%d，index_fingerprint=%s"
            % (
                dataset["book_id"],
                dataset["questions"],
                dataset["generator"],
                dataset["split_counts"].get("dev", 0),
                dataset["split_counts"].get("test", 0),
                dataset["index_fingerprint"],
            )
        )
    lines.extend(
        [
            "",
            "## 摘要结论",
            "",
            "重排：%s" % report["rerank"]["decision"]["statement"],
        ]
    )
    for system in SYSTEMS:
        row = report["structqa"]["summary"].get(system, {}).get("combined")
        if row:
            lines.append(
                "%s 自动分 %.4f，证据召回 %.4f，判官分 %s/2。"
                % (
                    system,
                    row["automatic_score"],
                    row["evidence_recall"],
                    (
                        "%.4f" % row["judge_score"]
                        if row.get("judge_score") is not None
                        else "—"
                    ),
                )
            )
    p3b_summary = report["p3b"]["summary"]
    s1 = p3b_summary.get("S1", {}).get("combined", {})
    s4 = p3b_summary.get("S4", {}).get("combined", {})
    lines.append(
        "P3b 单点检查：S1 证据命中 %.4f，S4 %.4f，S4 升级率 %.4f。"
        % (
            s1.get("evidence_hit", 0),
            s4.get("evidence_hit", 0),
            s4.get("upgrade_rate", 0),
        )
    )
    lines.append("")
    if report.get("agentfix"):
        lines.extend(
            [
                "## Agent 输出契约修复与重跑",
                "",
                "Run 1 的 JSON 动作提示未提供参数 schema，且 finish 只接受严格字段；"
                "run 2 补齐 schema、容错 finish、TOC 引用和 search 参数别名。"
                "S1、S1-toc、重排与 P3b-S1 保持 run 1 原值。",
                "",
                "| 系统 | 指标 | run 1 | run 2 |",
                "|---|---|---:|---:|",
            ]
        )
        for row in report["agentfix"]["comparison"]:
            lines.append(
                "| %s | %s | %.4f | %.4f |"
                % (
                    row["system"],
                    row["metric"],
                    row["run1"],
                    row["run2"],
                )
            )
        lines.append("")
    if report.get("navigation_checks"):
        lines.extend(
            [
                "### TOC 导航定点检查",
                "",
                "| qid | 系统 | 自动分 | 证据召回 | answerable | steps | forced | trace |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in report["navigation_checks"]:
            lines.append(
                "| %s | %s | %.4f | %.4f | %s | %d | %s | %s |"
                % (
                    row["qid"],
                    row["system"],
                    float(row["automatic_score"] or 0),
                    float(row["evidence_recall"] or 0),
                    row["answerable"],
                    int(row["steps"] or 0),
                    row["forced_finish"],
                    row["trace_path"],
                )
            )
        lines.append("")
    if report.get("postfix_comparison"):
        lines.extend(
            [
                "### 与上一版 post-fix 结果比较",
                "",
                "| 系统 | 指标 | 上一版 | 本轮 | 差值 |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for row in report["postfix_comparison"]:
            lines.append(
                "| %s | %s | %.4f | %.4f | %+.4f |"
                % (
                    row["system"],
                    row["metric"],
                    row["previous"],
                    row["current"],
                    row["current"] - row["previous"],
                )
            )
        lines.append("")
    if report.get("reference_rescored"):
        lines.extend(
            [
                "### 固定评分器重算的 run-1 参考线",
                "",
                "| 系统 | 模型 | 范围 | n | 自动分 | 证据召回 |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for system in ("S1", "S1-toc"):
            for scope in sorted(
                report["reference_rescored"]["summary"].get(system, {})
            ):
                row = report["reference_rescored"]["summary"][system][scope]
                lines.append(
                    "| %s | %s | %s | %d | %.4f | %.4f |"
                    % (
                        system,
                        ", ".join(row.get("models") or []),
                        scope,
                        row["count"],
                        row["automatic_score"],
                        row["evidence_recall"],
                    )
                )
        lines.append("")
    lines.extend(_render_rerank_table(report))
    if report.get("rerank_secondary"):
        secondary = report["rerank_secondary"]
        lines.extend(
            [
                "### 次级重排结果（额度已耗尽）",
                "",
                "- 模型：%s" % secondary.get("model"),
                "- 真实结果 / 回退：%d / %d"
                % (
                    secondary.get("real_queries", 0),
                    secondary.get("fallback_queries", 0),
                ),
                "- 该模型不计入主表，仅用于说明额度耗尽前的旧结果。",
                "",
            ]
        )
    lines.extend(_render_system_table(report))
    lines.extend(["## 配对 bootstrap", ""])
    lines.extend(
        _render_bootstrap(
            report["structqa"]["significance"],
            include_book=True,
        )
    )
    lines.extend(
        [
            "## P3b 单点问题无退化检查",
            "",
            "| 系统 | 模型 | 范围 | 题数 | 证据命中 | answerable | 升级率 | 规则直走率 | 平均步数 | P50 | P95 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for system in ("S1", "S4"):
        for scope in sorted(p3b_summary.get(system, {})):
            row = p3b_summary[system][scope]
            lines.append(
                "| %s | %s | %s | %d | %.4f | %.4f | %.4f | %.4f | %.2f | %.1f | %.1f |"
                % (
                    system,
                    ", ".join(row.get("models") or []),
                    scope,
                    row["count"],
                    row["evidence_hit"],
                    row["answerable_rate"],
                    row["upgrade_rate"],
                    row["rule_rate"],
                    row["average_steps"],
                    row["p50_ms"],
                    row["p95_ms"],
                )
            )
    lines.extend(
        [
            "",
            "阈值选择：`%s`，方法：%s"
            % (
                report["p3b"]["threshold_selection"]["selected_threshold"],
                report["p3b"]["threshold_selection"]["method"],
            ),
            "",
        ]
    )
    lines.extend(_render_bootstrap(report["p3b"]["significance"]))
    lines.extend(
        [
            "## 成本",
            "",
            "- LLM 调用：%d；输入 token：%d；输出 token：%d"
            % (
                report["cost"]["llm_calls"],
                report["cost"]["llm_input_tokens"],
                report["cost"]["llm_output_tokens"],
            ),
            "- 重排调用：%d；输入 token：%d；缓存命中：%d"
            % (
                report["cost"]["rerank_calls"],
                report["cost"]["rerank_input_tokens"],
                report["cost"]["rerank_cache_hits"],
            ),
            "- Embedding 调用：%d；Embedding token：%d；耗时：%.1f 秒"
            % (
                report["cost"]["embedding_calls"],
                report["cost"]["embedding_tokens"],
                report["cost"]["elapsed_seconds"],
            ),
            "",
            "## 典型失败",
            "",
        ]
    )
    for row in report["failures"]:
        lines.append(
            "- %s · %s · %s：自动分 %.4f，判官 %s，trace：%s"
            % (
                row["system"],
                row["qid"],
                row["question"]["text"],
                row["automatic_score"],
                row.get("judge_score"),
                row["trace_path"],
            )
        )
    lines.extend(
        [
            "",
            "## 与预期不符或需要谨慎解释",
            "",
        ]
    )
    unexpected = report.get("unexpected") or [
        "未发现需要在报告生成阶段自动标记的异常。"
    ]
    lines.extend("- %s" % item for item in unexpected)
    lines.extend(
        [
            "",
            "## 局限",
            "",
            "- T1-T4 是规则金标，但题面仍可能对某些模型过度简单或过度依赖目录格式。",
            "- T5/T6 由 LLM 生成和校验，可能保留正文措辞或产生生成偏差。",
            "- 判官与作答同模型，存在自我偏好；证据召回和引用校验是独立补充指标。",
            "- 两本书和有限抽样不能代表所有教材、扫描件或长文档。",
            "",
        ]
    )
    return "\n".join(lines)


def render_structqa_failures(
    failures: Sequence[Mapping[str, Any]],
) -> str:
    lines = [
        "# P3d 典型失败",
        "",
        "每个系统保留三个最低自动分、低判官分或强制结束样例。",
        "",
    ]
    for row in failures:
        lines.extend(
            [
                "## %s · %s · %s"
                % (row["system"], row["book_id"], row["qid"]),
                "",
                "- 问题：%s" % row["question"]["text"],
                "- 自动分：%s；判官分：%s；证据召回：%s"
                % (
                    row["automatic_score"],
                    row.get("judge_score"),
                    row["scores"].get("evidence_recall"),
                ),
                "- route_decision：%s；原因：%s"
                % (
                    row.get("route_decision"),
                    row.get("route_reason"),
                ),
                "- trace：%s" % row["trace_path"],
                "- 答案：%s" % row["result"].get("answer"),
                "",
            ]
        )
    return "\n".join(lines)


def _cost(gateway: ModelGateway, started: float) -> Dict[str, Any]:
    input_tokens = 0
    output_tokens = 0
    embedding_tokens = 0
    rerank_tokens = 0
    rerank_cache_hits = 0
    for record in gateway.call_records:
        usage = record.get("usage") or {}
        channel = record.get("channel")
        if channel == "embedding":
            embedding_tokens += int(usage.get("total_tokens") or 0)
        elif channel == "rerank":
            rerank_tokens += int(
                usage.get("total_tokens")
                or usage.get("input_tokens")
                or usage.get("prompt_tokens")
                or 0
            )
            rerank_cache_hits += bool(record.get("cache_hit"))
        else:
            input_tokens += int(
                usage.get("prompt_tokens")
                or usage.get("input_tokens")
                or 0
            )
            output_tokens += int(
                usage.get("completion_tokens")
                or usage.get("output_tokens")
                or 0
            )
    return {
        "llm_calls": int(gateway.calls.get("llm", 0)),
        "llm_input_tokens": input_tokens,
        "llm_output_tokens": output_tokens,
        "rerank_calls": int(gateway.calls.get("rerank", 0)),
        "rerank_input_tokens": rerank_tokens,
        "rerank_cache_hits": rerank_cache_hits,
        "embedding_calls": int(gateway.calls.get("embedding", 0)),
        "embedding_tokens": embedding_tokens,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }


def _unexpected_findings(report: Mapping[str, Any]) -> List[str]:
    findings = []
    rerank = report["rerank"]["decision"]
    if not rerank["improved"]:
        findings.append(
            "重排没有达到默认模式切换阈值；hybrid_rerank 仅作为可选项保留。"
        )
    summary = report["structqa"]["summary"]
    combined = {
        system: summary.get(system, {}).get("combined", {})
        for system in SYSTEMS
    }
    ordered = sorted(
        (
            row.get("automatic_score", 0),
            system,
        )
        for system, row in combined.items()
    )
    if ordered:
        findings.append(
            "结构问答自动分最高的是 %s（%.4f）；不能把其余系统一概描述为无效。"
            % (ordered[-1][1], ordered[-1][0])
        )
    s1 = report["p3b"]["summary"].get("S1", {}).get("combined", {})
    s4 = report["p3b"]["summary"].get("S4", {}).get("combined", {})
    diff = float(s4.get("evidence_hit", 0)) - float(
        s1.get("evidence_hit", 0)
    )
    if diff < 0:
        findings.append(
            "S4 在 P3b 单点测试上证据命中相对 S1 下降 %.4f。" % abs(diff)
        )
    return findings


def _navigation_checks(
    rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    result = []
    for qid in ("physics-1:q0007", "physics-1:q0021"):
        for system in ("S3", "S4"):
            row = next(
                (
                    item
                    for item in rows
                    if item.get("qid") == qid
                    and item.get("system") == system
                ),
                None,
            )
            if row is None:
                continue
            result.append(
                {
                    "qid": qid,
                    "system": system,
                    "automatic_score": row.get("automatic_score"),
                    "evidence_recall": (
                        row.get("scores") or {}
                    ).get("evidence_recall"),
                    "answerable": bool(row.get("answerable")),
                    "steps": row.get("steps"),
                    "forced_finish": bool(row.get("forced_finish")),
                    "answer": row.get("result", {}).get("answer"),
                    "trace_path": row.get("trace_path"),
                }
            )
    return result


def _write_partial(
    output_dir: str,
    *,
    stage: str,
    reason: str,
    estimate: Mapping[str, Any],
    calls: Sequence[Mapping[str, Any]],
) -> str:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "partial": True,
        "stage": stage,
        "reason": reason,
        "token_estimate": dict(estimate),
        "remaining": [
            "恢复模型额度后重跑完整 P3d 评测",
            "重跑时复用成功缓存，不删除既有产物",
        ],
        "llm_calls": list(calls),
    }
    if stage == "agentfix":
        payload["agentfix_note"] = (
            "Run 1 的 JSON 动作提示未提供参数 schema，且 finish 只接受严格"
            "字段；修复已在代码和离线测试中完成，但本次实时重跑因 HTTP 403 "
            "额度耗尽停止。S1、S1-toc、重排和 P3b-S1 仍以 run 1 为准。"
        )
    (out / "report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(
        "\n".join(
            [
                "# PARTIAL：P3d 评测未完成",
                "",
                "- 中止阶段：%s" % stage,
                "- 原因：%s" % reason,
                "- 预计新增输入 token：%s"
                % (
                    estimate.get("estimated_new_input_tokens")
                    or estimate.get("estimated_input_tokens")
                    or 0
                ),
                *(
                    [
                        "",
                        payload["agentfix_note"],
                    ]
                    if stage == "agentfix"
                    else []
                ),
                "",
                "本文件不提供主表或结论；成功缓存已保留。",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (out / "per_query.jsonl").write_text("", encoding="utf-8")
    (out / "failures.md").write_text(
        "# PARTIAL\n\n评测在额度错误后停止，没有生成失败样例结论。\n",
        encoding="utf-8",
    )
    _write_call_log(out / "llm_calls.jsonl", calls)
    return str(out / "report.md")


def run_structqa_evaluation(
    structqa_datasets: Sequence[Mapping[str, Any]],
    p3b_datasets: Sequence[Mapping[str, Any]],
    *,
    backend: RetrievalBackend,
    gateway: ModelGateway,
    config: Config,
    db: str,
    output_dir: str,
    cache_dir: str,
    sample: int,
    workers: int,
    seed: int,
    bootstrap_iterations: int,
    rerank_dev_sample: int,
    rerank_test_sample: int,
    threshold_dev_sample: int,
    p3b_test_sample: int,
    dry_run: bool,
    generation_model: str,
    only_rerank: bool = False,
    only_s3_s4: bool = False,
    baseline_report: Optional[Mapping[str, Any]] = None,
    skip_rerank: bool = False,
) -> Dict[str, Any]:
    started = time.monotonic()
    if only_s3_s4:
        if baseline_report is None:
            raise ValueError("--only-s3-s4 需要 --baseline-report")
        return run_agent_fix_evaluation(
            structqa_datasets,
            p3b_datasets,
            baseline_report,
            backend=backend,
            gateway=gateway,
            config=config,
            db=db,
            output_dir=output_dir,
            cache_dir=cache_dir,
            sample=sample,
            p3b_test_sample=p3b_test_sample,
            workers=workers,
            seed=seed,
            bootstrap_iterations=bootstrap_iterations,
            dry_run=dry_run,
        )
    estimate = (
        estimate_tocnav_run_tokens(baseline_report)
        if skip_rerank
        else estimate_p3d_tokens(
            structqa_datasets=structqa_datasets,
            p3b_datasets=p3b_datasets,
            backend=backend,
            config=config,
            generation_model=generation_model,
            cache_dir=cache_dir,
            sample=sample,
            rerank_dev_sample=rerank_dev_sample,
            rerank_test_sample=rerank_test_sample,
            threshold_dev_sample=threshold_dev_sample,
            p3b_test_sample=p3b_test_sample,
        )
    )
    if only_rerank:
        return _run_rerank_only(
            p3b_datasets,
            backend=backend,
            gateway=gateway,
            config=config,
            db=db,
            output_dir=output_dir,
            seed=seed,
            bootstrap_iterations=bootstrap_iterations,
            dev_sample=rerank_dev_sample,
            test_sample=rerank_test_sample,
            estimate=estimate,
            dry_run=dry_run,
        )
    if dry_run:
        return {
            "dry_run": True,
            "model": config.llm_model,
            "generation_model": generation_model,
            "rerank_model": config.rerank_model,
            "sample": sample,
            "p3b_test_sample": p3b_test_sample,
            "token_estimate": estimate,
            "skip_rerank": skip_rerank,
        }
    for dataset in structqa_datasets:
        if not dataset.get("questions"):
            raise ValueError("结构问答数据集为空：%s" % dataset.get("book_id"))
        if (dataset.get("stats") or {}).get("incomplete"):
            raise ValueError(
                "结构问答数据集不完整：%s；%s"
                % (
                    dataset.get("book_id"),
                    (dataset.get("stats") or {}).get("incomplete_reason"),
                )
            )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    stage = "probe"
    try:
        if not gateway.llm_available:
            raise QuotaExceeded("模型不可用或额度耗尽")
        rerank_probe = (
            {
                "model": config.rerank_model,
                "supported": True,
                "skipped": True,
                "reason": "--skip-rerank",
            }
            if skip_rerank
            else probe_rerank(
                gateway,
                cache_dir=config.rerank_cache_dir,
            )
        )
        streaming_transport = (
            config.llm_stream is True
            or str(config.llm_stream).lower() == "true"
        )
        tools_probe = (
            {
                "native_tools_supported": False,
                "skipped": True,
                "reason": (
                    "流式传输模式统一使用 JSON 动作协议，"
                    "避免非流式 native tools 长请求"
                ),
            }
            if streaming_transport or config.agent_protocol == "json"
            else probe_native_tools(gateway)
        )
        stage = "rerank"
        if skip_rerank:
            rerank = copy.deepcopy(
                (baseline_report or {}).get("rerank") or {
                    "rows": [],
                    "aggregate": {},
                    "significance": [],
                    "decision": {
                        "statement": "本轮跳过重排，沿用上一轮结论。",
                        "default_mode": config.retrieval_default_mode,
                    },
                }
            )
            rerank_skipped = True
        else:
            rerank = evaluate_reranking(
                p3b_datasets,
                backend=backend,
                gateway=gateway,
                config=config,
                db=db,
                seed=seed,
                bootstrap_iterations=bootstrap_iterations,
                dev_sample=rerank_dev_sample,
                test_sample=rerank_test_sample,
            )
            rerank_skipped = False
        stage = "structqa"
        structqa = evaluate_structqa_systems(
            structqa_datasets,
            backend=backend,
            gateway=gateway,
            config=config,
            db=db,
            cache_dir=cache_dir,
            output_dir=str(out),
            sample=sample,
            workers=workers,
            seed=seed,
            bootstrap_iterations=bootstrap_iterations,
        )
        failure_stats = _llm_failure_stats(gateway)
        if failure_stats["failure_rate"] > 0.10:
            raise RequestFailure(
                "LLM 传输失败率 %.4f 超过 10%%（%d/%d）"
                % (
                    failure_stats["failure_rate"],
                    failure_stats["failed_attempts"],
                    failure_stats["calls_recorded"],
                )
            )
        stage = "p3b"
        p3b = evaluate_p3b_single_point(
            p3b_datasets,
            backend=backend,
            gateway=gateway,
            config=config,
            db=db,
            cache_dir=cache_dir,
            output_dir=str(out),
            threshold_dev_sample=(
                0 if skip_rerank else threshold_dev_sample
            ),
            test_sample=p3b_test_sample,
            workers=workers,
            seed=seed,
            bootstrap_iterations=bootstrap_iterations,
        )
        failure_stats = _llm_failure_stats(gateway)
        if failure_stats["failure_rate"] > 0.10:
            raise RequestFailure(
                "LLM 传输失败率 %.4f 超过 10%%（%d/%d）"
                % (
                    failure_stats["failure_rate"],
                    failure_stats["failed_attempts"],
                    failure_stats["calls_recorded"],
                )
            )
    except Exception as exc:
        if (
            gateway.quota_exhausted
            or isinstance(exc, (QuotaExceeded, RequestFailure))
        ):
            path = _write_partial(
                output_dir,
                stage=stage,
                reason=str(exc),
                estimate=estimate,
                calls=gateway.call_records,
            )
            raise QuotaExceeded("%s；PARTIAL=%s" % (exc, path))
        raise
    rows = structqa["rows"]
    failures = _select_failures(rows)
    dataset_info = []
    for dataset in structqa_datasets:
        stats = dataset.get("stats") or {}
        dataset_info.append(
            {
                "book_id": dataset["book_id"],
                "questions": len(dataset.get("questions") or []),
                "generator": dataset.get("generator"),
                "generation_model": dataset.get("generation_model"),
                "validation_model": dataset.get("validation_model"),
                "index_fingerprint": dataset.get("index_fingerprint"),
                "type_counts": stats.get("type_counts") or {},
                "split_counts": stats.get("split_counts") or {},
                "dropped": {
                    "template": stats.get("template_dropped") or {},
                    "llm": stats.get("llm_dropped") or {},
                },
            }
        )
    report = {
        "created_at": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "status": "complete",
        "provenance": {
            "answer_model": config.llm_model,
            "agent_model": config.llm_model,
            "routing_model": config.llm_model,
            "judge_model": config.llm_model,
            "question_generation_model": generation_model,
            "dropped_systems": list(DROPPED_SYSTEMS),
        },
        "sample": sample,
        "p3b_test_sample": p3b_test_sample,
        "llm_stream": config.llm_stream,
        "llm_timeout_seconds": config.llm_timeout,
        "llm_failure_stats": _llm_failure_stats(gateway),
        "token_estimate": estimate,
        "skip_rerank": skip_rerank,
        "rerank_skipped": rerank_skipped,
        "rerank_reused_from": (
            "baseline report" if skip_rerank else None
        ),
        "rerank_probe": rerank_probe,
        "tools_probe": tools_probe,
        "datasets": dataset_info,
        "rerank": rerank,
        "structqa": structqa,
        "p3b": p3b,
        "reference_rescored": (
            rescore_reference_s1_rows(baseline_report)
            if baseline_report is not None
            else None
        ),
        "failures": failures,
        "cost": _cost(gateway, started),
    }
    report["unexpected"] = _unexpected_findings(report)
    (out / "report.md").write_text(
        render_structqa_report(report),
        encoding="utf-8",
    )
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_per_query(
        out / "per_query.jsonl",
        (
            list(rerank["rows"])
            + list(structqa["rows"])
            + list(p3b["dev_rows"])
            + list(p3b["test_rows"])
        ),
    )
    cached_records = [
        record
        for record in structqa.get("cached_records") or []
        if record.get("cache_hit")
    ]
    _write_call_log(
        out / "llm_calls.jsonl",
        list(gateway.call_records) + cached_records,
    )
    (out / "failures.md").write_text(
        render_structqa_failures(failures),
        encoding="utf-8",
    )
    return report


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
            "llm_timeout": getattr(args, "llm_timeout", None),
            "llm_max_retries": getattr(args, "llm_max_retries", None),
            "agent_protocol": getattr(args, "agent_protocol", None),
            "rerank_model": getattr(args, "rerank_model", None),
            "rerank_candidates": getattr(args, "candidates", None),
            "rerank_cache_dir": getattr(args, "rerank_cache_dir", None),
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


def structqa_eval_main(argv: Optional[Sequence[str]] = None) -> int:
    """Run ``pdfbookparser eval structqa``."""
    parser = argparse.ArgumentParser(
        prog="pdfbookparser eval structqa",
        description="P3d 结构问答、重排和自适应策略评测",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    gen = subparsers.add_parser("gen")
    gen.add_argument(
        "--book-id",
        action="append",
        default=["physics-1", "shiji-selected"],
    )
    gen.add_argument("--p3b-dataset", nargs="+", default=list(DEFAULT_P3B_DATASETS))
    gen.add_argument("--out-dir", default=DEFAULT_STRUCTQA_DIR)
    gen.add_argument("--deterministic-only", action="store_true")
    gen.add_argument("--seed", type=int, default=20261209)
    gen.add_argument("--max-concurrency", type=int, default=4)
    gen.add_argument(
        "--cache-dir",
        default=os.path.join(DEFAULT_STRUCTQA_DIR, "cache"),
    )
    gen.add_argument("--rerank-cache-dir")
    gen.add_argument("--backend", choices=["es", "sqlite"], default="es")
    gen.add_argument("--db", default="output/index/library.db")
    gen.add_argument("--config")
    gen.add_argument("--llm-model")
    gen.add_argument("--generation-model")
    gen.add_argument("--llm-stream", choices=["auto", "true", "false"])
    gen.add_argument("--llm-timeout", type=float)
    gen.add_argument("--llm-max-retries", type=int)
    gen.add_argument(
        "--agent-protocol",
        choices=["auto", "tools", "json"],
    )
    _add_es_args(gen)

    review = subparsers.add_parser("review")
    review.add_argument("--dataset", required=True)
    review.add_argument("--sample", type=int)

    run = subparsers.add_parser("run")
    run.add_argument("--dataset", nargs="+", required=True)
    run.add_argument("--p3b-dataset", nargs="+", required=True)
    run.add_argument("--sample", type=int, default=12)
    run.add_argument("--p3b-test-sample", type=int, default=6)
    run.add_argument("--threshold-dev-sample", type=int, default=1)
    run.add_argument("--rerank-dev-sample", type=int, default=20)
    run.add_argument("--rerank-test-sample", type=int, default=20)
    run.add_argument("--max-concurrency", type=int, default=4)
    run.add_argument("--bootstrap-iterations", type=int, default=2000)
    run.add_argument("--seed", type=int, default=20261209)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--only-rerank", action="store_true")
    run.add_argument("--only-s3-s4", action="store_true")
    run.add_argument("--baseline-report")
    run.add_argument("--skip-rerank", action="store_true")
    run.add_argument("--rerank-model")
    run.add_argument("--candidates", type=int)
    run.add_argument(
        "--cache-dir",
        default=os.path.join(DEFAULT_STRUCTQA_DIR, "cache"),
    )
    run.add_argument("--rerank-cache-dir")
    run.add_argument("--backend", choices=["es", "sqlite"], default="es")
    run.add_argument("--db", default="output/index/library.db")
    run.add_argument("--config")
    run.add_argument("--llm-model")
    run.add_argument("--generation-model")
    run.add_argument("--llm-stream", choices=["auto", "true", "false"])
    run.add_argument("--llm-timeout", type=float)
    run.add_argument("--llm-max-retries", type=int)
    run.add_argument(
        "--agent-protocol",
        choices=["auto", "tools", "json"],
    )
    run.add_argument(
        "--out",
        default=os.path.join(
            DEFAULT_STRUCTQA_DIR,
            "reports",
            datetime.datetime.now().strftime("%Y%m%d") + "-p3d",
        ),
    )
    _add_es_args(run)
    args = parser.parse_args(list(argv) if argv is not None else None)
    backend = None
    try:
        if args.command == "review":
            from .retrieval.structqa import render_structqa_review

            dataset = json.loads(
                Path(args.dataset).read_text(encoding="utf-8")
            )
            markdown = render_structqa_review(
                dataset,
                sample=args.sample,
            )
            path = str(Path(args.dataset).with_suffix(".review.md"))
            Path(path).write_text(markdown, encoding="utf-8")
            print(path)
            return 0
        config = _config(args)
        gateway = ModelGateway(config)
        selection = select_backend(
            args.backend,
            args.db,
            config=config,
            explicit=True,
            create=False,
        )
        backend = selection.backend
        p3b_datasets = [
            json.loads(Path(path).read_text(encoding="utf-8"))
            for path in args.p3b_dataset
        ]
        p3b_by_book = {
            str(dataset["book_id"]): dataset for dataset in p3b_datasets
        }
        if args.command == "gen":
            cache = PromptCache(
                args.cache_dir,
                gateway,
            )
            summaries = []
            for book_id in args.book_id:
                source = p3b_by_book.get(book_id)
                if source is None:
                    raise ValueError("缺少 %s 的 P3b 数据集" % book_id)
                out_path = os.path.join(args.out_dir, book_id + ".qa.json")
                dataset, stats = generate_structqa_dataset(
                    backend,
                    book_id=book_id,
                    p3b_questions=source.get("questions") or [],
                    gateway=gateway,
                    config=config,
                    cache=cache,
                    seed=args.seed,
                    out_path=out_path,
                    max_concurrency=max(1, args.max_concurrency),
                    deterministic_only=args.deterministic_only,
                    generation_model=(
                        args.generation_model or config.llm_model
                    ),
                )
                summaries.append(
                    {
                        "book_id": book_id,
                        "path": out_path,
                        **stats,
                    }
                )
                if not args.deterministic_only and stats.get("incomplete"):
                    raise QuotaExceeded(
                        "%s 的 T5/T6 有效题不足 6；数据集已保留为 incomplete"
                        % book_id
                    )
            if gateway.quota_exhausted:
                raise QuotaExceeded("结构问答生成期间检测到额度耗尽")
            print(json.dumps({"datasets": summaries}, ensure_ascii=False, indent=2))
            return 0
        structqa_datasets = [
            json.loads(Path(path).read_text(encoding="utf-8"))
            for path in args.dataset
        ]
        baseline_report = (
            json.loads(Path(args.baseline_report).read_text(encoding="utf-8"))
            if args.baseline_report
            else None
        )
        report = run_structqa_evaluation(
            structqa_datasets,
            p3b_datasets,
            backend=backend,
            gateway=gateway,
            config=config,
            db=args.db,
            output_dir=args.out,
            cache_dir=args.cache_dir,
            sample=max(1, args.sample),
            workers=max(1, args.max_concurrency),
            seed=args.seed,
            bootstrap_iterations=max(1, args.bootstrap_iterations),
            rerank_dev_sample=max(0, args.rerank_dev_sample),
            rerank_test_sample=max(0, args.rerank_test_sample),
            threshold_dev_sample=max(0, args.threshold_dev_sample),
            p3b_test_sample=max(0, args.p3b_test_sample),
            dry_run=args.dry_run,
            generation_model=(
                args.generation_model
                or next(
                    (
                        str(dataset.get("generation_model"))
                        for dataset in structqa_datasets
                        if dataset.get("generation_model")
                    ),
                    config.llm_model,
                )
            ),
            only_rerank=args.only_rerank,
            only_s3_s4=args.only_s3_s4,
            baseline_report=baseline_report,
            skip_rerank=args.skip_rerank,
        )
        if report.get("dry_run"):
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(
                json.dumps(
                    {
                        "report": os.path.join(args.out, "report.md"),
                        "sample": report["sample"],
                        "token_estimate": report["token_estimate"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        return 0
    except Exception as exc:
        print("P3d 结构评测失败: %s" % exc, file=sys.stderr)
        return 1
    finally:
        if backend is not None and hasattr(backend, "close"):
            backend.close()
