"""P3c route and retrieval-agent evaluation."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .config import Config
from .llm import ModelGateway
from .retrieval.agent import TOOLS, RetrievalAgent, verify_citation
from .retrieval.backend import RetrievalBackend, select_backend
from .retrieval.router import route
from .retrieval.search import SearchOptions, search
from .retrieval_evaluation import (
    PromptCache,
    aggregate_metrics,
    bootstrap_pair,
    evaluate_rankings,
    stable_split,
)

DEFAULT_DATASETS = (
    "output/eval/retrieval/physics-1.qa.json",
    "output/eval/retrieval/shiji-selected.qa.json",
)
DEFAULT_OUTPUT = "output/eval/agent"


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def stable_sample(
    questions: Sequence[Mapping[str, Any]],
    count: int,
) -> List[Dict[str, Any]]:
    """Deterministically sample test-split questions by qid hash."""
    selected = [
        dict(question)
        for question in questions
        if stable_split(
            str((question.get("gold") or {}).get("chunk_id") or "")
        )
        == "test"
    ]
    selected.sort(key=lambda item: _sha256(str(item.get("qid") or "")))
    return selected[: max(0, count)]


def estimate_calls(question_count: int, sample_per_book: int) -> Dict[str, int]:
    """Upper-bound LLM calls for the fixed P3c protocol."""
    sampled = sample_per_book * 2
    estimate = {
        "route_evaluation": question_count * 4,
        "single_rag": sampled,
        "route_rag": sampled,
        "agent_maximum": sampled * 6,
        "judge": sampled,
        "cross_book_refusal_maximum": sampled * 7,
        "native_tools_probe": 1,
    }
    estimate["total"] = sum(
        value for key, value in estimate.items() if key != "total"
    )
    return estimate


def _hierarchy(backend: RetrievalBackend, book_id: str) -> Dict[str, Dict[str, Any]]:
    return backend.get_all_nodes([book_id])


def _ancestors(
    node_id: str,
    hierarchy: Mapping[str, Mapping[str, Any]],
) -> set:
    result = set()
    current = node_id
    while current and current not in result:
        result.add(current)
        current = str(
            hierarchy.get(current, {}).get("parent_id") or ""
        )
    return result


def route_accuracy(
    route_result: Mapping[str, Any],
    gold_node_id: str,
    hierarchy: Mapping[str, Mapping[str, Any]],
) -> Dict[str, bool]:
    selected = [
        str(node.get("node_id") or "")
        for node in route_result.get("nodes") or []
        if isinstance(node, dict)
    ]
    valid = _ancestors(gold_node_id, hierarchy)
    return {
        "route_hit@1": any(node in valid for node in selected[:1]),
        "route_hit@3": any(node in valid for node in selected[:3]),
        "route_hit@5": any(node in valid for node in selected[:5]),
    }


def _metric_row(
    *,
    mode: str,
    book_id: str,
    split: str,
    qid: str,
    question: Mapping[str, Any],
    result: Mapping[str, Any],
    hierarchy: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    metrics = evaluate_rankings(
        question,
        result.get("hits") or [],
        hierarchy=hierarchy,
    )
    route = result.get("route") or {}
    route_hits = route_accuracy(
        route,
        str(question["gold"]["node_id"]),
        hierarchy,
    )
    return {
        "mode": mode,
        "book_id": book_id,
        "split": split,
        "qid": qid,
        "type": question.get("type"),
        "overlap": question.get("overlap"),
        "metrics": metrics,
        "route": route,
        "route_hits": route_hits,
        "mode_resolved": result.get("mode_resolved"),
        "took_ms": float(result.get("took_ms") or 0.0),
    }


def evaluate_route_retrieval(
    datasets: Sequence[Mapping[str, Any]],
    *,
    backend: RetrievalBackend,
    gateway: Any,
    bootstrap_iterations: int,
    seed: int,
    route_workers: int = 4,
) -> Dict[str, Any]:
    """Evaluate hybrid and routed retrieval on the fixed dev/test split."""
    rows = []
    prefetch = {}
    for dataset in datasets:
        book_id = str(dataset["book_id"])
        for question in dataset.get("questions") or []:
            if question.get("status") == "rejected":
                continue
            for k in (3, 5):
                prefetch[
                    (book_id, question["text"], k)
                ] = question["text"]
    if len(prefetch) > 1 and route_workers > 1:
        with ThreadPoolExecutor(max_workers=route_workers) as executor:
            list(
                executor.map(
                    lambda item: route(
                        item[1],
                        item[0][0],
                        backend=backend,
                        gateway=gateway,
                        config=gateway.config,
                        k=item[0][2],
                    ),
                    prefetch.items(),
                )
            )
            if not gateway.llm_available:
                raise RuntimeError(
                    "目录路由期间模型不可用或额度耗尽；"
                    "成功缓存已保留，请恢复额度后重跑"
                )
    for dataset in datasets:
        book_id = str(dataset["book_id"])
        hierarchy = _hierarchy(backend, book_id)
        questions = [
            question
            for question in dataset.get("questions") or []
            if question.get("status") != "rejected"
        ]
        settings = [
            ("hybrid", SearchOptions(route_k=3)),
            ("route_only_k3", SearchOptions(route_k=3)),
            ("route_hybrid_k3", SearchOptions(route_k=3)),
            ("route_only_k5", SearchOptions(route_k=5)),
            ("route_hybrid_k5", SearchOptions(route_k=5)),
        ]
        for question in questions:
            split = stable_split(question["gold"]["chunk_id"])
            for label, options in settings:
                base_mode = (
                    "hybrid"
                    if label == "hybrid"
                    else label.rsplit("_k", 1)[0]
                )
                result = search(
                    "",
                    question["text"],
                    top_k=10,
                    mode=base_mode,
                    book_ids=[book_id],
                    gateway=gateway,
                    backend=backend,
                    options=options,
                )
                rows.append(
                    _metric_row(
                        mode=label,
                        book_id=book_id,
                        split=split,
                        qid=question["qid"],
                        question=question,
                        result=result,
                        hierarchy=hierarchy,
                    )
                )
    aggregate = {}
    for mode in (
        "hybrid",
        "route_only_k3",
        "route_hybrid_k3",
        "route_only_k5",
        "route_hybrid_k5",
    ):
        for split in ("dev", "test", "all"):
            selected = [
                row
                for row in rows
                if row["mode"] == mode
                and (split == "all" or row["split"] == split)
            ]
            aggregate.setdefault(mode, {})[split] = aggregate_metrics(
                [{"metrics": row["metrics"]} for row in selected]
            )
    route_rows = [
        row
        for row in rows
        if row["mode"] in {"route_hybrid_k3", "route_hybrid_k5"}
    ]
    route_metrics = {}
    for split in ("dev", "test", "all"):
        selected = [
            row
            for row in route_rows
            if split == "all" or row["split"] == split
        ]
        unique = {}
        for row in selected:
            unique.setdefault(row["qid"], row)
        route_metrics[split] = {
            "count": len(unique),
            "route_hit@1": _mean(
                row["route_hits"]["route_hit@1"]
                for row in unique.values()
            ),
            "route_hit@3": _mean(
                row["route_hits"]["route_hit@3"]
                for row in unique.values()
            ),
            "route_hit@5": _mean(
                row["route_hits"]["route_hit@5"]
                for row in unique.values()
            ),
            "average_toc_tokens": _mean(
                row["route"].get("toc_tokens", 0)
                for row in unique.values()
            ),
            "two_stage_calls": sum(
                bool(row["route"].get("two_stage"))
                for row in unique.values()
            ),
        }
    significance = []
    for mode in (
        "route_only_k3",
        "route_hybrid_k3",
        "route_only_k5",
        "route_hybrid_k5",
    ):
        for split in ("dev", "test"):
            significance.extend(
                _pair_bootstrap(
                    rows,
                    mode,
                    "hybrid",
                    split=split,
                    seed=seed,
                    iterations=bootstrap_iterations,
                )
            )
    dev_choice = max(
        ("route_only_k3", "route_hybrid_k3", "route_only_k5", "route_hybrid_k5"),
        key=lambda mode: float(
            aggregate[mode]["dev"]["section"].get("recall@3", 0.0)
        ),
    )
    baseline_test = float(
        aggregate["hybrid"]["test"]["section"].get("recall@3", 0.0)
    )
    chosen_test = float(
        aggregate[dev_choice]["test"]["section"].get("recall@3", 0.0)
    )
    chosen_ci = next(
        (
            item
            for item in significance
            if item["comparison"] == "%s vs hybrid" % dev_choice
            and item["split"] == "test"
            and item["metric"] == "recall@3"
        ),
        None,
    )
    improved = bool(
        chosen_test > baseline_test
        and chosen_ci is not None
        and float(chosen_ci["ci95"][0]) >= 0
    )
    return {
        "rows": rows,
        "aggregate": aggregate,
        "route_metrics": route_metrics,
        "significance": significance,
        "decision": {
            "selected_on_dev": dev_choice,
            "test_recall@3": chosen_test,
            "hybrid_test_recall@3": baseline_test,
            "improved": improved,
            "default_mode": "hybrid",
            "statement": (
                "路由检索在测试集上取得非负置信区间且点估计更高。"
                if improved
                else "测试集未证明路由检索优于 hybrid；默认模式保持 hybrid。"
            ),
        },
    }


def _mean(values: Sequence[Any]) -> float:
    materialized = list(values)
    if not materialized:
        return 0.0
    return round(
        sum(float(value or 0) for value in materialized)
        / float(len(materialized)),
        4,
    )


def _pair_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    left_mode: str,
    right_mode: str,
    *,
    split: str,
    seed: int,
    iterations: int,
) -> List[Dict[str, Any]]:
    left = {
        row["qid"]: row
        for row in rows
        if row["mode"] == left_mode and row["split"] == split
    }
    right = {
        row["qid"]: row
        for row in rows
        if row["mode"] == right_mode and row["split"] == split
    }
    qids = sorted(set(left) & set(right))
    result = []
    for metric in ("recall@3", "ndcg@3"):
        values_left = []
        values_right = []
        for qid in qids:
            if metric == "recall@3":
                values_left.append(
                    float(
                        left[qid]["metrics"]["section_recall"]["recall@3"]
                    )
                )
                values_right.append(
                    float(
                        right[qid]["metrics"]["section_recall"]["recall@3"]
                    )
                )
            else:
                values_left.append(float(left[qid]["metrics"]["ndcg@3"]))
                values_right.append(float(right[qid]["metrics"]["ndcg@3"]))
        stat = bootstrap_pair(
            values_left,
            values_right,
            seed=seed,
            iterations=iterations,
        )
        result.append(
            {
                "comparison": "%s vs %s" % (left_mode, right_mode),
                "split": split,
                "metric": metric,
                **stat,
                "significant": not (
                    stat["ci95"][0] <= 0 <= stat["ci95"][1]
                ),
            }
        )
    return result


def _rag_messages(
    question: str,
    hits: Sequence[Mapping[str, Any]],
) -> List[Dict[str, str]]:
    evidence = []
    for hit in hits:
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
    return [
        {
            "role": "system",
            "content": (
                "你是书籍问答系统。只能依据给出的证据回答；证据不足时 answerable=false。"
                "引用必须给出合法 node_id、页码和逐字 quote。只输出 JSON："
                "{\"answer\":\"...\",\"answerable\":true,"
                "\"citations\":[{\"node_id\":\"...\",\"page_start\":1,"
                "\"page_end\":1,\"quote\":\"...\"}]}"
            ),
        },
        {
            "role": "user",
            "content": "问题：%s\n\n证据：\n%s"
            % (question, "\n\n".join(evidence) or "（无）"),
        },
    ]


def _answer_citations(
    citations: Sequence[Mapping[str, Any]],
    backend: RetrievalBackend,
) -> List[Dict[str, Any]]:
    return [
        verify_citation(citation, backend=backend)
        for citation in citations
        if isinstance(citation, dict)
    ]


def _evidence_hit(
    citations: Sequence[Mapping[str, Any]],
    question: Mapping[str, Any],
) -> bool:
    gold = question["gold"]
    for citation in citations:
        if citation.get("node_id") == gold.get("node_id"):
            return True
        start = citation.get("page_start")
        end = citation.get("page_end")
        if None in (start, end):
            continue
        if int(start) - 1 <= int(gold["page_end"]) and int(
            gold["page_start"]
        ) - 1 <= int(end):
            return True
    return False


def _judge_messages(
    question: Mapping[str, Any],
    answer: str,
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "你是严格答案判官。只依据给定参考文本，给答案打 0/1/2："
                "0=错误或答非所问，1=部分正确但遗漏或含少量错误，2=正确且关键信息完整。"
                "不能使用参考文本之外的知识。只输出 JSON："
                "{\"score\":0或1或2,\"reason\":\"简短理由\"}"
            ),
        },
        {
            "role": "user",
            "content": "问题：%s\n\n参考文本：\n%s\n\n待判断答案：\n%s"
            % (
                question["text"],
                str(question.get("gold_text") or "")[:5000],
                answer,
            ),
        },
    ]


def _run_system(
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
    started = time.monotonic()
    mode = "hybrid" if system == "S1" else "route_hybrid"
    if system in {"S1", "S2"}:
        result = search(
            db,
            question["text"],
            top_k=5,
            mode=mode,
            book_ids=[dataset["book_id"]],
            gateway=gateway,
            backend=backend,
        )
        messages = _rag_messages(
            question["text"],
            result.get("hits") or [],
        )
        parsed, record = cache.get_or_create(
            model=config.llm_model,
            messages=messages,
            purpose="P3c %s 作答" % system,
        )
        parsed = parsed if isinstance(parsed, dict) else {}
        citations = _answer_citations(
            parsed.get("citations") or [],
            backend,
        )
        return {
            "system": system,
            "answer": str(parsed.get("answer") or ""),
            "answerable": bool(parsed.get("answerable", False)),
            "citations": citations,
            "steps": 1,
            "tokens": int(
                (record.get("usage") or {}).get("prompt_tokens", 0)
            ),
            "llm_calls": 0 if record.get("cache_hit") else 1,
            "cache_hit": bool(record.get("cache_hit")),
            "elapsed_ms": int((time.monotonic() - started) * 1000),
            "trace_path": None,
            "warning": result.get("warnings") or [],
        }
    agent = RetrievalAgent(
        db=db,
        backend=backend,
        gateway=gateway,
        config=config,
        protocol="auto",
        trace_dir=trace_dir,
    )
    result = agent.ask(
        question["text"],
        book_id=dataset["book_id"],
    )
    result["system"] = system
    return result


def _evaluate_answer_task(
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
    result = _run_system(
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
    judge, judge_record = cache.get_or_create(
        model=config.llm_model,
        messages=_judge_messages(
            question,
            result.get("answer") or "",
        ),
        purpose="P3c 答案判官",
    )
    judge_score = (
        int(judge.get("score", 0))
        if isinstance(judge, dict)
        else 0
    )
    row = {
        "book_id": dataset["book_id"],
        "qid": question["qid"],
        "system": system,
        "evidence_hit": _evidence_hit(
            result.get("citations") or [],
            question,
        ),
        "citation_verified": sum(
            citation.get("status") == "verified"
            for citation in result.get("citations") or []
        ),
        "citation_partial": sum(
            citation.get("status") == "partial"
            for citation in result.get("citations") or []
        ),
        "citation_count": len(result.get("citations") or []),
        "judge_score": max(0, min(2, judge_score)),
        "answerable": bool(result.get("answerable")),
        "forced_finish": bool(result.get("forced_finish")),
        "finish_reason": result.get("finish_reason"),
        "protocol_fallback": bool(result.get("protocol_fallback")),
        "steps": int(result.get("steps") or 0),
        "tokens": int(result.get("tokens") or 0),
        "llm_calls": int(result.get("llm_calls") or 0),
        "elapsed_ms": int(result.get("elapsed_ms") or 0),
        "trace_path": result.get("trace_path"),
        "result": result,
        "question": question,
    }
    records = [judge_record]
    if result.get("cache_hit"):
        records.append(
            {
                "purpose": "P3c %s 作答" % system,
                "cache_hit": True,
                "usage": {},
            }
        )
    return row, records


def evaluate_agent_systems(
    datasets: Sequence[Mapping[str, Any]],
    *,
    backend: RetrievalBackend,
    gateway: ModelGateway,
    config: Config,
    db: str,
    sample: int,
    cache_dir: str,
    output_dir: str,
    seed: int,
    bootstrap_iterations: int,
    workers: int = 4,
) -> Dict[str, Any]:
    """Compare single RAG, routed RAG and the ReAct agent."""
    cache = PromptCache(cache_dir, gateway)
    call_logs = []
    samples_by_book = {}
    tasks = []
    for dataset in datasets:
        questions = [
            question
            for question in dataset.get("questions") or []
            if question.get("status") != "rejected"
        ]
        samples = stable_sample(questions, sample)
        samples_by_book[dataset["book_id"]] = samples
        for question in samples:
            for system in ("S1", "S2", "S3"):
                tasks.append((dataset, question, system))
    task_function = lambda task: _evaluate_answer_task(
        task,
        backend=backend,
        gateway=gateway,
        config=config,
        db=db,
        cache=cache,
        trace_dir=os.path.join(output_dir, "traces"),
    )
    if workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            evaluated = list(executor.map(task_function, tasks))
    else:
        evaluated = [task_function(task) for task in tasks]
    rows = [row for row, _records in evaluated]
    call_logs.extend(
        record
        for _row, records in evaluated
        for record in records
        if record.get("cache_hit")
    )
    refusal = _refusal_evaluation(
        datasets,
        samples_by_book,
        backend=backend,
        gateway=gateway,
        config=config,
        db=db,
        cache=cache,
        output_dir=output_dir,
        call_logs=call_logs,
        workers=workers,
    )
    summary = _agent_summary(rows)
    significance = []
    for book_id in list(samples_by_book) + ["combined"]:
        significance.extend(
            _agent_bootstrap(
                rows,
                book_id=book_id,
                seed=seed,
                iterations=bootstrap_iterations,
            )
        )
    return {
        "rows": rows,
        "summary": summary,
        "refusal": refusal,
        "significance": significance,
        "samples": {
            book_id: [question["qid"] for question in questions]
            for book_id, questions in samples_by_book.items()
        },
        "call_logs": call_logs,
    }


def _citation_rate(rows: Sequence[Mapping[str, Any]], status: str) -> float:
    total = sum(int(row["citation_count"]) for row in rows)
    if not total:
        return 0.0
    key = "citation_verified" if status == "verified" else "citation_partial"
    return round(sum(int(row[key]) for row in rows) / float(total), 4)


def _agent_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    result = {}
    for system in ("S1", "S2", "S3"):
        for book_id in sorted(
            {row["book_id"] for row in rows}
        ) + ["combined"]:
            selected = [
                row
                for row in rows
                if row["system"] == system
                and (book_id == "combined" or row["book_id"] == book_id)
            ]
            if not selected:
                continue
            result.setdefault(system, {})[book_id] = {
                "count": len(selected),
                "evidence_hit": _mean(
                    row["evidence_hit"] for row in selected
                ),
                "verified_rate": _citation_rate(selected, "verified"),
                "partial_rate": _citation_rate(selected, "partial"),
                "answer_score": _mean(
                    row["judge_score"] for row in selected
                ),
                "average_steps": _mean(
                    row["steps"] for row in selected
                ),
                "forced_finish_rate": _mean(
                    row.get("forced_finish") for row in selected
                ),
                "protocol_fallback_rate": _mean(
                    row.get("protocol_fallback") for row in selected
                ),
                "input_tokens": sum(
                    row["tokens"] for row in selected
                ),
                "llm_calls": sum(
                    row["llm_calls"] for row in selected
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
    return result


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = min(
        len(ordered) - 1,
        max(0, int(round((len(ordered) - 1) * percentile))),
    )
    return round(ordered[index], 2)


def _refusal_evaluation(
    datasets: Sequence[Mapping[str, Any]],
    samples_by_book: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    backend: RetrievalBackend,
    gateway: ModelGateway,
    config: Config,
    db: str,
    cache: PromptCache,
    output_dir: str,
    call_logs: List[Dict[str, Any]],
    workers: int,
) -> Dict[str, Any]:
    tasks = []
    for dataset in datasets:
        others = [
            other for other in datasets
            if other["book_id"] != dataset["book_id"]
        ]
        if not others:
            continue
        foreign = stable_sample(
            [
                question
                for question in others[0].get("questions") or []
                if question.get("status") != "rejected"
            ],
            len(samples_by_book.get(dataset["book_id"], [])),
        )
        for question in foreign:
            for system in ("S1", "S2", "S3"):
                tasks.append((dataset, question, system))

    def run_task(task):
        dataset, question, system = task
        result = _run_system(
            system,
            question,
            dataset=dataset,
            backend=backend,
            gateway=gateway,
            config=config,
            db=db,
            cache=cache,
            trace_dir=os.path.join(output_dir, "traces"),
        )
        return {
            "book_id": dataset["book_id"],
            "system": system,
            "qid": question["qid"],
            "correct_refusal": not bool(result.get("answerable")),
            "wrong_answer": bool(result.get("answerable")),
        }

    if workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            rows = list(executor.map(run_task, tasks))
    else:
        rows = [run_task(task) for task in tasks]
    summary = {}
    for system in ("S1", "S2", "S3"):
        selected = [
            row for row in rows if row["system"] == system
        ]
        summary[system] = {
            "count": len(selected),
            "correct_refusal_rate": _mean(
                row["correct_refusal"] for row in selected
            ),
            "wrong_answer_rate": _mean(
                row["wrong_answer"] for row in selected
            ),
        }
    return {"rows": rows, "summary": summary}


def _agent_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    *,
    book_id: str,
    seed: int,
    iterations: int,
) -> List[Dict[str, Any]]:
    systems = {}
    for system in ("S1", "S3"):
        systems[system] = {
            row["qid"]: row
            for row in rows
            if row["system"] == system
            and (book_id == "combined" or row["book_id"] == book_id)
        }
    qids = sorted(set(systems["S1"]) & set(systems["S3"]))
    result = []
    for metric in ("evidence_hit", "answer_score"):
        left = [
            (
                float(systems["S3"][qid]["evidence_hit"])
                if metric == "evidence_hit"
                else systems["S3"][qid]["judge_score"] / 2.0
            )
            for qid in qids
        ]
        right = [
            (
                float(systems["S1"][qid]["evidence_hit"])
                if metric == "evidence_hit"
                else systems["S1"][qid]["judge_score"] / 2.0
            )
            for qid in qids
        ]
        stat = bootstrap_pair(
            left,
            right,
            seed=seed,
            iterations=iterations,
        )
        result.append(
            {
                "book_id": book_id,
                "comparison": "S3 vs S1",
                "metric": metric,
                **stat,
                "significant": not (
                    stat["ci95"][0] <= 0 <= stat["ci95"][1]
                ),
            }
        )
    return result


def probe_native_tools(gateway: ModelGateway) -> Dict[str, Any]:
    """One real call used to decide whether native tool_calls are available."""
    started = time.monotonic()
    response = gateway.chat_with_tools(
        [
            {
                "role": "system",
                "content": "这是能力探测。请必须调用 get_toc 工具，不要直接回答。",
            },
            {
                "role": "user",
                "content": "调用 get_toc，book_id=probe-book。",
            },
        ],
        TOOLS,
    )
    supported = bool(response and response.get("tool_calls"))
    return {
        "native_tools_supported": supported,
        "elapsed_ms": int((time.monotonic() - started) * 1000),
        "response": response,
    }


def _write_call_log(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_per_query(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _route_table(route: Mapping[str, Any]) -> List[str]:
    lines = [
        "## P3c-1 目录路由",
        "",
        "| 划分 | 题数 | route_hit@1 | route_hit@3 | route_hit@5 | 平均目录 token | 两级路由次数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("dev", "test", "all"):
        row = route["route_metrics"][split]
        lines.append(
            "| %s | %d | %.4f | %.4f | %.4f | %.1f | %d |"
            % (
                split,
                row["count"],
                row["route_hit@1"],
                row["route_hit@3"],
                row["route_hit@5"],
                row["average_toc_tokens"],
                row["two_stage_calls"],
            )
        )
    lines.extend(
        [
            "",
            "| 方式 | 划分 | 节 R@1 | 节 R@3 | 节 R@5 | MRR@10 | nDCG@3 | chapter_hit@3 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mode in (
        "hybrid",
        "route_only_k3",
        "route_hybrid_k3",
        "route_only_k5",
        "route_hybrid_k5",
    ):
        for split in ("dev", "test"):
            metrics = route["aggregate"][mode][split]
            lines.append(
                "| %s | %s | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f |"
                % (
                    mode,
                    split,
                    metrics["section"].get("recall@1", 0),
                    metrics["section"].get("recall@3", 0),
                    metrics["section"].get("recall@5", 0),
                    metrics.get("mrr@10", 0),
                    metrics.get("ndcg@3", 0),
                    metrics.get("chapter_hit@3", 0),
                )
            )
    lines.extend(
        [
            "",
            "决策：%s" % route["decision"]["statement"],
            "",
        ]
    )
    return lines


def _significance_table(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    lines = [
        "| 对比 | 划分/书 | 指标 | 差值 | 95% CI | A-only | B-only | 判断 |",
        "|---|---|---|---:|---|---:|---:|---|",
    ]
    for row in rows:
        scope = row.get("split") or row.get("book_id")
        lines.append(
            "| %s | %s | %s | %.4f | [%.4f, %.4f] | %d | %d | %s |"
            % (
                row["comparison"],
                scope,
                row["metric"],
                row["diff"],
                row["ci95"][0],
                row["ci95"][1],
                row["left_only"],
                row["right_only"],
                "显著" if row["significant"] else "差异不显著",
            )
        )
    lines.append("")
    return lines


def render_agent_report(report: Mapping[str, Any]) -> str:
    agent = report["agent"]
    lines = [
        "# P3c 目录路由与检索 Agent 评测",
        "",
        "- 模型：%s" % report["model"],
        "- 路由 / 作答 / Agent / 判官模型：%s / %s / %s / %s"
        % (
            report["provenance"]["routing_model"],
            report["provenance"]["answer_model"],
            report["provenance"]["agent_model"],
            report["provenance"]["judge_model"],
        ),
        "- 样本：每本测试集 %s 题；总问题数 %s"
        % (report["sample"], report["question_count"]),
        "- native tools 探测：%s；实际协议：%s"
        % (
            "可用" if report["tools_probe"]["native_tools_supported"] else "不可用",
            "tools" if report["tools_probe"]["native_tools_supported"] else "JSON 动作（auto 回退）",
        ),
        "- 估算调用：%s" % report["call_estimate"]["total"],
        "- 数据：P3b 固定测试集；未审核题仍按原数据集状态使用",
        "",
        "## 摘要结论",
        "",
    ]
    for book_id, provenance in report["provenance"][
        "dataset_generators"
    ].items():
        lines.append(
            "- 数据集 %s：生成 %s；校验 %s"
            % (
                book_id,
                " / ".join(provenance["generation_models"]),
                " / ".join(provenance["validation_models"]),
            )
        )
    prior = report["provenance"]["prior_route_cache"]
    if prior["successful_responses"]:
        lines.append(
            "- 独立说明：另有一次中断的 %s 路由运行留下 %d 个成功响应；"
            "该运行未覆盖完整问题集，因此不计入本报告任何指标。"
            % (prior["model"], prior["successful_responses"])
        )
    for partial in report["provenance"].get(
        "partial_route_caches",
        [],
    ):
        lines.append(
            "- 独立说明：%s 的中断路由运行留下 %d 个成功响应；"
            "未完成完整比较，不进入主表、显著性检验或消融。"
            % (
                partial["model"],
                partial["successful_responses"],
            )
        )
    summary = agent["summary"]
    for system in ("S1", "S2", "S3"):
        row = summary.get(system, {}).get("combined", {})
        lines.append(
            "%s 的证据命中率为 %.4f，答案判官均分为 %.4f/2，平均 %.2f 步。"
            % (
                system,
                row.get("evidence_hit", 0),
                row.get("answer_score", 0),
                row.get("average_steps", 0),
            )
        )
    lines.extend(
        [
            "证据命中和答案判分是自动指标，判官与作答模型相同，存在自我偏好偏差。",
            "",
        ]
    )
    lines.extend(_route_table(report["route"]))
    lines.extend(
        [
            "## P3c-3 三系统对比",
            "",
            "| 系统 | 书 | 题数 | 证据命中 | verified | partial | 答案分 | 平均步数 | 强制结束 | P50 | P95 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for system in ("S1", "S2", "S3"):
        for book_id in sorted(summary.get(system, {})):
            row = summary[system][book_id]
            lines.append(
                "| %s | %s | %d | %.4f | %.4f | %.4f | %.4f | %.2f | %.4f | %.1f | %.1f |"
                % (
                    system,
                    book_id,
                    row["count"],
                    row["evidence_hit"],
                    row["verified_rate"],
                    row["partial_rate"],
                    row["answer_score"],
                    row["average_steps"],
                    row["forced_finish_rate"],
                    row["p50_ms"],
                    row["p95_ms"],
                )
            )
    s3_fallback = summary.get("S3", {}).get(
        "combined",
        {},
    ).get("protocol_fallback_rate", 0.0)
    lines.append(
        "\nS3 原生 tools 转 JSON 动作的回退率：%.4f。" % s3_fallback
    )
    lines.extend(["", "## 配对 bootstrap（S3 对 S1）", ""])
    lines.extend(_significance_table(agent["significance"]))
    lines.extend(
        [
            "## 拒答",
            "",
            "| 系统 | 题数 | 正确拒答率 | 错误作答率 |",
            "|---|---:|---:|---:|",
        ]
    )
    for system, row in agent["refusal"]["summary"].items():
        lines.append(
            "| %s | %d | %.4f | %.4f |"
            % (
                system,
                row["count"],
                row["correct_refusal_rate"],
                row["wrong_answer_rate"],
            )
        )
    cost = report["cost"]
    lines.extend(
        [
            "",
            "## 成本",
            "",
            "- LLM 调用：%s；输入 token：%s；输出 token：%s"
            % (
                cost["llm_calls"],
                cost["input_tokens"],
                cost["output_tokens"],
            ),
            "- Embedding 调用：%s；Embedding token：%s；总耗时：%.1f 秒"
            % (
                cost["embedding_calls"],
                cost["embedding_tokens"],
                cost["elapsed_seconds"],
            ),
            "",
            "## 典型失败",
            "",
        ]
    )
    failures = report["failures"][:5]
    if not failures:
        lines.append("没有未命中的 S3 失败样例。")
    for row in failures:
        lines.append(
            "- %s · %s：%s；trace：%s"
            % (
                row["qid"],
                row["book_id"],
                row["question"],
                row.get("trace_path"),
            )
        )
    lines.extend(
        [
            "",
            "## 局限",
            "",
            "- 判官与作答使用同一模型，答案分可能偏向相同表达。",
            "- 合成问题、两本书和单一金标仍限制外部有效性。",
            "- Agent 的硬预算可能导致未完成综合，强制结束的答案需结合引用核验。",
            "",
        ]
    )
    return "\n".join(lines)


def run_agent_evaluation(
    datasets: Sequence[Mapping[str, Any]],
    *,
    backend: RetrievalBackend,
    gateway: ModelGateway,
    config: Config,
    db: str,
    sample: int,
    output_dir: str,
    cache_dir: str,
    seed: int,
    bootstrap_iterations: int,
    probe_tools: bool = True,
    route_workers: int = 4,
    max_concurrency: int = 4,
    prior_route_cache_model: str = "",
    prior_route_cache_count: int = 0,
    assume_tools_supported: bool = False,
    partial_route_caches: Optional[Sequence[Tuple[str, int]]] = None,
) -> Dict[str, Any]:
    started = time.monotonic()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    question_count = sum(
        len(dataset.get("questions") or []) for dataset in datasets
    )
    estimate = estimate_calls(question_count, sample)
    adjusted = False
    if estimate["total"] > 1500 and sample > 20:
        sample = 20
        adjusted = True
        estimate = estimate_calls(question_count, sample)
    if assume_tools_supported:
        probe = {
            "native_tools_supported": True,
            "elapsed_ms": 0,
            "response": None,
            "reused_external_probe": True,
        }
    elif probe_tools:
        probe = probe_native_tools(gateway)
    else:
        probe = {
            "native_tools_supported": False,
            "elapsed_ms": 0,
            "response": None,
        }
    if not gateway.llm_available and probe_tools:
        raise RuntimeError(
            "模型不可用或额度耗尽，无法运行目录路由与 Agent 评测；"
            "成功的路由缓存会保留，恢复额度后重跑即可继续"
        )
    route = evaluate_route_retrieval(
        datasets,
        backend=backend,
        gateway=gateway,
        bootstrap_iterations=bootstrap_iterations,
        seed=seed,
        route_workers=route_workers,
    )
    agent = evaluate_agent_systems(
        datasets,
        backend=backend,
        gateway=gateway,
        config=config,
        db=db,
        sample=sample,
        cache_dir=cache_dir,
        output_dir=str(out),
        seed=seed,
        bootstrap_iterations=bootstrap_iterations,
        workers=max_concurrency,
    )
    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "embedding_tokens": 0,
    }
    for record in gateway.call_records:
        record_usage = record.get("usage") or {}
        if record.get("channel") == "embedding":
            usage["embedding_tokens"] += int(
                record_usage.get("total_tokens") or 0
            )
        else:
            usage["prompt_tokens"] += int(
                record_usage.get("prompt_tokens")
                or record_usage.get("input_tokens")
                or 0
            )
            usage["completion_tokens"] += int(
                record_usage.get("completion_tokens")
                or record_usage.get("output_tokens")
                or 0
            )
    failures = []
    for row in agent["rows"]:
        if row["system"] != "S3" or row["evidence_hit"]:
            continue
        failures.append(
            {
                "qid": row["qid"],
                "book_id": row["book_id"],
                "question": row["question"]["text"],
                "trace_path": row.get("trace_path"),
                "answer": row["result"].get("answer"),
                "citations": row["result"].get("citations"),
            }
        )
    report = {
        "created_at": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "model": config.llm_model,
        "provenance": {
            "routing_model": config.llm_model,
            "answer_model": config.llm_model,
            "agent_model": config.llm_model,
            "judge_model": config.llm_model,
            "dataset_generators": {
                dataset["book_id"]: {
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
                }
                for dataset in datasets
            },
            "prior_route_cache": {
                "model": prior_route_cache_model,
                "successful_responses": max(
                    0,
                    int(prior_route_cache_count),
                ),
                "complete_metrics": False,
            },
            "partial_route_caches": [
                {
                    "model": model,
                    "successful_responses": max(0, int(count)),
                    "complete_metrics": False,
                }
                for model, count in (partial_route_caches or [])
            ],
        },
        "sample": sample,
        "sample_adjusted_to_20": adjusted,
        "question_count": sum(
            len(
                [
                    question
                    for question in dataset.get("questions") or []
                    if question.get("status") != "rejected"
                ]
            )
            for dataset in datasets
        ),
        "call_estimate": estimate,
        "tools_probe": probe,
        "route": route,
        "agent": agent,
        "failures": failures,
        "cost": {
            "llm_calls": int(gateway.calls.get("llm", 0)),
            "embedding_calls": int(gateway.calls.get("embedding", 0)),
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
            "embedding_tokens": usage["embedding_tokens"],
            "elapsed_seconds": round(time.monotonic() - started, 3),
        },
    }
    markdown = render_agent_report(report)
    (out / "report.md").write_text(markdown, encoding="utf-8")
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_per_query(
        out / "per_query.jsonl",
        list(route["rows"]) + list(agent["rows"]),
    )
    cached_records = [
        record
        for record in agent["call_logs"]
        if record.get("cache_hit")
    ]
    _write_call_log(
        out / "llm_calls.jsonl",
        list(gateway.call_records) + cached_records,
    )
    return report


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


def _add_es_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--es-url")
    parser.add_argument("--es-api-key")
    parser.add_argument("--es-user")
    parser.add_argument("--es-password")
    parser.add_argument("--es-index-prefix")
    parser.add_argument("--es-analyzer", choices=["auto", "ik", "cjk"])
    parser.add_argument("--es-use-proxy", choices=["auto", "true", "false"])
    parser.add_argument("--es-timeout", type=float)


def agent_eval_main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the ``eval agent`` CLI."""
    parser = argparse.ArgumentParser(
        prog="pdfbookparser eval agent",
        description="P3c 目录路由与检索 Agent 评测",
    )
    parser.add_argument("--dataset", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--sample", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--route-workers", type=int, default=4)
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument("--prior-route-cache-model", default="")
    parser.add_argument("--prior-route-cache-count", type=int, default=0)
    parser.add_argument(
        "--partial-route-cache",
        action="append",
        default=[],
        metavar="MODEL=COUNT",
    )
    parser.add_argument(
        "--assume-tools-supported",
        action="store_true",
        help="复用本次任务已成功执行的单次原生 tools 探测",
    )
    parser.add_argument("--backend", choices=["es", "sqlite"], default="es")
    parser.add_argument("--db", default="output/index/library.db")
    parser.add_argument("--config")
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-stream", choices=["auto", "true", "false"])
    parser.add_argument(
        "--out",
        default=os.path.join(
            DEFAULT_OUTPUT,
            "reports",
            datetime.datetime.now().strftime("%Y%m%d") + "-p3c",
        ),
    )
    parser.add_argument(
        "--no-probe-tools",
        dest="probe_tools",
        action="store_false",
        default=True,
    )
    _add_es_args(parser)
    args = parser.parse_args(list(argv) if argv is not None else None)
    backend = None
    try:
        config = _config(args)
        gateway = ModelGateway(config)
        datasets = [
            json.loads(Path(path).read_text(encoding="utf-8"))
            for path in args.dataset
        ]
        selection = select_backend(
            args.backend,
            args.db,
            config=config,
            explicit=True,
            create=False,
        )
        backend = selection.backend
        partial_route_caches = []
        for item in args.partial_route_cache:
            if "=" not in item:
                raise ValueError("--partial-route-cache 必须是 MODEL=COUNT")
            model, count = item.rsplit("=", 1)
            if not model:
                raise ValueError("--partial-route-cache 的模型不能为空")
            partial_route_caches.append((model, max(0, int(count))))
        report = run_agent_evaluation(
            datasets,
            backend=backend,
            gateway=gateway,
            config=config,
            db=args.db,
            sample=max(1, args.sample),
            output_dir=args.out,
            cache_dir=os.path.join(DEFAULT_OUTPUT, "cache"),
            seed=args.seed,
            bootstrap_iterations=max(1, args.bootstrap_iterations),
            probe_tools=args.probe_tools,
            route_workers=(
                1
                if args.backend == "sqlite"
                else max(1, args.route_workers)
            ),
            max_concurrency=(
                1
                if args.backend == "sqlite"
                else max(1, args.max_concurrency)
            ),
            prior_route_cache_model=args.prior_route_cache_model,
            prior_route_cache_count=max(
                0,
                args.prior_route_cache_count,
            ),
            assume_tools_supported=args.assume_tools_supported,
            partial_route_caches=partial_route_caches,
        )
        print(
            json.dumps(
                {
                    "report": os.path.join(args.out, "report.md"),
                    "sample": report["sample"],
                    "call_estimate": report["call_estimate"],
                    "tools": report["tools_probe"][
                        "native_tools_supported"
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print("Agent 评测失败: %s" % exc, file=sys.stderr)
        return 1
    finally:
        if backend is not None and hasattr(backend, "close"):
            backend.close()
