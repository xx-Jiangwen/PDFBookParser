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
from .retrieval.router import (
    ROUTER_MAX_K,
    RouterCache,
    _constrain_nodes,
    _routing_toc,
    cached_route_parsed,
    compact_toc,
    estimate_tokens,
)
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


class QuotaExceeded(RuntimeError):
    """Stop an evaluation after the first quota failure."""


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


def stable_split_sample(
    questions: Sequence[Mapping[str, Any]],
    count: int,
    split: str,
) -> List[Dict[str, Any]]:
    """Deterministically sample one side of the fixed dev/test split."""
    if split not in {"dev", "test"}:
        raise ValueError("split 必须是 dev 或 test")
    selected = [
        dict(question)
        for question in questions
        if stable_split(
            str((question.get("gold") or {}).get("chunk_id") or "")
        )
        == split
    ]
    selected.sort(key=lambda item: _sha256(str(item.get("qid") or "")))
    return selected[: max(0, count)]


def prompt_cache_models(directory: str) -> Dict[str, int]:
    """Count model-labelled prompt-cache entries without network calls."""
    result: Dict[str, int] = {}
    root = Path(directory)
    if not root.exists():
        return result
    for path in root.glob("*.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        model = value.get("model")
        if isinstance(model, str) and model:
            result[model] = result.get(model, 0) + 1
    return result


def estimate_route_tokens(
    datasets: Sequence[Mapping[str, Any]],
    *,
    backend: RetrievalBackend,
    config: Config,
    model: str,
    dev_sample: int,
    test_sample: int,
    answer_sample: int,
) -> Dict[str, Any]:
    """Estimate route prompts and exact cached route-prompt hits."""
    cache = RouterCache(config.router_cache_dir)
    questions = {}
    for dataset in datasets:
        book_id = str(dataset["book_id"])
        available = [
            question
            for question in dataset.get("questions") or []
            if question.get("status") != "rejected"
        ]
        selected = (
            stable_split_sample(available, dev_sample, "dev")
            + stable_split_sample(available, test_sample, "test")
            + stable_sample(available, answer_sample)
        )
        for question in selected:
            questions[(book_id, question["text"])] = question
    nodes_by_book = {
        str(dataset["book_id"]): backend.get_all_nodes(
            [str(dataset["book_id"])]
        )
        for dataset in datasets
    }
    planned = 0
    cached = 0
    call_count = 0
    cache_hits = 0
    for (book_id, question_text) in questions:
        nodes = nodes_by_book[book_id]
        compact = compact_toc(backend, book_id)
        if len(compact) <= config.router_max_toc_chars:
            prompt_tokens = estimate_tokens(compact) + 300
            planned += prompt_tokens
            call_count += 1
            parsed = cached_route_parsed(
                cache,
                model=model,
                question=question_text,
                compact=compact,
            )
            if parsed is not None:
                cached += prompt_tokens
                cache_hits += 1
            continue
        initial, _level = _routing_toc(
            backend,
            book_id,
            config.router_max_toc_chars,
        )
        initial_tokens = estimate_tokens(initial) + 300
        planned += initial_tokens + estimate_tokens(compact) + 300
        call_count += 2
        first = cached_route_parsed(
            cache,
            model=model,
            question=question_text,
            compact=initial,
        )
        if first is None:
            continue
        cached += initial_tokens
        cache_hits += 1
        branches, _invalid, _corrected = _constrain_nodes(
            first,
            nodes=nodes,
            k=ROUTER_MAX_K,
        )
        second_text = "\n".join(
            compact_toc(
                backend,
                book_id,
                node_id=item["node_id"],
            )
            for item in branches
        )
        if len(second_text) > config.router_max_toc_chars:
            second_text = second_text[: config.router_max_toc_chars]
        second_tokens = estimate_tokens(second_text) + 300
        if cached_route_parsed(
            cache,
            model=model,
            question=question_text,
            compact=second_text,
        ) is not None:
            cached += second_tokens
            cache_hits += 1
    return {
        "route_questions": len(questions),
        "route_calls": call_count,
        "route_cache_hits": cache_hits,
        "route_cached_tokens": cached,
        "route_new_tokens": max(0, planned - cached),
        "route_planned_tokens": planned,
    }


def estimate_evaluation_tokens(
    datasets: Sequence[Mapping[str, Any]],
    *,
    backend: RetrievalBackend,
    config: Config,
    model: str,
    route_dev_sample: int,
    route_test_sample: int,
    sample: int,
    refusal_sample: int,
    cache_dir: str,
    skip_route_eval: bool = False,
) -> Dict[str, Any]:
    """Estimate uncached input tokens for the complete P3c evaluation."""
    route_estimate = estimate_route_tokens(
        datasets,
        backend=backend,
        config=config,
        model=model,
        dev_sample=0 if skip_route_eval else route_dev_sample,
        test_sample=0 if skip_route_eval else route_test_sample,
        answer_sample=sample,
    )
    gold_tokens = [
        estimate_tokens(str(question.get("gold_text") or ""))
        for dataset in datasets
        for question in dataset.get("questions") or []
    ]
    average_chunk_tokens = (
        int(sum(gold_tokens) / len(gold_tokens))
        if gold_tokens
        else 250
    )
    per_rag = 5 * average_chunk_tokens + 300
    answer_count = sample * len(datasets)
    refusal_count = refusal_sample * len(datasets)
    judge_tokens = sum(
        average_chunk_tokens + 600
        for _index in range(answer_count * 3)
    )
    prompt_estimate = {
        "single_rag_tokens": answer_count * per_rag,
        "route_rag_tokens": answer_count * per_rag,
        "agent_tokens": answer_count * config.agent_max_tokens,
        "judge_tokens": judge_tokens,
        "refusal_tokens": refusal_count
        * (
            2 * per_rag
            + config.agent_max_tokens
        ),
        "native_tools_probe_tokens": 300,
    }
    prompt_cache_by_model = prompt_cache_models(cache_dir)
    prompt_cache_entries = prompt_cache_by_model.get(model, 0)
    prompt_cache_tokens = min(
        prompt_cache_entries,
        answer_count * 3,
    ) * min(per_rag, config.agent_max_tokens)
    prompt_new = max(
        0,
        sum(prompt_estimate.values()) - prompt_cache_tokens,
    )
    total_new = route_estimate["route_new_tokens"] + prompt_new
    return {
        **route_estimate,
        "average_gold_tokens": average_chunk_tokens,
        "estimated_rag_prompt_tokens": per_rag,
        "answer_queries": answer_count,
        "refusal_queries": refusal_count,
        "prompt_estimate": prompt_estimate,
        "prompt_cache_entries_by_model": prompt_cache_by_model,
        "prompt_cache_hits_estimated": prompt_cache_entries,
        "prompt_cached_tokens": prompt_cache_tokens,
        "prompt_new_tokens": prompt_new,
        "total_cache_hits": (
            route_estimate["route_cache_hits"]
            + prompt_cache_entries
        ),
        "total_cached_tokens": (
            route_estimate["route_cached_tokens"]
            + prompt_cache_tokens
        ),
        "estimated_new_tokens": total_new,
    }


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
    route_override: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    metrics = evaluate_rankings(
        question,
        result.get("hits") or [],
        hierarchy=hierarchy,
    )
    route = route_override or result.get("route") or {}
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
    dev_sample: int = 30,
    test_sample: int = 40,
) -> Dict[str, Any]:
    """Evaluate hybrid and routed retrieval on the fixed dev/test split."""
    rows = []
    prefetch = {}
    sampled_questions: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for dataset in datasets:
        book_id = str(dataset["book_id"])
        questions = [
            question
            for question in dataset.get("questions") or []
            if question.get("status") != "rejected"
        ]
        dev = stable_split_sample(questions, dev_sample, "dev")
        test = stable_split_sample(questions, test_sample, "test")
        sampled_questions[book_id] = {
            "dev": dev,
            "test": test,
        }
        for question in dev + test:
            prefetch[(book_id, question["text"])] = question["text"]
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
                        k=5,
                    ),
                    prefetch.items(),
                )
            )
            if not gateway.llm_available:
                raise QuotaExceeded(
                    "目录路由期间模型不可用或额度耗尽；"
                    "成功缓存已保留，请恢复额度后重跑"
                )
    def evaluate_question(
        dataset: Mapping[str, Any],
        hierarchy: Mapping[str, Mapping[str, Any]],
        question: Mapping[str, Any],
        label: str,
        split: str,
    ) -> Dict[str, Any]:
        base_mode = (
            "hybrid"
            if label == "hybrid"
            else label.rsplit("_k", 1)[0]
        )
        route_k = int(label.rsplit("_k", 1)[1]) if "_k" in label else 3
        full_route = route(
            question["text"],
            str(dataset["book_id"]),
            backend=backend,
            gateway=gateway,
            config=gateway.config,
            k=5,
        ).to_dict()
        result = search(
            "",
            question["text"],
            top_k=10,
            mode=base_mode,
            book_ids=[dataset["book_id"]],
            gateway=gateway,
            backend=backend,
            options=SearchOptions(route_k=route_k),
        )
        return _metric_row(
            mode=label,
            book_id=str(dataset["book_id"]),
            split=split,
            qid=question["qid"],
            question=question,
            result=result,
            hierarchy=hierarchy,
            route_override=full_route,
        )

    for dataset in datasets:
        book_id = str(dataset["book_id"])
        hierarchy = _hierarchy(backend, book_id)
        for question in sampled_questions[book_id]["dev"]:
            for label in (
                "hybrid",
                "route_only_k3",
                "route_hybrid_k3",
                "route_only_k5",
                "route_hybrid_k5",
            ):
                rows.append(
                    evaluate_question(
                        dataset,
                        hierarchy,
                        question,
                        label,
                        "dev",
                    )
                )
    dev_candidates = (
        "route_only_k3",
        "route_hybrid_k3",
        "route_only_k5",
        "route_hybrid_k5",
    )
    dev_recall = {
        mode: aggregate_metrics(
            [
                {"metrics": row["metrics"]}
                for row in rows
                if row["mode"] == mode and row["split"] == "dev"
            ]
        )["section"].get("recall@3", 0.0)
        for mode in dev_candidates
    }
    selected_dev_mode = max(
        dev_candidates,
        key=lambda mode: float(dev_recall[mode]),
    )
    selected_k = int(selected_dev_mode.rsplit("_k", 1)[1])
    for dataset in datasets:
        book_id = str(dataset["book_id"])
        hierarchy = _hierarchy(backend, book_id)
        test_labels = [
            "hybrid",
            "route_only_k%d" % selected_k,
            "route_hybrid_k%d" % selected_k,
        ]
        for question in sampled_questions[book_id]["test"]:
            for label in test_labels:
                rows.append(
                    evaluate_question(
                        dataset,
                        hierarchy,
                        question,
                        label,
                        "test",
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
        if row["mode"].startswith("route_hybrid_k")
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
    for mode in dev_candidates:
        significance.extend(
            _pair_bootstrap(
                rows,
                mode,
                "hybrid",
                split="dev",
                seed=seed,
                iterations=bootstrap_iterations,
            )
        )
    for mode in (
        "route_only_k%d" % selected_k,
        "route_hybrid_k%d" % selected_k,
    ):
        significance.extend(
            _pair_bootstrap(
                rows,
                mode,
                "hybrid",
                split="test",
                seed=seed,
                iterations=bootstrap_iterations,
            )
        )
    dev_choice = selected_dev_mode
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
            "selected_k": selected_k,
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
        "samples": {
            book_id: {
                split: [question["qid"] for question in questions]
                for split, questions in values.items()
            }
            for book_id, values in sampled_questions.items()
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
    if isinstance(gateway, ModelGateway) and not gateway.llm_available:
        raise QuotaExceeded("模型额度耗尽，停止安排后续回答调用")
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
        "compressions": int(result.get("compressions") or 0),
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
    refusal_sample: int = 10,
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
        backend=backend,
        gateway=gateway,
        config=config,
        db=db,
        cache=cache,
        output_dir=output_dir,
        call_logs=call_logs,
        workers=workers,
        refusal_sample=refusal_sample,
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
                "mean_compressions": _mean(
                    row.get("compressions") for row in selected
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
    *,
    backend: RetrievalBackend,
    gateway: ModelGateway,
    config: Config,
    db: str,
    cache: PromptCache,
    output_dir: str,
    call_logs: List[Dict[str, Any]],
    workers: int,
    refusal_sample: int,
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
            refusal_sample,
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
            if not metrics.get("count"):
                continue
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
    if route.get("significance"):
        lines.extend(
            [
                "",
                "### 路由显著性（对 hybrid）",
                "",
            ]
        )
        lines.extend(_significance_table(route["significance"]))
    lines.extend(
        [
            "",
            "开发集选择 k=%s；决策：%s"
            % (
                route["decision"].get("selected_k"),
                route["decision"]["statement"],
            ),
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
        "- Agent 累计输入 token 预算：%s"
        % report.get("agent_max_tokens", ""),
        "- Agent 强制 finish 证据上限：%s 字符"
        % report.get("agent_finish_evidence_chars", ""),
        "- 路由抽样：每本 dev %s / test %s；拒答抽样：每本 %s"
        % (
            report.get("route_dev_sample", ""),
            report.get("route_test_sample", ""),
            report.get("refusal_sample", ""),
        ),
        "- native tools 探测：%s；实际协议：%s"
        % (
            "可用" if report["tools_probe"]["native_tools_supported"] else "不可用",
            "tools" if report["tools_probe"]["native_tools_supported"] else "JSON 动作（auto 回退）",
        ),
        "- 预计新增输入 token：%s；缓存命中 token：%s；路由缓存命中：%s"
        % (
            report["token_estimate"]["estimated_new_tokens"],
            report["token_estimate"]["total_cached_tokens"],
            report["token_estimate"]["route_cache_hits"],
        ),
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
    if report["route"].get("skipped"):
        lines.extend(
            [
                "## P3c-1 目录路由",
                "",
                "本次三系统运行使用 `--skip-route-eval`，未重复路由研究；"
                "路由结论以独立的 deepseek-v4.1-flash run 为准。",
                "",
            ]
        )
    else:
        lines.extend(_route_table(report["route"]))
    lines.extend(
        [
            "## P3c-3 三系统对比",
            "",
            "| 系统 | 书 | 题数 | 证据命中 | verified | partial | 答案分 | 平均步数 | 强制结束 | 平均压缩 | P50 | P95 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for system in ("S1", "S2", "S3"):
        for book_id in sorted(summary.get(system, {})):
            row = summary[system][book_id]
            lines.append(
                "| %s | %s | %d | %.4f | %.4f | %.4f | %.4f | %.2f | %.4f | %.2f | %.1f | %.1f |"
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
                    row["mean_compressions"],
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


def render_failures_markdown(report: Mapping[str, Any]) -> str:
    rows = []
    for row in report.get("agent", {}).get("rows", []):
        if row.get("system") != "S3":
            continue
        if (
            row.get("evidence_hit")
            and int(row.get("judge_score") or 0) >= 2
            and not row.get("forced_finish")
        ):
            continue
        rows.append(row)
    lines = [
        "# P3c 典型失败",
        "",
        "以下为 S3 的未命中、低分或强制结束样例；trace 保留完整动作。",
        "",
    ]
    for row in rows[:5]:
        lines.extend(
            [
                "## %s · %s" % (row["book_id"], row["qid"]),
                "",
                "- 问题：%s" % row["question"]["text"],
                "- 证据命中：%s；判官分：%s；强制结束：%s"
                % (
                    row.get("evidence_hit"),
                    row.get("judge_score"),
                    row.get("forced_finish"),
                ),
                "- trace：%s" % row.get("trace_path"),
                "- 答案：%s"
                % str(row.get("result", {}).get("answer") or ""),
                "",
            ]
        )
    return "\n".join(lines)


def _write_partial_report(
    output_dir: str,
    *,
    model: str,
    stage: str,
    token_estimate: Mapping[str, Any],
    call_records: Sequence[Mapping[str, Any]],
    reason: str,
) -> str:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "report.md"
    remaining = {
        "routing": [
            "完成目录路由抽样",
            "在开发集选择 k",
            "在测试集报告一次",
            "完成 S1/S2/S3 回答、判官、拒答、显著性、成本与失败分析",
        ],
        "answers": [
            "完成剩余 S1/S2/S3 回答和判官调用",
            "完成拒答、显著性、成本与失败分析",
        ],
        "agent": [
            "完成剩余 Agent、判官和拒答调用",
            "完成显著性、成本与失败分析",
        ],
    }.get(stage, ["恢复额度后重跑完整评测"])
    markdown = "\n".join(
        [
            "# PARTIAL：P3c 评测未完成",
            "",
            "- 模型：%s" % model,
            "- 中止阶段：%s" % stage,
            "- 原因：%s" % reason,
            "- 预计新增 token：%s"
            % token_estimate.get("estimated_new_tokens"),
            "- 路由缓存命中：%s"
            % token_estimate.get("route_cache_hits"),
            "",
            "## 剩余工作",
            "",
        ]
        + ["- %s" % item for item in remaining]
        + [
            "",
            "本文件不提供主表、显著性、Agent 或成本结论；成功缓存已保留。",
            "",
        ]
    )
    path.write_text(markdown, encoding="utf-8")
    (out / "report.json").write_text(
        json.dumps(
            {
                "partial": True,
                "model": model,
                "stage": stage,
                "reason": reason,
                "token_estimate": dict(token_estimate),
                "remaining": remaining,
                "llm_calls": list(call_records),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out / "per_query.jsonl").write_text("", encoding="utf-8")
    _write_call_log(out / "llm_calls.jsonl", call_records)
    return str(path)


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
    route_dev_sample: int = 30,
    route_test_sample: int = 40,
    refusal_sample: int = 10,
    max_tokens: int = 900000,
    dry_run: bool = False,
    skip_route_eval: bool = False,
    allow_over_estimate: bool = False,
    prior_route_cache_model: str = "",
    prior_route_cache_count: int = 0,
    assume_tools_supported: bool = False,
    partial_route_caches: Optional[Sequence[Tuple[str, int]]] = None,
) -> Dict[str, Any]:
    started = time.monotonic()
    out = Path(output_dir)
    token_estimate = estimate_evaluation_tokens(
        datasets,
        backend=backend,
        config=config,
        model=config.llm_model,
        route_dev_sample=route_dev_sample,
        route_test_sample=route_test_sample,
        sample=sample,
        refusal_sample=refusal_sample,
        cache_dir=cache_dir,
        skip_route_eval=skip_route_eval,
    )
    if dry_run:
        return {
            "dry_run": True,
            "model": config.llm_model,
            "sample": sample,
            "route_dev_sample": route_dev_sample,
            "route_test_sample": route_test_sample,
            "refusal_sample": refusal_sample,
            "skip_route_eval": skip_route_eval,
            "token_estimate": token_estimate,
            "within_budget": (
                token_estimate["estimated_new_tokens"] <= max_tokens
            ),
            "allow_over_estimate": allow_over_estimate,
        }
    if (
        token_estimate["estimated_new_tokens"] > max_tokens
        and not allow_over_estimate
    ):
        raise ValueError(
            "预计新增 %d tokens，超过 --max-tokens=%d；"
            "请减小 --sample、--route-dev-sample、"
            "--route-test-sample 或 --refusal-sample"
            % (token_estimate["estimated_new_tokens"], max_tokens)
        )
    token_estimate["allow_over_estimate"] = allow_over_estimate
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(parents=True, exist_ok=True)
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
        path = _write_partial_report(
            output_dir,
            model=config.llm_model,
            stage="probe",
            token_estimate=token_estimate,
            call_records=gateway.call_records,
            reason="模型探测失败或额度耗尽",
        )
        raise QuotaExceeded(
            "模型不可用或额度耗尽；PARTIAL=%s" % path
        )
    if skip_route_eval:
        route = {
            "skipped": True,
            "reason": "--skip-route-eval",
            "rows": [],
        }
    else:
        try:
            route = evaluate_route_retrieval(
                datasets,
                backend=backend,
                gateway=gateway,
                bootstrap_iterations=bootstrap_iterations,
                seed=seed,
                route_workers=route_workers,
                dev_sample=route_dev_sample,
                test_sample=route_test_sample,
            )
        except QuotaExceeded as exc:
            path = _write_partial_report(
                output_dir,
                model=config.llm_model,
                stage="routing",
                token_estimate=token_estimate,
                call_records=gateway.call_records,
                reason=str(exc),
            )
            raise QuotaExceeded("%s；PARTIAL=%s" % (exc, path))
    try:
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
            refusal_sample=refusal_sample,
        )
    except QuotaExceeded as exc:
        path = _write_partial_report(
            output_dir,
            model=config.llm_model,
            stage="answers",
            token_estimate=token_estimate,
            call_records=gateway.call_records,
            reason=str(exc),
        )
        raise QuotaExceeded("%s；PARTIAL=%s" % (exc, path))
    if gateway.quota_exhausted:
        path = _write_partial_report(
            output_dir,
            model=config.llm_model,
            stage="answers",
            token_estimate=token_estimate,
            call_records=gateway.call_records,
            reason="评测调用期间检测到 HTTP 403/额度耗尽",
        )
        raise QuotaExceeded("检测到模型额度耗尽；PARTIAL=%s" % path)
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
        "agent_max_tokens": config.agent_max_tokens,
        "agent_finish_evidence_chars": config.agent_finish_evidence_chars,
        "route_dev_sample": route_dev_sample,
        "route_test_sample": route_test_sample,
        "refusal_sample": refusal_sample,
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
        "token_estimate": token_estimate,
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
    (out / "failures.md").write_text(
        render_failures_markdown(report),
        encoding="utf-8",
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
    parser.add_argument("--sample", type=int, default=20)
    parser.add_argument("--refusal-sample", type=int, default=10)
    parser.add_argument("--route-dev-sample", type=int, default=30)
    parser.add_argument("--route-test-sample", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=900000)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-route-eval", action="store_true")
    parser.add_argument("--allow-over-estimate", action="store_true")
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
            route_dev_sample=max(0, args.route_dev_sample),
            route_test_sample=max(0, args.route_test_sample),
            refusal_sample=max(0, args.refusal_sample),
            max_tokens=max(1, args.max_tokens),
            dry_run=args.dry_run,
            skip_route_eval=args.skip_route_eval,
            allow_over_estimate=args.allow_over_estimate,
            prior_route_cache_model=args.prior_route_cache_model,
            prior_route_cache_count=max(
                0,
                args.prior_route_cache_count,
            ),
            assume_tools_supported=args.assume_tools_supported,
            partial_route_caches=partial_route_caches,
        )
        if report.get("dry_run"):
            print(
                json.dumps(
                    {
                        "model": report["model"],
                        "sample": report["sample"],
                        "route_dev_sample": report["route_dev_sample"],
                        "route_test_sample": report["route_test_sample"],
                        "refusal_sample": report["refusal_sample"],
                        "token_estimate": report["token_estimate"],
                        "within_budget": report["within_budget"],
                        "allow_over_estimate": report[
                            "allow_over_estimate"
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        print(
            json.dumps(
                {
                    "report": os.path.join(args.out, "report.md"),
                    "sample": report["sample"],
                    "token_estimate": report["token_estimate"],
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
