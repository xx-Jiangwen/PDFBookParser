"""P3b-2 BM25 and hierarchy experiments with a fixed dev/test split."""

from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import Config
from .llm import ModelGateway
from .retrieval.backend import RetrievalBackend
from .retrieval.search import SearchOptions, search
from .retrieval_evaluation import (
    _dataset_questions,
    aggregate_metrics,
    bootstrap_pair,
    evaluate_rankings,
    stable_split,
)

A_VARIANTS = (
    ("A1", "去掉 minimum_should_match，ik_smart OR", "ik_smart"),
    ("A2", "ik_max_word 查询分析", "ik_max_word"),
    ("A3", "text/title_path 字二元组子字段", "bigram"),
    ("A4", "A2 + 字二元组组合", "combined"),
)

B_VARIANTS = (
    (
        "B0",
        "hybrid 无章节信号",
        "直接对照，隔离章节信号影响。",
        "hybrid",
        SearchOptions(section_weight=0),
    ),
    (
        "B1-w0.1",
        "弱章节平分项 0.1",
        "很小的章节贡献可打破平局，同时少干扰正文强命中。",
        "hybrid_hier",
        SearchOptions(section_weight=0.1),
    ),
    (
        "B1-w0.2",
        "弱章节平分项 0.2",
        "比 0.1 多保留章节排序，但仍限制其主导正文。",
        "hybrid_hier",
        SearchOptions(section_weight=0.2),
    ),
    (
        "B1-w0.3",
        "弱章节平分项 0.3",
        "在信号不确定时保留更强的章节辅助。",
        "hybrid_hier",
        SearchOptions(section_weight=0.3),
    ),
    (
        "B2-self",
        "仅自身节点",
        "祖先标题包含宽泛主题词，排除祖先可降低错误跨节抬升。",
        "hybrid_hier",
        SearchOptions(section_scope="self"),
    ),
    (
        "B2-decay",
        "自身 + 祖先衰减 0.5",
        "保留祖先上下文，但让自身标题证据占主导。",
        "hybrid_hier",
        SearchOptions(
            section_scope="ancestor_decay",
            ancestor_decay=0.5,
        ),
    ),
    (
        "B3-c1.2",
        "高置信章节阈值 1.2",
        "只有最强章节显著领先第二名时才应用章节信号。",
        "hybrid_hier",
        SearchOptions(
            section_mode="confidence",
            section_confidence=1.2,
        ),
    ),
    (
        "B3-c1.5",
        "高置信章节阈值 1.5",
        "更严格地过滤近似并列的章节标题命中。",
        "hybrid_hier",
        SearchOptions(
            section_mode="confidence",
            section_confidence=1.5,
        ),
    ),
    (
        "B4-best",
        "块证据聚合：节点最佳块",
        "章节可信度来自实际正文命中，避免标题词与正文语义不一致。",
        "hybrid_hier",
        SearchOptions(section_mode="evidence_best"),
    ),
    (
        "B4-top2",
        "块证据聚合：节点前两块",
        "同一节多个块共同命中时，章节证据比单块峰值更可靠。",
        "hybrid_hier",
        SearchOptions(section_mode="evidence_top2"),
    ),
    (
        "B5-k3",
        "两阶段：证据前 3 节",
        "先按块证据选窄章节集合，再在集合内重排，降低全局标题噪声。",
        "hybrid_hier",
        SearchOptions(
            section_mode="evidence_topk",
            section_top_k=3,
        ),
    ),
    (
        "B5-k5",
        "两阶段：证据前 5 节",
        "比 k=3 保留更多召回空间，同时仍把证据弱势章节置于后方。",
        "hybrid_hier",
        SearchOptions(
            section_mode="evidence_topk",
            section_top_k=5,
        ),
    ),
)


def _metric_values(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "section": dict(metrics.get("section") or {}),
        "page": dict(metrics.get("page") or {}),
        "mrr@10": metrics.get("mrr@10", 0.0),
        "ndcg@3": metrics.get("ndcg@3", 0.0),
        "ancestor_hit@3": metrics.get("ancestor_hit@3", 0.0),
        "chapter_hit@3": metrics.get("chapter_hit@3", 0.0),
    }


def _aggregate(
    rows: Sequence[Mapping[str, Any]],
    *,
    backend: Optional[str] = None,
    split: Optional[str] = None,
    book_id: Optional[str] = None,
) -> Dict[str, Any]:
    selected = [
        row for row in rows
        if (backend is None or row["backend"] == backend)
        and (split is None or row["split"] == split)
        and (book_id is None or row["book_id"] == book_id)
    ]
    return _metric_values(aggregate_metrics([{"metrics": row["metrics"]} for row in selected]))


def _float(metrics: Mapping[str, Any], field: str) -> float:
    if field in {"mrr@10", "ndcg@3", "ancestor_hit@3", "chapter_hit@3"}:
        return float(metrics.get(field) or 0.0)
    group, name = field.split(".", 1)
    return float((metrics.get(group) or {}).get(name) or 0.0)


def _bootstrap(
    rows: Sequence[Mapping[str, Any]],
    baseline: Mapping[str, Mapping[str, Any]],
    *,
    backend: str,
    split: str,
    seed: int,
    iterations: int,
) -> List[Dict[str, Any]]:
    result = []
    by_qid = {
        row["qid"]: row
        for row in rows
        if row["backend"] == backend and row["split"] == split
    }
    qids = sorted(set(by_qid) & set(baseline))
    for metric in ("recall@3", "ndcg@3"):
        left = []
        right = []
        for qid in qids:
            row = by_qid[qid]
            base = baseline[qid]
            if metric == "recall@3":
                left.append(
                    float(row["metrics"]["section_recall"]["recall@3"])
                )
                right.append(
                    float(base["metrics"]["section_recall"]["recall@3"])
                )
            else:
                left.append(float(row["metrics"]["ndcg@3"]))
                right.append(float(base["metrics"]["ndcg@3"]))
        stat = bootstrap_pair(
            left,
            right,
            seed=seed,
            iterations=iterations,
        )
        result.append(
            {
                "backend": backend,
                "split": split,
                "metric": metric,
                **stat,
                "significant": not (
                    stat["ci95"][0] <= 0 <= stat["ci95"][1]
                ),
            }
        )
    return result


def _run_variant(
    *,
    backend_name: str,
    backend: RetrievalBackend,
    datasets: Sequence[Mapping[str, Any]],
    gateway: ModelGateway,
    mode: str,
    options: SearchOptions,
    variant: str,
    hierarchies: Mapping[Tuple[str, str], Mapping[str, Mapping[str, Any]]],
    questions_filter=None,
) -> List[Dict[str, Any]]:
    rows = []
    for dataset in datasets:
        questions, _ = _dataset_questions(dataset, include_unreviewed=True)
        hierarchy = hierarchies[(backend_name, dataset["book_id"])]
        for question in questions:
            if questions_filter and question["qid"] not in questions_filter:
                continue
            response = search(
                "",
                question["text"],
                top_k=10,
                mode=mode,
                book_ids=[dataset["book_id"]],
                gateway=gateway,
                backend=backend,
                options=options,
            )
            rows.append(
                {
                    "variant": variant,
                    "backend": backend_name,
                    "mode": mode,
                    "book_id": dataset["book_id"],
                    "qid": question["qid"],
                    "split": stable_split(question["gold"]["chunk_id"]),
                    "question": question,
                    "hits": response.get("hits", []),
                    "metrics": evaluate_rankings(
                        question,
                        response.get("hits", []),
                        hierarchy=hierarchy,
                    ),
                    "took_ms": response.get("took_ms"),
                    "warnings": response.get("warnings", []),
                    "error": response.get("error"),
                }
            )
    return rows


def _choose_a(
    tables: Mapping[str, Any],
    *,
    sqlite_r3: float,
) -> Tuple[str, str, str]:
    eligible = [
        name
        for name, _label, _variant in A_VARIANTS
        if tables[name]["dev"]["es"]["section"].get("recall@3", 0.0)
        >= sqlite_r3 * 0.95
    ]
    if not eligible:
        eligible = [name for name, _label, _variant in A_VARIANTS]
    order = {name: index for index, (name, _label, _variant) in enumerate(A_VARIANTS)}
    selected = max(
        eligible,
        key=lambda name: (
            tables[name]["dev"]["es"]["section"].get("recall@3", 0.0),
            tables[name]["dev"]["es"].get("mrr@10", 0.0),
            -order[name],
        ),
    )
    selected_variant = next(
        variant
        for name, _label, variant in A_VARIANTS
        if name == selected
    )
    reason = (
        "开发集 ES 节 Recall@3=%s、MRR=%s；SQLite 基准的 95%% 门槛为 %s。"
        % (
            tables[selected]["dev"]["es"]["section"]["recall@3"],
            tables[selected]["dev"]["es"]["mrr@10"],
            round(sqlite_r3 * 0.95, 4),
        )
    )
    return selected, selected_variant, reason


def _choose_b(
    tables: Mapping[str, Any],
    significance: Sequence[Mapping[str, Any]],
) -> Tuple[str, str, SearchOptions]:
    candidates = [name for name, *_rest in B_VARIANTS if name != "B0"]
    dev_score = {}
    for name in candidates:
        values = [
            tables[name]["dev"][backend]["section"].get("recall@3", 0.0)
            for backend in ("es", "sqlite")
        ]
        dev_score[name] = sum(values) / 2.0
    dev_best = max(
        candidates,
        key=lambda name: (dev_score[name], -candidates.index(name)),
    )
    test_stats = [
        row
        for row in significance
        if row["split"] == "test"
        and row["variant"] == dev_best
        and row["metric"] == "recall@3"
    ]
    accepted = all(
        row["diff"] > 0 and row["ci95"][0] >= 0
        for row in test_stats
    ) and len(test_stats) == 2
    if not accepted:
        selected = "B0"
    else:
        selected = dev_best
    options = next(options for name, _label, _why, _mode, options in B_VARIANTS if name == selected)
    reason = (
            "开发集两后端平均节 Recall@3 最高的是 %s；测试集配对 bootstrap %s。"
        % (
            dev_best,
            "在两个后端均满足点估计更高且 CI 下界不低于 0"
            if accepted
            else "未同时满足点估计更高且 CI 下界不低于 0，因此回退 B0",
        )
    )
    return selected, reason, options


def _before_after(
    baseline_rows: Sequence[Mapping[str, Any]],
    final_rows: Sequence[Mapping[str, Any]],
    hierarchies: Mapping[Tuple[str, str], Mapping[str, Mapping[str, Any]]],
) -> Dict[str, Any]:
    old = {}
    for row in baseline_rows:
        key = (
            row["backend"],
            row["mode"],
            row["question"]["gold"]["chunk_id"],
            row["question"]["text"],
        )
        old[key] = row
    new = {
        (
            row["backend"],
            row["mode"],
            row["question"]["gold"]["chunk_id"],
            row["question"]["text"],
        ): row
        for row in final_rows
    }
    common = set(old) & set(new)
    table = {}
    for book_id in sorted({key[2].split(":")[0] for key in common}):
        for stage in ("dev", "test", "all"):
            for backend in ("es", "sqlite"):
                for mode in ("bm25", "vector", "hybrid", "hybrid_hier"):
                    before = []
                    after = []
                    for key in common:
                        row = new[key]
                        if (
                            row["book_id"] != book_id
                            or key[0] != backend
                            or key[1] != mode
                        ):
                            continue
                        if stage != "all" and row["split"] != stage:
                            continue
                        old_row = old[key]
                        before.append(
                            {
                                "metrics": evaluate_rankings(
                                    old_row["question"],
                                    old_row.get("hits", []),
                                    hierarchy=hierarchies[
                                        (key[0], row["book_id"])
                                    ],
                                )
                            }
                        )
                        after.append({"metrics": row["metrics"]})
                    table.setdefault(book_id, {}).setdefault(
                        stage,
                        {},
                    ).setdefault(backend, {})[mode] = {
                        "before": _metric_values(aggregate_metrics(before)),
                        "after": _metric_values(aggregate_metrics(after)),
                        "common_questions": len(after),
                    }
    deltas = {}
    for backend in ("es", "sqlite"):
        for mode in ("hybrid", "hybrid_hier"):
            repaired = []
            introduced = []
            for key in sorted(common):
                if key[0] != backend or key[1] != mode:
                    continue
                old_hit = bool(
                    old[key]["metrics"]["section_recall"]["recall@3"]
                )
                new_hit = bool(
                    new[key]["metrics"]["section_recall"]["recall@3"]
                )
                if not old_hit and new_hit:
                    repaired.append(new[key]["qid"])
                elif old_hit and not new_hit:
                    introduced.append(new[key]["qid"])
            deltas["%s:%s" % (backend, mode)] = {
                "repaired": repaired,
                "introduced": introduced,
            }
    return {"tables": table, "qid_deltas": deltas}


def run_p3b2_experiments(
    datasets: Sequence[Mapping[str, Any]],
    *,
    backends: Mapping[str, RetrievalBackend],
    gateway: ModelGateway,
    baseline_path: str,
    output_dir: str,
    seed: int = 20261209,
    bootstrap_iterations: int = 2000,
) -> Dict[str, Any]:
    """Run A/B candidates and write the P3b-2 report."""
    started = time.monotonic()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    query_texts = sorted(
        {
            question["text"]
            for dataset in datasets
            for question in _dataset_questions(dataset, include_unreviewed=True)[0]
        }
    )
    gateway.embed(query_texts)
    hierarchies = {
        (backend_name, dataset["book_id"]): backend.get_all_nodes(
            [dataset["book_id"]]
        )
        for backend_name, backend in backends.items()
        for dataset in datasets
    }

    a_rows = {}
    a_tables = {}
    for candidate, label, variant in A_VARIANTS:
        rows = []
        for backend_name, backend in backends.items():
            rows.extend(
                _run_variant(
                    backend_name=backend_name,
                    backend=backend,
                    datasets=datasets,
                    gateway=gateway,
                    mode="bm25",
                    options=SearchOptions(bm25_variant=variant),
                    variant=candidate,
                    hierarchies=hierarchies,
                )
            )
        a_rows[candidate] = rows
        a_tables[candidate] = {
            split: {
                backend: _aggregate(rows, backend=backend, split=None if split == "all" else split)
                for backend in ("es", "sqlite")
            }
            for split in ("dev", "test", "all")
        }

    sqlite_r3 = a_tables["A1"]["dev"]["sqlite"]["section"]["recall@3"]
    a_selected_name, bm25_variant, a_reason = _choose_a(
        a_tables,
        sqlite_r3=sqlite_r3,
    )

    b_rows = {}
    b_tables = {}
    b_significance = []
    for name, label, why, mode, raw_options in B_VARIANTS:
        options = SearchOptions(
            **{
                **raw_options.__dict__,
                "bm25_variant": bm25_variant,
            }
        )
        rows = []
        for backend_name, backend in backends.items():
            rows.extend(
                _run_variant(
                    backend_name=backend_name,
                    backend=backend,
                    datasets=datasets,
                    gateway=gateway,
                    mode=mode,
                    options=options,
                    variant=name,
                    hierarchies=hierarchies,
                )
            )
        b_rows[name] = rows
        b_tables[name] = {
            split: {
                backend: _aggregate(rows, backend=backend, split=None if split == "all" else split)
                for backend in ("es", "sqlite")
            }
            for split in ("dev", "test", "all")
        }
        if name != "B0":
            baseline = {
                row["qid"]: row
                for row in b_rows["B0"]
            }
            for split in ("test",):
                for backend in ("es", "sqlite"):
                    for row in _bootstrap(
                        rows,
                        baseline,
                        backend=backend,
                        split=split,
                        seed=seed,
                        iterations=bootstrap_iterations,
                    ):
                        b_significance.append({"variant": name, **row})

    b_selected, b_reason, final_options = _choose_b(
        b_tables,
        b_significance,
    )
    final_options = SearchOptions(
        **{
            **final_options.__dict__,
            "bm25_variant": bm25_variant,
        }
    )

    final_rows = []
    for backend_name, backend in backends.items():
        for mode in ("bm25", "vector", "hybrid", "hybrid_hier"):
            options = (
                final_options
                if mode == "hybrid_hier"
                else SearchOptions(bm25_variant=bm25_variant)
            )
            final_rows.extend(
                _run_variant(
                    backend_name=backend_name,
                    backend=backend,
                    datasets=datasets,
                    gateway=gateway,
                    mode=mode,
                    options=options,
                    variant="final",
                    hierarchies=hierarchies,
                )
            )

    baseline_rows = [
        json.loads(line)
        for line in Path(baseline_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    comparison = _before_after(
        baseline_rows,
        final_rows,
        hierarchies,
    )
    final_tables = {
        split: {
            backend: {
                mode: _aggregate(
                    [
                        row for row in final_rows
                        if row["backend"] == backend and row["mode"] == mode
                    ],
                    split=None if split == "all" else split,
                )
                for mode in ("bm25", "vector", "hybrid", "hybrid_hier")
            }
            for backend in ("es", "sqlite")
        }
        for split in ("dev", "test", "all")
    }
    report = {
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": seed,
        "a": {
            "variants": [
                {"name": name, "label": label, "variant": variant}
                for name, label, variant in A_VARIANTS
            ],
            "tables": a_tables,
            "selected": a_selected_name,
            "selected_variant": bm25_variant,
            "reason": a_reason,
        },
        "b": {
            "variants": [
                {
                    "name": name,
                    "label": label,
                    "motivation": why,
                    "mode": mode,
                    "options": options.__dict__,
                }
                for name, label, why, mode, options in B_VARIANTS
            ],
            "tables": b_tables,
            "significance": b_significance,
            "selected": b_selected,
            "reason": b_reason,
        },
        "final": final_tables,
        "before_after_common": comparison,
        "cost": {
            "llm_calls": 0,
            "embedding_calls": gateway.calls.get("embedding", 0),
            "embedding_tokens": sum(
                int((record.get("usage") or {}).get("total_tokens") or 0)
                for record in gateway.call_records
                if record.get("channel") == "embedding"
            ),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        },
    }
    _write_outputs(report, out, final_rows, gateway)
    return report


def _write_outputs(
    report: Mapping[str, Any],
    out: Path,
    final_rows: Sequence[Mapping[str, Any]],
    gateway: ModelGateway,
) -> None:
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(
        _render_report(report, final_rows),
        encoding="utf-8",
    )
    with (out / "per_query.jsonl").open("w", encoding="utf-8") as stream:
        for row in final_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "llm_calls.jsonl").write_text(
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in gateway.call_records
        ),
        encoding="utf-8",
    )


def complete_from_candidate_report(
    datasets: Sequence[Mapping[str, Any]],
    *,
    backends: Mapping[str, RetrievalBackend],
    gateway: ModelGateway,
    baseline_path: str,
    output_dir: str,
    candidate_report_path: str,
    final_rows_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run only the final comparison using an already-computed candidate report."""
    started = time.monotonic()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads(
        Path(candidate_report_path).read_text(encoding="utf-8")
    )
    bm25_variant = report["a"]["selected_variant"]
    selected_b, b_reason, _selected_options = _choose_b(
        report["b"]["tables"],
        report["b"]["significance"],
    )
    report["b"]["selected"] = selected_b
    report["b"]["reason"] = b_reason
    selected_entry = next(
        item for item in B_VARIANTS
        if item[0] == selected_b
    )
    final_options = SearchOptions(
        **{
            **selected_entry[4].__dict__,
            "bm25_variant": bm25_variant,
        }
    )
    hierarchies = {
        (backend_name, dataset["book_id"]): backend.get_all_nodes(
            [dataset["book_id"]]
        )
        for backend_name, backend in backends.items()
        for dataset in datasets
    }
    if final_rows_path:
        final_rows = [
            json.loads(line)
            for line in Path(final_rows_path).read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
    else:
        query_texts = sorted(
            {
                question["text"]
                for dataset in datasets
                for question in _dataset_questions(
                    dataset,
                    include_unreviewed=True,
                )[0]
            }
        )
        gateway.embed(query_texts)
        final_rows = []
        for backend_name, backend in backends.items():
            for mode in ("bm25", "vector", "hybrid", "hybrid_hier"):
                options = (
                    final_options
                    if mode == "hybrid_hier"
                    else SearchOptions(bm25_variant=bm25_variant)
                )
                final_rows.extend(
                    _run_variant(
                        backend_name=backend_name,
                        backend=backend,
                        datasets=datasets,
                        gateway=gateway,
                        mode=mode,
                        options=options,
                        variant="final",
                        hierarchies=hierarchies,
                    )
                )
    baseline_rows = [
        json.loads(line)
        for line in Path(baseline_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report["before_after_common"] = _before_after(
        baseline_rows,
        final_rows,
        hierarchies,
    )
    report["final"] = {
        split: {
            backend: {
                mode: _aggregate(
                    [
                        row for row in final_rows
                        if row["backend"] == backend and row["mode"] == mode
                    ],
                    split=None if split == "all" else split,
                )
                for mode in ("bm25", "vector", "hybrid", "hybrid_hier")
            }
            for backend in ("es", "sqlite")
        }
        for split in ("dev", "test", "all")
    }
    report["b"]["variants"] = [
        {
            "name": name,
            "label": label,
            "motivation": why,
            "mode": mode,
            "options": options.__dict__,
        }
        for name, label, why, mode, options in B_VARIANTS
    ]
    report["cost"]["embedding_calls"] += gateway.calls.get("embedding", 0)
    report["cost"]["embedding_tokens"] += sum(
        int((record.get("usage") or {}).get("total_tokens") or 0)
        for record in gateway.call_records
        if record.get("channel") == "embedding"
    )
    report["cost"]["elapsed_seconds"] = round(
        float(report["cost"].get("elapsed_seconds") or 0)
        + time.monotonic()
        - started,
        3,
    )
    _write_outputs(report, out, final_rows, gateway)
    return report


def _render_report(
    report: Mapping[str, Any],
    final_rows: Sequence[Mapping[str, Any]],
) -> str:
    lines = [
        "# P3b-2 检索修复实验",
        "",
        "- A 选择：`%s`；%s" % (
            report["a"]["selected"],
            report["a"]["reason"],
        ),
        "- B 选择：`%s`；%s" % (
            report["b"]["selected"],
            report["b"]["reason"],
        ),
        "",
        "## A：BM25 候选",
        "",
        "| 候选 | 设计 | ES dev R@3 | ES dev MRR | ES test R@3 | SQLite dev R@3 | 最终 ES 95% 门槛 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    sqlite_r3 = report["a"]["tables"]["A1"]["dev"]["sqlite"]["section"]["recall@3"]
    for item in report["a"]["variants"]:
        table = report["a"]["tables"][item["name"]]
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s |" % (
                item["name"],
                item["label"],
                table["dev"]["es"]["section"]["recall@3"],
                table["dev"]["es"]["mrr@10"],
                table["test"]["es"]["section"]["recall@3"],
                table["dev"]["sqlite"]["section"]["recall@3"],
                round(sqlite_r3 * 0.95, 4),
            )
        )
    lines.extend(
        [
            "",
            "## B：层级候选",
            "",
            "| 变体 | 设计 | ES dev R@3 | ES test R@3 | ES test nDCG | SQLite dev R@3 | SQLite test R@3 | SQLite test nDCG |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in report["b"]["variants"]:
        table = report["b"]["tables"][item["name"]]
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                item["name"],
                item["label"],
                table["dev"]["es"]["section"]["recall@3"],
                table["test"]["es"]["section"]["recall@3"],
                table["test"]["es"]["ndcg@3"],
                table["dev"]["sqlite"]["section"]["recall@3"],
                table["test"]["sqlite"]["section"]["recall@3"],
                table["test"]["sqlite"]["ndcg@3"],
            )
        )
    lines.extend(
        [
            "",
            "## B 测试集显著性",
            "",
            "| 变体 | 后端 | 指标 | 差值 | 95% CI | 判断 |",
            "|---|---|---|---:|---|---|",
        ]
    )
    for row in report["b"]["significance"]:
        lines.append(
            "| %s | %s | %s | %s | [%s, %s] | %s |" % (
                row["variant"],
                row["backend"],
                row["metric"],
                row["diff"],
                row["ci95"][0],
                row["ci95"][1],
                "显著" if row["significant"] else "差异不显著",
            )
        )
    lines.extend(["", "## 最终主表", ""])
    for split in ("dev", "test", "all"):
        lines.extend(
            [
                "### %s" % ("全量" if split == "all" else split),
                "",
                "| 后端 | 方式 | 书 | 节 R@1 | 节 R@3 | 节 R@5 | 节 R@10 | MRR | nDCG@3 | 页 R@1 | 页 R@3 | ancestor@3 | chapter@3 |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for backend in ("es", "sqlite"):
            for mode in ("bm25", "vector", "hybrid", "hybrid_hier"):
                for book_id in ("physics-1", "shiji-selected"):
                    selected = [
                        row for row in final_rows
                        if row["backend"] == backend
                        and row["mode"] == mode
                        and row["book_id"] == book_id
                        and (split == "all" or row["split"] == split)
                    ]
                    if not selected:
                        continue
                    metrics = _metric_values(
                        aggregate_metrics(
                            [{"metrics": row["metrics"]} for row in selected]
                        )
                    )
                    lines.append(
                        "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                            backend,
                            mode,
                            book_id,
                            metrics["section"].get("recall@1"),
                            metrics["section"].get("recall@3"),
                            metrics["section"].get("recall@5"),
                            metrics["section"].get("recall@10"),
                            metrics["mrr@10"],
                            metrics["ndcg@3"],
                            metrics["page"].get("recall@1"),
                            metrics["page"].get("recall@3"),
                            metrics["ancestor_hit@3"],
                            metrics["chapter_hit@3"],
                        )
                    )
        lines.append("")

    lines.extend(["## 前后对比（共同问题）", ""])
    for book_id, stages in report["before_after_common"]["tables"].items():
        lines.extend(
            [
                "### %s" % book_id,
                "",
                "| 阶段 | 后端:方式 | 版本 | R@1 | R@3 | R@5 | R@10 | MRR | nDCG | 页 R@1 | 页 R@3 | ancestor@3 | chapter@3 | 共同题数 |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for stage in ("dev", "test", "all"):
            for backend in ("es", "sqlite"):
                for mode in ("bm25", "vector", "hybrid", "hybrid_hier"):
                    current = stages[stage][backend][mode]
                    for version in ("before", "after"):
                        metrics = current[version]
                        lines.append(
                            "| %s | %s:%s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                                stage,
                                backend,
                                mode,
                                version,
                                metrics["section"].get("recall@1"),
                                metrics["section"].get("recall@3"),
                                metrics["section"].get("recall@5"),
                                metrics["section"].get("recall@10"),
                                metrics["mrr@10"],
                                metrics["ndcg@3"],
                                metrics["page"].get("recall@1"),
                                metrics["page"].get("recall@3"),
                                metrics["ancestor_hit@3"],
                                metrics["chapter_hit@3"],
                                current["common_questions"],
                            )
                        )
    lines.extend(
        [
            "",
            "注意：before/after 只使用 v3 与新版共同的问题；新增题只出现在最终主表中。",
            "",
            "## ES / SQLite 对等性",
            "",
        ]
    )
    for split in ("dev", "test", "all"):
        lines.extend(
            [
                "### %s" % ("全量" if split == "all" else split),
                "",
                "| 方式 | ES R@3 | SQLite R@3 | ES nDCG@3 | SQLite nDCG@3 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for mode in ("bm25", "vector", "hybrid", "hybrid_hier"):
            es_metrics = _aggregate(
                final_rows,
                backend="es",
                split=None if split == "all" else split,
            )
            sqlite_metrics = _aggregate(
                final_rows,
                backend="sqlite",
                split=None if split == "all" else split,
            )
            es_metrics = {
                "section": {
                    "recall@3": _aggregate(
                        [
                            row for row in final_rows
                            if row["backend"] == "es" and row["mode"] == mode
                        ],
                        split=None if split == "all" else split,
                    )["section"].get("recall@3", 0.0)
                },
                "ndcg@3": _aggregate(
                    [
                        row for row in final_rows
                        if row["backend"] == "es" and row["mode"] == mode
                    ],
                    split=None if split == "all" else split,
                )["ndcg@3"],
            }
            sqlite_metrics = {
                "section": {
                    "recall@3": _aggregate(
                        [
                            row for row in final_rows
                            if row["backend"] == "sqlite" and row["mode"] == mode
                        ],
                        split=None if split == "all" else split,
                    )["section"].get("recall@3", 0.0)
                },
                "ndcg@3": _aggregate(
                    [
                        row for row in final_rows
                        if row["backend"] == "sqlite" and row["mode"] == mode
                    ],
                    split=None if split == "all" else split,
                )["ndcg@3"],
            }
            lines.append(
                "| %s | %s | %s | %s | %s |" % (
                    mode,
                    es_metrics["section"].get("recall@3"),
                    sqlite_metrics["section"].get("recall@3"),
                    es_metrics["ndcg@3"],
                    sqlite_metrics["ndcg@3"],
                )
            )
        lines.append("")
    lines.extend(
        [
            "## 修复/新增失败",
            "",
            "```json",
            json.dumps(
                report["before_after_common"]["qid_deltas"],
                ensure_ascii=False,
                indent=2,
            ),
            "```",
            "",
            "## 成本",
            "",
            "- LLM：%s" % report["cost"]["llm_calls"],
            "- Embedding 调用：%s；token：%s" % (
                report["cost"]["embedding_calls"],
                report["cost"]["embedding_tokens"],
            ),
            "- 耗时：%s 秒" % report["cost"]["elapsed_seconds"],
        ]
    )
    return "\n".join(lines) + "\n"


def p3b2_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="pdfbookparser eval-retrieval-p3b2")
    parser.add_argument("--dataset", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidates")
    parser.add_argument("--final-per-query")
    parser.add_argument("--config")
    parser.add_argument("--db", default="output/index/library.db")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--es-url")
    parser.add_argument("--es-index-prefix")
    parser.add_argument("--es-analyzer")
    parser.add_argument("--es-use-proxy")
    parser.add_argument("--es-timeout", type=float)
    args = parser.parse_args(list(argv) if argv is not None else None)
    config = Config.load(
        config_path=args.config,
        overrides={
            "es_url": args.es_url,
            "es_index_prefix": args.es_index_prefix,
            "es_analyzer": args.es_analyzer,
            "es_use_proxy": args.es_use_proxy,
            "es_timeout": args.es_timeout,
        },
    )
    from .retrieval.backend import create_backend

    backends = {
        "es": create_backend("es", args.db, create=False, config=config),
        "sqlite": create_backend("sqlite", args.db, create=False, config=config),
    }
    gateway = ModelGateway(config)
    try:
        datasets = [
            json.loads(Path(path).read_text(encoding="utf-8"))
            for path in args.dataset
        ]
        if args.candidates:
            complete_from_candidate_report(
                datasets,
                backends=backends,
                gateway=gateway,
                baseline_path=args.baseline,
                output_dir=args.out,
                candidate_report_path=args.candidates,
                final_rows_path=args.final_per_query,
            )
        else:
            run_p3b2_experiments(
                datasets,
                backends=backends,
                gateway=gateway,
                baseline_path=args.baseline,
                output_dir=args.out,
                seed=args.seed,
                bootstrap_iterations=args.bootstrap_iterations,
            )
    finally:
        for backend in backends.values():
            backend.close()
    print(json.dumps({"report": str(Path(args.out) / "report.md")}, ensure_ascii=False))
    return 0
