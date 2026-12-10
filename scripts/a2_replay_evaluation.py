#!/usr/bin/env python3
"""Run the A2 zero-cost replay matrix and write a local evidence report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdfbookparser.evaluation import evaluate_run, load_gold, resolve_run
from pdfbookparser.replay import (
    compare_matching,
    replay_artifacts,
)

BOOK_SPECS = [
    {
        "book": "dl-nlp",
        "mode": "offline",
        "artifacts": "hardcase/dl-nlp/offline.artifacts",
        "gold": "hardcase/gold/dl-nlp.json",
    },
    {
        "book": "dl-nlp",
        "mode": "online-vlm",
        "artifacts": "hardcase/dl-nlp/online-vlm.artifacts",
        "gold": "hardcase/gold/dl-nlp.json",
    },
    {
        "book": "dl-intro",
        "mode": "offline",
        "artifacts": "hardcase/dl-intro/offline.artifacts",
        "gold": "hardcase/gold/dl-intro.json",
    },
    {
        "book": "dl-intro",
        "mode": "online-vlm",
        "artifacts": "hardcase/dl-intro/online-vlm.artifacts",
        "gold": "hardcase/gold/dl-intro.json",
    },
    {
        "book": "gaoshu-7",
        "mode": "offline",
        "artifacts": "hardcase/gaoshu-7/offline.artifacts",
        "gold": "hardcase/gold/gaoshu-7.json",
    },
    {
        "book": "gaoshu-7",
        "mode": "online-vlm",
        "artifacts": "hardcase/gaoshu-7/online-vlm.artifacts",
        "gold": "hardcase/gold/gaoshu-7.json",
    },
    {
        "book": "physics-1",
        "mode": "offline",
        "artifacts": "普通高中教科书·物理必修/offline-v2.artifacts",
        "gold": "eval/gold/physics-1.json",
    },
    {
        "book": "physics-1",
        "mode": "online-vlm",
        "artifacts": "普通高中教科书·物理必修/online-vlm.artifacts",
        "gold": "eval/gold/physics-1.json",
    },
    {
        "book": "shiji-selected",
        "mode": "offline",
        "artifacts": "shiji/offline-v2.artifacts",
        "gold": "eval/gold/shiji-selected.json",
    },
    {
        "book": "shiji-selected",
        "mode": "online-vlm",
        "artifacts": "shiji/online-vlm.artifacts",
        "gold": "eval/gold/shiji-selected.json",
    },
]

CONFIG_LABELS = ("G0", "G20", "DP", "DPW")


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _iter_specs(source_output: Path):
    for spec in BOOK_SPECS:
        yield {
            **spec,
            "artifacts_path": source_output / spec["artifacts"],
            "gold_path": source_output / spec["gold"],
        }


def _validate_replay(
    source_output: Path,
    output: Path,
    config_path: Optional[str],
    embedding_caches: Dict[Tuple[str, str], Dict[str, List[float]]],
) -> Dict[str, Any]:
    rows = []
    for spec in _iter_specs(source_output):
        key = (spec["book"], spec["mode"])
        cache = embedding_caches.setdefault(key, {})
        target = output / "validation" / spec["book"] / spec["mode"]
        print(
            "validate %s %s" % (spec["book"], spec["mode"]),
            file=sys.stderr,
            flush=True,
        )
        replay = replay_artifacts(
            str(spec["artifacts_path"]),
            str(target),
            config_path=config_path,
            matcher_mode="greedy",
            dp_window=0,
            max_lookahead=0,
            embedding_cache=cache,
        )
        comparison = compare_matching(
            str(spec["artifacts_path"]),
            replay["artifacts_dir"],
        )
        rows.append(
            {
                "book": spec["book"],
                "mode": spec["mode"],
                **comparison,
                "embedding_calls": replay["embedding_calls"],
                "embedding_usage": replay["embedding_usage"],
                "elapsed_seconds": replay["elapsed_seconds"],
            }
        )
        if not comparison["equal"]:
            break
    result = {
        "all_equal": len(rows) == len(BOOK_SPECS)
        and all(row["equal"] for row in rows),
        "group_count": len(rows),
        "groups": rows,
    }
    _write_json(output / "replay-validation.json", result)
    return result


def _content_shape(artifact_dir: Path) -> Tuple[int, int]:
    data = _read_json(artifact_dir / "04_matching.json")
    return (
        len(data.get("toc_titles") or []),
        int((data.get("stats") or {}).get("content_count") or 0),
    )


def _configurations(catalog_count: int, content_count: int):
    window = max(20, round(4 * content_count / float(catalog_count)))
    return [
        ("G0", "greedy", 0, 0),
        ("G20", "greedy", 20, 0),
        ("DP", "dp", 0, 0),
        ("DPW", "dp", 0, window),
    ]


def _row_metric(
    spec: Dict[str, Any],
    label: str,
    replay: Dict[str, Any],
    evaluated: Dict[str, Any],
    dp_window: int,
) -> Dict[str, Any]:
    anchor = evaluated["anchor_accuracy"]
    matching = _read_json(
        Path(replay["artifacts_dir"]) / "04_matching.json"
    )
    stats = matching.get("stats") or {}
    return {
        "book": spec["book"],
        "mode": spec["mode"],
        "config": label,
        "matcher_mode": replay["matcher_mode"],
        "max_lookahead": replay["max_lookahead"],
        "dp_window": dp_window,
        "catalog_count": int(stats.get("catalog_count") or 0),
        "evaluated_starting_pages": anchor["evaluated"],
        "starting_page_exact": anchor["exact"],
        "starting_page_exact_accuracy": anchor["exact_accuracy"],
        "starting_page_within_one": anchor["within_one"],
        "starting_page_within_one_accuracy": anchor[
            "within_one_accuracy"
        ],
        "strong": replay["strong"],
        "weak": replay["weak"],
        "none": int(stats.get("unmatched_catalog_count") or 0),
        "inferred_nodes": replay["inferred"],
        "tree_invariant_violations": replay["invariant_violations"],
        "entry_f1": evaluated["entry_extraction"]["f1"],
        "level_accuracy": evaluated["level_accuracy"]["accuracy"],
        "elapsed_seconds": replay["elapsed_seconds"],
        "embedding_calls": replay["embedding_calls"],
        "embedding_usage": replay["embedding_usage"],
        "result_json": replay["result_json"],
        "artifacts_dir": replay["artifacts_dir"],
    }


def _match_map(artifact_dir: Path) -> Dict[str, Any]:
    data = _read_json(artifact_dir / "04_matching.json")
    matched = {
        int(row["toc_index"]): row
        for row in data.get("matches") or []
    }
    titles = data.get("toc_titles") or []
    body = data.get("body_titles") or []
    target_counts: Dict[str, int] = {}
    for item in body:
        title = str(item.get("title") or "").strip()
        target_counts[title] = target_counts.get(title, 0) + 1
    return {
        "titles": titles,
        "body": body,
        "matched": matched,
        "target_counts": target_counts,
    }


def _page_for(match: Dict[str, Any] | None, body: List[Dict[str, Any]]) -> Any:
    if not match:
        return None
    index = int(match.get("content_index", -1))
    if 0 <= index < len(body):
        return body[index].get("pdf_page")
    return None


def _difference_reason(
    left: Dict[str, Any] | None,
    right: Dict[str, Any] | None,
    page_left: Any,
    page_right: Any,
    target_counts: Dict[str, int],
) -> str:
    if left is None and right is not None:
        return "DP 新增配对以保住后续对齐"
    if left is not None and right is None:
        return "DP 跳过贪心锚点"
    if left is None or right is None:
        return "其他"
    if left.get("kind") != right.get("kind"):
        return "强/弱配对类型变化"
    if (
        page_left is not None
        and page_right is not None
        and isinstance(page_left, int)
        and isinstance(page_right, int)
    ):
        target_title = str(right.get("content_title") or "")
        if target_counts.get(target_title, 0) > 1:
            return "重复标题候选竞争"
        if abs(page_left - page_right) >= 2:
            return "贪心配到了远处的候选标题"
        if page_left != page_right:
            return "相邻候选重排"
    return "正文序号调整"


def _differences(
    spec: Dict[str, Any],
    g0: Dict[str, Any],
    dp: Dict[str, Any],
) -> List[Dict[str, Any]]:
    left = _match_map(Path(g0["artifacts_dir"]))
    right = _match_map(Path(dp["artifacts_dir"]))
    rows = []
    for index, title in enumerate(left["titles"]):
        left_match = left["matched"].get(index)
        right_match = right["matched"].get(index)
        left_pair = (
            int(left_match.get("content_index", -1))
            if left_match
            else -1
        )
        right_pair = (
            int(right_match.get("content_index", -1))
            if right_match
            else -1
        )
        left_kind = str(left_match.get("kind") or "none") if left_match else "none"
        right_kind = str(right_match.get("kind") or "none") if right_match else "none"
        if (left_pair, left_kind) == (right_pair, right_kind):
            continue
        left_page = _page_for(left_match, left["body"])
        right_page = _page_for(right_match, right["body"])
        rows.append(
            {
                "book": spec["book"],
                "mode": spec["mode"],
                "entry_index": index,
                "entry_number": index + 1,
                "title": title,
                "g0_content_index": left_pair,
                "g0_page": left_page,
                "g0_kind": left_kind,
                "dp_content_index": right_pair,
                "dp_page": right_page,
                "dp_kind": right_kind,
                "reason": _difference_reason(
                    left_match,
                    right_match,
                    left_page,
                    right_page,
                    right["target_counts"],
                ),
            }
        )
    return rows


def _fixed_structure_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["book"], row["mode"]), []).append(row)
    result = []
    for (book, mode), configs in sorted(grouped.items()):
        entry = [row["entry_f1"] for row in configs]
        levels = [row["level_accuracy"] for row in configs]
        result.append(
            {
                "book": book,
                "mode": mode,
                "entry_f1": entry[0],
                "entry_f1_unchanged": max(entry) - min(entry) <= 1e-12,
                "level_accuracy": levels[0],
                "level_accuracy_unchanged": max(levels) - min(levels)
                <= 1e-12,
            }
        )
    return result


def _category_summary(differences: List[Dict[str, Any]]) -> Dict[str, int]:
    summary: Dict[str, int] = {}
    for row in differences:
        key = row["reason"]
        summary[key] = summary.get(key, 0) + 1
    return dict(sorted(summary.items(), key=lambda item: (-item[1], item[0])))


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return "%.4f" % value
    return str(value)


def _render_report(report: Dict[str, Any]) -> str:
    lines = [
        "# A2 单调对齐（DP）零成本重放评测",
        "",
        "- 日期：%s" % report["date"],
        "- 范围：5 本书 × 2 种已有模式 × 4 种配置，共 40 次重放。",
        "- 流程：目录抽取与页面分类均不重跑；只重放标题匹配、层级修正、目录树重建、内容回填和补目。",
        "- 在线模式只调用标题 Embedding，不调用 LLM/VLM。",
        "",
        "## 重放验证",
        "",
        "- 组数：%d；全部一致：%s。" % (
            report["replay_validation"]["group_count"],
            "是" if report["replay_validation"]["all_equal"] else "否",
        ),
        "",
        "| 书 | 模式 | 目录项 | content_index/kind 一致 | 差异数 | Embedding 调用 | 耗时(s) |",
        "|---|---|---:|:---:|---:|---:|---:|",
    ]
    for row in report["replay_validation"]["groups"]:
        lines.append(
            "| %s | %s | %d | %s | %d | %s | %.3f |"
            % (
                row["book"],
                row["mode"],
                row["catalog_count"],
                "是" if row["equal"] else "否",
                len(row["differences"]),
                row.get("embedding_calls"),
                row.get("elapsed_seconds", 0.0),
            )
        )

    lines.extend(
        [
            "",
            "## 主表",
            "",
            "| 书 | 模式 | 配置 | 起始页完全正确 | ±1 正确 | 强 | 弱 | 未匹配 | 补目 | 结构违反 | 耗时(s) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["rows"]:
        lines.append(
            "| %s | %s | %s | %d/%d (%s) | %d/%d (%s) | %d | %d | %d | %d | %d | %.3f |"
            % (
                row["book"],
                row["mode"],
                row["config"],
                row["starting_page_exact"],
                row["evaluated_starting_pages"],
                _fmt(row["starting_page_exact_accuracy"]),
                row["starting_page_within_one"],
                row["evaluated_starting_pages"],
                _fmt(row["starting_page_within_one_accuracy"]),
                row["strong"],
                row["weak"],
                row["none"],
                row["inferred_nodes"],
                row["tree_invariant_violations"],
                row["elapsed_seconds"],
            )
        )

    lines.extend(
        [
            "",
            "## 固定目录树指标",
            "",
            "以下指标在四种配置间应保持一致，用来证明重放没有重新抽取目录。",
            "",
            "| 书 | 模式 | 条目 F1 | F1 未变 | 层级准确率 | 层级准确率未变 |",
            "|---|---|---:|:---:|---:|:---:|",
        ]
    )
    for row in report["fixed_structure"]:
        lines.append(
            "| %s | %s | %s | %s | %s | %s |"
            % (
                row["book"],
                row["mode"],
                _fmt(row["entry_f1"]),
                "是" if row["entry_f1_unchanged"] else "否",
                _fmt(row["level_accuracy"]),
                "是" if row["level_accuracy_unchanged"] else "否",
            )
        )

    lines.extend(
        [
            "",
            "## G0 与 DP 差异汇总",
            "",
            "- 差异条目数：%d。" % len(report["differences"]),
        ]
    )
    for reason, count in report["difference_categories"].items():
        lines.append("- %s：%d。" % (reason, count))
    lines.extend(
        [
            "",
            "| 书 | 模式 | 条目 | 标题 | G0 正文序号/页 | DP 正文序号/页 | 原因 |",
            "|---|---|---:|---|---|---|---|",
        ]
    )
    for row in report["differences"]:
        lines.append(
            "| %s | %s | %d | %s | %s / %s | %s / %s | %s |"
            % (
                row["book"],
                row["mode"],
                row["entry_number"],
                row["title"],
                row["g0_content_index"],
                _fmt(row["g0_page"]),
                row["dp_content_index"],
                _fmt(row["dp_page"]),
                row["reason"],
            )
        )

    lines.extend(
        [
            "",
            "## 模型用量与建议",
            "",
            "- Embedding 调用：%d。" % report["model_usage"]["embedding_calls"],
            "- Embedding token：%s。" % json.dumps(
                report["model_usage"]["embedding_usage"],
                ensure_ascii=False,
                sort_keys=True,
            ),
            *(
                [
                    "- 本次任务累计 Embedding 调用：%d。"
                    % report["model_usage"]["task_total"][
                        "embedding_calls"
                    ],
                    "- 本次任务累计 Embedding token：%s。"
                    % json.dumps(
                        report["model_usage"]["task_total"][
                            "embedding_usage"
                        ],
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                ]
                if "task_total" in report["model_usage"]
                else []
            ),
            "- LLM 调用：0；VLM 调用：0。",
            "",
            "建议依据见 `report.json` 的 `recommendation` 字段；默认 `matcher_mode` 未改动。",
            "",
        ]
    )
    return "\n".join(lines)


def _recommendation(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_group: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_group.setdefault((row["book"], row["mode"]), {})[row["config"]] = row
    candidates = {}
    for label in ("DP", "DPW"):
        non_regression = all(
            configs[label]["starting_page_exact"] >= configs["G0"]["starting_page_exact"]
            for configs in by_group.values()
        )
        invariant_ok = all(
            configs[label]["tree_invariant_violations"]
            <= configs["G0"]["tree_invariant_violations"]
            for configs in by_group.values()
        )
        hardcase_gains = []
        for (book, mode), configs in by_group.items():
            if book in {"dl-nlp", "dl-intro", "gaoshu-7"}:
                hardcase_gains.append(
                    configs[label]["starting_page_exact"]
                    - configs["G0"]["starting_page_exact"]
                )
        candidates[label] = {
            "no_exact_regression": non_regression,
            "invariants_not_increased": invariant_ok,
            "largest_hardcase_gain": max(hardcase_gains or [0]),
            "switch_recommended": bool(
                non_regression
                and invariant_ok
                and max(hardcase_gains or [0]) >= 3
            ),
        }
    selected = [
        label
        for label, value in candidates.items()
        if value["switch_recommended"]
    ]
    return {
        "candidates": candidates,
        "recommended": selected,
        "default_changed": False,
    }


def run_matrix(
    source_output: Path,
    output: Path,
    config_path: Optional[str],
) -> Dict[str, Any]:
    embedding_caches: Dict[Tuple[str, str], Dict[str, List[float]]] = {}
    validation = _validate_replay(
        source_output,
        output,
        config_path,
        embedding_caches,
    )
    if not validation["all_equal"]:
        raise RuntimeError("G0 重放一致性验证失败，停止配置对比")

    gold_cache: Dict[Path, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    differences: List[Dict[str, Any]] = []
    for spec in _iter_specs(source_output):
        key = (spec["book"], spec["mode"])
        catalog_count, content_count = _content_shape(spec["artifacts_path"])
        configs = _configurations(catalog_count, content_count)
        gold_path = spec["gold_path"]
        gold = gold_cache.setdefault(gold_path, load_gold(str(gold_path)))
        group_results = {}
        for label, matcher_mode, lookahead, window in configs:
            print(
                "replay %s %s %s" % (spec["book"], spec["mode"], label),
                file=sys.stderr,
                flush=True,
            )
            target = output / "runs" / spec["book"] / spec["mode"] / label
            replay = replay_artifacts(
                str(spec["artifacts_path"]),
                str(target),
                config_path=config_path,
                matcher_mode=matcher_mode,
                dp_window=window,
                max_lookahead=lookahead,
                embedding_cache=embedding_caches.setdefault(key, {}),
            )
            evaluated = evaluate_run(
                gold,
                resolve_run(replay["result_json"]),
            )
            row = _row_metric(
                spec,
                label,
                replay,
                evaluated,
                window,
            )
            rows.append(row)
            group_results[label] = row
        differences.extend(
            _differences(spec, group_results["G0"], group_results["DP"])
        )

    fixed_structure = _fixed_structure_rows(rows)
    validation_usage: Dict[str, int] = {}
    validation_calls = 0
    for group in validation["groups"]:
        validation_calls += int(group.get("embedding_calls") or 0)
        for name, value in (group.get("embedding_usage") or {}).items():
            validation_usage[name] = validation_usage.get(name, 0) + int(value)
    matrix_usage: Dict[str, int] = {}
    matrix_calls = 0
    for row in rows:
        matrix_calls += row["embedding_calls"]
        for name, value in row["embedding_usage"].items():
            matrix_usage[name] = matrix_usage.get(name, 0) + int(value)
    embedding_usage = {
        name: validation_usage.get(name, 0) + matrix_usage.get(name, 0)
        for name in sorted(set(validation_usage) | set(matrix_usage))
    }
    date_parts = output.name.split("-")
    report = {
        "date": "-".join(date_parts[:3]) if len(date_parts) >= 3 else output.name,
        "replay_validation": validation,
        "rows": rows,
        "fixed_structure": fixed_structure,
        "differences": differences,
        "difference_categories": _category_summary(differences),
        "model_usage": {
            "embedding_calls": validation_calls + matrix_calls,
            "embedding_usage": embedding_usage,
            "llm_calls": 0,
            "vlm_calls": 0,
        },
        "recommendation": _recommendation(rows),
    }
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "report.json", report)
    (output / "report.md").write_text(
        _render_report(report),
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="运行 A2 artifacts 零成本重放评测",
    )
    parser.add_argument("--source-output", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", help="在线标题向量连接配置")
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="只做 10 组 G0 重放一致性验证",
    )
    args = parser.parse_args()
    source_output = Path(args.source_output).resolve()
    output = Path(args.output).resolve()
    embedding_caches: Dict[Tuple[str, str], Dict[str, List[float]]] = {}
    try:
        if args.validation_only:
            result = _validate_replay(
                source_output,
                output,
                args.config,
                embedding_caches,
            )
        else:
            result = run_matrix(source_output, output, args.config)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if (
            result.get("all_equal", True)
            if args.validation_only
            else True
        ) else 2
    except Exception as exc:
        print("A2 评测失败: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
