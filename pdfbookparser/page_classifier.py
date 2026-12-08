"""页面类型识别与双模型融合。

流程对应专利步骤 S30：

1. LLM 读取“上一页 / 当前页 / 下一页”文本，输出当前页类型与置信度；
2. VLM 读取页面图像，输出页面类型与置信度；
3. 对两个目录页码序列做并集最长连续、交集连续区间、交集密度筛选，失败时回退。
"""

from __future__ import annotations

import re
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .config import Config
from .llm import ModelGateway
from .models import PAGE_NON_TOC, PAGE_TOC, PageData, PageTypeResult
from .pdf import PageImageRenderer
from .similarity import extract_continuous_runs, longest_continuous_run

_LOG = logging.getLogger("pdfbookparser.page_classifier")

_LEADER_RE = re.compile(r"(?:[.．·…]\s*){3,}\d{1,4}\s*$")
_TRAILING_NUM_RE = re.compile(r"^.{2,80}?\s+\d{1,4}\s*$")
_TOC_TITLE_WORDS = ("目录", "目 录", "目錄", "contents", "table of contents")


def heuristic_page_score(page: PageData) -> Tuple[float, Dict[str, object]]:
    """无模型时的目录页启发式打分。"""
    text = page.full_text(include_noise=False)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0, {"lines": 0}

    head = "\n".join(lines[:4]).lower()
    title_hit = any(word in head for word in _TOC_TITLE_WORDS)
    leader_lines = sum(1 for line in lines if _LEADER_RE.search(line))
    trailing_num_lines = sum(1 for line in lines if _TRAILING_NUM_RE.match(line))
    short_lines = sum(1 for line in lines if len(line) <= 40)
    avg_len = sum(len(line) for line in lines) / float(len(lines))

    score = 0.0
    if title_hit:
        score += 0.45
    score += min(0.35, leader_lines / 6.0 * 0.35)
    score += min(0.30, trailing_num_lines / 10.0 * 0.30)
    if len(lines) >= 8 and short_lines / float(len(lines)) >= 0.6:
        score += 0.15
    if len(lines) >= 15 and trailing_num_lines >= 8:
        score += 0.10
    if avg_len > 70:
        score -= 0.20
    if len(lines) <= 2 and not title_hit:
        score = min(score, 0.20)

    score = max(0.0, min(1.0, score))
    signals = {
        "lines": len(lines),
        "avg_len": round(avg_len, 1),
        "title_hit": title_hit,
        "leader_lines": leader_lines,
        "trailing_num_lines": trailing_num_lines,
        "short_lines": short_lines,
    }
    return score, signals


def _pages_from_results(
    results: Sequence[PageTypeResult],
    attr: str,
    score_attr: str,
    min_confidence: float,
) -> List[int]:
    pages: List[int] = []
    for item in results:
        page_type = getattr(item, attr)
        score = getattr(item, score_attr)
        if page_type == PAGE_TOC and (score is None or score >= min_confidence):
            pages.append(item.page_idx)
    return pages


def fuse_toc_pages(
    results: Sequence[PageTypeResult],
    config: Config,
) -> Tuple[Set[int], Dict[str, object]]:
    """按专利 B31~B36 融合两个目录页码序列。"""
    llm_pages = _pages_from_results(results, "llm_type", "llm_score", config.toc_min_confidence)
    vlm_pages = _pages_from_results(results, "vlm_type", "vlm_score", config.toc_min_confidence)
    gap = config.toc_continuity_gap

    # 置信度过滤可能把序列清空，此时退回未过滤结果，避免误伤
    if not llm_pages and any(item.llm_type == PAGE_TOC for item in results):
        llm_pages = [item.page_idx for item in results if item.llm_type == PAGE_TOC]
    if not vlm_pages and any(item.vlm_type == PAGE_TOC for item in results):
        vlm_pages = [item.page_idx for item in results if item.vlm_type == PAGE_TOC]

    union = sorted(set(llm_pages) | set(vlm_pages))
    intersection = sorted(set(llm_pages) & set(vlm_pages))

    longest_union_run = longest_continuous_run(union, gap=gap)
    # Measure agreement over contiguous candidate windows from the union. Measuring
    # only runs extracted from the intersection makes density tautologically 1.0.
    candidates = extract_continuous_runs(union, gap=gap)

    details: Dict[str, object] = {
        "llm_pages": llm_pages,
        "vlm_pages": vlm_pages,
        "union_pages": union,
        "intersection_pages": intersection,
        "first_candidate": longest_union_run,
        "candidates": [],
        "mode": "fallback_to_union",
    }

    qualified: List[Tuple[List[int], float, List[int]]] = []
    for candidate in candidates:
        second_intersection = sorted(set(candidate) & set(intersection))
        density = len(second_intersection) / float(len(candidate)) if candidate else 0.0
        details["candidates"].append(  # type: ignore[union-attr]
            {
                "pages": candidate,
                "density": round(density, 4),
                "second_intersection": second_intersection,
            }
        )
        if density > config.toc_density_threshold:
            qualified.append((candidate, density, second_intersection))

    if qualified:
        # 序列长度最大；长度相同取更早出现的区间
        chosen = max(qualified, key=lambda item: (len(item[2]), -candidates.index(item[0])))
        details["mode"] = "intersection_density"
        details["chosen"] = chosen[2]
        return set(chosen[2]), details

    details["chosen"] = longest_union_run
    return set(longest_union_run), details


class PageClassifier:
    """LLM + VLM + 启发式的页面类型识别器。"""

    def __init__(
        self,
        config: Config,
        gateway: ModelGateway,
        renderer: Optional[PageImageRenderer] = None,
    ):
        self.config = config
        self.gateway = gateway
        self.renderer = renderer

    def classify(self, pages: List[PageData]) -> Tuple[List[PageTypeResult], Dict[str, object]]:
        results = [
            PageTypeResult(
                page_idx=page.page_idx,
                final_type=PAGE_NON_TOC,
                reason="",
            )
            for page in pages
        ]

        heuristic_scores: Dict[int, Tuple[float, Dict[str, object]]] = {}
        for page in pages:
            score, signals = heuristic_page_score(page)
            heuristic_scores[page.page_idx] = (score, signals)

        automatic_scan_n = max(50, int(len(pages) * 0.15 + 0.999))
        scan_n = min(len(pages), self.config.toc_scan_pages or automatic_scan_n)
        head_indices = list(range(scan_n))
        head_llm = head_indices[: self.config.max_llm_pages] if self.config.max_llm_pages > 0 else head_indices
        batch_ids: Dict[int, int] = {}
        vlm_batch_ids: Dict[int, int] = {}
        vlm_candidates: Set[int] = set()
        head_chosen, head_details = self._classify_range(
            pages,
            results,
            heuristic_scores,
            head_indices,
            head_llm,
            batch_ids,
            vlm_batch_ids,
            vlm_candidates,
        )
        tail_indices: List[int] = []
        tail_details = None
        tail_chosen: List[int] = []
        if not head_chosen and self.config.toc_scan_tail and scan_n < len(pages):
            tail_indices = list(range(max(scan_n, len(pages) - scan_n), len(pages)))
            tail_llm_indices = tail_indices
            if self.config.max_llm_pages > 0:
                remaining_llm = max(0, self.config.max_llm_pages - len(head_llm))
                tail_llm_indices = tail_indices[:remaining_llm]
            tail_chosen, tail_details = self._classify_range(
                pages,
                results,
                heuristic_scores,
                tail_indices,
                tail_llm_indices,
                batch_ids,
                vlm_batch_ids,
                vlm_candidates,
            )
        toc_pages = set(head_chosen or tail_chosen)
        fusion_details = {
            "head": head_details,
            "tail": tail_details,
            "selected_range": "head" if head_chosen else ("tail" if tail_indices else "none"),
            "chosen": sorted(toc_pages),
            "mode": head_details.get("mode") if head_chosen else ((tail_details or {}).get("mode", "none")),
        }
        scanned = set(head_indices) | set(tail_indices)
        if tail_indices:
            tail_reason = "head_fusion_empty"
        elif head_chosen:
            tail_reason = "head_fusion_found_toc"
        elif not self.config.toc_scan_tail:
            tail_reason = "tail_scan_disabled"
        else:
            tail_reason = "head_scan_covers_document"
        for page in pages:
            item = results[page.page_idx]
            if page.page_idx not in scanned:
                item.llm_type = PAGE_NON_TOC
                item.vlm_type = PAGE_NON_TOC
                item.final_type = PAGE_NON_TOC
                item.reason = "out_of_scan_range"
                item.degraded.append("out_of_scan_range")
            else:
                item.final_type = PAGE_TOC if item.page_idx in toc_pages else PAGE_NON_TOC
        for item in results:
            item.final_type = PAGE_TOC if item.page_idx in toc_pages else PAGE_NON_TOC
            _LOG.info(
                "page=%03d llm=%s(%s,%s) vlm=%s(%s,%s) final=%s fallback=%s",
                item.page_idx + 1,
                item.llm_type,
                "%.2f" % item.llm_score if item.llm_score is not None else "-",
                "heuristic" if "llm_heuristic" in item.degraded else "model",
                item.vlm_type,
                "%.2f" % item.vlm_score if item.vlm_score is not None else "-",
                "text-heuristic" if "vlm_text_heuristic" in item.degraded else "model",
                item.final_type,
                ",".join(item.degraded) or "none",
            )

        _LOG.info(
            "fusion mode=%s toc_pages=%s llm_pages=%d vlm_pages=%d intersection=%s",
            fusion_details.get("mode"),
            sorted(toc_pages),
            len(fusion_details.get("llm_pages", [])),
            len(fusion_details.get("vlm_pages", [])),
            fusion_details.get("intersection_pages", []),
        )

        meta = {
            "llm_available": self.gateway.llm_available,
            "vlm_available": self.gateway.vlm_available,
            "renderer_available": bool(self.renderer and self.renderer.available),
            "fusion": fusion_details,
            "toc_pages": sorted(toc_pages),
            "heuristic_scores": {
                str(page_idx): {
                    "score": round(value[0], 4),
                    "signals": value[1],
                }
                for page_idx, value in heuristic_scores.items()
            },
            "scan_head_pages": scan_n,
            "scan_tail_pages": tail_indices,
            "scanned_pages": sorted(scanned),
            "scanned_pdf_pages": [index + 1 for index in sorted(scanned)],
            "scan_tail_pdf_pages": [index + 1 for index in tail_indices],
            "vlm_candidates": sorted(vlm_candidates),
            "vlm_candidate_pdf_pages": [index + 1 for index in sorted(vlm_candidates)],
            "toc_pages": sorted(toc_pages),
            "toc_pdf_pages": [index + 1 for index in sorted(toc_pages)],
            "llm_batch_ids": {str(index): batch for index, batch in batch_ids.items()},
            "vlm_batch_ids": {str(index): batch for index, batch in vlm_batch_ids.items()},
            "scan_tail_reason": tail_reason,
        }
        return results, meta

    def _classify_range(
        self,
        pages: List[PageData],
        results: List[PageTypeResult],
        heuristic_scores: Dict[int, Tuple[float, Dict[str, object]]],
        indices: List[int],
        llm_indices: List[int],
        batch_ids: Dict[int, int],
        vlm_batch_ids: Dict[int, int],
        vlm_candidates: Set[int],
    ) -> Tuple[List[int], Dict[str, object]]:
        batch_size = max(1, self.config.llm_page_batch_size)
        batches = [llm_indices[start:start + batch_size] for start in range(0, len(llm_indices), batch_size)]
        predictions = {}

        def classify_batch(batch_number, batch):
            entries = []
            for index in batch:
                batch_ids[index] = batch_number
                entries.append({
                    "page": index + 1,
                    "text": pages[index].full_text(self.config.max_page_chars),
                    "prev": pages[index - 1].full_text(600) if index else "",
                    "next": pages[index + 1].full_text(600) if index + 1 < len(pages) else "",
                })
            entries = [entry for entry in entries if entry["text"].strip()]
            if not self.gateway.llm_available or not entries:
                return batch, []
            if batch_size == 1:
                entry = entries[0]
                prediction = self.gateway.classify_page_text(
                    entry["prev"],
                    entry["text"],
                    entry["next"],
                    page=entry["page"],
                )
                return batch, [{"page": entry["page"], **prediction}] if prediction else []
            return batch, self.gateway.classify_page_text_batch(entries) or []

        if self.gateway.llm_available and batches:
            with ThreadPoolExecutor(max_workers=max(1, self.config.max_concurrency)) as pool:
                futures = [pool.submit(classify_batch, number, batch) for number, batch in enumerate(batches, 1)]
                for future in as_completed(futures):
                    batch, records = future.result()
                    if not isinstance(records, list):
                        records = []
                    for record in records:
                        if not isinstance(record, dict):
                            continue
                        try:
                            index = int(record.get("page")) - 1
                        except (TypeError, ValueError):
                            continue
                        if index not in batch:
                            continue
                        prediction = self.gateway._normalize_page_result(record)
                        if prediction:
                            predictions[index] = prediction

        for index in llm_indices:
            if index in predictions:
                self._apply_prediction(results[index], predictions[index], "llm")
                continue
            if self.gateway.llm_available:
                previous = pages[index - 1].full_text(600) if index else ""
                following = pages[index + 1].full_text(600) if index + 1 < len(pages) else ""
                retry = self.gateway.classify_page_text(
                    previous,
                    pages[index].full_text(self.config.max_page_chars),
                    following,
                    page=index + 1,
                )
                if retry:
                    self._apply_prediction(results[index], retry, "llm")
                else:
                    results[index].degraded.append("llm_batch_missing_retry_failed")

        seeds = {
            index for index in indices
            if heuristic_scores[index][0] >= self.config.toc_candidate_threshold
            or results[index].llm_type == PAGE_TOC
        }
        candidates = set()
        if indices:
            for index in seeds:
                start = max(min(indices), index - 2)
                end = min(max(indices) + 1, index + 3)
                candidates.update(range(start, end))
        vlm_candidates.update(candidates)
        for index in set(indices) - candidates:
            results[index].degraded.append("vlm_not_candidate")

        image_batches = []
        if self.gateway.vlm_available and self.renderer and self.renderer.available:
            candidate_list = sorted(candidates)
            image_size = max(1, self.config.vlm_page_batch_size)
            image_batches = [
                candidate_list[start : start + image_size]
                for start in range(0, len(candidate_list), image_size)
            ]

            def classify_images(batch):
                entries = []
                for index in batch:
                    image = self.renderer.render(index)
                    if image:
                        entries.append({"page": index + 1, "image": image})
                return batch, self.gateway.classify_page_images_batch(entries) if entries else []

            image_predictions = {}
            with ThreadPoolExecutor(max_workers=max(1, self.config.max_concurrency)) as pool:
                futures = []
                for batch_number, batch in enumerate(image_batches, 1):
                    for index in batch:
                        vlm_batch_ids[index] = batch_number
                    futures.append(pool.submit(classify_images, batch))
                for future in as_completed(futures):
                    batch, records = future.result()
                    if not isinstance(records, list):
                        records = []
                    for record in records:
                        if not isinstance(record, dict):
                            continue
                        try:
                            index = int(record.get("page")) - 1
                        except (TypeError, ValueError):
                            continue
                        if index not in batch:
                            continue
                        prediction = self.gateway._normalize_page_result(record)
                        if prediction:
                            image_predictions[index] = prediction
            for index in candidates:
                if index not in image_predictions:
                    image = self.renderer.render(index)
                    retry = self.gateway.classify_page_image(image, page=index + 1) if image else None
                    if retry:
                        image_predictions[index] = retry
                    else:
                        results[index].degraded.append("vlm_batch_missing_retry_failed")
            for index, prediction in image_predictions.items():
                self._apply_prediction(results[index], prediction, "vlm")

        for index in indices:
            item = results[index]
            score, signals = heuristic_scores[index]
            fallback_type = PAGE_TOC if score >= self.config.page_heuristic_threshold else PAGE_NON_TOC
            if item.llm_type is None:
                item.llm_type = fallback_type
                item.llm_score = round(score, 4)
                item.degraded.append("llm_heuristic")
            if item.vlm_type is None:
                item.vlm_type = fallback_type
                item.vlm_score = round(score * 0.9, 4)
                item.degraded.append("vlm_text_heuristic")
            if not item.reason:
                item.reason = "heuristic:%s" % signals

        chosen, details = fuse_toc_pages([results[index] for index in indices], self.config)
        return sorted(chosen), details

    @staticmethod
    def _apply_prediction(result: PageTypeResult, prediction: Dict[str, object], channel: str) -> None:
        if channel == "llm":
            result.llm_type = prediction["type"]
            result.llm_score = prediction["score"]
            result.reason = prediction.get("reason", "")
            result.llm_reason = prediction.get("reason", "")
        else:
            result.vlm_type = prediction["type"]
            result.vlm_score = prediction["score"]
            result.vlm_reason = prediction.get("reason", "")
