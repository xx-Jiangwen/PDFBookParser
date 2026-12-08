"""页面类型识别与双模型融合。

流程对应专利步骤 S30：

1. LLM 读取“上一页 / 当前页 / 下一页”文本，输出当前页类型与置信度；
2. VLM 读取页面图像，输出页面类型与置信度；
3. 对两个目录页码序列做并集最长连续、交集连续区间、交集密度筛选，失败时回退。
"""

from __future__ import annotations

import re
import logging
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

        # 1) LLM：上一页 / 当前页 / 下一页
        llm_enabled = self.gateway.llm_available
        if self.config.max_llm_pages and self.config.max_llm_pages > 0:
            llm_pages = pages[: self.config.max_llm_pages]
        else:
            llm_pages = pages

        for page in llm_pages:
            if not llm_enabled or not self.gateway.llm_available:
                break
            prev_text = pages[page.page_idx - 1].full_text(self.config.max_page_chars) if page.page_idx > 0 else ""
            next_text = (
                pages[page.page_idx + 1].full_text(self.config.max_page_chars)
                if page.page_idx + 1 < len(pages)
                else ""
            )
            current_text = page.full_text(self.config.max_page_chars)
            if not current_text.strip():
                continue
            pred = self.gateway.classify_page_text(prev_text, current_text, next_text)
            if pred:
                results[page.page_idx].llm_type = pred["type"]
                results[page.page_idx].llm_score = pred["score"]
                results[page.page_idx].reason = pred.get("reason", "")

        # 2) VLM：页面图像
        if self.gateway.vlm_available and self.renderer and self.renderer.available:
            for page in pages:
                if not self.gateway.vlm_available:
                    break
                image = self.renderer.render(page.page_idx)
                if not image:
                    continue
                pred = self.gateway.classify_page_image(image)
                if pred:
                    results[page.page_idx].vlm_type = pred["type"]
                    results[page.page_idx].vlm_score = pred["score"]

        # 3) 缺失通道的降级：使用启发式结果补齐，保证融合仍可运行
        for page in pages:
            item = results[page.page_idx]
            score, signals = heuristic_scores[page.page_idx]
            heuristic_type = PAGE_TOC if score >= self.config.page_heuristic_threshold else PAGE_NON_TOC
            if item.llm_type is None:
                item.llm_type = heuristic_type
                item.llm_score = round(score, 4)
                item.degraded.append("llm_heuristic")
            if item.vlm_type is None:
                # 视觉通道离线时用文本启发式近似，置信度略低
                item.vlm_type = heuristic_type
                item.vlm_score = round(score * 0.9, 4)
                item.degraded.append("vlm_text_heuristic")
            if not item.reason:
                item.reason = "heuristic:%s" % signals

        toc_pages, fusion_details = fuse_toc_pages(results, self.config)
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
        }
        return results, meta
