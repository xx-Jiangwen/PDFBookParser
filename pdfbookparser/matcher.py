"""目录标题与正文标题匹配。

匹配流程：

* ``greedy``：Forward-only 顺序前向强匹配，再在相邻锚点区间内做弱匹配；
* ``dp``：以强/弱阈值为边条件，最大化单调配对总分的动态规划；
* 一对一约束：每个目录标题至多匹配一个正文标题，每个正文标题只出现一次。
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .config import Config
from .llm import ModelGateway
from .models import Block, HeadingMatch, PageData, TocItem
from .similarity import (
    cosine_vectors,
    fuse_similarity,
    semantic_similarity_fallback,
    text_similarity,
)

_LOG = logging.getLogger("pdfbookparser.matcher")


class TitleMatcher:
    def __init__(self, config: Config, gateway: ModelGateway):
        self.config = config
        self.gateway = gateway
        self._vectors: Optional[Dict[str, List[float]]] = None
        self._pair_cache: Dict[Tuple[int, int], Tuple[float, float, float]] = {}

    # ------------------------------------------------------------------ 准备
    def _prepare_embeddings(self, catalog_titles: List[str], content_titles: List[str]) -> None:
        if not self.gateway.embedding_available:
            self._vectors = None
            return
        unique: List[str] = []
        seen = set()
        for title in catalog_titles + content_titles:
            if title and title not in seen:
                seen.add(title)
                unique.append(title)
        if not unique:
            self._vectors = None
            return
        vectors = self.gateway.embed(unique)
        if vectors is None:
            self._vectors = None
            return
        self._vectors = dict(zip(unique, vectors))

    def _semantic(self, left: str, right: str) -> float:
        if self._vectors is not None:
            vector_left = self._vectors.get(left)
            vector_right = self._vectors.get(right)
            if vector_left is not None and vector_right is not None:
                return cosine_vectors(vector_left, vector_right)
        return semantic_similarity_fallback(left, right)

    def _pair_score(self, i: int, j: int, catalog: List[str], content: List[str]) -> Tuple[float, float, float]:
        key = (i, j)
        if key in self._pair_cache:
            return self._pair_cache[key]
        semantic = self._semantic(catalog[i], content[j])
        text = text_similarity(catalog[i], content[j])
        fused = fuse_similarity(semantic, text, self.config.alpha, self.config.beta)
        self._pair_cache[key] = (semantic, text, fused)
        return semantic, text, fused

    # ------------------------------------------------------------------ 匹配
    def match(
        self,
        catalog_items: Sequence[TocItem],
        pages: List[PageData],
        toc_page_indices: Set[int],
    ) -> Tuple[List[HeadingMatch], List[Block], Dict[str, object]]:
        catalog_titles = [item.title for item in catalog_items]
        content_blocks: List[Block] = []
        for page in pages:
            if page.page_idx in toc_page_indices:
                continue
            for block in page.blocks:
                if block.is_title and block.text.strip():
                    content_blocks.append(block)
        content_titles = [block.text.strip() for block in content_blocks]

        self._pair_cache.clear()
        self._prepare_embeddings(catalog_titles, content_titles)

        matches: List[HeadingMatch] = [
            HeadingMatch(toc_index=i, content_index=-1, score=0.0, kind="none")
            for i in range(len(catalog_titles))
        ]
        if not catalog_titles or not content_titles:
            stats = self._stats(matches, content_titles)
            stats["unmatched_candidates"] = {
                index: [] for index in range(len(catalog_titles))
            }
            stats["unmatched_content_indices"] = list(range(len(content_titles)))
            return matches, content_blocks, stats

        if self.config.matcher_mode == "dp":
            return self._match_dp(
                catalog_titles,
                content_titles,
                content_blocks,
                toc_page_indices,
            )

        content_matched = [False] * len(content_titles)
        pointer = 0
        strong_count = 0

        # D20：Forward-only 强匹配
        for i in range(len(catalog_titles)):
            if not catalog_titles[i].strip():
                continue
            end = len(content_titles)
            if self.config.max_lookahead and self.config.max_lookahead > 0:
                end = min(end, pointer + self.config.max_lookahead)
            for j in range(pointer, end):
                if content_matched[j]:
                    continue
                semantic, text, fused = self._pair_score(i, j, catalog_titles, content_titles)
                if fused >= self.config.strong_threshold:
                    matches[i] = HeadingMatch(
                        toc_index=i,
                        content_index=j,
                        score=fused,
                        kind="strong",
                        semantic=semantic,
                        text=text,
                    )
                    content_matched[j] = True
                    pointer = j + 1
                    strong_count += 1
                    break

        # D30 / D31：未匹配项在前后已匹配区间内弱匹配
        # 弱匹配不落到目录页之前：那里是封面、版权页等，只有强匹配才可信。
        first_toc_page = min(toc_page_indices) if toc_page_indices else None
        weak_count = 0
        for i in range(len(catalog_titles)):
            if matches[i].content_index >= 0 or not catalog_titles[i].strip():
                continue

            prev_index = -1
            for k in range(i - 1, -1, -1):
                if matches[k].content_index >= 0:
                    prev_index = k
                    break
            next_index = -1
            for k in range(i + 1, len(catalog_titles)):
                if matches[k].content_index >= 0:
                    next_index = k
                    break

            low = matches[prev_index].content_index + 1 if prev_index >= 0 else 0
            high = matches[next_index].content_index if next_index >= 0 else len(content_titles)
            if low >= high:
                continue

            best_j = -1
            best: Optional[Tuple[float, float, float]] = None
            for j in range(low, high):
                if content_matched[j]:
                    continue
                if first_toc_page is not None and content_blocks[j].page_idx < first_toc_page:
                    continue
                semantic, text, fused = self._pair_score(i, j, catalog_titles, content_titles)
                if best is None or fused > best[2]:
                    best = (semantic, text, fused)
                    best_j = j
            if best is not None and best_j >= 0 and best[2] >= self.config.weak_threshold:
                matches[i] = HeadingMatch(
                    toc_index=i,
                    content_index=best_j,
                    score=best[2],
                    kind="weak",
                    semantic=best[0],
                    text=best[1],
                )
                content_matched[best_j] = True
                weak_count += 1

        return self._finish_matches(
            matches,
            catalog_titles,
            content_titles,
            content_blocks,
            strong_count=strong_count,
            weak_count=weak_count,
        )

    def _match_dp(
        self,
        catalog_titles: List[str],
        content_titles: List[str],
        content_blocks: List[Block],
        toc_page_indices: Set[int],
    ) -> Tuple[List[HeadingMatch], List[Block], Dict[str, object]]:
        """Maximize the sum of monotonic pair scores with deterministic ties."""
        catalog_count = len(catalog_titles)
        content_count = len(content_titles)
        first_toc_page = min(toc_page_indices) if toc_page_indices else None
        window = self.config.dp_window

        # dp[i][j] is the best score for catalog[:i] and content[:j].
        # The predecessor codes give ties the required priority:
        # pair > skip content > skip catalog.
        dp = [[0.0] * (content_count + 1) for _ in range(catalog_count + 1)]
        predecessor = [[0] * (content_count + 1) for _ in range(catalog_count + 1)]
        for i in range(1, catalog_count + 1):
            center = round(i * content_count / float(catalog_count))
            for j in range(1, content_count + 1):
                best = dp[i - 1][j]
                direction = 1  # skip a catalog item

                if dp[i][j - 1] >= best:
                    best = dp[i][j - 1]
                    direction = 2  # skip a content heading

                if window > 0 and abs(j - center) > window:
                    dp[i][j] = best
                    predecessor[i][j] = direction
                    continue
                if not catalog_titles[i - 1].strip():
                    dp[i][j] = best
                    predecessor[i][j] = direction
                    continue

                pair = self._pair_score(
                    i - 1,
                    j - 1,
                    catalog_titles,
                    content_titles,
                )
                threshold = self.config.weak_threshold
                if (
                    first_toc_page is not None
                    and content_blocks[j - 1].page_idx < first_toc_page
                ):
                    threshold = self.config.strong_threshold
                if pair[2] < threshold:
                    dp[i][j] = best
                    predecessor[i][j] = direction
                    continue

                paired = dp[i - 1][j - 1] + pair[2]
                if paired >= best:
                    best = paired
                    direction = 0  # pair
                dp[i][j] = best
                predecessor[i][j] = direction

        pairs: List[Tuple[int, int]] = []
        i = catalog_count
        j = content_count
        while i > 0 and j > 0:
            direction = predecessor[i][j]
            if direction == 0:
                pairs.append((i - 1, j - 1))
                i -= 1
                j -= 1
            elif direction == 2:
                j -= 1
            else:
                i -= 1
        pairs.reverse()

        matches: List[HeadingMatch] = [
            HeadingMatch(toc_index=index, content_index=-1, score=0.0, kind="none")
            for index in range(catalog_count)
        ]
        strong_count = 0
        weak_count = 0
        for catalog_index, content_index in pairs:
            semantic, text, fused = self._pair_score(
                catalog_index,
                content_index,
                catalog_titles,
                content_titles,
            )
            strong = fused >= self.config.strong_threshold
            kind = "strong" if strong else "weak"
            matches[catalog_index] = HeadingMatch(
                toc_index=catalog_index,
                content_index=content_index,
                score=fused,
                kind=kind,
                semantic=semantic,
                text=text,
            )
            if strong:
                strong_count += 1
            else:
                weak_count += 1

        return self._finish_matches(
            matches,
            catalog_titles,
            content_titles,
            content_blocks,
            strong_count=strong_count,
            weak_count=weak_count,
        )

    def _finish_matches(
        self,
        matches: List[HeadingMatch],
        catalog_titles: List[str],
        content_titles: List[str],
        content_blocks: List[Block],
        *,
        strong_count: int,
        weak_count: int,
    ) -> Tuple[List[HeadingMatch], List[Block], Dict[str, object]]:
        stats = self._stats(matches, content_titles)
        unmatched_candidates = {}
        for catalog_index, match in enumerate(matches):
            if match.content_index >= 0:
                continue
            candidates = []
            for content_index, content_title in enumerate(content_titles):
                semantic, text, fused = self._pair_score(
                    catalog_index, content_index, catalog_titles, content_titles
                )
                candidates.append({
                    "content_index": content_index,
                    "title": content_title,
                    "page_idx": content_blocks[content_index].page_idx,
                    "pdf_page": content_blocks[content_index].page_idx + 1,
                    "semantic": semantic,
                    "text": text,
                    "fused": fused,
                })
            unmatched_candidates[catalog_index] = sorted(
                candidates, key=lambda candidate: candidate["fused"], reverse=True
            )[:3]
        stats["unmatched_candidates"] = unmatched_candidates
        used_content_indices = {item.content_index for item in matches if item.content_index >= 0}
        stats["unmatched_content_indices"] = [
            index for index in range(len(content_titles)) if index not in used_content_indices
        ]
        stats["strong_count"] = strong_count
        stats["weak_count"] = weak_count
        stats["embedding_used"] = self._vectors is not None
        for item in matches:
            if item.content_index >= 0:
                _LOG.info(
                    "catalog[%d]=%r -> content[%d]=%r kind=%s score=%.3f semantic=%.3f text=%.3f",
                    item.toc_index + 1,
                    catalog_titles[item.toc_index][:80],
                    item.content_index + 1,
                    content_titles[item.content_index][:80],
                    item.kind,
                    item.score,
                    item.semantic,
                    item.text,
                )
            else:
                _LOG.info(
                    "catalog[%d]=%r -> unmatched",
                    item.toc_index + 1,
                    catalog_titles[item.toc_index][:80],
                )
        _LOG.info(
            "matching summary catalog=%d content_titles=%d matched=%d strong=%d weak=%d unmatched=%d embedding=%s avg_score=%.3f",
            stats["catalog_count"], stats["content_count"], stats["matched_count"],
            strong_count, weak_count, stats["unmatched_catalog_count"],
            self._vectors is not None, stats["avg_score"],
        )
        return matches, content_blocks, stats

    def _stats(self, matches: List[HeadingMatch], content_titles: List[str]) -> Dict[str, object]:
        matched = [item for item in matches if item.content_index >= 0]
        used_content = {item.content_index for item in matched}
        scores = [item.score for item in matched]
        return {
            "catalog_count": len(matches),
            "content_count": len(content_titles),
            "matched_count": len(matched),
            "unmatched_catalog_count": len(matches) - len(matched),
            "unmatched_content_count": len(content_titles) - len(used_content),
            "avg_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
            "strong_count": 0,
            "weak_count": 0,
            "embedding_used": False,
        }
