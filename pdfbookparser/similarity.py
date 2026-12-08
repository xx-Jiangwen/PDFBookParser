"""标题相似度计算。

专利中使用两路相似度：

* 语义相似度：Embedding 向量的余弦相似度；
* 文本相似度：去除空格后的归一化编辑距离。

无 Embedding 模型时，语义相似度降级为字符 n-gram 余弦 + 序列相似度。
"""

from __future__ import annotations

import math
import re
from difflib import SequenceMatcher
from typing import Dict, List, Tuple

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[\s，。、；：！？,.;:!?·•…\-—–_/\\()（）\[\]【】{}<>《》\"'“”‘’]+")


def strip_spaces(text: str) -> str:
    """去除全部空白字符，用于文本相似度。"""
    return _WHITESPACE_RE.sub("", text or "")


def normalize_title(text: str) -> str:
    """标题归一化：去空白与常见标点，统一大小写。"""
    return _PUNCT_RE.sub("", text or "").lower()


def levenshtein(a: str, b: str) -> int:
    """最小编辑操作数（插入 / 删除 / 替换）。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) > len(b):
        a, b = b, a
    previous = list(range(len(a) + 1))
    for i, ch_b in enumerate(b, start=1):
        current = [i]
        for j, ch_a in enumerate(a, start=1):
            cost = 0 if ch_a == ch_b else 1
            current.append(
                min(
                    current[-1] + 1,       # 插入
                    previous[j] + 1,       # 删除
                    previous[j - 1] + cost,  # 替换
                )
            )
        previous = current
    return previous[-1]


def text_similarity(a: str, b: str) -> float:
    """专利中的文本相似度：1 - 编辑距离 / 最大长度。"""
    left = strip_spaces(a)
    right = strip_spaces(b)
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    distance = levenshtein(left, right)
    return max(0.0, 1.0 - distance / float(max(len(left), len(right))))


def _ngram_counts(text: str, n: int) -> Dict[str, int]:
    if not text:
        return {}
    if len(text) < n:
        return {text: 1}
    counts: Dict[str, int] = {}
    for i in range(len(text) - n + 1):
        gram = text[i : i + n]
        counts[gram] = counts.get(gram, 0) + 1
    return counts


def _cosine_counts(a: Dict[str, int], b: Dict[str, int]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def semantic_similarity_fallback(a: str, b: str) -> float:
    """无 Embedding 时的语义相似度近似。"""
    left = normalize_title(a)
    right = normalize_title(b)
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0

    bigram = _cosine_counts(_ngram_counts(left, 2), _ngram_counts(right, 2))
    unigram = _cosine_counts(_ngram_counts(left, 1), _ngram_counts(right, 1))
    ngram_score = 0.65 * bigram + 0.35 * unigram
    sequence_score = SequenceMatcher(None, left, right).ratio()
    return max(0.0, min(1.0, 0.6 * ngram_score + 0.4 * sequence_score))


def cosine_vectors(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def fuse_similarity(semantic: float, text: float, alpha: float, beta: float) -> float:
    """加权融合相似度；alpha/beta 已由 Config 归一化。"""
    return alpha * semantic + beta * text


def is_continuous(pages: List[int], gap: int = 1) -> bool:
    """判断页码序列是否连续；gap 为允许的最大页码差。"""
    if not pages:
        return False
    for prev, cur in zip(pages, pages[1:]):
        if cur - prev > gap:
            return False
    return True


def longest_continuous_run(pages: List[int], gap: int = 1) -> List[int]:
    """返回最长连续页码区间；长度相同取更早的区间。"""
    values = sorted(set(pages))
    if not values:
        return []
    best: Tuple[int, int] = (0, 0)
    start = 0
    for i in range(1, len(values)):
        if values[i] - values[i - 1] > gap:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = i
    if len(values) - start > best[1] - best[0]:
        best = (start, len(values))
    return values[best[0] : best[1]]


def extract_continuous_runs(pages: List[int], gap: int = 1) -> List[List[int]]:
    """把页码集合拆成若干连续区间。"""
    values = sorted(set(pages))
    if not values:
        return []
    runs: List[List[int]] = [[values[0]]]
    for value in values[1:]:
        if value - runs[-1][-1] <= gap:
            runs[-1].append(value)
        else:
            runs.append([value])
    return runs
