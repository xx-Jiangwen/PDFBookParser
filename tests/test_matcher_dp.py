"""Offline tests for monotonic dynamic-programming heading alignment."""

import random
import unittest

from pdfbookparser.config import Config
from pdfbookparser.matcher import TitleMatcher
from pdfbookparser.models import Block, PageData, TocItem


class _Gateway:
    embedding_available = False


class _TableMatcher(TitleMatcher):
    def __init__(self, config, scores):
        super().__init__(config, _Gateway())
        self.scores = scores

    def _pair_score(self, i, j, catalog, content):
        fused = self.scores.get(
            (catalog[i].strip(), content[j].strip()),
            0.0,
        )
        return fused, fused, fused


def _pages(titles, toc_pages=()):
    return [
        PageData(
            index,
            [] if index in toc_pages else [Block(index, 0, "title", title)],
        )
        for index, title in enumerate(titles)
    ]


class DynamicProgrammingMatcherTest(unittest.TestCase):
    def test_greedy_misalignment_is_repaired_by_dp(self):
        catalog = [
            TocItem("第一章", 1),
            TocItem("小结", 1),
            TocItem("第二章", 1),
            TocItem("小结", 1),
        ]
        pages = _pages(["第一章", "第二章", "小结"])
        scores = {
            ("第一章", "第一章"): 1.0,
            ("小结", "第二章"): 0.0,
            ("小结", "小结"): 0.9,
            ("第二章", "第二章"): 1.0,
        }
        greedy_config = Config(
            offline=True,
            matcher_mode="greedy",
            strong_threshold=0.68,
            weak_threshold=0.45,
        )
        greedy, _, _ = _TableMatcher(greedy_config, scores).match(
            catalog,
            pages,
            set(),
        )
        self.assertEqual(greedy[1].content_index, 2)
        self.assertEqual(greedy[2].content_index, -1)
        self.assertEqual(greedy[3].content_index, -1)

        dp_config = Config(
            offline=True,
            matcher_mode="dp",
            strong_threshold=0.68,
            weak_threshold=0.45,
        )
        dp, _, _ = _TableMatcher(dp_config, scores).match(catalog, pages, set())
        self.assertEqual(dp[0].content_index, 0)
        self.assertEqual(dp[1].content_index, -1)
        self.assertEqual(dp[2].content_index, 1)
        self.assertEqual(dp[3].content_index, 2)

    def test_pairs_are_monotonic_and_one_to_one_on_seeded_sequences(self):
        rng = random.Random(20261210)
        catalog = [TocItem("目录-%02d" % index, 1) for index in range(8)]
        pages = _pages(["正文-%02d" % index for index in range(15)])
        content_titles = [page.blocks[0].text for page in pages]
        scores = {
            (left.title, right): rng.uniform(0.5, 1.0)
            for left in catalog
            for right in content_titles
        }
        config = Config(offline=True, matcher_mode="dp")
        matches, _, _ = _TableMatcher(config, scores).match(catalog, pages, set())
        matched = [item.content_index for item in matches if item.content_index >= 0]
        self.assertEqual(matched, sorted(matched))
        self.assertEqual(len(matched), len(set(matched)))

    def test_pre_toc_pair_requires_strong_score_in_dp_mode(self):
        catalog = [TocItem("简介", 1), TocItem("第一章", 1)]
        pages = [
            PageData(0, [Block(0, 0, "title", "简介")]),
            PageData(1, [Block(1, 0, "paragraph", "目录")]),
            PageData(2, [Block(2, 0, "title", "第一章")]),
        ]
        scores = {
            ("简介", "简介"): 0.5,
            ("第一章", "第一章"): 1.0,
        }
        config = Config(
            offline=True,
            matcher_mode="dp",
            weak_threshold=0.45,
            strong_threshold=0.68,
        )
        matches, _, _ = _TableMatcher(config, scores).match(
            catalog,
            pages,
            {1},
        )
        self.assertEqual(matches[0].content_index, -1)
        self.assertEqual(matches[1].content_index, 1)

    def test_tie_breaking_is_deterministic(self):
        catalog = [TocItem("甲", 1), TocItem("乙", 1)]
        pages = _pages(["甲", "乙"])
        scores = {("甲", "甲"): 0.5, ("乙", "乙"): 0.5}
        config = Config(
            offline=True,
            matcher_mode="dp",
            weak_threshold=0.4,
            strong_threshold=0.8,
        )
        matcher = _TableMatcher(config, scores)
        first, _, _ = matcher.match(catalog, pages, set())
        second, _, _ = matcher.match(catalog, pages, set())
        first_rows = [(item.content_index, item.kind) for item in first]
        second_rows = [(item.content_index, item.kind) for item in second]
        self.assertEqual(first_rows, second_rows)
        self.assertEqual(first_rows, [(0, "weak"), (1, "weak")])

    def test_unique_one_to_one_titles_match_like_greedy(self):
        catalog = [
            TocItem("第一章", 1),
            TocItem("第一节", 2),
            TocItem("第二章", 1),
        ]
        pages = _pages(["第一章", "第一节", "第二章"])
        scores = {
            (title, title): 1.0
            for title in ["第一章", "第一节", "第二章"]
        }
        greedy, _, _ = _TableMatcher(
            Config(offline=True, matcher_mode="greedy"),
            scores,
        ).match(catalog, pages, set())
        dp, _, _ = _TableMatcher(
            Config(offline=True, matcher_mode="dp"),
            scores,
        ).match(catalog, pages, set())
        self.assertEqual(
            [(item.content_index, item.kind) for item in dp],
            [(item.content_index, item.kind) for item in greedy],
        )

    def test_dp_window_excludes_out_of_band_pairs(self):
        catalog = [TocItem("目标", 1)]
        pages = _pages(["正文一", "正文二", "正文三", "正文四", "正文五"])
        scores = {("目标", title): 1.0 for title in [
            "正文一", "正文二", "正文三", "正文四", "正文五"
        ]}
        config = Config(offline=True, matcher_mode="dp", dp_window=1)
        matches, _, _ = _TableMatcher(config, scores).match(catalog, pages, set())
        self.assertEqual(matches[0].content_index, 4)

    def test_matcher_mode_defaults_to_greedy(self):
        self.assertEqual(Config().matcher_mode, "greedy")


if __name__ == "__main__":
    unittest.main()
