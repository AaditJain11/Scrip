"""Tests for fresh and research lanes (PRD B8.7, Milestone F2 scope)."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock

from scrip.candidates import (
    build_fresh_lane,
    build_research_lane,
    build_thread_lane,
    merge_lanes,
    prefilter_candidates,
)
from scrip.config import load_profile, load_sources
from scrip.models import Candidate, Item

REPO_PROFILE = Path(__file__).resolve().parent.parent / "profile.yaml"
REPO_SOURCES = Path(__file__).resolve().parent.parent / "sources.yaml"


class TestLanes(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = load_profile(REPO_PROFILE)
        self.sources = load_sources(REPO_SOURCES, allowed_topics=self.profile.topics)

    def test_fresh_window_relaxes_to_14_days_when_under_10(self) -> None:
        items = [
            Item(
                item_id=f"f{i}",
                url=f"https://thedailybrief.zerodha.com/p/post-{i}",
                title=[
                    "RBI repo rate transmission mechanism",
                    "SEBI mutual fund expense ratio changes",
                    "Corporate bond spread widening in NBFCs",
                    "UPI international merchant payment growth",
                    "India crude oil import bill dynamics",
                    "Equity derivatives expiry volume shifts",
                ][i],
                source_id="daily-brief",
                published="2026-12-03" if i < 3 else "2026-11-23",
                excerpt="Analysis of RBI monetary policy.",
                kind="analysis",
                region="india",
                tier="core",
                access="free",
                source_name="The Daily Brief",
            )
            for i in range(6)
        ]
        fresh, relaxed = build_fresh_lane(
            items,
            self.profile,
            self.sources,
            today_str="2026-12-04",
            seen={},
            queue=[],
            steering={},
        )
        self.assertTrue(relaxed)
        self.assertEqual(len(fresh), 6)

    def test_research_lane_no_keyword_filter_and_caps_at_30(self) -> None:
        arxiv = MagicMock()
        arxiv.search_recent.return_value = [
            Candidate(
                paper_id=f"arxiv:2612.{10000 + i}",
                source="arxiv",
                title=f"Quantitative pricing model {i}",
                authors=["Author"],
                abstract="Stochastic volatility pricing study.",
                published="2026-12-02",
                venue="arXiv",
                citation_count=0,
                url=f"https://arxiv.org/abs/2612.{10000 + i}",
                lane="research",
            )
            for i in range(40)
        ]
        items, relaxed = build_research_lane(
            arxiv,
            self.profile,
            today_str="2026-12-04",
            seen={},
            queue=[],
            steering={},
        )
        self.assertFalse(relaxed)
        self.assertEqual(len(items), 30)
        self.assertIsNone(arxiv.search_recent.call_args.kwargs["keywords"])
        self.assertEqual(items[0].region, "global")
        self.assertEqual(items[0].kind, "research")

    def test_merge_lanes_priority_order(self) -> None:
        it = Item(
            item_id="shared1",
            url="https://example.com/1",
            title="Shared",
            source_id="src",
            published="2026-12-03",
            excerpt="x",
            kind="research",
            region="global",
            tier="trusted",
            access="free",
        )
        merged = merge_lanes({"fresh": [it], "research": [it]})
        self.assertEqual(len(merged["research"]), 1)
        self.assertEqual(len(merged["fresh"]), 0)


    def test_thread_lane_uses_30_day_corpus_empty_queue_and_selective_arxiv(self) -> None:
        # Item published 20 days ago: outside fresh window (7/14d), inside R8 30-day corpus
        old_20d = Item(
            item_id="gilt20d",
            url="https://bankunderground.co.uk/2026/11/14/qt-gilt-dynamics",
            title="Quantitative tightening and gilt market dynamics",
            source_id="bank-underground",
            published="2026-11-14",
            excerpt="How Bank of England QT shifts gilt yields and demand.",
            kind="analysis",
            region="global",
            tier="trusted",
            access="free",
            source_name="Bank Underground",
        )
        threads = [
            {
                "id": "t_1",
                "concept": "QT gilt dynamics",
                "type": "curiosity",
                "queries": ["quantitative tightening", "gilt market", "gilt yields"],
                "status": "open",
                "created": "2026-12-03",
                "times_searched": 0,
                "picks_triggered": [],
                "boosted": True,
            },
            {
                "id": "t_2",
                "concept": "credit spread",
                "type": "detail",
                "queries": ["corporate bond spread", "credit spread explained", "default risk"],
                "status": "open",
                "created": "2026-12-02",
                "times_searched": 0,
                "picks_triggered": [],
                "boosted": False,
            },
        ]
        arxiv = MagicMock()
        arxiv.search_query.return_value = [
            Candidate(
                paper_id="arxiv:2612.00777",
                source="arxiv",
                title="Corporate Bond Credit Spread Dynamics",
                authors=["Author"],
                abstract="Credit spread modeling.",
                published="2026-12-01",
                venue="arXiv",
                citation_count=0,
                url="https://arxiv.org/abs/2612.00777",
                lane="thread",
                triggered_by="t_2",
            )
        ]

        res = build_thread_lane(
            threads,
            [old_20d],
            [],  # empty queue pool
            self.profile,
            self.sources,
            arxiv,
            today_str="2026-12-04",
            seen={},
            steering={},
            dry_run=False,
        )
        self.assertEqual(res.threads_searched, ["t_1", "t_2"])
        self.assertEqual(threads[0]["times_searched"], 1)
        self.assertEqual(threads[1]["times_searched"], 1)
        ids = {it.item_id for it in res.items}
        self.assertIn("gilt20d", ids)
        self.assertIn("arxiv:2612.00777", ids)
        # arXiv search_query called ONLY for detail (t_2, 3 queries), NOT for curiosity (t_1)
        self.assertEqual(arxiv.search_query.call_count, 3)
        for call in arxiv.search_query.call_args_list:
            self.assertEqual(call.kwargs["categories"], self.profile.arxiv_categories)
            self.assertEqual(call.kwargs["max_results"], 5)

    def test_no_threads_gives_empty_lane_and_redistributes_weights(self) -> None:
        res = build_thread_lane(
            [],
            [],
            [],
            self.profile,
            self.sources,
            None,
            today_str="2026-12-04",
            seen={},
            steering={},
        )
        self.assertEqual(res.items, [])
        fresh = [
            Item(
                item_id=f"f{i:02d}",
                url=f"https://example.com/{i}",
                title=f"Story {i}",
                source_id="daily-brief",
                published="2026-12-03",
                excerpt="Finance story.",
                kind="analysis",
                region="india",
                tier="core",
                access="free",
                topics=["macro-economy"],
                lane="fresh",
            )
            for i in range(40)
        ]
        selected, _ = prefilter_candidates(
            {"fresh": fresh, "research": [], "thread": [], "archive": []},
            self.profile,
            today_str="2026-12-04",
            topic_need={"macro-economy": 1.0},
        )
        self.assertEqual(len(selected), 40)


if __name__ == "__main__":
    unittest.main()
