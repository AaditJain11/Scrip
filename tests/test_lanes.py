"""Tests for fresh and research lanes (PRD B8.7, Milestone F2 scope)."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock

from scrip.candidates import (
    build_archive_lane,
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


    def test_r34_thread_bm25_cleaning_and_concept_requirement(self) -> None:
        from scrip.bm25 import search_bm25

        today = "2026-12-04"
        threads = [
            {
                "id": "t_1",
                "concept": "QT and gilt market dynamics",
                "type": "open_question",
                "status": "open",
                "boosted": True,
                "times_searched": 0,
                "picks_triggered": [],
                "created": "2026-12-04",
                "queries": [
                    "Bank of England QT gilt demand",
                    "gilt market QT primer explained",
                    "how quantitative tightening affects gilts",
                ],
            }
        ]
        generic_only = Item(
            item_id="gen_1",
            url="https://finshots.in/archive/mahanadi-coalfields-ipo-explained",
            title="The Mahanadi Coalfields IPO Explained",
            source_id="finshots",
            published="2026-12-03",
            excerpt="An explainer and primer on the Indian market and economy.",
            kind="explainer",
            region="india",
            tier="trusted",
            access="free",
            source_name="Finshots",
        )
        market_only = Item(
            item_id="gen_2",
            url="https://finshots.in/archive/apple-smartphone-market",
            title="How is Apple winning in a shrinking smartphone market?",
            source_id="finshots",
            published="2026-12-03",
            excerpt="Finance and financial guide to smartphone market overview.",
            kind="explainer",
            region="india",
            tier="trusted",
            access="free",
            source_name="Finshots",
        )
        non_concept_query_only = Item(
            item_id="non_concept",
            url="https://bankunderground.co.uk/2026/12/03/housing-demand",
            title="Bank of England housing demand outlook",
            source_id="bank-underground",
            published="2026-12-03",
            excerpt="Demand for mortgages in England.",
            kind="explainer",
            region="global",
            tier="trusted",
            access="free",
            source_name="Bank Underground",
        )
        concept_match = Item(
            item_id="gilt_hit",
            url="https://bankunderground.co.uk/2026/12/02/uk-gilt-yield-dynamics",
            title="UK gilt yield dynamics under quantitative tightening",
            source_id="bank-underground",
            published="2026-12-02",
            excerpt="How QT affects gilt demand and yield dynamics.",
            kind="explainer",
            region="global",
            tier="trusted",
            access="free",
            source_name="Bank Underground",
        )

        arxiv = MagicMock()
        arxiv.search_query.return_value = []

        res = build_thread_lane(
            threads,
            [generic_only, market_only, non_concept_query_only, concept_match],
            [],
            self.profile,
            self.sources,
            arxiv,
            today_str=today,
            seen={},
            steering={},
            dry_run=True,
        )
        hit_ids = {it.item_id for it in res.items}
        self.assertEqual(hit_ids, {"gilt_hit"})
        self.assertGreater(res.thread_scores["gilt_hit"], 0.0)
        self.assertNotIn("gen_1", res.thread_scores)
        self.assertNotIn("gen_2", res.thread_scores)
        self.assertNotIn("non_concept", res.thread_scores)

        # Stored queries and arXiv queries still contain the original words
        called_queries = [call.args[0] for call in arxiv.search_query.call_args_list]
        self.assertEqual(
            called_queries,
            [
                "Bank of England QT gilt demand",
                "gilt market QT primer explained",
                "how quantitative tightening affects gilts",
            ],
        )
        self.assertEqual(threads[0]["queries"][1], "gilt market QT primer explained")

        # Shared BM25 function is untouched and still matches generic words
        shared_hits = search_bm25("gilt market primer explained", [generic_only, market_only])
        self.assertEqual({h.item_id for h in shared_hits}, {"gen_1", "gen_2"})

    def test_r34_generic_only_concept_falls_back_to_remaining_query_tokens(self) -> None:
        today = "2026-12-04"
        threads = [
            {
                "id": "t_2",
                "concept": "Financial market overview and primer",
                "type": "curiosity",
                "status": "open",
                "boosted": False,
                "times_searched": 0,
                "picks_triggered": [],
                "created": "2026-12-04",
                "queries": [
                    "sovereign yield curve steepening explained",
                    "bond auction tail guide",
                    "duration risk tutorial",
                ],
            }
        ]
        generic_only = Item(
            item_id="gen_only",
            url="https://finshots.in/archive/market-overview-primer",
            title="Market overview and financial primer explained",
            source_id="finshots",
            published="2026-12-03",
            excerpt="An introduction and guide to the economy.",
            kind="explainer",
            region="india",
            tier="trusted",
            access="free",
            source_name="Finshots",
        )
        query_match = Item(
            item_id="curve_hit",
            url="https://finshots.in/archive/sovereign-yield-curve",
            title="Sovereign yield curve steepening after bond auction",
            source_id="finshots",
            published="2026-12-02",
            excerpt="Duration risk in long-dated sovereign bonds.",
            kind="explainer",
            region="india",
            tier="trusted",
            access="free",
            source_name="Finshots",
        )

        res = build_thread_lane(
            threads,
            [generic_only, query_match],
            [],
            self.profile,
            self.sources,
            None,
            today_str=today,
            seen={},
            steering={},
            dry_run=True,
        )
        self.assertEqual({it.item_id for it in res.items}, {"curve_hit"})
        self.assertGreater(res.thread_scores["curve_hit"], 0.0)


    def test_archive_lane_daily_shuffle_filters_and_empty_redistribution(self) -> None:
        # Empty index returns empty archive lane
        empty = build_archive_lane(
            [],
            self.profile,
            self.sources,
            today_str="2026-12-05",
            topic_need={t: 1.0 for t in self.profile.topics},
            seen={},
            queue=[],
            steering={},
        )
        self.assertEqual(empty, [])

        # Build 12 old core/trusted items + 1 too-recent + 1 experimental
        idx_items = [
            Item(
                item_id=f"arch_{i:02d}",
                url=f"https://bankunderground.co.uk/2026/06/{i+1:02d}/rbi-repo-rates-{i}",
                title=f"Archive topic {i}: central bank repo rate study word{i} alpha{i} beta{i}",
                source_id="bank-underground",
                published=f"2026-06-{i+1:02d}",
                excerpt="Monetary policy and RBI repo rate dynamics.",
                kind="explainer",
                region="global",
                tier="trusted",
                access="free",
                lane="archive",
                source_name="Bank Underground",
            )
            for i in range(12)
        ]
        idx_items.append(
            Item(
                item_id="too_recent",
                url="https://bankunderground.co.uk/2026/11/25/recent-repo",
                title="Recent repo rate update within 30 days",
                source_id="bank-underground",
                published="2026-11-25",
                excerpt="Monetary policy and RBI repo rate.",
                kind="explainer",
                region="global",
                tier="trusted",
                access="free",
                lane="archive",
                source_name="Bank Underground",
            )
        )
        idx_items.append(
            Item(
                item_id="exp_tier",
                url="https://example.com/2026/05/01/exp-repo",
                title="Experimental repo rate blog post",
                source_id="bank-underground",
                published="2026-05-01",
                excerpt="Monetary policy and RBI repo rate.",
                kind="explainer",
                region="global",
                tier="experimental",
                access="free",
                lane="archive",
                source_name="Bank Underground",
            )
        )

        need = {t: 0.0 for t in self.profile.topics}
        need["central-banking-rates"] = 1.0

        day1_a = build_archive_lane(
            idx_items,
            self.profile,
            self.sources,
            today_str="2026-12-05",
            topic_need=need,
            seen={},
            queue=[],
            steering={},
        )
        day1_b = build_archive_lane(
            idx_items,
            self.profile,
            self.sources,
            today_str="2026-12-05",
            topic_need=need,
            seen={},
            queue=[],
            steering={},
        )
        day2 = build_archive_lane(
            idx_items,
            self.profile,
            self.sources,
            today_str="2026-12-06",
            topic_need=need,
            seen={},
            queue=[],
            steering={},
        )
        self.assertEqual(len(day1_a), 10)
        self.assertEqual([x.item_id for x in day1_a], [x.item_id for x in day1_b])
        self.assertNotEqual([x.item_id for x in day1_a], [x.item_id for x in day2])
        ids_day1 = {x.item_id for x in day1_a}
        self.assertNotIn("too_recent", ids_day1)
        self.assertNotIn("exp_tier", ids_day1)

    def test_thread_lane_searches_enabled_archive_index_rows(self) -> None:
        threads = [
            {
                "id": "t_1",
                "concept": "QT and gilt market dynamics",
                "type": "curiosity",
                "status": "open",
                "boosted": True,
                "times_searched": 0,
                "picks_triggered": [],
                "created": "2026-12-04",
                "queries": [
                    "Bank of England QT gilt demand",
                    "gilt market QT primer explained",
                    "how quantitative tightening affects gilts",
                ],
            }
        ]
        archive_hit = Item(
            item_id="arch_gilt_1",
            url="https://bankunderground.co.uk/2025/09/10/gilt-qt-liquidity",
            title="UK gilt liquidity dynamics during quantitative tightening",
            source_id="bank-underground",
            published="2025-09-10",
            excerpt="Bank of England QT impact on gilt demand and yield dynamics.",
            kind="explainer",
            region="global",
            tier="trusted",
            access="free",
            lane="archive",
            source_name="Bank Underground",
        )
        res = build_thread_lane(
            threads,
            [],
            [],
            self.profile,
            self.sources,
            None,
            today_str="2026-12-05",
            seen={},
            steering={},
            index_items=[archive_hit],
            dry_run=True,
        )
        self.assertEqual([it.item_id for it in res.items], ["arch_gilt_1"])
        self.assertEqual(res.items[0].lane, "thread")
        self.assertEqual(res.items[0].triggered_by, "t_1")


if __name__ == "__main__":
    unittest.main()
