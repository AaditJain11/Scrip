"""Tests for fresh and research lanes (PRD B8.7, Milestone F2 scope)."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock

from scrip.candidates import build_fresh_lane, build_research_lane, merge_lanes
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


if __name__ == "__main__":
    unittest.main()
