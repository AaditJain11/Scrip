"""Tests for pre-filter allocation, redistribution, and region guarantee (PRD B8.8)."""

from __future__ import annotations

import unittest
from pathlib import Path

from scrip.candidates import prefilter_candidates
from scrip.config import load_profile
from scrip.models import Item

REPO_PROFILE = Path(__file__).resolve().parent.parent / "profile.yaml"


def _item(iid: str, lane: str, region: str, tier: str = "core") -> Item:
    return Item(
        item_id=iid,
        url=f"https://example.com/{iid}",
        title=f"Title {iid}",
        source_id=f"src-{region}",
        published="2026-12-03",
        excerpt="Finance explainer text.",
        kind="analysis" if lane == "fresh" else "research",
        region=region,
        tier=tier,
        access="free",
        topics=["macro-economy"],
        lane=lane,
    )


class TestPrefilter(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = load_profile(REPO_PROFILE)

    def test_redistribution_and_region_guarantee_swaps(self) -> None:
        # 50 india fresh items + 10 global fresh items, empty thread/archive/research
        fresh = [_item(f"in{i:02d}", "fresh", "india", tier="core") for i in range(50)] + [
            _item(f"gl{i:02d}", "fresh", "global", tier="experimental") for i in range(10)
        ]
        selected, _ = prefilter_candidates(
            {"fresh": fresh, "research": [], "thread": [], "archive": []},
            self.profile,
            today_str="2026-12-04",
            topic_need={"macro-economy": 1.0},
        )
        self.assertEqual(len(selected), 40)
        global_count = sum(1 for it in selected if it.region == "global")
        self.assertEqual(global_count, 8)

    def test_largest_remainder_across_two_lanes(self) -> None:
        # fresh weight 0.35, research weight 0.15 -> normalized 0.70 / 0.30 -> 28 and 12 of 40
        fresh = [_item(f"in{i:02d}", "fresh", "india") for i in range(40)]
        research = [_item(f"re{i:02d}", "research", "global", tier="trusted") for i in range(20)]
        selected, _ = prefilter_candidates(
            {"fresh": fresh, "research": research, "thread": [], "archive": []},
            self.profile,
            today_str="2026-12-04",
            topic_need={"macro-economy": 1.0},
        )
        self.assertEqual(len(selected), 40)
        self.assertEqual(sum(1 for it in selected if it.lane == "fresh"), 28)
        self.assertEqual(sum(1 for it in selected if it.lane == "research"), 12)


    def test_thread_lane_allocation_and_kind_bonus(self) -> None:
        fresh = [_item(f"in{i:02d}", "fresh", "india") for i in range(30)]
        th_exp = _item("th_explainer", "thread", "india", tier="trusted")
        th_exp.kind = "explainer"
        th_exp.triggered_by = "t_1"
        th_news = _item("th_news", "thread", "india", tier="trusted")
        th_news.kind = "news"
        th_news.triggered_by = "t_1"
        selected, scores = prefilter_candidates(
            {"fresh": fresh, "research": [], "thread": [th_exp, th_news], "archive": []},
            self.profile,
            today_str="2026-12-04",
            topic_need={"macro-economy": 1.0},
            thread_scores={"th_explainer": 1.0, "th_news": 1.0},
            thread_types={"t_1": "prerequisite"},
        )
        self.assertIn("th_explainer", [it.item_id for it in selected])
        # prerequisite prefers explainer -> +0.20 kind_bonus over news
        self.assertAlmostEqual(scores["th_explainer"] - scores["th_news"], 0.20, places=6)


if __name__ == "__main__":
    unittest.main()
