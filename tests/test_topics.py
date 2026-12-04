"""Tests for keyword topic assignment, topic need, steering, and cache pruning (B8.4, R9)."""

from __future__ import annotations

import unittest
from pathlib import Path

from scrip.config import load_profile
from scrip.topics import (
    assign_topics_from_keywords,
    compute_region_share_7d,
    compute_topic_need,
    prune_topics_cache,
)

REPO_PROFILE = Path(__file__).resolve().parent.parent / "profile.yaml"


class TestTopics(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = load_profile(REPO_PROFILE)

    def test_keyword_assignment_ordering_and_cap_3(self) -> None:
        assigned = assign_topics_from_keywords(
            "RBI repo rate cut moves bond yield and Nifty IPO rally",
            "Monetary policy liquidity and corporate bond credit spread analysis.",
            self.profile.topics,
            self.profile.topic_keywords,
        )
        # central-banking-rates has the most keyword hits
        self.assertEqual(assigned[0], "central-banking-rates")
        self.assertLessEqual(len(assigned), 3)

    def test_hint_fallback_when_no_keywords_match(self) -> None:
        assigned = assign_topics_from_keywords(
            "An unusual essay",
            "Nothing matches finance keywords here.",
            self.profile.topics,
            self.profile.topic_keywords,
            topic_hints=["business-stories", "macro-economy", "equity-markets"],
        )
        self.assertEqual(assigned, ["business-stories", "macro-economy"])

    def test_topic_need_cold_start_and_formula_and_steering(self) -> None:
        cold = compute_topic_need(
            {"days": {}}, self.profile.topics, {"more": {}, "mute": {}}, "2026-12-04"
        )
        self.assertTrue(all(v == 1.0 for v in cold.values()))

        # 10 picks all in equity-markets -> equity share = 1.0 -> need = 0.0; others = 1.0
        stats = {
            "days": {
                "2026-12-03": {
                    "picks": 10,
                    "by_topic": {"equity-markets": 10},
                    "by_region": {"india": 8, "global": 2},
                }
            }
        }
        steering = {
            "more": {"equity-markets": "2026-12-10"},
            "mute": {"macro-economy": "2026-12-30"},
        }
        need = compute_topic_need(stats, self.profile.topics, steering, "2026-12-04")
        self.assertAlmostEqual(need["equity-markets"], 0.3, places=5)
        self.assertEqual(need["macro-economy"], 0.0)
        self.assertEqual(need["fixed-income-credit"], 1.0)

    def test_region_share_7d_cold_start_and_active(self) -> None:
        small = {"days": {"2026-12-03": {"by_region": {"india": 3, "global": 1}}}}
        self.assertIsNone(compute_region_share_7d(small, "2026-12-04"))

        enough = {"days": {"2026-12-03": {"by_region": {"india": 8, "global": 2}}}}
        self.assertAlmostEqual(compute_region_share_7d(enough, "2026-12-04") or 0.0, 0.2)

    def test_prune_topics_cache_removes_entries_older_than_90_days(self) -> None:
        cache = {
            "old1": {"kind": "analysis", "topics": ["macro-economy"], "date": "2026-08-01"},
            "keep1": {"kind": "analysis", "topics": ["macro-economy"], "date": "2026-11-20"},
        }
        pruned = prune_topics_cache(cache, "2026-12-04", max_age_days=90)
        self.assertNotIn("old1", pruned)
        self.assertIn("keep1", pruned)


if __name__ == "__main__":
    unittest.main()
