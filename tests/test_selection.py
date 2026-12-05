"""Tests for B9 selection rules, R10 hard constraints, R21 shortfall, and 14-day sim."""

from __future__ import annotations

import unittest
from datetime import date, timedelta
from pathlib import Path

from scrip.config import load_profile
from scrip.models import Item
from scrip.ranker import select_picks
from scrip.topics import compute_region_share_7d, compute_topic_need

REPO_PROFILE = Path(__file__).resolve().parent.parent / "profile.yaml"


def _mk(
    iid: str,
    *,
    source_id: str = "daily-brief",
    kind: str = "analysis",
    region: str = "india",
    tier: str = "core",
    lane: str = "fresh",
    topics: list[str] | None = None,
    triggered_by: str | None = None,
) -> Item:
    return Item(
        item_id=iid,
        url=f"https://example.com/{iid}",
        title=f"Item {iid}",
        source_id=source_id,
        published="2026-12-03",
        excerpt="Finance reading.",
        kind=kind,
        region=region,
        tier=tier,
        access="free",
        topics=topics or ["macro-economy"],
        lane=lane,
        triggered_by=triggered_by,
        source_name=source_id,
    )


class TestSelection(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = load_profile(REPO_PROFILE)
        self.need = {t: 1.0 for t in self.profile.topics}

    def test_deep_never_news_and_hard_constraints_across_all_slots(self) -> None:
        cands = [
            _mk("n1", source_id="s1", kind="news", region="india", tier="trusted"),
            _mk("n2", source_id="s2", kind="news", region="india", tier="trusted"),
            _mk("g1", source_id="s3", kind="analysis", region="global", tier="experimental"),
            _mk(
                "g2",
                source_id="s4",
                kind="research",
                region="global",
                tier="experimental",
                lane="research",
            ),
            _mk(
                "i1",
                source_id="s5",
                kind="explainer",
                region="india",
                tier="core",
                topics=["fixed-income-credit"],
            ),
        ]
        scores = {
            "n1": (0.99, "top news"),
            "n2": (0.95, "second news"),
            "g1": (0.90, "global exp deep"),
            "g2": (0.88, "global exp research"),
            "i1": (0.70, "india core"),
        }
        res = select_picks(
            cands,
            scores,
            self.profile,
            topic_need=self.need,
            region_share_7d=None,
            today_str="2026-12-04",
        )
        deep = [p for p in res.picks if p.role == "deep"]
        self.assertEqual(len(deep), 1)
        self.assertNotEqual(deep[0].item.kind, "news")
        self.assertLessEqual(sum(1 for p in res.picks if p.item.kind == "news"), 1)
        self.assertLessEqual(sum(1 for p in res.picks if p.item.tier == "experimental"), 1)
        self.assertLessEqual(sum(1 for p in res.picks if p.item.region == "global"), 1)

    def test_promoted_items_exempt_but_count_toward_hard_totals(self) -> None:
        promoted = [
            {
                "item_id": "p_glob",
                "title": "Promoted Global",
                "url": "https://example.com/pg",
                "source_id": "damodaran",
                "kind": "explainer",
                "region": "global",
                "tier": "core",
                "access": "free",
                "topics": ["corporate-finance-valuation"],
                "excerpt": "Valuation.",
                "queued_on": "2026-12-01",
                "promote": "deep",
            }
        ]
        cands = [
            _mk("g2", source_id="bis", kind="research", region="global", lane="research"),
            _mk("i1", source_id="daily-brief", kind="analysis", region="india"),
            _mk(
                "i2",
                source_id="varsity",
                kind="explainer",
                region="india",
                topics=["fixed-income-credit"],
            ),
        ]
        scores = {"g2": (0.99, ""), "i1": (0.8, ""), "i2": (0.7, "")}
        res = select_picks(
            cands,
            scores,
            self.profile,
            topic_need=self.need,
            region_share_7d=None,
            today_str="2026-12-04",
            promoted_entries=promoted,
        )
        # Promoted global already used the 1-global cap -> remaining slots must be india
        self.assertEqual(res.picks[0].item.item_id, "p_glob")
        self.assertEqual(sum(1 for p in res.picks if p.item.region == "global"), 1)

    def test_r21_global_shortfall_fills_from_india_and_logs(self) -> None:
        cands = [
            _mk("i1", source_id="s1", region="india"),
            _mk("i2", source_id="s2", region="india", topics=["fixed-income-credit"]),
            _mk("i3", source_id="s3", region="india", topics=["equity-markets"]),
        ]
        scores = {"i1": (0.9, ""), "i2": (0.8, ""), "i3": (0.7, "")}
        res = select_picks(
            cands,
            scores,
            self.profile,
            topic_need=self.need,
            region_share_7d=0.0,
            today_str="2026-12-04",
        )
        self.assertEqual(len(res.picks), 3)
        self.assertIn("global_shortfall", res.warnings)

    def test_wildcard_surfaces_other_topics_when_one_topic_dominates(self) -> None:
        # Criterion 5: equity-markets dominates scores, but fixed-income-credit is neediest
        need = {t: (0.0 if t == "equity-markets" else 1.0) for t in self.profile.topics}
        cands = [
            _mk("e1", source_id="s1", topics=["equity-markets"]),
            _mk("e2", source_id="s2", topics=["equity-markets"]),
            _mk("e3", source_id="s3", topics=["equity-markets"]),
            _mk("other1", source_id="s4", topics=["fixed-income-credit"]),
        ]
        scores = {"e1": (0.95, ""), "e2": (0.90, ""), "e3": (0.85, ""), "other1": (0.60, "")}
        res = select_picks(
            cands,
            scores,
            self.profile,
            topic_need=need,
            region_share_7d=None,
            today_str="2026-12-04",
        )
        picked_topics = {p.item.topics[0] for p in res.picks}
        self.assertIn("fixed-income-credit", picked_topics)
        self.assertTrue(any(p.is_wildcard and "(wildcard)" in p.why_picked for p in res.picks))

    def test_14_day_simulation_india_share_within_10_points_of_80_pct(self) -> None:
        # Criterion 4: over a simulated 14-day run, India share stays within 10 points of 80%
        stats: dict = {"days": {}}
        start = date(2026, 12, 1)
        total_india = 0
        total_global = 0

        for day_idx in range(14):
            d_str = (start + timedelta(days=day_idx)).isoformat()
            region_share = compute_region_share_7d(stats, d_str, region_window_days=7)
            need = compute_topic_need(stats, self.profile.topics, {}, d_str, topic_window_days=30)

            in_topics = self.profile.topics
            t1 = in_topics[(day_idx * 3) % len(in_topics)]
            t2 = in_topics[(day_idx * 3 + 1) % len(in_topics)]
            t3 = in_topics[(day_idx * 3 + 2) % len(in_topics)]
            cands = [
                _mk(
                    f"in1_{day_idx}",
                    source_id="daily-brief",
                    region="india",
                    topics=[t1],
                ),
                _mk(
                    f"in2_{day_idx}",
                    source_id="varsity",
                    region="india",
                    topics=[t2],
                ),
                _mk(
                    f"in3_{day_idx}",
                    source_id="z-connect",
                    region="india",
                    topics=[t3],
                ),
                _mk(
                    f"gl1_{day_idx}",
                    source_id="damodaran",
                    region="global",
                    topics=["corporate-finance-valuation"],
                ),
                _mk(
                    f"gl2_{day_idx}",
                    source_id="arxiv",
                    region="global",
                    lane="research",
                    kind="research",
                    topics=["quant-research"],
                ),
            ]
            # Slightly higher base score for india so global only wins when boosted by region_bonus
            scores = {
                f"in1_{day_idx}": (0.82, ""),
                f"in2_{day_idx}": (0.80, ""),
                f"in3_{day_idx}": (0.78, ""),
                f"gl1_{day_idx}": (0.74, ""),
                f"gl2_{day_idx}": (0.72, ""),
            }
            res = select_picks(
                cands,
                scores,
                self.profile,
                topic_need=need,
                region_share_7d=region_share,
                today_str=d_str,
            )
            day_in = sum(1 for p in res.picks if p.item.region == "india")
            day_gl = sum(1 for p in res.picks if p.item.region == "global")
            total_india += day_in
            total_global += day_gl
            by_topic: dict[str, int] = {}
            for p in res.picks:
                t = p.item.topics[0]
                by_topic[t] = by_topic.get(t, 0) + 1
            stats["days"][d_str] = {
                "picks": len(res.picks),
                "by_region": {"india": day_in, "global": day_gl},
                "by_topic": by_topic,
            }

        india_share = total_india / (total_india + total_global)
        self.assertGreaterEqual(india_share, 0.70)
        self.assertLessEqual(india_share, 0.90)

    def test_thread_rule_both_directions(self) -> None:
        threads = [
            {"id": "t_1", "concept": "repo rate", "type": "prerequisite", "created": "2026-12-01"}
        ]
        # Direction 1: thread candidate not picked initially -> replaces lowest-adj skim
        cands = [
            _mk("f1", source_id="s1", lane="fresh"),
            _mk("f2", source_id="s2", lane="fresh", topics=["fixed-income-credit"]),
            _mk("f3", source_id="s3", lane="fresh", topics=["equity-markets"]),
            _mk("th1", source_id="s4", lane="thread", kind="explainer", triggered_by="t_1"),
        ]
        scores = {"f1": (0.9, ""), "f2": (0.8, ""), "f3": (0.7, ""), "th1": (0.5, "")}
        res = select_picks(
            cands,
            scores,
            self.profile,
            topic_need=self.need,
            region_share_7d=None,
            today_str="2026-12-04",
            open_threads=threads,
        )
        self.assertTrue(any(p.item.lane == "thread" for p in res.picks))

        # Direction 2: all picks are thread-lane -> replaces lowest-adj skim with non-thread
        cands2 = [
            _mk("th1", source_id="s1", lane="thread", triggered_by="t_1"),
            _mk(
                "th2", source_id="s2", lane="thread", triggered_by="t_1",
                topics=["fixed-income-credit"],
            ),
            _mk(
                "th3", source_id="s3", lane="thread", triggered_by="t_1",
                topics=["equity-markets"],
            ),
            _mk("f1", source_id="s4", lane="fresh", topics=["banking-financial-system"]),
        ]
        scores2 = {"th1": (0.95, ""), "th2": (0.90, ""), "th3": (0.85, ""), "f1": (0.40, "")}
        res2 = select_picks(
            cands2,
            scores2,
            self.profile,
            topic_need=self.need,
            region_share_7d=None,
            today_str="2026-12-04",
            open_threads=threads,
        )
        self.assertTrue(any(p.item.lane != "thread" for p in res2.picks))


    def test_thread_deep_preference_beats_higher_fresh_score(self) -> None:
        threads = [
            {"id": "t_1", "concept": "gilt QT", "type": "detail", "created": "2026-12-01"}
        ]
        cands = [
            _mk("f_top", source_id="s1", kind="analysis", lane="fresh"),
            _mk("th_deep", source_id="s2", kind="analysis", lane="thread", triggered_by="t_1"),
            _mk(
                "f_s",
                source_id="s3",
                kind="explainer",
                lane="fresh",
                topics=["fixed-income-credit"],
            ),
        ]
        scores = {"f_top": (0.98, ""), "th_deep": (0.72, ""), "f_s": (0.70, "")}
        res = select_picks(
            cands,
            scores,
            self.profile,
            topic_need=self.need,
            region_share_7d=None,
            today_str="2026-12-04",
            open_threads=threads,
        )
        deep = [p for p in res.picks if p.role == "deep"][0]
        self.assertEqual(deep.item.item_id, "th_deep")
        self.assertEqual(deep.why_picked, "Matches your thread t_1 (gilt QT) from 2026-12-01.")


    def test_r37_thread_deep_floor_at_0_49_vs_0_50_and_skim_rule_and_log_flag(self) -> None:
        threads = [
            {
                "id": "t_1",
                "concept": "QT and gilt market dynamics",
                "type": "open_question",
                "status": "open",
                "created": "2026-12-04",
            }
        ]
        items = [
            _mk(
                "th_deep",
                kind="explainer",
                region="india",
                source_id="varsity",
                lane="thread",
                topics=["fixed-income-credit"],
                triggered_by="t_1",
            ),
            _mk(
                "fr_deep",
                kind="analysis",
                region="india",
                source_id="daily-brief",
                lane="fresh",
                topics=["macro-economy"],
            ),
            _mk(
                "fr_skim1",
                kind="explainer",
                region="india",
                source_id="finshots",
                lane="fresh",
                topics=["equity-markets"],
            ),
            _mk(
                "fr_skim2",
                kind="story",
                region="india",
                source_id="z-connect",
                lane="fresh",
                topics=["business-stories"],
            ),
        ]
        need = {t: 0.5 for t in self.profile.topics}

        # Case 1: s = 0.49 -> floor skips thread item for deep, sets flag True,
        # and B9 step 5 still places the thread item as a skim.
        scores_49 = {
            "th_deep": (0.49, "weak match"),
            "fr_deep": (0.85, "strong fresh"),
            "fr_skim1": (0.70, "good"),
            "fr_skim2": (0.60, "ok"),
        }
        res_49 = select_picks(
            items,
            scores_49,
            self.profile,
            topic_need=need,
            region_share_7d=0.20,
            today_str="2026-12-05",
            open_threads=threads,
        )
        deep_49 = [p for p in res_49.picks if p.role == "deep"]
        skims_49 = [p for p in res_49.picks if p.role == "skim"]
        self.assertEqual(deep_49[0].item.item_id, "fr_deep")
        self.assertTrue(res_49.thread_deep_skipped_low_score)
        self.assertIn("th_deep", [p.item.item_id for p in skims_49])

        # Case 2: s = 0.50 -> meets floor, thread item becomes deep, flag False.
        scores_50 = {**scores_49, "th_deep": (0.50, "meets floor")}
        res_50 = select_picks(
            items,
            scores_50,
            self.profile,
            topic_need=need,
            region_share_7d=0.20,
            today_str="2026-12-05",
            open_threads=threads,
        )
        deep_50 = [p for p in res_50.picks if p.role == "deep"]
        self.assertEqual(deep_50[0].item.item_id, "th_deep")
        self.assertFalse(res_50.thread_deep_skipped_low_score)

        # Case 3: s = 0.49 but thread item STILL has highest adj overall
        # -> floor did not change the outcome, so flag remains False.
        scores_unchanged = {
            "th_deep": (0.49, "best overall anyway"),
            "fr_deep": (0.40, "lower"),
            "fr_skim1": (0.35, "lower"),
            "fr_skim2": (0.30, "lower"),
        }
        res_unchanged = select_picks(
            items,
            scores_unchanged,
            self.profile,
            topic_need=need,
            region_share_7d=0.20,
            today_str="2026-12-05",
            open_threads=threads,
        )
        deep_u = [p for p in res_unchanged.picks if p.role == "deep"]
        self.assertEqual(deep_u[0].item.item_id, "th_deep")
        self.assertFalse(res_unchanged.thread_deep_skipped_low_score)


if __name__ == "__main__":
    unittest.main()
