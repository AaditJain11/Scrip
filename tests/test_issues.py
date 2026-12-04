"""Tests for B11.1 pick issues, B11.4 prompt pack, labels, and idempotence (B14)."""

from __future__ import annotations

import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

from scrip.config import load_profile
from scrip.issues import (
    SYSTEM_LABELS,
    GitHubClient,
    build_issue_labels,
    build_issue_metadata,
    build_issue_title,
    create_pick_issues_idempotent,
    parse_issue_metadata,
    render_pick_issue_body,
)
from scrip.models import Item
from scrip.ranker import Pick

REPO_PROFILE = Path(__file__).resolve().parent.parent / "profile.yaml"

EXACT_META_KEYS = {
    "item_id",
    "title",
    "url",
    "source_id",
    "source_name",
    "kind",
    "region",
    "tier",
    "access",
    "topics",
    "lane",
    "role",
    "pick_date",
    "expires_on",
    "thread_ids",
    "why_picked",
    "excerpt",
}


class TestIssues(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = load_profile(REPO_PROFILE)

    def _sample_pick(
        self,
        *,
        role: str = "deep",
        title: str = "How RBI Repo Rate Moves Bond Yields",
        access: str = "free",
        tier: str = "core",
        thin_excerpt: bool = False,
        topics: list[str] | None = None,
        triggered_by: str | None = None,
    ) -> Pick:
        it = Item(
            item_id="abc123def456",
            url="https://thedailybrief.zerodha.com/p/rbi-repo",
            title=title,
            source_id="daily-brief",
            published="2026-12-03",
            excerpt="Clear explanation of monetary transmission in India.",
            kind="analysis",
            region="india",
            tier=tier,
            access=access,
            topics=["central-banking-rates"] if topics is None else topics,
            reading_minutes=12,
            lane="fresh",
            triggered_by=triggered_by,
            thin_excerpt=thin_excerpt,
            source_name="The Daily Brief",
        )
        return Pick(
            item=it,
            role=role,
            score=0.91,
            adj_score=0.91,
            reason="Explains transmission mechanics clearly.",
            why_picked="New from The Daily Brief (core source).",
        )

    def test_title_truncation_at_120_chars(self) -> None:
        long_title = "A" * 140
        t = build_issue_title(self._sample_pick(title=long_title))
        self.assertTrue(t.startswith("[deep] "))
        body_title = t[len("[deep] ") :]
        self.assertEqual(len(body_title), 120)
        self.assertTrue(body_title.endswith("…"))

    def test_labels_with_and_without_primary_topic(self) -> None:
        p1 = self._sample_pick(topics=["central-banking-rates", "macro-economy"])
        self.assertEqual(
            build_issue_labels(p1),
            [
                "scrip",
                "pick",
                "deep",
                "kind:analysis",
                "region:india",
                "lane:fresh",
                "topic:central-banking-rates",
            ],
        )
        p2 = self._sample_pick(role="skim", topics=[])
        self.assertEqual(
            build_issue_labels(p2),
            ["scrip", "pick", "skim", "kind:analysis", "region:india", "lane:fresh"],
        )

    def test_body_snapshot_exact_order_and_meta_keys(self) -> None:
        pick = self._sample_pick()
        body = render_pick_issue_body(
            pick,
            pick_date=date(2026, 12, 4),
            profile=self.profile,
            llm_degraded=False,
            open_threads=[],
            recent_note_titles=[],
        )
        # Verify exact B11.1 section ordering
        ordered_markers = [
            "**Source:** The Daily Brief · **Published:** 2026-12-03 · **Kind:** analysis",
            "**Access:** free · **Reading time:** 12 min · **Topics:** central-banking-rates",
            "**Read:** https://thedailybrief.zerodha.com/p/rbi-repo",
            "> Clear explanation of monetary transmission in India.",
            "**Why picked:** New from The Daily Brief (core source).",
            "**Why it may interest you:** Explains transmission mechanics clearly.",
            "**Related open threads:**\nNone",
            "<details><summary>Chat prompt (paste into your LLM)</summary>",
            "**Explain my gap**",
            "My open threads: none",
            "What I read recently: none",
            "**Challenge my understanding**",
            "**Connect to my past notes**",
            "Do not recommend buying or selling anything",
            "## Understood",
            "## Gaps",
            "_For learning only; not investment advice. Content belongs to its publisher._",
            "<!-- scrip:meta ",
        ]
        pos = -1
        for marker in ordered_markers:
            idx = body.find(marker, pos + 1)
            self.assertGreater(idx, pos, f"Marker out of order or missing: {marker}")
            pos = idx

        meta = parse_issue_metadata(body)
        self.assertIsNotNone(meta)
        assert meta is not None
        self.assertEqual(set(meta.keys()), EXACT_META_KEYS)
        self.assertEqual(meta["pick_date"], "2026-12-04")
        self.assertEqual(meta["expires_on"], "2026-12-06")

    def test_conditional_lines_and_degraded_omits_llm_reason(self) -> None:
        pick = self._sample_pick(access="unknown", tier="experimental", thin_excerpt=True)
        body = render_pick_issue_body(
            pick,
            pick_date=date(2026, 12, 4),
            profile=self.profile,
            llm_degraded=True,
        )
        self.assertIn("_Access not verified._", body)
        self.assertIn("_Experimental source: treat with care._", body)
        self.assertIn("_Short excerpt: the source gave little text._", body)
        self.assertNotIn("**Why it may interest you:**", body)

    def test_idempotent_creation_skips_same_date_and_item_id(self) -> None:
        pick = self._sample_pick()
        existing_body = render_pick_issue_body(pick, date(2026, 12, 4), self.profile)

        session = MagicMock()
        list_resp = MagicMock(status_code=200)
        list_resp.json.return_value = [{"number": 10, "state": "open", "body": existing_body}]
        session.get.return_value = list_resp
        session.post.return_value = MagicMock(status_code=201)

        gh = GitHubClient(repo="AaditJain11/Scrip", token="tok", session=session)
        created, skipped = create_pick_issues_idempotent(
            [pick], date(2026, 12, 4), self.profile, gh
        )
        self.assertEqual(created, [])
        self.assertEqual(skipped, ["abc123def456"])
        # System labels were ensured, but no /issues POST occurred
        post_urls = [c.args[0] for c in session.post.call_args_list]
        self.assertTrue(all(u.endswith("/labels") for u in post_urls))
        ensured_names = {c.kwargs["json"]["name"] for c in session.post.call_args_list}
        for req_lbl in SYSTEM_LABELS:
            self.assertIn(req_lbl, ensured_names)

        # Verify metadata helper directly
        meta = build_issue_metadata(pick, date(2026, 12, 4), self.profile)
        self.assertEqual(meta["role"], "deep")


    def test_idempotent_same_date_slot_cap_prevents_different_picks_on_rerun(self) -> None:
        # Run 1 already created 1 deep + 2 skims today
        p_deep = self._sample_pick(role="deep", title="Deep 1")
        p_skim1 = self._sample_pick(role="skim", title="Skim 1")
        p_skim2 = self._sample_pick(role="skim", title="Skim 2")
        p_skim1.item.item_id = "skim001"
        p_skim2.item.item_id = "skim002"

        existing = [
            {
                "number": 1,
                "state": "open",
                "body": render_pick_issue_body(p_deep, date(2026, 12, 4), self.profile),
            },
            {
                "number": 2,
                "state": "open",
                "body": render_pick_issue_body(p_skim1, date(2026, 12, 4), self.profile),
            },
            {
                "number": 3,
                "state": "open",
                "body": render_pick_issue_body(p_skim2, date(2026, 12, 4), self.profile),
            },
        ]
        # Run 2 picks 3 completely different items due to LLM non-determinism
        new_deep = self._sample_pick(role="deep", title="Different Deep")
        new_deep.item.item_id = "other_deep"
        new_skim = self._sample_pick(role="skim", title="Different Skim")
        new_skim.item.item_id = "other_skim"

        session = MagicMock()
        list_resp = MagicMock(status_code=200)
        list_resp.json.return_value = existing
        session.get.return_value = list_resp
        session.post.return_value = MagicMock(status_code=201)

        gh = GitHubClient(repo="AaditJain11/Scrip", token="tok", session=session)
        created, skipped = create_pick_issues_idempotent(
            [new_deep, new_skim], date(2026, 12, 4), self.profile, gh
        )
        self.assertEqual(created, [])
        self.assertEqual(skipped, ["other_deep", "other_skim"])


    def test_prompt_pack_shows_recent_note_titles_newest_first(self) -> None:
        pick = self._sample_pick()
        body = render_pick_issue_body(
            pick,
            pick_date=date(2026, 12, 4),
            profile=self.profile,
            open_threads=[],
            recent_note_titles=["Newest Note", "Older Note"],
        )
        self.assertIn("What I read recently: Newest Note, Older Note", body)
        self.assertIn("My open threads: none", body)


    def test_related_open_threads_cap_3_and_prompt_pack_cap_5_newest_first(self) -> None:
        open_threads = [
            {"id": "t_1", "concept": "repo rate", "created": "2026-12-01"},
            {"id": "t_2", "concept": "bond yields", "created": "2026-12-02"},
            {"id": "t_3", "concept": "monetary transmission", "created": "2026-12-03"},
            {"id": "t_4", "concept": "rbi policy", "created": "2026-12-04"},
            {"id": "t_5", "concept": "fiscal deficit", "created": "2026-12-05"},
            {"id": "t_6", "concept": "copper prices", "created": "2026-12-06"},
        ]
        pick = self._sample_pick(triggered_by="t_1")
        body = render_pick_issue_body(
            pick,
            pick_date=date(2026, 12, 4),
            profile=self.profile,
            open_threads=open_threads,
        )
        meta = parse_issue_metadata(body)
        assert meta is not None
        self.assertEqual(len(meta["thread_ids"]), 3)
        self.assertEqual(meta["thread_ids"][0], "t_1")
        self.assertIn("- t_1: repo rate", body)
        # Prompt pack shows 5 newest threads (t_6..t_2), omitting oldest t_1
        self.assertIn(
            "My open threads: t_6: copper prices, t_5: fiscal deficit, "
            "t_4: rbi policy, t_3: monetary transmission, t_2: bond yields",
            body,
        )


if __name__ == "__main__":
    unittest.main()
