"""Tests for cleaning, de-duplication, and exclusions (PRD B8.6)."""

from __future__ import annotations

import unittest

from scrip.dedup import clean_dedup_exclude, normalize_title_tokens
from scrip.models import Item


def _mk_item(
    iid: str,
    title: str,
    *,
    published: str = "2026-12-03",
    tier: str = "trusted",
    excerpt: str = "A solid finance explainer.",
    source_name: str = "Source A",
    access: str = "free",
    topics: list[str] | None = None,
) -> Item:
    return Item(
        item_id=iid,
        url=f"https://example.com/{iid}",
        title=title,
        source_id="src-a",
        published=published,
        excerpt=excerpt,
        kind="analysis",
        region="india",
        tier=tier,
        access=access,
        topics=topics or ["macro-economy"],
        source_name=source_name,
    )


class TestDedup(unittest.TestCase):
    def test_suffix_removal_and_jaccard_exact_08_and_below(self) -> None:
        toks = normalize_title_tokens(
            "RBI cuts repo rate today | The Daily Brief", "The Daily Brief"
        )
        self.assertEqual(toks, ["rbi", "cuts", "repo", "rate", "today"])

        # 4 shared out of 5 union = exact 0.8 -> deduplicate, keep core over trusted
        a = _mk_item("a1", "rbi cuts repo rate", tier="trusted", published="2026-12-01")
        b = _mk_item("b1", "rbi cuts repo rate today", tier="core", published="2026-12-03")
        res = clean_dedup_exclude(
            [a, b],
            today_str="2026-12-04",
            seen={},
            queue=[],
            steering={},
            blocked_domains=[],
            blocked_keywords=[],
        )
        self.assertEqual([it.item_id for it in res], ["b1"])

        # 3 shared out of 5 union = 0.6 < 0.8 -> keep both
        c = _mk_item("c1", "rbi cuts repo rate", published="2026-12-03")
        d = _mk_item("d1", "rbi cuts repo bond yields", published="2026-12-03")
        res2 = clean_dedup_exclude(
            [c, d],
            today_str="2026-12-04",
            seen={},
            queue=[],
            steering={},
            blocked_domains=[],
            blocked_keywords=[],
        )
        self.assertEqual(len(res2), 2)

    def test_outside_3_day_window_not_deduped(self) -> None:
        a = _mk_item("a1", "rbi cuts repo rate today", published="2026-11-28")
        b = _mk_item("b1", "rbi cuts repo rate today", published="2026-12-03")
        res = clean_dedup_exclude(
            [a, b],
            today_str="2026-12-04",
            seen={},
            queue=[],
            steering={},
            blocked_domains=[],
            blocked_keywords=[],
        )
        self.assertEqual(len(res), 2)

    def test_seen_queue_paywalled_and_muted_exclusions(self) -> None:
        items = [
            _mk_item("read1", "Read item"),
            _mk_item("skip_recent", "Recently skipped"),
            _mk_item("skip_old", "Old skipped"),
            _mk_item("queued1", "Queued item"),
            _mk_item("pay1", "Paywalled item", access="paywalled"),
            _mk_item("muted1", "Muted topic item", topics=["derivatives-risk"]),
            _mk_item("ok1", "Keep me"),
        ]
        seen = {
            "read1": {"status": "read", "date": "2025-01-01"},
            "skip_recent": {"status": "skipped", "date": "2026-11-20"},
            "skip_old": {"status": "skipped", "date": "2026-09-01"},
        }
        queue = [{"item_id": "queued1"}]
        steering = {"more": {}, "mute": {"derivatives-risk": "2026-12-30"}}
        res = clean_dedup_exclude(
            items,
            today_str="2026-12-04",
            seen=seen,
            queue=queue,
            steering=steering,
            blocked_domains=[],
            blocked_keywords=[],
            allow_paywalled=False,
        )
        self.assertEqual([it.item_id for it in res], ["skip_old", "ok1"])


if __name__ == "__main__":
    unittest.main()
