"""Tests for unread pick expiry boundaries, exclusions, and idempotence (B14, R23)."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

from scrip.config import load_profile
from scrip.expiry import expire_overdue_picks
from scrip.store import read_json, write_json_atomic

REPO_PROFILE = Path(__file__).resolve().parent.parent / "profile.yaml"


def _make_open_issue(
    num: int,
    item_id: str,
    *,
    role: str = "skim",
    pick_date: str = "2026-12-04",
    expires_on: str = "2026-12-05",
    extra_labels: list[str] | None = None,
) -> dict:
    meta = {
        "item_id": item_id,
        "title": f"Title {item_id}",
        "url": f"https://example.com/{item_id}",
        "source_id": "daily-brief",
        "source_name": "The Daily Brief",
        "kind": "analysis",
        "region": "india",
        "tier": "core",
        "access": "free",
        "topics": ["macro-economy"],
        "lane": "fresh",
        "role": role,
        "pick_date": pick_date,
        "expires_on": expires_on,
        "thread_ids": [],
        "why_picked": "New from The Daily Brief (core source).",
        "excerpt": "Excerpt.",
    }
    labels = ["scrip", "pick", role] + (extra_labels or [])
    return {
        "number": num,
        "state": "open",
        "labels": [{"name": lbl} for lbl in labels],
        "body": f"Body\n<!-- scrip:meta {json.dumps(meta)} -->",
    }


class TestExpiry(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = load_profile(REPO_PROFILE)

    def test_skim_expires_on_expires_on_and_deep_two_days_later(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json_atomic(root / "seen.json", {})
            write_json_atomic(root / "queue.json", [])
            write_json_atomic(root / "stats.json", {"days": {}})

            skim = _make_open_issue(
                2, "skim01", role="skim", pick_date="2026-12-04", expires_on="2026-12-05"
            )
            deep = _make_open_issue(
                1, "deep01", role="deep", pick_date="2026-12-04", expires_on="2026-12-06"
            )
            gh = MagicMock()
            gh.list_scrip_issues.return_value = [deep, skim]

            # On 2026-12-05: skim expires, deep stays open
            res1 = expire_overdue_picks(
                self.profile, gh, today=date(2026, 12, 5), repo_root=root
            )
            self.assertEqual(res1.expired_issues, [2])
            self.assertEqual(res1.skipped_issues, [1])
            gh.add_labels.assert_called_once_with(2, ["expired"])
            gh.add_comment.assert_called_once_with(2, "Expired unread.")
            gh.close_issue.assert_called_once_with(2)
            self.assertEqual(read_json(root / "seen.json")["skim01"]["status"], "expired")
            self.assertEqual(read_json(root / "stats.json")["days"]["2026-12-05"]["expired"], 1)

            # On 2026-12-06: deep expires
            gh.reset_mock()
            gh.list_scrip_issues.return_value = [deep]
            res2 = expire_overdue_picks(
                self.profile, gh, today=date(2026, 12, 6), repo_root=root
            )
            self.assertEqual(res2.expired_issues, [1])
            gh.close_issue.assert_called_once_with(1)

    def test_noted_skipped_queued_untouched_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes").mkdir()
            (root / "notes" / "2026-12-04-noted.md").write_text(
                "---\nissue_number: 10\nitem_id: noted01\n---\n\nBody\n",
                encoding="utf-8",
            )
            write_json_atomic(
                root / "seen.json",
                {"skip01": {"status": "skipped", "date": "2026-12-04"}},
            )
            write_json_atomic(root / "queue.json", [{"item_id": "queued01"}])
            write_json_atomic(root / "stats.json", {"days": {}})

            issues = [
                _make_open_issue(10, "noted01", expires_on="2026-12-05"),
                _make_open_issue(11, "skip01", expires_on="2026-12-05"),
                _make_open_issue(12, "queued01", expires_on="2026-12-05"),
                _make_open_issue(
                    13, "already_exp", expires_on="2026-12-05", extra_labels=["expired"]
                ),
            ]
            gh = MagicMock()
            gh.list_scrip_issues.return_value = issues

            res = expire_overdue_picks(
                self.profile, gh, today=date(2026, 12, 10), repo_root=root
            )
            self.assertEqual(res.expired_issues, [])
            gh.close_issue.assert_not_called()


if __name__ == "__main__":
    unittest.main()
