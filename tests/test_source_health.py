"""Tests for source failure isolation, auto-disable, recovery, and error issues (B7.2, R6)."""

from __future__ import annotations

import unittest
from typing import Any

from scrip.config import ArchiveConfig, SourceConfig
from scrip.source_health import (
    record_source_failure,
    record_source_success,
    report_all_feeds_failed,
)


def _src(sid: str = "finshots", name: str = "Finshots") -> SourceConfig:
    return SourceConfig(
        id=sid,
        name=name,
        homepage="https://finshots.in",
        feed_url="https://finshots.in/rss",
        region="india",
        tier="trusted",
        default_kind="news",
        kind_mode="auto",
        access="unknown",
        topic_hints=[],
        archive=ArchiveConfig(enabled=False, type="none", url=None),
        enabled=True,
    )


class TestSourceHealth(unittest.TestCase):
    def test_auto_disable_at_5_opens_single_issue_and_recovery_closes(self) -> None:
        state: dict[str, dict[str, Any]] = {}
        src = _src()
        opened: list[tuple[str, list[str]]] = []
        closed: list[tuple[int, str]] = []

        def open_issue(title: str, body: str, labels: list[str]) -> int:
            opened.append((title, labels))
            return 42

        def close_issue(num: int, comment: str) -> None:
            closed.append((num, comment))

        for day in range(1, 5):
            entry = record_source_failure(
                state,
                src,
                error="HTTP 503",
                failure_limit=5,
                date_str=f"2026-12-0{day}",
                open_issue_fn=open_issue,
            )
            self.assertFalse(entry["auto_disabled"])
            self.assertEqual(len(opened), 0)

        entry = record_source_failure(
            state,
            src,
            error="HTTP 503",
            failure_limit=5,
            date_str="2026-12-05",
            open_issue_fn=open_issue,
        )
        self.assertTrue(entry["auto_disabled"])
        self.assertEqual(entry["health_issue_number"], 42)
        self.assertEqual(
            opened,
            [("[source-health] Finshots is failing", ["scrip", "source-health"])],
        )

        # 6th failure does not open a duplicate health issue
        record_source_failure(
            state,
            src,
            error="HTTP 503",
            failure_limit=5,
            date_str="2026-12-06",
            open_issue_fn=open_issue,
        )
        self.assertEqual(len(opened), 1)

        # Recovery resets counter, clears auto_disabled, and closes the health issue
        rec = record_source_success(
            state,
            src,
            now_iso="2026-12-07T01:30:00Z",
            etag='"e2"',
            close_issue_fn=close_issue,
        )
        self.assertEqual(rec["consecutive_failures"], 0)
        self.assertFalse(rec["auto_disabled"])
        self.assertIsNone(rec["health_issue_number"])
        self.assertEqual(closed, [(42, "Recovered")])

    def test_all_feeds_failed_opens_scrip_error_issue(self) -> None:
        opened: list[tuple[str, list[str]]] = []

        def open_issue(title: str, body: str, labels: list[str]) -> int:
            opened.append((title, labels))
            return 99

        num = report_all_feeds_failed("2026-12-04", open_issue_fn=open_issue)
        self.assertEqual(num, 99)
        self.assertEqual(
            opened,
            [("[scrip-error] all sources failed on 2026-12-04", ["scrip-error"])],
        )


if __name__ == "__main__":
    unittest.main()
