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


    def test_daily_run_opens_health_issue_once_and_recovers_on_success(self) -> None:
        import shutil
        import tempfile
        from datetime import UTC, datetime
        from pathlib import Path
        from unittest.mock import MagicMock

        import yaml

        from scrip.daily import run_daily
        from scrip.sources.http import PoliteHttpClient
        from scrip.store import read_json, write_json_atomic

        repo_root = Path(__file__).resolve().parent.parent
        rss_bytes = (repo_root / "tests/fixtures/rss2_sample.xml").read_bytes()

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            for fn in (
                "profile.yaml",
                "seen.json",
                "stats.json",
                "topics.json",
                "steering.json",
                "source_state.json",
                "queue.json",
                "threads.json",
            ):
                shutil.copy(repo_root / fn, repo / fn)
            (repo / "runs").mkdir(exist_ok=True)
            (repo / "notes").mkdir(exist_ok=True)
            srcs = [
                {
                    "id": "demo-feed",
                    "name": "Demo Feed",
                    "homepage": "https://demo.example.com",
                    "feed_url": "https://demo.example.com/feed",
                    "region": "india",
                    "tier": "core",
                    "default_kind": "analysis",
                    "kind_mode": "fixed",
                    "access": "free",
                    "topic_hints": [],
                    "archive": {"enabled": False, "type": "none", "url": None},
                    "enabled": True,
                }
            ]
            (repo / "sources.yaml").write_text(
                yaml.safe_dump(srcs, sort_keys=False), encoding="utf-8"
            )
            write_json_atomic(
                repo / "source_state.json",
                {
                    "demo-feed": {
                        "etag": None,
                        "last_modified": None,
                        "consecutive_failures": 4,
                        "auto_disabled": False,
                        "last_success": None,
                        "last_error": "HTTP 503",
                        "health_issue_number": None,
                    }
                },
            )

            fail_sess = MagicMock()
            fail_sess.get.return_value = MagicMock(status_code=503, headers={}, content=b"")
            http_fail = PoliteHttpClient("AaditJain11", session=fail_sess, sleep_fn=lambda _: None)
            arxiv = MagicMock()
            arxiv.fetch_recent.return_value = []
            arxiv.search_query.return_value = []
            gh = MagicMock()
            gh.list_scrip_issues.return_value = []
            gh.create_issue.return_value = {"number": 77}

            run_daily(
                root=repo,
                dry_run=False,
                now=datetime(2026, 12, 5, 2, 0, tzinfo=UTC),
                llm_client=None,
                http_client=http_fail,
                arxiv_client=arxiv,
                gh_client=gh,
            )
            st = read_json(repo / "source_state.json")["demo-feed"]
            self.assertTrue(st["auto_disabled"])
            self.assertEqual(st["health_issue_number"], 77)
            health_calls = [
                c for c in gh.create_issue.call_args_list
                if "[source-health]" in str((c.args or (c.kwargs.get("title", ""),))[0])
            ]
            self.assertEqual(len(health_calls), 1)

            st["auto_disabled"] = False
            write_json_atomic(repo / "source_state.json", {"demo-feed": st})
            ok_sess = MagicMock()
            ok_resp = MagicMock(status_code=200, headers={}, content=rss_bytes)
            ok_resp.iter_content.side_effect = lambda **_: iter([rss_bytes])
            ok_sess.get.return_value = ok_resp
            http_ok = PoliteHttpClient("AaditJain11", session=ok_sess, sleep_fn=lambda _: None)

            run_daily(
                root=repo,
                dry_run=False,
                now=datetime(2026, 12, 6, 2, 0, tzinfo=UTC),
                llm_client=None,
                http_client=http_ok,
                arxiv_client=arxiv,
                gh_client=gh,
            )
            st2 = read_json(repo / "source_state.json")["demo-feed"]
            self.assertFalse(st2["auto_disabled"])
            self.assertIsNone(st2["health_issue_number"])
            gh.add_comment.assert_called_once_with(77, "Recovered")
            gh.close_issue.assert_called_once_with(77)


if __name__ == "__main__":
    unittest.main()
