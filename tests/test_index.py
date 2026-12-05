"""Tests for sitemap crawler, archive indexer, R12, D4, recovery, and index.yml (B14, F5b)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import yaml

from scrip.config import load_profile, load_sources
from scrip.index import load_archive_index, load_source_index_rows, run_index
from scrip.sources.http import PoliteHttpClient
from scrip.sources.sitemap import (
    SitemapError,
    extract_html_metadata,
    fetch_sitemap_entries,
    parse_sitemap_xml,
)
from scrip.store import read_json, write_json_atomic

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = REPO_ROOT / "tests" / "fixtures"


def _make_resp(status: int, body: bytes, ctype: str = "text/html") -> MagicMock:
    resp = MagicMock(status_code=status, content=body, headers={"Content-Type": ctype})
    resp.iter_content.side_effect = lambda **_: iter([body])
    return resp


def _setup_repo(td: Path, *, sources_override: list[dict] | None = None) -> Path:
    shutil.copy(REPO_ROOT / "profile.yaml", td / "profile.yaml")
    if sources_override is None:
        shutil.copy(REPO_ROOT / "sources.yaml", td / "sources.yaml")
    else:
        (td / "sources.yaml").write_text(
            yaml.safe_dump(sources_override, sort_keys=False), encoding="utf-8"
        )
    for fn in (
        "seen.json",
        "stats.json",
        "topics.json",
        "steering.json",
        "source_state.json",
        "queue.json",
        "threads.json",
    ):
        shutil.copy(REPO_ROOT / fn, td / fn)
    return td


class TestSitemapAndIndex(unittest.TestCase):
    def test_parse_urlset_and_sitemapindex_and_malformed(self) -> None:
        raw = (FIXTURES / "sitemap_sample.xml").read_bytes()
        entries, children = parse_sitemap_xml(raw)
        self.assertEqual(children, [])
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].url, "https://example.com/articles/gilt-qt-primer")
        self.assertEqual(entries[0].lastmod, "2026-08-15")
        self.assertEqual(entries[1].lastmod, "2026-09-01")

        idx_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
          <sitemap><loc>https://example.com/post-sitemap.xml</loc></sitemap>
        </sitemapindex>"""
        entries2, children2 = parse_sitemap_xml(idx_xml)
        self.assertEqual(entries2, [])
        self.assertEqual(children2, ["https://example.com/post-sitemap.xml"])

        with self.assertRaises(SitemapError):
            parse_sitemap_xml(b"<not-valid-xml")

    def test_extract_html_metadata_and_no_title_and_discard_body(self) -> None:
        html_ok = (FIXTURES / "html_page_meta.html").read_text(encoding="utf-8")
        meta = extract_html_metadata(html_ok, max_excerpt_chars=80)
        self.assertIsNotNone(meta.title)
        self.assertLessEqual(len(meta.description), 81)

        html_missing = (FIXTURES / "html_no_title.html").read_text(encoding="utf-8")
        meta_missing = extract_html_metadata(html_missing)
        self.assertIsNone(meta_missing.title)
        self.assertNotIn("Body text that must never be stored", meta_missing.description)

    def test_robots_disallow_blocks_sitemap_fetch(self) -> None:
        disallow_bytes = (FIXTURES / "robots_disallow.txt").read_bytes()
        sess = MagicMock()
        sess.get.side_effect = lambda url, **kw: _make_resp(200, disallow_bytes, "text/plain")
        http = PoliteHttpClient("AaditJain11", session=sess, sleep_fn=lambda _: None)

        entries, warnings = fetch_sitemap_entries(http, "https://example.com/sitemap.xml")
        self.assertEqual(entries, [])
        self.assertTrue(any("sitemap_robots_disallowed" in w for w in warnings))

    def test_d4_repo_sources_all_have_archive_disabled_and_run_index_skips_them(self) -> None:
        profile = load_profile(REPO_ROOT / "profile.yaml")
        sources = load_sources(REPO_ROOT / "sources.yaml", allowed_topics=profile.topics)
        self.assertTrue(all(not s.archive.enabled for s in sources))

        with tempfile.TemporaryDirectory() as td:
            repo = _setup_repo(Path(td))
            sess = MagicMock()
            http = PoliteHttpClient("AaditJain11", session=sess, sleep_fn=lambda _: None)
            summary, code = run_index(root=repo, http_client=http)
            self.assertEqual(code, 0)
            self.assertEqual(summary["sources_indexed"], [])
            sess.get.assert_not_called()

    def test_incremental_build_r12_archive_page_skip_and_no_body_stored(self) -> None:
        allow_bytes = (FIXTURES / "robots_allow.txt").read_bytes()
        sitemap_bytes = (FIXTURES / "sitemap_sample.xml").read_bytes()
        html_ok = (FIXTURES / "html_page_meta.html").read_bytes()
        html_no_title = (FIXTURES / "html_no_title.html").read_bytes()

        sources_cfg = [
            {
                "id": "demo-site",
                "name": "Demo Site",
                "homepage": "https://example.com",
                "feed_url": "https://example.com/feed",
                "region": "india",
                "tier": "core",
                "default_kind": "explainer",
                "kind_mode": "fixed",
                "access": "free",
                "topic_hints": ["central-banking-rates"],
                "archive": {
                    "enabled": True,
                    "type": "sitemap",
                    "url": "https://example.com/sitemap.xml",
                },
                "enabled": True,
            },
            {
                "id": "legacy-page",
                "name": "Legacy Page",
                "homepage": "https://legacy.example.com",
                "feed_url": "https://legacy.example.com/feed",
                "region": "global",
                "tier": "trusted",
                "default_kind": "analysis",
                "kind_mode": "fixed",
                "access": "free",
                "topic_hints": [],
                "archive": {
                    "enabled": True,
                    "type": "archive_page",
                    "url": "https://legacy.example.com/archive",
                },
                "enabled": True,
            },
        ]

        fetched_urls: list[str] = []

        def _fake_get(url: str, **kw: object) -> MagicMock:
            fetched_urls.append(url)
            if url.endswith("/robots.txt"):
                return _make_resp(200, allow_bytes, "text/plain")
            if url.endswith("/sitemap.xml"):
                return _make_resp(200, sitemap_bytes, "application/xml")
            if "gilt-qt-primer" in url:
                return _make_resp(200, html_ok, "text/html")
            return _make_resp(200, html_no_title, "text/html")

        with tempfile.TemporaryDirectory() as td:
            repo = _setup_repo(Path(td), sources_override=sources_cfg)
            sess = MagicMock()
            sess.get.side_effect = _fake_get
            http = PoliteHttpClient("AaditJain11", session=sess, sleep_fn=lambda _: None)

            summary1, code1 = run_index(
                root=repo, http_client=http, now=datetime(2026, 12, 6, 2, 0, tzinfo=UTC)
            )
            self.assertEqual(code1, 0)
            self.assertTrue(
                any("archive_page_unsupported:legacy-page" in w for w in summary1["warnings"])
            )
            self.assertTrue(any("page_no_title:demo-site" in w for w in summary1["warnings"]))

            rows = load_source_index_rows(repo / "index" / "demo-site.jsonl")
            self.assertEqual(len(rows), 1)
            self.assertEqual(
                set(rows[0].keys()),
                {"url", "title", "published", "description", "source_id", "item_id"},
            )
            self.assertEqual(rows[0]["source_id"], "demo-site")

            # Incremental second run must NOT re-fetch already-indexed gilt-qt-primer page
            fetched_urls.clear()
            summary2, code2 = run_index(
                root=repo, http_client=http, now=datetime(2026, 12, 13, 2, 0, tzinfo=UTC)
            )
            self.assertEqual(code2, 0)
            self.assertFalse(any("gilt-qt-primer" in u for u in fetched_urls))

            # load_archive_index loads enabled archive rows as Items
            prof = load_profile(repo / "profile.yaml")
            srcs = load_sources(repo / "sources.yaml", allowed_topics=prof.topics)
            loaded = load_archive_index(repo, srcs)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].lane, "archive")

    def test_auto_disabled_source_recovers_on_weekly_index_run(self) -> None:
        rss_bytes = (FIXTURES / "rss2_sample.xml").read_bytes()
        sources_cfg = [
            {
                "id": "flaky-feed",
                "name": "Flaky Feed",
                "homepage": "https://flaky.example.com",
                "feed_url": "https://flaky.example.com/feed",
                "region": "india",
                "tier": "trusted",
                "default_kind": "analysis",
                "kind_mode": "fixed",
                "access": "free",
                "topic_hints": [],
                "archive": {"enabled": False, "type": "none", "url": None},
                "enabled": True,
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            repo = _setup_repo(Path(td), sources_override=sources_cfg)
            write_json_atomic(
                repo / "source_state.json",
                {
                    "flaky-feed": {
                        "etag": None,
                        "last_modified": None,
                        "consecutive_failures": 5,
                        "auto_disabled": True,
                        "last_success": None,
                        "last_error": "HTTP 503",
                        "health_issue_number": 42,
                    }
                },
            )
            sess = MagicMock()
            sess.get.side_effect = lambda url, **kw: _make_resp(
                200, rss_bytes, "application/rss+xml"
            )
            http = PoliteHttpClient("AaditJain11", session=sess, sleep_fn=lambda _: None)
            gh = MagicMock()

            summary, code = run_index(
                root=repo,
                http_client=http,
                gh_client=gh,
                now=datetime(2026, 12, 6, 2, 0, tzinfo=UTC),
            )
            self.assertEqual(code, 0)
            self.assertEqual(summary["auto_disabled_retried"][0]["status"], "recovered")
            st = read_json(repo / "source_state.json")["flaky-feed"]
            self.assertFalse(st["auto_disabled"])
            self.assertEqual(st["consecutive_failures"], 0)
            self.assertIsNone(st["health_issue_number"])
            gh.comment_issue.assert_called_once_with(42, "Recovered")
            gh.close_issue.assert_called_once_with(42)

    def test_index_workflow_matches_b13_1_spec(self) -> None:
        wf = yaml.safe_load((REPO_ROOT / ".github/workflows/index.yml").read_text(encoding="utf-8"))
        self.assertEqual(wf["name"], "Scrip Index")
        triggers = wf.get("on") or wf.get(True)
        self.assertEqual(triggers["schedule"], [{"cron": "0 2 * * 0"}])
        self.assertIn("workflow_dispatch", triggers)
        self.assertEqual(wf["concurrency"]["group"], "scrip-state")
        self.assertIs(wf["concurrency"]["cancel-in-progress"], False)
        self.assertEqual(wf["permissions"]["contents"], "write")
        self.assertEqual(wf["permissions"]["issues"], "write")
        raw_text = (REPO_ROOT / ".github/workflows/index.yml").read_text(encoding="utf-8")
        self.assertNotIn("GEMINI_API_KEY", raw_text)
        self.assertIn("python -m scrip.index", raw_text)


if __name__ == "__main__":
    unittest.main()
