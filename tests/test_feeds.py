"""Tests for RSS/Atom feeds, HTTP rules, robots.txt, and feed discovery (B7, B8.2, B12)."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock

from scrip.config import ArchiveConfig, SourceConfig
from scrip.sources.feeds import (
    discover_feed_url_from_html,
    fetch_source_feed,
    parse_feed_bytes,
    strip_html,
    truncate_excerpt,
)
from scrip.sources.http import (
    MAX_FEED_BYTES,
    FetchError,
    PoliteHttpClient,
    RobotsDisallowedError,
    SizeLimitExceededError,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _sample_source(sid: str = "test-src") -> SourceConfig:
    return SourceConfig(
        id=sid,
        name="Test Source",
        homepage="https://example.com",
        feed_url="https://example.com/feed",
        region="india",
        tier="core",
        default_kind="analysis",
        kind_mode="auto",
        access="free",
        topic_hints=["macro-economy"],
        archive=ArchiveConfig(enabled=False, type="none", url=None),
        enabled=True,
    )


def _mock_response(
    status: int,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
    url: str = "https://example.com/feed",
) -> MagicMock:
    resp = MagicMock(status_code=status, headers=headers or {}, url=url, content=body)
    resp.iter_content.return_value = [body] if body else []
    return resp


class TestFeeds(unittest.TestCase):
    def test_rss2_parses_and_drops_audio_video(self) -> None:
        raw = (FIXTURES / "rss2_sample.xml").read_bytes()
        res = parse_feed_bytes(raw, _sample_source())
        self.assertEqual(res.entries_parsed, 3)
        self.assertEqual(len(res.items), 1)
        it = res.items[0]
        self.assertEqual(it.title, "How RBI Repo Rate Affects Bond Yields")
        self.assertEqual(it.url, "https://www.example.com/posts/rbi-repo?a=1&b=2")
        self.assertEqual(it.published, "2026-12-03")
        self.assertIn("monetary transmission", it.excerpt)
        self.assertNotIn("<b>", it.excerpt)
        self.assertFalse(it.thin_excerpt)

    def test_atom_sample_parses_and_flags_thin_excerpt(self) -> None:
        raw = (FIXTURES / "atom_sample.xml").read_bytes()
        res = parse_feed_bytes(raw, _sample_source("atom-src"))
        self.assertEqual(len(res.items), 1)
        self.assertTrue(res.items[0].thin_excerpt)
        self.assertEqual(res.items[0].published, "2026-12-03")

    def test_malformed_feed_raises_fetch_error(self) -> None:
        raw = (FIXTURES / "malformed_feed.xml").read_bytes()
        with self.assertRaises(FetchError):
            parse_feed_bytes(raw, _sample_source())

    def test_feed_no_dates_yields_none_published(self) -> None:
        raw = (FIXTURES / "feed_no_dates.xml").read_bytes()
        res = parse_feed_bytes(raw, _sample_source())
        self.assertEqual(len(res.items), 1)
        self.assertIsNone(res.items[0].published)

    def test_non_english_feed_dropped_with_warning(self) -> None:
        raw = (FIXTURES / "feed_non_english.xml").read_bytes()
        res = parse_feed_bytes(raw, _sample_source())
        self.assertEqual(res.items, [])
        self.assertEqual(res.declared_language, "hi-in")
        self.assertTrue(res.warnings)

    def test_excerpt_word_boundary_truncation_and_html_strip(self) -> None:
        cleaned = strip_html("<p>Hello &amp; <b>world</b><script>x=1</script></p>")
        self.assertEqual(cleaned, "Hello & world")
        self.assertEqual(strip_html("F&O and S&P 500"), "F&O and S&P 500")
        out, thin = truncate_excerpt("alpha beta gamma delta", 12)
        self.assertEqual(out, "alpha beta…")
        self.assertTrue(thin)

    def test_http_304_not_modified(self) -> None:
        session = MagicMock()
        session.get.return_value = _mock_response(304, headers={"ETag": '"v1"'})
        http = PoliteHttpClient(
            "AaditJain11", session=session, sleep_fn=lambda _: None, min_host_interval=0.0
        )
        outcome = fetch_source_feed(http, _sample_source(), etag='"v1"')
        self.assertTrue(outcome.not_modified)
        self.assertEqual(outcome.status_code, 304)
        self.assertIsNone(outcome.error)

    def test_http_429_retry_once_then_fail(self) -> None:
        sleeps: list[float] = []
        session = MagicMock()
        raw = (FIXTURES / "rss2_sample.xml").read_bytes()
        session.get.side_effect = [
            _mock_response(429, headers={"Retry-After": "4"}),
            _mock_response(200, body=raw),
        ]
        http = PoliteHttpClient(
            "AaditJain11", session=session, sleep_fn=sleeps.append, min_host_interval=0.0
        )
        outcome = fetch_source_feed(http, _sample_source())
        self.assertIsNone(outcome.error)
        self.assertEqual(sleeps, [4.0])

        session2 = MagicMock()
        session2.get.side_effect = [
            _mock_response(429, headers={"Retry-After": "1"}),
            _mock_response(429, headers={"Retry-After": "1"}),
        ]
        http2 = PoliteHttpClient(
            "AaditJain11", session=session2, sleep_fn=lambda _: None, min_host_interval=0.0
        )
        outcome2 = fetch_source_feed(http2, _sample_source())
        self.assertIsNotNone(outcome2.error)
        self.assertIn("429", outcome2.error or "")

    def test_size_limit_exceeded_fails(self) -> None:
        session = MagicMock()
        big_resp = MagicMock(status_code=200, headers={}, url="https://example.com/feed")
        big_resp.iter_content.return_value = [b"x" * (MAX_FEED_BYTES + 1)]
        session.get.return_value = big_resp
        http = PoliteHttpClient(
            "AaditJain11", session=session, sleep_fn=lambda _: None, min_host_interval=0.0
        )
        with self.assertRaises(SizeLimitExceededError):
            http.get("https://example.com/feed", max_bytes=MAX_FEED_BYTES, check_robots=False)

    def test_robots_allow_disallow_and_sitemap(self) -> None:
        session = MagicMock()
        session.get.return_value = _mock_response(
            200, body=(FIXTURES / "robots_allow.txt").read_bytes()
        )
        http = PoliteHttpClient(
            "AaditJain11", session=session, sleep_fn=lambda _: None, min_host_interval=0.0
        )
        self.assertTrue(http.is_allowed_by_robots("https://example.com/page"))
        self.assertEqual(
            http.discover_sitemap("https://example.com"),
            "https://example.com/sitemap.xml",
        )

        session2 = MagicMock()
        session2.get.return_value = _mock_response(
            200, body=(FIXTURES / "robots_disallow.txt").read_bytes()
        )
        http2 = PoliteHttpClient(
            "AaditJain11", session=session2, sleep_fn=lambda _: None, min_host_interval=0.0
        )
        with self.assertRaises(RobotsDisallowedError):
            http2.get("https://blocked.example.com/page", max_bytes=1024, check_robots=True)

    def test_discover_feed_url_prefers_matching_title(self) -> None:
        html_text = (FIXTURES / "html_page_meta.html").read_text(encoding="utf-8")
        found = discover_feed_url_from_html(
            html_text, "https://aswathdamodaran.blogspot.com", "Musings on Markets"
        )
        self.assertEqual(found, "https://aswathdamodaran.blogspot.com/feeds/posts/default")


if __name__ == "__main__":
    unittest.main()
