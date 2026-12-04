"""Tests enforcing excerpt length cap and no full-article storage (B8.2, LEG-1)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from scrip.config import ArchiveConfig, SourceConfig
from scrip.sources.feeds import parse_feed_bytes

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class TestLimits(unittest.TestCase):
    def test_full_content_computes_reading_time_and_is_discarded(self) -> None:
        src = SourceConfig(
            id="full-src",
            name="Full Content Source",
            homepage="https://full.example.com",
            feed_url="https://full.example.com/feed",
            region="india",
            tier="core",
            default_kind="analysis",
            kind_mode="fixed",
            access="free",
            topic_hints=[],
            archive=ArchiveConfig(enabled=False, type="none", url=None),
            enabled=True,
        )
        raw = (FIXTURES / "feed_with_content.xml").read_bytes()
        res = parse_feed_bytes(raw, src, max_excerpt_chars=600)
        self.assertTrue(res.has_full_content)
        self.assertEqual(len(res.items), 1)
        it = res.items[0]
        # 450 words / 220 = 2.04 -> ceil = 3 minutes
        self.assertEqual(it.reading_minutes, 3)
        # Excerpt never exceeds max_excerpt_chars + ellipsis
        self.assertLessEqual(len(it.excerpt), 601)
        self.assertTrue(it.excerpt.endswith("…"))
        # Tail words of full article must not exist in serialized item
        serialized = json.dumps(it.to_dict())
        self.assertNotIn("financeword449", serialized)


if __name__ == "__main__":
    unittest.main()
