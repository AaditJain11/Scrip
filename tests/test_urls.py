"""Tests for URL canonicalization and item IDs (PRD B8.1)."""

from __future__ import annotations

import hashlib
import unittest

from scrip.urls import canonicalize_url, upgrade_to_https


class TestUrls(unittest.TestCase):
    def test_canonicalize_strips_tracking_sorts_params_upgrades_https(self) -> None:
        url1, id1 = canonicalize_url(
            "http://WWW.Example.COM:80/a//b/c/?utm_source=x&fbclid=1&z=2&a=1#frag"
        )
        url2, id2 = canonicalize_url("https://example.com/a/b/c?a=1&z=2")
        self.assertEqual(url1, "https://www.example.com/a/b/c?a=1&z=2")
        self.assertEqual(url2, "https://example.com/a/b/c?a=1&z=2")
        self.assertEqual(id1, id2)
        expected_id = hashlib.sha1(b"example.com/a/b/c?a=1&z=2").hexdigest()[:12]
        self.assertEqual(id1, expected_id)

    def test_root_trailing_slash_preserved(self) -> None:
        url, _ = canonicalize_url("https://example.com/")
        self.assertEqual(url, "https://example.com/")

    def test_all_tracking_params_removed(self) -> None:
        url, _ = canonicalize_url(
            "https://example.com/p?utm_medium=email&gclid=1&mc_cid=2&mc_eid=3"
            "&igshid=4&ref_src=5&_hsenc=6&_hsmi=7&mkt_tok=8&keep=yes"
        )
        self.assertEqual(url, "https://example.com/p?keep=yes")

    def test_arxiv_url_and_id_form(self) -> None:
        url1, id1 = canonicalize_url("http://arxiv.org/pdf/2611.01234v2.pdf")
        url2, id2 = canonicalize_url("arxiv:2611.01234v1")
        self.assertEqual(url1, "https://arxiv.org/abs/2611.01234")
        self.assertEqual(id1, "arxiv:2611.01234")
        self.assertEqual((url1, id1), (url2, id2))

    def test_non_http_scheme_rejected(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize_url("ftp://example.com/file")
        with self.assertRaises(ValueError):
            upgrade_to_https("javascript:alert(1)")


if __name__ == "__main__":
    unittest.main()
