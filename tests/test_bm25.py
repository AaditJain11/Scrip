"""Tests for in-repo BM25 search (PRD B8.5)."""

from __future__ import annotations

import unittest

from scrip.bm25 import search_bm25, tokenize


class TestBM25(unittest.TestCase):
    def test_tokenize_drops_stop_words_and_single_chars(self) -> None:
        toks = tokenize("How a 5% RBI rate cut impacts the bond yield")
        self.assertEqual(toks, ["rbi", "rate", "cut", "impacts", "bond", "yield"])

    def test_fixed_corpus_exact_order_and_normalized_scores(self) -> None:
        corpus = [
            {
                "item_id": "doc_a",
                "title": "Bond yield curve and RBI repo rate",
                "description": "How bond yield responds to repo rate changes.",
                "published": "2026-12-01",
            },
            {
                "item_id": "doc_b",
                "title": "Indian equity IPO pipeline",
                "description": "Mentions bond yield once in passing.",
                "published": "2026-12-03",
            },
            {
                "item_id": "doc_c",
                "title": "Crude oil and OPEC supply",
                "description": "Petroleum shipping logistics overview.",
                "published": "2026-12-03",
            },
        ]
        hits = search_bm25("bond yield repo rate", corpus)
        self.assertEqual([h.item_id for h in hits], ["doc_a", "doc_b"])
        self.assertAlmostEqual(hits[0].score, 1.0, places=6)
        self.assertGreater(hits[1].score, 0.0)
        self.assertLess(hits[1].score, 1.0)


if __name__ == "__main__":
    unittest.main()
