"""Tests for arXiv API client (R17 defusedxml, R18 categories and Scrip User-Agent)."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

from defusedxml.common import DefusedXmlException

from scrip.sources.arxiv import ArxivClient, extract_arxiv_id, parse_arxiv_feed

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class TestArxivClient(unittest.TestCase):
    def test_extract_arxiv_id_strips_version(self) -> None:
        self.assertEqual(extract_arxiv_id("http://arxiv.org/abs/2611.01234v2"), "2611.01234")
        self.assertEqual(extract_arxiv_id("arxiv:2002.05709v1"), "2002.05709")

    def test_defusedxml_rejects_dtd_entity_bomb(self) -> None:
        bomb = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            '<feed xmlns="http://www.w3.org/2005/Atom"><title>&lol;</title></feed>'
        )
        with self.assertRaises(DefusedXmlException):
            parse_arxiv_feed(bomb)

    def test_parse_arxiv_feed_and_recent_filter_and_scrip_ua(self) -> None:
        xml_text = (FIXTURES / "arxiv_sample.xml").read_text(encoding="utf-8")
        cands = parse_arxiv_feed(xml_text, lane="research")
        self.assertEqual(len(cands), 3)
        self.assertEqual(cands[0].paper_id, "arxiv:2611.01234")
        self.assertEqual(cands[0].doi, "10.1000/test.2611.01234")

        mock_resp = MagicMock(status_code=200, text=xml_text)
        mock_resp.raise_for_status = MagicMock()
        session = MagicMock()
        session.get.return_value = mock_resp

        client = ArxivClient(
            owner_github_username="AaditJain11",
            session=session,
            min_interval_sec=0.0,
            sleep_fn=lambda _: None,
        )
        now = datetime(2026, 11, 23, tzinfo=UTC)
        recent = client.search_recent(
            categories=["q-fin.ST"],
            keywords=None,
            days=7,
            now=now,
        )
        self.assertEqual([c.paper_id for c in recent], ["arxiv:2611.01234", "arxiv:2611.00999"])
        headers = session.get.call_args.kwargs["headers"]
        self.assertEqual(
            headers["User-Agent"],
            "Scrip/1.0 (personal reading tool; +https://github.com/AaditJain11)",
        )

    def test_search_query_supports_categories_filter(self) -> None:
        xml_text = (FIXTURES / "arxiv_sample.xml").read_text(encoding="utf-8")
        mock_resp = MagicMock(status_code=200, text=xml_text)
        mock_resp.raise_for_status = MagicMock()
        session = MagicMock()
        session.get.return_value = mock_resp

        client = ArxivClient(
            owner_github_username="AaditJain11",
            session=session,
            min_interval_sec=0.0,
            sleep_fn=lambda _: None,
        )
        client.search_query(
            "bond yield",
            max_results=5,
            lane="thread",
            triggered_by="t_1",
            categories=["q-fin.PR", "q-fin.RM"],
        )
        params = session.get.call_args.kwargs["params"]
        self.assertEqual(
            params["search_query"],
            "(cat:q-fin.PR OR cat:q-fin.RM) AND all:bond yield",
        )
        self.assertEqual(params["max_results"], 5)


if __name__ == "__main__":
    unittest.main()
