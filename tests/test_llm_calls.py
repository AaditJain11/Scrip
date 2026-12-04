"""Tests for classify and rank LLM calls, caching, guardrails, and degradation."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from scrip.config import load_profile, load_sources
from scrip.llm import UNTRUSTED_DATA_RULE, GeminiClient
from scrip.models import Item
from scrip.ranker import classify_shortlist, rank_shortlist

REPO_PROFILE = Path(__file__).resolve().parent.parent / "profile.yaml"
REPO_SOURCES = Path(__file__).resolve().parent.parent / "sources.yaml"


def _mock_resp(payload: dict) -> MagicMock:
    r = MagicMock(status_code=200)
    r.raise_for_status = MagicMock()
    r.json.return_value = {"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]}
    return r


class TestLLMCalls(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = load_profile(REPO_PROFILE)
        self.sources = load_sources(REPO_SOURCES, allowed_topics=self.profile.topics)

    def _mk(self, iid: str, source_id: str = "daily-brief") -> Item:
        return Item(
            item_id=iid,
            url=f"https://example.com/{iid}",
            title=f"Title {iid}",
            source_id=source_id,
            published="2026-12-03",
            excerpt="Finance analysis excerpt.",
            kind="analysis",
            region="india",
            tier="core",
            access="free",
            topics=["macro-economy"],
            lane="fresh",
        )

    def test_classify_uses_cache_only_sends_uncached_and_verifies_r19(self) -> None:
        session = MagicMock()
        session.post.return_value = _mock_resp(
            {
                "items": [
                    {"id": "new1", "kind": "explainer", "topics": ["fixed-income-credit", "bogus"]}
                ]
            }
        )
        llm = GeminiClient(api_key="AQ.test", config=self.profile.llm, session=session)
        it_cached = self._mk("cached1", source_id="daily-brief")
        it_new = self._mk("new1", source_id="daily-brief")
        cache = {
            "cached1": {"kind": "story", "topics": ["business-stories"], "date": "2026-12-01"},
            "ancient": {"kind": "story", "topics": ["business-stories"], "date": "2026-01-01"},
        }
        updated_cache, warnings = classify_shortlist(
            [it_cached, it_new],
            self.profile,
            self.sources,
            llm=llm,
            topics_cache=cache,
            today_str="2026-12-04",
        )
        self.assertEqual(warnings, [])
        self.assertNotIn("ancient", updated_cache)
        self.assertEqual(it_cached.kind, "story")
        self.assertEqual(it_new.kind, "explainer")
        self.assertEqual(it_new.topics, ["fixed-income-credit"])
        # Verify cached1 was NOT sent to LLM and R19 verbatim rule is in system_instruction
        sent_payload = session.post.call_args.kwargs["json"]
        prompt_text = sent_payload["contents"][0]["parts"][0]["text"]
        self.assertNotIn("cached1", prompt_text)
        self.assertIn("new1", prompt_text)
        sys_text = sent_payload["system_instruction"]["parts"][0]["text"]
        self.assertIn(UNTRUSTED_DATA_RULE, sys_text)

    def test_rank_drops_fabricated_ids_fills_missing_and_verifies_r19(self) -> None:
        session = MagicMock()
        session.post.return_value = _mock_resp(
            {
                "ranked": [
                    {"id": "real1", "score": 0.91, "reason": "Strong insight."},
                    {"id": "hallucinated_999", "score": 0.99, "reason": "Fabricated!"},
                ]
            }
        )
        llm = GeminiClient(api_key="AQ.test", config=self.profile.llm, session=session)
        items = [self._mk("real1"), self._mk("real2")]
        scores, degraded, warnings = rank_shortlist(
            items,
            {"real1": 0.8, "real2": 0.6},
            self.profile,
            llm=llm,
            topic_need={"macro-economy": 1.0},
            open_threads=[],
            recent_note_titles=[],
        )
        self.assertFalse(degraded)
        self.assertNotIn("hallucinated_999", scores)
        self.assertAlmostEqual(scores["real1"][0], 0.91)
        self.assertAlmostEqual(scores["real2"][0], 0.5)
        self.assertTrue(any("rank_dropped_unknown_ids" in w for w in warnings))
        sys_text = session.post.call_args.kwargs["json"]["system_instruction"]["parts"][0]["text"]
        self.assertIn(UNTRUSTED_DATA_RULE, sys_text)

    def test_budget_exhaustion_falls_back_to_heuristic_and_marks_degraded(self) -> None:
        llm = GeminiClient(api_key="AQ.test", config=self.profile.llm)
        llm.calls_used = self.profile.llm.daily_call_budget
        items = [self._mk("real1")]
        scores, degraded, warnings = rank_shortlist(
            items,
            {"real1": 0.6},
            self.profile,
            llm=llm,
            topic_need={"macro-economy": 1.0},
            open_threads=[],
            recent_note_titles=[],
        )
        self.assertTrue(degraded)
        self.assertAlmostEqual(scores["real1"][0], 0.5)
        self.assertTrue(any("rank_fallback" in w for w in warnings))


    def test_r22_rank_falls_back_to_lite_model_and_counts_logical_calls(self) -> None:
        session = MagicMock()
        # 4 HTTP 503 failures on main model, then 200 on lite_model retry
        session.post.side_effect = [
            MagicMock(status_code=503, headers={}),
            MagicMock(status_code=503, headers={}),
            MagicMock(status_code=503, headers={}),
            MagicMock(status_code=503, headers={}),
            _mock_resp({"ranked": [{"id": "real1", "score": 0.84, "reason": "Lite ranked."}]}),
        ]
        llm = GeminiClient(
            api_key="AQ.test",
            config=self.profile.llm,
            session=session,
            max_http_retries=4,
            sleep_fn=lambda _: None,
        )
        scores, degraded, warnings = rank_shortlist(
            [self._mk("real1")],
            {"real1": 0.6},
            self.profile,
            llm=llm,
            topic_need={"macro-economy": 1.0},
            open_threads=[],
            recent_note_titles=[],
        )
        self.assertFalse(degraded)
        self.assertEqual(llm.calls_used, 2)
        self.assertAlmostEqual(scores["real1"][0], 0.84)
        self.assertIn("rank_fallback: lite_model", warnings)
        # Verify 5th POST targeted lite_model
        fifth_url = session.post.call_args_list[4].args[0]
        self.assertIn(self.profile.llm.lite_model, fifth_url)

    def test_r22_rank_falls_back_to_heuristic_after_lite_fails(self) -> None:
        session = MagicMock()
        session.post.side_effect = [MagicMock(status_code=503, headers={}) for _ in range(8)]
        llm = GeminiClient(
            api_key="AQ.test",
            config=self.profile.llm,
            session=session,
            max_http_retries=4,
            sleep_fn=lambda _: None,
        )
        scores, degraded, warnings = rank_shortlist(
            [self._mk("real1")],
            {"real1": 0.6},
            self.profile,
            llm=llm,
            topic_need={"macro-economy": 1.0},
            open_threads=[],
            recent_note_titles=[],
        )
        self.assertTrue(degraded)
        self.assertEqual(llm.calls_used, 2)
        self.assertAlmostEqual(scores["real1"][0], 0.5)
        self.assertIn("rank_fallback: heuristic", warnings)


if __name__ == "__main__":
    unittest.main()
