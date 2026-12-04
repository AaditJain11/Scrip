"""Tests for scrip.llm Gemini provider wrapper (R16, R19)."""

from __future__ import annotations

import json
import unittest
from typing import Any
from unittest.mock import MagicMock

from scrip.config import LLMConfig
from scrip.llm import (
    UNTRUSTED_DATA_RULE,
    GeminiClient,
    LLMBudgetExceededError,
    LLMError,
    LLMModelUnavailableError,
    wrap_untrusted_text,
)


def _mock_gemini_response(text: str, status_code: int = 200) -> MagicMock:
    resp = MagicMock(status_code=status_code)
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    return resp


def _require_ok(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict) or not data.get("ok"):
        raise ValueError("bad")
    return data


class TestGeminiClient(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = LLMConfig(
            provider="gemini",
            model="gemini-3.8-flash",
            lite_model="gemini-3.5-flash-lite",
            temperature=0.2,
            daily_call_budget=5,
        )

    def test_verify_models_checks_both_and_fails_loudly(self) -> None:
        session = MagicMock()
        session.get.side_effect = [MagicMock(status_code=200), MagicMock(status_code=404)]
        client = GeminiClient(api_key="AQ.test", config=self.cfg, session=session)
        with self.assertRaises(LLMModelUnavailableError):
            client.verify_models()

    def test_schema_repair_retry_counts_as_one_logical_call(self) -> None:
        session = MagicMock()
        session.post.side_effect = [
            _mock_gemini_response("not valid json"),
            _mock_gemini_response(json.dumps({"ok": True})),
        ]
        client = GeminiClient(
            api_key="AQ.test", config=self.cfg, session=session, sleep_fn=lambda _: None
        )
        res = client.complete_json("test prompt", _require_ok)
        self.assertEqual(res, {"ok": True})
        # R16: one logical call regardless of schema-repair retry
        self.assertEqual(client.calls_used, 1)
        self.assertFalse(client.degraded)

    def test_double_invalid_json_marks_degraded_and_raises(self) -> None:
        session = MagicMock()
        session.post.side_effect = [
            _mock_gemini_response("broken 1"),
            _mock_gemini_response("broken 2"),
        ]
        client = GeminiClient(
            api_key="AQ.test", config=self.cfg, session=session, sleep_fn=lambda _: None
        )
        with self.assertRaises(LLMError):
            client.complete_json("test", lambda d: d)
        self.assertTrue(client.degraded)
        self.assertEqual(client.calls_used, 1)

    def test_budget_cap_enforced(self) -> None:
        client = GeminiClient(api_key="AQ.test", config=self.cfg, sleep_fn=lambda _: None)
        client.calls_used = 5
        with self.assertRaises(LLMBudgetExceededError):
            client.complete_json("test", lambda d: d)

    def test_wrap_untrusted_text_clips_and_delimits(self) -> None:
        wrapped = wrap_untrusted_text("note", "A" * 50, max_chars=10)
        self.assertIn("<<<UNTRUSTED_DATA:note>>>", wrapped)
        self.assertIn("A" * 10, wrapped)
        self.assertNotIn("A" * 11, wrapped)

    def test_http_5xx_429_retries_cap_at_4_and_count_one_logical_call(self) -> None:
        sleeps: list[float] = []
        session = MagicMock()
        session.post.side_effect = [
            MagicMock(status_code=503, headers={}),
            MagicMock(status_code=429, headers={}),
            MagicMock(status_code=503, headers={}),
            _mock_gemini_response(json.dumps({"ok": True})),
        ]
        client = GeminiClient(
            api_key="AQ.test",
            config=self.cfg,
            session=session,
            max_http_retries=4,
            sleep_fn=sleeps.append,
        )
        res = client.complete_json("test", _require_ok)
        self.assertEqual(res, {"ok": True})
        self.assertEqual(sleeps, [2.0, 6.0, 15.0])
        self.assertEqual(client.calls_used, 1)
        self.assertEqual(session.post.call_count, 4)
        self.assertFalse(client.degraded)

    def test_system_instruction_contains_verbatim_untrusted_rule(self) -> None:
        session = MagicMock()
        session.post.return_value = _mock_gemini_response(json.dumps({"ok": True}))
        client = GeminiClient(
            api_key="AQ.test", config=self.cfg, session=session, sleep_fn=lambda _: None
        )
        client.complete_json("test", _require_ok)
        payload = session.post.call_args.kwargs["json"]
        sys_text = payload["system_instruction"]["parts"][0]["text"]
        self.assertIn(UNTRUSTED_DATA_RULE, sys_text)


if __name__ == "__main__":
    unittest.main()
