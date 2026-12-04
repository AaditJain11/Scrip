"""Tests for thread extraction (with curiosity), resolution, staleness, commands (B14)."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from scrip.config import load_profile
from scrip.llm import UNTRUSTED_DATA_RULE, GeminiClient
from scrip.store import read_json, write_json_atomic
from scrip.threads import (
    check_thread_resolutions,
    handle_thread_slash_command,
    mark_stale_threads,
    reconcile_threads_for_note,
    retry_pending_extractions,
    select_threads_for_lane,
)

REPO_PROFILE = Path(__file__).resolve().parent.parent / "profile.yaml"


def _mock_llm_resp(payload: Any) -> MagicMock:
    resp = MagicMock(status_code=200)
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]
    }
    return resp


class TestThreads(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = load_profile(REPO_PROFILE)

    def test_extraction_supports_curiosity_skips_none_and_caps_at_5(self) -> None:
        session = MagicMock()
        session.post.side_effect = [
            _mock_llm_resp({"text": "", "concept": "", "type": "none", "queries": []}),
            _mock_llm_resp(
                {
                    "text": "Want to learn how gilt auctions work",
                    "concept": "gilt auctions",
                    "type": "curiosity",
                    "queries": [
                        "gilt auctions",
                        "gilt auctions explained",
                        "government bond auction",
                    ],
                }
            ),
            *[
                _mock_llm_resp(
                    {
                        "text": f"Thread {i}",
                        "concept": f"concept {i}",
                        "type": "prerequisite",
                        "queries": [f"q{i} a", f"q{i} primer", f"q{i} mechanism"],
                    }
                )
                for i in range(3)
            ],
        ]
        llm = GeminiClient(api_key="AQ.test", config=self.profile.llm, session=session)
        bullets = "\n".join(
            [
                "- Loved this article!",
                "- I want to know more about gilt auctions",
                "- Gap 1",
                "- Gap 2",
                "- Gap 3",
                "- Gap 4 (capped)",
                "- Gap 5 (capped)",
            ]
        )
        threads: list[dict[str, Any]] = []
        out = reconcile_threads_for_note(
            threads,
            source_note="notes/2026-12-04-gilt.md",
            gaps_text=bullets,
            note_context="Gilt market",
            created_date="2026-12-04",
            llm_client=llm,
        )
        self.assertEqual(out.truncated_count, 2)
        self.assertEqual(out.created_ids, ["t_1", "t_2", "t_3", "t_4"])
        self.assertEqual(threads[0]["type"], "curiosity")
        self.assertEqual(len(threads[0]["queries"]), 3)
        self.assertEqual(llm.calls_used, 5)
        sys_text = session.post.call_args.kwargs["json"]["system_instruction"]["parts"][0]["text"]
        self.assertIn(UNTRUSTED_DATA_RULE, sys_text)

    def test_resolution_drops_hallucinated_id_and_handles_high_medium_low(self) -> None:
        threads = [
            {"id": "t_1", "concept": "repo rate", "text": "How repo works", "status": "open"},
            {"id": "t_2", "concept": "gilt QT", "text": "QT impact", "status": "open"},
            {"id": "t_3", "concept": "inflation", "text": "CPI basket", "status": "open"},
            {"id": "t_4", "concept": "done", "text": "Old", "status": "addressed"},
        ]
        session = MagicMock()
        session.post.return_value = _mock_llm_resp(
            [
                {"thread_id": "t_999", "confidence": "high"},
                {"thread_id": "t_4", "confidence": "high"},
                {"thread_id": "t_1", "confidence": "high"},
                {"thread_id": "t_2", "confidence": "medium"},
                {"thread_id": "t_3", "confidence": "low"},
            ]
        )
        llm = GeminiClient(api_key="AQ.test", config=self.profile.llm, session=session)
        res = check_thread_resolutions(
            threads,
            understood_text="Repo rate sets the overnight floor for bank borrowing.",
            note_path="notes/2026-12-05-rbi.md",
            understood_empty=False,
            llm_client=llm,
        )
        self.assertEqual(res.addressed_ids, ["t_1"])
        self.assertEqual(res.medium_ids, ["t_2"])
        self.assertEqual(res.dropped_hallucinated_ids, ["t_999", "t_4"])
        self.assertEqual(threads[0]["status"], "addressed")
        self.assertEqual(threads[0]["resolution_confidence"], "high")
        self.assertEqual(threads[1]["status"], "open")
        self.assertEqual(threads[2]["status"], "open")

    def test_resolution_skipped_when_understood_empty_or_only_own_threads(self) -> None:
        threads = [
            {
                "id": "t_1",
                "concept": "x",
                "text": "y",
                "status": "open",
                "source_note": "notes/a.md",
            }
        ]
        session = MagicMock()
        llm = GeminiClient(api_key="AQ.test", config=self.profile.llm, session=session)
        check_thread_resolutions(
            threads,
            understood_text="x",
            note_path="notes/a.md",
            understood_empty=False,
            llm_client=llm,
        )
        check_thread_resolutions(
            threads,
            understood_text="",
            note_path="notes/b.md",
            understood_empty=True,
            llm_client=llm,
        )
        session.post.assert_not_called()

    def test_staleness_commands_r14_and_rotation_boost(self) -> None:
        threads = [
            {
                "id": "t_1",
                "concept": "old thread",
                "status": "open",
                "created": "2026-11-01",
                "times_searched": 2,
                "picks_triggered": [],
                "boosted": False,
            },
            {
                "id": "t_2",
                "concept": "fresh thread",
                "status": "open",
                "created": "2026-12-01",
                "times_searched": 0,
                "picks_triggered": [],
                "boosted": False,
            },
        ]
        stale = mark_stale_threads(threads, date(2026, 12, 4), stale_days=21)
        self.assertEqual([t["id"] for t in stale], ["t_1"])
        self.assertEqual(threads[0]["status"], "stale")
        self.assertEqual(threads[0]["stale_since"], "2026-12-04")

        # Boost brings t_1 back to open and puts it first in lane selection
        ok_b, _ = handle_thread_slash_command("boost", "t_1", threads, issue_number=7)
        self.assertTrue(ok_b)
        self.assertEqual(threads[0]["status"], "open")
        self.assertTrue(threads[0]["boosted"])
        picked = select_threads_for_lane(threads, max_threads=2)
        self.assertEqual([t["id"] for t in picked], ["t_1", "t_2"])

        # R14: manual /resolve sets resolution_confidence='manual' and addressed_by='manual:<num>'
        ok_r, _ = handle_thread_slash_command("resolve", "t_2", threads, issue_number=12)
        self.assertTrue(ok_r)
        self.assertEqual(threads[1]["status"], "addressed")
        self.assertEqual(threads[1]["resolution_confidence"], "manual")
        self.assertEqual(threads[1]["addressed_by"], "manual:12")

        # Unknown thread id lists valid open/stale IDs
        ok_bad, msg_bad = handle_thread_slash_command("drop", "t_99", threads, issue_number=12)
        self.assertFalse(ok_bad)
        self.assertIn("t_1", msg_bad)

        ok_d, _ = handle_thread_slash_command("drop", "t_1", threads, issue_number=12)
        self.assertTrue(ok_d)
        self.assertEqual(threads[0]["status"], "dropped")

    def test_pending_extraction_retry_updates_note_and_threads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            notes_dir = root / "notes"
            notes_dir.mkdir()
            note_path = notes_dir / "2026-12-04-gilt-99c1b5.md"
            note_path.write_text(
                "---\n"
                "title: Gilt market\n"
                "item_id: 99c1b527d57a\n"
                "date_read: '2026-12-04'\n"
                "threads_created: []\n"
                "threads_addressed: []\n"
                "threads_pending_extraction: true\n"
                "understood_empty: false\n"
                "---\n\n"
                "## Understood\n\nYields respond to supply.\n\n"
                "## Gaps\n\n- How does Bank of England QT work?\n",
                encoding="utf-8",
            )
            threads_path = root / "threads.json"
            write_json_atomic(threads_path, [])

            session = MagicMock()
            session.post.return_value = _mock_llm_resp(
                {
                    "text": "How Bank of England QT affects gilt yields",
                    "concept": "quantitative tightening",
                    "type": "detail",
                    "queries": [
                        "quantitative tightening",
                        "quantitative tightening explained",
                        "boe qt gilt yields",
                    ],
                }
            )
            llm = GeminiClient(api_key="AQ.test", config=self.profile.llm, session=session)
            retried = retry_pending_extractions(
                notes_dir=notes_dir,
                threads_path=threads_path,
                llm_client=llm,
                today=date(2026, 12, 5),
            )
            self.assertEqual(retried, ["notes/2026-12-04-gilt-99c1b5.md"])
            updated = note_path.read_text(encoding="utf-8")
            self.assertIn("threads_pending_extraction: false", updated)
            self.assertIn("t_1", updated)
            saved = read_json(threads_path)
            self.assertEqual(saved[0]["id"], "t_1")


if __name__ == "__main__":
    unittest.main()
