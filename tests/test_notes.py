"""Tests for Milestone F4a reflection intake, B11.2 notes, B11.3 replies, R26/R27/R28."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import yaml

from scrip.config import load_profile
from scrip.llm import UNTRUSTED_DATA_RULE, GeminiClient
from scrip.notes import (
    VALID_COMMANDS_REPLY,
    build_note_slug,
    handle_issue_comment_event,
    list_recent_note_titles,
    parse_headings,
)
from scrip.store import read_json

REPO_PROFILE = Path(__file__).resolve().parent.parent / "profile.yaml"

SAMPLE_META = {
    "item_id": "99c1b527d57a",
    "title": "How elastic is the gilt market? Estimating price-sensitivity",
    "url": "https://bankunderground.co.uk/2026/12/03/gilt-market",
    "source_id": "bank-underground",
    "source_name": "Bank Underground",
    "kind": "research",
    "region": "global",
    "tier": "trusted",
    "access": "free",
    "topics": ["fixed-income-credit", "macro-economy"],
    "lane": "fresh",
    "role": "deep",
    "pick_date": "2026-12-04",
    "expires_on": "2026-12-06",
    "thread_ids": [],
    "why_picked": "New from Bank Underground (trusted source).",
    "excerpt": "How government bond yields respond to supply.",
}

EXACT_FM_KEY_ORDER = [
    "title",
    "url",
    "source",
    "item_id",
    "kind",
    "region",
    "topics",
    "date_read",
    "lane",
    "why_picked",
    "issue_number",
    "threads_created",
    "threads_addressed",
    "threads_pending_extraction",
    "understood_empty",
]


def _make_event(
    body: str,
    *,
    author: str = "AaditJain11",
    user_type: str = "User",
    action: str = "created",
    issue_state: str = "open",
    labels: list[str] | None = None,
    issue_number: int = 1,
    is_pr: bool = False,
) -> dict[str, Any]:
    meta_json = json.dumps(SAMPLE_META, separators=(",", ":"))
    issue: dict[str, Any] = {
        "number": issue_number,
        "state": issue_state,
        "body": f"Issue body\n<!-- scrip:meta {meta_json} -->",
        "labels": [{"name": name} for name in (labels or ["scrip", "pick", "deep"])],
    }
    if is_pr:
        issue["pull_request"] = {"url": "https://api.github.com/repos/x/y/pulls/1"}
    return {
        "action": action,
        "issue": issue,
        "comment": {
            "body": body,
            "user": {"login": author, "type": user_type},
        },
    }


def _mock_llm_resp(payload: Any) -> MagicMock:
    resp = MagicMock(status_code=200)
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]
    }
    return resp


def _read_front_matter(path: Path) -> tuple[dict[str, Any], str]:
    text = path.read_text(encoding="utf-8")
    _, fm_raw, body = text.split("---", 2)
    return yaml.safe_load(fm_raw), body


class TestNotes(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = load_profile(REPO_PROFILE)
        self.now = datetime(2026, 12, 4, 6, 0, tzinfo=UTC)

    def test_slug_rule_and_headings_variants(self) -> None:
        self.assertEqual(
            build_note_slug("How RBI Repo Rate Works!! (2026)", "arxiv:2612.00001"),
            "how-rbi-repo-rate-works-2026-arxiv2",
        )
        res = parse_headings("**Understood:** Gilt elasticity\n\nGaps:\n- Why 10y yields jump?")
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIn("Gilt elasticity", res.understood)
        self.assertIn("Why 10y yields jump?", res.gaps_text)

    def test_both_headings_saves_exact_front_matter_order_no_rating_and_r26_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gh = MagicMock()
            ev = _make_event("## Understood\n- Yield elasticity\n\n## Gaps\n- How QE affects gilts")
            out = handle_issue_comment_event(
                ev, self.profile, repo_root=root, gh_client=gh, now=self.now
            )
            self.assertEqual(out.action, "note_saved")
            self.assertTrue(out.threads_pending_extraction)
            assert out.note_path is not None

            fm, body = _read_front_matter(root / out.note_path)
            self.assertEqual(list(fm.keys()), EXACT_FM_KEY_ORDER)
            self.assertNotIn("rating", fm)
            self.assertEqual(fm["threads_created"], [])
            self.assertEqual(fm["threads_addressed"], [])
            self.assertTrue(fm["threads_pending_extraction"])
            self.assertFalse(fm["understood_empty"])
            self.assertIn("## Understood\n\n- Yield elasticity", body)
            self.assertIn("## Gaps\n\n- How QE affects gilts", body)

            # Exact B11.3 confirmation lines
            expected_conf = (
                f"Saved note: {out.note_path}\n"
                "Thread extraction is pending and will retry on the next daily run."
            )
            self.assertEqual(out.confirmation, expected_conf)
            gh.add_comment.assert_called_once_with(1, expected_conf)
            gh.close_issue.assert_called_once_with(1)

            seen = read_json(root / "seen.json")
            self.assertEqual(seen["99c1b527d57a"]["status"], "read")
            stats = read_json(root / "stats.json")
            self.assertEqual(stats["days"]["2026-12-04"]["notes"], 1)

    def test_unstructured_prose_uses_lite_splitter_with_r19_and_r16(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = MagicMock()
            session.post.side_effect = [
                _mock_llm_resp(
                    {
                        "understood": "Got how bond supply pushes yields.",
                        "gaps": ["How does duration risk amplify this?"],
                    }
                ),
                _mock_llm_resp(
                    {
                        "text": "How duration risk amplifies bond yield moves",
                        "concept": "duration risk",
                        "type": "detail",
                        "queries": ["duration risk", "bond duration explained", "duration yield"],
                    }
                ),
            ]
            llm = GeminiClient(api_key="AQ.test", config=self.profile.llm, session=session)
            ev = _make_event(
                "Got how bond supply pushes yields, but how does duration risk amplify this?"
            )
            out = handle_issue_comment_event(
                ev, self.profile, repo_root=root, llm_client=llm, now=self.now
            )
            self.assertEqual(llm.calls_used, 2)
            self.assertFalse(out.threads_pending_extraction)
            assert out.note_path is not None
            fm, body = _read_front_matter(root / out.note_path)
            self.assertEqual(fm["threads_created"], ["t_1"])
            self.assertFalse(fm["threads_pending_extraction"])
            self.assertIn("duration risk", body)
            sys_text = session.post.call_args.kwargs["json"]["system_instruction"]["parts"][0][
                "text"
            ]
            self.assertIn(UNTRUSTED_DATA_RULE, sys_text)

    def test_unstructured_prose_saves_as_understood_when_splitter_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = MagicMock()
            session.post.return_value = MagicMock(status_code=503, headers={})
            llm = GeminiClient(
                api_key="AQ.test",
                config=self.profile.llm,
                session=session,
                max_http_retries=1,
                sleep_fn=lambda _: None,
            )
            raw = "Clear overview of gilt market elasticity."
            out = handle_issue_comment_event(
                _make_event(raw), self.profile, repo_root=root, llm_client=llm, now=self.now
            )
            assert out.note_path is not None
            fm, body = _read_front_matter(root / out.note_path)
            self.assertFalse(fm["threads_pending_extraction"])
            self.assertIn(raw, body)
            self.assertIn("## Gaps\n\n(none)", body)

    def test_shortcuts_skip_no_gaps_trailing_no_gaps_and_r27_stubs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gh = MagicMock()
            out_skip = handle_issue_comment_event(
                _make_event("  SKIP "), self.profile, repo_root=root, gh_client=gh, now=self.now
            )
            self.assertEqual(out_skip.action, "skip")
            self.assertEqual(read_json(root / "seen.json")["99c1b527d57a"]["status"], "skipped")
            self.assertEqual(read_json(root / "stats.json")["days"]["2026-12-04"]["skipped"], 1)
            gh.close_issue.assert_called_once_with(1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gh = MagicMock()
            out_ng = handle_issue_comment_event(
                _make_event("No Gaps"), self.profile, repo_root=root, gh_client=gh, now=self.now
            )
            assert out_ng.note_path is not None
            fm, body = _read_front_matter(root / out_ng.note_path)
            self.assertTrue(fm["understood_empty"])
            self.assertFalse(fm["threads_pending_extraction"])
            self.assertIn("(no summary written)", body)
            self.assertEqual(out_ng.confirmation, f"Saved note: {out_ng.note_path}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_tr = handle_issue_comment_event(
                _make_event("Solid intuition on bond yields.\nno gaps"),
                self.profile,
                repo_root=root,
                now=self.now,
            )
            assert out_tr.note_path is not None
            fm, body = _read_front_matter(root / out_tr.note_path)
            self.assertFalse(fm["understood_empty"])
            self.assertFalse(fm["threads_pending_extraction"])
            self.assertIn("Solid intuition on bond yields.", body)
            self.assertIn("## Gaps\n\n(none)", body)

        # R27: later and deferred slash commands reply "That command is not available yet."
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gh = MagicMock()
            for cmd in (
                "later",
                "/promote abc123 deep",
                "/unqueue abc123",
                "/more equity-markets",
                "/mute equity-markets",
                "/source drop finshots",
            ):
                out_c = handle_issue_comment_event(
                    _make_event(cmd), self.profile, repo_root=root, gh_client=gh, now=self.now
                )
                self.assertEqual(out_c.action, "command_stub")
                self.assertEqual(out_c.confirmation, "That command is not available yet.")
            gh.close_issue.assert_not_called()

            # Unknown slash command gets valid-commands list
            out_unk = handle_issue_comment_event(
                _make_event("/bogus foo"), self.profile, repo_root=root, gh_client=gh, now=self.now
            )
            self.assertEqual(out_unk.action, "unknown_command")
            self.assertEqual(out_unk.confirmation, VALID_COMMANDS_REPLY)

    def test_edit_on_closed_issue_updates_same_file_without_double_counting_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out1 = handle_issue_comment_event(
                _make_event("## Understood\nV1 text\n\n## Gaps\n- Gap 1"),
                self.profile,
                repo_root=root,
                now=self.now,
            )
            later = datetime(2026, 12, 5, 6, 0, tzinfo=UTC)
            out2 = handle_issue_comment_event(
                _make_event(
                    "## Understood\nV2 updated\n\n## Gaps\n- Gap 2",
                    action="edited",
                    issue_state="closed",
                ),
                self.profile,
                repo_root=root,
                now=later,
            )
            self.assertEqual(out1.note_path, out2.note_path)
            self.assertEqual(out2.action, "note_updated")
            note_files = list((root / "notes").glob("*.md"))
            self.assertEqual(len(note_files), 1)
            text = note_files[0].read_text(encoding="utf-8")
            self.assertIn("V2 updated", text)
            self.assertNotIn("V1 text", text)
            stats = read_json(root / "stats.json")
            self.assertEqual(stats["days"]["2026-12-04"]["notes"], 1)
            self.assertNotIn("2026-12-05", stats["days"])

    def test_shell_metacharacters_and_non_owner_bot_pr_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = "## Understood\nSafe $(rm -rf /) && `whoami` $GEMINI_API_KEY\n\n## Gaps\n"
            out = handle_issue_comment_event(
                _make_event(payload), self.profile, repo_root=root, now=self.now
            )
            assert out.note_path is not None
            text = (root / out.note_path).read_text(encoding="utf-8")
            self.assertIn("$(rm -rf /)", text)
            self.assertIn("$GEMINI_API_KEY", text)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gh = MagicMock()
            for ev in (
                _make_event("## Understood\nHi", author="intruder"),
                _make_event("## Understood\nHi", author="AaditJain11", user_type="Bot"),
                _make_event("## Understood\nHi", is_pr=True),
            ):
                out = handle_issue_comment_event(
                    ev, self.profile, repo_root=root, gh_client=gh, now=self.now
                )
                self.assertEqual(out.action, "ignored")
            gh.add_comment.assert_not_called()
            self.assertFalse((root / "notes").exists())

    def test_list_recent_note_titles_orders_newest_first_limit_5(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = Path(tmp) / "notes"
            notes_dir.mkdir()
            for i in range(1, 7):
                p = notes_dir / f"2026-12-0{i}-note-{i}.md"
                p.write_text(
                    f"---\ntitle: Note {i}\ndate_read: 2026-12-0{i}\n---\n\nBody\n",
                    encoding="utf-8",
                )
            self.assertEqual(
                list_recent_note_titles(notes_dir, limit=5),
                ["Note 6", "Note 5", "Note 4", "Note 3", "Note 2"],
            )


if __name__ == "__main__":
    unittest.main()
