"""Tests for scrip.add_link, add-link issue form, and on-add-link.yml (B14)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import yaml

from scrip.add_link import extract_add_link_metadata, handle_add_link_event
from scrip.config import load_profile
from scrip.sources.http import PoliteHttpClient
from scrip.store import read_json

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = REPO_ROOT / "tests" / "fixtures"


def _make_resp(status: int, body: bytes, url: str = "https://example.com/a") -> MagicMock:
    resp = MagicMock(
        status_code=status,
        content=body,
        headers={"Content-Type": "text/html"},
        url=url,
    )
    resp.iter_content.side_effect = lambda **_: iter([body])
    return resp


def _setup_repo(td: Path) -> Path:
    for fn in (
        "profile.yaml",
        "sources.yaml",
        "seen.json",
        "stats.json",
        "topics.json",
        "steering.json",
        "source_state.json",
        "queue.json",
        "threads.json",
    ):
        shutil.copy(REPO_ROOT / fn, td / fn)
    (td / "notes").mkdir(exist_ok=True)
    return td


def _form_body(
    url: str,
    mode: str = "read",
    region: str = "india",
    kind: str = "analysis",
    understood: str = "_No response_",
    gaps: str = "_No response_",
) -> str:
    return (
        f"### Link (https URL)\n\n{url}\n\n"
        f"### Action\n\n{mode}\n\n"
        f"### Region\n\n{region}\n\n"
        f"### Kind\n\n{kind}\n\n"
        f"### Understood\n\n{understood}\n\n"
        f"### Gaps\n\n{gaps}\n"
    )


def _issue_event(
    body: str, *, sender: str = "AaditJain11", sender_type: str = "User"
) -> dict:
    return {
        "action": "opened",
        "sender": {"login": sender, "type": sender_type},
        "issue": {
            "number": 55,
            "state": "open",
            "user": {"login": sender, "type": sender_type},
            "labels": [{"name": "scrip"}, {"name": "add-link"}],
            "body": body,
        },
    }


class TestAddLink(unittest.TestCase):
    def test_metadata_canonical_same_host_only(self) -> None:
        html = (
            "<html><head>"
            '<meta property="og:title" content="RBI Liquidity Framework" />'
            '<meta property="og:description" content="Explainer on repo operations." />'
            '<link rel="canonical" href="https://example.com/clean-path" />'
            "</head><body>Full body discarded</body></html>"
        )
        title, desc, final_url = extract_add_link_metadata(
            html, "https://example.com/raw?utm_source=x"
        )
        self.assertEqual(title, "RBI Liquidity Framework")
        self.assertEqual(desc, "Explainer on repo operations.")
        self.assertEqual(final_url, "https://example.com/clean-path")

        html_cross = html.replace("https://example.com/clean-path", "https://evil.org/phish")
        _, _, final_url2 = extract_add_link_metadata(html_cross, "https://example.com/raw")
        self.assertEqual(final_url2, "https://example.com/raw")

    def test_robots_disallow_and_no_title_leave_issue_open(self) -> None:
        disallow = (FIXTURES / "robots_disallow.txt").read_bytes()
        allow = (FIXTURES / "robots_allow.txt").read_bytes()
        no_title = (FIXTURES / "html_no_title.html").read_bytes()

        with tempfile.TemporaryDirectory() as td:
            repo = _setup_repo(Path(td))
            prof = load_profile(repo / "profile.yaml")
            gh = MagicMock()

            sess_dis = MagicMock()
            sess_dis.get.side_effect = lambda url, **kw: _make_resp(200, disallow, url=url)
            http_dis = PoliteHttpClient("AaditJain11", session=sess_dis, sleep_fn=lambda _: None)
            out1 = handle_add_link_event(
                _issue_event(_form_body("https://example.com/blocked", mode="queue")),
                prof,
                repo_root=repo,
                http_client=http_dis,
                gh_client=gh,
            )
            self.assertEqual(out1.action, "error")
            self.assertIn("robots.txt", out1.message)
            gh.close_issue.assert_not_called()

            sess_nt = MagicMock()
            sess_nt.get.side_effect = lambda url, **kw: _make_resp(
                200, allow if url.endswith("/robots.txt") else no_title, url=url
            )
            http_nt = PoliteHttpClient("AaditJain11", session=sess_nt, sleep_fn=lambda _: None)
            out2 = handle_add_link_event(
                _issue_event(_form_body("https://example.com/notitle", mode="read")),
                prof,
                repo_root=repo,
                http_client=http_nt,
                gh_client=gh,
            )
            self.assertEqual(out2.action, "error")
            self.assertEqual(out2.message, "Could not read this page's title; nothing was saved.")
            gh.close_issue.assert_not_called()

    def test_queue_duplicate_read_with_fields_and_read_blank(self) -> None:
        allow = (FIXTURES / "robots_allow.txt").read_bytes()
        html_ok = (FIXTURES / "html_page_meta.html").read_bytes()
        fixed_now = datetime(2026, 12, 5, 6, 0, tzinfo=UTC)

        def _make_http() -> PoliteHttpClient:
            sess = MagicMock()
            sess.get.side_effect = lambda url, **kw: _make_resp(
                200, allow if url.endswith("/robots.txt") else html_ok, url=url
            )
            return PoliteHttpClient("AaditJain11", session=sess, sleep_fn=lambda _: None)

        with tempfile.TemporaryDirectory() as td:
            repo = _setup_repo(Path(td))
            prof = load_profile(repo / "profile.yaml")
            gh = MagicMock()

            out_q = handle_add_link_event(
                _issue_event(_form_body("https://example.com/post-1", mode="queue")),
                prof,
                repo_root=repo,
                http_client=_make_http(),
                gh_client=gh,
                now=fixed_now,
            )
            self.assertEqual(out_q.action, "queued")
            q = read_json(repo / "queue.json")
            self.assertEqual(len(q), 1)
            self.assertEqual(q[0]["source_id"], "user-added")
            gh.add_labels.assert_called_with(55, ["queued"])
            gh.close_issue.assert_called_with(55)

            out_dup = handle_add_link_event(
                _issue_event(_form_body("https://example.com/post-1", mode="read")),
                prof,
                repo_root=repo,
                http_client=_make_http(),
                gh_client=gh,
                now=fixed_now,
            )
            self.assertEqual(out_dup.action, "duplicate")

            out_note = handle_add_link_event(
                _issue_event(
                    _form_body(
                        "https://example.com/post-2",
                        mode="read",
                        understood="Clear valuation framework.",
                        gaps="_No response_",
                    )
                ),
                prof,
                repo_root=repo,
                http_client=_make_http(),
                gh_client=gh,
                now=fixed_now,
            )
            self.assertEqual(out_note.action, "read_noted")
            self.assertIn("Saved note:", out_note.message)
            notes = list((repo / "notes").glob("*.md"))
            self.assertEqual(len(notes), 1)
            note_text = notes[0].read_text(encoding="utf-8")
            self.assertIn("lane: added", note_text)
            self.assertIn("You added this link on 2026-12-05.", note_text)

            gh2 = MagicMock()
            out_pick = handle_add_link_event(
                _issue_event(_form_body("https://example.com/post-3", mode="read")),
                prof,
                repo_root=repo,
                http_client=_make_http(),
                gh_client=gh2,
                now=fixed_now,
            )
            self.assertEqual(out_pick.action, "read_pick")
            gh2.update_issue.assert_called_once()
            kw = gh2.update_issue.call_args.kwargs
            self.assertIn("pick", kw["labels"])
            self.assertIn("deep", kw["labels"])
            self.assertIn("You added this link on 2026-12-05.", kw["body"])
            gh2.close_issue.assert_not_called()

    def test_template_and_workflow_schemas(self) -> None:
        tpl = yaml.safe_load(
            (REPO_ROOT / ".github/ISSUE_TEMPLATE/add-link.yml").read_text(encoding="utf-8")
        )
        self.assertEqual(tpl["name"], "Add Link")
        self.assertEqual(tpl["labels"], ["scrip", "add-link"])
        ids = [f["id"] for f in tpl["body"]]
        self.assertEqual(ids, ["url", "mode", "region", "kind", "understood", "gaps"])

        wf = yaml.safe_load(
            (REPO_ROOT / ".github/workflows/on-add-link.yml").read_text(encoding="utf-8")
        )
        self.assertEqual(wf["name"], "Scrip On Add Link")
        self.assertEqual(wf["concurrency"]["group"], "scrip-state")


if __name__ == "__main__":
    unittest.main()
