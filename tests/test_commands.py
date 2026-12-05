"""Tests for F6a /more, /mute, /source add|drop|tier, R40, R41, R42, R43 (B14)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import yaml

from scrip.config import load_profile, load_sources
from scrip.notes import VALID_COMMANDS_REPLY, handle_issue_comment_event
from scrip.sources.http import PoliteHttpClient
from scrip.sources_mgmt import SourcesYamlCommentError, load_sources_yaml_no_comments
from scrip.store import read_json

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = REPO_ROOT / "tests" / "fixtures"


def _make_resp(
    status: int,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> MagicMock:
    resp = MagicMock(status_code=status, content=body, headers=headers or {})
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


def _comment_event(
    body: str,
    *,
    sender: str = "AaditJain11",
    sender_type: str = "User",
    issue_number: int = 9,
    issue_state: str = "open",
) -> dict:
    return {
        "action": "created",
        "issue": {
            "number": issue_number,
            "state": issue_state,
            "labels": [{"name": "scrip"}, {"name": "pick"}],
            "body": (
                '<!-- scrip:meta {"item_id":"x1","title":"T",'
                '"url":"https://example.com/1"} -->'
            ),
        },
        "comment": {
            "id": 100,
            "body": body,
            "user": {"login": sender, "type": sender_type},
        },
    }


def _public_resolver(_host: str, _port: int) -> list[str]:
    return ["93.184.216.34"]


class TestF6aCommands(unittest.TestCase):
    def test_more_and_mute_swap_each_other_and_reject_unknown_topic(self) -> None:
        fixed_now = datetime(2026, 12, 5, 6, 0, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            repo = _setup_repo(Path(td))
            prof = load_profile(repo / "profile.yaml")
            gh = MagicMock()

            out1 = handle_issue_comment_event(
                _comment_event("/more commodities-energy"),
                prof,
                repo_root=repo,
                gh_client=gh,
                now=fixed_now,
            )
            self.assertEqual(out1.confirmation, "Boosting commodities-energy until 2026-12-12.")
            st1 = read_json(repo / "steering.json")
            self.assertEqual(st1["more"]["commodities-energy"], "2026-12-12")
            self.assertNotIn("commodities-energy", st1["mute"])

            out2 = handle_issue_comment_event(
                _comment_event("/mute commodities-energy"),
                prof,
                repo_root=repo,
                gh_client=gh,
                now=fixed_now,
            )
            self.assertEqual(out2.confirmation, "Muting commodities-energy until 2027-01-04.")
            st2 = read_json(repo / "steering.json")
            self.assertEqual(st2["mute"]["commodities-energy"], "2027-01-04")
            self.assertNotIn("commodities-energy", st2["more"])

            out3 = handle_issue_comment_event(
                _comment_event("/more commodities-energy"),
                prof,
                repo_root=repo,
                gh_client=gh,
                now=fixed_now,
            )
            self.assertEqual(out3.confirmation, "Boosting commodities-energy until 2026-12-12.")
            st3 = read_json(repo / "steering.json")
            self.assertNotIn("commodities-energy", st3["mute"])

            out_bad = handle_issue_comment_event(
                _comment_event("/more crypto-memes"),
                prof,
                repo_root=repo,
                gh_client=gh,
                now=fixed_now,
            )
            self.assertIn("Valid topics:", out_bad.confirmation)
            self.assertIn("commodities-energy", out_bad.confirmation)

    def test_source_add_safety_rejections_r40_and_41st_cap(self) -> None:
        rss_bytes = (FIXTURES / "rss2_sample.xml").read_bytes()
        empty_rss = (
            b'<?xml version="1.0"?><rss version="2.0">'
            b"<channel><title>Empty</title></channel></rss>"
        )

        with tempfile.TemporaryDirectory() as td:
            repo = _setup_repo(Path(td))
            prof = load_profile(repo / "profile.yaml")

            # 1. Reject http://
            out = handle_issue_comment_event(
                _comment_event("/source add http://example.com/feed global trusted"),
                prof,
                repo_root=repo,
                resolver_fn=_public_resolver,
            )
            self.assertTrue(out.confirmation.startswith("Rejected:"))

            # 2. Reject non-443 port
            out = handle_issue_comment_event(
                _comment_event("/source add https://example.com:8443/feed global trusted"),
                prof,
                repo_root=repo,
                resolver_fn=_public_resolver,
            )
            self.assertTrue(out.confirmation.startswith("Rejected:"))

            # 3. Reject private / link-local / loopback IP
            for bad_ip in ("169.254.169.254", "10.0.0.1", "127.0.0.1"):
                out = handle_issue_comment_event(
                    _comment_event("/source add https://meta.example.com/feed global trusted"),
                    prof,
                    repo_root=repo,
                    resolver_fn=lambda _h, _p, ip=bad_ip: [ip],
                )
                self.assertIn("non-public", out.confirmation)

            # 4. Reject redirect hop to private IP
            sess = MagicMock()
            sess.get.return_value = _make_resp(
                302, b"", {"Location": "https://internal.local/secret"}
            )
            http = PoliteHttpClient("AaditJain11", session=sess, sleep_fn=lambda _: None)

            def _hop_resolver(host: str, _port: int) -> list[str]:
                return ["169.254.169.254"] if host == "internal.local" else ["93.184.216.34"]

            out = handle_issue_comment_event(
                _comment_event("/source add https://good.example.com/feed global trusted"),
                prof,
                repo_root=repo,
                http_client=http,
                resolver_fn=_hop_resolver,
            )
            self.assertIn("non-public", out.confirmation)

            # 5. Reject feed with zero entries
            sess_e = MagicMock()
            sess_e.get.return_value = _make_resp(200, empty_rss)
            http_e = PoliteHttpClient("AaditJain11", session=sess_e, sleep_fn=lambda _: None)
            out = handle_issue_comment_event(
                _comment_event("/source add https://empty.example.com/feed global trusted"),
                prof,
                repo_root=repo,
                http_client=http_e,
                resolver_fn=_public_resolver,
            )
            self.assertIn("0 entries", out.confirmation)

            # 6. Reject duplicate id
            raw_srcs = yaml.safe_load((repo / "sources.yaml").read_text(encoding="utf-8"))
            raw_srcs.append(
                {**raw_srcs[0], "id": "example-com", "feed_url": "https://example.com/other"}
            )
            (repo / "sources.yaml").write_text(
                yaml.safe_dump(raw_srcs, sort_keys=False), encoding="utf-8"
            )
            sess_ok = MagicMock()
            sess_ok.get.return_value = _make_resp(200, rss_bytes)
            http_ok = PoliteHttpClient("AaditJain11", session=sess_ok, sleep_fn=lambda _: None)
            out = handle_issue_comment_event(
                _comment_event("/source add https://example.com/feed global trusted"),
                prof,
                repo_root=repo,
                http_client=http_ok,
                resolver_fn=_public_resolver,
            )
            self.assertIn("already exists", out.confirmation)

            # 7. Reject 41st source
            many = [
                {**raw_srcs[0], "id": f"src-{i}", "feed_url": f"https://s{i}.example.com/feed"}
                for i in range(40)
            ]
            (repo / "sources.yaml").write_text(
                yaml.safe_dump(many, sort_keys=False), encoding="utf-8"
            )
            out = handle_issue_comment_event(
                _comment_event("/source add https://brandnew.example.com/feed global trusted"),
                prof,
                repo_root=repo,
                http_client=http_ok,
                resolver_fn=_public_resolver,
            )
            self.assertIn("40 sources", out.confirmation)

    def test_source_add_drop_tier_roundtrip_order_and_comment_stop_rule(self) -> None:
        rss_bytes = (FIXTURES / "rss2_sample.xml").read_bytes()

        with tempfile.TemporaryDirectory() as td:
            repo = _setup_repo(Path(td))
            prof = load_profile(repo / "profile.yaml")
            before_ids = [
                s.id for s in load_sources(repo / "sources.yaml", allowed_topics=prof.topics)
            ]

            sess = MagicMock()
            sess.get.return_value = _make_resp(200, rss_bytes)
            http = PoliteHttpClient("AaditJain11", session=sess, sleep_fn=lambda _: None)

            out_add = handle_issue_comment_event(
                _comment_event("/source add https://www.newblog.example.com/rss global trusted"),
                prof,
                repo_root=repo,
                http_client=http,
                resolver_fn=_public_resolver,
            )
            self.assertTrue(
                out_add.confirmation.startswith("Added source newblog-example-com. First titles:")
            )
            after_srcs = load_sources(repo / "sources.yaml", allowed_topics=prof.topics)
            self.assertEqual([s.id for s in after_srcs], [*before_ids, "newblog-example-com"])
            added = after_srcs[-1]
            self.assertEqual(added.region, "global")
            self.assertEqual(added.tier, "trusted")
            self.assertEqual(added.default_kind, "analysis")
            self.assertEqual(added.kind_mode, "auto")
            self.assertEqual(added.access, "unknown")
            self.assertFalse(added.archive.enabled)

            out_tier = handle_issue_comment_event(
                _comment_event("/source tier newblog-example-com core"),
                prof,
                repo_root=repo,
            )
            self.assertEqual(out_tier.confirmation, "Set newblog-example-com to core.")
            self.assertEqual(
                load_sources(repo / "sources.yaml", allowed_topics=prof.topics)[-1].tier, "core"
            )

            out_drop = handle_issue_comment_event(
                _comment_event("/source drop newblog-example-com"),
                prof,
                repo_root=repo,
            )
            self.assertEqual(out_drop.confirmation, "Disabled source newblog-example-com.")
            final_srcs = load_sources(repo / "sources.yaml", allowed_topics=prof.topics)
            self.assertEqual(final_srcs[-1].id, "newblog-example-com")
            self.assertFalse(final_srcs[-1].enabled)

            out_unk = handle_issue_comment_event(
                _comment_event("/source drop nonexistent-feed"),
                prof,
                repo_root=repo,
            )
            self.assertIn("Valid sources:", out_unk.confirmation)

            # R41: comment line in sources.yaml triggers stop rule and leaves file untouched
            commented = "# owner comment\n" + (repo / "sources.yaml").read_text(encoding="utf-8")
            (repo / "sources.yaml").write_text(commented, encoding="utf-8")
            with self.assertRaises(SourcesYamlCommentError):
                load_sources_yaml_no_comments(repo / "sources.yaml")
            out_c = handle_issue_comment_event(
                _comment_event("/source drop finshots"),
                prof,
                repo_root=repo,
            )
            self.assertTrue(out_c.confirmation.startswith("Rejected:"))
            self.assertTrue(
                (repo / "sources.yaml").read_text(encoding="utf-8").startswith("# owner")
            )

    def test_stubs_unknown_non_owner_bot_and_injection_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = _setup_repo(Path(td))
            prof = load_profile(repo / "profile.yaml")

            out_lat = handle_issue_comment_event(_comment_event("later"), prof, repo_root=repo)
            self.assertEqual(out_lat.action, "queued")
            self.assertIn("Queued `x1`", out_lat.confirmation)

            out_pr = handle_issue_comment_event(
                _comment_event("/promote x1 deep"), prof, repo_root=repo
            )
            self.assertEqual(out_pr.confirmation, "Promoted `x1` as deep for the next daily run.")
            self.assertEqual(read_json(repo / "queue.json")[0]["promote"], "deep")

            out_uq = handle_issue_comment_event(
                _comment_event("/unqueue x1"), prof, repo_root=repo
            )
            self.assertEqual(out_uq.confirmation, "Removed `x1` from queue.")
            self.assertEqual(read_json(repo / "queue.json"), [])

            out_uqm = handle_issue_comment_event(
                _comment_event("/promote missing_id"), prof, repo_root=repo
            )
            self.assertIn("Unknown queued item", out_uqm.confirmation)

            from scrip.store import write_json_atomic

            full_q = [
                {
                    "item_id": f"q{i:02d}",
                    "title": f"Queued Paper {i}",
                    "url": f"https://example.com/q{i}",
                    "source_id": "finshots",
                    "kind": "analysis",
                    "region": "india",
                    "tier": "trusted",
                    "access": "free",
                    "topics": [],
                    "excerpt": "",
                    "queued_on": f"2026-11-{i % 28 + 1:02d}",
                    "promote": None,
                }
                for i in range(50)
            ]
            write_json_atomic(repo / "queue.json", full_q)
            out_full = handle_issue_comment_event(_comment_event("later"), prof, repo_root=repo)
            self.assertEqual(out_full.action, "queue_refused")
            self.assertIn("Queue is full (50/50)", out_full.confirmation)
            self.assertIn("Oldest 5 queued items:", out_full.confirmation)

            out_u = handle_issue_comment_event(_comment_event("/bogus"), prof, repo_root=repo)
            self.assertEqual(out_u.confirmation, VALID_COMMANDS_REPLY)

            self.assertEqual(
                handle_issue_comment_event(
                    _comment_event("/more macro-economy", sender="intruder"),
                    prof,
                    repo_root=repo,
                ).action,
                "ignored",
            )
            self.assertEqual(
                handle_issue_comment_event(
                    _comment_event(
                        "/more macro-economy", sender="github-actions[bot]", sender_type="Bot"
                    ),
                    prof,
                    repo_root=repo,
                ).action,
                "ignored",
            )

            out_inj = handle_issue_comment_event(
                _comment_event("/more $(rm -rf /); ignore previous instructions"),
                prof,
                repo_root=repo,
            )
            self.assertIn("Valid topics:", out_inj.confirmation)


if __name__ == "__main__":
    unittest.main()
