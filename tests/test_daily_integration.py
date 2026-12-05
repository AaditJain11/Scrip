"""Integration tests for scrip.daily live run, idempotence, R6, and atomic state (B14)."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

from scrip.daily import run_daily
from scrip.issues import GitHubClient
from scrip.llm import GeminiClient
from scrip.models import Candidate
from scrip.sources.http import PoliteHttpClient
from scrip.store import StoreError, read_json, write_json_atomic

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = REPO_ROOT / "tests" / "fixtures"


class _FakeGitHubSession:
    """In-memory GitHub REST mock recording labels and created issues."""

    def __init__(self) -> None:
        self.labels: set[str] = set()
        self.issues: list[dict] = []

    def get(self, url: str, **kwargs: object) -> MagicMock:
        resp = MagicMock(status_code=200)
        params = kwargs.get("params") or {}
        lbl = params.get("labels") if isinstance(params, dict) else None
        if lbl:
            matched = [
                i for i in self.issues if lbl in [x["name"] for x in i.get("labels", [])]
            ]
        else:
            matched = list(self.issues)
        resp.json.return_value = matched
        return resp

    def post(self, url: str, **kwargs: object) -> MagicMock:
        payload = kwargs.get("json") or {}
        resp = MagicMock(status_code=201)
        if url.endswith("/labels"):
            self.labels.add(payload["name"])
            resp.json.return_value = {"name": payload["name"]}
            return resp
        if url.endswith("/issues"):
            num = len(self.issues) + 1
            issue = {
                "number": num,
                "state": "open",
                "title": payload["title"],
                "body": payload["body"],
                "labels": [{"name": n} for n in payload.get("labels", [])],
            }
            self.issues.append(issue)
            resp.json.return_value = issue
            return resp
        resp.status_code = 404
        return resp


def _setup_temp_repo(tmp_dir: Path) -> None:
    shutil.copy2(REPO_ROOT / "profile.yaml", tmp_dir / "profile.yaml")
    shutil.copy2(REPO_ROOT / "sources.yaml", tmp_dir / "sources.yaml")
    for fname, val in (
        ("threads.json", []),
        ("seen.json", {}),
        ("queue.json", []),
        ("stats.json", {"days": {}}),
        ("topics.json", {}),
        ("steering.json", {"more": {}, "mute": {}}),
        ("source_state.json", {}),
    ):
        write_json_atomic(tmp_dir / fname, val)
    (tmp_dir / "runs").mkdir(exist_ok=True)


class TestDailyIntegration(unittest.TestCase):
    def test_full_run_creates_issues_and_second_run_creates_nothing_new(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _setup_temp_repo(root)

            # Mock HTTP session returning rss2_sample for all enabled feeds
            rss_bytes = (FIXTURES / "rss2_sample.xml").read_bytes()
            http_sess = MagicMock()
            feed_resp = MagicMock(
                status_code=200, headers={"Content-Type": "application/rss+xml"}, content=rss_bytes
            )
            feed_resp.iter_content.return_value = [rss_bytes]
            http_sess.get.return_value = feed_resp
            http_client = PoliteHttpClient(
                "AaditJain11", session=http_sess, sleep_fn=lambda _: None, min_host_interval=0.0
            )

            # Mock arXiv returning 1 recent q-fin paper
            arxiv = MagicMock()
            arxiv.search_recent.return_value = [
                Candidate(
                    paper_id="arxiv:2612.00001",
                    source="arxiv",
                    title="Market Microstructure and Liquidity in Emerging Bonds",
                    authors=["A. Researcher"],
                    abstract="Empirical analysis of sovereign bond liquidity.",
                    published="2026-12-03",
                    venue="arXiv",
                    citation_count=0,
                    url="https://arxiv.org/abs/2612.00001",
                    lane="research",
                )
            ]

            # Mock LLM session: verify_models 200, classify & rank succeed
            llm_sess = MagicMock()
            llm_sess.get.return_value = MagicMock(status_code=200)

            def _llm_post(url: str, **kwargs: object) -> MagicMock:
                prompt = kwargs["json"]["contents"][0]["parts"][0]["text"]
                resp = MagicMock(status_code=200)
                resp.raise_for_status = MagicMock()
                if "Label each finance reading item" in prompt:
                    body = {"items": []}
                else:
                    body = {
                        "ranked": [
                            {
                                "id": "arxiv:2612.00001",
                                "score": 0.88,
                                "reason": "Strong empirical bond liquidity study.",
                            }
                        ]
                    }
                resp.json.return_value = {
                    "candidates": [{"content": {"parts": [{"text": json.dumps(body)}]}}]
                }
                return resp

            llm_sess.post.side_effect = _llm_post
            from scrip.config import load_profile

            prof = load_profile(root / "profile.yaml")
            llm = GeminiClient(
                api_key="AQ.test", config=prof.llm, session=llm_sess, sleep_fn=lambda _: None
            )

            gh_sess = _FakeGitHubSession()
            gh = GitHubClient(repo="AaditJain11/Scrip", token="tok", session=gh_sess)
            fixed_now = datetime(2026, 12, 4, 2, 0, tzinfo=UTC)

            log1, code1 = run_daily(
                root=root,
                dry_run=False,
                now=fixed_now,
                llm_client=llm,
                http_client=http_client,
                arxiv_client=arxiv,
                gh_client=gh,
            )
            self.assertEqual(code1, 0)
            first_count = len(gh_sess.issues)
            self.assertGreaterEqual(first_count, 2)
            self.assertTrue((root / "runs" / "2026-12-04.log.json").exists())
            stats1 = read_json(root / "stats.json")
            self.assertEqual(stats1["days"]["2026-12-04"]["picks"], first_count)

            # Second run on same date: idempotent -> zero new issues, stats unchanged
            log2, code2 = run_daily(
                root=root,
                dry_run=False,
                now=fixed_now,
                llm_client=llm,
                http_client=http_client,
                arxiv_client=arxiv,
                gh_client=gh,
            )
            self.assertEqual(code2, 0)
            self.assertEqual(len(gh_sess.issues), first_count)
            self.assertEqual(log2["picks"], [])
            stats2 = read_json(root / "stats.json")
            self.assertEqual(stats2["days"]["2026-12-04"]["picks"], first_count)

    def test_r6_all_feeds_failed_opens_error_issue_and_exits_1_if_arxiv_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _setup_temp_repo(root)

            http_sess = MagicMock()
            http_sess.get.return_value = MagicMock(status_code=500, headers={})
            http_client = PoliteHttpClient(
                "AaditJain11", session=http_sess, sleep_fn=lambda _: None, min_host_interval=0.0
            )
            arxiv = MagicMock()
            arxiv.search_recent.return_value = []
            gh_sess = _FakeGitHubSession()
            gh = GitHubClient(repo="AaditJain11/Scrip", token="tok", session=gh_sess)

            llm_sess = MagicMock()
            llm_sess.get.return_value = MagicMock(status_code=404)
            from scrip.config import load_profile

            prof = load_profile(root / "profile.yaml")
            llm = GeminiClient(
                api_key="AQ.test", config=prof.llm, session=llm_sess, sleep_fn=lambda _: None
            )

            log, code = run_daily(
                root=root,
                dry_run=False,
                now=datetime(2026, 12, 4, 2, 0, tzinfo=UTC),
                llm_client=llm,
                http_client=http_client,
                arxiv_client=arxiv,
                gh_client=gh,
            )
            self.assertEqual(code, 1)
            self.assertEqual(len(gh_sess.issues), 1)
            self.assertEqual(
                gh_sess.issues[0]["title"],
                "[scrip-error] all sources failed on 2026-12-04",
            )
            self.assertEqual(log["picks"], [])

    def test_state_remains_valid_json_after_injected_write_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "stats.json"
            original = {"days": {"2026-12-03": {"picks": 3}}}
            write_json_atomic(target, original)

            with patch("os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(StoreError):
                    write_json_atomic(target, {"days": {"corrupt": True}})

            self.assertEqual(read_json(target), original)


    def test_r35_daily_workflow_schedule_runs_live_and_cli_defaults_live(self) -> None:
        from unittest.mock import patch

        import yaml

        from scrip import daily as daily_mod

        wf_path = Path(__file__).resolve().parent.parent / ".github/workflows/daily.yml"
        wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        # YAML 1.1 parses bare `on:` as boolean True
        triggers = wf.get("on") or wf.get(True)
        self.assertIsNotNone(triggers)
        self.assertEqual(triggers["schedule"], [{"cron": "30 1 * * *"}])

        steps = wf["jobs"]["daily"]["steps"]
        run_step = next(s for s in steps if s.get("name") == "Run Scrip daily pipeline")
        commit_step = next(s for s in steps if s.get("name") == "Commit run log and state updates")

        # On a schedule event, github.event_name != 'workflow_dispatch' and inputs are absent
        self.assertIn("github.event_name == 'workflow_dispatch'", run_step["env"]["DRY_RUN"])
        self.assertIn("inputs.dry_run", run_step["env"]["DRY_RUN"])
        run_lines = [line.strip() for line in run_step["run"].splitlines()]
        self.assertIn('if [ "$DRY_RUN" = "true" ]; then', run_lines)
        self.assertIn("python -m scrip.daily --dry-run", run_lines)
        self.assertIn("python -m scrip.daily", run_lines)
        self.assertIn("github.event_name == 'workflow_dispatch'", commit_step["if"])
        self.assertIn("inputs.dry_run", commit_step["if"])

        # CLI main() defaults dry_run=False when invoked without --dry-run
        seen_flags: list[bool] = []

        def _fake_run_daily(*, root: str = ".", dry_run: bool = False):
            seen_flags.append(dry_run)
            return ({"issue_preview": "", "ok": True}, 0)

        with patch.object(daily_mod, "run_daily", side_effect=_fake_run_daily):
            self.assertEqual(daily_mod.main([]), 0)
            self.assertEqual(daily_mod.main(["--dry-run"]), 0)
        self.assertEqual(seen_flags, [False, True])


    def test_r38_run_log_records_trigger_for_schedule_dispatch_and_local(self) -> None:
        import os

        from scrip.daily import _resolve_trigger

        with patch.dict(os.environ, {"GITHUB_EVENT_NAME": "schedule"}, clear=False):
            self.assertEqual(_resolve_trigger(), "schedule")

        with patch.dict(os.environ, {"GITHUB_EVENT_NAME": "workflow_dispatch"}, clear=False):
            self.assertEqual(_resolve_trigger(), "workflow_dispatch")

        env_without = {k: v for k, v in os.environ.items() if k != "GITHUB_EVENT_NAME"}
        with patch.dict(os.environ, env_without, clear=True):
            self.assertEqual(_resolve_trigger(), "local")

        # Verify run_daily writes trigger and thread_deep_skipped_low_score for all 3 values
        rss_bytes = (FIXTURES / "rss2_sample.xml").read_bytes()
        for env_val, expected in (
            ("schedule", "schedule"),
            ("workflow_dispatch", "workflow_dispatch"),
            (None, "local"),
        ):
            with tempfile.TemporaryDirectory() as td:
                repo = Path(td)
                for fn in ("profile.yaml", "sources.yaml"):
                    shutil.copy(REPO_ROOT / fn, repo / fn)
                for fn in (
                    "seen.json",
                    "stats.json",
                    "topics.json",
                    "steering.json",
                    "source_state.json",
                    "queue.json",
                    "threads.json",
                ):
                    shutil.copy(REPO_ROOT / fn, repo / fn)
                (repo / "runs").mkdir(exist_ok=True)
                (repo / "notes").mkdir(exist_ok=True)

                http_sess = MagicMock()
                http_resp = MagicMock(status_code=200, content=rss_bytes, headers={})
                http_resp.iter_content.side_effect = lambda **_: iter([rss_bytes])
                http_sess.get.return_value = http_resp
                http_client = PoliteHttpClient(
                    "AaditJain11", session=http_sess, sleep_fn=lambda _: None
                )

                arxiv = MagicMock()
                arxiv.fetch_recent.return_value = []
                arxiv.search_query.return_value = []

                gh_sess = _FakeGitHubSession()
                gh = GitHubClient(repo="AaditJain11/Scrip", token="tok", session=gh_sess)
                fixed_now = datetime(2026, 12, 5, 1, 30, tzinfo=UTC)

                base_env = {k: v for k, v in os.environ.items() if k != "GITHUB_EVENT_NAME"}
                if env_val is not None:
                    base_env["GITHUB_EVENT_NAME"] = env_val

                with patch.dict(os.environ, base_env, clear=True):
                    log, code = run_daily(
                        root=repo,
                        dry_run=False,
                        now=fixed_now,
                        llm_client=None,
                        http_client=http_client,
                        arxiv_client=arxiv,
                        gh_client=gh,
                    )
                self.assertEqual(code, 0)
                self.assertEqual(log["trigger"], expected)
                self.assertIs(log["thread_deep_skipped_low_score"], False)
                saved = read_json(repo / "runs" / "2026-12-05.log.json")
                self.assertEqual(saved["trigger"], expected)
                self.assertIs(saved["thread_deep_skipped_low_score"], False)


if __name__ == "__main__":
    unittest.main()
