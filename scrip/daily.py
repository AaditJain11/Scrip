"""Daily Scout orchestrator (v1): expire -> retry -> stale -> gather -> rank -> issues."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from scrip.candidates import gather_candidates
from scrip.config import ConfigError, ProfileConfig, load_profile
from scrip.expiry import expire_overdue_picks
from scrip.gaps import mark_stale_gaps, retry_pending_extractions
from scrip.issues import (
    GitHubClient,
    build_issue_title,
    create_pick_issues_idempotent,
    list_open_pick_paper_ids,
    open_error_issue,
    render_pick_issue_body,
)
from scrip.llm import GeminiClient, LLMModelUnavailableError
from scrip.models import Candidate
from scrip.ranker import Pick, rank_and_select
from scrip.sources.arxiv import ArxivClient
from scrip.sources.s2 import SemanticScholarClient
from scrip.store import read_json, write_json_atomic


def _recent_note_titles(notes_dir: Path, limit: int = 10) -> str:
    if not notes_dir.exists():
        return ""
    files = sorted(
        (p for p in notes_dir.glob("*.md") if p.is_file()),
        key=lambda p: p.name,
        reverse=True,
    )[:limit]
    return "\n".join(f"- {p.stem}" for p in files)


def _append_daily_stats(
    stats_path: Path,
    run_date: str,
    picks_count: int,
    lane_counts: dict[str, int],
) -> None:
    stats = read_json(stats_path, default=[])
    if not isinstance(stats, list):
        stats = []
    existing = next((row for row in stats if row.get("date") == run_date), None)
    entry = {
        "date": run_date,
        "picks": picks_count,
        "notes": int(existing.get("notes", 0)) if existing else 0,
        "expired": int(existing.get("expired", 0)) if existing else 0,
        "skipped": int(existing.get("skipped", 0)) if existing else 0,
        "lanes": lane_counts,
    }
    stats = [row for row in stats if row.get("date") != run_date]
    stats.append(entry)
    write_json_atomic(stats_path, stats)


def merge_promoted_picks(
    ranked_picks: list[Pick],
    queue_records: list[dict[str, Any]],
    profile: ProfileConfig,
) -> tuple[list[Pick], list[str]]:
    """A3: give promoted queue items guaranteed slots (skim by default, or deep)."""
    promoted_rows = [r for r in queue_records if r.get("promoted") and r.get("paper_id")]
    if not promoted_rows:
        return ranked_picks, []

    deep_slots = profile.daily.deep_count
    skim_slots = profile.daily.skim_count

    promoted_deeps: list[Pick] = []
    promoted_skims: list[Pick] = []
    used_ids: set[str] = set()

    for row in promoted_rows:
        pid = str(row["paper_id"])
        role = "deep" if str(row.get("promoted_role") or "skim").lower() == "deep" else "skim"
        cand = Candidate(
            paper_id=pid,
            source="queue",
            title=str(row.get("title") or pid),
            authors=list(row.get("authors") or []),
            abstract=str(row.get("abstract") or ""),
            published=str(row.get("queued_date") or ""),
            venue="from your queue",
            citation_count=int(row.get("citation_count") or 0),
            url=str(row.get("url") or ""),
            categories=list(row.get("categories") or []),
            lane=str(row.get("lane") or "niche"),
            triggered_by="promoted",
            tldr="from your queue",
        )
        pick = Pick(
            candidate=cand,
            role=role,
            score=100.0,
            why_picked=f"Promoted from your queue via `/promote` as a {role} read.",
            gap_ids=[],
        )
        if role == "deep" and len(promoted_deeps) < deep_slots:
            promoted_deeps.append(pick)
            used_ids.add(pid)
        elif len(promoted_skims) < skim_slots:
            pick.role = "skim"
            promoted_skims.append(pick)
            used_ids.add(pid)

    remaining_deeps = [
        p for p in ranked_picks if p.role == "deep" and p.candidate.paper_id not in used_ids
    ]
    remaining_skims = [
        p for p in ranked_picks if p.role == "skim" and p.candidate.paper_id not in used_ids
    ]

    final_deeps = (promoted_deeps + remaining_deeps)[:deep_slots]
    final_skims = (promoted_skims + remaining_skims)[:skim_slots]
    return final_deeps + final_skims, list(used_ids)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Scout daily pick pipeline.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Gather and rank candidates without creating issues or mutating state.",
    )
    args = parser.parse_args(argv)

    repo = os.environ.get("GITHUB_REPOSITORY", "")
    gh_token = os.environ.get("GITHUB_TOKEN", "")
    gh_client = GitHubClient(repo=repo, token=gh_token) if (repo and gh_token) else None

    try:
        profile = load_profile("profile.yaml")
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        if gh_client is not None and not args.dry_run:
            open_error_issue(gh_client, "Invalid profile.yaml", str(exc))
        return 1

    tz = ZoneInfo(profile.timezone)
    now_local = datetime.now(tz)
    today_date = now_local.date()
    today_str = today_date.isoformat()

    # M6: Step 1 — expire overdue open pick issues BEFORE gathering candidates
    expired_issues: list[int] = []
    open_pick_ids: set[str] = set()
    if gh_client is not None:
        exp_res = expire_overdue_picks(
            profile,
            gh_client,
            today=today_date,
            repo_root=Path("."),
            dry_run=args.dry_run,
        )
        expired_issues = exp_res.expired_issues
        open_pick_ids = list_open_pick_paper_ids(gh_client) - set(exp_res.expired_paper_ids)

    llm_client: GeminiClient | None = None
    gemini_key = os.environ.get("GEMINI_API_KEY")
    model_check_error: str | None = None
    if gemini_key:
        candidate_llm = GeminiClient(api_key=gemini_key, config=profile.llm)
        try:
            candidate_llm.verify_models()
            llm_client = candidate_llm
        except LLMModelUnavailableError as exc:
            model_check_error = str(exc)
            print(f"LLM MODEL CHECK FAILED: {exc}", file=sys.stderr)
            if gh_client is not None and not args.dry_run:
                open_error_issue(gh_client, "Gemini model check failed", str(exc))
            return 1

    # M5: Step 2 — retry pending extractions (skipped in dry-run)
    retried_notes: list[str] = []
    if not args.dry_run:
        retried_notes = retry_pending_extractions(
            notes_dir=Path("notes"),
            gaps_path=Path("gaps.json"),
            llm_client=llm_client,
            today=today_date,
        )

    gaps = read_json("gaps.json", default=[])
    if not isinstance(gaps, list):
        gaps = []
    seen = read_json("seen.json", default=[])
    queue = read_json("queue.json", default=[])
    if not isinstance(queue, list):
        queue = []

    stale_gaps = mark_stale_gaps(gaps, today_date)

    arxiv_client = ArxivClient()
    s2_client = SemanticScholarClient(api_key=os.environ.get("S2_API_KEY"))

    gather_res = gather_candidates(
        profile=profile,
        seen_records=seen,
        queue_records=queue,
        arxiv_client=arxiv_client,
        s2_client=s2_client,
        notes_dir="notes",
        now=now_local,
        gaps=gaps,
        open_pick_ids=open_pick_ids,
    )

    if not gather_res.candidates and not any(r.get("promoted") for r in queue):
        msg = f"No candidates gathered on {today_str}. Failures: {gather_res.failures}"
        print(msg, file=sys.stderr)
        if gh_client is not None and not args.dry_run and gather_res.failures:
            open_error_issue(gh_client, f"No candidates on {today_str}", msg)
        return 1 if gather_res.failures else 0

    notes_summary = _recent_note_titles(Path("notes"))
    ranking = rank_and_select(
        candidates=gather_res.candidates,
        profile=profile,
        open_gaps=gaps,
        notes_summary=notes_summary,
        llm_client=llm_client,
        now=now_local,
    )

    final_picks, promoted_used_ids = merge_promoted_picks(ranking.picks, queue, profile)

    gaps_by_id = {str(g.get("id")): g for g in gaps}
    for pick in final_picks:
        if pick.candidate.lane == "gap" and pick.candidate.triggered_by:
            gap = gaps_by_id.get(pick.candidate.triggered_by)
            if gap is not None:
                triggered = list(gap.get("picks_triggered") or [])
                if pick.candidate.paper_id not in triggered:
                    triggered.append(pick.candidate.paper_id)
                gap["picks_triggered"] = triggered
                gap["boosted"] = False

    run_log: dict[str, Any] = {
        "date": today_str,
        "dry_run": args.dry_run,
        "models": {"ranker": profile.llm.model, "lite": profile.llm.lite_model},
        "expired_issues": expired_issues,
        "retried_pending_notes": retried_notes,
        "promoted_picked_ids": promoted_used_ids,
        "gaps_searched": gather_res.gaps_searched,
        "stale_gap_ids": [g.get("id") for g in stale_gaps],
        "total_candidates": len(gather_res.candidates),
        "lane_counts": gather_res.lane_counts,
        "s2_calls_used": gather_res.s2_calls_used,
        "s2_calls_skipped": gather_res.s2_calls_skipped,
        "api_failures": gather_res.failures,
        "llm_used": ranking.llm_used,
        "llm_degraded": ranking.llm_degraded,
        "llm_calls_used": llm_client.calls_used if llm_client else 0,
        "dropped_hallucinated_ids": ranking.dropped_hallucinated_ids,
        "ranking_notes": ranking.notes,
        "model_check_error": model_check_error,
        "picks": [
            {
                "role": p.role,
                "paper_id": p.candidate.paper_id,
                "lane": p.candidate.lane,
                "triggered_by": p.candidate.triggered_by,
                "score": p.score,
                "title": p.candidate.title,
                "why_picked": p.why_picked,
                "url": p.candidate.url,
            }
            for p in final_picks
        ],
    }

    if args.dry_run:
        print("=== SCOUT DAILY DRY-RUN START ===")
        print(json.dumps(run_log, indent=2, ensure_ascii=False))
        print("=== SCOUT DAILY DRY-RUN END ===")
        if final_picks:
            preview = render_pick_issue_body(
                final_picks[0],
                pick_date=today_date,
                profile=profile,
                open_gaps=gaps,
                notes_summary=notes_summary,
                stale_gaps=stale_gaps,
            )
            print("\n=== SAMPLE DEEP ISSUE PREVIEW ===")
            print(f"TITLE: {build_issue_title(final_picks[0])}\n")
            print(preview[:1800])
        return 0

    if gh_client is None:
        print(
            "ERROR: GITHUB_REPOSITORY and GITHUB_TOKEN are required for non-dry-run.",
            file=sys.stderr,
        )
        return 1

    created, skipped = create_pick_issues_idempotent(
        picks=final_picks,
        pick_date=today_date,
        profile=profile,
        open_gaps=gaps,
        gh_client=gh_client,
        notes_summary=notes_summary,
        stale_gaps=stale_gaps,
    )
    run_log["issues_created"] = [i.get("number") for i in created]
    run_log["issues_skipped_duplicate"] = skipped

    # Remove promoted items from queue.json once picked
    if promoted_used_ids:
        updated_queue = [r for r in queue if r.get("paper_id") not in set(promoted_used_ids)]
        write_json_atomic(Path("queue.json"), updated_queue)

    pick_lanes: dict[str, int] = {}
    for p in final_picks:
        pick_lanes[p.candidate.lane] = pick_lanes.get(p.candidate.lane, 0) + 1

    write_json_atomic(Path("gaps.json"), gaps)
    write_json_atomic(Path("runs") / f"{today_str}.log.json", run_log)
    _append_daily_stats(Path("stats.json"), today_str, len(created), pick_lanes)

    print(
        f"Expired {len(expired_issues)} issue(s). "
        f"Created {len(created)} pick issues (skipped {len(skipped)} duplicates). "
        f"Gaps searched: {gather_res.gaps_searched}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
