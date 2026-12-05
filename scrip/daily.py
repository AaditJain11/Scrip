"""Scrip daily pipeline — Milestone F3 live issues, stats, run log, and --dry-run (B13.2)."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from scrip.candidates import gather_f2_lanes, prefilter_candidates
from scrip.config import load_profile, load_sources
from scrip.expiry import expire_overdue_picks
from scrip.index import load_archive_index
from scrip.issues import (
    GitHubClient,
    create_pick_issues_idempotent,
    render_pick_issue_body,
)
from scrip.llm import GeminiClient, LLMModelUnavailableError
from scrip.notes import list_recent_note_titles
from scrip.ranker import Pick, classify_shortlist, rank_shortlist, select_picks
from scrip.source_health import (
    record_source_failure,
    record_source_success,
    report_all_feeds_failed,
)
from scrip.sources.arxiv import ArxivClient
from scrip.sources.http import PoliteHttpClient
from scrip.store import read_json, write_json_atomic
from scrip.threads import mark_stale_threads, retry_pending_extractions
from scrip.topics import (
    clean_expired_steering,
    compute_region_share_7d,
    compute_topic_need,
    primary_topic,
)


def _increment_stats_for_picks(
    stats: dict[str, Any],
    today_str: str,
    created_picks: list[Pick],
) -> None:
    """Increment stats.json counters for newly created pick issues (B6.3, B13.2 step 10)."""
    if not created_picks:
        return
    days = stats.setdefault("days", {})
    day = days.setdefault(
        today_str,
        {
            "picks": 0,
            "notes": 0,
            "expired": 0,
            "skipped": 0,
            "by_region": {"india": 0, "global": 0},
            "by_topic": {},
            "by_lane": {},
            "by_kind": {},
        },
    )
    by_region = day.setdefault("by_region", {"india": 0, "global": 0})
    by_topic = day.setdefault("by_topic", {})
    by_lane = day.setdefault("by_lane", {})
    by_kind = day.setdefault("by_kind", {})

    for pick in created_picks:
        it = pick.item
        day["picks"] = int(day.get("picks", 0)) + 1
        by_region[it.region] = int(by_region.get(it.region, 0)) + 1
        pt = primary_topic(it.topics)
        if pt:
            by_topic[pt] = int(by_topic.get(pt, 0)) + 1
        by_lane[it.lane] = int(by_lane.get(it.lane, 0)) + 1
        by_kind[it.kind] = int(by_kind.get(it.kind, 0)) + 1


def _resolve_trigger() -> str:
    """R38: GITHUB_EVENT_NAME (schedule, workflow_dispatch) or 'local' when unset."""
    raw = (os.environ.get("GITHUB_EVENT_NAME") or "").strip()
    return raw or "local"


def _open_scrip_error_once(gh_client: GitHubClient, today_str: str) -> int | None:
    """Open [scrip-error] all sources failed on <date> at most once per date (R6)."""
    title = f"[scrip-error] all sources failed on {today_str}"
    existing = gh_client.list_scrip_issues(state="all", per_page=50, label="scrip-error")
    for iss in existing:
        if iss.get("title") == title:
            return int(iss["number"])

    def _open(t: str, b: str, labels: list[str]) -> int:
        res = gh_client.create_issue(title=t, body=b, labels=labels)
        return int(res["number"])

    return report_all_feeds_failed(today_str, open_issue_fn=_open)


def run_daily(
    *,
    root: str | Path = ".",
    dry_run: bool = False,
    now: datetime | None = None,
    llm_client: GeminiClient | None = None,
    http_client: PoliteHttpClient | None = None,
    arxiv_client: ArxivClient | None = None,
    gh_client: GitHubClient | None = None,
) -> tuple[dict[str, Any], int]:
    """Run B13.2 steps 1-3 and 7-11 (dry-run stops at step 9 with zero side effects)."""
    started_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    base = Path(root)

    # Step 1: Load & validate config
    profile = load_profile(base / "profile.yaml")
    sources = load_sources(base / "sources.yaml", allowed_topics=profile.topics)

    tz = ZoneInfo(profile.timezone)
    ref_now = (now or datetime.now(UTC)).astimezone(tz)
    today_str = ref_now.strftime("%Y-%m-%d")
    today_date = date.fromisoformat(today_str)

    # Step 2: Clean expired steering entries
    steering = clean_expired_steering(
        read_json(base / "steering.json", default={"more": {}, "mute": {}}),
        today_str,
    )
    seen = read_json(base / "seen.json", default={})
    queue = read_json(base / "queue.json", default=[])
    stats = read_json(base / "stats.json", default={"days": {}})
    topics_cache = read_json(base / "topics.json", default={})
    source_state = read_json(base / "source_state.json", default={})
    threads = read_json(base / "threads.json", default=[])
    open_threads = [t for t in threads if t.get("status") in ("open", "stale")]
    recent_note_titles = list_recent_note_titles(base / "notes", limit=5)

    warnings: list[str] = []

    # Step 3: Verify Gemini models
    llm: GeminiClient | None = llm_client or GeminiClient(
        api_key=os.environ.get("GEMINI_API_KEY"),
        config=profile.llm,
    )
    llm_degraded = False
    try:
        llm.verify_models()
    except LLMModelUnavailableError as exc:
        llm_degraded = True
        llm = None
        warnings.append(f"verify_models_degraded: {str(exc)[:160]}")

    # Build GitHub client for live runs
    gh = gh_client
    if not dry_run and gh is None:
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
        if not token or not repo:
            raise RuntimeError("GITHUB_TOKEN and GITHUB_REPOSITORY are required for live runs")
        gh = GitHubClient(repo=repo, token=token)

    # Step 4 (R23): Expire overdue unread pick issues before fetching/selecting
    if not dry_run and gh is not None:
        exp_res = expire_overdue_picks(
            profile, gh, today=today_date, repo_root=base, dry_run=False
        )
        if exp_res.expired_issues:
            seen = read_json(base / "seen.json", default={})
            stats = read_json(base / "stats.json", default={"days": {}})

    # Step 5: Retry pending thread extractions (notes with threads_pending_extraction: true)
    if not dry_run and llm is not None:
        retried = retry_pending_extractions(
            notes_dir=base / "notes",
            threads_path=base / "threads.json",
            llm_client=llm,
            today=today_date,
        )
        if retried:
            threads = read_json(base / "threads.json", default=[])

    # Step 6: Mark open threads older than stale_days as stale
    if not dry_run:
        before_stale = json.dumps(threads, sort_keys=True)
        mark_stale_threads(threads, today_date, stale_days=profile.limits.stale_days)
        if json.dumps(threads, sort_keys=True) != before_stale:
            write_json_atomic(base / "threads.json", threads)
    open_threads = [t for t in threads if t.get("status") in ("open", "stale")]

    topic_need = compute_topic_need(
        stats,
        profile.topics,
        steering,
        today_str,
        topic_window_days=profile.limits.topic_window_days,
    )
    index_items = load_archive_index(base, sources)

    # Step 7: Fetch feeds + arXiv research lane + thread/archive lanes
    gather = gather_f2_lanes(
        profile,
        sources,
        source_state=source_state,
        seen=seen,
        queue=queue,
        steering=steering,
        today_str=today_str,
        threads=threads,
        index_items=index_items,
        topic_need=topic_need,
        http=http_client,
        arxiv_client=arxiv_client,
        now=ref_now.astimezone(UTC),
        dry_run=dry_run,
    )
    warnings.extend(gather.warnings)

    # R44 + B7.2: update source_state.json, open health issue once at limit, close on recovery
    if not dry_run and gather.source_outcomes:
        now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

        def _open_health_issue(title: str, body: str, labels: list[str]) -> int:
            if gh is None:
                return 0
            gh.ensure_labels(labels)
            created = gh.create_issue(title, body, labels)
            return int(created.get("number") or 0)

        def _close_health_issue(issue_num: int, comment: str) -> None:
            if gh is None:
                return
            gh.add_comment(issue_num, comment)
            gh.close_issue(issue_num)

        for src_cfg, outcome in gather.source_outcomes:
            if not outcome.error:
                record_source_success(
                    source_state,
                    src_cfg,
                    now_iso=now_iso,
                    etag=outcome.etag,
                    last_modified=outcome.last_modified,
                    close_issue_fn=_close_health_issue if gh is not None else None,
                )
            else:
                record_source_failure(
                    source_state,
                    src_cfg,
                    error=outcome.error,
                    failure_limit=profile.limits.source_failure_limit,
                    date_str=today_str,
                    open_issue_fn=_open_health_issue if gh is not None else None,
                )
        write_json_atomic(base / "source_state.json", source_state)

    # R6: If every enabled feed failed, open one [scrip-error] issue;
    # continue if arXiv returned candidates, else exit with failure and no picks.
    if gather.all_feeds_failed:
        if not dry_run and gh is not None:
            _open_scrip_error_once(gh, today_str)
        if not gather.lanes.get("research"):
            finished_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            run_log = {
                "date": today_str,
                "trigger": _resolve_trigger(),
                "started_at": started_at,
                "finished_at": finished_at,
                "sources": gather.source_logs,
                "lane_counts": {k: len(v) for k, v in gather.lanes.items()},
                "prefilter_count": 0,
                "llm_calls": llm.calls_used if llm is not None else 0,
                "llm_degraded": llm_degraded,
                "picks": [],
                "region_share_7d": compute_region_share_7d(
                    stats, today_str, region_window_days=profile.limits.region_window_days
                ),
                "topic_need": compute_topic_need(
                    stats,
                    profile.topics,
                    steering,
                    today_str,
                    topic_window_days=profile.limits.topic_window_days,
                ),
                "thread_deep_skipped_low_score": False,
                "warnings": warnings,
            }
            if not dry_run:
                write_json_atomic(base / "runs" / f"{today_str}.log.json", run_log)
            return run_log, 1

    # Step 8: Pre-filter
    region_share_7d = compute_region_share_7d(
        stats,
        today_str,
        region_window_days=profile.limits.region_window_days,
    )
    shortlist, pre_scores = prefilter_candidates(
        gather.lanes,
        profile,
        today_str=today_str,
        topic_need=topic_need,
        thread_scores=gather.thread_scores,
        thread_types=gather.thread_types,
    )

    # Step 9: Classify, rank, select
    updated_cache, cls_warnings = classify_shortlist(
        shortlist,
        profile,
        sources,
        llm=llm,
        topics_cache=topics_cache,
        today_str=today_str,
    )
    warnings.extend(cls_warnings)

    scores, rank_degraded, rank_warnings = rank_shortlist(
        shortlist,
        pre_scores,
        profile,
        llm=llm,
        topic_need=topic_need,
        open_threads=open_threads,
        recent_note_titles=recent_note_titles,
    )
    llm_degraded = llm_degraded or rank_degraded
    warnings.extend(rank_warnings)

    promoted = [q for q in queue if q.get("promote") in ("deep", "skim")]
    sel = select_picks(
        shortlist,
        scores,
        profile,
        topic_need=topic_need,
        region_share_7d=region_share_7d,
        today_str=today_str,
        open_threads=open_threads,
        promoted_entries=promoted,
        llm_degraded=llm_degraded,
    )
    warnings.extend(sel.warnings)

    if dry_run:
        preview = (
            render_pick_issue_body(
                sel.picks[0],
                pick_date=today_date,
                profile=profile,
                llm_degraded=llm_degraded,
                open_threads=open_threads,
                recent_note_titles=recent_note_titles,
            )
            if sel.picks
            else "(no picks selected)"
        )
        return (
            {
                "date": today_str,
                "trigger": _resolve_trigger(),
                "lane_counts": {k: len(v) for k, v in gather.lanes.items()},
                "threads_searched": gather.thread_debug,
                "prefilter_count": len(shortlist),
                "llm_calls": llm.calls_used if llm is not None else 0,
                "llm_degraded": llm_degraded,
                "region_share_7d": region_share_7d,
                "thread_deep_skipped_low_score": sel.thread_deep_skipped_low_score,
                "warnings": warnings,
                "picks": [
                    {
                        "role": p.role,
                        "item_id": p.item.item_id,
                        "title": p.item.title,
                        "url": p.item.url,
                        "source_id": p.item.source_id,
                        "kind": p.item.kind,
                        "region": p.item.region,
                        "tier": p.item.tier,
                        "lane": p.item.lane,
                        "topics": p.item.topics,
                        "score": round(p.score, 4),
                        "adj_score": round(p.adj_score, 4),
                        "is_wildcard": p.is_wildcard,
                        "why_picked": p.why_picked,
                        "reason": p.reason,
                    }
                    for p in sel.picks
                ],
                "issue_preview": preview,
            },
            0,
        )

    # Step 10: Create issues idempotently + update stats & state atomically
    assert gh is not None
    created_pairs, skipped_ids = create_pick_issues_idempotent(
        sel.picks,
        pick_date=today_date,
        profile=profile,
        gh_client=gh,
        llm_degraded=llm_degraded,
        open_threads=open_threads,
        recent_note_titles=recent_note_titles,
    )
    if skipped_ids:
        warnings.append(f"idempotent_skipped:{len(skipped_ids)}")

    created_picks = [p for p, _ in created_pairs]
    _increment_stats_for_picks(stats, today_str, created_picks)

    created_promoted_ids = {p.item.item_id for p in created_picks if p.is_promoted}
    if created_promoted_ids:
        queue = [q for q in queue if str(q.get("item_id", "")) not in created_promoted_ids]

    threads_by_id = {str(t.get("id") or ""): t for t in threads}
    threads_modified = bool(gather.threads_searched)
    for pick in created_picks:
        trig = pick.item.triggered_by
        if pick.item.lane == "thread" and trig and trig in threads_by_id:
            pt_list = threads_by_id[trig].setdefault("picks_triggered", [])
            if pick.item.item_id not in pt_list:
                pt_list.append(pick.item.item_id)
                threads_modified = True
    if threads_modified:
        write_json_atomic(base / "threads.json", threads)

    write_json_atomic(base / "steering.json", steering)
    write_json_atomic(base / "topics.json", updated_cache)
    write_json_atomic(base / "stats.json", stats)
    write_json_atomic(base / "queue.json", queue)

    # Step 11: Write runs/<date>.log.json (exact B6.3 schema)
    finished_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_log = {
        "date": today_str,
        "trigger": _resolve_trigger(),
        "started_at": started_at,
        "finished_at": finished_at,
        "sources": gather.source_logs,
        "lane_counts": {k: len(v) for k, v in gather.lanes.items()},
        "threads_searched": gather.threads_searched,
        "prefilter_count": len(shortlist),
        "llm_calls": llm.calls_used if llm is not None else 0,
        "llm_degraded": llm_degraded,
        "picks": [
            {
                "item_id": p.item.item_id,
                "role": p.role,
                "lane": p.item.lane,
                "source_id": p.item.source_id,
                "region": p.item.region,
                "topics": p.item.topics,
                "why_picked": p.why_picked,
            }
            for p in created_picks
        ],
        "region_share_7d": region_share_7d,
        "topic_need": topic_need,
        "thread_deep_skipped_low_score": sel.thread_deep_skipped_low_score,
        "warnings": warnings,
    }
    write_json_atomic(base / "runs" / f"{today_str}.log.json", run_log)
    return run_log, 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scrip daily reading pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Run steps 1-9 without side effects")
    parser.add_argument("--root", default=".", help="Repository root directory")
    args = parser.parse_args(argv)

    result, code = run_daily(root=args.root, dry_run=args.dry_run)
    if args.dry_run:
        summary = {k: v for k, v in result.items() if k != "issue_preview"}
        print("=== SCRIP DAILY DRY-RUN START ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print("")
        print("--- ISSUE BODY PREVIEW (PICK 1) ---")
        print(result["issue_preview"])
        print("=== SCRIP DAILY DRY-RUN END ===")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
