"""Scrip daily pipeline — Milestone F2 implements --dry-run (B13.2 steps 1 to 9)."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from scrip.candidates import gather_f2_lanes, prefilter_candidates
from scrip.config import ProfileConfig, load_profile, load_sources
from scrip.llm import GeminiClient, LLMModelUnavailableError
from scrip.ranker import Pick, classify_shortlist, rank_shortlist, select_picks
from scrip.store import read_json
from scrip.topics import clean_expired_steering, compute_region_share_7d, compute_topic_need


def render_issue_preview(
    pick: Pick,
    profile: ProfileConfig,
    *,
    today_str: str,
    llm_degraded: bool,
    open_threads: list[dict[str, Any]],
    recent_note_titles: list[str],
) -> str:
    """Render a B11.1 + B11.4 issue body preview (no GitHub API calls)."""
    it = pick.item
    exp_days = (
        profile.daily.deep_expiry_days if pick.role == "deep" else profile.daily.skim_expiry_days
    )
    today_dt = datetime.strptime(today_str, "%Y-%m-%d").replace(tzinfo=UTC)
    expires_on = (today_dt + timedelta(days=exp_days)).strftime("%Y-%m-%d")

    reading_str = f"{it.reading_minutes} min" if it.reading_minutes is not None else "unknown"
    topics_str = ", ".join(it.topics) if it.topics else "none"
    sname = it.source_name or it.source_id

    lines = [
        f"**Source:** {sname} · **Published:** {it.published or 'unknown'} "
        f"· **Kind:** {it.kind} · **Region:** {it.region} · **Tier:** {it.tier}",
        f"**Access:** {it.access} · **Reading time:** {reading_str} · **Topics:** {topics_str}",
        "",
        f"**Read:** {it.url}",
        "",
        f"> {it.excerpt}",
    ]
    if it.access == "unknown":
        lines.append("_Access not verified._")
    if it.tier == "experimental":
        lines.append("_Experimental source: treat with care._")
    if it.thin_excerpt:
        lines.append("_Short excerpt: the source gave little text._")

    lines.append("")
    lines.append(f"**Why picked:** {pick.why_picked}")
    if not llm_degraded and pick.reason:
        lines.append(f"**Why it may interest you:** {pick.reason}")

    lines.append("")
    lines.append("**Related open threads:**")
    if it.triggered_by:
        th_map = {str(t.get("id", "")): t for t in open_threads}
        concept = (th_map.get(it.triggered_by) or {}).get("concept", "")
        lines.append(f"- {it.triggered_by}: {concept}")
    else:
        lines.append("None")

    threads_hdr = (
        ", ".join(f"{t.get('id')}: {t.get('concept')}" for t in open_threads[:5])
        if open_threads
        else "none"
    )
    notes_hdr = "; ".join(recent_note_titles[:5]) if recent_note_titles else "none"
    header = (
        f"Title: {it.title}\n"
        f"Source: {sname}\n"
        f"Link: {it.url}\n"
        f"Excerpt: {it.excerpt}\n"
        f"Why Scrip picked it: {pick.why_picked}\n"
        f"My open threads: {threads_hdr}\n"
        f"What I read recently: {notes_hdr}"
    )
    footer = (
        "Explain mechanisms and context. Do not recommend buying or selling anything "
        "and do not give investment advice. Do not restate the excerpt back to me."
    )
    stances = [
        (
            "Explain my gap",
            "Explain, for someone who follows markets casually but is not a professional, "
            "the concepts in my open threads that this piece touches. Start from the mechanism. "
            "Then ask me 3 questions to check I understood.",
        ),
        (
            "Challenge my understanding",
            "Ask me to explain this piece back in my own words, one question at a time. "
            "After each answer, say what is missing or wrong, then ask the next question. "
            "Stop after 5 questions.",
        ),
        (
            "Connect to my past notes",
            "Relate this piece to the note titles above: what does it confirm, contradict or "
            "extend? Name the specific earlier piece. If none relates, say so.",
        ),
    ]
    lines.append("")
    lines.append("<details><summary>Chat prompt (paste into your LLM)</summary>")
    lines.append("")
    for label, stance_text in stances:
        lines.append(f"**{label}**")
        lines.append("```")
        lines.append(header)
        lines.append("")
        lines.append(stance_text)
        lines.append("")
        lines.append(footer)
        lines.append("```")
        lines.append("")
    lines.append("</details>")
    lines.append("")
    lines.append("---")
    lines.append("Reply with a comment in this shape, or reply `skip`, `later` or `no gaps`:")
    lines.append("")
    lines.append("## Understood")
    lines.append("...")
    lines.append("")
    lines.append("## Gaps")
    lines.append("- ...")
    lines.append("")
    lines.append("_For learning only; not investment advice. Content belongs to its publisher._")

    meta = {
        "item_id": it.item_id,
        "title": it.title,
        "url": it.url,
        "source_id": it.source_id,
        "source_name": sname,
        "kind": it.kind,
        "region": it.region,
        "tier": it.tier,
        "access": it.access,
        "topics": it.topics,
        "lane": it.lane,
        "role": pick.role,
        "pick_date": today_str,
        "expires_on": expires_on,
        "thread_ids": [it.triggered_by] if it.triggered_by else [],
        "why_picked": pick.why_picked,
        "excerpt": it.excerpt,
    }
    lines.append(f"<!-- scrip:meta {json.dumps(meta, ensure_ascii=False)} -->")
    return "\n".join(lines)


def run_daily_dry_run(
    *,
    root: str | Path = ".",
    now: datetime | None = None,
    llm_client: GeminiClient | None = None,
) -> dict[str, Any]:
    """Execute B13.2 steps 1–9 in dry-run mode (creates no issues, writes no files)."""
    base = Path(root)
    profile = load_profile(base / "profile.yaml")
    sources = load_sources(base / "sources.yaml", allowed_topics=profile.topics)

    tz = ZoneInfo(profile.timezone)
    ref_now = (now or datetime.now(UTC)).astimezone(tz)
    today_str = ref_now.strftime("%Y-%m-%d")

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

    warnings: list[str] = []
    llm = llm_client or GeminiClient(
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

    gather = gather_f2_lanes(
        profile,
        sources,
        source_state=source_state,
        seen=seen,
        queue=queue,
        steering=steering,
        today_str=today_str,
        now=ref_now.astimezone(UTC),
    )
    warnings.extend(gather.warnings)

    topic_need = compute_topic_need(
        stats,
        profile.topics,
        steering,
        today_str,
        topic_window_days=profile.limits.topic_window_days,
    )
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
    )

    _, cls_warnings = classify_shortlist(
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
        recent_note_titles=[],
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

    preview = (
        render_issue_preview(
            sel.picks[0],
            profile,
            today_str=today_str,
            llm_degraded=llm_degraded,
            open_threads=open_threads,
            recent_note_titles=[],
        )
        if sel.picks
        else "(no picks selected)"
    )

    return {
        "date": today_str,
        "lane_counts": {k: len(v) for k, v in gather.lanes.items()},
        "prefilter_count": len(shortlist),
        "llm_calls": llm.calls_used if llm is not None else 0,
        "llm_degraded": llm_degraded,
        "region_share_7d": region_share_7d,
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
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scrip daily reading pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Run steps 1-9 without side effects")
    parser.add_argument("--root", default=".", help="Repository root directory")
    args = parser.parse_args(argv)

    if not args.dry_run:
        print("Live daily issue creation is scheduled for Milestone F3. Use --dry-run in F2.")
        return 1

    res = run_daily_dry_run(root=args.root)
    summary = {k: v for k, v in res.items() if k != "issue_preview"}
    print("=== SCRIP DAILY DRY-RUN START ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("")
    print("--- ISSUE BODY PREVIEW (PICK 1) ---")
    print(res["issue_preview"])
    print("=== SCRIP DAILY DRY-RUN END ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
