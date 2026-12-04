"""Milestone F1 dry-run: verify starter sources, discover feeds/sitemaps, print report (B12)."""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from scrip.config import load_profile, load_sources
from scrip.models import Item
from scrip.sources.feeds import discover_feed_url, fetch_source_feed
from scrip.sources.http import FetchError, PoliteHttpClient


def _evaluate_verdict(
    *,
    feed_url: str | None,
    status_code: int | None,
    entries_parsed: int,
    newest_date: str | None,
    declared_language: str | None,
    error: str | None,
    today_dt: datetime,
) -> str:
    if not feed_url:
        return "disabled: no feed found"
    if error:
        return f"disabled: {error}"
    if status_code != 200:
        return f"disabled: HTTP {status_code}"
    if declared_language and not declared_language.lower().startswith("en"):
        return f"disabled: non-English ({declared_language})"
    if entries_parsed < 5:
        return f"disabled: only {entries_parsed} entries (<5)"
    if not newest_date:
        return "disabled: no dated entries"
    try:
        newest_dt = datetime.strptime(newest_date, "%Y-%m-%d").replace(tzinfo=UTC)
        age_days = (today_dt - newest_dt).days
        if age_days > 60:
            return f"disabled: stale ({age_days}d > 60d)"
    except ValueError:
        return f"disabled: invalid date {newest_date}"
    return "enabled"


def run_source_dry_run(
    profile_path: str | Path = "profile.yaml",
    sources_path: str | Path = "sources.yaml",
    *,
    http: PoliteHttpClient | None = None,
    now: datetime | None = None,
    write_report_path: str | Path | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Verify all sources in sources.yaml without mutating any state file (B12)."""
    profile = load_profile(profile_path)
    sources = load_sources(sources_path, allowed_topics=profile.topics)
    client = http or PoliteHttpClient(
        profile.owner_github_username,
        timeout_seconds=profile.limits.fetch_timeout_seconds,
    )

    tz = ZoneInfo(profile.timezone)
    ref_now = (now or datetime.now(UTC)).astimezone(tz)
    today_utc = datetime.strptime(ref_now.strftime("%Y-%m-%d"), "%Y-%m-%d").replace(tzinfo=UTC)

    rows: list[str] = [
        "| id | URL tried | HTTP status | content type | entries parsed | newest date "
        "| has full content | median excerpt length | declared language | sitemap URL found "
        "| verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    sample_titles: dict[str, list[str]] = {}
    all_items: list[Item] = []

    for src in sources:
        sitemap_url = client.discover_sitemap(src.homepage)
        feed_url = src.feed_url
        discovery_error: str | None = None

        if not feed_url:
            try:
                feed_url = discover_feed_url(client, src)
            except FetchError as exc:
                discovery_error = str(exc)[:120]

        if not feed_url:
            verdict = (
                f"disabled: discovery failed ({discovery_error})"
                if discovery_error
                else "disabled: no feed found"
            )
            rows.append(
                f"| {src.id} | {src.homepage} | - | - | 0 | - | no | 0 | - "
                f"| {sitemap_url or 'none'} | {verdict} |"
            )
            continue

        outcome = fetch_source_feed(
            client,
            src,
            timezone=profile.timezone,
            max_excerpt_chars=profile.max_excerpt_chars,
            max_items=profile.limits.max_items_per_feed,
            feed_url_override=feed_url,
        )

        parsed = outcome.parse_result
        items = parsed.items if parsed else []
        entries_parsed = parsed.entries_parsed if parsed else 0
        dated = [it.published for it in items if it.published]
        newest_date = max(dated) if dated else None
        has_full = "yes" if (parsed and parsed.has_full_content) else "no"
        median_len = int(statistics.median([len(it.excerpt) for it in items])) if items else 0
        decl_lang = (parsed.declared_language if parsed else None) or "-"

        verdict = _evaluate_verdict(
            feed_url=feed_url,
            status_code=outcome.status_code,
            entries_parsed=entries_parsed,
            newest_date=newest_date,
            declared_language=parsed.declared_language if parsed else None,
            error=outcome.error,
            today_dt=today_utc,
        )

        ctype_short = outcome.content_type.split(";", 1)[0].strip() or "-"
        status_str = str(outcome.status_code) if outcome.status_code is not None else "ERR"
        rows.append(
            f"| {src.id} | {feed_url} | {status_str} | {ctype_short} | {entries_parsed} "
            f"| {newest_date or '-'} | {has_full} | {median_len} | {decl_lang} "
            f"| {sitemap_url or 'none'} | {verdict} |"
        )

        if verdict == "enabled":
            sample_titles[src.id] = [it.title for it in items[:3]]
            filtered = _filter_basic(items, profile.blocked_domains, profile.blocked_keywords)
            all_items.extend(filtered)

    report_lines = list(rows)
    if sample_titles:
        report_lines.append("")
        report_lines.append("### First 3 titles per enabled source")
        for sid, titles in sample_titles.items():
            report_lines.append(f"- **{sid}**:")
            for t in titles:
                report_lines.append(f"  - {t}")

    report_md = "\n".join(report_lines) + "\n"
    if write_report_path is not None:
        out_path = Path(write_report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("# Scrip Source Report\n\n" + report_md, encoding="utf-8")

    seen_ids: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for it in all_items:
        if it.item_id in seen_ids:
            continue
        seen_ids.add(it.item_id)
        candidates.append(it.to_dict())

    return report_md, candidates


def _filter_basic(
    items: list[Item], blocked_domains: list[str], blocked_keywords: list[str]
) -> list[Item]:
    bd = {d.lower().removeprefix("www.") for d in blocked_domains}
    bk = [k.lower() for k in blocked_keywords]
    kept: list[Item] = []
    for it in items:
        if any(d in it.url.lower() for d in bd):
            continue
        haystack = f"{it.title} {it.excerpt}".lower()
        if any(kw in haystack for kw in bk):
            continue
        kept.append(it)
    return kept


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scrip F1 source verification dry run")
    parser.add_argument("--profile", default="profile.yaml")
    parser.add_argument("--sources", default="sources.yaml")
    parser.add_argument("--write-report", default=None)
    args = parser.parse_args(argv)

    report_md, candidates = run_source_dry_run(
        args.profile, args.sources, write_report_path=args.write_report
    )
    print("=== SCRIP SOURCE REPORT START ===")
    print(report_md, end="")
    print("=== SCRIP SOURCE REPORT END ===")
    print("=== SCRIP DRY-RUN CANDIDATES START ===")
    print(json.dumps(candidates, indent=2, ensure_ascii=False))
    print("=== SCRIP DRY-RUN CANDIDATES END ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
