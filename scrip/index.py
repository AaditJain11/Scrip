"""Weekly archive index builder and auto-disabled source recovery (PRD B6.3, B7.2, R12)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from scrip.config import SourceConfig, load_profile, load_sources
from scrip.issues import GitHubClient
from scrip.models import Item
from scrip.source_health import record_source_failure, record_source_success
from scrip.sources.feeds import fetch_source_feed
from scrip.sources.http import FetchError, PoliteHttpClient, RobotsDisallowedError
from scrip.sources.sitemap import fetch_page_metadata, fetch_sitemap_entries
from scrip.store import read_json, write_json_atomic
from scrip.urls import canonicalize_url

logger = logging.getLogger(__name__)


def load_source_index_rows(index_path: Path) -> list[dict[str, Any]]:
    """Read an existing index/<source_id>.jsonl file, skipping malformed lines."""
    if not index_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(index_path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and obj.get("item_id") and obj.get("url"):
                rows.append(obj)
        except json.JSONDecodeError:
            logger.warning("Skipping malformed JSONL line %d in %s", line_no, index_path.name)
    return rows


def write_source_index_rows(index_path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically write index/<source_id>.jsonl with exact B6.3 keys."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for r in rows:
        ordered = {
            "url": r["url"],
            "title": r["title"],
            "published": r.get("published"),
            "description": r.get("description") or "",
            "source_id": r["source_id"],
            "item_id": r["item_id"],
        }
        lines.append(json.dumps(ordered, ensure_ascii=False))
    payload = ("\n".join(lines) + "\n") if lines else ""
    fd, tmp_name = tempfile.mkstemp(prefix=".idx_", suffix=".tmp", dir=str(index_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, index_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def load_archive_index(root: str | Path, sources: list[SourceConfig]) -> list[Item]:
    """Load index rows ONLY for enabled sources with archive.enabled == True."""
    index_dir = Path(root) / "index"
    if not index_dir.exists():
        return []
    items: list[Item] = []
    for src in sources:
        if not src.enabled or not src.archive.enabled:
            continue
        idx_path = index_dir / f"{src.id}.jsonl"
        for row in load_source_index_rows(idx_path):
            items.append(
                Item(
                    item_id=str(row["item_id"]),
                    url=str(row["url"]),
                    title=str(row.get("title") or ""),
                    source_id=src.id,
                    published=row.get("published"),
                    excerpt=str(row.get("description") or ""),
                    kind=src.default_kind,
                    region=src.region,
                    tier=src.tier,
                    access=src.access,
                    lane="archive",
                    source_name=src.name,
                )
            )
    return items


def _total_index_bytes(index_dir: Path, exclude_name: str | None = None) -> int:
    if not index_dir.exists():
        return 0
    total = 0
    for p in index_dir.glob("*.jsonl"):
        if exclude_name and p.name == exclude_name:
            continue
        total += p.stat().st_size
    return total


def _serialize_row_bytes(row: dict[str, Any]) -> int:
    ordered = {
        "url": row["url"],
        "title": row["title"],
        "published": row.get("published"),
        "description": row.get("description") or "",
        "source_id": row["source_id"],
        "item_id": row["item_id"],
    }
    return len((json.dumps(ordered, ensure_ascii=False) + "\n").encode("utf-8"))


def run_index(
    root: str | Path = ".",
    *,
    dry_run: bool = False,
    http_client: PoliteHttpClient | None = None,
    gh_client: GitHubClient | None = None,
    now: datetime | None = None,
) -> tuple[dict[str, Any], int]:
    """Execute weekly archive index build and auto-disabled source recovery retry."""
    base = Path(root)
    profile = load_profile(base / "profile.yaml")
    sources = load_sources(base / "sources.yaml", allowed_topics=profile.topics)

    tz = ZoneInfo(profile.timezone)
    ref_now = (now or datetime.now(UTC)).astimezone(tz)
    today_str = ref_now.strftime("%Y-%m-%d")
    now_iso = ref_now.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    source_state: dict[str, Any] = read_json(base / "source_state.json", default={})
    http = http_client or PoliteHttpClient(
        profile.owner_github_username,
        timeout_seconds=profile.limits.fetch_timeout_seconds,
    )
    gh = gh_client
    if gh is None and not dry_run:
        gh_token = os.environ.get("GITHUB_TOKEN") or ""
        gh_repo = os.environ.get("GITHUB_REPOSITORY") or ""
        if gh_token and gh_repo:
            gh = GitHubClient(repo=gh_repo, token=gh_token)

    warnings: list[str] = []
    retried_sources: list[dict[str, Any]] = []
    state_changed = False

    # B7.2: one recovery fetch attempt per auto-disabled source
    for src in sources:
        st = source_state.get(src.id) or {}
        if not src.enabled or not st.get("auto_disabled") or not src.feed_url:
            continue
        outcome = fetch_source_feed(
            http,
            src,
            etag=st.get("etag"),
            last_modified=st.get("last_modified"),
            timezone=profile.timezone,
            max_excerpt_chars=profile.max_excerpt_chars,
            max_items=profile.limits.max_items_per_feed,
        )
        if not outcome.error:
            def _close_issue(num: int, comment: str) -> None:
                if gh is not None and not dry_run:
                    gh.comment_issue(num, comment)
                    gh.close_issue(num)

            record_source_success(
                source_state,
                src,
                now_iso=now_iso,
                etag=outcome.etag,
                last_modified=outcome.last_modified,
                close_issue_fn=_close_issue if (gh is not None and not dry_run) else None,
            )
            retried_sources.append({"id": src.id, "status": "recovered"})
        else:
            record_source_failure(
                source_state,
                src,
                error=outcome.error or "unknown error",
                today_str=today_str,
                failure_limit=profile.limits.source_failure_limit,
            )
            retried_sources.append(
                {"id": src.id, "status": "still_failing", "error": outcome.error}
            )
        state_changed = True

    if state_changed and not dry_run:
        write_json_atomic(base / "source_state.json", source_state)

    # FR-IDX-1/2 + D4 + R12: incremental sitemap indexing
    index_dir = base / "index"
    cap_per_source = profile.limits.index_cap_per_source
    cap_total_bytes = profile.limits.index_cap_total_mb * 1024 * 1024
    sources_indexed: list[dict[str, Any]] = []

    for src in sources:
        if not src.enabled or not src.archive.enabled:
            continue
        if src.archive.type == "archive_page":
            msg = f"archive_page_unsupported:{src.id}"
            logger.warning(msg)
            warnings.append(msg)
            sources_indexed.append({"id": src.id, "status": "skipped_archive_page", "added": 0})
            continue
        if src.archive.type != "sitemap" or not src.archive.url:
            sources_indexed.append({"id": src.id, "status": "no_sitemap", "added": 0})
            continue

        idx_path = index_dir / f"{src.id}.jsonl"
        existing_rows = load_source_index_rows(idx_path)
        existing_ids = {str(r["item_id"]) for r in existing_rows}
        other_bytes = _total_index_bytes(index_dir, exclude_name=idx_path.name)
        current_bytes = sum(_serialize_row_bytes(r) for r in existing_rows)

        entries, sm_warnings = fetch_sitemap_entries(
            http, src.archive.url, max_entries=cap_per_source
        )
        warnings.extend(sm_warnings)

        added = 0
        for ent in entries:
            if len(existing_rows) >= cap_per_source:
                break
            try:
                display_url, item_id = canonicalize_url(ent.url)
            except ValueError:
                continue
            if item_id in existing_ids:
                continue

            try:
                meta = fetch_page_metadata(
                    http, display_url, max_excerpt_chars=profile.max_excerpt_chars
                )
            except RobotsDisallowedError as exc:
                warnings.append(f"page_robots_disallowed:{src.id}:{str(exc)[:80]}")
                continue
            except FetchError as exc:
                warnings.append(f"page_fetch_failed:{src.id}:{str(exc)[:80]}")
                continue

            if not meta.title:
                warnings.append(f"page_no_title:{src.id}:{display_url}")
                continue

            row = {
                "url": display_url,
                "title": meta.title,
                "published": meta.published or ent.lastmod,
                "description": meta.description,
                "source_id": src.id,
                "item_id": item_id,
            }
            row_bytes = _serialize_row_bytes(row)
            if other_bytes + current_bytes + row_bytes > cap_total_bytes:
                msg = f"index_total_cap_reached:{profile.limits.index_cap_total_mb}MB"
                logger.warning(msg)
                warnings.append(msg)
                break

            existing_rows.append(row)
            existing_ids.add(item_id)
            current_bytes += row_bytes
            added += 1

        if added > 0 and not dry_run:
            write_source_index_rows(idx_path, existing_rows)

        sources_indexed.append(
            {
                "id": src.id,
                "status": "ok",
                "total_rows": len(existing_rows),
                "added": added,
            }
        )

    summary = {
        "date": today_str,
        "sources_indexed": sources_indexed,
        "auto_disabled_retried": retried_sources,
        "total_index_bytes": _total_index_bytes(index_dir),
        "warnings": warnings,
    }
    return summary, 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scrip weekly archive indexer")
    parser.add_argument("--root", default=".", help="Repository root directory")
    parser.add_argument("--dry-run", action="store_true", help="Run without writing files")
    args = parser.parse_args(argv)
    summary, code = run_index(root=args.root, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
