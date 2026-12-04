"""Expiry job for unread pick issues (PRD B13.2 step 4, R23)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from scrip.config import ProfileConfig
from scrip.issues import GitHubClient, parse_issue_metadata
from scrip.notes import find_existing_note
from scrip.store import read_json, write_json_atomic


@dataclass
class ExpiryResult:
    expired_issues: list[int] = field(default_factory=list)
    expired_item_ids: list[str] = field(default_factory=list)
    skipped_issues: list[int] = field(default_factory=list)


def _increment_expired_stat(stats_path: Path, today_str: str, count: int) -> None:
    if count <= 0:
        return
    stats = read_json(stats_path, default={"days": {}})
    if not isinstance(stats, dict):
        stats = {"days": {}}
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
    day["expired"] = int(day.get("expired", 0)) + count
    write_json_atomic(stats_path, stats)


def expire_overdue_picks(
    profile: ProfileConfig,
    gh_client: GitHubClient,
    *,
    today: date,
    repo_root: Path = Path("."),
    dry_run: bool = False,
) -> ExpiryResult:
    """Close open `pick` issues on or after meta `expires_on` with no saved note (B13.2 step 4)."""
    result = ExpiryResult()
    seen_path = repo_root / "seen.json"
    queue_path = repo_root / "queue.json"
    stats_path = repo_root / "stats.json"
    notes_dir = repo_root / "notes"
    today_str = today.isoformat()

    seen = read_json(seen_path, default={})
    if not isinstance(seen, dict):
        seen = {}
    queue = read_json(queue_path, default=[])
    queued_ids = {str(q.get("item_id", "")) for q in queue if isinstance(q, dict)}

    open_issues = gh_client.list_scrip_issues(state="open", per_page=100, label="scrip")
    seen_changed = False

    for issue in open_issues:
        issue_number = int(issue.get("number") or 0)
        labels = {
            str(lbl.get("name", ""))
            for lbl in (issue.get("labels") or [])
            if isinstance(lbl, dict)
        }
        if "pick" not in labels:
            continue
        if "queued" in labels or "expired" in labels:
            result.skipped_issues.append(issue_number)
            continue

        meta = parse_issue_metadata(str(issue.get("body") or ""))
        if not meta or not meta.get("item_id"):
            result.skipped_issues.append(issue_number)
            continue

        item_id = str(meta["item_id"])
        lane = str(meta.get("lane") or "")
        source_id = str(meta.get("source_id") or "")
        title = str(meta.get("title") or "")
        role = str(meta.get("role") or ("deep" if "deep" in labels else "skim")).lower()

        if find_existing_note(notes_dir, issue_number, item_id) is not None:
            result.skipped_issues.append(issue_number)
            continue
        if str((seen.get(item_id) or {}).get("status", "")) in ("read", "skipped"):
            result.skipped_issues.append(issue_number)
            continue
        if item_id in queued_ids:
            result.skipped_issues.append(issue_number)
            continue

        expires_raw = meta.get("expires_on")
        if expires_raw:
            try:
                expires_dt = date.fromisoformat(str(expires_raw)[:10])
            except ValueError:
                result.skipped_issues.append(issue_number)
                continue
        else:
            pick_raw = meta.get("pick_date")
            if not pick_raw:
                result.skipped_issues.append(issue_number)
                continue
            try:
                pick_dt = date.fromisoformat(str(pick_raw)[:10])
            except ValueError:
                result.skipped_issues.append(issue_number)
                continue
            exp_days = (
                profile.daily.deep_expiry_days
                if role == "deep"
                else profile.daily.skim_expiry_days
            )
            expires_dt = pick_dt + timedelta(days=exp_days)

        if today < expires_dt:
            result.skipped_issues.append(issue_number)
            continue

        if not dry_run:
            gh_client.add_labels(issue_number, ["expired"])
            gh_client.add_comment(issue_number, "Expired unread.")
            gh_client.close_issue(issue_number)

            if str((seen.get(item_id) or {}).get("status", "")) != "read":
                seen[item_id] = {
                    "status": "expired",
                    "date": today_str,
                    "lane": lane,
                    "source_id": source_id,
                    "title": title,
                }
                seen_changed = True

        result.expired_issues.append(issue_number)
        result.expired_item_ids.append(item_id)

    if not dry_run and seen_changed:
        write_json_atomic(seen_path, seen)
    if not dry_run and result.expired_issues:
        _increment_expired_stat(stats_path, today_str, len(result.expired_issues))

    return result
