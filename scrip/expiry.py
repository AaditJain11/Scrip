"""Expiry job for unread pick issues (FR-EXP-1, M6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from scrip.config import ProfileConfig
from scrip.issues import GitHubClient, parse_issue_metadata
from scrip.notes import find_existing_note
from scrip.store import read_json, write_json_atomic


@dataclass
class ExpiryResult:
    expired_issues: list[int] = field(default_factory=list)
    expired_paper_ids: list[str] = field(default_factory=list)
    skipped_issues: list[int] = field(default_factory=list)


def _increment_expired_stat(stats_path: Path, today_str: str, count: int) -> None:
    if count <= 0:
        return
    stats = read_json(stats_path, default=[])
    if not isinstance(stats, list):
        stats = []
    row = next((r for r in stats if r.get("date") == today_str), None)
    if row is None:
        row = {
            "date": today_str,
            "picks": 0,
            "notes": 0,
            "expired": 0,
            "skipped": 0,
            "lanes": {},
        }
        stats.append(row)
    row["expired"] = int(row.get("expired", 0)) + count
    write_json_atomic(stats_path, stats)


def expire_overdue_picks(
    profile: ProfileConfig,
    gh_client: GitHubClient,
    *,
    today: date,
    repo_root: Path = Path("."),
    dry_run: bool = False,
) -> ExpiryResult:
    """Close open `pick` issues past expiry (skim 1d, deep 2d) based on scout:meta pick_date."""
    result = ExpiryResult()
    seen_path = repo_root / "seen.json"
    stats_path = repo_root / "stats.json"
    notes_dir = repo_root / "notes"
    today_str = today.isoformat()

    seen = read_json(seen_path, default=[])
    if not isinstance(seen, list):
        seen = []
    seen_status_by_id = {str(r.get("paper_id")): str(r.get("status")) for r in seen}

    open_issues = gh_client.list_scout_issues(state="open", per_page=100)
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
        if not meta or not meta.get("paper_id") or not meta.get("pick_date"):
            result.skipped_issues.append(issue_number)
            continue

        paper_id = str(meta["paper_id"])
        lane = str(meta.get("lane") or "")
        role = str(meta.get("role") or ("deep" if "deep" in labels else "skim")).lower()

        # Never expire issues that already have a saved note or read/skipped status
        if find_existing_note(notes_dir, issue_number, paper_id) is not None:
            result.skipped_issues.append(issue_number)
            continue
        if seen_status_by_id.get(paper_id) in ("read", "skipped"):
            result.skipped_issues.append(issue_number)
            continue

        try:
            pick_dt = date.fromisoformat(str(meta["pick_date"])[:10])
        except ValueError:
            result.skipped_issues.append(issue_number)
            continue

        expiry_days = (
            profile.daily.deep_expiry_days
            if role == "deep"
            else profile.daily.skim_expiry_days
        )
        if (today - pick_dt).days < expiry_days:
            result.skipped_issues.append(issue_number)
            continue

        if not dry_run:
            msg = (
                f"Expired unread `{role}` pick (picked `{pick_dt.isoformat()}`). "
                "Recorded in `seen.json` (60-day cooldown). Reopen to log a late note."
            )
            gh_client.add_labels(issue_number, ["expired"])
            gh_client.add_comment(issue_number, msg)
            gh_client.close_issue(issue_number)

            if seen_status_by_id.get(paper_id) != "read":
                seen = [r for r in seen if r.get("paper_id") != paper_id]
                seen.append(
                    {
                        "paper_id": paper_id,
                        "status": "expired",
                        "date": today_str,
                        "lane": lane,
                    }
                )
                seen_status_by_id[paper_id] = "expired"
                seen_changed = True

        result.expired_issues.append(issue_number)
        result.expired_paper_ids.append(paper_id)

    if not dry_run and seen_changed:
        write_json_atomic(seen_path, seen)
    if not dry_run and result.expired_issues:
        _increment_expired_stat(stats_path, today_str, len(result.expired_issues))

    return result
