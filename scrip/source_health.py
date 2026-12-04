"""Per-source health tracking, auto-disable, and recovery (PRD B7.2, B17 R6)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from scrip.config import SourceConfig

OpenIssueFn = Callable[[str, str, list[str]], int]
CloseIssueFn = Callable[[int, str], None]


def _default_entry() -> dict[str, Any]:
    return {
        "etag": None,
        "last_modified": None,
        "consecutive_failures": 0,
        "auto_disabled": False,
        "last_success": None,
        "last_error": None,
        "health_issue_number": None,
    }


def record_source_success(
    source_state: dict[str, dict[str, Any]],
    source: SourceConfig,
    *,
    now_iso: str,
    etag: str | None = None,
    last_modified: str | None = None,
    close_issue_fn: CloseIssueFn | None = None,
) -> dict[str, Any]:
    """Update source_state on a successful fetch (HTTP 2xx or 304) and close health issue."""
    entry = source_state.setdefault(source.id, _default_entry())
    entry["consecutive_failures"] = 0
    entry["last_success"] = now_iso
    entry["last_error"] = None
    entry["auto_disabled"] = False
    if etag is not None:
        entry["etag"] = etag
    if last_modified is not None:
        entry["last_modified"] = last_modified

    issue_num = entry.get("health_issue_number")
    if issue_num is not None and close_issue_fn is not None:
        close_issue_fn(int(issue_num), "Recovered")
        entry["health_issue_number"] = None
    return entry


def record_source_failure(
    source_state: dict[str, dict[str, Any]],
    source: SourceConfig,
    *,
    error: str,
    failure_limit: int,
    date_str: str,
    open_issue_fn: OpenIssueFn | None = None,
) -> dict[str, Any]:
    """Increment consecutive_failures once per run and auto-disable at failure_limit."""
    entry = source_state.setdefault(source.id, _default_entry())
    entry["consecutive_failures"] = int(entry.get("consecutive_failures", 0)) + 1
    entry["last_error"] = str(error)[:200]

    if entry["consecutive_failures"] >= failure_limit:
        entry["auto_disabled"] = True
        if entry.get("health_issue_number") is None and open_issue_fn is not None:
            title = f"[source-health] {source.name} is failing"
            body = (
                f"Source `{source.id}` ({source.name}) failed "
                f"{entry['consecutive_failures']} consecutive runs as of {date_str}.\n\n"
                f"**Last error:** {entry['last_error']}\n\n"
                "Options:\n"
                f"- Reply `/source drop {source.id}` to disable it permanently.\n"
                "- Or wait: the weekly Index run will retry this source once."
            )
            issue_num = open_issue_fn(title, body, ["scrip", "source-health"])
            entry["health_issue_number"] = issue_num
    return entry


def report_all_feeds_failed(
    date_str: str,
    *,
    open_issue_fn: OpenIssueFn | None = None,
) -> int | None:
    """Open the [scrip-error] issue when every enabled feed fails (B7.2, R6)."""
    if open_issue_fn is None:
        return None
    title = f"[scrip-error] all sources failed on {date_str}"
    body = (
        f"Every enabled feed in `sources.yaml` failed on {date_str}.\n\n"
        "Check `runs/` and `source_state.json` for per-source errors."
    )
    return open_issue_fn(title, body, ["scrip-error"])
