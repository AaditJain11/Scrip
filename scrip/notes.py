"""Reflection intake, B11.2 note files, B10.3 splitter, shortcuts, and stubs (F4a)."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

from scrip.config import ProfileConfig, load_profile
from scrip.issues import GitHubClient, parse_issue_metadata
from scrip.llm import GeminiClient, LLMError, wrap_untrusted_text
from scrip.store import read_json, write_json_atomic

logger = logging.getLogger(__name__)

_UNDERSTOOD_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|\*{2}\s*)?understood(?:\s*\*{2})?\s*:?\s*(?:\*{2})?\s*$",
    re.IGNORECASE,
)
_GAPS_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|\*{2}\s*)?gaps?(?:\s*\*{2})?\s*:?\s*(?:\*{2})?\s*$",
    re.IGNORECASE,
)
_INLINE_UNDERSTOOD_RE = re.compile(
    r"^\s*(?:\*{2}\s*)?understood(?:\s*\*{2})?\s*:\s*(.+)$",
    re.IGNORECASE,
)
_INLINE_GAPS_RE = re.compile(
    r"^\s*(?:\*{2}\s*)?gaps?(?:\s*\*{2})?\s*:\s*(.+)$",
    re.IGNORECASE,
)
_DEFERRED_SLASH_RE = re.compile(
    r"^/(?:resolve|drop|boost|promote|unqueue|more|mute|source)(?:\s+.*)?$",
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

VALID_COMMANDS_REPLY = (
    "Valid commands:\n"
    "- `skip` | `later` | `no gaps` (open pick issues only)\n"
    "- `/resolve t_<n>`, `/drop t_<n>`, `/boost t_<n>`\n"
    "- `/promote <item_id> [deep]`, `/unqueue <item_id>`\n"
    "- `/more <topic>`, `/mute <topic>`\n"
    "- `/source add <https feed url> <india|global> <core|trusted|experimental>`\n"
    "- `/source drop <source id>`, `/source tier <source id> <core|trusted|experimental>`"
)


@dataclass
class ParsedReflection:
    understood: str
    gaps_text: str
    used_headings: bool
    understood_empty: bool = False
    no_gaps_explicit: bool = False


@dataclass
class CommentOutcome:
    action: str  # ignored, command_stub, unknown_command, skip, note_saved, note_updated
    note_path: str | None = None
    confirmation: str | None = None
    threads_pending_extraction: bool = False


def parse_shortcut(body: str) -> str | None:
    """Detect whole-comment shortcuts: 'skip', 'later', or 'no gaps'."""
    normalized = " ".join((body or "").strip().lower().split())
    if normalized in ("skip", "later", "no gaps"):
        return normalized
    return None


def strip_trailing_no_gaps(body: str) -> tuple[str, bool]:
    """If the last non-empty line is 'no gaps', strip it and mark gaps empty."""
    lines = (body or "").rstrip().splitlines()
    if len(lines) < 2:
        return body, False
    last_non_empty = " ".join(lines[-1].strip().lower().split())
    if last_non_empty == "no gaps":
        remaining = "\n".join(lines[:-1]).rstrip()
        if remaining.strip():
            return remaining, True
    return body, False


def parse_headings(body: str) -> ParsedReflection | None:
    """Parse Understood/Gaps headings (tolerating #, **bold**, and colons)."""
    cleaned, trailing_no_gaps = strip_trailing_no_gaps(body)
    lines = cleaned.splitlines()

    section: str | None = None
    understood_lines: list[str] = []
    gaps_lines: list[str] = []
    saw_heading = False

    for line in lines:
        if _UNDERSTOOD_HEADING_RE.match(line):
            section = "understood"
            saw_heading = True
            continue
        if _GAPS_HEADING_RE.match(line):
            section = "gaps"
            saw_heading = True
            continue

        inline_u = _INLINE_UNDERSTOOD_RE.match(line)
        if inline_u:
            section = "understood"
            saw_heading = True
            understood_lines.append(inline_u.group(1).strip())
            continue

        inline_g = _INLINE_GAPS_RE.match(line)
        if inline_g:
            section = "gaps"
            saw_heading = True
            gaps_lines.append(inline_g.group(1).strip())
            continue

        if section == "understood":
            understood_lines.append(line)
        elif section == "gaps":
            gaps_lines.append(line)

    if not saw_heading:
        return None

    understood = "\n".join(understood_lines).strip()
    gaps_text = "" if trailing_no_gaps else "\n".join(gaps_lines).strip()
    return ParsedReflection(
        understood=understood,
        gaps_text=gaps_text,
        used_headings=True,
        understood_empty=(understood == ""),
        no_gaps_explicit=trailing_no_gaps,
    )


def _validate_split_response(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object with 'understood' and 'gaps'")
    understood = data.get("understood")
    gaps = data.get("gaps")
    if not isinstance(understood, str):
        raise ValueError("'understood' must be a string")
    if not isinstance(gaps, list) or not all(isinstance(g, str) for g in gaps):
        raise ValueError("'gaps' must be a list of strings")
    return {
        "understood": understood.strip(),
        "gaps": [g.strip() for g in gaps if g.strip()],
    }


def split_unstructured_with_llm(
    raw_comment: str,
    llm_client: GeminiClient,
) -> ParsedReflection:
    """B10.3: use lite model to split prose without headings (R16, R19)."""
    prompt = (
        "Split the following finance reading reflection into two fields:\n"
        '- "understood": string summarizing what the reader understood (preserve their wording)\n'
        '- "gaps": array of strings for explicit questions, confusions, or concepts the reader '
        "did not understand or wants to explore (return [] if there is no gap language).\n\n"
        f"{wrap_untrusted_text('comment', raw_comment, max_chars=6000)}\n\n"
        'Return JSON only: {"understood": "...", "gaps": ["..."]}'
    )
    res = llm_client.complete_json(prompt, _validate_split_response, use_lite=True)
    gaps_text = "\n".join(f"- {g}" for g in res["gaps"])
    understood = res["understood"] or raw_comment.strip()
    return ParsedReflection(
        understood=understood,
        gaps_text=gaps_text,
        used_headings=False,
        understood_empty=False,
        no_gaps_explicit=(len(res["gaps"]) == 0),
    )


def build_note_slug(title: str, item_id: str) -> str:
    """B11.2: slug from title (<=40 chars) + '-' + first 6 chars of item_id (no colons)."""
    base = _NON_ALNUM_RE.sub("-", title.lower()).strip("-")[:40].rstrip("-")
    if not base:
        base = "note"
    id_part = item_id.replace(":", "")[:6]
    return f"{base}-{id_part}"


def find_existing_note(notes_dir: Path, issue_number: int, item_id: str) -> Path | None:
    """Locate an existing note keyed by (issue_number, item_id) for edits or expiry checks."""
    if not notes_dir.exists():
        return None
    for path in sorted(notes_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            continue
        parts = text.split("---", 2)
        if len(parts) < 3:
            continue
        try:
            fm = yaml.safe_load(parts[1]) or {}
        except yaml.YAMLError:
            continue
        if fm.get("issue_number") == issue_number and fm.get("item_id") == item_id:
            return path
    return None


def list_recent_note_titles(notes_dir: Path, limit: int = 5) -> list[str]:
    """R28: return up to `limit` note titles ordered by date_read descending (newest first)."""
    if not notes_dir.exists():
        return []
    records: list[tuple[str, str, str]] = []
    for path in sorted(notes_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            continue
        parts = text.split("---", 2)
        if len(parts) < 3:
            continue
        try:
            fm = yaml.safe_load(parts[1]) or {}
        except yaml.YAMLError:
            continue
        title = str(fm.get("title") or "").strip()
        date_read = str(fm.get("date_read") or "").strip()
        if title:
            records.append((date_read, path.name, title))
    records.sort(key=lambda r: (r[0], r[1]), reverse=True)
    return [r[2] for r in records[:limit]]


def render_note_markdown(
    meta: dict[str, Any],
    issue_number: int,
    date_read: str,
    understood: str,
    gaps_text: str,
    *,
    understood_empty: bool = False,
    threads_pending_extraction: bool = False,
    threads_created: list[str] | None = None,
    threads_addressed: list[str] | None = None,
) -> str:
    """B11.2: exact 15 front-matter keys in order (no rating) + verbatim Understood/Gaps."""
    source_name = str(meta.get("source_name") or meta.get("source_id") or "")
    front_matter: dict[str, Any] = {
        "title": str(meta.get("title") or ""),
        "url": str(meta.get("url") or ""),
        "source": source_name,
        "item_id": str(meta.get("item_id") or ""),
        "kind": str(meta.get("kind") or ""),
        "region": str(meta.get("region") or ""),
        "topics": list(meta.get("topics") or []),
        "date_read": date_read,
        "lane": str(meta.get("lane") or ""),
        "why_picked": str(meta.get("why_picked") or ""),
        "issue_number": issue_number,
        "threads_created": list(threads_created or []),
        "threads_addressed": list(threads_addressed or []),
        "threads_pending_extraction": threads_pending_extraction,
        "understood_empty": understood_empty,
    }
    fm_yaml = yaml.safe_dump(front_matter, sort_keys=False, allow_unicode=True).strip()
    understood_body = (
        "(no summary written)" if understood_empty or not understood.strip() else understood.strip()
    )
    gaps_body = gaps_text.strip() if gaps_text.strip() else "(none)"

    return (
        f"---\n{fm_yaml}\n---\n\n"
        f"## Understood\n\n{understood_body}\n\n"
        f"## Gaps\n\n{gaps_body}\n"
    )


def format_confirmation_comment(
    note_path: str,
    *,
    threads_pending_extraction: bool = False,
) -> str:
    """B11.3 exact confirmation comment lines (F4a: no thread creation/resolution yet)."""
    lines = [f"Saved note: {note_path}"]
    if threads_pending_extraction:
        lines.append("Thread extraction is pending and will retry on the next daily run.")
    return "\n".join(lines)


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def _upsert_seen(
    seen_path: Path,
    *,
    item_id: str,
    status: str,
    date_str: str,
    lane: str,
    source_id: str,
    title: str,
) -> None:
    seen = read_json(seen_path, default={})
    if not isinstance(seen, dict):
        seen = {}
    seen[item_id] = {
        "status": status,
        "date": date_str,
        "lane": lane,
        "source_id": source_id,
        "title": title,
    }
    write_json_atomic(seen_path, seen)


def _increment_stat_counter(stats_path: Path, date_str: str, field_name: str) -> None:
    stats = read_json(stats_path, default={"days": {}})
    if not isinstance(stats, dict):
        stats = {"days": {}}
    days = stats.setdefault("days", {})
    day = days.setdefault(
        date_str,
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
    day[field_name] = int(day.get(field_name, 0)) + 1
    write_json_atomic(stats_path, stats)


def handle_issue_comment_event(
    event: dict[str, Any],
    profile: ProfileConfig,
    *,
    repo_root: Path = Path("."),
    gh_client: GitHubClient | None = None,
    llm_client: GeminiClient | None = None,
    now: datetime | None = None,
) -> CommentOutcome:
    """Process a GitHub `issue_comment` event (created or edited) per F4a."""
    issue = event.get("issue") or {}
    comment = event.get("comment") or {}
    action = str(event.get("action") or "created")

    if "pull_request" in issue:
        return CommentOutcome(action="ignored")
    user = comment.get("user") or {}
    if user.get("type") == "Bot":
        return CommentOutcome(action="ignored")
    if user.get("login") != profile.owner_github_username:
        return CommentOutcome(action="ignored")

    labels = {
        str(lbl.get("name", ""))
        for lbl in (issue.get("labels") or [])
        if isinstance(lbl, dict)
    }
    if "scrip" not in labels:
        return CommentOutcome(action="ignored")

    issue_number = int(issue.get("number") or 0)
    issue_state = str(issue.get("state") or "open").lower()
    raw_body = str(comment.get("body") or "")
    stripped = raw_body.strip()

    # Slash commands (valid on any scrip issue, open or closed) — R27 stubs + B13.3 unknown
    if stripped.startswith("/") and "\n" not in stripped:
        if _DEFERRED_SLASH_RE.match(stripped):
            msg = "That command is not available yet."
            if gh_client is not None:
                gh_client.add_comment(issue_number, msg)
            return CommentOutcome(action="command_stub", confirmation=msg)
        if gh_client is not None:
            gh_client.add_comment(issue_number, VALID_COMMANDS_REPLY)
        return CommentOutcome(action="unknown_command", confirmation=VALID_COMMANDS_REPLY)

    if "pick" not in labels:
        return CommentOutcome(action="ignored")

    meta = parse_issue_metadata(str(issue.get("body") or ""))
    if not meta or not meta.get("item_id"):
        return CommentOutcome(action="ignored")

    item_id = str(meta["item_id"])
    notes_dir = repo_root / "notes"
    existing_note = find_existing_note(notes_dir, issue_number, item_id)

    # Allow edits on already-closed pick issues if the note already exists
    if issue_state != "open" and not (action == "edited" and existing_note is not None):
        return CommentOutcome(action="ignored")

    tz = ZoneInfo(profile.timezone)
    today_str = (now or datetime.now(tz)).date().isoformat()
    lane = str(meta.get("lane") or "")
    source_id = str(meta.get("source_id") or "")
    title = str(meta.get("title") or "")
    seen_path = repo_root / "seen.json"
    stats_path = repo_root / "stats.json"

    shortcut = parse_shortcut(raw_body)
    if shortcut == "later":
        msg = "That command is not available yet."
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
        return CommentOutcome(action="command_stub", confirmation=msg)

    if shortcut == "skip":
        if issue_state != "open":
            return CommentOutcome(action="ignored")
        _upsert_seen(
            seen_path,
            item_id=item_id,
            status="skipped",
            date_str=today_str,
            lane=lane,
            source_id=source_id,
            title=title,
        )
        _increment_stat_counter(stats_path, today_str, "skipped")
        msg = f"Skipped `{item_id}`."
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
            gh_client.close_issue(issue_number)
        return CommentOutcome(action="skip", confirmation=msg)

    is_update = existing_note is not None
    if existing_note is not None:
        note_path = existing_note
    else:
        slug = build_note_slug(title, item_id)
        note_path = notes_dir / f"{today_str}-{slug}.md"
    rel_note_path = note_path.relative_to(repo_root).as_posix()

    if shortcut == "no gaps":
        content = render_note_markdown(
            meta,
            issue_number=issue_number,
            date_read=today_str,
            understood="",
            gaps_text="",
            understood_empty=True,
            threads_pending_extraction=False,
        )
        _write_text_atomic(note_path, content)
        _upsert_seen(
            seen_path,
            item_id=item_id,
            status="read",
            date_str=today_str,
            lane=lane,
            source_id=source_id,
            title=title,
        )
        if not is_update:
            _increment_stat_counter(stats_path, today_str, "notes")
        msg = format_confirmation_comment(rel_note_path, threads_pending_extraction=False)
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
            if issue_state == "open":
                gh_client.close_issue(issue_number)
        return CommentOutcome(
            action="note_updated" if is_update else "note_saved",
            note_path=rel_note_path,
            confirmation=msg,
            threads_pending_extraction=False,
        )

    # Save verbatim text BEFORE any LLM call (FR-NOTE-1)
    parsed = parse_headings(raw_body)
    trailing_cleaned, trailing_no_gaps = strip_trailing_no_gaps(raw_body)

    understood_text = ""
    gaps_text = ""
    understood_empty = False
    pending_extraction = False

    if parsed is not None:
        understood_text = parsed.understood
        gaps_text = parsed.gaps_text
        understood_empty = parsed.understood_empty
        # R26: non-empty Gaps text -> threads_pending_extraction: true
        pending_extraction = bool(gaps_text.strip())
        md = render_note_markdown(
            meta,
            issue_number=issue_number,
            date_read=today_str,
            understood=understood_text,
            gaps_text=gaps_text,
            understood_empty=understood_empty,
            threads_pending_extraction=pending_extraction,
        )
        _write_text_atomic(note_path, md)
    elif trailing_no_gaps:
        understood_text = trailing_cleaned.strip()
        gaps_text = ""
        pending_extraction = False
        md = render_note_markdown(
            meta,
            issue_number=issue_number,
            date_read=today_str,
            understood=understood_text,
            gaps_text="",
            understood_empty=False,
            threads_pending_extraction=False,
        )
        _write_text_atomic(note_path, md)
    else:
        # Unstructured prose: save verbatim first, then run B10.3 lite splitter
        understood_text = stripped
        verbatim_md = render_note_markdown(
            meta,
            issue_number=issue_number,
            date_read=today_str,
            understood=understood_text,
            gaps_text="",
            understood_empty=False,
            threads_pending_extraction=False,
        )
        _write_text_atomic(note_path, verbatim_md)

        if llm_client is not None:
            try:
                split_res = split_unstructured_with_llm(raw_body, llm_client)
                understood_text = split_res.understood
                gaps_text = split_res.gaps_text
                understood_empty = split_res.understood_empty
                pending_extraction = bool(gaps_text.strip())
            except LLMError as exc:
                # Fallback: keep everything as Understood, log fallback
                logger.warning("comment_splitter_fallback: %s", str(exc)[:160])
                understood_text = stripped
                gaps_text = ""
                pending_extraction = False
        else:
            logger.warning("comment_splitter_fallback: no_llm_client")

        final_md = render_note_markdown(
            meta,
            issue_number=issue_number,
            date_read=today_str,
            understood=understood_text,
            gaps_text=gaps_text,
            understood_empty=understood_empty,
            threads_pending_extraction=pending_extraction,
        )
        _write_text_atomic(note_path, final_md)

    _upsert_seen(
        seen_path,
        item_id=item_id,
        status="read",
        date_str=today_str,
        lane=lane,
        source_id=source_id,
        title=title,
    )
    if not is_update:
        _increment_stat_counter(stats_path, today_str, "notes")

    msg = format_confirmation_comment(
        rel_note_path,
        threads_pending_extraction=pending_extraction,
    )
    if gh_client is not None:
        gh_client.add_comment(issue_number, msg)
        if issue_state == "open":
            gh_client.close_issue(issue_number)

    return CommentOutcome(
        action="note_updated" if is_update else "note_saved",
        note_path=rel_note_path,
        confirmation=msg,
        threads_pending_extraction=pending_extraction,
    )


def main() -> int:
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path or not Path(event_path).exists():
        print("ERROR: GITHUB_EVENT_PATH is missing or unreadable.", file=sys.stderr)
        return 1

    event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    profile = load_profile("profile.yaml")

    repo = os.environ.get("GITHUB_REPOSITORY", "")
    gh_token = os.environ.get("GITHUB_TOKEN", "")
    gh_client = GitHubClient(repo=repo, token=gh_token) if (repo and gh_token) else None

    gemini_key = os.environ.get("GEMINI_API_KEY")
    llm_client = GeminiClient(api_key=gemini_key, config=profile.llm) if gemini_key else None

    outcome = handle_issue_comment_event(
        event,
        profile,
        repo_root=Path("."),
        gh_client=gh_client,
        llm_client=llm_client,
    )
    print(f"Comment outcome: {outcome.action} (note={outcome.note_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
