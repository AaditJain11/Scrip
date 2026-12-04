"""Reflection intake, M5 gap extraction/resolution, edit reconciliation, and slash commands."""

from __future__ import annotations

import json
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
from scrip.gaps import (
    check_gap_resolutions,
    handle_gap_slash_command,
    parse_gap_bullets,
    reconcile_gaps_for_note,
)
from scrip.issues import GitHubClient, parse_issue_metadata
from scrip.llm import GeminiClient, LLMError, wrap_untrusted_text
from scrip.store import read_json, write_json_atomic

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
_SLASH_CMD_RE = re.compile(r"^/(resolve|drop|boost|promote)(?:\s+(.*))?$", re.IGNORECASE)
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class ParsedReflection:
    understood: str
    gaps_text: str
    used_headings: bool
    understood_empty: bool = False
    no_gaps_explicit: bool = False
    gaps_pending_extraction: bool = False


@dataclass
class SlashCommand:
    name: str
    args: str


@dataclass
class CommentOutcome:
    action: str  # ignored, slash_cmd, slash_stub, skip, later, note_saved, note_updated
    note_path: str | None = None
    confirmation: str | None = None
    gaps_pending_extraction: bool = False


def parse_slash_command(body: str) -> SlashCommand | None:
    """Detect A1 slash commands (/resolve, /drop, /boost, /promote) as a standalone comment."""
    stripped = (body or "").strip()
    if "\n" in stripped:
        return None
    match = _SLASH_CMD_RE.match(stripped)
    if not match:
        return None
    return SlashCommand(name=match.group(1).lower(), args=(match.group(2) or "").strip())


def parse_shortcut(body: str) -> str | None:
    """Detect whole-comment shortcuts: 'skip', 'later', or 'no gaps'."""
    normalized = " ".join((body or "").strip().lower().split())
    if normalized in ("skip", "later", "no gaps"):
        return normalized
    return None


def strip_trailing_no_gaps(body: str) -> tuple[str, bool]:
    """A2: if the last non-empty line is 'no gaps', strip it and mark gaps empty."""
    lines = (body or "").rstrip().splitlines()
    if len(lines) < 2:
        return body, False
    last_non_empty = lines[-1].strip().lower()
    if " ".join(last_non_empty.split()) == "no gaps":
        remaining = "\n".join(lines[:-1]).rstrip()
        if remaining.strip():
            return remaining, True
    return body, False


def parse_headings(body: str) -> ParsedReflection | None:
    """FR-NOTE-2: parse Understood/Gaps headings (tolerating #, **bold**, and colons)."""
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
    """FR-NOTE-3: use gemini-3.5-flash-lite to split prose without headings."""
    prompt = (
        "Split the following research reading reflection into two fields:\n"
        '- "understood": string summarizing what the reader understood (preserve their wording)\n'
        '- "gaps": array of strings for explicit questions, confusions, or concepts the reader '
        "did not understand (return [] if there is no gap language).\n\n"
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
        gaps_pending_extraction=False,
    )


def sanitize_paper_id_for_filename(paper_id: str) -> str:
    """Convert `arxiv:2611.27919` or `doi:10.1000/abc` into a safe filename token."""
    token = paper_id.strip()
    for prefix in ("arxiv:", "doi:", "s2:"):
        if token.lower().startswith(prefix):
            token = token[len(prefix) :]
            break
    safe = _SAFE_ID_RE.sub("_", token).strip("_")
    return safe or "paper"


def find_existing_note(notes_dir: Path, issue_number: int, paper_id: str) -> Path | None:
    """FR-NOTE-7: locate an existing note keyed by (issue_number, paper_id) for edits."""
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
        if fm.get("issue_number") == issue_number and fm.get("paper_id") == paper_id:
            return path
    return None


def render_note_markdown(
    meta: dict[str, Any],
    issue_number: int,
    date_read: str,
    understood: str,
    gaps_text: str,
    *,
    understood_empty: bool = False,
    gaps_pending_extraction: bool = False,
    gaps_created: list[str] | None = None,
    gaps_addressed: list[str] | None = None,
) -> str:
    """FR-NOTE-5 + PRD 10.5: render YAML front matter + Understood and Gaps verbatim."""
    front_matter: dict[str, Any] = {
        "title": str(meta.get("title") or ""),
        "authors": list(meta.get("authors") or []),
        "paper_id": str(meta.get("paper_id") or ""),
        "url": str(meta.get("url") or ""),
        "date_read": date_read,
        "lane": str(meta.get("lane") or ""),
        "why_picked": str(meta.get("why_picked") or ""),
        "issue_number": issue_number,
        "gaps_created": list(gaps_created or []),
        "gaps_addressed": list(gaps_addressed or []),
        "gaps_pending_extraction": gaps_pending_extraction,
        "understood_empty": understood_empty,
    }
    fm_yaml = yaml.safe_dump(front_matter, sort_keys=False, allow_unicode=True).strip()
    understood_body = understood.strip() if understood.strip() else "(no summary written)"
    gaps_body = gaps_text.strip() if gaps_text.strip() else "(none)"

    return (
        f"---\n{fm_yaml}\n---\n\n"
        f"## Understood\n\n{understood_body}\n\n"
        f"## Gaps\n\n{gaps_body}\n"
    )


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def _upsert_seen(
    seen_path: Path,
    paper_id: str,
    status: str,
    date_str: str,
    lane: str,
) -> None:
    seen = read_json(seen_path, default=[])
    if not isinstance(seen, list):
        seen = []
    seen = [row for row in seen if row.get("paper_id") != paper_id]
    seen.append({"paper_id": paper_id, "status": status, "date": date_str, "lane": lane})
    write_json_atomic(seen_path, seen)


def _extract_issue_abstract(issue_body: str) -> str:
    match = re.search(
        r"###\s+Abstract\s*\n(.*?)(?=\n###\s+|\Z)",
        issue_body or "",
        re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return ""
    abstract = match.group(1).strip()
    return "" if abstract == "_No abstract provided._" else abstract


def _append_queue(
    queue_path: Path,
    meta: dict[str, Any],
    date_str: str,
    issue_body: str = "",
) -> tuple[bool, int]:
    """Add paper to queue.json with same fields as add_paper.py (including abstract)."""
    queue = read_json(queue_path, default=[])
    if not isinstance(queue, list):
        queue = []
    paper_id = str(meta.get("paper_id") or "")
    if any(row.get("paper_id") == paper_id for row in queue):
        return False, len(queue)
    abstract = str(meta.get("abstract") or "").strip() or _extract_issue_abstract(issue_body)
    queue.append(
        {
            "paper_id": paper_id,
            "title": str(meta.get("title") or ""),
            "authors": list(meta.get("authors") or []),
            "abstract": abstract,
            "url": str(meta.get("url") or ""),
            "categories": list(meta.get("categories") or []),
            "citation_count": int(meta.get("citation_count") or 0),
            "lane": str(meta.get("lane") or ""),
            "queued_date": date_str,
        }
    )
    write_json_atomic(queue_path, queue)
    return True, len(queue)


def _increment_stat(stats_path: Path, date_str: str, field_name: str) -> None:
    stats = read_json(stats_path, default=[])
    if not isinstance(stats, list):
        stats = []
    row = next((r for r in stats if r.get("date") == date_str), None)
    if row is None:
        row = {
            "date": date_str,
            "picks": 0,
            "notes": 0,
            "expired": 0,
            "skipped": 0,
            "lanes": {},
        }
        stats.append(row)
    row[field_name] = int(row.get(field_name, 0)) + 1
    write_json_atomic(stats_path, stats)



def handle_promote_command(
    args: str,
    queue: list[dict[str, Any]],
) -> tuple[bool, str]:
    """A3: /promote <paper_id> [deep] marks a queued paper for a guaranteed slot."""
    parts = args.strip().split()
    target_raw = parts[0] if parts else ""
    role = "deep" if (len(parts) >= 2 and parts[1].lower() == "deep") else "skim"

    queued_ids = [str(r.get("paper_id")) for r in queue if r.get("paper_id")]
    queued_str = ", ".join(f"`{pid}`" for pid in queued_ids) if queued_ids else "(queue is empty)"

    target = next(
        (
            r
            for r in queue
            if str(r.get("paper_id") or "").lower() == target_raw.lower()
            or str(r.get("paper_id") or "").removeprefix("arxiv:").lower()
            == target_raw.removeprefix("arxiv:").lower()
        ),
        None,
    )
    if not target_raw or target is None:
        return (
            False,
            f"Unknown queued paper ID `{target_raw or '(missing)'}`. "
            f"Currently queued: {queued_str}.",
        )

    target["promoted"] = True
    target["promoted_role"] = role
    return (
        True,
        f"Promoted `{target['paper_id']}` as a guaranteed **{role}** pick in the next daily run.",
    )


def handle_issue_comment_event(
    event: dict[str, Any],
    profile: ProfileConfig,
    *,
    repo_root: Path = Path("."),
    gh_client: GitHubClient | None = None,
    llm_client: GeminiClient | None = None,
    now: datetime | None = None,
) -> CommentOutcome:
    """Process a GitHub `issue_comment` event (created or edited) per PRD 8.5, 8.6, and Sec 20."""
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
    issue_number = int(issue.get("number") or 0)
    issue_state = str(issue.get("state") or "open").lower()
    raw_body = str(comment.get("body") or "")
    gaps_path = repo_root / "gaps.json"

    # A1: Slash commands accepted on ANY `scout`-labeled issue (open or closed)
    slash = parse_slash_command(raw_body)
    if slash is not None and "scout" in labels:
        if slash.name == "promote":
            q_path = repo_root / "queue.json"
            queue = read_json(q_path, default=[])
            if not isinstance(queue, list):
                queue = []
            changed, msg = handle_promote_command(slash.args, queue)
            if changed:
                write_json_atomic(q_path, queue)
            if gh_client is not None:
                gh_client.add_comment(issue_number, msg)
            return CommentOutcome(action="slash_cmd", confirmation=msg)

        gaps = read_json(gaps_path, default=[])
        if not isinstance(gaps, list):
            gaps = []
        changed, msg = handle_gap_slash_command(slash.name, slash.args, gaps)
        if changed:
            write_json_atomic(gaps_path, gaps)
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
        return CommentOutcome(action="slash_cmd", confirmation=msg)

    # Note saving / pick shortcuts restricted to OPEN issues labeled `pick`
    if issue_state != "open" or "pick" not in labels:
        return CommentOutcome(action="ignored")

    meta = parse_issue_metadata(str(issue.get("body") or ""))
    if not meta or not meta.get("paper_id"):
        return CommentOutcome(action="ignored")

    tz = ZoneInfo(profile.timezone)
    today_str = (now or datetime.now(tz)).date().isoformat()
    paper_id = str(meta["paper_id"])
    lane = str(meta.get("lane") or "")
    seen_path = repo_root / "seen.json"
    queue_path = repo_root / "queue.json"
    stats_path = repo_root / "stats.json"
    notes_dir = repo_root / "notes"

    shortcut = parse_shortcut(raw_body)
    if shortcut == "skip":
        _upsert_seen(seen_path, paper_id, "skipped", today_str, lane)
        _increment_stat(stats_path, today_str, "skipped")
        msg = f"Skipped `{paper_id}` (recorded in `seen.json`, 60-day cooldown)."
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
            gh_client.close_issue(issue_number)
        return CommentOutcome(action="skip", confirmation=msg)

    if shortcut == "later":
        added, q_len = _append_queue(
            queue_path, meta, today_str, issue_body=str(issue.get("body") or "")
        )
        warn = " Queue is at 50+ items — review older entries soon." if q_len >= 50 else ""
        msg = (
            f"Saved `{paper_id}` to `queue.json` (total queued: {q_len}).{warn}"
            if added
            else f"`{paper_id}` is already in `queue.json` (total queued: {q_len})."
        )
        if gh_client is not None:
            gh_client.add_labels(issue_number, ["queued"])
            gh_client.add_comment(issue_number, msg)
            gh_client.close_issue(issue_number)
        return CommentOutcome(action="later", confirmation=msg)

    existing_note = find_existing_note(notes_dir, issue_number, paper_id)
    is_update = existing_note is not None or action == "edited"
    if existing_note is not None:
        note_path = existing_note
    else:
        safe_id = sanitize_paper_id_for_filename(paper_id)
        note_path = notes_dir / f"{today_str}-{safe_id}.md"
    rel_note_path = note_path.relative_to(repo_root).as_posix()

    # A2: standalone "no gaps" (skips resolution check)
    if shortcut == "no gaps":
        content = render_note_markdown(
            meta,
            issue_number=issue_number,
            date_read=today_str,
            understood="(no summary written)",
            gaps_text="",
            understood_empty=True,
            gaps_pending_extraction=False,
        )
        _write_text_atomic(note_path, content)
        _upsert_seen(seen_path, paper_id, "read", today_str, lane)
        if not is_update:
            _increment_stat(stats_path, today_str, "notes")
        msg = (
            f"Saved minimal note to `{rel_note_path}` "
            "(no summary written, 0 new gaps, 0 gaps addressed)."
        )
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
            gh_client.close_issue(issue_number)
        return CommentOutcome(
            action="note_updated" if is_update else "note_saved",
            note_path=rel_note_path,
            confirmation=msg,
        )

    # FR-NOTE-8: SAVE VERBATIM COMMENT FIRST before any LLM call
    parsed = parse_headings(raw_body)
    trailing_cleaned, trailing_no_gaps = strip_trailing_no_gaps(raw_body)

    understood_text = ""
    gaps_text = ""
    understood_empty = False
    gaps_pending = False
    prose_no_gaps = False

    if parsed is not None:
        understood_text = parsed.understood
        gaps_text = parsed.gaps_text
        understood_empty = parsed.understood_empty
        prose_no_gaps = parsed.no_gaps_explicit or not parsed.gaps_text.strip()
        initial_md = render_note_markdown(
            meta,
            issue_number=issue_number,
            date_read=today_str,
            understood=understood_text,
            gaps_text=gaps_text,
            understood_empty=understood_empty,
            gaps_pending_extraction=bool(parse_gap_bullets(gaps_text)),
        )
        _write_text_atomic(note_path, initial_md)
    elif trailing_no_gaps:
        understood_text = trailing_cleaned.strip()
        gaps_text = ""
        prose_no_gaps = True
        initial_md = render_note_markdown(
            meta,
            issue_number=issue_number,
            date_read=today_str,
            understood=understood_text,
            gaps_text="",
            understood_empty=False,
            gaps_pending_extraction=False,
        )
        _write_text_atomic(note_path, initial_md)
    else:
        understood_text = raw_body.strip()
        verbatim_md = render_note_markdown(
            meta,
            issue_number=issue_number,
            date_read=today_str,
            understood=understood_text,
            gaps_text="",
            understood_empty=False,
            gaps_pending_extraction=True,
        )
        _write_text_atomic(note_path, verbatim_md)
        gaps_pending = True
        if llm_client is not None:
            try:
                split_res = split_unstructured_with_llm(raw_body, llm_client)
                understood_text = split_res.understood
                gaps_text = split_res.gaps_text
                understood_empty = split_res.understood_empty
                gaps_pending = False
                prose_no_gaps = not gaps_text.strip()
            except LLMError:
                gaps_pending = True

    # M5: Gap extraction, edit reconciliation, and resolution check
    gaps = read_json(gaps_path, default=[])
    if not isinstance(gaps, list):
        gaps = []

    note_context = f"{meta.get('title', '')} ({paper_id})"
    ext_outcome = reconcile_gaps_for_note(
        gaps,
        source_note=rel_note_path,
        gaps_text=gaps_text,
        note_context=note_context,
        created_date=today_str,
        llm_client=llm_client if not gaps_pending else None,
    )
    if ext_outcome.pending_extraction:
        gaps_pending = True

    res_outcome = check_gap_resolutions(
        gaps,
        understood_text=understood_text,
        note_path=rel_note_path,
        understood_empty=understood_empty,
        llm_client=llm_client,
    )

    # Save updated gaps.json atomically and rewrite note with final front matter
    if ext_outcome.created_ids or ext_outcome.dropped_ids or res_outcome.addressed_ids:
        write_json_atomic(gaps_path, gaps)

    active_note_gap_ids = [
        str(g["id"])
        for g in gaps
        if g.get("source_note") == rel_note_path and g.get("status") != "dropped_by_edit"
    ]
    final_md = render_note_markdown(
        meta,
        issue_number=issue_number,
        date_read=today_str,
        understood=understood_text,
        gaps_text=gaps_text,
        understood_empty=understood_empty,
        gaps_pending_extraction=gaps_pending,
        gaps_created=active_note_gap_ids,
        gaps_addressed=res_outcome.addressed_ids,
    )
    _write_text_atomic(note_path, final_md)

    _upsert_seen(seen_path, paper_id, "read", today_str, lane)
    if not is_update:
        _increment_stat(stats_path, today_str, "notes")

    verb = "Updated" if is_update else "Saved"
    notes_extra: list[str] = []
    if gaps_pending:
        notes_extra.append(
            "LLM extraction pending — verbatim text saved with `gaps_pending_extraction: true`."
        )
    elif prose_no_gaps and not ext_outcome.created_ids:
        notes_extra.append("Treated as Understood with no gaps.")
    if ext_outcome.truncated_count > 0:
        notes_extra.append(
            "Capped at 5 new gaps per note "
            f"({ext_outcome.truncated_count} extra bullet(s) ignored)."
        )
    for mid in res_outcome.medium_ids:
        notes_extra.append(
            f"Possible resolution of gap `{mid}`. Reply `/resolve {mid}` to confirm."
        )

    suffix = (" " + " ".join(notes_extra)) if notes_extra else ""
    msg = (
        f"{verb} note to `{rel_note_path}` — "
        f"{len(ext_outcome.created_ids)} new gap(s), "
        f"{len(res_outcome.addressed_ids)} gap(s) addressed.{suffix}"
    )
    if gh_client is not None:
        gh_client.add_comment(issue_number, msg)
        gh_client.close_issue(issue_number)

    return CommentOutcome(
        action="note_updated" if is_update else "note_saved",
        note_path=rel_note_path,
        confirmation=msg,
        gaps_pending_extraction=gaps_pending,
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
