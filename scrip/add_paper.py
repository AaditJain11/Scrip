"""Bring-Your-Own-Paper (`add-paper`) intake handler (FR-BYO-1 to 3, T2, M6)."""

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

from scrip.config import ProfileConfig, load_profile
from scrip.issues import (
    GitHubClient,
    build_issue_labels,
    build_issue_title,
    render_pick_issue_body,
)
from scrip.llm import GeminiClient
from scrip.models import Candidate
from scrip.notes import handle_issue_comment_event
from scrip.ranker import Pick
from scrip.sources.arxiv import ArxivClient, ArxivError, extract_arxiv_id
from scrip.sources.s2 import SemanticScholarClient, SemanticScholarError
from scrip.store import read_json, write_json_atomic

_ARXIV_PAT = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:)([A-Za-z\-]+/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)
_BARE_ARXIV_PAT = re.compile(r"^(\d{4}\.\d{4,5})(?:v\d+)?$")
_DOI_PAT = re.compile(r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", re.IGNORECASE)
_S2_URL_PAT = re.compile(r"semanticscholar\.org/paper/(?:[^/]+/)?([a-f0-9]{40})", re.IGNORECASE)


@dataclass
class AddPaperOutcome:
    action: str  # ignored, unresolvable, queued, read_saved, read_converted_to_pick
    paper_id: str | None = None
    note_path: str | None = None
    message: str | None = None


def parse_add_paper_form(body: str) -> dict[str, str]:
    """Parse GitHub Issue Form markdown sections into normalized fields."""
    fields: dict[str, str] = {
        "paper_ref": "",
        "mode": "",
        "understood": "",
        "gaps": "",
    }
    current_key: str | None = None
    buckets: dict[str, list[str]] = {k: [] for k in fields}

    for line in (body or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("### "):
            heading = stripped[4:].strip().lower()
            if "paper" in heading or "arxiv" in heading or "doi" in heading:
                current_key = "paper_ref"
            elif "action" in heading or "mode" in heading:
                current_key = "mode"
            elif "understood" in heading:
                current_key = "understood"
            elif "gap" in heading:
                current_key = "gaps"
            else:
                current_key = None
            continue
        if current_key is not None:
            buckets[current_key].append(line)

    for key, lines in buckets.items():
        val = "\n".join(lines).strip()
        if val == "_No response_":
            val = ""
        fields[key] = val

    fields["mode"] = fields["mode"].strip().lower()
    return fields


def resolve_paper_metadata(
    paper_ref: str,
    arxiv_client: ArxivClient,
    s2_client: SemanticScholarClient,
) -> Candidate | None:
    """FR-BYO-2: resolve metadata ONLY from arXiv or Semantic Scholar."""
    ref = (paper_ref or "").strip()
    if not ref:
        return None

    arxiv_match = _ARXIV_PAT.search(ref) or _BARE_ARXIV_PAT.match(ref)
    if arxiv_match:
        aid = extract_arxiv_id(arxiv_match.group(1))
        try:
            cand = arxiv_client.get_by_id(aid, lane="niche")
            if cand is not None:
                return cand
        except ArxivError:
            pass
        try:
            return s2_client.get_paper(f"arxiv:{aid}", lane="niche")
        except SemanticScholarError:
            return None

    doi_match = _DOI_PAT.search(ref)
    if doi_match:
        doi = doi_match.group(1).rstrip(".,);")
        try:
            return s2_client.get_paper(f"doi:{doi}", lane="niche")
        except SemanticScholarError:
            return None

    s2_match = _S2_URL_PAT.search(ref)
    if s2_match:
        try:
            return s2_client.get_paper(f"s2:{s2_match.group(1)}", lane="niche")
        except SemanticScholarError:
            return None

    return None


def _upsert_queue_candidate(
    queue_path: Path,
    cand: Candidate,
    today_str: str,
) -> tuple[bool, int]:
    queue = read_json(queue_path, default=[])
    if not isinstance(queue, list):
        queue = []
    if any(r.get("paper_id") == cand.paper_id for r in queue):
        return False, len(queue)
    queue.append(
        {
            "paper_id": cand.paper_id,
            "title": cand.title,
            "authors": cand.authors,
            "abstract": cand.abstract,
            "url": cand.url,
            "categories": cand.categories,
            "citation_count": cand.citation_count,
            "lane": "niche",
            "queued_date": today_str,
        }
    )
    write_json_atomic(queue_path, queue)
    return True, len(queue)


def handle_add_paper_event(
    event: dict[str, Any],
    profile: ProfileConfig,
    *,
    arxiv_client: ArxivClient,
    s2_client: SemanticScholarClient,
    repo_root: Path = Path("."),
    gh_client: GitHubClient | None = None,
    llm_client: GeminiClient | None = None,
    now: datetime | None = None,
) -> AddPaperOutcome:
    """Process an `issues` (opened) event for `add-paper` per FR-BYO and T2."""
    issue = event.get("issue") or {}
    if "pull_request" in issue:
        return AddPaperOutcome(action="ignored")
    user = issue.get("user") or {}
    if user.get("type") == "Bot" or user.get("login") != profile.owner_github_username:
        return AddPaperOutcome(action="ignored")

    labels = {
        str(lbl.get("name", ""))
        for lbl in (issue.get("labels") or [])
        if isinstance(lbl, dict)
    }
    if "add-paper" not in labels:
        return AddPaperOutcome(action="ignored")

    issue_number = int(issue.get("number") or 0)
    form = parse_add_paper_form(str(issue.get("body") or ""))
    paper_ref = form["paper_ref"]
    mode = form["mode"] if form["mode"] in ("read", "queue") else "queue"

    cand = resolve_paper_metadata(paper_ref, arxiv_client, s2_client)
    if cand is None:
        msg = (
            f"Could not resolve `{paper_ref or '(empty)'}` from arXiv or Semantic Scholar. "
            "Please check the arXiv ID, DOI, or paper URL and open a new `add-paper` issue "
            "(leaving this issue open)."
        )
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
        return AddPaperOutcome(action="unresolvable", message=msg)

    tz = ZoneInfo(profile.timezone)
    now_local = now or datetime.now(tz)
    today_date = now_local.date()
    today_str = today_date.isoformat()

    if mode == "queue":
        added, q_len = _upsert_queue_candidate(repo_root / "queue.json", cand, today_str)
        msg = (
            f"Resolved **{cand.title}** (`{cand.paper_id}`) and added to `queue.json` "
            f"(total queued: {q_len})."
            if added
            else f"`{cand.paper_id}` is already in `queue.json` (total queued: {q_len})."
        )
        if gh_client is not None:
            gh_client.add_labels(issue_number, ["scout", "queued"])
            gh_client.add_comment(issue_number, msg)
            gh_client.close_issue(issue_number)
        return AddPaperOutcome(action="queued", paper_id=cand.paper_id, message=msg)

    # mode == "read": build pick-style issue body
    gaps = read_json(repo_root / "gaps.json", default=[])
    if not isinstance(gaps, list):
        gaps = []

    pick = Pick(
        candidate=cand,
        role="deep",
        score=100.0,
        why_picked="Added manually via add-paper.",
        gap_ids=[],
    )
    pick_title = build_issue_title(pick)
    pick_body = render_pick_issue_body(
        pick,
        pick_date=today_date,
        profile=profile,
        open_gaps=gaps,
    )
    pick_labels = build_issue_labels(pick)

    if gh_client is not None:
        gh_client.update_issue(issue_number, title=pick_title, body=pick_body)
        gh_client.add_labels(issue_number, pick_labels)

    has_reflection = bool(form["understood"].strip() or form["gaps"].strip())
    if not has_reflection:
        msg = (
            f"Resolved **{cand.title}** (`{cand.paper_id}`) and converted this issue to a `pick`. "
            "Reply with `## Understood` and `## Gaps` whenever you're ready."
        )
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
        return AddPaperOutcome(
            action="read_converted_to_pick",
            paper_id=cand.paper_id,
            message=msg,
        )

    # T2: Understood/Gaps provided in form -> run normal note+gap pipeline immediately
    comment_body = (
        f"## Understood\n{form['understood'].strip() or '(no summary written)'}\n\n"
        f"## Gaps\n{form['gaps'].strip() or '(none)'}"
    )
    synthetic_event = {
        "action": "created",
        "issue": {
            "number": issue_number,
            "state": "open",
            "body": pick_body,
            "labels": [{"name": lbl} for lbl in pick_labels],
        },
        "comment": {
            "body": comment_body,
            "user": {"login": profile.owner_github_username, "type": "User"},
        },
    }
    note_out = handle_issue_comment_event(
        synthetic_event,
        profile,
        repo_root=repo_root,
        gh_client=gh_client,
        llm_client=llm_client,
        now=now_local,
    )
    return AddPaperOutcome(
        action="read_saved",
        paper_id=cand.paper_id,
        note_path=note_out.note_path,
        message=note_out.confirmation,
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

    arxiv_client = ArxivClient()
    s2_client = SemanticScholarClient(api_key=os.environ.get("S2_API_KEY"))

    out = handle_add_paper_event(
        event,
        profile,
        arxiv_client=arxiv_client,
        s2_client=s2_client,
        repo_root=Path("."),
        gh_client=gh_client,
        llm_client=llm_client,
    )
    print(f"add-paper outcome: {out.action} (paper_id={out.paper_id}, note={out.note_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
