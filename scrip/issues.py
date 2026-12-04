"""GitHub Issues rendering, hidden metadata encoding, idempotence, and REST client."""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any

import requests

from scrip.config import ProfileConfig
from scrip.prompts_pack import build_chat_prompt_pack
from scrip.ranker import Pick

GITHUB_API_BASE = "https://api.github.com"
_META_RE = re.compile(r"<!--\s*scout:meta\s+(\{.*?\})\s*-->", re.DOTALL)

DEFAULT_LABELS: dict[str, str] = {
    "scout": "1d76db",
    "pick": "0e8a16",
    "deep": "5319e7",
    "skim": "0075ca",
    "lane:gap": "d93f0b",
    "lane:niche": "fbca04",
    "lane:citation": "006b75",
    "lane:essential": "c5def5",
    "expired": "cfd3d7",
    "queued": "fef2c0",
    "scout-error": "b60205",
}


class GitHubError(RuntimeError):
    """Raised when a GitHub API request fails."""


def build_issue_title(pick: Pick) -> str:
    """FR-ISS-2: `[deep|skim] <paper title>`."""
    return f"[{pick.role}] {pick.candidate.title}"


def build_issue_labels(pick: Pick) -> list[str]:
    """FR-ISS-1 + A1: always include `scout`, `pick`, role, and `lane:<lane>`."""
    return ["scout", "pick", pick.role, f"lane:{pick.candidate.lane}"]


def build_issue_metadata(
    pick: Pick,
    pick_date: date,
    profile: ProfileConfig,
) -> dict[str, Any]:
    """FR-ISS-3: machine-readable hidden metadata block."""
    expiry_days = (
        profile.daily.deep_expiry_days
        if pick.role == "deep"
        else profile.daily.skim_expiry_days
    )
    expiry_date = pick_date + timedelta(days=expiry_days)
    return {
        "paper_id": pick.candidate.paper_id,
        "title": pick.candidate.title,
        "authors": pick.candidate.authors,
        "url": pick.candidate.url,
        "lane": pick.candidate.lane,
        "role": pick.role,
        "pick_date": pick_date.isoformat(),
        "expiry_date": expiry_date.isoformat(),
        "gap_ids": pick.gap_ids,
        "why_picked": pick.why_picked,
    }


def parse_issue_metadata(body: str) -> dict[str, Any] | None:
    """Extract hidden JSON metadata from an issue body, if present."""
    match = _META_RE.search(body or "")
    if not match:
        return None
    try:
        parsed = json.loads(match.group(1))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def render_pick_issue_body(
    pick: Pick,
    pick_date: date,
    profile: ProfileConfig,
    open_gaps: list[dict[str, Any]],
    notes_summary: str = "",
    stale_gaps: list[dict[str, Any]] | None = None,
) -> str:
    """FR-ISS-2, FR-ISS-3, FR-ISS-4, FR-GAP-4: render full markdown body for a pick issue."""
    cand = pick.candidate
    meta = build_issue_metadata(pick, pick_date, profile)
    authors_str = ", ".join(cand.authors[:6]) + (" et al." if len(cand.authors) > 6 else "")
    authors_str = authors_str or "Unknown"
    venue_str = cand.venue or "arXiv"
    cats_str = ", ".join(cand.categories[:5]) or "—"

    linked_gaps = [g for g in open_gaps if g.get("id") in pick.gap_ids]
    if linked_gaps:
        gaps_md = "\n".join(
            f"- **{g.get('id')}** ({g.get('concept', '')}): {g.get('text', '')}"
            for g in linked_gaps
        )
    else:
        gaps_md = "_None directly linked (breadth / discovery pick)._"

    stale_section = ""
    if stale_gaps:
        stale_lines = "\n".join(
            f"- **{g.get('id')}** ({g.get('concept', '')}, opened {g.get('created', '')}) — "
            f"reply `/boost {g.get('id')}` or `/drop {g.get('id')}`"
            for g in stale_gaps[:5]
        )
        stale_section = f"\n\n### Stale Gaps (21+ days)\n\n{stale_lines}"

    prompt_pack = build_chat_prompt_pack(pick, open_gaps, notes_summary=notes_summary)
    meta_json = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))

    return (
        f"<!-- scout:meta {meta_json} -->\n\n"
        f"**Why picked:** {pick.why_picked}\n\n"
        "| Field | Value |\n"
        "| --- | --- |\n"
        f"| **Paper ID** | `{cand.paper_id}` |\n"
        f"| **Authors** | {authors_str} |\n"
        f"| **Published / Venue** | {cand.published or '—'} · {venue_str} |\n"
        f"| **Citations** | {cand.citation_count} |\n"
        f"| **Lane / Role** | `{cand.lane}` · `{pick.role}` (expires `{meta['expiry_date']}`) |\n"
        f"| **Categories** | {cats_str} |\n"
        f"| **Link** | {cand.url} |\n\n"
        "### Abstract\n\n"
        f"{cand.abstract or '_No abstract provided._'}\n\n"
        "### Related Open Gaps\n\n"
        f"{gaps_md}"
        f"{stale_section}\n\n"
        f"{prompt_pack}\n\n"
        "### Reply Template\n\n"
        "Reply with your reflection (or `skip`, `later`, or `no gaps`):\n\n"
        "```markdown\n"
        "## Understood\n"
        "- \n\n"
        "## Gaps\n"
        "- \n"
        "```\n"
    )


class GitHubClient:
    """Minimal GitHub REST API client for Scout issue operations."""

    def __init__(
        self,
        repo: str,
        token: str,
        session: requests.Session | None = None,
    ) -> None:
        self.repo = repo.strip()
        self.token = token.strip()
        self.session = session or requests.Session()
        self._ensured_labels: set[str] = set()

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def ensure_labels(self, labels: list[str]) -> None:
        """Create any missing repository labels (idempotent, ignores 422 already-exists)."""
        for label in labels:
            if label in self._ensured_labels:
                continue
            color = DEFAULT_LABELS.get(label, "ededed")
            resp = self.session.post(
                f"{GITHUB_API_BASE}/repos/{self.repo}/labels",
                headers=self._headers,
                json={"name": label, "color": color},
                timeout=20,
            )
            if resp.status_code in (200, 201, 422):
                self._ensured_labels.add(label)

    def list_scout_issues(self, state: str = "all", per_page: int = 50) -> list[dict[str, Any]]:
        """List recent issues labeled `scout`."""
        resp = self.session.get(
            f"{GITHUB_API_BASE}/repos/{self.repo}/issues",
            headers=self._headers,
            params={"labels": "scout", "state": state, "per_page": per_page},
            timeout=20,
        )
        if resp.status_code >= 400:
            raise GitHubError(
                f"Failed to list issues (HTTP {resp.status_code}): {resp.text[:300]}"
            )
        return [item for item in resp.json() if "pull_request" not in item]

    def create_issue(self, title: str, body: str, labels: list[str]) -> dict[str, Any]:
        """Create a GitHub issue with the given labels."""
        self.ensure_labels(labels)
        resp = self.session.post(
            f"{GITHUB_API_BASE}/repos/{self.repo}/issues",
            headers=self._headers,
            json={"title": title, "body": body, "labels": labels},
            timeout=20,
        )
        if resp.status_code not in (200, 201):
            raise GitHubError(
                f"Failed to create issue '{title}' (HTTP {resp.status_code}): {resp.text[:300]}"
            )
        return resp.json()

    def add_comment(self, issue_number: int, body: str) -> dict[str, Any]:
        """Post a comment on an issue."""
        resp = self.session.post(
            f"{GITHUB_API_BASE}/repos/{self.repo}/issues/{issue_number}/comments",
            headers=self._headers,
            json={"body": body},
            timeout=20,
        )
        if resp.status_code not in (200, 201):
            raise GitHubError(
                f"Failed to comment on #{issue_number} (HTTP {resp.status_code}): {resp.text[:300]}"
            )
        return resp.json()

    def add_labels(self, issue_number: int, labels: list[str]) -> list[dict[str, Any]]:
        """Add labels to an existing issue."""
        self.ensure_labels(labels)
        resp = self.session.post(
            f"{GITHUB_API_BASE}/repos/{self.repo}/issues/{issue_number}/labels",
            headers=self._headers,
            json={"labels": labels},
            timeout=20,
        )
        if resp.status_code not in (200, 201):
            raise GitHubError(
                f"Failed to label #{issue_number} (HTTP {resp.status_code}): {resp.text[:300]}"
            )
        return resp.json()

    def update_issue(
        self,
        issue_number: int,
        *,
        title: str | None = None,
        body: str | None = None,
    ) -> dict[str, Any]:
        """Update an issue's title and/or body."""
        payload: dict[str, Any] = {}
        if title is not None:
            payload["title"] = title
        if body is not None:
            payload["body"] = body
        resp = self.session.patch(
            f"{GITHUB_API_BASE}/repos/{self.repo}/issues/{issue_number}",
            headers=self._headers,
            json=payload,
            timeout=20,
        )
        if resp.status_code != 200:
            raise GitHubError(
                f"Failed to update #{issue_number} (HTTP {resp.status_code}): {resp.text[:300]}"
            )
        return resp.json()

    def close_issue(self, issue_number: int) -> dict[str, Any]:
        """Close an issue."""
        resp = self.session.patch(
            f"{GITHUB_API_BASE}/repos/{self.repo}/issues/{issue_number}",
            headers=self._headers,
            json={"state": "closed"},
            timeout=20,
        )
        if resp.status_code != 200:
            raise GitHubError(
                f"Failed to close #{issue_number} (HTTP {resp.status_code}): {resp.text[:300]}"
            )
        return resp.json()



def list_open_pick_paper_ids(gh_client: GitHubClient) -> set[str]:
    """Return paper_ids for all currently open `pick` issues."""
    open_ids: set[str] = set()
    for issue in gh_client.list_scout_issues(state="open", per_page=100):
        labels = {
            str(lbl.get("name", ""))
            for lbl in (issue.get("labels") or [])
            if isinstance(lbl, dict)
        }
        if "pick" not in labels:
            continue
        meta = parse_issue_metadata(issue.get("body") or "")
        if meta and meta.get("paper_id"):
            open_ids.add(str(meta["paper_id"]))
    return open_ids


def create_pick_issues_idempotent(
    picks: list[Pick],
    pick_date: date,
    profile: ProfileConfig,
    open_gaps: list[dict[str, Any]],
    gh_client: GitHubClient,
    notes_summary: str = "",
    stale_gaps: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """FR-ISS-5: create pick issues, skipping any (pick_date, paper_id) already posted."""
    existing = gh_client.list_scout_issues(state="all", per_page=100)
    existing_keys: set[tuple[str, str]] = set()
    open_paper_ids: set[str] = set()
    for issue in existing:
        meta = parse_issue_metadata(issue.get("body") or "")
        if meta and meta.get("paper_id"):
            pid = str(meta["paper_id"])
            if meta.get("pick_date"):
                existing_keys.add((str(meta["pick_date"]), pid))
            if str(issue.get("state") or "").lower() == "open":
                open_paper_ids.add(pid)

    created: list[dict[str, Any]] = []
    skipped_ids: list[str] = []
    today_str = pick_date.isoformat()

    for idx, pick in enumerate(picks):
        key = (today_str, pick.candidate.paper_id)
        if key in existing_keys or pick.candidate.paper_id in open_paper_ids:
            skipped_ids.append(pick.candidate.paper_id)
            continue

        title = build_issue_title(pick)
        body = render_pick_issue_body(
            pick,
            pick_date=pick_date,
            profile=profile,
            open_gaps=open_gaps,
            notes_summary=notes_summary,
            stale_gaps=stale_gaps if idx == 0 else None,
        )
        labels = build_issue_labels(pick)
        issue = gh_client.create_issue(title=title, body=body, labels=labels)
        created.append(issue)
        existing_keys.add(key)

    return created, skipped_ids


def open_error_issue(
    gh_client: GitHubClient,
    title: str,
    details: str,
) -> dict[str, Any]:
    """FR-CFG-3 / FR-CAND-8: open a `scout-error` issue with diagnostic details."""
    body = f"Scout encountered a run error:\n\n```\n{details[:4000]}\n```\n"
    return gh_client.create_issue(
        title=f"[scout-error] {title}",
        body=body,
        labels=["scout", "scout-error"],
    )
