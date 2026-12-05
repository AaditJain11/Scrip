"""GitHub Issues rendering, hidden metadata, idempotence, and REST client (PRD B11.1)."""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any

import requests

from scrip.bm25 import tokenize
from scrip.config import ProfileConfig
from scrip.prompts_pack import build_chat_prompt_pack
from scrip.ranker import Pick
from scrip.topics import primary_topic

GITHUB_API_BASE = "https://api.github.com"
_META_RE = re.compile(r"<!--\s*scrip:meta\s+(\{.*?\})\s*-->", re.DOTALL)

SYSTEM_LABELS: tuple[str, ...] = (
    "scrip",
    "pick",
    "deep",
    "skim",
    "queued",
    "expired",
    "scrip-error",
    "source-health",
    "add-link",
)

DEFAULT_LABEL_COLORS: dict[str, str] = {
    "scrip": "1d76db",
    "pick": "0e8a16",
    "deep": "5319e7",
    "skim": "0075ca",
    "queued": "fef2c0",
    "expired": "cfd3d7",
    "scrip-error": "b60205",
    "source-health": "d93f0b",
    "add-link": "006b75",
    "region:india": "ff9933",
    "region:global": "0e8a16",
    "lane:fresh": "fbca04",
    "lane:thread": "d93f0b",
    "lane:archive": "c5def5",
    "lane:research": "006b75",
    "lane:queue": "fef2c0",
    "lane:added": "bfdadc",
}


class GitHubError(RuntimeError):
    """Raised when a GitHub API request fails."""


def build_issue_title(pick: Pick) -> str:
    """B11.1: `[deep] <title>` or `[skim] <title>`, title cut to 120 chars with '…' if longer."""
    raw = pick.item.title.strip()
    if len(raw) > 120:
        raw = raw[:119].rstrip() + "…"
    return f"[{pick.role}] {raw}"


def build_issue_labels(pick: Pick) -> list[str]:
    """B11.1: scrip, pick, role, kind:<kind>, region:<region>, lane:<lane>, [topic:<primary>]."""
    it = pick.item
    labels = [
        "scrip",
        "pick",
        pick.role,
        f"kind:{it.kind}",
        f"region:{it.region}",
        f"lane:{it.lane}",
    ]
    pt = primary_topic(it.topics)
    if pt:
        labels.append(f"topic:{pt}")
    return labels


def find_related_open_threads(
    pick: Pick,
    open_threads: list[dict[str, Any]] | None,
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """R32: return up to `limit` (3) open threads related to the pick (triggered_by first)."""
    threads = open_threads or []
    if not threads:
        return []
    by_id = {str(t.get("id") or ""): t for t in threads}
    related: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    trig = pick.item.triggered_by
    if trig and trig in by_id:
        related.append(by_id[trig])
        seen_ids.add(trig)

    item_tokens = set(tokenize(f"{pick.item.title} {pick.item.excerpt}"))
    scored_other: list[tuple[int, str, dict[str, Any]]] = []
    for th in threads:
        tid = str(th.get("id") or "")
        if not tid or tid in seen_ids:
            continue
        th_tokens = set(tokenize(str(th.get("concept") or "")))
        overlap = len(item_tokens & th_tokens)
        if overlap > 0:
            scored_other.append((-overlap, tid, th))

    scored_other.sort(key=lambda r: (r[0], r[1]))
    for _, tid, th in scored_other:
        if len(related) >= limit:
            break
        related.append(th)
        seen_ids.add(tid)

    return related[:limit]


def build_issue_metadata(
    pick: Pick,
    pick_date: date,
    profile: ProfileConfig,
    *,
    open_threads: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """B11.1: exact 17 meta JSON keys."""
    it = pick.item
    exp_days = (
        profile.daily.deep_expiry_days if pick.role == "deep" else profile.daily.skim_expiry_days
    )
    expires_on = (pick_date + timedelta(days=exp_days)).isoformat()
    return {
        "item_id": it.item_id,
        "title": it.title,
        "url": it.url,
        "source_id": it.source_id,
        "source_name": it.source_name or it.source_id,
        "kind": it.kind,
        "region": it.region,
        "tier": it.tier,
        "access": it.access,
        "topics": list(it.topics),
        "lane": it.lane,
        "role": pick.role,
        "pick_date": pick_date.isoformat(),
        "expires_on": expires_on,
        "thread_ids": (
            [str(t["id"]) for t in find_related_open_threads(pick, open_threads, limit=3)]
            if open_threads
            else ([it.triggered_by] if it.triggered_by else [])
        ),
        "why_picked": pick.why_picked,
        "excerpt": it.excerpt,
    }


def parse_issue_metadata(body: str) -> dict[str, Any] | None:
    """Extract hidden <!-- scrip:meta {...} --> JSON block from an issue body."""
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
    *,
    llm_degraded: bool = False,
    open_threads: list[dict[str, Any]] | None = None,
    recent_note_titles: list[str] | None = None,
) -> str:
    """Render exact B11.1 issue body including B11.4 prompt pack and meta JSON block."""
    it = pick.item
    threads = open_threads or []
    sname = it.source_name or it.source_id
    reading_str = f"{it.reading_minutes} min" if it.reading_minutes is not None else "unknown"
    topics_str = ", ".join(it.topics) if it.topics else "none"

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
    related = find_related_open_threads(pick, threads, limit=3)
    if related:
        for th in related:
            lines.append(f"- {th.get('id')}: {th.get('concept', '')}")
    else:
        lines.append("None")

    lines.append("")
    lines.append(
        build_chat_prompt_pack(
            pick,
            open_threads=threads,
            recent_note_titles=recent_note_titles,
        )
    )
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

    meta = build_issue_metadata(pick, pick_date, profile, open_threads=threads)
    meta_json = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    lines.append(f"<!-- scrip:meta {meta_json} -->")
    return "\n".join(lines)


class GitHubClient:
    """Minimal GitHub REST API client for Scrip issue operations."""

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

    def ensure_labels(self, labels: list[str] | tuple[str, ...]) -> None:
        """Create any missing repository labels (idempotent; 422 means already exists)."""
        for label in labels:
            if label in self._ensured_labels:
                continue
            color = DEFAULT_LABEL_COLORS.get(label, "ededed")
            resp = self.session.post(
                f"{GITHUB_API_BASE}/repos/{self.repo}/labels",
                headers=self._headers,
                json={"name": label, "color": color},
                timeout=20,
            )
            if resp.status_code in (200, 201, 422):
                self._ensured_labels.add(label)

    def list_scrip_issues(
        self, state: str = "all", per_page: int = 100, label: str = "scrip"
    ) -> list[dict[str, Any]]:
        """List recent issues with the given label (excluding PRs)."""
        resp = self.session.get(
            f"{GITHUB_API_BASE}/repos/{self.repo}/issues",
            headers=self._headers,
            params={"labels": label, "state": state, "per_page": per_page},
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


    def update_issue(
        self,
        issue_number: int,
        *,
        title: str | None = None,
        body: str | None = None,
        labels: list[str] | None = None,
    ) -> dict[str, Any]:
        """Update an issue's title, body, and/or labels."""
        payload: dict[str, Any] = {}
        if title is not None:
            payload["title"] = title
        if body is not None:
            payload["body"] = body
        if labels is not None:
            payload["labels"] = labels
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


def create_pick_issues_idempotent(
    picks: list[Pick],
    pick_date: date,
    profile: ProfileConfig,
    gh_client: GitHubClient,
    *,
    llm_degraded: bool = False,
    open_threads: list[dict[str, Any]] | None = None,
    recent_note_titles: list[str] | None = None,
) -> tuple[list[tuple[Pick, dict[str, Any]]], list[str]]:
    """Create pick issues idempotently per (pick_date, item_id) and per-date slot cap."""
    gh_client.ensure_labels(SYSTEM_LABELS)
    existing = gh_client.list_scrip_issues(state="all", per_page=100, label="scrip")
    today_str = pick_date.isoformat()

    existing_keys: set[tuple[str, str]] = set()
    open_item_ids: set[str] = set()
    existing_roles_today: dict[str, int] = {"deep": 0, "skim": 0}

    for issue in existing:
        meta = parse_issue_metadata(issue.get("body") or "")
        if not meta or not meta.get("item_id"):
            continue
        iid = str(meta["item_id"])
        pdate = str(meta.get("pick_date") or "")
        if pdate:
            existing_keys.add((pdate, iid))
        if str(issue.get("state") or "").lower() == "open":
            open_item_ids.add(iid)
        if pdate == today_str:
            role = str(meta.get("role") or "")
            if role in existing_roles_today:
                existing_roles_today[role] += 1

    role_limits = {
        "deep": profile.daily.deep_count,
        "skim": profile.daily.skim_count,
    }
    created: list[tuple[Pick, dict[str, Any]]] = []
    skipped_ids: list[str] = []

    for pick in picks:
        iid = pick.item.item_id
        key = (today_str, iid)
        role_used = existing_roles_today.get(pick.role, 0)
        role_cap = role_limits.get(pick.role, 0)
        if key in existing_keys or iid in open_item_ids or role_used >= role_cap:
            skipped_ids.append(iid)
            continue

        title = build_issue_title(pick)
        body = render_pick_issue_body(
            pick,
            pick_date=pick_date,
            profile=profile,
            llm_degraded=llm_degraded,
            open_threads=open_threads,
            recent_note_titles=recent_note_titles,
        )
        labels = build_issue_labels(pick)
        issue = gh_client.create_issue(title=title, body=body, labels=labels)
        created.append((pick, issue))
        existing_keys.add(key)
        open_item_ids.add(iid)
        existing_roles_today[pick.role] = role_used + 1

    return created, skipped_ids
