"""Handle add-link GitHub issues (PRD B11.5, B13.1, R11)."""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

from scrip.config import ProfileConfig, load_profile
from scrip.issues import (
    GitHubClient,
    build_issue_labels,
    build_issue_title,
    render_pick_issue_body,
)
from scrip.llm import GeminiClient
from scrip.models import Item
from scrip.notes import handle_issue_comment_event, list_recent_note_titles
from scrip.queue_mgmt import enqueue_item
from scrip.ranker import Pick
from scrip.sources.feeds import strip_html, truncate_excerpt
from scrip.sources.http import (
    MAX_HTML_BYTES,
    FetchError,
    PoliteHttpClient,
    RobotsDisallowedError,
)
from scrip.store import read_json, write_json_atomic
from scrip.topics import assign_topics_from_keywords
from scrip.urls import canonicalize_url

_FORM_SECTION_RE = re.compile(r"^###\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class AddLinkOutcome:
    action: str  # ignored, error, duplicate, queued, read_noted, read_pick
    message: str = ""
    item_id: str | None = None


def parse_add_link_form(body: str) -> dict[str, str]:
    """Parse GitHub Issue Form markdown sections into normalized field dict."""
    fields: dict[str, str] = {}
    matches = list(_FORM_SECTION_RE.finditer(body or ""))
    label_map = {
        "link (https url)": "url",
        "action": "mode",
        "region": "region",
        "kind": "kind",
        "understood": "understood",
        "gaps": "gaps",
    }
    for i, m in enumerate(matches):
        raw_label = m.group(1).strip().lower()
        key = label_map.get(raw_label)
        if not key:
            continue
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        val = body[start:end].strip()
        if val == "_No response_":
            val = ""
        fields[key] = val
    return fields


class _AddLinkMetaParser(HTMLParser):
    """Extract og:title, <title>, og:description, meta description, and rel=canonical."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_title = False
        self._title_parts: list[str] = []
        self.og_title: str | None = None
        self.og_desc: str | None = None
        self.meta_desc: str | None = None
        self.canonical_href: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        amap = {k.lower(): (v or "").strip() for k, v in attrs}
        if t == "title":
            self._in_title = True
        elif t == "meta":
            prop = amap.get("property", "").lower()
            name = amap.get("name", "").lower()
            content = amap.get("content", "")
            if not content:
                return
            if prop == "og:title" and not self.og_title:
                self.og_title = content
            elif prop == "og:description" and not self.og_desc:
                self.og_desc = content
            elif name == "description" and not self.meta_desc:
                self.meta_desc = content
        elif t == "link":
            rels = [r.lower() for r in amap.get("rel", "").split()]
            href = amap.get("href", "")
            if "canonical" in rels and href and not self.canonical_href:
                self.canonical_href = href

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)

    @property
    def title_text(self) -> str:
        return "".join(self._title_parts).strip()


def extract_add_link_metadata(
    html_text: str,
    page_url: str,
    *,
    max_excerpt_chars: int = 600,
) -> tuple[str | None, str, str]:
    """B11.5: og:title else <title>; og:description else description; same-host canonical."""
    parser = _AddLinkMetaParser()
    parser.feed(html_text)
    parser.close()

    raw_title = parser.og_title or parser.title_text
    title = strip_html(raw_title) if raw_title else ""
    final_title = title if title else None

    raw_desc = parser.og_desc or parser.meta_desc or ""
    cleaned_desc = strip_html(raw_desc) if raw_desc else ""
    excerpt, _ = truncate_excerpt(cleaned_desc, max_excerpt_chars) if cleaned_desc else ("", True)

    final_url = page_url
    if parser.canonical_href:
        resolved = urljoin(page_url, parser.canonical_href)
        orig_host = (urlsplit(page_url).hostname or "").lower()
        cand_parts = urlsplit(resolved)
        cand_host = (cand_parts.hostname or "").lower()
        if cand_parts.scheme.lower() in ("http", "https") and cand_host == orig_host:
            final_url = resolved

    return final_title, excerpt, final_url


def handle_add_link_event(
    event: dict[str, Any],
    profile: ProfileConfig,
    *,
    repo_root: Path = Path("."),
    http_client: PoliteHttpClient | None = None,
    gh_client: GitHubClient | None = None,
    llm_client: GeminiClient | None = None,
    now: datetime | None = None,
) -> AddLinkOutcome:
    """Process an `issues` opened event for an `add-link` issue (B11.5, R11)."""
    issue = event.get("issue") or {}
    if "pull_request" in issue:
        return AddLinkOutcome(action="ignored")
    sender = event.get("sender") or issue.get("user") or {}
    if sender.get("type") == "Bot":
        return AddLinkOutcome(action="ignored")
    if sender.get("login") != profile.owner_github_username:
        return AddLinkOutcome(action="ignored")

    labels = {
        str(lbl.get("name") or "").lower()
        for lbl in (issue.get("labels") or [])
        if isinstance(lbl, dict)
    }
    if "add-link" not in labels:
        return AddLinkOutcome(action="ignored")

    issue_number = int(issue.get("number") or 0)
    fields = parse_add_link_form(str(issue.get("body") or ""))
    raw_url = fields.get("url", "").strip()
    mode = fields.get("mode", "read").strip().lower()
    region = fields.get("region", "india").strip().lower()
    kind = fields.get("kind", "analysis").strip().lower()
    understood = fields.get("understood", "").strip()
    gaps = fields.get("gaps", "").strip()

    if not raw_url or mode not in ("read", "queue"):
        msg = "Invalid add-link form: URL and mode (`read` or `queue`) are required."
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
        return AddLinkOutcome(action="error", message=msg)

    http = http_client or PoliteHttpClient(
        profile.owner_github_username,
        timeout_seconds=profile.limits.fetch_timeout_seconds,
    )
    try:
        res = http.get(raw_url, max_bytes=MAX_HTML_BYTES, check_robots=True)
    except RobotsDisallowedError:
        msg = "This site's robots.txt disallows fetching this URL; nothing was saved."
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
        return AddLinkOutcome(action="error", message=msg)
    except FetchError as exc:
        msg = f"Could not fetch this URL ({str(exc)[:120]}); nothing was saved."
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
        return AddLinkOutcome(action="error", message=msg)

    html_text = res.content.decode("utf-8", errors="replace")
    title, excerpt, resolved_url = extract_add_link_metadata(
        html_text, res.url, max_excerpt_chars=profile.max_excerpt_chars
    )
    if not title:
        msg = "Could not read this page's title; nothing was saved."
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
        return AddLinkOutcome(action="error", message=msg)

    display_url, item_id = canonicalize_url(resolved_url)
    host = (urlsplit(display_url).hostname or "").lower().removeprefix("www.")
    tz = ZoneInfo(profile.timezone)
    ref_now = (now or datetime.now(tz)).astimezone(tz)
    today_date = ref_now.date()
    today_str = today_date.isoformat()
    why_picked = f"You added this link on {today_str}."

    topics = assign_topics_from_keywords(
        title,
        excerpt,
        profile.topics,
        profile.topic_keywords,
        topic_hints=[],
    )

    seen_path = repo_root / "seen.json"
    queue_path = repo_root / "queue.json"
    seen = read_json(seen_path, default={})
    queue = read_json(queue_path, default=[])
    if not isinstance(seen, dict):
        seen = {}
    if not isinstance(queue, list):
        queue = []

    if item_id in seen or any(str(q.get("item_id")) == item_id for q in queue):
        msg = f"Already seen or queued (`{item_id}`)."
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
            gh_client.close_issue(issue_number)
        return AddLinkOutcome(action="duplicate", message=msg, item_id=item_id)

    if mode == "queue":
        entry = {
            "item_id": item_id,
            "title": title,
            "url": display_url,
            "source_id": "user-added",
            "kind": kind,
            "region": region,
            "tier": "trusted",
            "access": "unknown",
            "topics": topics,
            "excerpt": excerpt,
            "queued_on": today_str,
            "promote": None,
        }
        added, msg = enqueue_item(queue, entry, queue_cap=profile.limits.queue_cap)
        if added:
            write_json_atomic(queue_path, queue)
            if gh_client is not None:
                gh_client.ensure_labels(["queued"])
                gh_client.add_labels(issue_number, ["queued"])
                gh_client.add_comment(issue_number, msg)
                gh_client.close_issue(issue_number)
            return AddLinkOutcome(action="queued", message=msg, item_id=item_id)
        if gh_client is not None:
            gh_client.add_comment(issue_number, msg)
        return AddLinkOutcome(action="error", message=msg, item_id=item_id)

    item = Item(
        item_id=item_id,
        url=display_url,
        title=title,
        source_id="user-added",
        published=today_str,
        excerpt=excerpt,
        kind=kind,
        region=region,
        tier="trusted",
        access="unknown",
        topics=topics,
        lane="added",
        source_name=host or "user-added",
    )
    pick = Pick(
        item=item,
        role="deep",
        score=1.0,
        adj_score=1.0,
        reason="",
        why_picked=why_picked,
    )
    threads = read_json(repo_root / "threads.json", default=[])
    open_threads = [
        t
        for t in (threads if isinstance(threads, list) else [])
        if t.get("status") in ("open", "stale")
    ]
    recent_titles = list_recent_note_titles(repo_root / "notes", limit=5)
    pick_body = render_pick_issue_body(
        pick,
        pick_date=today_date,
        profile=profile,
        open_threads=open_threads,
        recent_note_titles=recent_titles,
    )
    pick_labels = build_issue_labels(pick)
    pick_title = build_issue_title(pick)

    if understood or gaps:
        if understood and gaps:
            synth_comment = f"## Understood\n\n{understood}\n\n## Gaps\n\n{gaps}"
        elif understood:
            synth_comment = f"## Understood\n\n{understood}\n\nno gaps"
        else:
            synth_comment = f"## Understood\n\n\n\n## Gaps\n\n{gaps}"

        synth_event = {
            "action": "created",
            "issue": {
                "number": issue_number,
                "state": "open",
                "labels": [{"name": lbl} for lbl in pick_labels],
                "body": pick_body,
            },
            "comment": {
                "id": 0,
                "body": synth_comment,
                "user": {"login": profile.owner_github_username, "type": "User"},
            },
        }
        note_out = handle_issue_comment_event(
            synth_event,
            profile,
            repo_root=repo_root,
            gh_client=gh_client,
            llm_client=llm_client,
            now=ref_now,
        )
        return AddLinkOutcome(
            action="read_noted",
            message=note_out.confirmation,
            item_id=item_id,
        )

    if gh_client is not None:
        gh_client.ensure_labels(pick_labels)
        gh_client.update_issue(
            issue_number,
            title=pick_title,
            body=pick_body,
            labels=pick_labels,
        )
    return AddLinkOutcome(action="read_pick", message=pick_title, item_id=item_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scrip add-link issue handler")
    parser.add_argument("--root", default=".", help="Repository root directory")
    parser.add_argument(
        "--event-path",
        default=os.environ.get("GITHUB_EVENT_PATH", ""),
        help="Path to GitHub event JSON",
    )
    args = parser.parse_args(argv)
    if not args.event_path or not Path(args.event_path).exists():
        print("No GITHUB_EVENT_PATH found; exiting.")
        return 0

    base = Path(args.root)
    profile = load_profile(base / "profile.yaml")
    event = json.loads(Path(args.event_path).read_text(encoding="utf-8"))

    gh_token = os.environ.get("GITHUB_TOKEN") or ""
    gh_repo = os.environ.get("GITHUB_REPOSITORY") or ""
    gh = GitHubClient(repo=gh_repo, token=gh_token) if (gh_token and gh_repo) else None

    api_key = os.environ.get("GEMINI_API_KEY") or ""
    llm = GeminiClient(api_key=api_key, config=profile.llm) if api_key else None

    outcome = handle_add_link_event(
        event,
        profile,
        repo_root=base,
        gh_client=gh,
        llm_client=llm,
    )
    print(json.dumps({"action": outcome.action, "item_id": outcome.item_id}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
