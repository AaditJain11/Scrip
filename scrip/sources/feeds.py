"""RSS/Atom feed fetching, parsing, excerpt cleaning, and feed discovery."""

from __future__ import annotations

import calendar
import html
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

import feedparser

from scrip.config import SourceConfig
from scrip.models import Item
from scrip.sources.http import MAX_FEED_BYTES, MAX_HTML_BYTES, FetchError, PoliteHttpClient
from scrip.urls import canonicalize_url, upgrade_to_https

_AUDIO_VIDEO_HOSTS = frozenset(
    (
        "youtube.com",
        "youtu.be",
        "open.spotify.com",
        "podcasts.apple.com",
        "soundcloud.com",
    )
)

_FEED_MIME_TYPES = frozenset(("application/rss+xml", "application/atom+xml"))


class _HTMLStripper(HTMLParser):
    """Stdlib HTML tag stripper ignoring script/style blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style"):
            self._skip_depth += 1
        elif self._skip_depth == 0:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0:
            self._parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def handle_entityref(self, name: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(f"&#{name};")

    def get_text(self) -> str:
        raw = html.unescape("".join(self._parts))
        return " ".join(raw.split()).strip()


def strip_html(raw_html: str) -> str:
    """Strip HTML tags, unescape entities, and collapse whitespace (B8.2)."""
    if not raw_html:
        return ""
    parser = _HTMLStripper()
    parser.feed(raw_html)
    parser.close()
    return parser.get_text()


def truncate_excerpt(text: str, max_chars: int) -> tuple[str, bool]:
    """Cut at the last space at or before max_chars, append '…', and return (excerpt, thin)."""
    cleaned = " ".join(text.split()).strip()
    if len(cleaned) > max_chars:
        cut = cleaned[:max_chars]
        last_space = cut.rfind(" ")
        if last_space > 0:
            cut = cut[:last_space]
        cleaned = cut.rstrip() + "…"
    thin = len(cleaned) < 40
    return cleaned, thin


def compute_reading_minutes(full_content_html: str | None) -> int | None:
    """Compute reading minutes from full content (words / 220, ceil, min 1), or None (B8.2)."""
    if not full_content_html:
        return None
    plain = strip_html(full_content_html)
    words = len(plain.split())
    if words == 0:
        return None
    return max(1, math.ceil(words / 220))


def _is_audio_video_item(url: str, entry: dict[str, Any]) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    bare_host = host[4:] if host.startswith("www.") else host
    if bare_host in _AUDIO_VIDEO_HOSTS:
        return True
    for enc in entry.get("enclosures") or []:
        mime = str(enc.get("type") or "").strip().lower()
        if mime.startswith("audio/") or mime.startswith("video/"):
            return True
    return False


def _entry_published_date(entry: dict[str, Any], tz: ZoneInfo) -> str | None:
    parsed_time = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed_time:
        return None
    try:
        ts = calendar.timegm(parsed_time)
        dt = datetime.fromtimestamp(ts, tz=UTC).astimezone(tz)
        return dt.strftime("%Y-%m-%d")
    except (OverflowError, OSError, TypeError, ValueError):
        return None


@dataclass
class FeedParseResult:
    items: list[Item]
    entries_parsed: int
    declared_language: str | None
    has_full_content: bool
    warnings: list[str]
    feed_title: str | None = None
    feed_link: str | None = None


def parse_feed_bytes(
    raw_bytes: bytes,
    source: SourceConfig,
    *,
    timezone: str = "Asia/Kolkata",
    max_excerpt_chars: int = 600,
    max_items: int = 50,
) -> FeedParseResult:
    """Parse feed bytes into normalized Item objects (B7.2, B8.1–B8.3, D5, D9)."""
    parsed = feedparser.parse(raw_bytes)
    entries = list(parsed.get("entries") or [])
    bozo = bool(parsed.get("bozo"))
    bozo_exc = parsed.get("bozo_exception")

    if bozo and bozo_exc is not None and len(entries) == 0:
        raise FetchError(f"Malformed feed for '{source.id}': {bozo_exc}")

    feed_meta = parsed.get("feed") or {}
    raw_lang = str(feed_meta.get("language") or "").strip()
    declared_lang = raw_lang or None
    warnings: list[str] = []

    if declared_lang and not declared_lang.lower().startswith("en"):
        warnings.append(
            f"Skipped source '{source.id}': non-English feed language '{declared_lang}'"
        )
        return FeedParseResult(
            items=[],
            entries_parsed=len(entries),
            declared_language=declared_lang,
            has_full_content=False,
            warnings=warnings,
            feed_title=(feed_meta.get("title") or "").strip() or None,
            feed_link=(feed_meta.get("link") or "").strip() or None,
        )

    tz = ZoneInfo(timezone)
    items: list[Item] = []
    has_full_content = False

    for entry in entries[:max_items]:
        title = strip_html(str(entry.get("title") or ""))
        raw_link = str(entry.get("link") or "").strip()
        if not title or not raw_link:
            continue

        try:
            display_url, item_id = canonicalize_url(raw_link)
        except ValueError:
            continue

        if _is_audio_video_item(display_url, entry):
            continue

        content_list = entry.get("content") or []
        full_content_raw: str | None = None
        if content_list and isinstance(content_list, list):
            first_block = content_list[0]
            if isinstance(first_block, dict) and first_block.get("value"):
                full_content_raw = str(first_block["value"])
                has_full_content = True

        summary_raw = str(entry.get("summary") or entry.get("description") or "").strip()
        excerpt_source = summary_raw if summary_raw else (full_content_raw or "")
        excerpt_plain = strip_html(excerpt_source)
        excerpt, thin = truncate_excerpt(excerpt_plain, max_excerpt_chars)
        reading_minutes = compute_reading_minutes(full_content_raw)
        # Discard full content immediately (B8.2)
        del full_content_raw

        published = _entry_published_date(entry, tz)

        items.append(
            Item(
                item_id=item_id,
                url=display_url,
                title=title,
                source_id=source.id,
                published=published,
                excerpt=excerpt,
                kind=source.default_kind,
                region=source.region,
                tier=source.tier,
                access=source.access,
                topics=[],
                reading_minutes=reading_minutes,
                lane="fresh",
                triggered_by=None,
                thin_excerpt=thin,
                source_name=source.name,
            )
        )

    return FeedParseResult(
        items=items,
        entries_parsed=len(entries),
        declared_language=declared_lang,
        has_full_content=has_full_content,
        warnings=warnings,
        feed_title=(feed_meta.get("title") or "").strip() or None,
        feed_link=(feed_meta.get("link") or "").strip() or None,
    )


class _FeedLinkParser(HTMLParser):
    """Extract <link rel="alternate" type="application/rss+xml|atom+xml"> elements."""

    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "link":
            return
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs}
        rel_tokens = attr_map.get("rel", "").lower().split()
        link_type = attr_map.get("type", "").lower().split(";", 1)[0].strip()
        href = attr_map.get("href", "")
        if "alternate" in rel_tokens and link_type in _FEED_MIME_TYPES and href:
            self.links.append((href, attr_map.get("title", "")))


def discover_feed_url_from_html(html_text: str, homepage: str, source_name: str) -> str | None:
    """Pick the best alternate RSS/Atom feed link per B12."""
    parser = _FeedLinkParser()
    parser.feed(html_text)
    parser.close()
    if not parser.links:
        return None

    name_low = source_name.lower()
    chosen_href = parser.links[0][0]
    for href, title in parser.links:
        if name_low in title.lower():
            chosen_href = href
            break

    resolved = urljoin(homepage, chosen_href)
    try:
        return upgrade_to_https(resolved)
    except ValueError:
        return None


def discover_feed_url(http: PoliteHttpClient, source: SourceConfig) -> str | None:
    """Fetch source homepage under robots rules and discover its RSS/Atom feed URL (B12)."""
    res = http.get(source.homepage, max_bytes=MAX_HTML_BYTES, check_robots=True)
    html_text = res.content.decode("utf-8", errors="replace")
    return discover_feed_url_from_html(html_text, source.homepage, source.name)


@dataclass
class FeedFetchOutcome:
    source_id: str
    status_code: int | None
    content_type: str
    not_modified: bool
    etag: str | None
    last_modified: str | None
    parse_result: FeedParseResult | None
    error: str | None = None


def fetch_source_feed(
    http: PoliteHttpClient,
    source: SourceConfig,
    *,
    etag: str | None = None,
    last_modified: str | None = None,
    timezone: str = "Asia/Kolkata",
    max_excerpt_chars: int = 600,
    max_items: int = 50,
    feed_url_override: str | None = None,
) -> FeedFetchOutcome:
    """Fetch and parse a single source feed (no robots check for owner-listed feeds, B7.1)."""
    target_url = feed_url_override or source.feed_url
    if not target_url:
        return FeedFetchOutcome(
            source_id=source.id,
            status_code=None,
            content_type="",
            not_modified=False,
            etag=etag,
            last_modified=last_modified,
            parse_result=None,
            error="no feed_url configured",
        )

    try:
        res = http.get(
            target_url,
            max_bytes=MAX_FEED_BYTES,
            check_robots=False,
            etag=etag,
            last_modified=last_modified,
        )
    except FetchError as exc:
        return FeedFetchOutcome(
            source_id=source.id,
            status_code=None,
            content_type="",
            not_modified=False,
            etag=etag,
            last_modified=last_modified,
            parse_result=None,
            error=str(exc)[:200],
        )

    if res.not_modified:
        return FeedFetchOutcome(
            source_id=source.id,
            status_code=304,
            content_type=res.content_type,
            not_modified=True,
            etag=res.etag,
            last_modified=res.last_modified,
            parse_result=FeedParseResult(
                items=[],
                entries_parsed=0,
                declared_language=None,
                has_full_content=False,
                warnings=[],
            ),
        )

    try:
        parsed = parse_feed_bytes(
            res.content,
            source,
            timezone=timezone,
            max_excerpt_chars=max_excerpt_chars,
            max_items=max_items,
        )
    except FetchError as exc:
        return FeedFetchOutcome(
            source_id=source.id,
            status_code=res.status_code,
            content_type=res.content_type,
            not_modified=False,
            etag=res.etag,
            last_modified=res.last_modified,
            parse_result=None,
            error=str(exc)[:200],
        )

    return FeedFetchOutcome(
        source_id=source.id,
        status_code=res.status_code,
        content_type=res.content_type,
        not_modified=False,
        etag=res.etag,
        last_modified=res.last_modified,
        parse_result=parsed,
    )
