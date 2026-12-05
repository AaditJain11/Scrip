"""Sitemap XML crawler and HTML metadata extractor (PRD B7.1, FR-IDX-1/2, R12)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from html.parser import HTMLParser

import defusedxml.ElementTree as ET

from scrip.sources.feeds import strip_html, truncate_excerpt
from scrip.sources.http import (
    MAX_HTML_BYTES,
    MAX_SITEMAP_BYTES,
    FetchError,
    PoliteHttpClient,
    RobotsDisallowedError,
)

logger = logging.getLogger(__name__)

_ISO_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


class SitemapError(RuntimeError):
    """Raised when sitemap XML cannot be parsed."""


@dataclass(frozen=True)
class SitemapEntry:
    url: str
    lastmod: str | None


@dataclass(frozen=True)
class PageMeta:
    title: str | None
    description: str
    published: str | None


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1].lower()
    return tag.lower()


def _extract_iso_date(raw: str | None) -> str | None:
    if not raw:
        return None
    m = _ISO_DATE_RE.search(raw.strip())
    return m.group(1) if m else None


def parse_sitemap_xml(xml_bytes: bytes) -> tuple[list[SitemapEntry], list[str]]:
    """Parse sitemap XML via defusedxml.

    Returns (url_entries, child_sitemap_urls).
    """
    try:
        root = ET.fromstring(xml_bytes)
    except Exception as exc:
        raise SitemapError(f"Malformed sitemap XML: {exc}") from exc

    root_name = _local_tag(root.tag)
    if root_name == "sitemapindex":
        children: list[str] = []
        for child in root:
            if _local_tag(child.tag) != "sitemap":
                continue
            for sub in child:
                if _local_tag(sub.tag) == "loc" and sub.text and sub.text.strip():
                    loc = sub.text.strip()
                    if loc.startswith(("http://", "https://")):
                        children.append(loc)
                    break
        return [], children

    if root_name == "urlset":
        entries: list[SitemapEntry] = []
        for child in root:
            if _local_tag(child.tag) != "url":
                continue
            loc_val = ""
            lastmod_val: str | None = None
            for sub in child:
                sname = _local_tag(sub.tag)
                if sname == "loc" and sub.text:
                    loc_val = sub.text.strip()
                elif sname == "lastmod" and sub.text:
                    lastmod_val = _extract_iso_date(sub.text)
            if loc_val.startswith(("http://", "https://")):
                entries.append(SitemapEntry(url=loc_val, lastmod=lastmod_val))
        return entries, []

    raise SitemapError(f"Unsupported sitemap root element: <{root_name}>")


def fetch_sitemap_entries(
    http: PoliteHttpClient,
    sitemap_url: str,
    *,
    max_entries: int = 5000,
    max_depth: int = 2,
) -> tuple[list[SitemapEntry], list[str]]:
    """Fetch a sitemap (and nested sitemapindex up to max_depth) respecting robots.txt."""
    entries: list[SitemapEntry] = []
    warnings: list[str] = []
    visited: set[str] = set()

    def _walk(url: str, depth: int) -> None:
        if url in visited or len(entries) >= max_entries:
            return
        visited.add(url)
        try:
            res = http.get(url, max_bytes=MAX_SITEMAP_BYTES, check_robots=True)
        except RobotsDisallowedError as exc:
            msg = f"sitemap_robots_disallowed:{url}:{str(exc)[:100]}"
            logger.warning(msg)
            warnings.append(msg)
            return
        except FetchError as exc:
            msg = f"sitemap_fetch_failed:{url}:{str(exc)[:100]}"
            logger.warning(msg)
            warnings.append(msg)
            return

        try:
            page_entries, child_sitemaps = parse_sitemap_xml(res.content)
        except SitemapError as exc:
            msg = f"sitemap_parse_failed:{url}:{str(exc)[:100]}"
            logger.warning(msg)
            warnings.append(msg)
            return

        for ent in page_entries:
            if len(entries) >= max_entries:
                break
            entries.append(ent)

        if child_sitemaps and depth < max_depth:
            for child_url in child_sitemaps:
                if len(entries) >= max_entries:
                    break
                _walk(child_url, depth + 1)

    _walk(sitemap_url, 0)
    return entries, warnings


class _HtmlMetaParser(HTMLParser):
    """Extract only title, meta description, and publication date; discard body text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_title = False
        self._title_parts: list[str] = []
        self.og_title: str | None = None
        self.meta_desc: str | None = None
        self.og_desc: str | None = None
        self.published: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs}
        if t == "title":
            self._in_title = True
        elif t == "meta":
            name = attr_map.get("name", "").lower()
            prop = attr_map.get("property", "").lower()
            content = attr_map.get("content", "")
            if not content:
                return
            if prop == "og:title" and not self.og_title:
                self.og_title = content
            elif name == "description" and not self.meta_desc:
                self.meta_desc = content
            elif prop == "og:description" and not self.og_desc:
                self.og_desc = content
            elif (
                prop in ("article:published_time", "og:published_time")
                or name in ("pubdate", "publishdate", "date", "dc.date.issued")
            ) and not self.published:
                self.published = _extract_iso_date(content)
        elif t == "time" and not self.published:
            dt = attr_map.get("datetime", "")
            if dt:
                self.published = _extract_iso_date(dt)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)

    @property
    def title_text(self) -> str:
        return "".join(self._title_parts).strip()


def extract_html_metadata(html_text: str, *, max_excerpt_chars: int = 600) -> PageMeta:
    """Extract title, bounded meta description, and published date from HTML."""
    parser = _HtmlMetaParser()
    parser.feed(html_text)
    parser.close()

    raw_title = parser.og_title or parser.title_text
    cleaned_title = strip_html(raw_title) if raw_title else ""
    title = cleaned_title if cleaned_title else None

    raw_desc = parser.meta_desc or parser.og_desc or ""
    cleaned_desc = strip_html(raw_desc) if raw_desc else ""
    desc, _ = truncate_excerpt(cleaned_desc, max_excerpt_chars) if cleaned_desc else ("", True)

    return PageMeta(title=title, description=desc, published=parser.published)


def fetch_page_metadata(
    http: PoliteHttpClient,
    url: str,
    *,
    max_excerpt_chars: int = 600,
) -> PageMeta:
    """Fetch an HTML page under B7.1 rules and immediately discard the body after metadata."""
    res = http.get(url, max_bytes=MAX_HTML_BYTES, check_robots=True)
    html_text = res.content.decode("utf-8", errors="replace")
    return extract_html_metadata(html_text, max_excerpt_chars=max_excerpt_chars)
