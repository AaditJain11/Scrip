"""arXiv Atom API client with defusedxml parsing, categories filter, and Scrip UA (R17, R18)."""

from __future__ import annotations

import re
import time
import urllib.parse
from collections.abc import Callable
from datetime import UTC, datetime

import requests
from defusedxml import ElementTree as ET

from scrip.models import Candidate
from scrip.sources.http import build_user_agent

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

_ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/([^v?#]+?)(?:v\d+)?(?:\.pdf)?$")
_BACKOFF_SCHEDULE = (5.0, 12.0, 25.0)


class ArxivError(RuntimeError):
    """Raised when arXiv API requests fail after retries."""


def extract_arxiv_id(raw_id_or_url: str) -> str:
    """Normalize an arXiv URL or ID by stripping version suffixes."""
    match = _ARXIV_ID_RE.search(raw_id_or_url.strip())
    if match:
        return match.group(1)
    cleaned = raw_id_or_url.strip().removeprefix("arxiv:")
    return re.sub(r"v\d+$", "", cleaned)


def parse_arxiv_feed(
    xml_text: str, lane: str = "research", triggered_by: str | None = None
) -> list[Candidate]:
    """Parse an arXiv Atom XML response safely with defusedxml (R17)."""
    root = ET.fromstring(xml_text)
    candidates: list[Candidate] = []

    for entry in root.findall(f"{ATOM_NS}entry"):
        raw_id = (entry.findtext(f"{ATOM_NS}id") or "").strip()
        if not raw_id:
            continue
        arxiv_id = extract_arxiv_id(raw_id)
        title = " ".join((entry.findtext(f"{ATOM_NS}title") or "").split())
        abstract = " ".join((entry.findtext(f"{ATOM_NS}summary") or "").split())
        published = (entry.findtext(f"{ATOM_NS}published") or "").strip()[:10]
        authors = [
            " ".join((a.findtext(f"{ATOM_NS}name") or "").split())
            for a in entry.findall(f"{ATOM_NS}author")
            if (a.findtext(f"{ATOM_NS}name") or "").strip()
        ]
        categories = [
            cat.attrib["term"]
            for cat in entry.findall(f"{ATOM_NS}category")
            if "term" in cat.attrib
        ]
        doi_elem = entry.find(f"{ARXIV_NS}doi")
        doi = doi_elem.text.strip() if doi_elem is not None and doi_elem.text else None

        url = f"https://arxiv.org/abs/{arxiv_id}"
        candidates.append(
            Candidate(
                paper_id=f"arxiv:{arxiv_id}",
                source="arxiv",
                title=title,
                authors=authors,
                abstract=abstract,
                published=published,
                venue="arXiv",
                citation_count=0,
                url=url,
                categories=categories,
                lane=lane,
                triggered_by=triggered_by,
                doi=doi,
                arxiv_id=arxiv_id,
            )
        )
    return candidates


def _parse_retry_after(headers: object, default_sec: float) -> float:
    if isinstance(headers, dict):
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw is not None:
            try:
                return max(float(raw), default_sec)
            except (TypeError, ValueError):
                pass
    return default_sec


class ArxivClient:
    """Rate-limited, cached arXiv API client using Scrip User-Agent (R18)."""

    def __init__(
        self,
        owner_github_username: str = "AaditJain11",
        session: requests.Session | None = None,
        min_interval_sec: float = 3.0,
        max_retries: int = 4,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.user_agent = build_user_agent(owner_github_username)
        self.session = session or requests.Session()
        self.min_interval_sec = min_interval_sec
        self.max_retries = max_retries
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._last_request_ts: float | None = None
        self._cache: dict[str, str] = {}

    def _throttle(self) -> None:
        if self._last_request_ts is not None and self.min_interval_sec > 0:
            elapsed = self._clock() - self._last_request_ts
            if elapsed < self.min_interval_sec:
                self._sleep(self.min_interval_sec - elapsed)
        self._last_request_ts = self._clock()

    def _get_xml(self, params: dict[str, str | int]) -> str:
        cache_key = urllib.parse.urlencode(sorted(params.items()))
        if cache_key in self._cache:
            return self._cache[cache_key]

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            self._throttle()
            retry_wait = _BACKOFF_SCHEDULE[min(attempt, len(_BACKOFF_SCHEDULE) - 1)]
            try:
                resp = self.session.get(
                    ARXIV_API_URL,
                    params=params,
                    headers={"User-Agent": self.user_agent},
                    timeout=30,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    retry_wait = _parse_retry_after(getattr(resp, "headers", None), retry_wait)
                    raise ArxivError(f"arXiv HTTP {resp.status_code}")
                resp.raise_for_status()
                self._cache[cache_key] = resp.text
                return resp.text
            except (requests.RequestException, ArxivError) as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    self._sleep(retry_wait)

        raise ArxivError(f"arXiv request failed after {self.max_retries} attempts: {last_exc}")

    def search_recent(
        self,
        categories: list[str],
        keywords: list[str] | None = None,
        max_results: int = 30,
        days: int = 7,
        now: datetime | None = None,
        lane: str = "research",
        fetch_size: int = 60,
    ) -> list[Candidate]:
        """Fetch recent arXiv papers in `categories`, filtered by `days` and optional `keywords`."""
        if not categories:
            return []

        cat_query = " OR ".join(f"cat:{c}" for c in categories)
        search_query = f"({cat_query})"
        xml_text = self._get_xml(
            {
                "search_query": search_query,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
                "start": 0,
                "max_results": max(fetch_size, max_results),
            }
        )
        candidates = parse_arxiv_feed(xml_text, lane=lane)

        ref_now = now or datetime.now(UTC)
        filtered: list[Candidate] = []
        kw_lower = [k.lower() for k in (keywords or []) if k.strip()]

        for cand in candidates:
            if cand.published:
                try:
                    pub_dt = datetime.strptime(cand.published, "%Y-%m-%d").replace(tzinfo=UTC)
                    if (ref_now - pub_dt).days > days:
                        continue
                except ValueError:
                    pass
            if kw_lower:
                haystack = f"{cand.title} {cand.abstract}".lower()
                if not any(kw in haystack for kw in kw_lower):
                    continue
            filtered.append(cand)
            if len(filtered) >= max_results:
                break

        return filtered

    def search_query(
        self,
        query: str,
        max_results: int = 10,
        lane: str = "thread",
        triggered_by: str | None = None,
        categories: list[str] | None = None,
    ) -> list[Candidate]:
        """Run an arXiv search query, optionally restricted to `categories` (R18)."""
        cleaned = query.strip()
        if not cleaned:
            return []
        if categories:
            cat_expr = " OR ".join(f"cat:{c}" for c in categories)
            expr = f"({cat_expr}) AND all:{cleaned}"
        else:
            expr = f"all:{cleaned}"
        xml_text = self._get_xml(
            {
                "search_query": expr,
                "sortBy": "relevance",
                "sortOrder": "descending",
                "start": 0,
                "max_results": max_results,
            }
        )
        return parse_arxiv_feed(xml_text, lane=lane, triggered_by=triggered_by)

    def get_by_id(self, arxiv_id: str, lane: str = "added") -> Candidate | None:
        """Fetch a single paper by arXiv ID."""
        clean_id = extract_arxiv_id(arxiv_id)
        if not clean_id:
            return None
        xml_text = self._get_xml({"id_list": clean_id})
        cands = parse_arxiv_feed(xml_text, lane=lane)
        return cands[0] if cands else None
