"""Polite HTTP client enforcing B7.1 and B17 R7 rules."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import requests

MAX_FEED_BYTES = 5 * 1024 * 1024
MAX_HTML_BYTES = 1 * 1024 * 1024
MAX_SITEMAP_BYTES = 10 * 1024 * 1024

_RETRY_5XX_DELAYS = (2.0, 5.0)
_RETRY_5XX_STATUSES = frozenset((500, 502, 503, 504))
_MAX_REDIRECTS = 5
_MAX_RETRY_AFTER = 30.0
_DEFAULT_RETRY_AFTER = 2.0


class FetchError(RuntimeError):
    """Raised when an HTTP fetch fails under B7.1 rules."""


class RobotsDisallowedError(FetchError):
    """Raised when robots.txt disallows fetching a URL."""


class SizeLimitExceededError(FetchError):
    """Raised when a streamed response exceeds its byte cap."""


@dataclass(frozen=True)
class FetchResult:
    url: str
    status_code: int
    content: bytes
    content_type: str
    etag: str | None
    last_modified: str | None
    not_modified: bool = False


def build_user_agent(owner_github_username: str) -> str:
    """Build the exact B7.1 User-Agent string."""
    return f"Scrip/1.0 (personal reading tool; +https://github.com/{owner_github_username})"


def _parse_retry_after(headers: object) -> float:
    if isinstance(headers, dict):
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw is not None:
            try:
                val = float(raw)
                return max(0.0, min(val, _MAX_RETRY_AFTER))
            except (TypeError, ValueError):
                pass
    return _DEFAULT_RETRY_AFTER


def _extract_first_sitemap(robots_text: str) -> str | None:
    for line in robots_text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("sitemap:"):
            url = stripped.split(":", 1)[1].strip()
            if url.startswith(("http://", "https://")):
                if url.startswith("http://"):
                    url = "https://" + url[len("http://") :]
                return url
    return None


class PoliteHttpClient:
    """HTTP client enforcing User-Agent, pacing, retries, size caps, and robots.txt."""

    def __init__(
        self,
        owner_github_username: str,
        *,
        timeout_seconds: int = 15,
        session: requests.Session | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        min_host_interval: float = 1.0,
    ) -> None:
        self.user_agent = build_user_agent(owner_github_username)
        self.timeout = (timeout_seconds, timeout_seconds)
        self.session = session or requests.Session()
        if hasattr(self.session, "max_redirects"):
            self.session.max_redirects = _MAX_REDIRECTS
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._min_host_interval = min_host_interval
        self._last_host_ts: dict[str, float] = {}
        self._robots_cache: dict[str, tuple[RobotFileParser | None, bool, str | None]] = {}

    def _pace(self, host: str) -> None:
        now = self._clock()
        last = self._last_host_ts.get(host)
        if last is not None and self._min_host_interval > 0:
            elapsed = now - last
            if elapsed < self._min_host_interval:
                self._sleep(self._min_host_interval - elapsed)
        self._last_host_ts[host] = self._clock()

    def _normalize_target(self, url: str) -> tuple[str, str]:
        parts = urlsplit(url.strip())
        scheme = parts.scheme.lower()
        if scheme not in ("http", "https") or not parts.hostname:
            raise FetchError(f"Unsupported or invalid URL: '{url}'")
        if scheme == "http":
            url = "https://" + url.strip()[len("http://") :]
        else:
            url = url.strip()
        return url, parts.hostname.lower()

    def _read_bounded(self, resp: requests.Response, max_bytes: int) -> bytes:
        chunks: list[bytes] = []
        total = 0
        if hasattr(resp, "iter_content"):
            for chunk in resp.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise SizeLimitExceededError(
                        f"Response exceeded size limit of {max_bytes} bytes"
                    )
                chunks.append(chunk)
            return b"".join(chunks)
        raw = getattr(resp, "content", b"") or b""
        if len(raw) > max_bytes:
            raise SizeLimitExceededError(f"Response exceeded size limit of {max_bytes} bytes")
        return bytes(raw)

    def _fetch_raw(
        self,
        url: str,
        *,
        max_bytes: int,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> FetchResult:
        target_url, host = self._normalize_target(url)
        headers: dict[str, str] = {"User-Agent": self.user_agent}
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified

        attempt_5xx = 0
        saw_429 = False

        while True:
            self._pace(host)
            try:
                resp = self.session.get(
                    target_url,
                    headers=headers,
                    timeout=self.timeout,
                    stream=True,
                    allow_redirects=True,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt_5xx < len(_RETRY_5XX_DELAYS):
                    self._sleep(_RETRY_5XX_DELAYS[attempt_5xx])
                    attempt_5xx += 1
                    continue
                raise FetchError(f"Network error fetching {target_url}: {exc}") from exc
            except requests.RequestException as exc:
                raise FetchError(f"Request error fetching {target_url}: {exc}") from exc

            status = resp.status_code
            resp_headers = getattr(resp, "headers", None) or {}
            ctype = str(resp_headers.get("Content-Type") or resp_headers.get("content-type") or "")
            resp_etag = resp_headers.get("ETag") or resp_headers.get("etag")
            resp_lm = resp_headers.get("Last-Modified") or resp_headers.get("last-modified")

            if status == 304:
                return FetchResult(
                    url=target_url,
                    status_code=304,
                    content=b"",
                    content_type=ctype,
                    etag=resp_etag or etag,
                    last_modified=resp_lm or last_modified,
                    not_modified=True,
                )

            if status == 429:
                if not saw_429:
                    saw_429 = True
                    self._sleep(_parse_retry_after(resp_headers))
                    continue
                raise FetchError(f"HTTP 429 rate limited twice for {target_url}")

            if status in _RETRY_5XX_STATUSES:
                if attempt_5xx < len(_RETRY_5XX_DELAYS):
                    self._sleep(_RETRY_5XX_DELAYS[attempt_5xx])
                    attempt_5xx += 1
                    continue
                raise FetchError(f"HTTP {status} for {target_url} after retries")

            if 400 <= status < 500:
                raise FetchError(f"HTTP {status} for {target_url}")

            if not (200 <= status < 300):
                raise FetchError(f"Unexpected HTTP {status} for {target_url}")

            content = self._read_bounded(resp, max_bytes)
            return FetchResult(
                url=getattr(resp, "url", target_url) or target_url,
                status_code=status,
                content=content,
                content_type=ctype,
                etag=resp_etag,
                last_modified=resp_lm,
                not_modified=False,
            )

    def get_robots(self, url: str) -> tuple[RobotFileParser | None, bool, str | None]:
        """Fetch and cache /robots.txt for the URL's host.

        Returns (parser_or_none, allow_all_on_none, first_sitemap_url).
        4xx => allowed; 5xx or network error => disallowed for this run.
        """
        _, host = self._normalize_target(url)
        if host in self._robots_cache:
            return self._robots_cache[host]

        robots_url = f"https://{host}/robots.txt"
        self._pace(host)
        try:
            resp = self.session.get(
                robots_url,
                headers={"User-Agent": self.user_agent},
                timeout=self.timeout,
                stream=True,
                allow_redirects=True,
            )
        except requests.RequestException:
            result = (None, False, None)
            self._robots_cache[host] = result
            return result

        status = resp.status_code
        if 400 <= status < 500:
            result = (None, True, None)
            self._robots_cache[host] = result
            return result
        if status >= 500 or not (200 <= status < 300):
            result = (None, False, None)
            self._robots_cache[host] = result
            return result

        try:
            raw = self._read_bounded(resp, MAX_HTML_BYTES)
        except SizeLimitExceededError:
            result = (None, False, None)
            self._robots_cache[host] = result
            return result

        text = raw.decode("utf-8", errors="replace")
        rp = RobotFileParser()
        rp.set_url(robots_url)
        rp.parse(text.splitlines())
        sitemap = _extract_first_sitemap(text)
        result = (rp, True, sitemap)
        self._robots_cache[host] = result
        return result

    def is_allowed_by_robots(self, url: str) -> bool:
        target_url, _ = self._normalize_target(url)
        rp, allow_on_none, _ = self.get_robots(target_url)
        if rp is None:
            return allow_on_none
        return rp.can_fetch(self.user_agent, target_url)

    def discover_sitemap(self, url: str) -> str | None:
        _, _, sitemap = self.get_robots(url)
        return sitemap

    def get(
        self,
        url: str,
        *,
        max_bytes: int,
        check_robots: bool,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> FetchResult:
        """Fetch a URL with optional robots.txt enforcement."""
        target_url, _ = self._normalize_target(url)
        if check_robots and not self.is_allowed_by_robots(target_url):
            raise RobotsDisallowedError(f"Disallowed by robots.txt: {target_url}")
        return self._fetch_raw(
            target_url,
            max_bytes=max_bytes,
            etag=etag,
            last_modified=last_modified,
        )
