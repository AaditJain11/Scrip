"""URL canonicalization and item ID generation (PRD B8.1)."""

from __future__ import annotations

import hashlib
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from scrip.sources.arxiv import extract_arxiv_id

_TRACKING_EXACT = frozenset(
    (
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "igshid",
        "ref_src",
        "_hsenc",
        "_hsmi",
        "mkt_tok",
    )
)

_ARXIV_HOST_RE = re.compile(r"(?:^|\.)arxiv\.org$", re.IGNORECASE)
_MULTI_SLASH_RE = re.compile(r"/{2,}")


def _is_tracking_param(name: str) -> bool:
    low = name.lower()
    return low.startswith("utm_") or low in _TRACKING_EXACT


def canonicalize_url(raw_url: str) -> tuple[str, str]:
    """Return (display_url, item_id) following PRD B8.1 exactly."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("URL must not be empty")

    if cleaned.lower().startswith("arxiv:"):
        aid = extract_arxiv_id(cleaned)
        return f"https://arxiv.org/abs/{aid}", f"arxiv:{aid}"

    parts = urlsplit(cleaned)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: '{parts.scheme}'")
    if not parts.hostname:
        raise ValueError(f"URL missing host: '{raw_url}'")

    host = parts.hostname.lower()
    if _ARXIV_HOST_RE.search(host) and ("/abs/" in parts.path or "/pdf/" in parts.path):
        aid = extract_arxiv_id(cleaned)
        return f"https://arxiv.org/abs/{aid}", f"arxiv:{aid}"

    port = parts.port
    if port in (80, 443) or port is None:
        netloc = host
    else:
        netloc = f"{host}:{port}"

    path = _MULTI_SLASH_RE.sub("/", parts.path or "/")
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    params = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_tracking_param(k)
    ]
    params.sort(key=lambda kv: (kv[0], kv[1]))
    query = urlencode(params, doseq=True)

    display_url = urlunsplit(("https", netloc, path, query, ""))

    key_host = host[4:] if host.startswith("www.") else host
    key_netloc = key_host if port in (80, 443, None) else f"{key_host}:{port}"
    key = urlunsplit(("", key_netloc, path, query, "")).lstrip("/")

    item_id = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return display_url, item_id


def upgrade_to_https(raw_url: str) -> str:
    """Validate http(s) scheme and upgrade http to https (B7.1, R7)."""
    cleaned = raw_url.strip()
    parts = urlsplit(cleaned)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"Only http(s) URLs are allowed: '{raw_url}'")
    if scheme == "http":
        return urlunsplit(("https", parts.netloc, parts.path, parts.query, parts.fragment))
    return cleaned
