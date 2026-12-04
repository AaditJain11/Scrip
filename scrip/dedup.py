"""Item cleaning, de-duplication, and exclusions in exact B8.6 order."""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from typing import Any
from urllib.parse import urlsplit

from scrip.models import Item
from scrip.topics import clean_expired_steering, primary_topic

_AUDIO_VIDEO_HOSTS = frozenset(
    (
        "youtube.com",
        "youtu.be",
        "open.spotify.com",
        "podcasts.apple.com",
        "soundcloud.com",
    )
)

_TIER_RANK = {"core": 3, "trusted": 2, "experimental": 1}
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_title_tokens(title: str, source_name: str = "") -> list[str]:
    """Normalize title per B8.6 step 3 and return tokens of length >= 2."""
    text = unicodedata.normalize("NFKC", title).lower().strip()
    if source_name.strip():
        src_pat = re.escape(unicodedata.normalize("NFKC", source_name).lower().strip())
        text = re.sub(rf"\s+[|\-]\s+{src_pat}\s*$", "", text)
    text = _NON_ALNUM_RE.sub(" ", text)
    text = " ".join(text.split())
    return [tok for tok in text.split() if len(tok) >= 2]


def _prefer_item(a: Item, b: Item) -> Item:
    """Keep higher tier, then longer excerpt, then earlier published, then item_id."""
    key_a = (
        -_TIER_RANK.get(a.tier, 0),
        -len(a.excerpt),
        a.published or "9999-99-99",
        a.item_id,
    )
    key_b = (
        -_TIER_RANK.get(b.tier, 0),
        -len(b.excerpt),
        b.published or "9999-99-99",
        b.item_id,
    )
    return a if key_a <= key_b else b


def _dates_within_window(d1: str | None, d2: str | None, window_days: int) -> bool:
    if not d1 or not d2:
        return False
    try:
        dt1 = date.fromisoformat(d1[:10])
        dt2 = date.fromisoformat(d2[:10])
    except ValueError:
        return False
    return abs((dt1 - dt2).days) <= window_days


def _host_matches(host: str, domain: str) -> bool:
    h = host.lower().removeprefix("www.")
    d = domain.lower().removeprefix("www.")
    return h == d or h.endswith("." + d)


def clean_dedup_exclude(
    items: list[Item],
    *,
    today_str: str,
    seen: dict[str, dict[str, Any]],
    queue: list[dict[str, Any]],
    steering: dict[str, Any],
    blocked_domains: list[str],
    blocked_keywords: list[str],
    allow_paywalled: bool = False,
    title_jaccard: float = 0.8,
    dedup_window_days: int = 3,
    exclude_queue: bool = True,
) -> list[Item]:
    """Run B8.6 steps 1 to 4 in exact order."""
    today = date.fromisoformat(today_str)
    active_steering = clean_expired_steering(steering, today_str)
    muted_topics = set(active_steering["mute"].keys())
    queue_ids = {str(q.get("item_id", "")) for q in queue}

    kw_patterns = [
        re.compile(rf"(?<!\w){re.escape(kw.lower())}(?!\w)")
        for kw in blocked_keywords
        if kw.strip()
    ]

    # Step 1: Drop invalid, audio/video, blocked domains, blocked keywords
    step1: list[Item] = []
    for it in items:
        if not it.title.strip() or not it.url.strip():
            continue
        host = (urlsplit(it.url).hostname or "").lower().removeprefix("www.")
        if host in _AUDIO_VIDEO_HOSTS:
            continue
        if any(_host_matches(host, d) for d in blocked_domains):
            continue
        haystack = f"{it.title} {it.excerpt}".lower()
        if any(pat.search(haystack) for pat in kw_patterns):
            continue
        step1.append(it)

    # Step 2: Deduplicate by item_id
    by_id: dict[str, Item] = {}
    for it in step1:
        if it.item_id in by_id:
            by_id[it.item_id] = _prefer_item(by_id[it.item_id], it)
        else:
            by_id[it.item_id] = it
    step2 = list(by_id.values())

    # Step 3: Deduplicate by title similarity within dedup_window_days
    kept: list[Item] = []
    kept_tokens: list[set[str]] = []
    for it in step2:
        toks = set(normalize_title_tokens(it.title, it.source_name))
        merged = False
        if len(toks) >= 4:
            for idx, existing in enumerate(kept):
                ex_toks = kept_tokens[idx]
                if len(ex_toks) < 4:
                    continue
                if not _dates_within_window(it.published, existing.published, dedup_window_days):
                    continue
                union = toks | ex_toks
                jaccard = len(toks & ex_toks) / len(union) if union else 0.0
                if jaccard >= title_jaccard:
                    winner = _prefer_item(existing, it)
                    kept[idx] = winner
                    kept_tokens[idx] = set(
                        normalize_title_tokens(winner.title, winner.source_name)
                    )
                    merged = True
                    break
        if not merged:
            kept.append(it)
            kept_tokens.append(toks)

    # Step 4: Exclusions (seen, queue, paywalled, muted primary topic)
    final: list[Item] = []
    for it in kept:
        seen_rec = seen.get(it.item_id)
        if seen_rec is not None:
            status = str(seen_rec.get("status", ""))
            if status == "read":
                continue
            if status in ("skipped", "expired"):
                raw_d = str(seen_rec.get("date", ""))
                try:
                    sd = date.fromisoformat(raw_d)
                    if (today - sd).days < 60:
                        continue
                except ValueError:
                    continue

        if exclude_queue and it.item_id in queue_ids:
            continue
        if not allow_paywalled and it.access == "paywalled":
            continue
        pt = primary_topic(it.topics)
        if pt is not None and pt in muted_topics:
            continue
        final.append(it)

    return final
