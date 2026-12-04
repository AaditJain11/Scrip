"""Topic keyword assignment, topic need, region share, and cache pruning (B8.4, R9)."""

from __future__ import annotations

import re
from datetime import date
from typing import Any


def assign_topics_from_keywords(
    title: str,
    excerpt: str,
    topics: list[str],
    topic_keywords: dict[str, list[str]],
    topic_hints: list[str] | None = None,
) -> list[str]:
    """Assign up to 3 topics by whole-word/phrase keyword hits, falling back to topic_hints."""
    text = f"{title} {excerpt}".lower()
    scores: list[tuple[int, int, str]] = []
    for idx, topic in enumerate(topics):
        hits = 0
        for kw in topic_keywords.get(topic, []):
            pattern = rf"(?<!\w){re.escape(kw.lower())}(?!\w)"
            if re.search(pattern, text):
                hits += 1
        if hits > 0:
            scores.append((-hits, idx, topic))

    if scores:
        scores.sort()
        return [t for _, _, t in scores[:3]]

    allowed = set(topics)
    hints = [h for h in (topic_hints or []) if h in allowed]
    return hints[:2]


def primary_topic(topics: list[str]) -> str | None:
    """Return the first topic or None."""
    return topics[0] if topics else None


def clean_expired_steering(steering: dict[str, Any], today_str: str) -> dict[str, dict[str, str]]:
    """Return a copy of steering with entries expired on or before today removed (B13.2)."""
    today = date.fromisoformat(today_str)
    cleaned: dict[str, dict[str, str]] = {"more": {}, "mute": {}}
    for bucket in ("more", "mute"):
        raw = steering.get(bucket) or {}
        for topic, exp_str in raw.items():
            try:
                exp = date.fromisoformat(str(exp_str))
            except ValueError:
                continue
            if exp > today:
                cleaned[bucket][topic] = str(exp_str)
    return cleaned


def compute_topic_need(
    stats: dict[str, Any],
    topics: list[str],
    steering: dict[str, Any],
    today_str: str,
    topic_window_days: int = 30,
) -> dict[str, float]:
    """Compute per-topic need in [0, 1] over the last topic_window_days (B8.4)."""
    if not topics:
        return {}

    today = date.fromisoformat(today_str)
    active = clean_expired_steering(steering, today_str)
    days_map: dict[str, Any] = stats.get("days") or {}

    total_picks = 0
    topic_counts: dict[str, int] = {}
    for day_str, day_data in days_map.items():
        try:
            d = date.fromisoformat(day_str)
        except ValueError:
            continue
        delta = (today - d).days
        if 0 <= delta < topic_window_days:
            total_picks += int(day_data.get("picks", 0))
            for t, cnt in (day_data.get("by_topic") or {}).items():
                topic_counts[t] = topic_counts.get(t, 0) + int(cnt)

    n = len(topics)
    needs: dict[str, float] = {}
    for t in topics:
        if total_picks == 0:
            val = 1.0
        else:
            share = topic_counts.get(t, 0) / total_picks
            val = max(0.0, min(1.0, (1.0 / n - share) * n))
        if t in active["more"]:
            val = min(1.0, val + 0.3)
        if t in active["mute"]:
            val = 0.0
        needs[t] = val
    return needs


def compute_region_share_7d(
    stats: dict[str, Any],
    today_str: str,
    region_window_days: int = 7,
) -> float | None:
    """Global share over the last region_window_days; None if fewer than 5 picks (B8.4)."""
    today = date.fromisoformat(today_str)
    days_map: dict[str, Any] = stats.get("days") or {}
    india = 0
    global_cnt = 0
    for day_str, day_data in days_map.items():
        try:
            d = date.fromisoformat(day_str)
        except ValueError:
            continue
        delta = (today - d).days
        if 0 <= delta < region_window_days:
            by_reg = day_data.get("by_region") or {}
            india += int(by_reg.get("india", 0))
            global_cnt += int(by_reg.get("global", 0))
    total = india + global_cnt
    if total < 5:
        return None
    return global_cnt / total


def prune_topics_cache(
    topics_cache: dict[str, dict[str, Any]],
    today_str: str,
    max_age_days: int = 90,
) -> dict[str, dict[str, Any]]:
    """Remove topics.json cache entries older than max_age_days (R9)."""
    today = date.fromisoformat(today_str)
    kept: dict[str, dict[str, Any]] = {}
    for item_id, entry in topics_cache.items():
        raw_date = entry.get("date")
        try:
            d = date.fromisoformat(str(raw_date))
        except ValueError:
            continue
        if (today - d).days <= max_age_days:
            kept[item_id] = entry
    return kept
