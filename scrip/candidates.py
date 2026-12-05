"""Candidate lanes (fresh, research, thread) and pre-filter to 40 (B8.7, B8.8, R8, R18)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from scrip.bm25 import BM25Hit, search_bm25, tokenize
from scrip.config import ProfileConfig, SourceConfig
from scrip.dedup import clean_dedup_exclude
from scrip.models import Candidate, Item
from scrip.sources.arxiv import ArxivClient, ArxivError
from scrip.sources.feeds import FeedFetchOutcome, fetch_source_feed, truncate_excerpt
from scrip.sources.http import PoliteHttpClient
from scrip.threads import select_threads_for_lane
from scrip.topics import assign_topics_from_keywords, primary_topic

_LANE_PRIORITY = {"thread": 4, "archive": 3, "research": 2, "fresh": 1}
_TIER_WEIGHT = {"core": 1.0, "trusted": 0.7, "experimental": 0.3}
_THREAD_PREFERRED_KINDS = {
    "prerequisite": frozenset(("explainer",)),
    "detail": frozenset(("analysis",)),
    "open_question": frozenset(("analysis", "research")),
    "curiosity": frozenset(),
}
_ARXIV_THREAD_TYPES = frozenset(("open_question", "detail"))


def _within_window(published: str | None, today: date, window_days: int) -> bool:
    if not published:
        return False
    try:
        pub = date.fromisoformat(published[:10])
    except ValueError:
        return False
    delta = (today - pub).days
    return 0 <= delta <= window_days


def _apply_keyword_topics(
    items: list[Item],
    profile: ProfileConfig,
    source_hints: dict[str, list[str]],
) -> None:
    for it in items:
        if not it.topics:
            it.topics = assign_topics_from_keywords(
                it.title,
                it.excerpt,
                profile.topics,
                profile.topic_keywords,
                topic_hints=source_hints.get(it.source_id, []),
            )


def _arxiv_candidate_to_item(
    cand: Candidate, profile: ProfileConfig, *, lane: str = "research"
) -> Item:
    excerpt, thin = truncate_excerpt(cand.abstract, profile.max_excerpt_chars)
    topics = assign_topics_from_keywords(
        cand.title,
        excerpt,
        profile.topics,
        profile.topic_keywords,
        topic_hints=["quant-research"],
    )
    return Item(
        item_id=cand.paper_id,
        url=cand.url,
        title=cand.title,
        source_id="arxiv",
        published=cand.published or None,
        excerpt=excerpt,
        kind="research",
        region="global",
        tier="trusted",
        access="free",
        topics=topics,
        reading_minutes=None,
        lane=lane,
        triggered_by=cand.triggered_by,
        thin_excerpt=thin,
        source_name="arXiv",
    )


def _queue_entry_to_item(entry: dict[str, Any]) -> Item | None:
    iid = str(entry.get("item_id") or "").strip()
    url = str(entry.get("url") or "").strip()
    title = str(entry.get("title") or "").strip()
    if not iid or not url or not title:
        return None
    return Item(
        item_id=iid,
        url=url,
        title=title,
        source_id=str(entry.get("source_id") or "queue"),
        published=entry.get("published") or entry.get("queued_on"),
        excerpt=str(entry.get("excerpt") or ""),
        kind=str(entry.get("kind") or "analysis"),
        region=str(entry.get("region") or "india"),
        tier=str(entry.get("tier") or "trusted"),
        access=str(entry.get("access") or "unknown"),
        topics=list(entry.get("topics") or []),
        reading_minutes=entry.get("reading_minutes"),
        lane="thread",
        triggered_by=None,
        source_name=str(entry.get("source_name") or entry.get("source_id") or "from_queue"),
    )


def build_fresh_lane(
    raw_feed_items: list[Item],
    profile: ProfileConfig,
    sources: list[SourceConfig],
    *,
    today_str: str,
    seen: dict[str, dict[str, Any]],
    queue: list[dict[str, Any]],
    steering: dict[str, Any],
) -> tuple[list[Item], bool]:
    """Build fresh lane with 7-day window, relaxing once to 14 days if < 10 items (B8.7)."""
    today = date.fromisoformat(today_str)
    source_hints = {s.id: s.topic_hints for s in sources}

    def _run_window(window_days: int) -> list[Item]:
        in_win = [
            Item(**{**it.to_dict(), "lane": "fresh"})
            for it in raw_feed_items
            if _within_window(it.published, today, window_days)
        ]
        _apply_keyword_topics(in_win, profile, source_hints)
        return clean_dedup_exclude(
            in_win,
            today_str=today_str,
            seen=seen,
            queue=queue,
            steering=steering,
            blocked_domains=profile.blocked_domains,
            blocked_keywords=profile.blocked_keywords,
            allow_paywalled=profile.allow_paywalled,
            title_jaccard=profile.limits.title_jaccard,
            dedup_window_days=profile.limits.dedup_window_days,
        )

    fresh = _run_window(profile.limits.fresh_window_days)
    relaxed = False
    if len(fresh) < 10:
        fresh = _run_window(profile.limits.fresh_window_relaxed_days)
        relaxed = True
    return fresh, relaxed


def build_research_lane(
    arxiv_client: ArxivClient,
    profile: ProfileConfig,
    *,
    today_str: str,
    seen: dict[str, dict[str, Any]],
    queue: list[dict[str, Any]],
    steering: dict[str, Any],
    now: datetime | None = None,
) -> tuple[list[Item], bool]:
    """Fetch arXiv q-fin papers (no keyword filter, cap 30, 7d relaxed once to 14d) (B8.7)."""
    ref_now = now or datetime.strptime(today_str, "%Y-%m-%d").replace(tzinfo=UTC)

    def _fetch_and_clean(days: int) -> list[Item]:
        cands = arxiv_client.search_recent(
            categories=profile.arxiv_categories,
            keywords=None,
            max_results=30,
            days=days,
            now=ref_now,
            lane="research",
            fetch_size=60,
        )
        items = [_arxiv_candidate_to_item(c, profile, lane="research") for c in cands[:30]]
        return clean_dedup_exclude(
            items,
            today_str=today_str,
            seen=seen,
            queue=queue,
            steering=steering,
            blocked_domains=profile.blocked_domains,
            blocked_keywords=profile.blocked_keywords,
            allow_paywalled=profile.allow_paywalled,
            title_jaccard=profile.limits.title_jaccard,
            dedup_window_days=profile.limits.dedup_window_days,
        )[:30]

    items = _fetch_and_clean(7)
    relaxed = False
    if not items:
        items = _fetch_and_clean(14)
        relaxed = True
    return items, relaxed


@dataclass
class ThreadLaneResult:
    items: list[Item] = field(default_factory=list)
    thread_scores: dict[str, float] = field(default_factory=dict)
    thread_types: dict[str, str] = field(default_factory=dict)
    threads_searched: list[str] = field(default_factory=list)
    thread_debug: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# R34: generic tokens removed ONLY for thread-lane BM25 queries
THREAD_BM25_STOP_WORDS = frozenset(
    (
        "explained",
        "explainer",
        "primer",
        "guide",
        "introduction",
        "intro",
        "overview",
        "tutorial",
        "works",
        "mechanism",
        "mechanisms",
        "market",
        "markets",
        "finance",
        "financial",
        "economy",
        "economic",
    )
)


def _search_thread_bm25(
    concept: str,
    queries: list[str],
    corpus: list[Item],
) -> list[BM25Hit]:
    """R34: clean thread-lane BM25 query and require a concept-token match."""
    concept_tokens = [
        tok for tok in tokenize(concept) if tok not in THREAD_BM25_STOP_WORDS
    ]
    all_raw = " ".join([concept, *queries])
    cleaned_tokens = list(
        dict.fromkeys(
            tok for tok in tokenize(all_raw) if tok not in THREAD_BM25_STOP_WORDS
        )
    )
    if not cleaned_tokens or not corpus:
        return []

    required = set(concept_tokens) if concept_tokens else set(cleaned_tokens)
    raw_hits = search_bm25(" ".join(cleaned_tokens), corpus)
    kept: list[BM25Hit] = []
    for hit in raw_hits:
        doc: Item = hit.doc
        body = getattr(doc, "description", "") or getattr(doc, "excerpt", "")
        doc_toks = set(tokenize(f"{doc.title} {body}"))
        if doc_toks & required:
            kept.append(hit)
    if not kept:
        return []
    max_score = max(h.score for h in kept)
    return [
        BM25Hit(
            doc=h.doc,
            item_id=h.item_id,
            published=h.published,
            score=h.score / max_score,
        )
        for h in kept
    ]


def build_thread_lane(
    threads: list[dict[str, Any]],
    raw_feed_items: list[Item],
    queue: list[dict[str, Any]],
    profile: ProfileConfig,
    sources: list[SourceConfig],
    arxiv_client: ArxivClient | None,
    *,
    today_str: str,
    seen: dict[str, dict[str, Any]],
    steering: dict[str, Any],
    index_items: list[Item] | None = None,
    dry_run: bool = False,
) -> ThreadLaneResult:
    """B8.7 + R8 + R18 thread lane (F5a: 30-day feed corpus + queue pool + arXiv, no index)."""
    result = ThreadLaneResult()
    selected = select_threads_for_lane(threads, max_threads=profile.limits.threads_per_run)
    if not selected:
        return result

    today = date.fromisoformat(today_str)
    source_hints = {s.id: s.topic_hints for s in sources}

    # R8: ALL cleaned feed items published within the last 30 days
    feed_30d = [
        Item(**{**it.to_dict()})
        for it in raw_feed_items
        if _within_window(it.published, today, 30)
    ]
    _apply_keyword_topics(feed_30d, profile, source_hints)
    cleaned_30d = clean_dedup_exclude(
        feed_30d,
        today_str=today_str,
        seen=seen,
        queue=queue,
        steering=steering,
        blocked_domains=profile.blocked_domains,
        blocked_keywords=profile.blocked_keywords,
        allow_paywalled=profile.allow_paywalled,
        title_jaccard=profile.limits.title_jaccard,
        dedup_window_days=profile.limits.dedup_window_days,
        exclude_queue=True,
    )

    # Queue pool tagged from_queue (empty until F6, handled cleanly)
    queue_items = [it for q in queue if (it := _queue_entry_to_item(q)) is not None]
    _apply_keyword_topics(queue_items, profile, source_hints)
    cleaned_queue = clean_dedup_exclude(
        queue_items,
        today_str=today_str,
        seen=seen,
        queue=queue,
        steering=steering,
        blocked_domains=profile.blocked_domains,
        blocked_keywords=profile.blocked_keywords,
        allow_paywalled=profile.allow_paywalled,
        title_jaccard=profile.limits.title_jaccard,
        dedup_window_days=profile.limits.dedup_window_days,
        exclude_queue=False,
    )
    queue_id_set = {it.item_id for it in cleaned_queue}
    cleaned_index: list[Item] = []
    if index_items:
        idx_copies = [Item(**{**it.to_dict()}) for it in index_items]
        _apply_keyword_topics(idx_copies, profile, source_hints)
        cleaned_index = clean_dedup_exclude(
            idx_copies,
            today_str=today_str,
            seen=seen,
            queue=queue,
            steering=steering,
            blocked_domains=profile.blocked_domains,
            blocked_keywords=profile.blocked_keywords,
            allow_paywalled=profile.allow_paywalled,
            title_jaccard=profile.limits.title_jaccard,
            dedup_window_days=profile.limits.dedup_window_days,
            exclude_queue=True,
        )
    seen_corpus_ids: set[str] = set()
    corpus: list[Item] = []
    for it in cleaned_index + cleaned_30d + cleaned_queue:
        if it.item_id not in seen_corpus_ids:
            seen_corpus_ids.add(it.item_id)
            corpus.append(it)

    best_by_id: dict[str, tuple[float, Item]] = {}

    for th in selected:
        tid = str(th["id"])
        th_type = str(th.get("type") or "")
        concept = str(th.get("concept") or "")
        queries = [str(q) for q in (th.get("queries") or []) if str(q).strip()]
        result.thread_types[tid] = th_type
        result.threads_searched.append(tid)

        hits = _search_thread_bm25(concept, queries, corpus)[:10]

        per_thread_candidates: dict[str, tuple[float, Item]] = {}
        for hit in hits:
            doc: Item = hit.doc
            copied = Item(**{**doc.to_dict(), "lane": "thread", "triggered_by": tid})
            per_thread_candidates[copied.item_id] = (hit.score, copied)

        # B8.7 + R18: arXiv search_query ONLY for open_question and detail
        if th_type in _ARXIV_THREAD_TYPES and arxiv_client is not None:
            arxiv_raw: list[Item] = []
            for q in queries[:3]:
                try:
                    cands = arxiv_client.search_query(
                        q,
                        max_results=5,
                        lane="thread",
                        triggered_by=tid,
                        categories=profile.arxiv_categories,
                    )
                    for c in cands[:5]:
                        arxiv_raw.append(_arxiv_candidate_to_item(c, profile, lane="thread"))
                except ArxivError as exc:
                    result.warnings.append(f"thread_arxiv_failed:{tid}:{str(exc)[:100]}")

            if arxiv_raw:
                cleaned_arxiv = clean_dedup_exclude(
                    arxiv_raw,
                    today_str=today_str,
                    seen=seen,
                    queue=queue,
                    steering=steering,
                    blocked_domains=profile.blocked_domains,
                    blocked_keywords=profile.blocked_keywords,
                    allow_paywalled=profile.allow_paywalled,
                    title_jaccard=profile.limits.title_jaccard,
                    dedup_window_days=profile.limits.dedup_window_days,
                )
                for rank_i, ait in enumerate(cleaned_arxiv):
                    ait.lane = "thread"
                    ait.triggered_by = tid
                    sc = max(0.5, 0.9 - 0.05 * rank_i)
                    prev = per_thread_candidates.get(ait.item_id)
                    if prev is None or sc > prev[0]:
                        per_thread_candidates[ait.item_id] = (sc, ait)

        top_sorted = sorted(
            per_thread_candidates.values(),
            key=lambda pair: (-pair[0], pair[1].item_id),
        )
        result.thread_debug.append(
            {
                "id": tid,
                "concept": concept,
                "type": th_type,
                "queries": queries,
                "top_candidates": [
                    {
                        "item_id": it.item_id,
                        "title": it.title,
                        "source_id": it.source_id,
                        "from_queue": it.item_id in queue_id_set,
                        "score": round(sc, 4),
                    }
                    for sc, it in top_sorted[:10]
                ],
            }
        )

        for sc, it in top_sorted:
            prev = best_by_id.get(it.item_id)
            if prev is None or sc > prev[0]:
                best_by_id[it.item_id] = (sc, it)

        if not dry_run:
            th["times_searched"] = int(th.get("times_searched") or 0) + 1

    for sc, it in sorted(best_by_id.values(), key=lambda pair: (-pair[0], pair[1].item_id)):
        result.items.append(it)
        result.thread_scores[it.item_id] = sc

    return result


def build_archive_lane(
    index_items: list[Item],
    profile: ProfileConfig,
    sources: list[SourceConfig],
    *,
    today_str: str,
    topic_need: dict[str, float],
    seen: dict[str, dict[str, Any]],
    queue: list[dict[str, Any]],
    steering: dict[str, Any],
) -> list[Item]:
    """B8.7 archive lane: up to 3 neediest topics (>0), core/trusted, >=30d old, daily shuffle."""
    if not index_items:
        return []
    today = date.fromisoformat(today_str)
    topic_order = {t: i for i, t in enumerate(profile.topics)}
    neediest = sorted(
        [(t, n) for t, n in topic_need.items() if n > 0.0 and t in topic_order],
        key=lambda kv: (-kv[1], topic_order[kv[0]]),
    )[:3]
    if not neediest:
        return []

    eligible_raw: list[Item] = []
    for it in index_items:
        if it.tier not in ("core", "trusted"):
            continue
        if not it.published:
            continue
        try:
            pub = date.fromisoformat(it.published[:10])
        except ValueError:
            continue
        if (today - pub).days < 30:
            continue
        eligible_raw.append(Item(**{**it.to_dict(), "lane": "archive"}))

    if not eligible_raw:
        return []

    source_hints = {s.id: s.topic_hints for s in sources}
    _apply_keyword_topics(eligible_raw, profile, source_hints)
    cleaned = clean_dedup_exclude(
        eligible_raw,
        today_str=today_str,
        seen=seen,
        queue=queue,
        steering=steering,
        blocked_domains=profile.blocked_domains,
        blocked_keywords=profile.blocked_keywords,
        allow_paywalled=profile.allow_paywalled,
        title_jaccard=profile.limits.title_jaccard,
        dedup_window_days=profile.limits.dedup_window_days,
        exclude_queue=True,
    )

    picked: list[Item] = []
    picked_ids: set[str] = set()
    for topic_name, _ in neediest:
        matching = [it for it in cleaned if topic_name in it.topics]
        matching.sort(
            key=lambda it: hashlib.sha1(f"{it.item_id}{today_str}".encode()).hexdigest()
        )
        for it in matching[:10]:
            if it.item_id not in picked_ids:
                it.lane = "archive"
                picked.append(it)
                picked_ids.add(it.item_id)
    return picked


def merge_lanes(lanes: dict[str, list[Item]]) -> dict[str, list[Item]]:
    """Deduplicate items across lanes keeping priority: thread > archive > research > fresh."""
    best_lane: dict[str, tuple[int, Item]] = {}
    for lane_name, lane_items in lanes.items():
        prio = _LANE_PRIORITY.get(lane_name, 0)
        for it in lane_items:
            existing = best_lane.get(it.item_id)
            if existing is None or prio > existing[0]:
                copied = Item(**{**it.to_dict(), "lane": lane_name})
                best_lane[it.item_id] = (prio, copied)

    merged: dict[str, list[Item]] = {k: [] for k in lanes}
    for _, item in best_lane.values():
        merged.setdefault(item.lane, []).append(item)
    return merged


def compute_pre_score(
    item: Item,
    *,
    today_str: str,
    topic_need: dict[str, float],
    thread_score: float = 0.0,
    thread_type: str | None = None,
) -> float:
    """Compute exact B8.8 pre_score."""
    if item.lane == "archive":
        recency = 0.3
    elif item.published:
        try:
            age = max(0, (date.fromisoformat(today_str) - date.fromisoformat(item.published)).days)
        except ValueError:
            age = 14
        recency = max(0.0, 1.0 - age / 14.0)
    else:
        recency = 0.0

    tier_w = _TIER_WEIGHT.get(item.tier, 0.3)
    pt = primary_topic(item.topics)
    need_w = topic_need.get(pt, 0.0) if pt else 0.0
    tw = thread_score if item.lane == "thread" else 0.0
    preferred = _THREAD_PREFERRED_KINDS.get(thread_type or "", frozenset())
    kind_bonus = 0.20 if (item.lane == "thread" and item.kind in preferred) else 0.0
    return 0.40 * recency + 0.30 * tier_w + 0.20 * need_w + 0.10 * tw + kind_bonus


def _largest_remainder_quotas(
    weights: dict[str, float],
    capacities: dict[str, int],
    target_total: int,
) -> dict[str, int]:
    """Allocate up to target_total slots across lanes via largest-remainder rounding."""
    lane_order = ("thread", "archive", "research", "fresh")
    active = [ln for ln in lane_order if capacities.get(ln, 0) > 0 and weights.get(ln, 0.0) > 0]
    quotas: dict[str, int] = {ln: 0 for ln in capacities}
    remaining_slots = min(target_total, sum(capacities.get(ln, 0) for ln in active))

    while remaining_slots > 0 and active:
        w_sum = sum(weights[ln] for ln in active)
        if w_sum <= 0:
            break
        raw = {ln: remaining_slots * (weights[ln] / w_sum) for ln in active}
        floors = {ln: int(raw[ln]) for ln in active}
        remainders = sorted(
            active,
            key=lambda ln: (-(raw[ln] - floors[ln]), lane_order.index(ln)),
        )
        leftover = remaining_slots - sum(floors.values())
        for ln in remainders[:leftover]:
            floors[ln] += 1

        progressed = False
        next_active: list[str] = []
        for ln in active:
            cap_left = capacities[ln] - quotas[ln]
            add = min(floors[ln], cap_left)
            quotas[ln] += add
            remaining_slots -= add
            if add > 0:
                progressed = True
            if quotas[ln] < capacities[ln]:
                next_active.append(ln)
        if not progressed:
            break
        active = next_active

    return quotas


def prefilter_candidates(
    lanes: dict[str, list[Item]],
    profile: ProfileConfig,
    *,
    today_str: str,
    topic_need: dict[str, float],
    thread_scores: dict[str, float] | None = None,
    thread_types: dict[str, str] | None = None,
) -> tuple[list[Item], dict[str, float]]:
    """Pre-filter merged lane items to prefilter_size (40) with region guarantee (B8.8)."""
    merged = merge_lanes(lanes)
    t_scores = thread_scores or {}
    t_types = thread_types or {}

    scored_by_lane: dict[str, list[tuple[float, Item]]] = {}
    pre_scores: dict[str, float] = {}
    for lane_name, lane_items in merged.items():
        scored: list[tuple[float, Item]] = []
        for it in lane_items:
            ps = compute_pre_score(
                it,
                today_str=today_str,
                topic_need=topic_need,
                thread_score=t_scores.get(it.item_id, 0.0),
                thread_type=t_types.get(it.triggered_by or ""),
            )
            pre_scores[it.item_id] = ps
            scored.append((ps, it))
        scored.sort(
            key=lambda pair: (
                -pair[0],
                -(
                    int((pair[1].published or "0000-00-00").replace("-", ""))
                    if pair[1].published
                    else 0
                ),
                pair[1].item_id,
            )
        )
        scored_by_lane[lane_name] = scored

    capacities = {ln: len(v) for ln, v in scored_by_lane.items()}
    quotas = _largest_remainder_quotas(profile.lanes, capacities, profile.limits.prefilter_size)

    selected: list[Item] = []
    unselected: list[Item] = []
    for lane_name, scored in scored_by_lane.items():
        q = quotas.get(lane_name, 0)
        for idx, (_, it) in enumerate(scored):
            if idx < q:
                selected.append(it)
            else:
                unselected.append(it)

    min_global = profile.limits.min_global_in_prefilter
    global_selected = sum(1 for it in selected if it.region == "global")
    unselected_globals = [it for it in unselected if it.region == "global"]
    unselected_globals.sort(key=lambda it: (-pre_scores[it.item_id], it.item_id))

    while global_selected < min_global and unselected_globals:
        india_selected = [it for it in selected if it.region == "india"]
        if not india_selected:
            break
        worst_india = min(india_selected, key=lambda it: (pre_scores[it.item_id], it.item_id))
        best_global = unselected_globals.pop(0)
        selected.remove(worst_india)
        selected.append(best_global)
        global_selected += 1

    selected.sort(key=lambda it: (-pre_scores[it.item_id], it.item_id))
    return selected, pre_scores


@dataclass
class GatherResult:
    lanes: dict[str, list[Item]]
    source_logs: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    all_feeds_failed: bool = False
    thread_scores: dict[str, float] = field(default_factory=dict)
    thread_types: dict[str, str] = field(default_factory=dict)
    threads_searched: list[str] = field(default_factory=list)
    thread_debug: list[dict[str, Any]] = field(default_factory=list)
    source_outcomes: list[tuple[SourceConfig, FeedFetchOutcome]] = field(default_factory=list)


def gather_f2_lanes(
    profile: ProfileConfig,
    sources: list[SourceConfig],
    *,
    source_state: dict[str, dict[str, Any]],
    seen: dict[str, dict[str, Any]],
    queue: list[dict[str, Any]],
    steering: dict[str, Any],
    today_str: str,
    threads: list[dict[str, Any]] | None = None,
    index_items: list[Item] | None = None,
    topic_need: dict[str, float] | None = None,
    http: PoliteHttpClient | None = None,
    arxiv_client: ArxivClient | None = None,
    now: datetime | None = None,
    dry_run: bool = False,
) -> GatherResult:
    """Fetch enabled feeds, arXiv research lane, thread lane, and archive lane."""
    client = http or PoliteHttpClient(
        profile.owner_github_username,
        timeout_seconds=profile.limits.fetch_timeout_seconds,
    )
    arxiv = arxiv_client or ArxivClient(owner_github_username=profile.owner_github_username)

    raw_feed_items: list[Item] = []
    source_logs: list[dict[str, Any]] = []
    source_outcomes: list[tuple[SourceConfig, FeedFetchOutcome]] = []
    warnings: list[str] = []

    enabled_sources = [
        s
        for s in sources
        if s.enabled and not bool((source_state.get(s.id) or {}).get("auto_disabled", False))
    ]
    failed_count = 0

    for src in enabled_sources:
        st = source_state.get(src.id) or {}
        outcome = fetch_source_feed(
            client,
            src,
            etag=st.get("etag"),
            last_modified=st.get("last_modified"),
            timezone=profile.timezone,
            max_excerpt_chars=profile.max_excerpt_chars,
            max_items=profile.limits.max_items_per_feed,
        )
        source_outcomes.append((src, outcome))
        if outcome.error:
            failed_count += 1
            source_logs.append(
                {"id": src.id, "status": "error", "items": 0, "error": outcome.error}
            )
            continue
        parsed = outcome.parse_result
        items = parsed.items if parsed else []
        if parsed and parsed.warnings:
            warnings.extend(parsed.warnings)
        raw_feed_items.extend(items)
        source_logs.append(
            {
                "id": src.id,
                "status": "not_modified" if outcome.not_modified else "ok",
                "items": len(items),
                "error": None,
            }
        )

    all_feeds_failed = bool(enabled_sources) and failed_count == len(enabled_sources)
    if all_feeds_failed:
        warnings.append("all_enabled_feeds_failed")

    fresh_items, fresh_relaxed = build_fresh_lane(
        raw_feed_items,
        profile,
        sources,
        today_str=today_str,
        seen=seen,
        queue=queue,
        steering=steering,
    )
    if fresh_relaxed:
        warnings.append("fresh_window_relaxed_to_14d")

    try:
        research_items, research_relaxed = build_research_lane(
            arxiv,
            profile,
            today_str=today_str,
            seen=seen,
            queue=queue,
            steering=steering,
            now=now,
        )
        if research_relaxed:
            warnings.append("research_window_relaxed_to_14d")
    except ArxivError as exc:
        research_items = []
        warnings.append(f"arxiv_failed: {str(exc)[:160]}")

    idx_pool = index_items or []
    th_res = build_thread_lane(
        threads or [],
        raw_feed_items,
        queue,
        profile,
        sources,
        arxiv,
        today_str=today_str,
        seen=seen,
        steering=steering,
        index_items=idx_pool,
        dry_run=dry_run,
    )
    warnings.extend(th_res.warnings)

    archive_items = (
        build_archive_lane(
            idx_pool,
            profile,
            sources,
            today_str=today_str,
            topic_need=topic_need,
            seen=seen,
            queue=queue,
            steering=steering,
        )
        if idx_pool and topic_need is not None
        else []
    )

    return GatherResult(
        lanes={
            "fresh": fresh_items,
            "research": research_items,
            "thread": th_res.items,
            "archive": archive_items,
        },
        source_logs=source_logs,
        warnings=warnings,
        all_feeds_failed=all_feeds_failed,
        thread_scores=th_res.thread_scores,
        thread_types=th_res.thread_types,
        threads_searched=th_res.threads_searched,
        thread_debug=th_res.thread_debug,
        source_outcomes=source_outcomes,
    )
