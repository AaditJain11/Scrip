"""LLM classify/rank calls and deterministic selection (B9, B10.1-B10.2, R9-R11, R21)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from scrip.config import ProfileConfig, SourceConfig
from scrip.llm import GeminiClient, LLMBudgetExceededError, LLMError, wrap_untrusted_text
from scrip.models import Item
from scrip.topics import primary_topic, prune_topics_cache

logger = logging.getLogger(__name__)

_ALLOWED_KINDS = frozenset(("news", "analysis", "explainer", "research", "story"))
_DEEP_ELIGIBLE_KINDS = frozenset(("analysis", "explainer", "research", "story"))

CLASSIFY_INSTRUCTION = (
    "Label each finance reading item. Choose `kind` from "
    "[news, analysis, explainer, research, story] and 1 to 3 `topics` from the allowed list. "
    "Use only the title and excerpt."
)

RANK_INSTRUCTION = (
    "Score every candidate from 0 to 1 for how worthwhile it is for this reader to read today. "
    "Weights: insight or surprise 0.30, explanatory quality 0.25, novelty to the reader "
    "(not covered by recent notes) 0.20, fit with open threads 0.10, reading-time fit "
    "(deep reads best at 10 to 30 minutes, skims 7 or fewer; unknown time scores 0.5) 0.10, "
    "source tier fit 0.05. Subtract up to 0.30 for promotional content, tips, or calls to buy "
    "or sell. Never rate by expected market impact. Use only the provided ids and return every "
    "id exactly once."
)


@dataclass
class Pick:
    item: Item
    role: str
    score: float
    adj_score: float
    reason: str
    why_picked: str
    is_wildcard: bool = False
    is_promoted: bool = False


@dataclass
class SelectionResult:
    picks: list[Pick]
    warnings: list[str] = field(default_factory=list)
    llm_degraded: bool = False
    thread_deep_skipped_low_score: bool = False


def heuristic_score(pre_score: float) -> float:
    """Deterministic fallback score (B9)."""
    return min(1.0, max(0.0, pre_score / 1.2))


def classify_shortlist(
    shortlist: list[Item],
    profile: ProfileConfig,
    sources: list[SourceConfig],
    *,
    llm: GeminiClient | None,
    topics_cache: dict[str, dict[str, Any]],
    today_str: str,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Run B10.1 classify on uncached shortlist items only; prune >90d cache entries (R9)."""
    warnings: list[str] = []
    cache = prune_topics_cache(topics_cache, today_str, max_age_days=90)
    kind_modes = {s.id: s.kind_mode for s in sources}
    allowed_topics = set(profile.topics)

    uncached = [it for it in shortlist if it.item_id not in cache]

    if uncached and llm is not None:
        payload_items = [
            {
                "id": it.item_id,
                "title": it.title,
                "excerpt": it.excerpt[: profile.max_excerpt_chars],
            }
            for it in uncached
        ]
        wrapped = wrap_untrusted_text(
            "shortlist", json.dumps(payload_items, ensure_ascii=False), max_chars=40000
        )
        prompt = (
            f"{CLASSIFY_INSTRUCTION}\n\n"
            f"Allowed topics: {json.dumps(profile.topics)}\n\n"
            f"Items:\n{wrapped}\n\n"
            'Return JSON: {"items": [{"id": "...", "kind": "...", "topics": ["..."]}]}'
        )

        def _validate(data: Any) -> list[dict[str, Any]]:
            if not isinstance(data, dict) or not isinstance(data.get("items"), list):
                raise ValueError("Missing 'items' list")
            out: list[dict[str, Any]] = []
            for row in data["items"]:
                if not isinstance(row, dict):
                    raise ValueError("Each item must be an object")
                if not isinstance(row.get("id"), str):
                    raise ValueError("Missing string 'id'")
                if not isinstance(row.get("kind"), str):
                    raise ValueError("Missing string 'kind'")
                if not isinstance(row.get("topics"), list):
                    raise ValueError("Missing list 'topics'")
                out.append(row)
            return out

        try:
            classified = llm.complete_json(prompt, _validate, use_lite=True)
            valid_ids = {it.item_id for it in uncached}
            for row in classified:
                iid = row["id"]
                if iid not in valid_ids:
                    continue
                kind = row["kind"].strip().lower()
                raw_topics = [
                    t.strip()
                    for t in row["topics"]
                    if isinstance(t, str) and t.strip() in allowed_topics
                ][:3]
                cache[iid] = {
                    "kind": kind if kind in _ALLOWED_KINDS else "",
                    "topics": raw_topics,
                    "date": today_str,
                }
        except LLMError as exc:
            msg = f"classify_fallback: {str(exc)[:160]}"
            logger.warning(msg)
            warnings.append(msg)

    for it in shortlist:
        entry = cache.get(it.item_id)
        if not entry:
            continue
        if kind_modes.get(it.source_id) == "auto":
            cand_kind = str(entry.get("kind") or "")
            if cand_kind in _ALLOWED_KINDS:
                it.kind = cand_kind
        cand_topics = [t for t in (entry.get("topics") or []) if t in allowed_topics][:3]
        if cand_topics:
            it.topics = cand_topics

    return cache, warnings


def _top_neediest_topics(
    topic_need: dict[str, float], topics_order: list[str], n: int = 3
) -> list[str]:
    idx_map = {t: i for i, t in enumerate(topics_order)}
    ordered = sorted(topic_need.items(), key=lambda kv: (-kv[1], idx_map.get(kv[0], 999)))
    return [t for t, _ in ordered[:n]]


def rank_shortlist(
    shortlist: list[Item],
    pre_scores: dict[str, float],
    profile: ProfileConfig,
    *,
    llm: GeminiClient | None,
    topic_need: dict[str, float],
    open_threads: list[dict[str, Any]],
    recent_note_titles: list[str],
) -> tuple[dict[str, tuple[float, str]], bool, list[str]]:
    """Run B10.2 rank call, dropping unknown IDs and filling missing IDs with heuristic."""
    warnings: list[str] = []
    if not shortlist:
        return {}, False, warnings

    def _fallback(reason_msg: str) -> tuple[dict[str, tuple[float, str]], bool, list[str]]:
        logger.warning(reason_msg)
        warnings.append("rank_fallback: heuristic")
        if reason_msg != "rank_fallback: heuristic":
            warnings.append(reason_msg)
        scores = {
            it.item_id: (heuristic_score(pre_scores.get(it.item_id, 0.0)), "")
            for it in shortlist
        }
        return scores, True, warnings

    if llm is None:
        return _fallback("rank_fallback: heuristic")

    neediest = _top_neediest_topics(topic_need, profile.topics, n=3)
    thread_summary = [
        {"id": t.get("id"), "concept": t.get("concept"), "type": t.get("type")}
        for t in open_threads
    ]
    cand_payload = [
        {
            "id": it.item_id,
            "title": it.title,
            "source": it.source_name or it.source_id,
            "tier": it.tier,
            "kind": it.kind,
            "region": it.region,
            "topics": it.topics,
            "published": it.published,
            "lane": it.lane,
            "reading_minutes": it.reading_minutes,
            "excerpt": it.excerpt[: profile.max_excerpt_chars],
        }
        for it in shortlist
    ]

    w_threads = wrap_untrusted_text("threads", json.dumps(thread_summary, ensure_ascii=False))
    w_notes = wrap_untrusted_text(
        "recent_notes", json.dumps(recent_note_titles[:10], ensure_ascii=False)
    )
    w_cands = wrap_untrusted_text(
        "candidates", json.dumps(cand_payload, ensure_ascii=False), max_chars=50000
    )

    prompt = (
        f"{RANK_INSTRUCTION}\n\n"
        f"Reader interests: {profile.interests}\n"
        f"Reader level: {profile.level}\n"
        f"Region target: {json.dumps(profile.region_mix)}\n"
        f"3 neediest topics: {json.dumps(neediest)}\n"
        f"Open threads:\n{w_threads}\n"
        f"Recent note titles:\n{w_notes}\n"
        f"Candidates:\n{w_cands}\n\n"
        'Return JSON: {"ranked": [{"id": "...", "score": 0.0, "reason": "..."}]}'
    )

    def _validate(data: Any) -> list[dict[str, Any]]:
        if not isinstance(data, dict) or not isinstance(data.get("ranked"), list):
            raise ValueError("Missing 'ranked' list")
        out: list[dict[str, Any]] = []
        for row in data["ranked"]:
            if not isinstance(row, dict):
                raise ValueError("Each ranked entry must be an object")
            if not isinstance(row.get("id"), str):
                raise ValueError("Missing string 'id'")
            sc = row.get("score")
            if isinstance(sc, bool) or not isinstance(sc, (int, float)):
                raise ValueError("Missing numeric 'score'")
            if not isinstance(row.get("reason"), str):
                raise ValueError("Missing string 'reason'")
            out.append(row)
        return out

    try:
        ranked_rows = llm.complete_json(prompt, _validate, use_lite=False)
    except LLMBudgetExceededError as exc:
        return _fallback(f"rank_budget_exhausted: {str(exc)[:160]}")
    except LLMError as main_exc:
        logger.warning("Main rank model failed, retrying once on lite_model: %s", main_exc)
        try:
            ranked_rows = llm.complete_json(prompt, _validate, use_lite=True)
            warnings.append("rank_fallback: lite_model")
        except LLMError as lite_exc:
            return _fallback(
                f"rank_main_and_lite_failed: {str(main_exc)[:80]} | {str(lite_exc)[:80]}"
            )

    valid_ids = {it.item_id for it in shortlist}
    result: dict[str, tuple[float, str]] = {}
    dropped_unknown = 0
    for row in ranked_rows:
        iid = row["id"]
        if iid not in valid_ids:
            dropped_unknown += 1
            continue
        if iid in result:
            continue
        clipped = min(1.0, max(0.0, float(row["score"])))
        reason = row["reason"].strip()[:200]
        result[iid] = (clipped, reason)

    if dropped_unknown:
        warnings.append(f"rank_dropped_unknown_ids:{dropped_unknown}")

    missing = 0
    for it in shortlist:
        if it.item_id not in result:
            missing += 1
            result[it.item_id] = (heuristic_score(pre_scores.get(it.item_id, 0.0)), "")
    if missing:
        warnings.append(f"rank_filled_missing_ids:{missing}")

    return result, False, warnings


def format_why_picked(
    item: Item,
    *,
    is_wildcard: bool = False,
    threads_by_id: dict[str, dict[str, Any]] | None = None,
    queued_on: str | None = None,
    today_str: str = "",
) -> str:
    """Exact B9 step 6 + R11 why_picked templates (no LLM)."""
    if queued_on is not None:
        base = f"You queued this on {queued_on}."
    elif item.lane == "thread" and item.triggered_by and threads_by_id:
        th = threads_by_id.get(item.triggered_by) or {}
        concept = th.get("concept") or "your thread"
        created = th.get("created") or today_str
        base = f"Matches your thread {item.triggered_by} ({concept}) from {created}."
    elif item.lane == "archive":
        pt = primary_topic(item.topics) or "finance"
        base = f"Evergreen piece on {pt}, a topic you have read little of lately."
    elif item.lane == "research":
        base = "Recent research from arXiv in your finance categories."
    elif item.lane == "added":
        base = f"You added this link on {today_str}."
    else:
        sname = item.source_name or item.source_id
        base = f"New from {sname} ({item.tier} source)."

    if is_wildcard:
        return f"{base} (wildcard)"
    return base


def _compute_adj_score(
    item: Item,
    base_score: float,
    *,
    region_share_7d: float | None,
    target_global: float,
    region_bonus: float,
) -> float:
    if region_share_7d is None or item.region != "global":
        return base_score
    if region_share_7d < target_global - 0.05:
        return base_score + region_bonus
    if region_share_7d > target_global + 0.05:
        return base_score - region_bonus
    return base_score


def select_picks(
    shortlist: list[Item],
    scores: dict[str, tuple[float, str]],
    profile: ProfileConfig,
    *,
    topic_need: dict[str, float],
    region_share_7d: float | None,
    today_str: str,
    open_threads: list[dict[str, Any]] | None = None,
    promoted_entries: list[dict[str, Any]] | None = None,
    llm_degraded: bool = False,
) -> SelectionResult:
    """Run exact B9 selection algorithm with R10 (hard constraints on all slots) and R21."""
    warnings: list[str] = []
    threads_list = open_threads or []
    threads_by_id = {str(t.get("id", "")): t for t in threads_list}
    neediest_3 = set(_top_neediest_topics(topic_need, profile.topics, n=3))

    target_global = profile.region_mix["global"]
    adj_map: dict[str, float] = {}
    for it in shortlist:
        base_s = scores.get(it.item_id, (0.0, ""))[0]
        adj_map[it.item_id] = _compute_adj_score(
            it,
            base_s,
            region_share_7d=region_share_7d,
            target_global=target_global,
            region_bonus=profile.limits.region_bonus,
        )

    def _sort_key(it: Item) -> tuple[float, str]:
        return (-adj_map.get(it.item_id, 0.0), it.item_id)

    picks: list[Pick] = []
    picked_ids: set[str] = set()

    def _counts(current: list[Pick]) -> tuple[int, int, int]:
        news_n = sum(1 for p in current if p.item.kind == "news")
        exp_n = sum(1 for p in current if p.item.tier == "experimental")
        glob_n = sum(1 for p in current if p.item.region == "global")
        return news_n, exp_n, glob_n

    def _has_remaining_india(pool: list[Item], used: set[str]) -> bool:
        return any(it.region == "india" and it.item_id not in used for it in pool)

    def _satisfies_hard(
        it: Item,
        current: list[Pick],
        pool: list[Item],
        used: set[str],
    ) -> bool:
        news_n, exp_n, glob_n = _counts(current)
        if it.kind == "news" and news_n >= 1:
            return False
        if it.tier == "experimental" and exp_n >= 1:
            return False
        if it.region == "global" and glob_n >= 1:
            if _has_remaining_india(pool, used):
                return False
        return True

    deep_slots = profile.daily.deep_count
    skim_slots = profile.daily.skim_count
    deep_filled = 0
    skim_filled = 0

    for q in promoted_entries or []:
        prom = q.get("promote")
        if prom not in ("deep", "skim"):
            continue
        if prom == "deep" and deep_filled >= deep_slots:
            continue
        if prom == "skim" and skim_filled >= skim_slots:
            continue
        it = Item(
            item_id=str(q["item_id"]),
            url=str(q["url"]),
            title=str(q["title"]),
            source_id=str(q["source_id"]),
            published=q.get("published"),
            excerpt=str(q.get("excerpt") or ""),
            kind=str(q["kind"]),
            region=str(q["region"]),
            tier=str(q["tier"]),
            access=str(q["access"]),
            topics=list(q.get("topics") or []),
            reading_minutes=q.get("reading_minutes"),
            lane="queue",
            triggered_by=None,
            source_name=str(q.get("source_name") or q["source_id"]),
        )
        if it.item_id in picked_ids:
            continue
        q_date = str(q.get("queued_on") or today_str)
        why = format_why_picked(it, queued_on=q_date, today_str=today_str)
        picks.append(
            Pick(
                item=it,
                role=prom,
                score=1.0,
                adj_score=1.0,
                reason="",
                why_picked=why,
                is_promoted=True,
            )
        )
        picked_ids.add(it.item_id)
        if prom == "deep":
            deep_filled += 1
        else:
            skim_filled += 1

    thread_deep_skipped_low_score = False
    while deep_filled < deep_slots:
        eligible = [
            it
            for it in shortlist
            if it.item_id not in picked_ids
            and it.kind in _DEEP_ELIGIBLE_KINDS
            and _satisfies_hard(it, picks, shortlist, picked_ids)
        ]
        if not eligible:
            break
        best_all = sorted(eligible, key=_sort_key)[0]
        thread_elig = [it for it in eligible if it.lane == "thread"]
        if thread_elig:
            best_thread = sorted(thread_elig, key=_sort_key)[0]
            best_thread_s = scores.get(best_thread.item_id, (0.0, ""))[0]
            if best_thread_s >= 0.5:
                chosen = best_thread
            else:
                chosen = best_all
                if chosen.item_id != best_thread.item_id:
                    thread_deep_skipped_low_score = True
        else:
            chosen = best_all
        base_s, reason = scores.get(chosen.item_id, (0.0, ""))
        picks.append(
            Pick(
                item=chosen,
                role="deep",
                score=base_s,
                adj_score=adj_map[chosen.item_id],
                reason=reason,
                why_picked=format_why_picked(
                    chosen, threads_by_id=threads_by_id, today_str=today_str
                ),
            )
        )
        picked_ids.add(chosen.item_id)
        deep_filled += 1

    deep_sources = {p.item.source_id for p in picks if p.role == "deep"}
    if skim_filled < skim_slots:
        wc_cands = [
            it
            for it in shortlist
            if it.item_id not in picked_ids
            and it.source_id not in deep_sources
            and _satisfies_hard(it, picks, shortlist, picked_ids)
            and (
                it.lane in ("archive", "research")
                or (primary_topic(it.topics) in neediest_3)
            )
        ]
        if wc_cands:
            chosen = sorted(wc_cands, key=_sort_key)[0]
            base_s, reason = scores.get(chosen.item_id, (0.0, ""))
            picks.append(
                Pick(
                    item=chosen,
                    role="skim",
                    score=base_s,
                    adj_score=adj_map[chosen.item_id],
                    reason=reason,
                    why_picked=format_why_picked(
                        chosen,
                        is_wildcard=True,
                        threads_by_id=threads_by_id,
                        today_str=today_str,
                    ),
                    is_wildcard=True,
                )
            )
            picked_ids.add(chosen.item_id)
            skim_filled += 1

    while skim_filled < skim_slots:
        hard_ok = [
            it
            for it in shortlist
            if it.item_id not in picked_ids
            and _satisfies_hard(it, picks, shortlist, picked_ids)
        ]
        if not hard_ok:
            break

        picked_topics = {
            primary_topic(p.item.topics)
            for p in picks
            if primary_topic(p.item.topics) is not None
        }
        picked_sources = {p.item.source_id for p in picks}

        tier1 = [
            it
            for it in hard_ok
            if (primary_topic(it.topics) not in picked_topics)
            and (it.source_id not in picked_sources)
        ]
        tier2 = [it for it in hard_ok if it.source_id not in picked_sources]
        pool_for_slot = tier1 or tier2 or hard_ok
        chosen = sorted(pool_for_slot, key=_sort_key)[0]
        base_s, reason = scores.get(chosen.item_id, (0.0, ""))
        picks.append(
            Pick(
                item=chosen,
                role="skim",
                score=base_s,
                adj_score=adj_map[chosen.item_id],
                reason=reason,
                why_picked=format_why_picked(
                    chosen, threads_by_id=threads_by_id, today_str=today_str
                ),
            )
        )
        picked_ids.add(chosen.item_id)
        skim_filled += 1

    thread_cands = [it for it in shortlist if it.lane == "thread"]
    non_thread_cands = [it for it in shortlist if it.lane != "thread"]
    non_promoted_skims = [p for p in picks if p.role == "skim" and not p.is_promoted]

    if threads_list and thread_cands and not any(p.item.lane == "thread" for p in picks):
        if non_promoted_skims:
            worst_skim = min(non_promoted_skims, key=lambda p: (p.adj_score, p.item.item_id))
            remaining_picks = [p for p in picks if p is not worst_skim]
            rem_ids = {p.item.item_id for p in remaining_picks}
            repl_cands = [
                it
                for it in thread_cands
                if it.item_id not in rem_ids
                and _satisfies_hard(it, remaining_picks, shortlist, rem_ids)
            ]
            if repl_cands:
                best = sorted(repl_cands, key=_sort_key)[0]
                base_s, reason = scores.get(best.item_id, (0.0, ""))
                idx = picks.index(worst_skim)
                picks[idx] = Pick(
                    item=best,
                    role="skim",
                    score=base_s,
                    adj_score=adj_map[best.item_id],
                    reason=reason,
                    why_picked=format_why_picked(
                        best,
                        is_wildcard=worst_skim.is_wildcard,
                        threads_by_id=threads_by_id,
                        today_str=today_str,
                    ),
                    is_wildcard=worst_skim.is_wildcard,
                )

    elif picks and all(p.item.lane == "thread" for p in picks) and non_thread_cands:
        if non_promoted_skims:
            worst_skim = min(non_promoted_skims, key=lambda p: (p.adj_score, p.item.item_id))
            remaining_picks = [p for p in picks if p is not worst_skim]
            rem_ids = {p.item.item_id for p in remaining_picks}
            repl_cands = [
                it
                for it in non_thread_cands
                if it.item_id not in rem_ids
                and _satisfies_hard(it, remaining_picks, shortlist, rem_ids)
            ]
            if repl_cands:
                best = sorted(repl_cands, key=_sort_key)[0]
                base_s, reason = scores.get(best.item_id, (0.0, ""))
                idx = picks.index(worst_skim)
                picks[idx] = Pick(
                    item=best,
                    role="skim",
                    score=base_s,
                    adj_score=adj_map[best.item_id],
                    reason=reason,
                    why_picked=format_why_picked(
                        best,
                        is_wildcard=worst_skim.is_wildcard,
                        threads_by_id=threads_by_id,
                        today_str=today_str,
                    ),
                    is_wildcard=worst_skim.is_wildcard,
                )

    has_global_cand = any(it.region == "global" for it in shortlist)
    global_picked = sum(1 for p in picks if p.item.region == "global")
    global_under_target = (
        region_share_7d is not None and region_share_7d < target_global - 0.05
    )
    if (global_under_target or not has_global_cand) and global_picked == 0 and picks:
        warnings.append("global_shortfall")

    if not picks:
        warnings.append("zero_picks_selected")

    return SelectionResult(
        picks=picks,
        warnings=warnings,
        llm_degraded=llm_degraded,
        thread_deep_skipped_low_score=thread_deep_skipped_low_score,
    )
