"""Candidate pre-filtering, LLM ranking with anti-hallucination guard, and selection rules."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from scrip.config import ProfileConfig
from scrip.llm import GeminiClient, LLMError, wrap_untrusted_text
from scrip.models import Candidate

_QUANT_CATEGORIES = ("q-fin.",)
_QUANT_KEYWORDS = (
    "portfolio",
    "quant",
    "financial",
    "finance",
    "trading",
    "s&p",
    "stock",
    "market microstructure",
    "arbitrage",
    "volatility",
    "asset pricing",
)


@dataclass
class Pick:
    candidate: Candidate
    role: str  # "deep" or "skim"
    score: float
    why_picked: str
    gap_ids: list[str] = field(default_factory=list)


@dataclass
class RankingResult:
    picks: list[Pick]
    llm_used: bool
    llm_degraded: bool
    dropped_hallucinated_ids: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def is_quant_candidate(cand: Candidate) -> bool:
    """Return True if candidate leans quantitative finance."""
    if any(cat.lower().startswith(_QUANT_CATEGORIES) for cat in cand.categories):
        return True
    haystack = f"{cand.title} {cand.abstract}".lower()
    return any(kw in haystack for kw in _QUANT_KEYWORDS)


def heuristic_score(
    cand: Candidate,
    profile: ProfileConfig,
    now: datetime | None = None,
) -> float:
    """Deterministic fallback score combining lane weight, recency, citations, and keywords."""
    ref_now = now or datetime.now(UTC)
    lane_weight = profile.lanes.get(cand.lane, 0.1) * 40.0

    recency_bonus = 0.0
    if cand.published:
        try:
            pub_dt = datetime.strptime(cand.published[:10], "%Y-%m-%d").replace(tzinfo=UTC)
            age_days = max(0, (ref_now - pub_dt).days)
            recency_bonus = max(0.0, 20.0 - age_days * 1.2)
        except ValueError:
            pass

    citation_bonus = min(20.0, math.log1p(max(0, cand.citation_count)) * 3.0)

    haystack = f"{cand.title} {cand.abstract}".lower()
    kw_hits = sum(1 for kw in profile.keywords if kw.lower() in haystack)
    kw_bonus = min(20.0, kw_hits * 6.0)

    return round(lane_weight + recency_bonus + citation_bonus + kw_bonus, 3)


def prefilter_candidates(
    candidates: list[Candidate],
    profile: ProfileConfig,
    max_candidates: int = 40,
    now: datetime | None = None,
) -> list[Candidate]:
    """FR-RANK-1: cap candidates to `max_candidates` via cheap deterministic scoring."""
    scored = sorted(
        candidates,
        key=lambda c: heuristic_score(c, profile, now=now),
        reverse=True,
    )
    return scored[:max_candidates]


def _default_why_picked(cand: Candidate, open_gaps: list[dict[str, Any]]) -> str:
    queue_suffix = " (from your queue)" if cand.source == "queue" else ""
    if cand.lane == "gap" and cand.triggered_by:
        for gap in open_gaps:
            if gap.get("id") == cand.triggered_by:
                concept = gap.get("concept") or gap.get("text") or cand.triggered_by
                created = gap.get("created") or "recently"
                return (
                    f"Addresses your open gap '{concept}' ({cand.triggered_by}) "
                    f"logged on {created}{queue_suffix}."
                )
        return f"Matches your open gap {cand.triggered_by}{queue_suffix}."
    if cand.lane == "citation" and cand.triggered_by:
        return f"Connected via citations to your recent note ({cand.triggered_by})."
    if cand.lane == "essential":
        if cand.triggered_by == "essential:classic":
            return "Weekly foundational classic outside your active gap loop."
        return "Broad field pick outside your active gap loop to keep breadth high."
    return "Fresh arXiv paper matching your configured categories and research keywords."


def _ensure_gap_attribution(
    cand: Candidate,
    reason: str,
    open_gaps: list[dict[str, Any]],
) -> str:
    """Guarantee gap-lane picks name the triggering gap + date and queue tag."""
    text = reason.strip()
    if cand.lane == "gap" and cand.triggered_by:
        gap = next((g for g in open_gaps if g.get("id") == cand.triggered_by), None)
        if gap is not None:
            created = str(gap.get("created") or "")
            concept = str(gap.get("concept") or cand.triggered_by)
            if created and created not in text:
                text = (
                    f"{text.rstrip('.')} (triggered by gap "
                    f"{cand.triggered_by} '{concept}', {created})."
                )
    if cand.source == "queue" and "from your queue" not in text.lower():
        text = f"{text.rstrip('.')} (from your queue)."
    return text


def _build_ranking_prompt(
    candidates: list[Candidate],
    profile: ProfileConfig,
    open_gaps: list[dict[str, Any]],
    notes_summary: str,
) -> str:
    compact_candidates = [
        {
            "id": c.paper_id,
            "lane": c.lane,
            "source": c.source,
            "title": c.title,
            "published": c.published,
            "citations": c.citation_count,
            "categories": c.categories[:5],
            "triggered_by": c.triggered_by,
            "tag": "from your queue" if c.source == "queue" else None,
            "abstract": c.abstract[:1500],
        }
        for c in candidates
    ]
    compact_gaps = [
        {
            "id": g.get("id"),
            "concept": g.get("concept"),
            "type": g.get("type"),
            "created": g.get("created"),
            "text": str(g.get("text") or "")[:200],
        }
        for g in open_gaps
        if g.get("status") == "open"
    ]

    notes_block = wrap_untrusted_text(
        "notes_summary", notes_summary or "No notes yet.", max_chars=1500
    )
    gaps_block = wrap_untrusted_text(
        "open_gaps", json.dumps(compact_gaps, ensure_ascii=False), max_chars=2500
    )
    cands_block = wrap_untrusted_text(
        "candidates", json.dumps(compact_candidates, ensure_ascii=False), max_chars=28000
    )

    return (
        "You are Scout, a research paper ranker for a single learner.\n"
        "CRITICAL RULE: You MUST select ONLY from the exact candidate `id` values provided below. "
        "Any unknown or invented ID invalidates the response.\n\n"
        f"Learner level: {profile.level}\n"
        f"Interests: {', '.join(profile.interests)}\n"
        f"Quant share target: {profile.quant_share:.2f}\n\n"
        f"Recent reading summary:\n{notes_block}\n\n"
        f"Open gaps:\n{gaps_block}\n\n"
        f"Candidates:\n{cands_block}\n\n"
        "Return a JSON array of objects, each with keys:\n"
        '- "id": exact candidate id string from the list above\n'
        '- "score": number from 0 to 100 (higher = better fit; prioritize open gaps '
        "and high-value prerequisites)\n"
        '- "reason": one plain-language sentence explaining why this paper was picked '
        "(cite gap concept/date if triggered by a gap, and mention 'from your queue' if tagged)\n"
        "Sort the array from highest score to lowest."
    )


def _validate_ranking_response(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a non-empty JSON array of ranked items")
    validated: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Each ranking entry must be an object")
        pid = item.get("id")
        score = item.get("score")
        reason = item.get("reason")
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError("Each entry must have a non-empty string 'id'")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"Invalid numeric score for {pid}")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Missing reason for {pid}")
        validated.append({"id": pid.strip(), "score": float(score), "reason": reason.strip()})
    return validated


def _select_picks(
    ranked_entries: list[tuple[Candidate, float, str]],
    profile: ProfileConfig,
    open_gaps: list[dict[str, Any]],
) -> list[Pick]:
    """Apply FR-RANK-3 & FR-RANK-4 selection rules (deep/skims, lane diversity, quant mix)."""
    total_needed = profile.daily.deep_count + profile.daily.skim_count
    if not ranked_entries or total_needed <= 0:
        return []

    selected: list[tuple[Candidate, float, str]] = []
    used_ids: set[str] = set()
    used_lanes: set[str] = set()
    distinct_lanes_available = {c.lane for c, _, _ in ranked_entries}
    non_gap_available = any(c.lane != "gap" for c, _, _ in ranked_entries)
    quant_available = any(is_quant_candidate(c) for c, _, _ in ranked_entries)

    def _pick_first(predicate) -> tuple[Candidate, float, str] | None:
        for entry in ranked_entries:
            cand = entry[0]
            if cand.paper_id in used_ids:
                continue
            if predicate(cand):
                return entry
        return None

    if profile.daily.deep_count > 0:
        deep_entry = _pick_first(lambda c: c.lane == "gap") or ranked_entries[0]
        selected.append(deep_entry)
        used_ids.add(deep_entry[0].paper_id)
        used_lanes.add(deep_entry[0].lane)

    while len(selected) < total_needed and len(used_ids) < len(ranked_entries):
        slots_left = total_needed - len(selected)
        has_non_gap = any(c.lane != "gap" for c, _, _ in selected)
        has_quant = any(is_quant_candidate(c) for c, _, _ in selected)
        need_non_gap = non_gap_available and not has_non_gap and slots_left == 1
        need_quant = (
            quant_available
            and profile.quant_share >= 0.25
            and not has_quant
            and total_needed >= 2
            and slots_left == 1
        )
        enforce_unique_lane = len(used_lanes) < len(distinct_lanes_available)

        entry = None
        if need_non_gap and need_quant:
            entry = _pick_first(
                lambda c, u=enforce_unique_lane: c.lane != "gap"
                and is_quant_candidate(c)
                and (not u or c.lane not in used_lanes)
            )
        if entry is None and need_non_gap:
            entry = _pick_first(
                lambda c, u=enforce_unique_lane: c.lane != "gap"
                and (not u or c.lane not in used_lanes)
            )
        if entry is None and need_quant:
            entry = _pick_first(
                lambda c, u=enforce_unique_lane: is_quant_candidate(c)
                and (not u or c.lane not in used_lanes)
            )
        if entry is None and enforce_unique_lane:
            entry = _pick_first(lambda c: c.lane not in used_lanes)
        if entry is None:
            entry = _pick_first(lambda _: True)
        if entry is None:
            break

        selected.append(entry)
        used_ids.add(entry[0].paper_id)
        used_lanes.add(entry[0].lane)

    picks: list[Pick] = []
    for idx, (cand, score, reason) in enumerate(selected):
        role = "deep" if idx < profile.daily.deep_count else "skim"
        gap_ids = [cand.triggered_by] if cand.lane == "gap" and cand.triggered_by else []
        final_why = _ensure_gap_attribution(cand, reason, open_gaps)
        picks.append(
            Pick(candidate=cand, role=role, score=score, why_picked=final_why, gap_ids=gap_ids)
        )
    return picks


def rank_and_select(
    candidates: list[Candidate],
    profile: ProfileConfig,
    open_gaps: list[dict[str, Any]],
    notes_summary: str = "",
    llm_client: GeminiClient | None = None,
    now: datetime | None = None,
) -> RankingResult:
    """Pre-filter, rank with Gemini (dropping hallucinated IDs) or fallback, and select picks."""
    bounded = prefilter_candidates(candidates, profile, max_candidates=40, now=now)
    if not bounded:
        return RankingResult(picks=[], llm_used=False, llm_degraded=False, notes=["No candidates"])

    by_id = {c.paper_id: c for c in bounded}
    dropped_hallucinated: list[str] = []
    ranked_entries: list[tuple[Candidate, float, str]] = []
    llm_used = False
    llm_degraded = False
    notes: list[str] = []

    if llm_client is not None:
        prompt = _build_ranking_prompt(bounded, profile, open_gaps, notes_summary)
        try:
            raw_ranked = llm_client.complete_json(
                prompt, _validate_ranking_response, use_lite=False
            )
            seen_ids: set[str] = set()
            for item in raw_ranked:
                pid = item["id"]
                if pid not in by_id:
                    dropped_hallucinated.append(pid)
                    continue
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                ranked_entries.append((by_id[pid], item["score"], item["reason"]))

            if ranked_entries:
                llm_used = True
                for cand in bounded:
                    if cand.paper_id not in seen_ids:
                        ranked_entries.append(
                            (
                                cand,
                                heuristic_score(cand, profile, now=now),
                                _default_why_picked(cand, open_gaps),
                            )
                        )
            else:
                llm_degraded = True
                notes.append("LLM returned only unknown/hallucinated IDs; used heuristic fallback.")
        except LLMError as exc:
            llm_degraded = True
            notes.append(f"LLM ranking failed ({exc}); used heuristic fallback.")

    if not ranked_entries:
        ranked_entries = [
            (cand, heuristic_score(cand, profile, now=now), _default_why_picked(cand, open_gaps))
            for cand in bounded
        ]
        ranked_entries.sort(key=lambda item: item[1], reverse=True)

    picks = _select_picks(ranked_entries, profile, open_gaps)
    return RankingResult(
        picks=picks,
        llm_used=llm_used,
        llm_degraded=llm_degraded,
        dropped_hallucinated_ids=dropped_hallucinated,
        notes=notes,
    )
