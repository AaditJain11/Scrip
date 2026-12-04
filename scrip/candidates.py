"""Candidate retrieval, normalization, deduplication, and exclusion across lanes."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from scrip.config import ProfileConfig
from scrip.gaps import select_gaps_for_lane
from scrip.models import Candidate
from scrip.sources.arxiv import ArxivClient, ArxivError
from scrip.sources.s2 import SemanticScholarClient, SemanticScholarError

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


@dataclass
class GatherResult:
    candidates: list[Candidate]
    lane_counts: dict[str, int] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    s2_calls_used: int = 0
    s2_calls_skipped: int = 0
    gaps_searched: list[str] = field(default_factory=list)


def normalize_title(title: str) -> str:
    """Lowercase and strip punctuation/whitespace for title deduplication."""
    return _NON_ALNUM_RE.sub(" ", title.lower()).strip()


def deduplicate_candidates(candidates: list[Candidate]) -> list[Candidate]:
    """Deduplicate by arXiv ID, then DOI, then normalized title (preserving first seen)."""
    seen_arxiv: set[str] = set()
    seen_doi: set[str] = set()
    seen_titles: set[str] = set()
    unique: list[Candidate] = []

    for cand in candidates:
        arxiv_key = (cand.arxiv_id or "").strip().lower()
        if not arxiv_key and cand.paper_id.startswith("arxiv:"):
            arxiv_key = cand.paper_id.removeprefix("arxiv:").strip().lower()

        doi_key = (cand.doi or "").strip().lower()
        if not doi_key and cand.paper_id.startswith("doi:"):
            doi_key = cand.paper_id.removeprefix("doi:").strip().lower()

        title_key = normalize_title(cand.title)

        if arxiv_key and arxiv_key in seen_arxiv:
            continue
        if doi_key and doi_key in seen_doi:
            continue
        if title_key and title_key in seen_titles:
            continue

        if arxiv_key:
            seen_arxiv.add(arxiv_key)
        if doi_key:
            seen_doi.add(doi_key)
        if title_key:
            seen_titles.add(title_key)
        unique.append(cand)

    return unique


def _is_excluded_by_seen(
    paper_id: str,
    seen_records: list[dict[str, Any]],
    now: datetime,
    cooldown_days: int = 60,
) -> bool:
    for rec in seen_records:
        if rec.get("paper_id") != paper_id:
            continue
        status = rec.get("status")
        if status == "read":
            return True
        if status in ("skipped", "expired"):
            date_str = str(rec.get("date") or "")
            try:
                rec_dt = datetime.strptime(date_str[:10], "%Y-%m-%d").replace(tzinfo=UTC)
                if (now - rec_dt).days < cooldown_days:
                    return True
            except ValueError:
                return True
    return False


def filter_excluded_candidates(
    candidates: list[Candidate],
    seen_records: list[dict[str, Any]],
    queue_records: list[dict[str, Any]],
    profile: ProfileConfig,
    now: datetime | None = None,
    open_pick_ids: set[str] | None = None,
) -> list[Candidate]:
    """Exclude papers in seen.json (within cooldown), queue.json (unless queue-pool), or blocked."""
    ref_now = now or datetime.now(UTC)
    queued_ids = {rec.get("paper_id") for rec in queue_records if rec.get("paper_id")}
    blocked_kw = [k.lower() for k in profile.blocked_keywords]
    blocked_auth = [a.lower() for a in profile.blocked_authors]

    active_open = open_pick_ids or set()
    kept: list[Candidate] = []
    for cand in candidates:
        if cand.paper_id in active_open:
            continue
        if cand.paper_id in queued_ids and cand.source != "queue":
            continue
        if _is_excluded_by_seen(cand.paper_id, seen_records, ref_now):
            continue
        text = f"{cand.title} {cand.abstract}".lower()
        if any(kw in text for kw in blocked_kw):
            continue
        authors_lower = [a.lower() for a in cand.authors]
        if any(b in author for b in blocked_auth for author in authors_lower):
            continue
        kept.append(cand)
    return kept


def _recent_note_papers(notes_dir: Path, limit: int = 10) -> list[tuple[str, str]]:
    """Return up to `limit` (paper_id, note_path) pairs from the newest notes."""
    if not notes_dir.exists():
        return []
    note_files = sorted(
        (p for p in notes_dir.glob("*.md") if p.is_file()),
        key=lambda p: p.name,
        reverse=True,
    )[:limit]

    results: list[tuple[str, str]] = []
    for note_path in note_files:
        text = note_path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            continue
        parts = text.split("---", 2)
        if len(parts) < 3:
            continue
        try:
            fm = yaml.safe_load(parts[1]) or {}
        except yaml.YAMLError:
            continue
        pid = fm.get("paper_id")
        if isinstance(pid, str) and pid.strip():
            results.append((pid.strip(), str(note_path)))
    return results


def _queries_for_gap_strategy(gap: dict[str, Any]) -> list[str]:
    """FR-GAP-6: order queries according to gap type (prerequisite/detail/open_question)."""
    queries = [str(q).strip() for q in (gap.get("queries") or []) if str(q).strip()]
    if not queries:
        fallback = str(gap.get("concept") or gap.get("text") or "").strip()
        return [fallback] if fallback else []
    gap_type = str(gap.get("type") or "detail").lower()
    if gap_type == "prerequisite" and len(queries) >= 2:
        return [queries[1], queries[0], *queries[2:]]
    if gap_type == "open_question" and len(queries) >= 3:
        return [queries[2], queries[0], queries[1]]
    return queries


def _match_queue_pool_for_gap(
    gap: dict[str, Any],
    queue_records: list[dict[str, Any]],
) -> list[Candidate]:
    """A3: match queued papers whose title/abstract aligns with an open gap's concept."""
    concept = str(gap.get("concept") or "").strip().lower()
    tokens = [t for t in _NON_ALNUM_RE.split(concept) if len(t) >= 3]
    if not tokens:
        return []

    matched: list[Candidate] = []
    for rec in queue_records:
        pid = str(rec.get("paper_id") or "").strip()
        title = str(rec.get("title") or "").strip()
        abstract = str(rec.get("abstract") or "").strip()
        if not pid or not title:
            continue
        haystack = f"{title} {abstract}".lower()
        hits = sum(1 for tok in tokens if tok in haystack)
        if hits >= max(1, min(2, len(tokens))):
            matched.append(
                Candidate(
                    paper_id=pid,
                    source="queue",
                    title=title,
                    authors=list(rec.get("authors") or []),
                    abstract=abstract,
                    published=str(rec.get("queued_date") or ""),
                    venue="from your queue",
                    citation_count=int(rec.get("citation_count") or 0),
                    url=str(rec.get("url") or ""),
                    categories=list(rec.get("categories") or []),
                    lane="gap",
                    triggered_by=str(gap.get("id") or ""),
                    tldr="from your queue",
                )
            )
    return matched


def build_gap_lane(
    gaps: list[dict[str, Any]],
    queue_records: list[dict[str, Any]],
    arxiv_client: ArxivClient,
    s2_client: SemanticScholarClient,
    *,
    max_gaps: int,
    now: datetime | None = None,
    failures: list[str] | None = None,
) -> tuple[list[Candidate], list[str]]:
    """FR-CAND-3, FR-GAP-5/6, A3, A4: search arXiv always + S2 if available + queue pool."""
    ref_now = now or datetime.now(UTC)
    selected = select_gaps_for_lane(gaps, max_gaps=max_gaps)
    if not selected:
        return [], []

    all_candidates: list[Candidate] = []
    searched_ids: list[str] = []

    for gap in selected:
        gid = str(gap["id"])
        gap_type = str(gap.get("type") or "detail").lower()
        ordered_queries = _queries_for_gap_strategy(gap)
        per_gap: list[Candidate] = []

        # A3: queue pool candidates matching this gap's concept
        per_gap.extend(_match_queue_pool_for_gap(gap, queue_records))

        # A4: ALWAYS run arXiv search for each selected gap
        for query in ordered_queries[:2]:
            try:
                per_gap.extend(
                    arxiv_client.search_query(query, max_results=5, lane="gap", triggered_by=gid)
                )
            except ArxivError as exc:
                if failures is not None:
                    failures.append(f"gap {gid} (arXiv): {exc}")

        # S2 search only if available (graceful fallback on any S2 error)
        s2_kwargs: dict[str, Any] = {"limit": 5, "lane": "gap", "triggered_by": gid}
        if gap_type == "prerequisite":
            s2_kwargs["min_citation_count"] = 20
        elif gap_type == "open_question":
            s2_kwargs["year"] = f"{ref_now.year - 1}-{ref_now.year}"

        for query in ordered_queries[:2]:
            try:
                per_gap.extend(s2_client.search_papers(query, **s2_kwargs))
            except SemanticScholarError as exc:
                if failures is not None:
                    failures.append(f"gap {gid} (S2 skipped, arXiv kept): {exc}")
                break

        gap["times_searched"] = int(gap.get("times_searched") or 0) + 1
        searched_ids.append(gid)
        all_candidates.extend(deduplicate_candidates(per_gap)[:10])

    return all_candidates, searched_ids


def build_niche_lane(
    profile: ProfileConfig,
    arxiv_client: ArxivClient,
    now: datetime | None = None,
    days: int = 7,
) -> list[Candidate]:
    """FR-CAND-2: arXiv papers from last `days` in configured categories, keyword-filtered."""
    return arxiv_client.search_recent(
        categories=profile.arxiv_categories,
        keywords=profile.keywords,
        max_results=60,
        days=days,
        now=now,
        lane="niche",
        fetch_size=60,
    )


def build_citation_lane(
    notes_dir: Path,
    s2_client: SemanticScholarClient,
    max_notes: int = 10,
) -> list[Candidate]:
    """FR-CAND-4: references and citations of papers in the last `max_notes` notes."""
    note_papers = _recent_note_papers(notes_dir, limit=max_notes)
    if not note_papers:
        return []

    candidates: list[Candidate] = []
    for paper_id, note_path in note_papers:
        refs = s2_client.get_references(paper_id, limit=10, triggered_by=note_path)
        cites = s2_client.get_citations(paper_id, limit=10, triggered_by=note_path)
        refs_sorted = sorted(refs, key=lambda c: c.citation_count, reverse=True)[:5]
        cites_sorted = sorted(cites, key=lambda c: c.published, reverse=True)[:5]
        candidates.extend(refs_sorted)
        candidates.extend(cites_sorted)
    return candidates


def build_essentials_lane(
    profile: ProfileConfig,
    s2_client: SemanticScholarClient,
    arxiv_client: ArxivClient,
    now: datetime | None = None,
    failures: list[str] | None = None,
) -> list[Candidate]:
    """FR-CAND-5 + Sec 20.3: recent trending work plus 1 foundational classic per week."""
    ref_now = now or datetime.now(UTC)
    recent_year = f"{ref_now.year - 1}-{ref_now.year}"
    query = " OR ".join(f'"{kw}"' for kw in profile.keywords[:3]) or "machine learning"

    candidates: list[Candidate] = []
    try:
        trending = s2_client.search_papers(
            query=query,
            limit=12,
            min_citation_count=20,
            year=recent_year,
            lane="essential",
            triggered_by="essential:trending",
        )
        candidates.extend(trending)

        if ref_now.weekday() == 6:
            classics = s2_client.search_papers(
                query=profile.keywords[0] if profile.keywords else "representation learning",
                limit=5,
                min_citation_count=500,
                year="2005-2019",
                lane="essential",
                triggered_by="essential:classic",
            )
            candidates.extend(classics[:2])
    except SemanticScholarError as exc:
        if failures is not None:
            failures.append(f"essential (S2 fallback to arXiv): {exc}")
        fallback = arxiv_client.search_recent(
            categories=profile.arxiv_categories,
            keywords=None,
            max_results=15,
            days=7,
            now=ref_now,
            lane="essential",
            fetch_size=60,
        )
        for cand in fallback:
            cand.triggered_by = "essential:arxiv_fallback"
        candidates.extend(fallback)

    return candidates


def gather_candidates(
    profile: ProfileConfig,
    seen_records: list[dict[str, Any]],
    queue_records: list[dict[str, Any]],
    arxiv_client: ArxivClient,
    s2_client: SemanticScholarClient,
    notes_dir: str | Path = "notes",
    now: datetime | None = None,
    gaps: list[dict[str, Any]] | None = None,
    open_pick_ids: set[str] | None = None,
) -> GatherResult:
    """Gather, deduplicate, and filter candidates across lanes with graceful degradation."""
    ref_now = now or datetime.now(UTC)
    raw_candidates: list[Candidate] = []
    failures: list[str] = []
    gaps_searched: list[str] = []

    # 1. Gap lane (T1: max 3 gaps without S2_API_KEY, 5 with)
    if gaps:
        max_gaps = 5 if s2_client.api_key else 3
        gap_cands, gaps_searched = build_gap_lane(
            gaps,
            queue_records,
            arxiv_client,
            s2_client,
            max_gaps=max_gaps,
            now=ref_now,
            failures=failures,
        )
        raw_candidates.extend(gap_cands)

    # 2. Niche-fresh lane (arXiv)
    try:
        niche = build_niche_lane(profile, arxiv_client, now=ref_now, days=7)
        raw_candidates.extend(niche)
    except ArxivError as exc:
        failures.append(f"niche (arXiv): {exc}")

    # 3. Citation lane (Semantic Scholar)
    try:
        citation = build_citation_lane(Path(notes_dir), s2_client)
        raw_candidates.extend(citation)
    except SemanticScholarError as exc:
        failures.append(f"citation (S2): {exc}")

    # 4. Essentials lane (S2 with arXiv fallback)
    try:
        essentials = build_essentials_lane(
            profile, s2_client, arxiv_client, now=ref_now, failures=failures
        )
        raw_candidates.extend(essentials)
    except (SemanticScholarError, ArxivError) as exc:
        failures.append(f"essential: {exc}")

    deduped = deduplicate_candidates(raw_candidates)
    filtered = filter_excluded_candidates(
        deduped,
        seen_records=seen_records,
        queue_records=queue_records,
        profile=profile,
        now=ref_now,
        open_pick_ids=open_pick_ids,
    )

    if not filtered and not failures:
        try:
            relaxed = build_niche_lane(profile, arxiv_client, now=ref_now, days=14)
            deduped = deduplicate_candidates(relaxed)
            filtered = filter_excluded_candidates(
                deduped,
                seen_records=seen_records,
                queue_records=queue_records,
                profile=profile,
                now=ref_now,
                open_pick_ids=open_pick_ids,
            )
        except ArxivError as exc:
            failures.append(f"niche-relaxed (arXiv): {exc}")

    lane_counts: dict[str, int] = {}
    for cand in filtered:
        lane_counts[cand.lane] = lane_counts.get(cand.lane, 0) + 1

    return GatherResult(
        candidates=filtered,
        lane_counts=lane_counts,
        failures=failures,
        s2_calls_used=s2_client.calls_used,
        s2_calls_skipped=s2_client.calls_skipped,
        gaps_searched=gaps_searched,
    )
