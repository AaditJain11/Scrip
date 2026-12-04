"""Gap extraction, resolution check, lifecycle, commands, and lane selection (M5 + polish)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from scrip.llm import GeminiClient, LLMError, wrap_untrusted_text
from scrip.store import read_json, write_json_atomic

VALID_GAP_TYPES = frozenset({"prerequisite", "detail", "open_question", "none"})
MAX_NEW_GAPS_PER_NOTE = 5
STALE_DAYS = 21

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_GAP_ID_NUM_RE = re.compile(r"^g_(\d+)$")


@dataclass
class ExtractionOutcome:
    created_ids: list[str] = field(default_factory=list)
    dropped_ids: list[str] = field(default_factory=list)
    truncated_count: int = 0
    pending_extraction: bool = False


@dataclass
class ResolutionOutcome:
    addressed_ids: list[str] = field(default_factory=list)
    medium_ids: list[str] = field(default_factory=list)
    dropped_hallucinated_ids: list[str] = field(default_factory=list)


def next_gap_id(gaps: list[dict[str, Any]]) -> str:
    """Allocate the next monotonically increasing `g_N` gap ID."""
    max_num = 0
    for gap in gaps:
        match = _GAP_ID_NUM_RE.match(str(gap.get("id") or ""))
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"g_{max_num + 1}"


def parse_gap_bullets(gaps_text: str) -> list[str]:
    """Extract non-empty gap bullet strings from a Gaps markdown section."""
    bullets: list[str] = []
    for raw_line in (gaps_text or "").splitlines():
        cleaned = _BULLET_PREFIX_RE.sub("", raw_line).strip()
        if not cleaned or cleaned.lower() in ("(none)", "none", "n/a", "-"):
            continue
        bullets.append(cleaned)
    return bullets


def _normalize_bullet(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _validate_extracted_gap(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object for extracted gap")
    gap_type = str(data.get("type") or "").strip().lower()
    if gap_type not in VALID_GAP_TYPES:
        raise ValueError(f"Invalid gap type '{gap_type}'")
    if gap_type == "none":
        return {"text": "", "concept": "", "type": "none", "queries": []}

    text = str(data.get("text") or "").strip()
    concept = str(data.get("concept") or "").strip()
    queries = data.get("queries")
    if not text or not concept:
        raise ValueError("Extracted gap requires non-empty 'text' and 'concept'")
    if (
        not isinstance(queries, list)
        or len(queries) != 3
        or not all(isinstance(q, str) and q.strip() for q in queries)
    ):
        raise ValueError("Extracted gap requires 'queries' as a list of 3 non-empty strings")

    return {
        "text": text,
        "concept": concept,
        "type": gap_type,
        "queries": [q.strip() for q in queries],
    }


def extract_single_gap(
    bullet: str,
    note_context: str,
    llm_client: GeminiClient,
) -> dict[str, Any]:
    """FR-GAP-1 + polish: concise gap text and keyword-style arXiv queries."""
    prompt = (
        "Extract a structured research gap from the bullet below.\n"
        "Return JSON with exact keys:\n"
        '- "text": concise, direct statement of the confusion (max 18 words; do NOT write '
        '"The learner does not understand...")\n'
        '- "concept": short 2-5 word technical concept label\n'
        '- "type": one of "prerequisite", "detail", "open_question", or "none"\n'
        '  Use "none" ONLY if the bullet is praise, filler, or not a real gap.\n'
        '- "queries": array of EXACTLY 3 short keyword-style arXiv search queries '
        '(3-6 technical terms each, NO full sentences or "why does..." questions; '
        'empty [] if type is "none"):\n'
        "  1) core technical concept keywords\n"
        "  2) broader tutorial/survey keywords (avoid coined paper acronyms)\n"
        "  3) mechanism/theory/stability keywords\n\n"
        f"Paper context:\n{wrap_untrusted_text('context', note_context, max_chars=800)}\n\n"
        f"Gap bullet:\n{wrap_untrusted_text('gap_bullet', bullet, max_chars=1000)}\n"
    )
    return llm_client.complete_json(prompt, _validate_extracted_gap, use_lite=True)


def reconcile_gaps_for_note(
    gaps: list[dict[str, Any]],
    *,
    source_note: str,
    gaps_text: str,
    note_context: str,
    created_date: str,
    llm_client: GeminiClient | None,
) -> ExtractionOutcome:
    """Extract new gaps (max 5 per note) and reconcile edits without duplicating."""
    outcome = ExtractionOutcome()
    bullets = parse_gap_bullets(gaps_text)
    if len(bullets) > MAX_NEW_GAPS_PER_NOTE:
        outcome.truncated_count = len(bullets) - MAX_NEW_GAPS_PER_NOTE
        bullets = bullets[:MAX_NEW_GAPS_PER_NOTE]

    existing_for_note = [
        g
        for g in gaps
        if g.get("source_note") == source_note and g.get("status") != "dropped_by_edit"
    ]
    new_norm_set = {_normalize_bullet(b) for b in bullets}

    kept_norms: set[str] = set()
    for gap in existing_for_note:
        orig_norm = _normalize_bullet(str(gap.get("raw_bullet") or gap.get("text") or ""))
        if orig_norm in new_norm_set:
            kept_norms.add(orig_norm)
        else:
            gap["status"] = "dropped_by_edit"
            outcome.dropped_ids.append(str(gap["id"]))

    bullets_to_extract = [b for b in bullets if _normalize_bullet(b) not in kept_norms]
    if not bullets_to_extract:
        return outcome

    if llm_client is None:
        outcome.pending_extraction = True
        return outcome

    for bullet in bullets_to_extract:
        try:
            extracted = extract_single_gap(bullet, note_context, llm_client)
        except LLMError:
            outcome.pending_extraction = True
            continue

        if extracted["type"] == "none":
            continue

        gid = next_gap_id(gaps)
        gaps.append(
            {
                "id": gid,
                "text": extracted["text"],
                "raw_bullet": bullet,
                "concept": extracted["concept"],
                "type": extracted["type"],
                "queries": extracted["queries"],
                "status": "open",
                "created": created_date,
                "source_note": source_note,
                "times_searched": 0,
                "picks_triggered": [],
                "addressed_by": None,
                "resolution_confidence": None,
                "stale_since": None,
                "boosted": False,
            }
        )
        outcome.created_ids.append(gid)

    return outcome


def _validate_resolution_response(data: Any) -> list[dict[str, str]]:
    if not isinstance(data, list):
        raise ValueError("Expected JSON array of gap resolution objects")
    validated: list[dict[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Each resolution entry must be an object")
        gid = str(item.get("gap_id") or "").strip()
        conf = str(item.get("confidence") or "").strip().lower()
        if not gid or conf not in ("high", "medium", "low"):
            raise ValueError(f"Invalid resolution entry: {item}")
        validated.append({"gap_id": gid, "confidence": conf})
    return validated


def check_gap_resolutions(
    gaps: list[dict[str, Any]],
    *,
    understood_text: str,
    note_path: str,
    understood_empty: bool,
    llm_client: GeminiClient | None,
) -> ResolutionOutcome:
    """FR-GAP-3: check if Understood text resolves PRIOR open gaps (excluding note's own gaps)."""
    outcome = ResolutionOutcome()
    if understood_empty or not understood_text.strip() or llm_client is None:
        return outcome

    open_gaps = [
        g
        for g in gaps
        if g.get("status") == "open" and g.get("source_note") != note_path
    ]
    if not open_gaps:
        return outcome

    open_by_id = {str(g["id"]): g for g in open_gaps}
    compact_open = [
        {"id": g["id"], "concept": g.get("concept", ""), "text": g.get("text", "")}
        for g in open_gaps
    ]
    prompt = (
        "Compare the learner's Understood reflection against their currently open gaps.\n"
        "CRITICAL RULE: Return ONLY gap_id values from the open gaps list below.\n"
        "Return a JSON array of objects: "
        '[{"gap_id": "g_N", "confidence": "high|medium|low"}].\n'
        "Return [] if none are resolved.\n\n"
        "Open gaps:\n"
        f"{wrap_untrusted_text('open_gaps', json.dumps(compact_open, ensure_ascii=False), 3000)}"
        "\n\n"
        f"Understood text:\n{wrap_untrusted_text('understood', understood_text, 4000)}\n"
    )

    try:
        matches = llm_client.complete_json(prompt, _validate_resolution_response, use_lite=True)
    except LLMError:
        return outcome

    seen: set[str] = set()
    for match in matches:
        gid = match["gap_id"]
        if gid not in open_by_id:
            outcome.dropped_hallucinated_ids.append(gid)
            continue
        if gid in seen:
            continue
        seen.add(gid)
        conf = match["confidence"]
        if conf == "high":
            gap = open_by_id[gid]
            gap["status"] = "addressed"
            gap["addressed_by"] = note_path
            gap["resolution_confidence"] = "high"
            gap["boosted"] = False
            outcome.addressed_ids.append(gid)
        elif conf == "medium":
            outcome.medium_ids.append(gid)

    return outcome


def mark_stale_gaps(gaps: list[dict[str, Any]], today: date) -> list[dict[str, Any]]:
    """FR-GAP-4: mark open gaps >= 21 days old as stale; return all currently stale gaps."""
    stale: list[dict[str, Any]] = []
    for gap in gaps:
        status = gap.get("status")
        if status == "open":
            created_str = str(gap.get("created") or "")
            try:
                created_dt = date.fromisoformat(created_str[:10])
            except ValueError:
                continue
            if (today - created_dt).days >= STALE_DAYS:
                gap["status"] = "stale"
                gap["stale_since"] = today.isoformat()
                stale.append(gap)
        elif status == "stale":
            stale.append(gap)
    return stale


def handle_gap_slash_command(
    command: str,
    args: str,
    gaps: list[dict[str, Any]],
) -> tuple[bool, str]:
    """A1: execute /resolve, /drop, /boost on gaps.json; unknown ID lists open IDs."""
    target_id = args.strip().split()[0] if args.strip() else ""
    open_ids = [str(g["id"]) for g in gaps if g.get("status") in ("open", "stale")]
    open_list_str = ", ".join(f"`{gid}`" for gid in open_ids) if open_ids else "(none)"

    target = next((g for g in gaps if str(g.get("id")) == target_id), None)
    if target is None:
        return (
            False,
            f"Unknown gap ID `{target_id or '(missing)'}`. Currently open/stale gaps: "
            f"{open_list_str}.",
        )

    if command == "resolve":
        target["status"] = "addressed"
        target["addressed_by"] = "manual"
        target["resolution_confidence"] = "manual"
        target["boosted"] = False
        return True, f"Marked gap `{target_id}` (`{target.get('concept', '')}`) as **addressed**."

    if command == "drop":
        target["status"] = "dropped"
        target["boosted"] = False
        return True, f"Dropped gap `{target_id}` (`{target.get('concept', '')}`)."

    if command == "boost":
        target["status"] = "open"
        target["stale_since"] = None
        target["boosted"] = True
        return (
            True,
            f"Boosted gap `{target_id}` (`{target.get('concept', '')}`) — "
            "it will be prioritized in the next gap lane.",
        )

    return False, f"Unsupported gap command `/{command}`."


def select_gaps_for_lane(
    gaps: list[dict[str, Any]],
    *,
    max_gaps: int,
) -> list[dict[str, Any]]:
    """FR-GAP-5 + T1: pick up to `max_gaps` open gaps (boost -> rotation -> unpicked -> newest)."""
    open_gaps = [g for g in gaps if g.get("status") == "open"]

    def _sort_key(g: dict[str, Any]) -> tuple[int, int, int, str]:
        boosted_rank = 0 if g.get("boosted") else 1
        times = int(g.get("times_searched") or 0)
        deprioritized_rank = 1 if times >= 2 else 0
        unpicked_rank = 0 if len(g.get("picks_triggered") or []) == 0 else 1
        created = str(g.get("created") or "0000-00-00")
        try:
            neg_ord = -date.fromisoformat(created[:10]).toordinal()
        except ValueError:
            neg_ord = 0
        return (boosted_rank, deprioritized_rank, unpicked_rank, f"{neg_ord:010d}")

    ordered = sorted(open_gaps, key=_sort_key)
    return ordered[:max_gaps]


def retry_pending_extractions(
    *,
    notes_dir: Path,
    gaps_path: Path,
    llm_client: GeminiClient | None,
    today: date,
) -> list[str]:
    """FR-NOTE-8: retry notes marked `gaps_pending_extraction: true` at daily run start."""
    if llm_client is None or not notes_dir.exists():
        return []

    gaps = read_json(gaps_path, default=[])
    if not isinstance(gaps, list):
        gaps = []

    retried_notes: list[str] = []
    for note_path in sorted(notes_dir.glob("*.md")):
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
        if not fm.get("gaps_pending_extraction"):
            continue

        body = parts[2]
        understood_match = re.search(
            r"##\s+Understood\s*\n(.*?)(?=\n##\s+Gaps\b|\Z)", body, re.DOTALL | re.IGNORECASE
        )
        gaps_match = re.search(r"##\s+Gaps\s*\n(.*)", body, re.DOTALL | re.IGNORECASE)
        understood_text = understood_match.group(1).strip() if understood_match else body.strip()
        gaps_text = gaps_match.group(1).strip() if gaps_match else ""

        rel_path = f"notes/{note_path.name}"
        context = f"{fm.get('title', '')} ({fm.get('paper_id', '')})"
        ext = reconcile_gaps_for_note(
            gaps,
            source_note=rel_path,
            gaps_text=gaps_text,
            note_context=context,
            created_date=str(fm.get("date_read") or today.isoformat()),
            llm_client=llm_client,
        )
        res = check_gap_resolutions(
            gaps,
            understood_text=understood_text,
            note_path=rel_path,
            understood_empty=bool(fm.get("understood_empty", False)),
            llm_client=llm_client,
        )
        if not ext.pending_extraction:
            fm["gaps_created"] = list(
                dict.fromkeys(list(fm.get("gaps_created") or []) + ext.created_ids)
            )
            fm["gaps_addressed"] = list(
                dict.fromkeys(list(fm.get("gaps_addressed") or []) + res.addressed_ids)
            )
            fm["gaps_pending_extraction"] = False
            fm_yaml = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip()
            updated = f"---\n{fm_yaml}\n---{body}"
            tmp_path = note_path.with_suffix(".md.tmp")
            tmp_path.write_text(updated, encoding="utf-8")
            tmp_path.replace(note_path)
            retried_notes.append(rel_path)

    if retried_notes:
        write_json_atomic(gaps_path, gaps)
    return retried_notes
