"""Thread extraction (with curiosity), resolution check, lifecycle, and commands (F4b)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from scrip.llm import GeminiClient, LLMError, wrap_untrusted_text
from scrip.store import read_json, write_json_atomic

logger = logging.getLogger(__name__)

VALID_THREAD_TYPES = frozenset({"prerequisite", "detail", "open_question", "curiosity", "none"})
MAX_NEW_THREADS_PER_NOTE = 5
DEFAULT_STALE_DAYS = 21

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_THREAD_ID_NUM_RE = re.compile(r"^t_(\d+)$")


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


def next_thread_id(threads: list[dict[str, Any]]) -> str:
    """Allocate the next monotonically increasing `t_N` thread ID (`t_1` first)."""
    max_num = 0
    for th in threads:
        match = _THREAD_ID_NUM_RE.match(str(th.get("id") or ""))
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"t_{max_num + 1}"


def parse_gap_bullets(gaps_text: str) -> list[str]:
    """Extract non-empty bullet strings from a Gaps markdown section."""
    bullets: list[str] = []
    for raw_line in (gaps_text or "").splitlines():
        cleaned = _BULLET_PREFIX_RE.sub("", raw_line).strip()
        if not cleaned or cleaned.lower() in ("(none)", "none", "n/a", "-"):
            continue
        bullets.append(cleaned)
    return bullets


def _normalize_bullet(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _validate_extracted_thread(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object for extracted thread")
    th_type = str(data.get("type") or "").strip().lower()
    if th_type not in VALID_THREAD_TYPES:
        raise ValueError(f"Invalid thread type '{th_type}'")
    if th_type == "none":
        return {"text": "", "concept": "", "type": "none", "queries": []}

    text = str(data.get("text") or "").strip()[:120]
    concept_words = str(data.get("concept") or "").strip().split()[:6]
    concept = " ".join(concept_words)
    queries = data.get("queries")
    if not text or not concept:
        raise ValueError("Extracted thread requires non-empty 'text' and 'concept'")
    if (
        not isinstance(queries, list)
        or len(queries) != 3
        or not all(isinstance(q, str) and q.strip() for q in queries)
    ):
        raise ValueError("Extracted thread requires 'queries' as a list of 3 non-empty strings")

    return {
        "text": text,
        "concept": concept,
        "type": th_type,
        "queries": [q.strip() for q in queries],
    }


def extract_single_thread(
    bullet: str,
    note_context: str,
    llm_client: GeminiClient,
) -> dict[str, Any]:
    """B10.4: extract a structured finance reading thread (including curiosity) using lite model."""
    prompt = (
        "Extract a structured finance reading thread from the bullet below.\n"
        "Return JSON with exact keys:\n"
        '- "text": concise, direct statement of the gap or curiosity (max 120 characters)\n'
        '- "concept": short finance concept label (max 6 words)\n'
        '- "type": one of "prerequisite", "detail", "open_question", "curiosity", or "none".\n'
        '  Use "curiosity" when the bullet expresses wanting to know more rather than being '
        'confused. Use "none" ONLY if the bullet is praise, filler, or not a real thread.\n'
        '- "queries": array of EXACTLY 3 keyword-style strings of 2 to 8 words each, with no '
        'first-person words, finance terms only (empty [] if type is "none"):\n'
        "  1) the core concept\n"
        '  2) the concept plus "explained" or "primer"\n'
        '  3) the mechanism ("how" or "why" turned into keywords)\n\n'
        f"Article context:\n{wrap_untrusted_text('context', note_context, max_chars=800)}\n\n"
        f"Gap bullet:\n{wrap_untrusted_text('gap_bullet', bullet, max_chars=1000)}\n"
    )
    return llm_client.complete_json(prompt, _validate_extracted_thread, use_lite=True)


def reconcile_threads_for_note(
    threads: list[dict[str, Any]],
    *,
    source_note: str,
    gaps_text: str,
    note_context: str,
    created_date: str,
    llm_client: GeminiClient | None,
) -> ExtractionOutcome:
    """Extract new threads (max 5 per note) and reconcile edits without duplicating."""
    outcome = ExtractionOutcome()
    bullets = parse_gap_bullets(gaps_text)
    if len(bullets) > MAX_NEW_THREADS_PER_NOTE:
        outcome.truncated_count = len(bullets) - MAX_NEW_THREADS_PER_NOTE
        bullets = bullets[:MAX_NEW_THREADS_PER_NOTE]

    existing_for_note = [
        t
        for t in threads
        if t.get("source_note") == source_note and t.get("status") != "dropped_by_edit"
    ]
    new_norm_set = {_normalize_bullet(b) for b in bullets}

    kept_norms: set[str] = set()
    for th in existing_for_note:
        orig_norm = _normalize_bullet(str(th.get("raw_bullet") or th.get("text") or ""))
        if orig_norm in new_norm_set:
            kept_norms.add(orig_norm)
        else:
            th["status"] = "dropped_by_edit"
            outcome.dropped_ids.append(str(th["id"]))

    bullets_to_extract = [b for b in bullets if _normalize_bullet(b) not in kept_norms]
    if not bullets_to_extract:
        return outcome

    if llm_client is None:
        logger.warning("thread_extraction_fallback: no_llm_client")
        outcome.pending_extraction = True
        return outcome

    for bullet in bullets_to_extract:
        try:
            extracted = extract_single_thread(bullet, note_context, llm_client)
        except LLMError as exc:
            logger.warning("thread_extraction_fallback: %s", str(exc)[:160])
            outcome.pending_extraction = True
            continue

        if extracted["type"] == "none":
            continue

        tid = next_thread_id(threads)
        threads.append(
            {
                "id": tid,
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
        outcome.created_ids.append(tid)

    return outcome


def _validate_resolution_response(data: Any) -> list[dict[str, str]]:
    if not isinstance(data, list):
        raise ValueError("Expected JSON array of thread resolution objects")
    validated: list[dict[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Each resolution entry must be an object")
        tid = str(item.get("thread_id") or "").strip()
        conf = str(item.get("confidence") or "").strip().lower()
        if not tid or conf not in ("high", "medium", "low"):
            raise ValueError(f"Invalid resolution entry: {item}")
        validated.append({"thread_id": tid, "confidence": conf})
    return validated


def check_thread_resolutions(
    threads: list[dict[str, Any]],
    *,
    understood_text: str,
    note_path: str,
    understood_empty: bool,
    llm_client: GeminiClient | None,
) -> ResolutionOutcome:
    """B10.5: check if Understood text resolves prior open/stale threads."""
    outcome = ResolutionOutcome()
    if understood_empty or not understood_text.strip() or llm_client is None:
        return outcome

    open_threads = [
        t
        for t in threads
        if t.get("status") in ("open", "stale") and t.get("source_note") != note_path
    ]
    if not open_threads:
        return outcome

    open_by_id = {str(t["id"]): t for t in open_threads}
    compact_open = [
        {"id": t["id"], "concept": t.get("concept", ""), "text": t.get("text", "")}
        for t in open_threads
    ]
    prompt = (
        "Compare the reader's Understood reflection against their currently open threads.\n"
        "CRITICAL RULE: Return ONLY thread_id values from the open threads list below.\n"
        "Return a JSON array of objects: "
        '[{"thread_id": "t_N", "confidence": "high|medium|low"}].\n'
        "Return [] if none are resolved.\n\n"
        "Open threads:\n"
        f"{wrap_untrusted_text('open_threads', json.dumps(compact_open, ensure_ascii=False), 3000)}"
        "\n\n"
        f"Understood text:\n{wrap_untrusted_text('understood', understood_text, 4000)}\n"
    )

    try:
        matches = llm_client.complete_json(prompt, _validate_resolution_response, use_lite=True)
    except LLMError as exc:
        logger.warning("thread_resolution_fallback: %s", str(exc)[:160])
        return outcome

    seen: set[str] = set()
    for match in matches:
        tid = match["thread_id"]
        if tid not in open_by_id:
            outcome.dropped_hallucinated_ids.append(tid)
            continue
        if tid in seen:
            continue
        seen.add(tid)
        conf = match["confidence"]
        if conf == "high":
            th = open_by_id[tid]
            th["status"] = "addressed"
            th["addressed_by"] = note_path
            th["resolution_confidence"] = "high"
            th["boosted"] = False
            outcome.addressed_ids.append(tid)
        elif conf == "medium":
            outcome.medium_ids.append(tid)

    return outcome


def mark_stale_threads(
    threads: list[dict[str, Any]],
    today: date,
    *,
    stale_days: int = DEFAULT_STALE_DAYS,
) -> list[dict[str, Any]]:
    """B13.2 step 6: mark open threads >= stale_days old as stale; return all stale threads."""
    stale: list[dict[str, Any]] = []
    for th in threads:
        status = th.get("status")
        if status == "open":
            created_str = str(th.get("created") or "")
            try:
                created_dt = date.fromisoformat(created_str[:10])
            except ValueError:
                continue
            if (today - created_dt).days >= stale_days:
                th["status"] = "stale"
                th["stale_since"] = today.isoformat()
                stale.append(th)
        elif status == "stale":
            stale.append(th)
    return stale


def handle_thread_slash_command(
    command: str,
    args: str,
    threads: list[dict[str, Any]],
    *,
    issue_number: int = 0,
) -> tuple[bool, str]:
    """B13.3 + R14: execute /resolve, /drop, /boost on threads.json."""
    target_id = args.strip().split()[0] if args.strip() else ""
    open_ids = [str(t["id"]) for t in threads if t.get("status") in ("open", "stale")]
    open_list_str = ", ".join(f"`{tid}`" for tid in open_ids) if open_ids else "(none)"

    target = next((t for t in threads if str(t.get("id")) == target_id), None)
    if target is None:
        return (
            False,
            f"Unknown thread ID `{target_id or '(missing)'}`. Valid open/stale threads: "
            f"{open_list_str}.",
        )

    if command == "resolve":
        target["status"] = "addressed"
        target["resolution_confidence"] = "manual"
        target["addressed_by"] = f"manual:{issue_number}"
        target["boosted"] = False
        return (
            True,
            f"Marked thread `{target_id}` (`{target.get('concept', '')}`) as **addressed**.",
        )

    if command == "drop":
        target["status"] = "dropped"
        target["boosted"] = False
        return True, f"Dropped thread `{target_id}` (`{target.get('concept', '')}`)."

    if command == "boost":
        target["status"] = "open"
        target["stale_since"] = None
        target["boosted"] = True
        return (
            True,
            f"Boosted thread `{target_id}` (`{target.get('concept', '')}`) — "
            "it will be prioritized in the next thread lane.",
        )

    return False, f"Unsupported thread command `/{command}`."


def select_threads_for_lane(
    threads: list[dict[str, Any]],
    *,
    max_threads: int = 3,
) -> list[dict[str, Any]]:
    """B8.7: pick up to max_threads open/stale threads (boost, unsearched, unpicked, newest)."""
    candidates = [t for t in threads if t.get("status") in ("open", "stale")]
    fresh_pool = [t for t in candidates if int(t.get("times_searched") or 0) < 2]
    pool = fresh_pool if len(fresh_pool) >= max_threads else candidates

    def _sort_key(t: dict[str, Any]) -> tuple[int, int, int, int, str]:
        boosted_rank = 0 if t.get("boosted") else 1
        times = int(t.get("times_searched") or 0)
        unsearched_rank = 0 if times == 0 else (1 if times < 2 else 2)
        unpicked_rank = 0 if len(t.get("picks_triggered") or []) == 0 else 1
        created = str(t.get("created") or "0000-00-00")
        try:
            neg_ord = -date.fromisoformat(created[:10]).toordinal()
        except ValueError:
            neg_ord = 0
        return (boosted_rank, unsearched_rank, unpicked_rank, neg_ord, str(t.get("id") or ""))

    return sorted(pool, key=_sort_key)[:max_threads]


def retry_pending_extractions(
    *,
    notes_dir: Path,
    threads_path: Path,
    llm_client: GeminiClient | None,
    today: date,
) -> list[str]:
    """B13.2 step 5: retry notes marked `threads_pending_extraction: true`."""
    if llm_client is None or not notes_dir.exists():
        return []

    threads = read_json(threads_path, default=[])
    if not isinstance(threads, list):
        threads = []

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
        if not fm.get("threads_pending_extraction"):
            continue

        body = parts[2]
        understood_match = re.search(
            r"##\s+Understood\s*\n(.*?)(?=\n##\s+Gaps\b|\Z)", body, re.DOTALL | re.IGNORECASE
        )
        gaps_match = re.search(r"##\s+Gaps\s*\n(.*)", body, re.DOTALL | re.IGNORECASE)
        understood_text = understood_match.group(1).strip() if understood_match else body.strip()
        gaps_text = gaps_match.group(1).strip() if gaps_match else ""

        rel_path = f"notes/{note_path.name}"
        context = f"{fm.get('title', '')} ({fm.get('item_id', '')})"
        ext = reconcile_threads_for_note(
            threads,
            source_note=rel_path,
            gaps_text=gaps_text,
            note_context=context,
            created_date=str(fm.get("date_read") or today.isoformat()),
            llm_client=llm_client,
        )
        res = check_thread_resolutions(
            threads,
            understood_text=understood_text,
            note_path=rel_path,
            understood_empty=bool(fm.get("understood_empty", False)),
            llm_client=llm_client,
        )
        if not ext.pending_extraction:
            fm["threads_created"] = list(
                dict.fromkeys(list(fm.get("threads_created") or []) + ext.created_ids)
            )
            fm["threads_addressed"] = list(
                dict.fromkeys(list(fm.get("threads_addressed") or []) + res.addressed_ids)
            )
            fm["threads_pending_extraction"] = False
            fm_yaml = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip()
            updated = f"---\n{fm_yaml}\n---{body}"
            tmp_path = note_path.with_suffix(".md.tmp")
            tmp_path.write_text(updated, encoding="utf-8")
            tmp_path.replace(note_path)
            retried_notes.append(rel_path)

    if retried_notes:
        write_json_atomic(threads_path, threads)
    return retried_notes
