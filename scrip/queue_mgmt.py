"""Reading queue management: later, /promote, /unqueue, and cap 50 (B6.3, B13.3, D11)."""

from __future__ import annotations

from typing import Any


def format_queue_full_reply(queue: list[dict[str, Any]], queue_cap: int) -> str:
    """D11: refuse new queue entry when full and list the 5 oldest entries."""
    oldest = sorted(
        queue, key=lambda q: (str(q.get("queued_on") or ""), str(q.get("item_id") or ""))
    )
    lines = [
        f"Queue is full ({len(queue)}/{queue_cap}). "
        "Remove an item with `/unqueue <item_id>` first.",
        "Oldest 5 queued items:",
    ]
    for q in oldest[:5]:
        iid = str(q.get("item_id") or "")
        title = str(q.get("title") or "")[:80]
        qdate = str(q.get("queued_on") or "unknown")
        lines.append(f"- `{iid}` ({qdate}): {title}")
    return "\n".join(lines)


def enqueue_item(
    queue: list[dict[str, Any]],
    entry: dict[str, Any],
    *,
    queue_cap: int,
) -> tuple[bool, str]:
    """Append a B6.3 queue entry if not duplicate and under queue_cap."""
    item_id = str(entry["item_id"])
    if any(str(q.get("item_id")) == item_id for q in queue):
        return False, f"Already in queue (`{item_id}`)."
    if len(queue) >= queue_cap:
        return False, format_queue_full_reply(queue, queue_cap)

    clean_entry = {
        "item_id": item_id,
        "title": str(entry.get("title") or ""),
        "url": str(entry.get("url") or ""),
        "source_id": str(entry.get("source_id") or ""),
        "kind": str(entry.get("kind") or "analysis"),
        "region": str(entry.get("region") or "india"),
        "tier": str(entry.get("tier") or "trusted"),
        "access": str(entry.get("access") or "unknown"),
        "topics": list(entry.get("topics") or []),
        "excerpt": str(entry.get("excerpt") or ""),
        "queued_on": str(entry.get("queued_on") or ""),
        "promote": entry.get("promote"),
    }
    queue.append(clean_entry)
    return (
        True,
        f"Queued `{item_id}` for later. Use `/promote {item_id}` or `/promote {item_id} deep` "
        "to schedule it.",
    )


def handle_promote_command(
    args: str,
    queue: list[dict[str, Any]],
) -> tuple[bool, str]:
    """B13.3: /promote <item_id> [deep]."""
    tokens = args.strip().split()
    if len(tokens) not in (1, 2):
        return False, "Usage: `/promote <item_id>` or `/promote <item_id> deep`."
    item_id = tokens[0]
    role = "skim"
    if len(tokens) == 2:
        if tokens[1].lower() != "deep":
            return False, "Usage: `/promote <item_id>` or `/promote <item_id> deep`."
        role = "deep"

    target = next((q for q in queue if str(q.get("item_id")) == item_id), None)
    if target is None:
        valid = ", ".join(f"`{q.get('item_id')}`" for q in queue) if queue else "(queue is empty)"
        return False, f"Unknown queued item `{item_id}`. Valid queued items: {valid}."

    target["promote"] = role
    return True, f"Promoted `{item_id}` as {role} for the next daily run."


def handle_unqueue_command(
    args: str,
    queue: list[dict[str, Any]],
) -> tuple[bool, str]:
    """B13.3 + D11: /unqueue <item_id>."""
    tokens = args.strip().split()
    if len(tokens) != 1:
        return False, "Usage: `/unqueue <item_id>`."
    item_id = tokens[0]
    idx = next((i for i, q in enumerate(queue) if str(q.get("item_id")) == item_id), None)
    if idx is None:
        valid = ", ".join(f"`{q.get('item_id')}`" for q in queue) if queue else "(queue is empty)"
        return False, f"Unknown queued item `{item_id}`. Valid queued items: {valid}."

    queue.pop(idx)
    return True, f"Removed `{item_id}` from queue."
