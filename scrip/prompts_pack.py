"""Paste-ready LLM chat prompt pack builder (FR-ISS-4)."""

from __future__ import annotations

from typing import Any

from scrip.ranker import Pick


def build_chat_prompt_pack(
    pick: Pick,
    open_gaps: list[dict[str, Any]],
    notes_summary: str = "",
) -> str:
    """Render a collapsed <details> block with 3 stance variants for external LLM chat."""
    cand = pick.candidate
    abstract = cand.abstract[:1500] if cand.abstract else "(No abstract available)"

    relevant_gaps = [
        g
        for g in open_gaps
        if g.get("status") == "open"
        and (not pick.gap_ids or g.get("id") in pick.gap_ids)
    ][:3]
    if relevant_gaps:
        gap_lines = "\n".join(
            f"- [{g.get('id')}] ({g.get('concept', 'gap')}): {g.get('text', '')}"
            for g in relevant_gaps
        )
        primary_gap = (
            relevant_gaps[0].get("concept")
            or relevant_gaps[0].get("text")
            or "the core mechanism"
        )
    else:
        gap_lines = "- (No active open gaps logged yet)"
        primary_gap = "the core mechanism and why it works"

    recent_summary = notes_summary or "(First few papers — no prior notes summary yet)"
    context_block = (
        f"Paper: {cand.title}\n"
        f"ID / Link: {cand.paper_id} ({cand.url})\n"
        f"Why Scout picked it: {pick.why_picked}\n\n"
        f"Abstract:\n{abstract}\n\n"
        f"My relevant open gaps:\n{gap_lines}\n\n"
        f"What I have read recently:\n{recent_summary}"
    )

    explain_prompt = (
        f"{context_block}\n\n"
        "Instructions:\n"
        f"Do not restate the abstract. Assume I understand the ML/quant fundamentals "
        f"but not {primary_gap}. Explain {primary_gap} clearly using intuition first, "
        "then formalize the key math. Then quiz me with 3 questions."
    )

    challenge_prompt = (
        f"{context_block}\n\n"
        "Instructions:\n"
        "Do not summarize the paper. Act as a sharp seminar peer: ask me 4 probing questions "
        "that test whether I actually grasp the paper's assumptions, failure modes, and "
        "trade-offs. Wait for my answers one by one and push back on hand-wavy explanations."
    )

    connect_prompt = (
        f"{context_block}\n\n"
        "Instructions:\n"
        "Connect this paper directly to what I have read recently and my open gaps. "
        "Where does it extend, contradict, or depend on earlier ideas? "
        "Highlight 2 concepts I should pay close attention to while reading."
    )

    return (
        "<details>\n"
        "<summary>Paste-ready chat prompts (Explain my gap / Challenge / Connect)</summary>\n\n"
        "#### Option 1: Explain my gap (default)\n"
        "```text\n"
        f"{explain_prompt}\n"
        "```\n\n"
        "#### Option 2: Challenge my understanding\n"
        "```text\n"
        f"{challenge_prompt}\n"
        "```\n\n"
        "#### Option 3: Connect to my past notes\n"
        "```text\n"
        f"{connect_prompt}\n"
        "```\n"
        "</details>"
    )
