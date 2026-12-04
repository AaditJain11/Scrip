"""Manual dry-run CLI to validate config and print live candidates."""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime

from scrip.candidates import gather_candidates
from scrip.config import ConfigError, load_profile
from scrip.sources.arxiv import ArxivClient
from scrip.sources.s2 import SemanticScholarClient
from scrip.store import read_json


def main() -> int:
    try:
        profile = load_profile("profile.yaml")
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 1

    seen = read_json("seen.json", default=[])
    queue = read_json("queue.json", default=[])

    arxiv_client = ArxivClient()
    s2_client = SemanticScholarClient(api_key=os.environ.get("S2_API_KEY"))

    result = gather_candidates(
        profile=profile,
        seen_records=seen,
        queue_records=queue,
        arxiv_client=arxiv_client,
        s2_client=s2_client,
        notes_dir="notes",
        now=datetime.now(UTC),
    )

    payload = {
        "owner": profile.owner_github_username,
        "models": {"ranker": profile.llm.model, "lite": profile.llm.lite_model},
        "total_candidates": len(result.candidates),
        "lane_counts": result.lane_counts,
        "s2_calls_used": result.s2_calls_used,
        "s2_calls_skipped": result.s2_calls_skipped,
        "failures": result.failures,
        "candidates": [
            {
                "paper_id": c.paper_id,
                "lane": c.lane,
                "title": c.title,
                "published": c.published,
                "citation_count": c.citation_count,
                "url": c.url,
                "categories": c.categories[:4],
                "triggered_by": c.triggered_by,
            }
            for c in result.candidates[:25]
        ],
    }

    print("=== SCOUT DRY-RUN CANDIDATES START ===")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print("=== SCOUT DRY-RUN CANDIDATES END ===")

    if not result.candidates:
        print("WARNING: 0 candidates returned.", file=sys.stderr)
        if result.failures:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
