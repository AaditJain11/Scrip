"""Data models for Scout."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Candidate:
    paper_id: str
    source: str
    title: str
    authors: list[str]
    abstract: str
    published: str
    venue: str
    citation_count: int
    url: str
    categories: list[str] = field(default_factory=list)
    lane: str = ""
    triggered_by: str | None = None
    tldr: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
