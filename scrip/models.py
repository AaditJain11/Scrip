"""Data models for Scrip."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Candidate:
    """Legacy arXiv paper candidate model carried over from Scout."""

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


@dataclass
class Item:
    """Normalized finance reading item (PRD B11.3). Never stores full article text."""

    item_id: str
    url: str
    title: str
    source_id: str
    published: str | None
    excerpt: str
    kind: str
    region: str
    tier: str
    access: str
    topics: list[str] = field(default_factory=list)
    reading_minutes: int | None = None
    lane: str = ""
    triggered_by: str | None = None
    thin_excerpt: bool = False
    source_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
