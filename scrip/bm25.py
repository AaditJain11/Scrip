"""In-repo BM25 search over title and description/excerpt (PRD B8.5)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOP_WORDS = frozenset(
    (
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "why",
        "with",
    )
)

K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, dropping single-char tokens and B8.5 stop words."""
    return [
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) > 1 and tok not in STOP_WORDS
    ]


@dataclass(frozen=True)
class BM25Hit:
    doc: Any
    item_id: str
    published: str
    score: float


def search_bm25(
    query: str,
    docs: list[Any],
    *,
    title_fn: Any = None,
    body_fn: Any = None,
    id_fn: Any = None,
    published_fn: Any = None,
) -> list[BM25Hit]:
    """Run B8.5 BM25 over docs and return normalized positive hits ordered deterministically."""
    q_tokens = list(dict.fromkeys(tokenize(query)))
    if not q_tokens or not docs:
        return []

    def _get(obj: Any, attr: str, fn: Any) -> str:
        if fn is not None:
            return str(fn(obj) or "")
        if isinstance(obj, dict):
            return str(obj.get(attr) or "")
        return str(getattr(obj, attr, "") or "")

    doc_tokens: list[list[str]] = []
    doc_freqs: Counter[str] = Counter()
    doc_tfs: list[Counter[str]] = []

    for doc in docs:
        title = _get(doc, "title", title_fn)
        body = _get(doc, "description", body_fn) or _get(doc, "excerpt", body_fn)
        combined = f"{title} {title} {body}"
        toks = tokenize(combined)
        doc_tokens.append(toks)
        tf = Counter(toks)
        doc_tfs.append(tf)
        for term in tf:
            doc_freqs[term] += 1

    n_docs = len(docs)
    avgdl = sum(len(t) for t in doc_tokens) / n_docs if n_docs else 0.0
    if avgdl == 0.0:
        return []

    raw_scored: list[tuple[float, str, str, Any]] = []
    for idx, doc in enumerate(docs):
        tf = doc_tfs[idx]
        dl = len(doc_tokens[idx])
        score = 0.0
        for q in q_tokens:
            freq = tf.get(q, 0)
            if freq == 0:
                continue
            df = doc_freqs.get(q, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = freq + K1 * (1.0 - B + B * (dl / avgdl))
            score += idf * (freq * (K1 + 1.0)) / denom
        if score > 0.0:
            item_id = _get(doc, "item_id", id_fn)
            pub = _get(doc, "published", published_fn)
            raw_scored.append((score, pub, item_id, doc))

    if not raw_scored:
        return []

    max_score = max(s for s, _, _, _ in raw_scored)
    hits = [
        BM25Hit(doc=doc, item_id=item_id, published=pub, score=s / max_score)
        for s, pub, item_id, doc in raw_scored
    ]
    # Order by score descending, then newer published, then item_id ascending (B8.5)
    hits.sort(key=lambda h: (-h.score, _neg_date_key(h.published), h.item_id))
    return hits


def _neg_date_key(pub: str) -> tuple[int, int]:
    """Sort newer YYYY-MM-DD dates first; undated items last."""
    if len(pub) >= 10 and pub[:4].isdigit() and pub[5:7].isdigit() and pub[8:10].isdigit():
        val = int(pub[:4]) * 10000 + int(pub[5:7]) * 100 + int(pub[8:10])
        return (0, -val)
    return (1, 0)
