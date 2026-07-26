"""Sparse lexical retrieval with BM25 (Okapi).

BM25 is the lexical half of hybrid search: it excels at exact-term and rare-term
matches (product names, error codes, specific words a user typed) that dense
embeddings can under-weight. It is built in-memory from the same corpus that
backs the vector index, so there is a single source of truth and no staleness
risk — for this ~100-doc corpus the build is instantaneous.

We index the summary text concatenated with the verbatim record content, so a
query term that appears only in the raw feedback (not the paraphrased summary)
still produces a lexical hit.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase word-tokenizer used for both documents and queries."""
    return _TOKEN_RE.findall((text or "").lower())


class BM25Index:
    """In-memory BM25 index over a list of (id, text) documents.

    ``search`` returns ``(id, score, rank)`` triples, rank being 1-based by
    descending score — the rank is what Reciprocal Rank Fusion consumes.
    """

    def __init__(self, ids: list[str], texts: list[str]):
        if len(ids) != len(texts):
            raise ValueError("ids and texts must be the same length")
        self.ids = list(ids)
        self._tokenized = [tokenize(t) for t in texts]
        # BM25Okapi requires a non-empty corpus; guard the empty case.
        self._bm25 = BM25Okapi(self._tokenized) if self._tokenized else None

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, query: str, k: int) -> list[tuple[str, float, int]]:
        """Return the top-``k`` documents for ``query`` as (id, score, rank)."""
        if self._bm25 is None or k <= 0:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ordered = sorted(
            zip(self.ids, scores), key=lambda pair: pair[1], reverse=True
        )[:k]
        return [
            (doc_id, float(score), rank)
            for rank, (doc_id, score) in enumerate(ordered, start=1)
        ]
