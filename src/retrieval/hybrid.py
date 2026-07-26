"""Reciprocal Rank Fusion (RRF) for combining ranked retrieval lists.

RRF fuses multiple ranked lists using only *ranks*, not raw scores:

    score(d) = Σ_i  weight_i * 1 / (rrf_k + rank_i(d))

Because it ignores the raw score magnitudes, it is robust to the incompatible
scales of BM25 (unbounded, corpus-dependent) and cosine similarity (0..1) — no
per-retriever score normalization or tuning is needed. ``rrf_k`` (default 60,
the value from the original RRF paper and the default in Elasticsearch/Qdrant)
damps the influence of very low ranks.
"""

from __future__ import annotations


def rrf_fuse(
    ranked_lists: list[list[tuple[str, int]]],
    rrf_k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked lists into one, sorted by descending fused score.

    Each entry in ``ranked_lists`` is a list of ``(doc_id, rank)`` pairs with
    1-based ranks. ``weights`` (one per list) defaults to all-ones.
    Returns ``[(doc_id, fused_score), ...]`` best-first.
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights must match the number of ranked lists")

    fused: dict[str, float] = {}
    for weight, ranked in zip(weights, ranked_lists):
        for doc_id, rank in ranked:
            fused[doc_id] = fused.get(doc_id, 0.0) + weight * (1.0 / (rrf_k + rank))

    return sorted(fused.items(), key=lambda pair: pair[1], reverse=True)
