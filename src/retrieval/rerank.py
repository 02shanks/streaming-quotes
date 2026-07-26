"""Optional cross-encoder reranking stage (``rag.mode = hybrid_rerank``).

A bi-encoder retriever (dense or BM25) scores query and document independently;
a cross-encoder instead reads the (query, document) pair jointly and scores
their relevance directly, which is markedly more precise — at a cost, so it is
only run over the already-fused top-N candidates, never the whole corpus.

``sentence-transformers`` (and its torch dependency) is imported lazily and is
an optional extra (``uv sync --extra rerank``); the default Ollama-only path
never imports torch. The model is cached at module level so repeated queries in
one process don't reload weights.
"""

from __future__ import annotations

from typing import Any

_RERANKER_CACHE: dict[str, Any] = {}


class RerankUnavailableError(RuntimeError):
    """Raised when ``sentence-transformers`` isn't installed."""


class CrossEncoderReranker:
    """Reranks (query, document) candidate pairs with a cross-encoder."""

    def __init__(self, model: str = "BAAI/bge-reranker-base", device: str = "cpu"):
        self.model_name = model
        self.device = device

    def _load(self):
        cache_key = f"{self.model_name}::{self.device}"
        if cache_key in _RERANKER_CACHE:
            return _RERANKER_CACHE[cache_key]
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - exercised only w/o extra
            raise RerankUnavailableError(
                "Reranking requires sentence-transformers. "
                "Install it with: uv sync --extra rerank"
            ) from exc
        model = CrossEncoder(self.model_name, device=self.device)
        _RERANKER_CACHE[cache_key] = model
        return model

    def rerank(
        self, query: str, candidates: list[tuple[str, str]], top_n: int
    ) -> list[tuple[str, float]]:
        """Return ``candidates`` reordered best-first as ``(id, score)``.

        ``candidates`` is ``[(doc_id, document_text), ...]``. Only the first
        ``top_n`` are scored; anything beyond that is left off (the fused order
        already deprioritized them).
        """
        if not candidates:
            return []
        subset = candidates[: max(top_n, 0)]
        if not subset:
            return []
        model = self._load()
        pairs = [[query, text] for _, text in subset]
        scores = model.predict(pairs)
        ranked = sorted(
            ((doc_id, float(score)) for (doc_id, _), score in zip(subset, scores)),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return ranked
