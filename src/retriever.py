"""Retriever supporting dense, hybrid (dense+BM25+RRF), and hybrid_rerank modes.

The mode is chosen from ``config.rag.mode`` — no code change needed to switch:

- ``dense``          : vector nearest-neighbour over summary embeddings (v1 behaviour).
- ``hybrid``         : dense + BM25, fused with Reciprocal Rank Fusion.
- ``hybrid_rerank``  : hybrid, then a cross-encoder reranks the fused top-N.

The BM25 index and the id->payload map are built once at construction from the
ChromaDB collection's stored documents/metadata, so there is a single source of
truth (the vector store) and no separate sparse artifact to keep in sync.
"""

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

from src.config import AppConfig, load_config
from src.data_utils import extract_record_content
from src.models import SearchResult
from src.providers.base import EmbeddingProvider
from src.providers.factory import get_embedding_provider
from src.retrieval.bm25 import BM25Index
from src.retrieval.hybrid import rrf_fuse


class FeedbackRetriever:
    """Retrieves relevant feedback using the configured retrieval mode."""

    def __init__(
        self,
        index_path: Path = Path(".chroma_db"),
        top_k: int | None = None,
        embeddings_client: EmbeddingProvider | None = None,
        config: AppConfig | None = None,
    ):
        self.index_path = Path(index_path)
        self.config = config or load_config()
        self.embeddings_client = embeddings_client or get_embedding_provider(self.config)
        self.top_k = top_k if top_k is not None else self.config.rag.top_k
        self.mode = self.config.rag.mode
        self.client = chromadb.PersistentClient(
            path=str(self.index_path), settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name="feedback_summaries",
            metadata={"backend": self.config.backend},
        )
        # Per-stage timings + counts from the most recent search (for logging/eval).
        self.last_trace: dict[str, Any] = {}

        self._payload: dict[str, dict[str, Any]] = {}
        self._bm25: BM25Index | None = None
        self._reranker = None
        self._load_corpus()

    # -- corpus / sparse index -------------------------------------------------

    def _load_corpus(self) -> None:
        """Load every stored doc once; build the id->payload map and BM25 index."""
        data = self.collection.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []

        bm25_texts: list[str] = []
        for doc_id, document, metadata in zip(ids, documents, metadatas):
            summary_json = json.loads(metadata["summary_json"])
            record_json = json.loads(metadata["record_json"])
            record_content = extract_record_content(record_json) or ""
            # BM25 indexes summary + verbatim record so exact terms in the raw
            # feedback (absent from the paraphrased summary) still match.
            bm25_text = f"{document} {record_content}".strip()
            self._payload[doc_id] = {
                "document": document,
                "summary_json": summary_json,
                "record_json": record_json,
                "bm25_text": bm25_text,
            }
            bm25_texts.append(bm25_text)

        self._bm25 = BM25Index(list(ids), bm25_texts)

    def _get_reranker(self):
        if self._reranker is None:
            from src.retrieval.rerank import CrossEncoderReranker

            self._reranker = CrossEncoderReranker(
                model=self.config.rag.rerank.model,
                device=self.config.rag.rerank.device,
            )
        return self._reranker

    # -- search ----------------------------------------------------------------

    def _build_result(self, doc_id: str, score: float, rank: int) -> SearchResult | None:
        payload = self._payload.get(doc_id)
        if payload is None:
            return None
        return SearchResult(
            content=payload["document"],
            feedback_summary=payload["summary_json"],
            feedback_record=payload["record_json"],
            score=score,
            rank=rank,
        )

    async def _dense_ranked(
        self, query: str, n: int
    ) -> tuple[list[tuple[str, int]], dict[str, float]]:
        """Return dense (id, rank) pairs and an id->score(=1-distance) map."""
        query_embedding = await self.embeddings_client.embed_query(query)
        try:
            results = self.collection.query(query_embeddings=[query_embedding], n_results=n)
        except Exception as exc:
            # Changing the embedding model without re-indexing produces a raw
            # dimension-mismatch error from ChromaDB; make the fix obvious.
            if "dimension" in str(exc).lower():
                raise RuntimeError(
                    f"Index at {self.index_path} was built with a different embedding "
                    f"model (dimension mismatch: {exc}). Re-index with the current "
                    f"model:\n    uv run python main.py index --index-path {self.index_path}"
                ) from exc
            raise
        if not results["ids"] or not results["ids"][0]:
            return [], {}
        ids = results["ids"][0]
        distances = results["distances"][0]
        ranked = [(doc_id, rank) for rank, doc_id in enumerate(ids, start=1)]
        scores = {doc_id: 1.0 - dist for doc_id, dist in zip(ids, distances)}
        return ranked, scores

    async def search(self, query: str) -> list[SearchResult]:
        """Search for relevant feedback using the configured mode."""
        trace: dict[str, Any] = {"mode": self.mode, "query": query}
        top_k = self.top_k
        candidate_k = max(self.config.rag.candidate_k, top_k)

        if not self._payload:
            self.last_trace = {**trace, "num_results": 0}
            return []

        # --- dense stage
        t0 = time.perf_counter()
        n_dense = top_k if self.mode == "dense" else candidate_k
        dense_ranked, dense_scores = await self._dense_ranked(query, n_dense)
        trace["dense_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        trace["dense_candidates"] = len(dense_ranked)

        if self.mode == "dense":
            final = [(doc_id, dense_scores.get(doc_id, 0.0)) for doc_id, _ in dense_ranked][:top_k]
        else:
            # --- sparse stage
            t1 = time.perf_counter()
            bm25_hits = self._bm25.search(query, candidate_k) if self._bm25 else []
            bm25_ranked = [(doc_id, rank) for doc_id, _score, rank in bm25_hits]
            trace["bm25_ms"] = round((time.perf_counter() - t1) * 1000, 1)
            trace["bm25_candidates"] = len(bm25_ranked)

            # --- fusion stage
            t2 = time.perf_counter()
            fused = rrf_fuse(
                [dense_ranked, bm25_ranked],
                rrf_k=self.config.rag.rrf_k,
                weights=[self.config.rag.dense_weight, self.config.rag.sparse_weight],
            )
            trace["fuse_ms"] = round((time.perf_counter() - t2) * 1000, 1)
            trace["fused_candidates"] = len(fused)

            if self.config.rag.rerank.enabled and fused:
                # --- rerank stage (cross-encoder, offloaded off the event loop)
                t3 = time.perf_counter()
                top_n = self.config.rag.rerank.top_n
                candidates = [
                    (doc_id, self._payload[doc_id]["bm25_text"])
                    for doc_id, _ in fused[:top_n]
                    if doc_id in self._payload
                ]
                reranker = self._get_reranker()
                reranked = await asyncio.to_thread(
                    reranker.rerank, query, candidates, top_n
                )
                trace["rerank_ms"] = round((time.perf_counter() - t3) * 1000, 1)
                trace["reranked_candidates"] = len(reranked)
                final = reranked[:top_k]
            else:
                final = fused[:top_k]

        search_results: list[SearchResult] = []
        for rank, (doc_id, score) in enumerate(final, start=1):
            result = self._build_result(doc_id, float(score), rank)
            if result is not None:
                search_results.append(result)

        trace["num_results"] = len(search_results)
        trace["result_ids"] = [r.record_id for r in search_results]
        self.last_trace = trace
        return search_results
