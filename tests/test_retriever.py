"""Tests for src.retriever — dense, hybrid (BM25+RRF), and rerank modes.

chromadb is mocked: ``collection.get`` returns the corpus (used to build the
BM25 index + payload map at construction) and ``collection.query`` returns the
dense nearest-neighbour result. The embedding provider is injected.
"""

import json
import pytest
from unittest.mock import MagicMock, patch

from src.config import AppConfig
from tests.conftest import SAMPLE_EMBEDDING, SAMPLE_RECORD_DATA, SAMPLE_SUMMARY_DATA


def _corpus_get(docs):
    """Build a chromadb ``.get`` return from [(id, document, summary, record), ...]."""
    return {
        "ids": [d[0] for d in docs],
        "documents": [d[1] for d in docs],
        "metadatas": [
            {"summary_json": json.dumps(d[2]), "record_json": json.dumps(d[3])}
            for d in docs
        ],
    }


def _make_retriever(
    embeddings_client, *, mode="dense", corpus=None, query_return=None, rerank=False
):
    with patch("src.retriever.chromadb.PersistentClient") as mock_chroma:
        mock_collection = MagicMock()
        mock_collection.get.return_value = _corpus_get(corpus or [])
        if query_return is not None:
            mock_collection.query.return_value = query_return
        mock_chroma.return_value.get_or_create_collection.return_value = mock_collection

        config = AppConfig(backend="ollama")
        config.rag.mode = mode
        config.rag.rerank.enabled = rerank

        from src.retriever import FeedbackRetriever

        retriever = FeedbackRetriever(
            index_path="/tmp/test_chroma",
            embeddings_client=embeddings_client,
            config=config,
        )
        return retriever, mock_collection


class TestDenseMode:
    async def test_returns_results_with_correct_fields(self, mock_embedding_provider):
        corpus = [("id1", "App crashes", SAMPLE_SUMMARY_DATA, SAMPLE_RECORD_DATA)]
        query_return = {
            "ids": [["id1"]],
            "documents": [["App crashes"]],
            "metadatas": [[{}]],
            "distances": [[0.15]],
        }
        retriever, _ = _make_retriever(
            mock_embedding_provider, mode="dense", corpus=corpus, query_return=query_return
        )
        results = await retriever.search("crash")
        assert len(results) == 1
        assert results[0].content == "App crashes"
        assert results[0].feedback_summary == SAMPLE_SUMMARY_DATA
        assert results[0].record_id == "record-001"

    async def test_score_is_one_minus_distance(self, mock_embedding_provider):
        corpus = [("id1", "text", {"id": "s"}, {"id": "r"})]
        query_return = {
            "ids": [["id1"]],
            "documents": [["text"]],
            "metadatas": [[{}]],
            "distances": [[0.3]],
        }
        retriever, _ = _make_retriever(
            mock_embedding_provider, mode="dense", corpus=corpus, query_return=query_return
        )
        results = await retriever.search("test")
        assert abs(results[0].score - 0.7) < 1e-6

    async def test_query_uses_top_k_in_dense_mode(self, mock_embedding_provider):
        corpus = [("id1", "text", {}, {})]
        query_return = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
        retriever, mock_collection = _make_retriever(
            mock_embedding_provider, mode="dense", corpus=corpus, query_return=query_return
        )
        await retriever.search("test")
        mock_collection.query.assert_called_once_with(
            query_embeddings=[SAMPLE_EMBEDDING], n_results=retriever.top_k
        )

    async def test_empty_index_returns_empty(self, mock_embedding_provider):
        retriever, _ = _make_retriever(mock_embedding_provider, mode="dense", corpus=[])
        assert await retriever.search("nothing") == []


class TestHybridMode:
    def _corpus(self):
        return [
            ("id1", "app crashes on upload", {"id": "s1"}, {"id": "r1"}),
            ("id2", "love the templates", {"id": "s2"}, {"id": "r2"}),
            ("id3", "pricing is too high", {"id": "s3"}, {"id": "r3"}),
        ]

    async def test_fuses_dense_and_bm25(self, mock_embedding_provider):
        # Dense ranks id2 first; BM25 will rank id3 first for a "pricing" query.
        query_return = {
            "ids": [["id2", "id1"]],
            "documents": [["love the templates", "app crashes on upload"]],
            "metadatas": [[{}, {}]],
            "distances": [[0.1, 0.4]],
        }
        retriever, mock_collection = _make_retriever(
            mock_embedding_provider,
            mode="hybrid",
            corpus=self._corpus(),
            query_return=query_return,
        )
        results = await retriever.search("pricing too high")
        ids = [r.record_id or r.feedback_record.get("id") for r in results]
        # id3 (BM25 lexical hit on "pricing"/"high") must surface via fusion even
        # though dense never returned it.
        assert "r3" in [r.feedback_record.get("id") for r in results]
        # candidate_k (>top_k) is requested from the dense side in hybrid mode.
        assert mock_collection.query.call_args.kwargs["n_results"] >= retriever.top_k
        assert retriever.last_trace["mode"] == "hybrid"
        assert "bm25_ms" in retriever.last_trace and "fuse_ms" in retriever.last_trace

    async def test_trace_records_stage_counts(self, mock_embedding_provider):
        query_return = {
            "ids": [["id1"]],
            "documents": [["app crashes on upload"]],
            "metadatas": [[{}]],
            "distances": [[0.2]],
        }
        retriever, _ = _make_retriever(
            mock_embedding_provider,
            mode="hybrid",
            corpus=self._corpus(),
            query_return=query_return,
        )
        await retriever.search("crash")
        trace = retriever.last_trace
        assert trace["dense_candidates"] >= 1
        assert trace["bm25_candidates"] >= 1
        assert trace["num_results"] >= 1


class _StubReranker:
    """Returns a fixed reordering so the rerank path is deterministic in tests."""

    def __init__(self, order):
        self.order = order
        self.called_with = None

    def rerank(self, query, candidates, top_n):
        self.called_with = (query, candidates, top_n)
        by_id = {cid: text for cid, text in candidates}
        return [(cid, 1.0 - i * 0.1) for i, cid in enumerate(self.order) if cid in by_id]


class TestRerankMode:
    async def test_rerank_reorders_fused_candidates(self, mock_embedding_provider):
        corpus = [
            ("id1", "app crashes on upload", {"id": "s1"}, {"id": "r1"}),
            ("id2", "pricing is too high", {"id": "s2"}, {"id": "r2"}),
        ]
        query_return = {
            "ids": [["id1", "id2"]],
            "documents": [["app crashes on upload", "pricing is too high"]],
            "metadatas": [[{}, {}]],
            "distances": [[0.1, 0.2]],
        }
        retriever, _ = _make_retriever(
            mock_embedding_provider,
            mode="hybrid",
            corpus=corpus,
            query_return=query_return,
            rerank=True,
        )
        # Force the reranker to prefer id2 over id1.
        retriever._reranker = _StubReranker(order=["id2", "id1"])
        results = await retriever.search("cost")
        assert results[0].feedback_record.get("id") == "r2"
        assert "rerank_ms" in retriever.last_trace


class TestStaleIndexGuard:
    """Changing the embedding model without re-indexing must fail readably."""

    async def test_dimension_mismatch_explains_the_fix(self, mock_embedding_provider):
        corpus = [("id1", "text", {"id": "s"}, {"id": "r"})]
        retriever, mock_collection = _make_retriever(
            mock_embedding_provider, mode="dense", corpus=corpus
        )
        mock_collection.query.side_effect = RuntimeError(
            "Collection expecting embedding with dimension of 1024, got 768"
        )
        with pytest.raises(RuntimeError, match="main.py index"):
            await retriever.search("anything")

    async def test_other_errors_propagate_unchanged(self, mock_embedding_provider):
        corpus = [("id1", "text", {"id": "s"}, {"id": "r"})]
        retriever, mock_collection = _make_retriever(
            mock_embedding_provider, mode="dense", corpus=corpus
        )
        mock_collection.query.side_effect = ValueError("something else entirely")
        with pytest.raises(ValueError, match="something else entirely"):
            await retriever.search("anything")


class TestConstruction:
    async def test_default_embedding_client_built_from_config(self, tmp_path):
        with patch("src.retriever.chromadb.PersistentClient") as mock_chroma, patch(
            "src.retriever.get_embedding_provider"
        ) as mock_factory:
            mock_collection = MagicMock()
            mock_collection.get.return_value = _corpus_get([])
            mock_chroma.return_value.get_or_create_collection.return_value = mock_collection
            mock_factory.return_value = MagicMock()

            from src.retriever import FeedbackRetriever

            FeedbackRetriever(index_path=tmp_path / ".chroma")
            mock_factory.assert_called_once()
