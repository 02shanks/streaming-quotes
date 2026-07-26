"""Tests for the retrieval building blocks: BM25 and RRF fusion (pure logic)."""

from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.hybrid import rrf_fuse


class TestTokenize:
    def test_lowercases_and_splits_on_nonword(self):
        assert tokenize("Hello, WORLD! it's 403-forbidden") == [
            "hello", "world", "it", "s", "403", "forbidden"
        ]

    def test_empty_and_none_safe(self):
        assert tokenize("") == []
        assert tokenize(None) == []


class TestBM25Index:
    def _index(self):
        return BM25Index(
            ids=["a", "b", "c"],
            texts=[
                "the app keeps crashing on upload",
                "i love the templates and design",
                "pricing is too expensive for pro",
            ],
        )

    def test_len(self):
        assert len(self._index()) == 3

    def test_search_ranks_lexical_match_first(self):
        hits = self._index().search("crashing upload", k=3)
        assert hits[0][0] == "a"
        # ranks are 1-based and contiguous
        assert [rank for _, _, rank in hits] == [1, 2, 3]

    def test_search_returns_k(self):
        assert len(self._index().search("pricing", k=1)) == 1

    def test_empty_corpus(self):
        assert BM25Index([], []).search("anything", k=5) == []

    def test_zero_k(self):
        assert self._index().search("app", k=0) == []


class TestRRF:
    def test_fuses_and_sorts_desc(self):
        dense = [("x", 1), ("y", 2)]
        sparse = [("y", 1), ("z", 2)]
        fused = rrf_fuse([dense, sparse], rrf_k=60)
        ids = [doc_id for doc_id, _ in fused]
        # y appears in both lists at good ranks -> should win.
        assert ids[0] == "y"
        assert set(ids) == {"x", "y", "z"}

    def test_weights_bias_a_retriever(self):
        dense = [("x", 1)]
        sparse = [("z", 1)]
        # Heavily weight sparse -> z outranks x.
        fused = rrf_fuse([dense, sparse], rrf_k=60, weights=[0.1, 10.0])
        assert fused[0][0] == "z"

    def test_scores_use_rrf_formula(self):
        fused = dict(rrf_fuse([[("x", 1)]], rrf_k=60))
        assert abs(fused["x"] - 1.0 / 61.0) < 1e-9

    def test_empty_lists(self):
        assert rrf_fuse([[], []]) == []
