"""Tests for the cross-encoder reranker.

The heavy ``sentence-transformers`` dependency is faked via ``sys.modules``
injection so the reranking *logic* (subset selection, sort order) is testable
whether or not the optional extra is installed. A separate test checks the
clear error when the dependency is genuinely absent.
"""

import sys
from types import ModuleType
from unittest.mock import patch

import pytest

from src.retrieval.rerank import (
    CrossEncoderReranker,
    RerankUnavailableError,
    _RERANKER_CACHE,
)


class _FakeCrossEncoder:
    def __init__(self, model, device="cpu"):
        self.model = model

    def predict(self, pairs):
        # Score = length of the document text (deterministic, order-controlling).
        return [float(len(text)) for _q, text in pairs]


def _install_fake_st(monkeypatch):
    mod = ModuleType("sentence_transformers")
    mod.CrossEncoder = _FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
    _RERANKER_CACHE.clear()


class TestReranking:
    def test_reorders_by_score(self, monkeypatch):
        _install_fake_st(monkeypatch)
        r = CrossEncoderReranker(model="fake")
        candidates = [("a", "short"), ("b", "much longer text here"), ("c", "mid text")]
        out = r.rerank("q", candidates, top_n=3)
        assert [cid for cid, _ in out] == ["b", "c", "a"]

    def test_respects_top_n(self, monkeypatch):
        _install_fake_st(monkeypatch)
        r = CrossEncoderReranker(model="fake")
        candidates = [("a", "aaaa"), ("b", "bb"), ("c", "cccccc")]
        out = r.rerank("q", candidates, top_n=2)
        assert len(out) == 2
        assert set(cid for cid, _ in out) == {"a", "b"}

    def test_empty_candidates(self, monkeypatch):
        _install_fake_st(monkeypatch)
        r = CrossEncoderReranker(model="fake")
        assert r.rerank("q", [], top_n=5) == []


class TestUnavailable:
    def test_missing_dependency_raises_clear_error(self, monkeypatch):
        _RERANKER_CACHE.clear()
        # Simulate the import failing.
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)
        r = CrossEncoderReranker(model="fake")
        with pytest.raises(RerankUnavailableError, match="sentence-transformers"):
            r.rerank("q", [("a", "text")], top_n=1)
