"""Retrieval building blocks: sparse (BM25), fusion (RRF), and reranking.

The dense (vector) side stays in ``src/retriever.py`` via ChromaDB; this package
adds the pieces needed for ``rag.mode`` = ``hybrid`` / ``hybrid_rerank``.
"""

from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.hybrid import rrf_fuse

__all__ = ["BM25Index", "tokenize", "rrf_fuse"]
