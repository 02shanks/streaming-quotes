"""Tests for src.rag_pipeline — constructor injection, no patching."""

from unittest.mock import AsyncMock

from src.config import AppConfig
from src.rag_pipeline import RAGPipeline


def _config():
    """Real config with logging off, so tests don't write log files."""
    c = AppConfig(backend="ollama")
    c.logging.enabled = False
    c.logging.console = False
    return c


def _make_pipeline(search_results=None, llm_chunks=None):
    """Build RAGPipeline with mock retriever and llm_client."""
    mock_retriever = AsyncMock()
    mock_retriever.search = AsyncMock(return_value=search_results or [])
    mock_retriever.last_trace = {}

    mock_llm = AsyncMock()

    async def fake_generate(query, results, history_text="", result=None):
        for chunk in (llm_chunks or []):
            yield chunk

    mock_llm.generate_answer = fake_generate

    pipeline = RAGPipeline(
        retriever=mock_retriever, llm_client=mock_llm, config=_config()
    )
    return pipeline, mock_retriever, mock_llm


class TestRAGPipelineQuery:
    async def test_with_results_streams_llm_chunks(self, sample_search_results):
        pipeline, _, _ = _make_pipeline(
            search_results=sample_search_results, llm_chunks=["chunk1", "chunk2"]
        )
        output = [c async for c in pipeline.query("test query")]
        assert output == ["chunk1", "chunk2"]

    async def test_no_results_yields_fallback_message(self):
        pipeline, _, _ = _make_pipeline(search_results=[], llm_chunks=[])
        output = [c async for c in pipeline.query("test query")]
        assert output == ["No relevant feedback found for your query."]

    async def test_calls_retriever_search_with_query(self, sample_search_results):
        pipeline, mock_retriever, _ = _make_pipeline(
            search_results=sample_search_results, llm_chunks=["x"]
        )
        [c async for c in pipeline.query("my question")]
        mock_retriever.search.assert_called_once_with("my question")

    async def test_does_not_call_llm_when_no_results(self):
        mock_retriever = AsyncMock()
        mock_retriever.search = AsyncMock(return_value=[])
        mock_retriever.last_trace = {}

        mock_llm = AsyncMock()
        call_tracker = []

        async def fake_generate(query, results, history_text="", result=None):
            call_tracker.append(True)
            return
            yield

        mock_llm.generate_answer = fake_generate

        pipeline = RAGPipeline(
            retriever=mock_retriever, llm_client=mock_llm, config=_config()
        )
        [c async for c in pipeline.query("test")]
        assert call_tracker == []

    async def test_passes_search_results_to_llm(self, sample_search_results):
        captured = {}

        mock_retriever = AsyncMock()
        mock_retriever.search = AsyncMock(return_value=sample_search_results)
        mock_retriever.last_trace = {}

        mock_llm = AsyncMock()

        async def fake_generate(query, results, history_text="", result=None):
            captured["results"] = results
            yield "ok"

        mock_llm.generate_answer = fake_generate

        pipeline = RAGPipeline(
            retriever=mock_retriever, llm_client=mock_llm, config=_config()
        )
        [c async for c in pipeline.query("test")]

        assert captured["results"] == sample_search_results
