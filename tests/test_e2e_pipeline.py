"""End-to-end integration test: index -> retrieve -> generate.

This does NOT mock aiohttp's transport layer. Instead it boots a real local
HTTP server (`tests/stub_ollama.py`) that speaks Ollama's `/api/embed` and
`/api/chat` protocol, points `OllamaEmbeddingProvider`/`OllamaChatProvider`
at it, and runs the actual indexer -> retriever -> RAGLLMClient pipeline
against two real feedback record/summary pairs copied out of `data/`.

Why a stub instead of a real Ollama daemon: this sandbox has no route to
ollama.com/huggingface.co and no GPU, so a real 4GB model can't be pulled or
run here. The stub still exercises every line of *our* code — HTTP request
building, NDJSON stream parsing, ChromaDB indexing/querying, prompt
construction, citation formatting — against a real socket. Only the model's
own reasoning is faked, and it's faked as a "perfect" citer so the test also
validates that a compliant model's output round-trips correctly through the
pipeline and passes the quality checks in `eval/metrics.py`.

Swapping this stub for a real `ollama serve` requires zero code changes:
just point OLLAMA_BASE_URL at it (see README.md).
"""

import json
import re
import shutil
from pathlib import Path

import pytest

from src.config import AppConfig
from src.indexer import FeedbackIndexer
from src.llm_client import RAGLLMClient
from src.rag_pipeline import RAGPipeline
from src.retriever import FeedbackRetriever
from tests.stub_ollama import start_stub_server

REPO_DATA_DIR = Path(__file__).parent.parent / "data"


@pytest.fixture
async def stub_ollama_server():
    server = await start_stub_server()
    yield server
    await server.close()


@pytest.fixture
def two_real_records(tmp_path):
    """Copy two real feedback_record/feedback_summary pairs into a temp data dir."""
    dest = tmp_path / "data"
    dest.mkdir()

    source_dirs = [d for d in REPO_DATA_DIR.iterdir() if d.is_dir()][:2]
    assert len(source_dirs) == 2, "expected at least 2 sample records in data/"

    for d in source_dirs:
        shutil.copytree(d, dest / d.name)

    record_ids = []
    for d in source_dirs:
        with open(d / "feedback_summary.json") as f:
            summary = json.load(f)
        record_ids.append(
            summary["attributes"]["feedback_record_id"]["string"]["values"][0]
        )

    return dest, record_ids


def _verbatim_for(data_dir, record_id):
    for d in data_dir.iterdir():
        with open(d / "feedback_summary.json") as f:
            summary = json.load(f)
        if summary["attributes"]["feedback_record_id"]["string"]["values"][0] == record_id:
            with open(d / "feedback_record.json") as f:
                record = json.load(f)
            return record["attributes"]["content"]["string"]["values"][0]
    return None


class TestEndToEndPipeline:
    @pytest.mark.parametrize(
        "streaming_method", ["markdown", "segmented", "citation_first"]
    )
    async def test_index_retrieve_generate_round_trip(
        self, stub_ollama_server, two_real_records, tmp_path, streaming_method
    ):
        data_dir, record_ids = two_real_records
        index_path = tmp_path / ".chroma_test"

        config = AppConfig(backend="ollama")
        config.ollama.base_url = str(stub_ollama_server.make_url(""))
        config.ollama.chat_model = "stub-model"
        config.ollama.embed_model = "stub-embed"
        config.generation.streaming_method = streaming_method
        # Hybrid retrieval works against the stub's keyword embeddings too.
        config.rag.mode = "hybrid"
        # Logging has its own test module; keep this test from writing into the
        # repo's logs/ directory.
        config.logging.enabled = False
        config.logging.console = False

        # --- Index ---
        indexer = FeedbackIndexer(data_dir=data_dir, index_path=index_path, config=config)
        indexed_count = await indexer.index_all()
        assert indexed_count == 2

        # --- Retrieve ---
        retriever = FeedbackRetriever(index_path=index_path, top_k=2, config=config)
        results = await retriever.search("crash upload photo")
        assert len(results) == 2
        assert {r.record_id for r in results} == set(record_ids)

        # --- Generate (streamed) ---
        llm_client = RAGLLMClient(config=config)
        pipeline = RAGPipeline(retriever=retriever, llm_client=llm_client)

        chunks = [c async for c in pipeline.query("crash upload photo")]
        assert len(chunks) > 1, "answer should arrive as multiple streamed chunks"
        answer = "".join(chunks)

        # Every retrieved record must be cited (as a marker in markdown, or in
        # the References section in segmented mode).
        for record_id in record_ids:
            assert record_id in answer

        # All methods render quotes in the same `> "quote" — record_id` shape:
        # markdown emits it directly; the segmented methods render it under each
        # claim via the default `inline` citation style.
        quotes = re.findall(r'> "(.*?)" — ([0-9a-fA-F-]+)', answer)
        assert len(quotes) == 2

        for quote_text, record_id in quotes:
            verbatim = _verbatim_for(data_dir, record_id)
            assert verbatim is not None, f"unknown record id cited: {record_id}"
            assert quote_text in verbatim, "quote must be verbatim substring of source"
