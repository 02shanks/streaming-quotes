"""Integration test for eval/run_eval.py against the stub Ollama server.

Proves the evaluation script's wiring (retriever -> llm_client -> metrics ->
report files) works end to end, without requiring a real Ollama daemon.
"""

import json
import shutil
from pathlib import Path

import pytest

from eval.run_eval import run_case
from src.config import AppConfig
from src.indexer import FeedbackIndexer
from src.llm_client import RAGLLMClient
from src.retriever import FeedbackRetriever
from tests.stub_ollama import start_stub_server

REPO_DATA_DIR = Path(__file__).parent.parent / "data"


@pytest.fixture
async def stub_ollama_server():
    server = await start_stub_server()
    yield server
    await server.close()


@pytest.fixture
def indexed_temp_data(tmp_path):
    dest = tmp_path / "data"
    dest.mkdir()
    for d in [d for d in REPO_DATA_DIR.iterdir() if d.is_dir()][:3]:
        shutil.copytree(d, dest / d.name)
    return dest


class TestRunEvalIntegration:
    @pytest.mark.parametrize("method", ["segmented", "citation_first", "markdown"])
    async def test_run_case_produces_full_metrics(
        self, stub_ollama_server, indexed_temp_data, tmp_path, method
    ):
        index_path = tmp_path / f".chroma_eval_{method}"

        config = AppConfig(backend="ollama")
        config.ollama.base_url = str(stub_ollama_server.make_url(""))
        config.ollama.chat_model = "stub-model"
        config.ollama.embed_model = "stub-embed"
        config.generation.streaming_method = method
        config.rag.mode = "hybrid"

        indexer = FeedbackIndexer(
            data_dir=indexed_temp_data, index_path=index_path, config=config
        )
        assert await indexer.index_all() == 3

        retriever = FeedbackRetriever(index_path=index_path, top_k=3, config=config)
        llm_client = RAGLLMClient(config=config)

        case = {
            "id": "t1",
            "category": "standard",
            "turns": [
                {
                    "query": "crash upload photo",
                    "expect": "answer",
                    "relevant_ids": [],
                    "expect_citations": True,
                }
            ],
        }
        result = await run_case(case, retriever, llm_client)
        turn = result["turns"][0]

        assert turn["num_retrieved"] == 3
        # The stub cites every retrieved record with a real verbatim substring.
        assert turn["quality"]["citation_count"] > 0
        assert turn["quality"]["verbatim_accuracy"] == 1.0
        assert turn["quality"]["citation_grounding_rate"] == 1.0
        assert turn["quality"]["hallucinated_citations"] == 0
        assert turn["latency"]["total_s"] >= 0
        assert turn["latency"]["ttft_s"] >= 0
        assert turn["behavior_ok"] is True
