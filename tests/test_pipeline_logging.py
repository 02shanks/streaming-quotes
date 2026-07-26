"""Per-user/session logging for BOTH pipeline paths.

Regression guard for the v2 bug: `RAGPipeline.query()` (the one-shot CLI path)
emitted no logs at all — only `chat()` was instrumented. Also pins the
`retrieved_feedback_ids` field, which must be present on every query (empty when
retrieval returned nothing).
"""

import json

from src.config import AppConfig
from src.models import RAGResponse, SearchResult
from src.rag_pipeline import RAGPipeline
from src.session import SessionManager


def _config(tmp_path):
    c = AppConfig(backend="ollama")
    c.logging.enabled = True
    c.logging.console = False
    c.logging.dir = str(tmp_path / "logs")
    return c


def _result(rid="rec-1", content="the app is slow"):
    return SearchResult(
        content=content,
        feedback_summary={"attributes": {"feedback_record_id": {"string": {"values": [rid]}}}},
        feedback_record={"id": rid, "attributes": {"content": {"string": {"values": [content]}}}},
        score=0.9,
    )


class FakeRetriever:
    def __init__(self, results):
        self._results = results
        self.last_trace = {"mode": "dense"}

    async def search(self, query):
        return list(self._results)


class FakeLLM:
    def __init__(self, config):
        self.config = config

    async def generate_answer(self, query, results, history_text="", result=None):
        if result is not None:
            result.response_type = "answer"
            result.rendered = "Answer."
            from src.models import AnswerSegment, ClaimCitation

            result.segments = [
                AnswerSegment(
                    text="Answer.",
                    citations=[
                        ClaimCitation(id="rec-1", quote="slow", verified_id=True, verified_quote=True)
                    ],
                )
            ]
        yield "Answer."


def _events(tmp_path, user, session):
    path = tmp_path / "logs" / user / f"{session}.jsonl"
    assert path.exists(), f"no log file written at {path}"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _by_kind(events, kind):
    return [e for e in events if e["kind"] == kind]


class TestSingleQueryLogging:
    async def test_query_path_writes_logs(self, tmp_path):
        config = _config(tmp_path)
        pipeline = RAGPipeline(
            FakeRetriever([_result()]), FakeLLM(config), config=config
        )
        [c async for c in pipeline.query("why slow?", user_id="u1", session_id="s1")]

        events = _events(tmp_path, "u1", "s1")
        kinds = {e["kind"] for e in events}
        assert {"query", "retrieval", "answer", "span"} <= kinds

    async def test_retrieved_feedback_ids_logged(self, tmp_path):
        config = _config(tmp_path)
        pipeline = RAGPipeline(
            FakeRetriever([_result("rec-a"), _result("rec-b")]), FakeLLM(config), config=config
        )
        [c async for c in pipeline.query("q", user_id="u1", session_id="s1")]

        retrieval = _by_kind(_events(tmp_path, "u1", "s1"), "retrieval")[0]
        assert retrieval["retrieved_feedback_ids"] == ["rec-a", "rec-b"]
        answer = _by_kind(_events(tmp_path, "u1", "s1"), "answer")[0]
        assert answer["retrieved_feedback_ids"] == ["rec-a", "rec-b"]

    async def test_empty_retrieval_logs_empty_ids(self, tmp_path):
        config = _config(tmp_path)
        pipeline = RAGPipeline(FakeRetriever([]), FakeLLM(config), config=config)
        [c async for c in pipeline.query("q", user_id="u1", session_id="s1")]

        answer = _by_kind(_events(tmp_path, "u1", "s1"), "answer")[0]
        assert answer["retrieved_feedback_ids"] == []
        assert answer["response_type"] == "no_answer"

    async def test_answer_event_has_latency_and_citations(self, tmp_path):
        config = _config(tmp_path)
        pipeline = RAGPipeline(FakeRetriever([_result()]), FakeLLM(config), config=config)
        [c async for c in pipeline.query("q", user_id="u1", session_id="s1")]

        answer = _by_kind(_events(tmp_path, "u1", "s1"), "answer")[0]
        assert answer["ttft_ms"] >= 0
        assert answer["total_ms"] >= 0
        assert answer["cited_feedback_ids"] == ["rec-1"]
        assert answer["verified_quotes"] == 1

    async def test_auto_session_id_when_omitted(self, tmp_path):
        config = _config(tmp_path)
        pipeline = RAGPipeline(FakeRetriever([_result()]), FakeLLM(config), config=config)
        [c async for c in pipeline.query("q")]
        logs = list((tmp_path / "logs" / "cli").glob("single-*.jsonl"))
        assert len(logs) == 1


class TestChatLogging:
    async def test_chat_path_logs_retrieved_ids(self, tmp_path):
        config = _config(tmp_path)
        sm = SessionManager(config=config)
        pipeline = RAGPipeline(
            FakeRetriever([_result("rec-x")]), FakeLLM(config), session_manager=sm, config=config
        )
        [c async for c in pipeline.chat("q", "alice", "sess1")]

        events = _events(tmp_path, "alice", "sess1")
        retrieval = _by_kind(events, "retrieval")[0]
        assert retrieval["retrieved_feedback_ids"] == ["rec-x"]
        answer = _by_kind(events, "answer")[0]
        assert answer["retrieved_feedback_ids"] == ["rec-x"]

    async def test_separate_files_per_user_and_session(self, tmp_path):
        config = _config(tmp_path)
        sm = SessionManager(config=config)
        pipeline = RAGPipeline(
            FakeRetriever([_result()]), FakeLLM(config), session_manager=sm, config=config
        )
        [c async for c in pipeline.chat("q", "alice", "s1")]
        [c async for c in pipeline.chat("q", "bob", "s1")]

        assert (tmp_path / "logs" / "alice" / "s1.jsonl").exists()
        assert (tmp_path / "logs" / "bob" / "s1.jsonl").exists()
