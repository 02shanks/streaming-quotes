"""Multi-turn pipeline.chat tests with a real SessionManager + fake retriever/llm.

No Ollama needed: the retriever and llm_client are lightweight fakes, so this
deterministically exercises session history, contextualization, logging, turn
recording, and same-session vs. cross-session concurrency.
"""

import asyncio
import time

from src.config import AppConfig
from src.models import RAGResponse, SearchResult
from src.rag_pipeline import RAGPipeline
from src.session import SessionManager


def _result(content="feedback text", rid="rec-1"):
    return SearchResult(
        content=content,
        feedback_summary={"attributes": {"feedback_record_id": {"string": {"values": [rid]}}}},
        feedback_record={"id": rid, "attributes": {"content": {"string": {"values": [content]}}}},
        score=0.9,
    )


class FakeRetriever:
    def __init__(self, results=None, delay=0.0):
        self._results = results if results is not None else [_result()]
        self.delay = delay
        self.searched = []
        self.last_trace = {}

    async def search(self, query):
        self.searched.append(query)
        if self.delay:
            await asyncio.sleep(self.delay)
        self.last_trace = {"mode": "fake", "num_results": len(self._results)}
        return list(self._results)


class FakeLLM:
    """Streams a fixed answer; records history_text it received; fills result."""

    def __init__(self, config, answer="Users report crashes.", delay=0.0):
        self.config = config
        self.answer = answer
        self.delay = delay
        self.history_seen = []

    async def generate_answer(self, query, results, history_text="", result=None):
        self.history_seen.append(history_text)
        if result is not None:
            result.response_type = "answer"
            result.rendered = self.answer
        for tok in self.answer.split(" "):
            if self.delay:
                await asyncio.sleep(self.delay)
            yield tok + " "

    async def rewrite_query(self, query, history_text):
        return f"rewritten::{query}"


def _pipeline(retriever=None, llm=None, config=None, ctx_method="prepend"):
    config = config or AppConfig(backend="ollama")
    config.rag.contextualize.method = ctx_method
    config.logging.enabled = False
    retriever = retriever or FakeRetriever()
    llm = llm or FakeLLM(config)
    sm = SessionManager(config=config, summarizer=None)
    return RAGPipeline(retriever, llm, session_manager=sm, config=config), retriever, llm, sm


class TestChatBasics:
    async def test_streams_and_records_turn(self):
        pipeline, retriever, llm, sm = _pipeline()
        out = "".join([c async for c in pipeline.chat("why crashes?", "u1", "s1")])
        assert "Users report crashes." in out
        state = await sm.get_or_create("u1", "s1")
        assert len(state.turns) == 1
        assert state.turns[0].user == "why crashes?"

    async def test_no_results_yields_fallback(self):
        pipeline, _, _, sm = _pipeline(retriever=FakeRetriever(results=[]))
        out = "".join([c async for c in pipeline.chat("q", "u1", "s1")])
        assert "No relevant feedback" in out
        state = await sm.get_or_create("u1", "s1")
        assert len(state.turns) == 1  # still recorded


class TestContextualization:
    async def test_prepend_combines_recent_user_turns(self):
        pipeline, retriever, llm, sm = _pipeline(ctx_method="prepend")
        [c async for c in pipeline.chat("complaints about performance?", "u1", "s1")]
        [c async for c in pipeline.chat("which mention freezing?", "u1", "s1")]
        # Second retrieval query should include the prior user turn (prepend).
        assert "performance" in retriever.searched[1]
        assert "freezing" in retriever.searched[1]

    async def test_rewrite_calls_llm(self):
        pipeline, retriever, llm, sm = _pipeline(ctx_method="rewrite")
        [c async for c in pipeline.chat("first question", "u1", "s1")]
        [c async for c in pipeline.chat("follow up", "u1", "s1")]
        assert retriever.searched[1].startswith("rewritten::")

    async def test_first_turn_not_contextualized(self):
        pipeline, retriever, llm, sm = _pipeline(ctx_method="prepend")
        [c async for c in pipeline.chat("only question", "u1", "s1")]
        assert retriever.searched[0] == "only question"

    async def test_history_passed_to_generation_on_second_turn(self):
        pipeline, retriever, llm, sm = _pipeline()
        [c async for c in pipeline.chat("q1", "u1", "s1")]
        [c async for c in pipeline.chat("q2", "u1", "s1")]
        assert llm.history_seen[0] == ""          # first turn: no history
        assert "q1" in llm.history_seen[1]         # second turn: sees prior turn


class TestConcurrency:
    async def test_different_sessions_run_in_parallel(self):
        # Slow llm; two different sessions should overlap (total < 2x single).
        config = AppConfig(backend="ollama")
        config.logging.enabled = False
        retriever = FakeRetriever(delay=0.05)
        llm = FakeLLM(config, answer="a b c d", delay=0.05)
        sm = SessionManager(config=config)
        pipeline = RAGPipeline(retriever, llm, session_manager=sm, config=config)

        async def run(sid):
            return "".join([c async for c in pipeline.chat("q", "u", sid)])

        start = time.perf_counter()
        await asyncio.gather(run("s1"), run("s2"))
        elapsed = time.perf_counter() - start
        # Each call sleeps ~0.05 (retrieve) + 4*0.05 (gen) = ~0.25s; two in
        # parallel should finish well under the ~0.5s serial sum.
        assert elapsed < 0.45
        assert sm.active_sessions == 2

    async def test_same_session_serializes(self):
        config = AppConfig(backend="ollama")
        config.logging.enabled = False
        sm = SessionManager(config=config)
        retriever = FakeRetriever()
        llm = FakeLLM(config, answer="x y z")
        pipeline = RAGPipeline(retriever, llm, session_manager=sm, config=config)

        # Two concurrent requests to the SAME session must both be recorded
        # without corrupting history (the per-session lock serializes them).
        await asyncio.gather(
            run_all(pipeline, "u", "s1"), run_all(pipeline, "u", "s1")
        )
        state = await sm.get_or_create("u", "s1")
        assert len(state.turns) == 2


async def run_all(pipeline, user, session):
    return "".join([c async for c in pipeline.chat("q", user, session)])
