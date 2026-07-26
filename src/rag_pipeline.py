"""RAG pipeline orchestrator.

``query`` is the simple single-shot path (retrieve -> generate), used by the CLI
single-query command and the offline tests. ``chat`` is the multi-turn,
per-session, instrumented path used by the interactive REPL and the HTTP server:
it pulls session history, optionally contextualizes the follow-up into a
standalone retrieval query, retrieves, generates with history, validates inline,
logs per-stage timing, and records the turn back into the session.
"""

from collections.abc import AsyncGenerator
from uuid import uuid4

from src.config import AppConfig, load_config
from src.llm_client import RAGLLMClient
from src.logging_utils import RunLogger, Stopwatch
from src.models import RAGResponse
from src.retriever import FeedbackRetriever
from src.session import SessionManager

NO_RESULTS_MESSAGE = "No relevant feedback found for your query."


def _log_answer(
    logger: RunLogger,
    result: RAGResponse,
    retrieved_ids: list[str],
    ttft_ms: float | None,
    total_ms: float,
    chunks: int,
) -> None:
    """Emit the per-answer log event (shared by the single-shot and chat paths)."""
    cites = [c for seg in result.segments for c in seg.citations]
    logger.event(
        "answer",
        response_type=result.response_type,
        retrieved_feedback_ids=retrieved_ids,
        cited_feedback_ids=sorted({c.id for c in cites}),
        ttft_ms=ttft_ms or 0,
        total_ms=total_ms,
        chunks=chunks,
        segments=len(result.segments),
        citations=len(cites),
        verified_ids=sum(1 for c in cites if c.verified_id),
        verified_quotes=sum(1 for c in cites if c.verified_quote),
    )


class RAGPipeline:
    """Orchestrates retrieval and generation for the RAG system."""

    def __init__(
        self,
        retriever: FeedbackRetriever,
        llm_client: RAGLLMClient,
        session_manager: SessionManager | None = None,
        config: AppConfig | None = None,
    ):
        self.retriever = retriever
        self.llm_client = llm_client
        self.config = config or getattr(llm_client, "config", None) or load_config()
        self.session_manager = session_manager

    # -- single-shot (back-compatible) ----------------------------------------

    async def query(
        self, query: str, user_id: str = "cli", session_id: str | None = None
    ) -> AsyncGenerator[str, None]:
        """Process a single query through the pipeline, streaming the answer.

        Instrumented with the same per-user/session logging as ``chat()`` — the
        one-shot CLI path previously emitted no logs at all.
        """
        session_id = session_id or f"single-{uuid4().hex[:8]}"
        logger = RunLogger(self.config.logging, user_id, session_id)
        logger.event("query", query=query, mode="single")

        with logger.span("retrieval"):
            search_results = await self.retriever.search(query)
        retrieved_ids = [r.record_id for r in search_results]
        logger.event(
            "retrieval",
            retrieved_feedback_ids=retrieved_ids,
            **getattr(self.retriever, "last_trace", {}),
        )

        if not search_results:
            yield NO_RESULTS_MESSAGE
            logger.event(
                "answer",
                response_type="no_answer",
                retrieved_feedback_ids=[],
                ttft_ms=0,
                total_ms=0,
            )
            return

        result = RAGResponse()
        sw = Stopwatch()
        ttft: float | None = None
        chunks = 0
        async for chunk in self.llm_client.generate_answer(
            query, search_results, result=result
        ):
            if ttft is None:
                ttft = sw.elapsed_ms
            chunks += 1
            yield chunk

        _log_answer(logger, result, retrieved_ids, ttft, sw.elapsed_ms, chunks)

    # -- multi-turn, per-session, instrumented --------------------------------

    async def _contextualize(
        self, query: str, session, history_text: str, logger: RunLogger
    ) -> str:
        """Turn a follow-up into a standalone retrieval query per config."""
        ctx = self.config.rag.contextualize
        if not ctx.enabled or not history_text:
            return query
        if ctx.method == "rewrite":
            with logger.span("contextualize_rewrite"):
                rewritten = await self.llm_client.rewrite_query(query, history_text)
            logger.event("contextualize", method="rewrite", query=query, rewritten=rewritten)
            return rewritten
        if ctx.method == "prepend":
            recent_users = [t.user for t in session.turns[-2:]]
            combined = " ".join([*recent_users, query]).strip()
            logger.event("contextualize", method="prepend", query=query, rewritten=combined)
            return combined
        return query

    async def chat(
        self, query: str, user_id: str, session_id: str, request_id: str = ""
    ) -> AsyncGenerator[str, None]:
        """Multi-turn chat for one (user, session), streamed and logged."""
        if self.session_manager is None:
            raise RuntimeError("chat() requires a SessionManager")

        logger = RunLogger(self.config.logging, user_id, session_id, request_id)
        logger.event("query", query=query)

        session = await self.session_manager.get_or_create(user_id, session_id)
        lock = self.session_manager.lock_for(user_id, session_id)

        # Serialize concurrent requests to the SAME session (shared history);
        # different sessions proceed fully in parallel.
        async with lock:
            history_text = self.session_manager.build_history_text(session)
            search_query = await self._contextualize(query, session, history_text, logger)

            with logger.span("retrieval"):
                results = await self.retriever.search(search_query)
            retrieved_ids = [r.record_id for r in results]
            logger.event(
                "retrieval",
                retrieved_feedback_ids=retrieved_ids,
                **self.retriever.last_trace,
            )

            if not results:
                yield NO_RESULTS_MESSAGE
                await self.session_manager.append_turn(session, query, NO_RESULTS_MESSAGE)
                logger.event(
                    "answer",
                    response_type="no_answer",
                    retrieved_feedback_ids=[],
                    ttft_ms=0,
                    total_ms=0,
                )
                return

            result = RAGResponse()
            sw = Stopwatch()
            ttft: float | None = None
            chunk_count = 0
            async for chunk in self.llm_client.generate_answer(
                query, results, history_text=history_text, result=result
            ):
                if ttft is None:
                    ttft = sw.elapsed_ms
                chunk_count += 1
                yield chunk
            total = sw.elapsed_ms

            assistant_text = result.rendered
            await self.session_manager.append_turn(session, query, assistant_text)
            _log_answer(logger, result, retrieved_ids, ttft, total, chunk_count)
