"""FastAPI server exposing concurrent, multi-user, multi-turn chat over SSE.

Run it with:  ``uv run python main.py serve``  (or ``uvicorn server:app``).

Each ``POST /chat`` streams the answer token-by-token as Server-Sent Events.
The server is genuinely concurrent at the application layer — different
(user, session) pairs are handled fully in parallel; concurrent requests to the
*same* session serialize on that session's lock (they share history). Actual
model throughput is still bounded by the single Ollama daemon
(``ollama.num_parallel``), which is documented rather than hidden.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from src.config import AppConfig, load_config
from src.llm_client import RAGLLMClient
from src.rag_pipeline import RAGPipeline
from src.retriever import FeedbackRetriever
from src.session import SessionManager


class ChatRequest(BaseModel):
    user_id: str
    session_id: str
    query: str


class EndSessionResponse(BaseModel):
    ended: bool


def build_app(
    pipeline: RAGPipeline | None = None,
    config: AppConfig | None = None,
    index_path: str | Path = ".chroma_db",
) -> FastAPI:
    """Build the FastAPI app. A pre-built ``pipeline`` can be injected (tests);
    otherwise the real retriever/LLM/session stack is built at startup."""
    config = config or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "pipeline", None) is None:
            retriever = FeedbackRetriever(index_path=index_path, config=config)
            llm = RAGLLMClient(config=config)
            sm = SessionManager(config=config, summarizer=llm.summarize_history)
            app.state.pipeline = RAGPipeline(
                retriever, llm, session_manager=sm, config=config
            )
        yield

    app = FastAPI(title="Inline-Quotes RAG", version="2.0.0", lifespan=lifespan)
    app.state.pipeline = pipeline

    def _pipeline() -> RAGPipeline:
        return app.state.pipeline

    @app.get("/health")
    async def health() -> dict:
        p = _pipeline()
        sm = p.session_manager if p else None
        return {
            "status": "ok",
            "active_sessions": sm.active_sessions if sm else 0,
        }

    @app.post("/chat")
    async def chat(req: ChatRequest):
        pipeline = _pipeline()

        async def event_generator():
            try:
                async for chunk in pipeline.chat(req.query, req.user_id, req.session_id):
                    yield {"event": "token", "data": chunk}
            except Exception as exc:  # surface errors to the client, don't hang
                yield {"event": "error", "data": str(exc)}
            yield {"event": "done", "data": ""}

        return EventSourceResponse(event_generator())

    @app.delete("/sessions/{user_id}/{session_id}", response_model=EndSessionResponse)
    async def end_session(user_id: str, session_id: str) -> EndSessionResponse:
        pipeline = _pipeline()
        ended = await pipeline.session_manager.end_session(user_id, session_id)
        return EndSessionResponse(ended=ended)

    return app


# Module-level app for `uvicorn server:app`.
app = build_app()
