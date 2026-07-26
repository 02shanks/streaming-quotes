#!/usr/bin/env python3
"""CLI entry point for the RAG feedback search system.

Commands:
    index   Build the vector index from feedback summaries.
    query   Ask a single question (one-shot, streamed).
    chat    Interactive multi-turn REPL for one (user, session).
    serve   Run the FastAPI server for concurrent multi-user chat.

All behaviour is configured by config.yaml; the flags below are convenience
overrides for a single run (they never change which code path executes).
"""

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

from src.config import AppConfig, load_config
from src.indexer import FeedbackIndexer
from src.llm_client import RAGLLMClient
from src.rag_pipeline import RAGPipeline
from src.retriever import FeedbackRetriever
from src.session import SessionManager

load_dotenv()


def _reconfigure_utf8() -> None:
    """Windows consoles default to cp1252 and choke on the answer's unicode
    (curly quotes, arrows). Force UTF-8 so the CLI never crashes on output."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):  # pragma: no cover
            pass


def _apply_overrides(config: AppConfig, args) -> AppConfig:
    if getattr(args, "backend", None):
        config.backend = args.backend
    if getattr(args, "chat_model", None):
        if config.backend == "ollama":
            config.ollama.chat_model = args.chat_model
        else:
            config.huggingface.chat_model = args.chat_model
    if getattr(args, "embed_model", None):
        if config.backend == "ollama":
            config.ollama.embed_model = args.embed_model
        else:
            config.huggingface.embed_model = args.embed_model
    if getattr(args, "mode", None):
        config.rag.mode = args.mode
    if getattr(args, "method", None):
        config.generation.streaming_method = args.method
    if getattr(args, "style", None):
        config.generation.citation_style = args.style
    if getattr(args, "top_k", None):
        config.rag.top_k = args.top_k
    return config.validate()


async def index_command(args) -> None:
    config = _apply_overrides(load_config(), args)
    print(f"Indexing feedback summaries from {args.data_dir} (backend={config.backend})...")
    indexer = FeedbackIndexer(data_dir=args.data_dir, index_path=args.index_path, config=config)
    count = await indexer.index_all()
    print(f"Indexed {count} feedback summaries successfully.")


async def query_command(args) -> None:
    config = _apply_overrides(load_config(), args)
    retriever = FeedbackRetriever(index_path=args.index_path, top_k=config.rag.top_k, config=config)
    llm_client = RAGLLMClient(config=config)
    pipeline = RAGPipeline(retriever=retriever, llm_client=llm_client, config=config)

    print(f"Querying ({config.backend}/{config.rag.mode}/{config.generation.streaming_method}): {args.query}\n")
    print("Answer: ", end="", flush=True)
    async for chunk in pipeline.query(args.query):
        print(chunk, end="", flush=True)
    print()


async def chat_command(args) -> None:
    config = _apply_overrides(load_config(), args)
    retriever = FeedbackRetriever(index_path=args.index_path, top_k=config.rag.top_k, config=config)
    llm_client = RAGLLMClient(config=config)
    session_manager = SessionManager(config=config, summarizer=llm_client.summarize_history)
    pipeline = RAGPipeline(
        retriever=retriever, llm_client=llm_client, session_manager=session_manager, config=config
    )

    user_id = args.user
    session_id = args.session or uuid.uuid4().hex[:8]
    print(f"Chat session started (user={user_id}, session={session_id}).")
    print("Type your question. Commands: /reset (new session), /exit (quit).\n")

    loop = asyncio.get_event_loop()
    while True:
        try:
            query = await loop.run_in_executor(None, input, "You: ")
        except (EOFError, KeyboardInterrupt):
            break
        query = query.strip()
        if not query:
            continue
        if query in ("/exit", "/quit"):
            break
        if query == "/reset":
            await session_manager.end_session(user_id, session_id)
            session_id = uuid.uuid4().hex[:8]
            print(f"(new session {session_id})\n")
            continue

        print("Bot: ", end="", flush=True)
        async for chunk in pipeline.chat(query, user_id, session_id):
            print(chunk, end="", flush=True)
        print("\n")

    await session_manager.end_session(user_id, session_id)
    print("Session ended.")


def serve_command(args) -> None:
    import uvicorn

    from server import build_app

    config = _apply_overrides(load_config(), args)
    host = args.host or config.server.host
    port = args.port or config.server.port
    app = build_app(config=config, index_path=args.index_path)
    print(f"Serving on http://{host}:{port} (backend={config.backend}, mode={config.rag.mode})")
    uvicorn.run(app, host=host, port=port)


def _add_common_overrides(parser) -> None:
    parser.add_argument("--backend", choices=["ollama", "huggingface"], default=None)
    parser.add_argument("--model", dest="chat_model", default=None, help="Override chat model")
    parser.add_argument("--embed-model", default=None, help="Override embedding model")
    parser.add_argument("--mode", choices=["dense", "hybrid", "hybrid_rerank"], default=None)
    parser.add_argument(
        "--method", choices=["segmented", "citation_first", "markdown"], default=None
    )
    parser.add_argument(
        "--style",
        choices=["inline", "references"],
        default=None,
        help="Citation rendering style (default from config.yaml: inline)",
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--index-path", type=Path, default=Path(".chroma_db"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RAG Feedback Search System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", help="Command to execute")

    p_index = sub.add_parser("index", help="Build vector index")
    p_index.add_argument("--data-dir", type=Path, default=Path("data"))
    p_index.add_argument("--index-path", type=Path, default=Path(".chroma_db"))
    p_index.add_argument("--backend", choices=["ollama", "huggingface"], default=None)
    p_index.add_argument("--embed-model", default=None)

    p_query = sub.add_parser("query", help="Ask a single question")
    p_query.add_argument("query", type=str)
    _add_common_overrides(p_query)

    p_chat = sub.add_parser("chat", help="Interactive multi-turn chat")
    p_chat.add_argument("--user", default="cli-user")
    p_chat.add_argument("--session", default=None)
    _add_common_overrides(p_chat)

    p_serve = sub.add_parser("serve", help="Run the FastAPI chat server")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    _add_common_overrides(p_serve)

    return parser


def main() -> None:
    _reconfigure_utf8()
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    if args.command == "serve":
        serve_command(args)  # uvicorn runs its own loop
        return

    dispatch = {
        "index": index_command,
        "query": query_command,
        "chat": chat_command,
    }
    asyncio.run(dispatch[args.command](args))


if __name__ == "__main__":
    main()
