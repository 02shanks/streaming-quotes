"""Tests for main.py — arg parsing, overrides, command wiring, dispatch."""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from src.config import AppConfig

from main import _apply_overrides, build_parser


def _args(*argv):
    return build_parser().parse_args(list(argv))


class TestArgParsing:
    def test_query_defaults(self):
        args = _args("query", "hello")
        assert args.command == "query"
        assert args.query == "hello"
        assert args.mode is None and args.method is None

    def test_query_overrides(self):
        args = _args("query", "hi", "--backend", "huggingface", "--model", "foo",
                     "--mode", "hybrid_rerank", "--method", "markdown", "--top-k", "8")
        assert args.backend == "huggingface"
        assert args.chat_model == "foo"
        assert args.mode == "hybrid_rerank"
        assert args.method == "markdown"
        assert args.top_k == 8

    def test_chat_and_serve_subcommands(self):
        assert _args("chat", "--user", "u1").command == "chat"
        assert _args("serve", "--port", "9000").port == 9000


class TestApplyOverrides:
    def test_applies_all(self):
        config = AppConfig(backend="ollama")
        args = _args("query", "q", "--backend", "ollama", "--model", "m", "--embed-model", "e",
                     "--mode", "dense", "--method", "markdown", "--top-k", "3")
        _apply_overrides(config, args)
        assert config.ollama.chat_model == "m"
        assert config.ollama.embed_model == "e"
        assert config.rag.mode == "dense"
        assert config.generation.streaming_method == "markdown"
        assert config.rag.top_k == 3

    def test_no_overrides_leaves_defaults(self):
        config = AppConfig(backend="ollama")
        args = _args("query", "q")
        _apply_overrides(config, args)
        assert config.rag.mode == "hybrid"  # unchanged default


class TestIndexCommand:
    @patch("main.load_config")
    @patch("main.FeedbackIndexer")
    async def test_creates_indexer_and_calls_index_all(self, mock_indexer_cls, mock_load_config):
        mock_indexer = AsyncMock()
        mock_indexer.index_all = AsyncMock(return_value=5)
        mock_indexer_cls.return_value = mock_indexer
        mock_load_config.return_value = AppConfig(backend="ollama")

        from main import index_command

        await index_command(_args("index", "--data-dir", "data", "--index-path", ".chroma_db"))
        mock_indexer.index_all.assert_called_once()


class TestQueryCommand:
    @patch("main.load_config")
    @patch("main.RAGPipeline")
    @patch("main.RAGLLMClient")
    @patch("main.FeedbackRetriever")
    async def test_creates_pipeline_and_streams(
        self, mock_retriever_cls, mock_llm_cls, mock_pipeline_cls, mock_load_config
    ):
        config = AppConfig(backend="ollama")
        mock_load_config.return_value = config

        async def fake_query(q):
            yield "answer"

        mock_pipeline = MagicMock()
        mock_pipeline.query = fake_query
        mock_pipeline_cls.return_value = mock_pipeline

        from main import query_command

        await query_command(_args("query", "test query"))
        mock_retriever_cls.assert_called_once()
        mock_llm_cls.assert_called_once_with(config=config)
        mock_pipeline_cls.assert_called_once()

    @patch("main.load_config")
    @patch("main.RAGPipeline")
    @patch("main.RAGLLMClient")
    @patch("main.FeedbackRetriever")
    async def test_backend_override_updates_config(
        self, mock_retriever_cls, mock_llm_cls, mock_pipeline_cls, mock_load_config
    ):
        config = AppConfig(backend="ollama")
        mock_load_config.return_value = config

        async def fake_query(q):
            yield "answer"

        mock_pipeline = MagicMock()
        mock_pipeline.query = fake_query
        mock_pipeline_cls.return_value = mock_pipeline

        from main import query_command

        await query_command(_args("query", "test", "--backend", "huggingface"))
        assert config.backend == "huggingface"


class TestMainDispatch:
    def test_dispatches_index(self):
        with patch("main.index_command", new_callable=AsyncMock) as mock_index, patch(
            "main.query_command", new_callable=AsyncMock
        ) as mock_query, patch.object(sys, "argv", ["main", "index", "--data-dir", "data"]):
            from main import main

            main()
            mock_index.assert_called_once()
            mock_query.assert_not_called()

    def test_dispatches_query(self):
        with patch("main.query_command", new_callable=AsyncMock) as mock_query, patch.object(
            sys, "argv", ["main", "query", "what?"]
        ):
            from main import main

            main()
            mock_query.assert_called_once()

    def test_dispatches_serve(self):
        with patch("main.serve_command") as mock_serve, patch.object(
            sys, "argv", ["main", "serve", "--port", "9001"]
        ):
            from main import main

            main()
            mock_serve.assert_called_once()

    def test_no_command_prints_help(self, capsys):
        with patch.object(sys, "argv", ["main"]):
            from main import main

            main()
        assert "usage" in capsys.readouterr().out.lower()
