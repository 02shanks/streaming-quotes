"""Tests for src.providers.ollama_provider — mock the HTTP transport with aioresponses.

Unlike simple `unittest.mock.patch`, aioresponses mocks at the aiohttp
connector level, so the real request-building / response-parsing code in
`OllamaEmbeddingProvider` and `OllamaChatProvider` genuinely executes.
"""

import json

import pytest
from aioresponses import aioresponses
from yarl import URL

from src.providers.ollama_provider import (
    OllamaChatProvider,
    OllamaEmbeddingProvider,
    OllamaError,
)

BASE_URL = "http://localhost:11434"


def _ndjson(chunks: list[dict]) -> bytes:
    return ("\n".join(json.dumps(c) for c in chunks) + "\n").encode()


class TestOllamaEmbeddingProvider:
    async def test_embed_texts_batch(self):
        provider = OllamaEmbeddingProvider(base_url=BASE_URL, model="nomic-embed-text")
        with aioresponses() as mocked:
            mocked.post(
                f"{BASE_URL}/api/embed",
                payload={"embeddings": [[0.1, 0.2], [0.3, 0.4]]},
            )
            result = await provider.embed_texts(["doc one", "doc two"])
        assert result == [[0.1, 0.2], [0.3, 0.4]]

    async def test_embed_texts_empty_list_short_circuits(self):
        provider = OllamaEmbeddingProvider(base_url=BASE_URL)
        # No mock registered — if the code tried to make a request, this would fail.
        result = await provider.embed_texts([])
        assert result == []

    async def test_embed_query_returns_single_vector(self):
        provider = OllamaEmbeddingProvider(base_url=BASE_URL)
        with aioresponses() as mocked:
            mocked.post(f"{BASE_URL}/api/embed", payload={"embeddings": [[0.5, 0.6]]})
            result = await provider.embed_query("what is this?")
        assert result == [0.5, 0.6]

    async def test_sends_correct_payload(self):
        provider = OllamaEmbeddingProvider(base_url=BASE_URL, model="nomic-embed-text")
        with aioresponses() as mocked:
            mocked.post(f"{BASE_URL}/api/embed", payload={"embeddings": [[0.1]]})
            await provider.embed_query("hello")

            request = mocked.requests[("POST", URL(f"{BASE_URL}/api/embed"))][0]
            assert request.kwargs["json"] == {
                "model": "nomic-embed-text",
                "input": ["hello"],
            }

    async def test_non_200_raises_ollama_error(self):
        provider = OllamaEmbeddingProvider(base_url=BASE_URL)
        with aioresponses() as mocked:
            mocked.post(f"{BASE_URL}/api/embed", status=500, body="boom")
            with pytest.raises(OllamaError):
                await provider.embed_query("hello")

    async def test_unexpected_response_shape_raises(self):
        provider = OllamaEmbeddingProvider(base_url=BASE_URL)
        with aioresponses() as mocked:
            mocked.post(f"{BASE_URL}/api/embed", payload={"unexpected": "shape"})
            with pytest.raises(OllamaError):
                await provider.embed_query("hello")

    async def test_connection_error_raises_helpful_ollama_error(self):
        import aiohttp

        provider = OllamaEmbeddingProvider(base_url=BASE_URL)
        with aioresponses() as mocked:
            mocked.post(
                f"{BASE_URL}/api/embed",
                exception=aiohttp.ClientConnectionError("refused"),
            )
            with pytest.raises(OllamaError, match="Is `ollama serve` running"):
                await provider.embed_query("hello")


class TestOllamaChatProvider:
    async def test_streams_content_chunks(self):
        provider = OllamaChatProvider(base_url=BASE_URL, model="gemma3:4b")
        body = _ndjson(
            [
                {"message": {"role": "assistant", "content": "Hello"}, "done": False},
                {"message": {"role": "assistant", "content": " world"}, "done": False},
                {"message": {"role": "assistant", "content": ""}, "done": True},
            ]
        )
        with aioresponses() as mocked:
            mocked.post(f"{BASE_URL}/api/chat", body=body, content_type="application/x-ndjson")
            chunks = [
                c
                async for c in provider.generate(
                    [{"role": "user", "content": "hi"}], temperature=0.3
                )
            ]
        assert chunks == ["Hello", " world"]

    async def test_sends_correct_payload(self):
        provider = OllamaChatProvider(base_url=BASE_URL, model="gemma3:4b")
        body = _ndjson([{"message": {"content": "ok"}, "done": True}])
        with aioresponses() as mocked:
            mocked.post(f"{BASE_URL}/api/chat", body=body)
            messages = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
            ]
            [c async for c in provider.generate(messages, temperature=0.7)]

            request = mocked.requests[("POST", URL(f"{BASE_URL}/api/chat"))][0]
            sent = request.kwargs["json"]
            assert sent["model"] == "gemma3:4b"
            assert sent["messages"] == messages
            assert sent["stream"] is True
            assert sent["options"]["temperature"] == 0.7

    async def test_stops_at_done_even_with_trailing_lines(self):
        provider = OllamaChatProvider(base_url=BASE_URL)
        body = _ndjson(
            [
                {"message": {"content": "partial"}, "done": False},
                {"message": {"content": ""}, "done": True},
            ]
        )
        with aioresponses() as mocked:
            mocked.post(f"{BASE_URL}/api/chat", body=body)
            chunks = [
                c async for c in provider.generate([{"role": "user", "content": "x"}])
            ]
        assert chunks == ["partial"]

    async def test_error_field_in_stream_raises(self):
        provider = OllamaChatProvider(base_url=BASE_URL)
        body = _ndjson([{"error": "model not found"}])
        with aioresponses() as mocked:
            mocked.post(f"{BASE_URL}/api/chat", body=body)
            with pytest.raises(OllamaError, match="model not found"):
                [c async for c in provider.generate([{"role": "user", "content": "x"}])]

    async def test_non_200_raises_ollama_error(self):
        provider = OllamaChatProvider(base_url=BASE_URL)
        with aioresponses() as mocked:
            mocked.post(f"{BASE_URL}/api/chat", status=404, body="not found")
            with pytest.raises(OllamaError):
                [c async for c in provider.generate([{"role": "user", "content": "x"}])]
