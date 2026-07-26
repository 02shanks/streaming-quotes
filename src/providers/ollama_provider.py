"""Ollama-backed providers.

Talks to a local (or remote) Ollama daemon over its plain HTTP API using
aiohttp — no extra SDK dependency needed. This is the *preferred* backend per
the assignment: it keeps model weights out of the Python process entirely,
handles quantization/GGUF loading for us, and gives true incremental
streaming over NDJSON.

Relevant endpoints (see https://github.com/ollama/ollama/blob/main/docs/api.md):
    POST /api/embed  -> batch embeddings, {"embeddings": [[...], ...]}
    POST /api/chat   -> streaming NDJSON chat, one {"message": {...}} per line
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator

import aiohttp

from src.providers.base import ChatMessage, ChatProvider, EmbeddingProvider


class OllamaError(RuntimeError):
    """Raised when the Ollama daemon can't be reached or returns an error."""


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Embeds text via Ollama's `/api/embed` endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = aiohttp.ClientTimeout(total=timeout)

    async def _embed(self, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []

        url = f"{self.base_url}/api/embed"
        payload = {"model": self.model, "input": inputs}

        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.post(url, json=payload) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        raise OllamaError(
                            f"Ollama embed request failed ({resp.status}): {body}"
                        )
                    data = await resp.json()
        except aiohttp.ClientConnectionError as exc:
            raise OllamaError(
                f"Could not reach Ollama at {self.base_url}. "
                "Is `ollama serve` running? "
                f"Original error: {exc}"
            ) from exc

        embeddings = data.get("embeddings")
        if embeddings is None:
            raise OllamaError(f"Unexpected Ollama embed response shape: {data!r}")
        return embeddings

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Batch-embed documents. Ollama's /api/embed natively accepts a list."""
        return await self._embed(texts)

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        result = await self._embed([query])
        return result[0]


class OllamaChatProvider(ChatProvider):
    """Streams chat completions via Ollama's `/api/chat` endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "gemma3:4b",
        timeout: float = 120.0,
        keep_alive: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.keep_alive = keep_alive

    async def generate(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.3,
        options: dict | None = None,
        response_format: dict | None = None,
    ) -> AsyncGenerator[str, None]:
        url = f"{self.base_url}/api/chat"
        # `think` is a top-level Ollama param (for thinking models like qwen3),
        # not an option — lift it out so the interface stays provider-agnostic.
        extra = dict(options or {})
        think = extra.pop("think", None)
        merged_options = {"temperature": temperature, **extra}
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": merged_options,
        }
        if response_format is not None:
            payload["format"] = response_format
        if think is not None:
            payload["think"] = think
        if self.keep_alive:
            payload["keep_alive"] = self.keep_alive

        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.post(url, json=payload) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        raise OllamaError(
                            f"Ollama chat request failed ({resp.status}): {body}"
                        )

                    async for raw_line in resp.content:
                        line = raw_line.strip()
                        if not line:
                            continue
                        chunk = json.loads(line)
                        if chunk.get("error"):
                            raise OllamaError(f"Ollama chat error: {chunk['error']}")
                        message = chunk.get("message") or {}
                        content = message.get("content")
                        if content:
                            yield content
                        if chunk.get("done"):
                            break
        except aiohttp.ClientConnectionError as exc:
            raise OllamaError(
                f"Could not reach Ollama at {self.base_url}. "
                "Is `ollama serve` running? "
                f"Original error: {exc}"
            ) from exc
