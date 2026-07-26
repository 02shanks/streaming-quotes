"""Abstract interfaces that every inference backend must implement.

Business logic (indexer, retriever, llm_client, rag_pipeline) only ever talks
to these two interfaces. That is what makes swapping Ollama <-> HuggingFace
(or adding a third backend later) a configuration change rather than a
code change.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator

# A chat message is just {"role": "system" | "user" | "assistant", "content": str}
ChatMessage = dict[str, str]


class EmbeddingProvider(ABC):
    """Turns text into vectors. Used identically at index time and query time."""

    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents (indexing time)."""
        raise NotImplementedError

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string (retrieval time)."""
        raise NotImplementedError


class ChatProvider(ABC):
    """Generates a streamed chat completion from a list of messages."""

    @abstractmethod
    def generate(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.3,
        options: dict | None = None,
        response_format: dict | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream response text chunks for the given messages.

        ``options`` carries extra generation parameters (e.g. ``top_p``,
        ``num_predict``, ``think``); providers ignore any they don't support.
        ``response_format`` is an optional JSON schema for constrained decoding
        (Ollama's ``format``); providers without native support fall back to
        prompt-only structure.
        """
        raise NotImplementedError
