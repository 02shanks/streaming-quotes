"""The single place that branches on `config.backend`.

Everything else in the codebase (indexer, retriever, llm_client) depends
only on `EmbeddingProvider` / `ChatProvider`. Adding a third backend later
means adding one more `elif` here — no other file changes.
"""

from src.config import AppConfig
from src.providers.base import ChatProvider, EmbeddingProvider


def get_embedding_provider(config: AppConfig) -> EmbeddingProvider:
    if config.backend == "ollama":
        from src.providers.ollama_provider import OllamaEmbeddingProvider

        return OllamaEmbeddingProvider(
            base_url=config.ollama.base_url,
            model=config.ollama.embed_model,
            timeout=config.ollama.request_timeout,
        )

    if config.backend == "huggingface":
        from src.providers.huggingface_provider import HuggingFaceEmbeddingProvider

        return HuggingFaceEmbeddingProvider(
            model_name=config.huggingface.embed_model,
            device=config.huggingface.device,
            trust_remote_code=config.huggingface.trust_remote_code,
            hf_token=config.huggingface.hf_token,
        )

    raise ValueError(f"Unsupported backend: {config.backend!r}")


def get_chat_provider(config: AppConfig) -> ChatProvider:
    if config.backend == "ollama":
        from src.providers.ollama_provider import OllamaChatProvider

        return OllamaChatProvider(
            base_url=config.ollama.base_url,
            model=config.ollama.chat_model,
            timeout=config.ollama.request_timeout,
            keep_alive=config.ollama.keep_alive,
        )

    if config.backend == "huggingface":
        from src.providers.huggingface_provider import HuggingFaceChatProvider

        return HuggingFaceChatProvider(
            model_name=config.huggingface.chat_model,
            device=config.huggingface.device,
            max_new_tokens=config.huggingface.max_new_tokens,
            hf_token=config.huggingface.hf_token,
        )

    raise ValueError(f"Unsupported backend: {config.backend!r}")
