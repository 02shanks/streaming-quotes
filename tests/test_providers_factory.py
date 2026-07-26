"""Tests for src.providers.factory — the single backend-selection switch point."""

import pytest

from src.config import AppConfig
from src.providers.factory import get_chat_provider, get_embedding_provider


class TestGetEmbeddingProvider:
    def test_ollama_backend_returns_ollama_provider(self):
        from src.providers.ollama_provider import OllamaEmbeddingProvider

        config = AppConfig(backend="ollama")
        provider = get_embedding_provider(config)
        assert isinstance(provider, OllamaEmbeddingProvider)
        assert provider.model == config.ollama.embed_model
        assert provider.base_url == config.ollama.base_url

    def test_huggingface_backend_returns_hf_provider(self):
        from src.providers.huggingface_provider import HuggingFaceEmbeddingProvider

        config = AppConfig(backend="huggingface")
        provider = get_embedding_provider(config)
        assert isinstance(provider, HuggingFaceEmbeddingProvider)
        assert provider.model_name == config.huggingface.embed_model

    def test_unsupported_backend_raises(self):
        config = AppConfig(backend="ollama")
        config.backend = "carrier-pigeon"  # bypass validate() to hit the factory's guard
        with pytest.raises(ValueError, match="Unsupported backend"):
            get_embedding_provider(config)


class TestGetChatProvider:
    def test_ollama_backend_returns_ollama_provider(self):
        from src.providers.ollama_provider import OllamaChatProvider

        config = AppConfig(backend="ollama")
        provider = get_chat_provider(config)
        assert isinstance(provider, OllamaChatProvider)
        assert provider.model == config.ollama.chat_model

    def test_huggingface_backend_returns_hf_provider(self):
        from src.providers.huggingface_provider import HuggingFaceChatProvider

        config = AppConfig(backend="huggingface")
        provider = get_chat_provider(config)
        assert isinstance(provider, HuggingFaceChatProvider)
        assert provider.model_name == config.huggingface.chat_model

    def test_unsupported_backend_raises(self):
        config = AppConfig(backend="ollama")
        config.backend = "carrier-pigeon"
        with pytest.raises(ValueError, match="Unsupported backend"):
            get_chat_provider(config)
