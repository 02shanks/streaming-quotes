"""Tests for src.providers.huggingface_provider.

`torch`/`transformers` are optional, heavy dependencies. We fake them via
`sys.modules` injection so this suite runs correctly whether or not they are
actually installed, while still exercising all of our own orchestration
logic (caching, mean-pooling math, thread bridging for streaming, etc.)
against controllable mock objects.
"""

import sys
import types
from unittest.mock import MagicMock

import pytest


class _FakeTensor:
    """Minimal stand-in for a torch.Tensor supporting the ops we use."""

    def __init__(self, value):
        self.value = value

    def to(self, *_args, **_kwargs):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.value

    def unsqueeze(self, _dim):
        return self

    def expand(self, _size):
        return self

    def size(self):
        return self.value

    def sum(self, dim=None):
        return self

    def float(self):
        return self


@pytest.fixture
def fake_torch_transformers(monkeypatch):
    """Install fake `torch` and `transformers` modules into sys.modules."""
    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = MagicMock()
    fake_torch.no_grad.return_value.__enter__ = MagicMock(return_value=None)
    fake_torch.no_grad.return_value.__exit__ = MagicMock(return_value=False)
    fake_torch.float32 = "float32"
    fake_torch.clamp = MagicMock(side_effect=lambda x, min=None: x)
    fake_torch.sum = MagicMock(side_effect=lambda x, dim=None: x)

    fake_nn = types.ModuleType("torch.nn")
    fake_functional = types.ModuleType("torch.nn.functional")
    fake_functional.normalize = MagicMock(side_effect=lambda x, p=2, dim=1: x)
    fake_nn.functional = fake_functional
    fake_torch.nn = fake_nn

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = MagicMock()
    fake_transformers.AutoModel = MagicMock()
    fake_transformers.AutoModelForCausalLM = MagicMock()
    fake_transformers.TextIteratorStreamer = MagicMock()

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_functional)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    return fake_torch, fake_transformers


@pytest.fixture(autouse=True)
def _clear_model_cache():
    """`_MODEL_CACHE` is module-level global state — reset between tests."""
    from src.providers import huggingface_provider

    huggingface_provider._MODEL_CACHE.clear()
    yield
    huggingface_provider._MODEL_CACHE.clear()


class TestRequireHfDeps:
    def test_missing_deps_raise_clear_error(self, monkeypatch):
        monkeypatch.delitem(sys.modules, "torch", raising=False)
        monkeypatch.delitem(sys.modules, "transformers", raising=False)

        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name in ("torch", "transformers"):
                raise ImportError(f"No module named {name!r}")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        from src.providers.huggingface_provider import (
            HuggingFaceUnavailableError,
            _require_hf_deps,
        )

        with pytest.raises(HuggingFaceUnavailableError, match="uv sync --extra huggingface"):
            _require_hf_deps()

    def test_available_deps_return_modules(self, fake_torch_transformers):
        from src.providers.huggingface_provider import _require_hf_deps

        torch, transformers = _require_hf_deps()
        assert torch is fake_torch_transformers[0]
        assert transformers is fake_torch_transformers[1]


class TestHuggingFaceEmbeddingProvider:
    async def test_embed_texts_uses_document_prefix(self, fake_torch_transformers):
        from src.providers.huggingface_provider import HuggingFaceEmbeddingProvider

        provider = HuggingFaceEmbeddingProvider(model_name="fake/embed-model")
        captured = {}

        def fake_embed_sync(self_, texts):
            captured["texts"] = texts
            return [[0.1, 0.2] for _ in texts]

        provider._embed_sync = types.MethodType(fake_embed_sync, provider)
        result = await provider.embed_texts(["hello", "world"])

        assert captured["texts"] == ["search_document: hello", "search_document: world"]
        assert result == [[0.1, 0.2], [0.1, 0.2]]

    async def test_embed_query_uses_query_prefix(self, fake_torch_transformers):
        from src.providers.huggingface_provider import HuggingFaceEmbeddingProvider

        provider = HuggingFaceEmbeddingProvider(model_name="fake/embed-model")
        captured = {}

        def fake_embed_sync(self_, texts):
            captured["texts"] = texts
            return [[0.5, 0.6]]

        provider._embed_sync = types.MethodType(fake_embed_sync, provider)
        result = await provider.embed_query("what's up")

        assert captured["texts"] == ["search_query: what's up"]
        assert result == [0.5, 0.6]

    async def test_embed_texts_empty_short_circuits(self, fake_torch_transformers):
        from src.providers.huggingface_provider import HuggingFaceEmbeddingProvider

        provider = HuggingFaceEmbeddingProvider(model_name="fake/embed-model")
        result = await provider.embed_texts([])
        assert result == []

    def test_load_caches_model_across_instances(self, fake_torch_transformers):
        from src.providers.huggingface_provider import (
            HuggingFaceEmbeddingProvider,
            _MODEL_CACHE,
        )

        _, fake_transformers = fake_torch_transformers
        fake_transformers.AutoTokenizer.from_pretrained.return_value = MagicMock()
        fake_model = MagicMock()
        fake_transformers.AutoModel.from_pretrained.return_value = fake_model

        provider1 = HuggingFaceEmbeddingProvider(model_name="fake/embed-model")
        provider2 = HuggingFaceEmbeddingProvider(model_name="fake/embed-model")

        provider1._load()
        provider2._load()

        # from_pretrained should only be invoked once thanks to the cache.
        assert fake_transformers.AutoModel.from_pretrained.call_count == 1
        assert len(_MODEL_CACHE) == 1


class TestHuggingFaceChatProvider:
    async def test_generate_streams_chunks_from_streamer(self, fake_torch_transformers):
        from src.providers.huggingface_provider import HuggingFaceChatProvider

        _, fake_transformers = fake_torch_transformers
        fake_transformers.AutoTokenizer.from_pretrained.return_value = MagicMock()
        fake_transformers.AutoModelForCausalLM.from_pretrained.return_value = MagicMock()

        # TextIteratorStreamer() must be iterable and yield our fake chunks.
        fake_transformers.TextIteratorStreamer.return_value = iter(["Hel", "lo", " world"])

        provider = HuggingFaceChatProvider(model_name="fake/chat-model")
        # Avoid actually spinning a generate() thread against fake tensors.
        provider._generate_in_thread = MagicMock()

        chunks = [
            c
            async for c in provider.generate(
                [{"role": "user", "content": "hi"}], temperature=0.5
            )
        ]

        assert chunks == ["Hel", "lo", " world"]

    async def test_generate_skips_empty_chunks(self, fake_torch_transformers):
        from src.providers.huggingface_provider import HuggingFaceChatProvider

        _, fake_transformers = fake_torch_transformers
        fake_transformers.AutoTokenizer.from_pretrained.return_value = MagicMock()
        fake_transformers.AutoModelForCausalLM.from_pretrained.return_value = MagicMock()
        fake_transformers.TextIteratorStreamer.return_value = iter(["", "data", ""])

        provider = HuggingFaceChatProvider(model_name="fake/chat-model")
        provider._generate_in_thread = MagicMock()

        chunks = [
            c async for c in provider.generate([{"role": "user", "content": "hi"}])
        ]
        assert chunks == ["data"]

    def test_load_caches_model_across_instances(self, fake_torch_transformers):
        from src.providers.huggingface_provider import (
            HuggingFaceChatProvider,
            _MODEL_CACHE,
        )

        _, fake_transformers = fake_torch_transformers
        fake_transformers.AutoTokenizer.from_pretrained.return_value = MagicMock()
        fake_transformers.AutoModelForCausalLM.from_pretrained.return_value = MagicMock()

        provider1 = HuggingFaceChatProvider(model_name="fake/chat-model")
        provider2 = HuggingFaceChatProvider(model_name="fake/chat-model")

        provider1._load()
        provider2._load()

        assert fake_transformers.AutoModelForCausalLM.from_pretrained.call_count == 1
        assert len(_MODEL_CACHE) == 1
