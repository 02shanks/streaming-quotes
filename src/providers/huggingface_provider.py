"""HuggingFace Transformers-backed providers (fallback backend).

`torch` and `transformers` are optional dependencies (see the
`huggingface` extra in pyproject.toml) — they are only imported when this
module is actually used, so the default (Ollama) install stays lightweight.
Models are cached at module level so repeated queries in the same process
don't reload multi-GB weights from disk every time.

Streaming is implemented with `TextIteratorStreamer`, which HuggingFace runs
on a background thread; we bridge that onto an asyncio-friendly generator
with a thread-safe queue so the rest of the pipeline sees the same
`AsyncGenerator[str, None]` interface as the Ollama provider.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncGenerator
from typing import Any

from src.providers.base import ChatMessage, ChatProvider, EmbeddingProvider

_MODEL_CACHE: dict[str, Any] = {}


class HuggingFaceUnavailableError(RuntimeError):
    """Raised when `torch`/`transformers` aren't installed."""


def _require_hf_deps() -> tuple[Any, Any]:
    """Import torch + transformers lazily, with a clear error if missing."""
    try:
        import torch
        import transformers
    except ImportError as exc:
        raise HuggingFaceUnavailableError(
            "The HuggingFace backend requires `torch` and `transformers`. "
            "Install them with: uv sync --extra huggingface"
        ) from exc
    return torch, transformers


def _mean_pool(last_hidden_state, attention_mask, torch):
    """Mean-pool token embeddings, masking out padding tokens."""
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


class HuggingFaceEmbeddingProvider(EmbeddingProvider):
    """Embeds text locally using a HuggingFace encoder model (e.g. nomic-embed-text)."""

    def __init__(
        self,
        model_name: str = "nomic-ai/nomic-embed-text-v1.5",
        device: str = "cpu",
        trust_remote_code: bool = True,
        hf_token: str | None = None,
        max_length: int = 8192,
    ):
        self.model_name = model_name
        self.device = device
        self.trust_remote_code = trust_remote_code
        self.hf_token = hf_token
        self.max_length = max_length

    def _load(self):
        cache_key = f"embed::{self.model_name}::{self.device}"
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        torch, transformers = _require_hf_deps()
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=self.trust_remote_code, token=self.hf_token
        )
        model = transformers.AutoModel.from_pretrained(
            self.model_name, trust_remote_code=self.trust_remote_code, token=self.hf_token
        )
        model.to(self.device)
        model.eval()

        _MODEL_CACHE[cache_key] = (tokenizer, model)
        return tokenizer, model

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        torch, _ = _require_hf_deps()
        tokenizer, model = self._load()

        # nomic-embed-text expects task prefixes distinguishing documents from queries.
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = model(**inputs)
            pooled = _mean_pool(outputs.last_hidden_state, inputs["attention_mask"], torch)
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)

        return normalized.cpu().tolist()

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        prefixed = [f"search_document: {t}" for t in texts]
        return await asyncio.to_thread(self._embed_sync, prefixed)

    async def embed_query(self, query: str) -> list[float]:
        prefixed = f"search_query: {query}"
        result = await asyncio.to_thread(self._embed_sync, [prefixed])
        return result[0]


class HuggingFaceChatProvider(ChatProvider):
    """Streams chat completions locally using a HuggingFace causal LM (e.g. Gemma 3)."""

    def __init__(
        self,
        model_name: str = "google/gemma-3-4b-it",
        device: str = "cpu",
        max_new_tokens: int = 512,
        hf_token: str | None = None,
    ):
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.hf_token = hf_token

    def _load(self):
        cache_key = f"chat::{self.model_name}::{self.device}"
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        torch, transformers = _require_hf_deps()
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.model_name, token=self.hf_token
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(
            self.model_name,
            token=self.hf_token,
            torch_dtype=torch.float32 if self.device == "cpu" else "auto",
        )
        model.to(self.device)
        model.eval()

        _MODEL_CACHE[cache_key] = (tokenizer, model)
        return tokenizer, model

    def _generate_in_thread(
        self,
        messages: list[ChatMessage],
        temperature: float,
        streamer,
    ) -> None:
        """Runs model.generate() on a background thread, feeding `streamer`."""
        torch, _ = _require_hf_deps()
        tokenizer, model = self._load()

        prompt_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.device)

        generation_kwargs = dict(
            input_ids=prompt_ids,
            max_new_tokens=self.max_new_tokens,
            temperature=max(temperature, 1e-4),
            do_sample=temperature > 0,
            streamer=streamer,
        )

        with torch.no_grad():
            model.generate(**generation_kwargs)

    async def generate(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.3,
        options: dict | None = None,
        response_format: dict | None = None,
    ) -> AsyncGenerator[str, None]:
        # HuggingFace has no native constrained-decoding hook here, so
        # ``response_format`` is advisory only — structure is elicited via the
        # prompt. ``options`` may override ``num_predict``/``max_new_tokens``.
        _, transformers = _require_hf_deps()
        tokenizer, _ = self._load()
        if options and options.get("num_predict"):
            self.max_new_tokens = int(options["num_predict"])

        streamer = transformers.TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        loop = asyncio.get_event_loop()
        thread = threading.Thread(
            target=self._generate_in_thread,
            args=(messages, temperature, streamer),
            daemon=True,
        )
        thread.start()

        # TextIteratorStreamer is a plain (blocking) iterator; pull it off the
        # event loop in a thread so we don't block other coroutines.
        def _next_chunk(it):
            try:
                return next(it)
            except StopIteration:
                return None

        it = iter(streamer)
        while True:
            chunk = await loop.run_in_executor(None, _next_chunk, it)
            if chunk is None:
                break
            if chunk:
                yield chunk

        await asyncio.to_thread(thread.join)
