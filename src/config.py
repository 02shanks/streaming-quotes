"""Central configuration, loaded from ``config.yaml``.

`config.yaml` is the single source of truth for the whole system: backend,
models, generation hyper-parameters, the retrieval pipeline, session policy,
logging, and the HTTP server. Switching backends or tuning any knob is a
config edit, never a code edit.

Precedence (lowest -> highest):
    dataclass defaults  <  config.yaml  <  environment variables  <  CLI flags

Only *secrets* (currently just ``HF_TOKEN``) are read from the environment
rather than the file. A small ``ENV_OVERRIDES`` map lets any field still be
overridden by an environment variable, which keeps 12-factor deployments and
the existing test-suite's monkeypatching working.

`src/providers/factory.py` remains the only place that branches on ``backend``.
"""

import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional, Union

import yaml

SUPPORTED_BACKENDS = ("ollama", "huggingface")
SUPPORTED_RAG_MODES = ("dense", "hybrid", "hybrid_rerank")
SUPPORTED_STREAMING_METHODS = ("segmented", "citation_first", "markdown")
SUPPORTED_CITATION_STYLES = ("inline", "references")
SUPPORTED_CONTEXTUALIZE = ("rewrite", "prepend", "none")

# Where to look for the config file if the caller doesn't pass one. The repo
# root is the parent of this file's parent (src/ -> repo root).
_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = _REPO_ROOT / "config.yaml"


# ---------------------------------------------------------------------------
# Nested config sections
# ---------------------------------------------------------------------------


@dataclass
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    chat_model: str = "gemma3n:e4b"
    embed_model: str = "nomic-embed-text"
    request_timeout: float = 180.0
    keep_alive: str = "30m"
    num_parallel: int = 2


@dataclass
class HuggingFaceConfig:
    chat_model: str = "google/gemma-3-4b-it"
    embed_model: str = "nomic-ai/nomic-embed-text-v1.5"
    device: str = "cpu"
    max_new_tokens: int = 512
    trust_remote_code: bool = True
    # Secret — populated from the environment in load_config(), never the file.
    hf_token: str | None = None


@dataclass
class GenerationConfig:
    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 800
    think: bool = False
    # segmented | citation_first | markdown
    streaming_method: str = "segmented"
    # How citations are rendered:
    #   inline     -> [record_id] markers + `> "quote" — id` under each claim
    #                 (the PROBLEM_STATEMENT format; default)
    #   references -> compact `↳ S1✓` handles + a trailing References section
    citation_style: str = "inline"


@dataclass
class RerankConfig:
    enabled: bool = False
    model: str = "BAAI/bge-reranker-base"
    device: str = "cpu"
    top_n: int = 20


@dataclass
class ContextualizeConfig:
    enabled: bool = True
    method: str = "prepend"


@dataclass
class RagConfig:
    mode: str = "hybrid"
    top_k: int = 5
    candidate_k: int = 30
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    rerank: RerankConfig = field(default_factory=RerankConfig)
    contextualize: ContextualizeConfig = field(default_factory=ContextualizeConfig)


@dataclass
class SessionConfig:
    max_turns_in_window: int = 6
    summarize_after_turns: int = 10
    max_history_tokens: int = 1500
    ttl_seconds: int = 1800


@dataclass
class LoggingConfig:
    enabled: bool = True
    dir: str = "logs"
    level: str = "INFO"
    console: bool = True


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass
class AppConfig:
    """Top-level configuration. ``backend`` is the single switch that matters."""

    backend: str = "ollama"
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    huggingface: HuggingFaceConfig = field(default_factory=HuggingFaceConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    rag: RagConfig = field(default_factory=RagConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    # Backwards-compatible convenience accessors (v1 code / tests used these).
    # Write-through setters keep older call sites that assign these working.
    @property
    def temperature(self) -> float:
        return self.generation.temperature

    @temperature.setter
    def temperature(self, value: float) -> None:
        self.generation.temperature = value

    @property
    def top_k(self) -> int:
        return self.rag.top_k

    @top_k.setter
    def top_k(self, value: int) -> None:
        self.rag.top_k = value

    def validate(self) -> "AppConfig":
        if self.backend not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported backend={self.backend!r}. "
                f"Supported: {', '.join(SUPPORTED_BACKENDS)}"
            )
        if self.rag.mode not in SUPPORTED_RAG_MODES:
            raise ValueError(
                f"Unsupported rag.mode={self.rag.mode!r}. "
                f"Supported: {', '.join(SUPPORTED_RAG_MODES)}"
            )
        if self.generation.streaming_method not in SUPPORTED_STREAMING_METHODS:
            raise ValueError(
                f"Unsupported generation.streaming_method="
                f"{self.generation.streaming_method!r}. "
                f"Supported: {', '.join(SUPPORTED_STREAMING_METHODS)}"
            )
        if self.generation.citation_style not in SUPPORTED_CITATION_STYLES:
            raise ValueError(
                f"Unsupported generation.citation_style="
                f"{self.generation.citation_style!r}. "
                f"Supported: {', '.join(SUPPORTED_CITATION_STYLES)}"
            )
        if self.rag.contextualize.method not in SUPPORTED_CONTEXTUALIZE:
            raise ValueError(
                f"Unsupported rag.contextualize.method="
                f"{self.rag.contextualize.method!r}. "
                f"Supported: {', '.join(SUPPORTED_CONTEXTUALIZE)}"
            )
        # hybrid_rerank is just hybrid with the rerank stage switched on — keep
        # the two representations consistent so downstream code can check either.
        if self.rag.mode == "hybrid_rerank":
            self.rag.rerank.enabled = True
        return self


# ---------------------------------------------------------------------------
# Loading: YAML -> dataclass tree, then environment overrides
# ---------------------------------------------------------------------------

# Env var -> dotted config path. Lets deployments and tests override any field
# without editing the file. Values are coerced to the target field's type.
ENV_OVERRIDES: dict[str, str] = {
    "INFERENCE_BACKEND": "backend",
    "OLLAMA_BASE_URL": "ollama.base_url",
    "OLLAMA_CHAT_MODEL": "ollama.chat_model",
    "OLLAMA_EMBED_MODEL": "ollama.embed_model",
    "OLLAMA_TIMEOUT_SECONDS": "ollama.request_timeout",
    "OLLAMA_KEEP_ALIVE": "ollama.keep_alive",
    "HF_CHAT_MODEL": "huggingface.chat_model",
    "HF_EMBED_MODEL": "huggingface.embed_model",
    "HF_DEVICE": "huggingface.device",
    "HF_MAX_NEW_TOKENS": "huggingface.max_new_tokens",
    "HF_TRUST_REMOTE_CODE": "huggingface.trust_remote_code",
    "LLM_TEMPERATURE": "generation.temperature",
    "LLM_MAX_TOKENS": "generation.max_tokens",
    "STREAMING_METHOD": "generation.streaming_method",
    "CITATION_STYLE": "generation.citation_style",
    "RAG_MODE": "rag.mode",
    "TOP_K": "rag.top_k",
    "LOG_DIR": "logging.dir",
    "SERVER_HOST": "server.host",
    "SERVER_PORT": "server.port",
}


def _coerce(value: str, current: Any) -> Any:
    """Coerce a string env value to the type of the existing field value."""
    if isinstance(current, bool):
        return value.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, int) and not isinstance(current, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return value


def _build_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    """Recursively build a dataclass instance from a plain dict, ignoring
    unknown keys and filling absent ones from the dataclass defaults."""
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping for {cls.__name__}, got {type(data).__name__}")
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        raw = data[f.name]
        # Nested dataclass? (annotations are real types here — no `from
        # __future__ import annotations`, so f.type is the class itself.)
        if isinstance(f.type, type) and is_dataclass(f.type):
            kwargs[f.name] = _build_dataclass(f.type, raw)
        else:
            kwargs[f.name] = raw
    return cls(**kwargs)


def _set_by_path(config: AppConfig, dotted: str, value: str) -> None:
    """Set ``config.a.b.c`` from a dotted path, coercing to the current type."""
    parts = dotted.split(".")
    obj: Any = config
    for part in parts[:-1]:
        obj = getattr(obj, part)
    leaf = parts[-1]
    current = getattr(obj, leaf)
    setattr(obj, leaf, _coerce(value, current))


def load_config(path: str | Path | None = None) -> AppConfig:
    """Build and validate an AppConfig from ``config.yaml`` + environment.

    If ``path`` is omitted we look for ``config.yaml`` at the repo root; if the
    file is absent we fall back to dataclass defaults (so the library still
    imports and tests run without a config file present).
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH

    raw: dict[str, Any] = {}
    if config_path.exists():
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if loaded:
            raw = loaded

    config = AppConfig(
        backend=str(raw.get("backend", "ollama")).lower(),
        ollama=_build_dataclass(OllamaConfig, raw.get("ollama")),
        huggingface=_build_dataclass(HuggingFaceConfig, raw.get("huggingface")),
        generation=_build_dataclass(GenerationConfig, raw.get("generation")),
        rag=_build_dataclass(RagConfig, raw.get("rag")),
        session=_build_dataclass(SessionConfig, raw.get("session")),
        logging=_build_dataclass(LoggingConfig, raw.get("logging")),
        server=_build_dataclass(ServerConfig, raw.get("server")),
    )

    # Environment overrides (skip empty/unset).
    for env_name, dotted in ENV_OVERRIDES.items():
        val = os.getenv(env_name)
        if val not in (None, ""):
            _set_by_path(config, dotted, val)
    config.backend = config.backend.lower()

    # Secrets: environment only.
    config.huggingface.hf_token = os.getenv("HF_TOKEN") or None

    return config.validate()
