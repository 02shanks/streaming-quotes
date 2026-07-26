"""Tests for src.config — config.yaml loading, env overrides, and validation.

config.yaml is the single source of truth. To keep these tests hermetic (not
coupled to the repo's own config.yaml), they load from temp files via
``load_config(path=...)`` and construct ``AppConfig()`` directly for defaults.
"""

import textwrap

import pytest

from src.config import (
    AppConfig,
    GenerationConfig,
    OllamaConfig,
    RagConfig,
    load_config,
)


def _write(tmp_path, body: str):
    p = tmp_path / "config.yaml"
    p.write_text(textwrap.dedent(body), encoding="utf-8")
    return p


class TestDataclassDefaults:
    def test_default_backend_is_ollama(self):
        assert AppConfig().backend == "ollama"

    def test_default_ollama_settings(self):
        o = OllamaConfig()
        assert o.base_url == "http://localhost:11434"
        assert o.chat_model == "gemma3n:e4b"
        assert o.embed_model == "nomic-embed-text"

    def test_default_rag_and_generation(self):
        assert RagConfig().mode == "hybrid"
        assert RagConfig().rrf_k == 60
        assert GenerationConfig().streaming_method == "segmented"

    def test_backwards_compat_accessors(self):
        c = AppConfig()
        assert c.temperature == c.generation.temperature
        assert c.top_k == c.rag.top_k


class TestYamlLoading:
    def test_loads_nested_sections(self, tmp_path):
        path = _write(
            tmp_path,
            """
            backend: ollama
            ollama:
              chat_model: gemma3:4b
              embed_model: bge-m3
            rag:
              mode: dense
              top_k: 8
              rerank:
                enabled: true
                top_n: 15
              contextualize:
                method: rewrite
            generation:
              temperature: 0.5
              streaming_method: markdown
            """,
        )
        c = load_config(path)
        assert c.ollama.chat_model == "gemma3:4b"
        assert c.ollama.embed_model == "bge-m3"
        assert c.rag.mode == "dense"
        assert c.rag.top_k == 8
        assert c.rag.rerank.enabled is True
        assert c.rag.rerank.top_n == 15
        assert c.rag.contextualize.method == "rewrite"
        assert c.generation.temperature == 0.5
        assert c.generation.streaming_method == "markdown"

    def test_missing_file_falls_back_to_defaults(self, tmp_path):
        c = load_config(tmp_path / "nope.yaml")
        assert c.ollama.chat_model == "gemma3n:e4b"

    def test_unknown_keys_ignored(self, tmp_path):
        path = _write(tmp_path, "backend: ollama\nmystery: 42\nollama:\n  bogus: x\n")
        c = load_config(path)
        assert c.backend == "ollama"

    def test_hybrid_rerank_mode_sets_rerank_enabled(self, tmp_path):
        path = _write(tmp_path, "rag:\n  mode: hybrid_rerank\n")
        c = load_config(path)
        assert c.rag.rerank.enabled is True


class TestEnvOverrides:
    def test_backend_override(self, tmp_path, monkeypatch):
        path = _write(tmp_path, "backend: ollama\n")
        monkeypatch.setenv("INFERENCE_BACKEND", "huggingface")
        assert load_config(path).backend == "huggingface"

    def test_backend_case_insensitive(self, tmp_path, monkeypatch):
        path = _write(tmp_path, "backend: ollama\n")
        monkeypatch.setenv("INFERENCE_BACKEND", "OLLAMA")
        assert load_config(path).backend == "ollama"

    def test_typed_coercion(self, tmp_path, monkeypatch):
        path = _write(tmp_path, "rag:\n  top_k: 5\n")
        monkeypatch.setenv("LLM_TEMPERATURE", "0.9")
        monkeypatch.setenv("TOP_K", "10")
        c = load_config(path)
        assert c.temperature == 0.9
        assert c.top_k == 10 and isinstance(c.top_k, int)

    def test_hf_token_read_from_env_only(self, tmp_path, monkeypatch):
        path = _write(tmp_path, "backend: huggingface\n")
        monkeypatch.setenv("HF_TOKEN", "secret-123")
        assert load_config(path).huggingface.hf_token == "secret-123"


class TestValidation:
    def test_invalid_backend_raises(self, tmp_path):
        path = _write(tmp_path, "backend: not-a-backend\n")
        with pytest.raises(ValueError, match="Unsupported backend"):
            load_config(path)

    def test_invalid_rag_mode_raises(self, tmp_path):
        path = _write(tmp_path, "rag:\n  mode: magic\n")
        with pytest.raises(ValueError, match="rag.mode"):
            load_config(path)

    def test_invalid_streaming_method_raises(self, tmp_path):
        path = _write(tmp_path, "generation:\n  streaming_method: telepathy\n")
        with pytest.raises(ValueError, match="streaming_method"):
            load_config(path)

    def test_valid_backends_do_not_raise(self):
        for backend in ("ollama", "huggingface"):
            AppConfig(backend=backend).validate()
