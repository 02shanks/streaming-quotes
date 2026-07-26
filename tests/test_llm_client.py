"""Tests for src.llm_client — inject a mock ChatProvider, no real network/model calls."""

import json
from unittest.mock import MagicMock, patch

from src.config import AppConfig
from src.llm_client import RAGLLMClient
from src.models import RAGResponse


def _config(method="segmented", style="inline"):
    c = AppConfig(backend="ollama")
    c.generation.streaming_method = method
    c.generation.citation_style = style
    return c


def _make_client(chat_provider=None, method="segmented", temperature=None, style="inline"):
    return RAGLLMClient(
        chat_provider=chat_provider or MagicMock(),
        config=_config(method, style),
        temperature=temperature,
    )


def _provider_yielding(text: str, chunk=6):
    """A fake ChatProvider that streams `text` in fixed-size chunks."""
    captured = {}

    async def generate(messages, temperature=0.3, options=None, response_format=None):
        captured["messages"] = messages
        captured["temperature"] = temperature
        captured["options"] = options
        captured["response_format"] = response_format
        for i in range(0, len(text), chunk):
            yield text[i : i + chunk]

    provider = MagicMock()
    provider.generate = generate
    return provider, captured


class TestBuildPrompt:
    def test_includes_verbatim_and_summary(self, sample_search_results):
        client = _make_client()
        prompt = client._build_prompt("why crashes?", sample_search_results)
        assert "Every time I upload a photo the app just crashes" in prompt
        assert "The app crashes on photo upload." in prompt

    def test_includes_ids_source_language_and_question(self, sample_search_results):
        client = _make_client()
        prompt = client._build_prompt("why crashes?", sample_search_results)
        assert "record-001" in prompt and "record-002" in prompt
        assert "zendesk" in prompt and "playstore" in prompt
        assert "why crashes?" in prompt

    def test_includes_history_when_provided(self, sample_search_results):
        client = _make_client()
        prompt = client._build_prompt("and pricing?", sample_search_results, history_text="U: hi\nA: hello")
        assert "Conversation so far" in prompt
        assert "hello" in prompt


class TestSystemPrompts:
    def test_markdown_system_prompt_constant(self):
        from src.llm_client import SYSTEM_PROMPT

        assert "[feedback_record_id]" in SYSTEM_PROMPT
        assert "NEVER invent" in SYSTEM_PROMPT
        assert "not append" in SYSTEM_PROMPT.lower()

    def test_segmented_selected_by_config(self):
        client = _make_client(method="segmented")
        assert "JSON object" in client._system_prompt()

    def test_markdown_selected_by_config(self):
        client = _make_client(method="markdown")
        assert "[feedback_record_id]" in client._system_prompt()


class TestSegmentedStreaming:
    def _answer_json(self):
        return json.dumps(
            {
                "response_type": "answer",
                "segments": [
                    {"text": "Users report crashes.", "citations": [{"id": "record-001", "quote": "the app just crashes"}]},
                    {"text": "Logins are slow.", "citations": [{"id": "record-002", "quote": "takes forever to load"}]},
                ],
                "message": "",
            }
        )

    async def test_streams_segments_inline_default(self, sample_search_results):
        """Default style = PROBLEM_STATEMENT format: [id] markers + blockquotes."""
        provider, captured = _provider_yielding(self._answer_json(), chunk=8)
        client = _make_client(chat_provider=provider, method="segmented", style="inline")
        result = RAGResponse()
        chunks = [c async for c in client.generate_answer("q", sample_search_results, result=result)]
        answer = "".join(chunks)

        assert "Users report crashes. [record-001]" in answer
        assert "Logins are slow. [record-002]" in answer
        assert '> "the app just crashes" — record-001' in answer
        # inline style has no trailing References section and no S-handles
        assert "References" not in answer
        # structured result captured
        assert result.response_type == "answer"
        assert len(result.segments) == 2
        assert result.segments[0].citations[0].verified_quote
        # constrained decoding requested
        assert captured["response_format"] is not None

    async def test_streams_segments_references_style(self, sample_search_results):
        provider, _ = _provider_yielding(self._answer_json(), chunk=8)
        client = _make_client(chat_provider=provider, method="segmented", style="references")
        answer = "".join([c async for c in client.generate_answer("q", sample_search_results)])

        assert "Users report crashes." in answer
        assert "References" in answer
        assert "S1" in answer and "S2" in answer
        assert "record-001" in answer and "record-002" in answer

    async def test_hallucinated_id_dropped(self, sample_search_results):
        bad = json.dumps(
            {
                "response_type": "answer",
                "segments": [
                    {"text": "Claim.", "citations": [{"id": "ghost-999", "quote": "nope"}]}
                ],
                "message": "",
            }
        )
        provider, _ = _provider_yielding(bad, chunk=5)
        client = _make_client(chat_provider=provider, method="segmented")
        result = RAGResponse()
        [c async for c in client.generate_answer("q", sample_search_results, result=result)]
        assert result.segments[0].citations == []

    async def test_no_answer_streams_message(self, sample_search_results):
        payload = json.dumps(
            {"response_type": "no_answer", "segments": [], "message": "The feedback does not cover that."}
        )
        provider, _ = _provider_yielding(payload, chunk=7)
        client = _make_client(chat_provider=provider, method="segmented")
        result = RAGResponse()
        chunks = [c async for c in client.generate_answer("q", sample_search_results, result=result)]
        assert "does not cover" in "".join(chunks)
        assert result.response_type == "no_answer"


class TestCitationFirstStreaming:
    def _answer_json(self):
        # Note the key order: citations BEFORE text.
        return (
            '{"response_type":"answer","segments":['
            '{"citations":[{"id":"record-001","quote":"the app just crashes"}],'
            '"text":"Users report crashes."}],"message":""}'
        )

    async def test_uses_citation_first_schema_and_prompt(self, sample_search_results):
        provider, captured = _provider_yielding(self._answer_json(), chunk=7)
        client = _make_client(chat_provider=provider, method="citation_first")
        [c async for c in client.generate_answer("q", sample_search_results)]

        # schema key order drives the model's emission order
        seg_props = captured["response_format"]["properties"]["segments"]["items"]["properties"]
        assert list(seg_props) == ["citations", "text"]
        # and the matching system prompt is used
        assert "citations" in captured["messages"][0]["content"].lower()

    async def test_renders_same_inline_output_as_segmented(self, sample_search_results):
        provider, _ = _provider_yielding(self._answer_json(), chunk=6)
        client = _make_client(chat_provider=provider, method="citation_first")
        result = RAGResponse()
        answer = "".join(
            [c async for c in client.generate_answer("q", sample_search_results, result=result)]
        )
        assert "Users report crashes. [record-001]" in answer
        assert '> "the app just crashes" — record-001' in answer
        assert result.segments[0].citations[0].verified_quote

    async def test_fully_hallucinated_claim_is_suppressed_before_prose(
        self, sample_search_results
    ):
        """citation_first's structural advantage: ids arrive first, so a claim
        with no valid citation is never shown at all."""
        bad = (
            '{"response_type":"answer","segments":['
            '{"citations":[{"id":"ghost-999","quote":"nope"}],"text":"Fabricated claim."}],'
            '"message":""}'
        )
        provider, _ = _provider_yielding(bad, chunk=5)
        client = _make_client(chat_provider=provider, method="citation_first")
        result = RAGResponse()
        answer = "".join(
            [c async for c in client.generate_answer("q", sample_search_results, result=result)]
        )
        assert "ghost-999" not in answer
        assert "Fabricated claim." not in answer, "ungrounded claim must be suppressed"
        assert result.segments[0].citations == []

    async def test_partially_valid_claim_is_kept(self, sample_search_results):
        """One good citation is enough — the claim is grounded."""
        mixed = (
            '{"response_type":"answer","segments":['
            '{"citations":[{"id":"ghost-999","quote":"nope"},'
            '{"id":"record-001","quote":"the app just crashes"}],'
            '"text":"Users report crashes."}],"message":""}'
        )
        provider, _ = _provider_yielding(mixed, chunk=6)
        client = _make_client(chat_provider=provider, method="citation_first")
        answer = "".join([c async for c in client.generate_answer("q", sample_search_results)])
        assert "Users report crashes." in answer
        assert "[record-001]" in answer
        assert "ghost-999" not in answer

    async def test_suppression_does_not_apply_to_segmented(self, sample_search_results):
        """In `segmented` the prose streams before ids are known, so it cannot
        (and must not) suppress — the reference line is simply omitted."""
        bad = (
            '{"response_type":"answer","segments":['
            '{"text":"Claim.","citations":[{"id":"ghost-999","quote":"nope"}]}],"message":""}'
        )
        provider, _ = _provider_yielding(bad, chunk=5)
        client = _make_client(chat_provider=provider, method="segmented")
        answer = "".join([c async for c in client.generate_answer("q", sample_search_results)])
        assert "Claim." in answer
        assert "ghost-999" not in answer


class TestMarkdownStreaming:
    async def test_streams_raw_and_extracts_citations(self, sample_search_results):
        md = 'Users report crashes [record-001].\n> "the app just crashes" — record-001'
        provider, captured = _provider_yielding(md, chunk=9)
        client = _make_client(chat_provider=provider, method="markdown")
        result = RAGResponse()
        chunks = [c async for c in client.generate_answer("q", sample_search_results, result=result)]
        assert "".join(chunks) == md
        assert result.segments[0].citations[0].id == "record-001"
        # markdown method does NOT request constrained decoding
        assert captured["response_format"] is None


class TestGenerationParams:
    async def test_uses_config_temperature_and_options(self, sample_search_results):
        provider, captured = _provider_yielding(
            json.dumps({"response_type": "answer", "segments": [], "message": ""})
        )
        config = _config("segmented")
        config.temperature = 0.42
        config.generation.max_tokens = 321
        client = RAGLLMClient(chat_provider=provider, config=config)
        [c async for c in client.generate_answer("q", sample_search_results)]
        assert captured["temperature"] == 0.42
        assert captured["options"]["num_predict"] == 321
        assert captured["options"]["think"] is False

    async def test_default_chat_provider_built_from_config(self):
        with patch("src.llm_client.get_chat_provider") as mock_factory:
            mock_factory.return_value = MagicMock()
            RAGLLMClient(config=AppConfig(backend="ollama"))
            mock_factory.assert_called_once()
