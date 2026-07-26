"""Provider-agnostic LLM client: builds the prompt, streams the answer, and
validates citations inline.

Two streaming methods are supported (chosen via ``config.generation.streaming_method``):

- ``segmented`` (default): the model returns a single JSON object (constrained
  by ``SEGMENT_SCHEMA`` via Ollama's ``format``) whose ``segments`` carry one
  claim + its citations each. ``SegmentStreamParser`` extracts each segment the
  moment it closes so prose streams immediately (TTFT ≈ raw model TTFT), and
  each segment's citations are validated inline (id must be retrieved, quote
  must be verbatim). Hallucinated ids are dropped before the user sees them.
- ``markdown``: free-form prose with ``[id]`` markers and ``> "quote" — id``
  blockquotes (the v1 behaviour), streamed unmodified; citations are extracted
  post-hoc for the structured record.

This class holds no per-request mutable state (only immutable config/provider),
so a single instance is safe to share across concurrent sessions. Structured
output is returned via a caller-provided ``result`` sink (a fresh RAGResponse
per request), never stored on ``self``.
"""

from collections.abc import AsyncGenerator

from src.config import AppConfig, load_config
from src.models import RAGResponse, SearchResult
from src.prompts import (
    QUERY_REWRITE,
    SUMMARIZE_HISTORY,
    SYSTEM_CITATION_FIRST,
    SYSTEM_MARKDOWN,
    SYSTEM_SEGMENTED,
    load_prompt,
)
from src.providers.base import ChatProvider
from src.providers.factory import get_chat_provider
from src.streaming import (
    SEGMENT_SCHEMA,
    SEGMENT_SCHEMA_CITATION_FIRST,
    CitationFormatter,
    SegmentStreamParser,
    parse_final,
    parse_markdown,
    validate_citation,
    validate_segment,
)

# Methods that use constrained-JSON segment streaming (vs. free-form markdown).
SEGMENTED_METHODS = ("segmented", "citation_first")

# Back-compat module constant (v1 tests import this); it is the markdown-method
# system prompt, now sourced from prompts/system_markdown.txt.
SYSTEM_PROMPT = load_prompt(SYSTEM_MARKDOWN)


def _format_context(search_results: list[SearchResult]) -> str:
    """Build the numbered context block the model reasons and quotes from.

    Format kept stable (v1-compatible) so downstream parsers/stubs that read
    'Verbatim: "..."' blocks keep working.
    """
    blocks = []
    for i, result in enumerate(search_results, 1):
        blocks.append(
            f"Feedback {i} (feedback_record_id: {result.record_id})\n"
            f"Summary: {result.content}\n"
            f'Verbatim: "{result.record_content}"\n'
            f"Source: {result.record_source} | Language: {result.record_language}"
        )
    return "\n\n".join(blocks)


class RAGLLMClient:
    """Generates streamed, quote-grounded answers from retrieved context."""

    def __init__(
        self,
        chat_provider: ChatProvider | None = None,
        config: AppConfig | None = None,
        temperature: float | None = None,
    ):
        self.config = config or load_config()
        self.chat_provider = chat_provider or get_chat_provider(self.config)
        self.temperature = (
            temperature if temperature is not None else self.config.generation.temperature
        )

    # -- prompt building -------------------------------------------------------

    def _build_prompt(
        self, query: str, search_results: list[SearchResult], history_text: str = ""
    ) -> str:
        """Build the user prompt from optional history, context, and the question."""
        context = _format_context(search_results)
        parts = []
        if history_text:
            parts.append(f"Conversation so far:\n{history_text}\n")
        parts.append(f"Feedback context:\n{context}")
        parts.append(f"Question: {query}")
        parts.append(
            "Answer the question using only the feedback above, following the "
            "citation and quoting rules from your instructions."
        )
        return "\n\n".join(parts)

    def _system_prompt(self) -> str:
        method = self.config.generation.streaming_method
        if method == "segmented":
            return load_prompt(SYSTEM_SEGMENTED)
        if method == "citation_first":
            return load_prompt(SYSTEM_CITATION_FIRST)
        return load_prompt(SYSTEM_MARKDOWN)

    def _schema(self) -> dict:
        """The constrained-decoding schema; key order drives emission order."""
        if self.config.generation.streaming_method == "citation_first":
            return SEGMENT_SCHEMA_CITATION_FIRST
        return SEGMENT_SCHEMA

    def _gen_options(self) -> dict:
        gen = self.config.generation
        return {
            "top_p": gen.top_p,
            "num_predict": gen.max_tokens,
            "think": gen.think,
        }

    def _messages(
        self, query: str, search_results: list[SearchResult], history_text: str
    ) -> list[dict]:
        return [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": self._build_prompt(query, search_results, history_text)},
        ]

    # -- streaming -------------------------------------------------------------

    async def generate_answer(
        self,
        query: str,
        search_results: list[SearchResult],
        history_text: str = "",
        result: RAGResponse | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream the user-facing answer; optionally fill ``result`` (structured).

        Kept name/positional signature (query, search_results) so the pipeline
        and v1 callers work unchanged; ``history_text`` and ``result`` are
        optional keyword extras for multi-turn + structured capture.
        """
        if self.config.generation.streaming_method in SEGMENTED_METHODS:
            gen = self._stream_segmented(query, search_results, history_text, result)
        else:
            gen = self._stream_markdown(query, search_results, history_text, result)
        async for chunk in gen:
            yield chunk

    async def _stream_segmented(
        self,
        query: str,
        search_results: list[SearchResult],
        history_text: str,
        result: RAGResponse | None,
    ) -> AsyncGenerator[str, None]:
        messages = self._messages(query, search_results, history_text)
        retrieved = {r.record_id: r.record_content for r in search_results}
        parser = SegmentStreamParser()
        formatter = CitationFormatter(
            search_results, style=self.config.generation.citation_style
        )
        inline = formatter.style == "inline"

        raw = ""
        streamed: list[str] = []
        rendered_claims = 0      # claims actually shown to the user
        claim_open = False       # has the current claim emitted any prose yet?
        # citation_first only: a claim's ids arrive *before* its prose, so a claim
        # whose citations are all hallucinated can be suppressed outright rather
        # than shown and then silently stripped of its reference line.
        suppress_claim = False

        async for delta in self.chat_provider.generate(
            messages,
            temperature=self.temperature,
            options=self._gen_options(),
            response_format=self._schema(),
        ):
            raw += delta
            for kind, payload in parser.feed(delta):
                if kind == "segment_start":
                    suppress_claim = False
                    claim_open = False
                elif kind == "citations":
                    # Early validation (citation_first): if the model offered
                    # citations and none of them survive, the claim is ungrounded.
                    offered = [c for c in payload if isinstance(c, dict)]
                    if offered:
                        suppress_claim = not any(
                            validate_citation(o, retrieved).verified_id for o in offered
                        )
                elif kind == "text":
                    if suppress_claim:
                        continue
                    if not claim_open:
                        claim_open = True
                        rendered_claims += 1
                        if rendered_claims > 1:  # blank line between claims
                            streamed.append("\n\n")
                            yield "\n\n"
                    # Prose streams as soon as the model produces it (low TTFT).
                    streamed.append(payload)
                    yield payload
                elif kind == "segment":
                    if suppress_claim or not claim_open:
                        continue  # nothing was shown for this claim
                    segment = validate_segment(payload, retrieved)
                    formatter.register_segment(segment)
                    refline = formatter.render_refline(segment)
                    if refline:
                        # inline markers continue the claim's line; handle-style
                        # reference lines go on their own line.
                        piece = refline if inline else "\n" + refline
                        streamed.append(piece)
                        yield piece

        final = parse_final(raw, retrieved)

        if final.response_type in ("no_answer", "clarify"):
            message = final.message or (
                "The provided feedback does not address that question."
                if final.response_type == "no_answer"
                else "Could you clarify what you'd like to know?"
            )
            streamed.append(message)
            yield message
        else:
            refs = formatter.render_references()
            if refs:
                streamed.append("\n" + refs)
                yield "\n" + refs

        if result is not None:
            result.response_type = final.response_type
            result.segments = final.segments
            result.message = final.message
            result.rendered = "".join(streamed)
            result.raw_citations = final.raw_citations

    # -- multi-turn helpers ----------------------------------------------------

    async def _collect(self, messages: list[dict]) -> str:
        """Run a plain (unstructured, unstreamed-to-user) completion and return
        the full text — used for query rewriting and history summarization."""
        parts: list[str] = []
        async for delta in self.chat_provider.generate(
            messages, temperature=0.1, options={"think": self.config.generation.think}
        ):
            parts.append(delta)
        return "".join(parts).strip()

    async def rewrite_query(self, query: str, history_text: str) -> str:
        """Rewrite a follow-up into a standalone retrieval query using history."""
        if not history_text:
            return query
        messages = [
            {"role": "system", "content": load_prompt(QUERY_REWRITE)},
            {
                "role": "user",
                "content": f"Conversation:\n{history_text}\n\nFollow-up: {query}\n\nStandalone query:",
            },
        ]
        rewritten = await self._collect(messages)
        return rewritten or query

    async def summarize_history(self, running_summary: str, turns) -> str:
        """Fold older turns into an updated running summary (SessionManager hook)."""
        older = "\n".join(
            f"User: {t.user}\nAssistant: {t.assistant}".strip() for t in turns
        )
        messages = [
            {"role": "system", "content": load_prompt(SUMMARIZE_HISTORY)},
            {
                "role": "user",
                "content": f"Existing summary:\n{running_summary or '(none)'}\n\n"
                f"Older turns to fold in:\n{older}\n\nUpdated summary:",
            },
        ]
        return await self._collect(messages)

    async def _stream_markdown(
        self,
        query: str,
        search_results: list[SearchResult],
        history_text: str,
        result: RAGResponse | None,
    ) -> AsyncGenerator[str, None]:
        messages = self._messages(query, search_results, history_text)
        retrieved = {r.record_id: r.record_content for r in search_results}
        raw = ""
        async for delta in self.chat_provider.generate(
            messages,
            temperature=self.temperature,
            options=self._gen_options(),
        ):
            raw += delta
            yield delta

        if result is not None:
            parsed = parse_markdown(raw, retrieved)
            result.response_type = parsed.response_type
            result.segments = parsed.segments
            result.message = parsed.message
            result.rendered = raw
            result.raw_citations = parsed.raw_citations
