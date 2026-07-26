"""Pydantic / dataclass models for the RAG system.

Groups:
- Retrieval:  ``SearchResult`` (unchanged shape from v1, with record_* accessors).
- Generation: ``ClaimCitation`` / ``AnswerSegment`` / ``RAGResponse`` — the
  structured, segment-based answer the LLM produces and we validate.
- Conversation: ``ChatTurn`` / ``SessionState`` — multi-turn session memory.
"""

from time import time
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from src.data_utils import (
    extract_feedback_record_id,
    extract_record_content,
    extract_record_language,
    extract_record_source,
)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


class SearchResult(BaseModel):
    """Result from retrieval with full metadata.

    ``content`` is the (indexed/embedded) summary text. ``feedback_summary`` and
    ``feedback_record`` are the raw JSON blobs so downstream consumers keep
    access to every field. ``score`` is the fused/ranking score (higher = more
    relevant); ``rank`` (1-based) is set by the retriever for logging/eval.
    """

    content: str
    feedback_summary: dict[str, Any]
    feedback_record: dict[str, Any]
    score: float
    rank: int = 0

    @property
    def record_id(self) -> str:
        """The feedback_record_id to cite. Falls back to the record's own id."""
        rid = extract_feedback_record_id(self.feedback_summary)
        if rid:
            return rid
        return self.feedback_record.get("id", "unknown")

    @property
    def record_content(self) -> str:
        """Verbatim feedback text — the only material quotes may be drawn from."""
        return extract_record_content(self.feedback_record) or ""

    @property
    def record_source(self) -> str:
        return extract_record_source(self.feedback_record) or "unknown"

    @property
    def record_language(self) -> str:
        return extract_record_language(self.feedback_record) or "unknown"


# ---------------------------------------------------------------------------
# Generation (structured, segment-based answer)
# ---------------------------------------------------------------------------


class ClaimCitation(BaseModel):
    """A single citation attached to a claim.

    ``verified`` is set by the streaming validator: ``id`` must be in the
    retrieved set and (if a quote is present) ``quote`` must be a verbatim
    substring of that record's content.
    """

    id: str
    quote: str = ""
    verified_id: bool = False
    verified_quote: bool = False


class AnswerSegment(BaseModel):
    """One claim of the answer plus its supporting citations."""

    text: str
    citations: list[ClaimCitation] = Field(default_factory=list)


class RAGResponse(BaseModel):
    """The full structured response for one query.

    ``response_type`` mirrors the LLM's decision: a normal grounded answer, a
    refusal (feedback doesn't address the question), or a clarifying question.
    """

    response_type: Literal["answer", "no_answer", "clarify"] = "answer"
    segments: list[AnswerSegment] = Field(default_factory=list)
    message: str = ""
    # Rendered, human-facing markdown (built by the formatter).
    rendered: str = ""
    # Every citation the model emitted, BEFORE hallucinated ones were dropped
    # from `segments` — so evaluation can measure the model's true grounding /
    # verbatim accuracy rather than the (trivially perfect) post-validation view.
    raw_citations: list[ClaimCitation] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Conversation / session memory
# ---------------------------------------------------------------------------


class ChatTurn(BaseModel):
    """One user->assistant exchange in a session."""

    user: str
    assistant: str = ""
    created_at: float = Field(default_factory=time)


class SessionState(BaseModel):
    """Per-(user, session) conversation memory.

    ``turns`` holds recent exchanges verbatim; ``running_summary`` is a compact
    summary of older turns that have rolled out of the verbatim window.
    """

    user_id: str
    session_id: str
    turns: list[ChatTurn] = Field(default_factory=list)
    running_summary: str = ""
    created_at: float = Field(default_factory=time)
    last_active: float = Field(default_factory=time)

    def touch(self) -> None:
        self.last_active = time()
