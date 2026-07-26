"""Tests for src.models — no mocking needed."""

import pytest
from pydantic import ValidationError

from src.models import (
    AnswerSegment,
    ChatTurn,
    ClaimCitation,
    RAGResponse,
    SearchResult,
    SessionState,
)


class TestSearchResult:
    def test_valid_construction(self):
        result = SearchResult(
            content="App crashes on upload",
            feedback_summary={"id": "s1"},
            feedback_record={"id": "r1"},
            score=0.95,
        )
        assert result.content == "App crashes on upload"
        assert result.score == 0.95

    def test_missing_required_field_raises(self):
        with pytest.raises(ValidationError):
            SearchResult(content="text", feedback_summary={}, score=0.5)

    def test_serialization_roundtrip(self):
        original = SearchResult(
            content="slow login",
            feedback_summary={"a": 1},
            feedback_record={"b": 2},
            score=0.8,
        )
        data = original.model_dump()
        restored = SearchResult(**data)
        assert restored == original


class TestSearchResultCitationProperties:
    def test_record_id_from_summary(self, sample_summary_data, sample_record_data):
        result = SearchResult(
            content="x",
            feedback_summary=sample_summary_data,
            feedback_record=sample_record_data,
            score=0.9,
        )
        assert result.record_id == "record-001"

    def test_record_id_falls_back_to_record_own_id(self):
        result = SearchResult(
            content="x",
            feedback_summary={"attributes": {}},
            feedback_record={"id": "raw-record-id"},
            score=0.9,
        )
        assert result.record_id == "raw-record-id"

    def test_record_id_falls_back_to_unknown(self):
        result = SearchResult(
            content="x", feedback_summary={}, feedback_record={}, score=0.9
        )
        assert result.record_id == "unknown"

    def test_record_content_extracts_verbatim_text(self, sample_summary_data, sample_record_data):
        result = SearchResult(
            content="x",
            feedback_summary=sample_summary_data,
            feedback_record=sample_record_data,
            score=0.9,
        )
        assert (
            result.record_content
            == "Every time I upload a photo the app just crashes, so frustrating!"
        )

    def test_record_content_defaults_to_empty_string(self):
        result = SearchResult(
            content="x", feedback_summary={}, feedback_record={}, score=0.9
        )
        assert result.record_content == ""

    def test_record_source_and_language(self, sample_summary_data, sample_record_data):
        result = SearchResult(
            content="x",
            feedback_summary=sample_summary_data,
            feedback_record=sample_record_data,
            score=0.9,
        )
        assert result.record_source == "zendesk"
        assert result.record_language == "en"

    def test_record_source_and_language_default_to_unknown(self):
        result = SearchResult(
            content="x", feedback_summary={}, feedback_record={}, score=0.9
        )
        assert result.record_source == "unknown"
        assert result.record_language == "unknown"


class TestClaimCitation:
    def test_valid_construction(self):
        c = ClaimCitation(id="rec-001", quote="exact text", verified_id=True)
        assert c.id == "rec-001"
        assert c.verified_id is True

    def test_verification_flags_default_false(self):
        c = ClaimCitation(id="rec-001", quote="exact text")
        assert c.verified_id is False
        assert c.verified_quote is False

    def test_quote_optional(self):
        c = ClaimCitation(id="rec-001")
        assert c.quote == ""


class TestRAGResponse:
    def test_default_is_empty_answer(self):
        resp = RAGResponse()
        assert resp.response_type == "answer"
        assert resp.segments == []
        assert resp.message == ""

    def test_answer_with_segments(self):
        resp = RAGResponse(
            response_type="answer",
            segments=[
                AnswerSegment(
                    text="Users report crashes.",
                    citations=[ClaimCitation(id="rec-001", quote="it crashes")],
                )
            ],
        )
        assert len(resp.segments) == 1
        assert resp.segments[0].citations[0].id == "rec-001"

    def test_no_answer_and_clarify_types(self):
        no = RAGResponse(response_type="no_answer", message="Not addressed.")
        clar = RAGResponse(response_type="clarify", message="Which app version?")
        assert no.response_type == "no_answer"
        assert clar.response_type == "clarify"

    def test_invalid_response_type_raises(self):
        with pytest.raises(ValidationError):
            RAGResponse(response_type="banana")

    def test_serialization_roundtrip(self):
        original = RAGResponse(
            response_type="answer",
            segments=[AnswerSegment(text="t", citations=[ClaimCitation(id="r1", quote="q1")])],
            rendered="t [S1]",
        )
        restored = RAGResponse(**original.model_dump())
        assert restored == original


class TestConversationModels:
    def test_chat_turn(self):
        turn = ChatTurn(user="hi", assistant="hello")
        assert turn.user == "hi"
        assert turn.created_at > 0

    def test_session_state_touch_updates_last_active(self):
        s = SessionState(user_id="u1", session_id="s1")
        before = s.last_active
        s.touch()
        assert s.last_active >= before
        assert s.turns == []
        assert s.running_summary == ""
