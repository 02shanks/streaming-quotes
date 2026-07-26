"""Tests for src.streaming — incremental parsing, validation, formatting."""

import json

from src.models import AnswerSegment, ClaimCitation, RAGResponse, SearchResult
from src.streaming import (
    CitationFormatter,
    SegmentStreamParser,
    is_verbatim_substring,
    parse_final,
    parse_markdown,
    render_response,
    validate_citation,
    validate_segment,
)


def _feed_events(raw: str, size: int) -> list[tuple]:
    parser = SegmentStreamParser()
    out = []
    for i in range(0, len(raw), size):
        out.extend(parser.feed(raw[i : i + size]))
    return out


def _feed_in_chunks(raw: str, size: int) -> list[dict]:
    """Just the completed segment dicts (ignoring text/segment_start events)."""
    return [p for kind, p in _feed_events(raw, size) if kind == "segment"]


def _streamed_text(raw: str, size: int) -> str:
    """Concatenate the incremental decoded text deltas."""
    return "".join(p for kind, p in _feed_events(raw, size) if kind == "text")


SAMPLE = json.dumps(
    {
        "response_type": "answer",
        "segments": [
            {"text": "Users report crashes.", "citations": [{"id": "r1", "quote": "it crashes"}]},
            {"text": "Some love it.", "citations": [{"id": "r2", "quote": "i love it"}]},
        ],
        "message": "",
    }
)


class TestSegmentStreamParser:
    def test_extracts_all_segments_whole(self):
        segs = _feed_in_chunks(SAMPLE, len(SAMPLE))
        assert len(segs) == 2
        assert segs[0]["text"] == "Users report crashes."
        assert segs[1]["citations"][0]["id"] == "r2"

    def test_extracts_segments_char_by_char(self):
        segs = _feed_in_chunks(SAMPLE, 1)
        assert [s["text"] for s in segs] == ["Users report crashes.", "Some love it."]

    def test_extracts_with_odd_chunk_sizes(self):
        for size in (2, 3, 5, 7, 13):
            segs = _feed_in_chunks(SAMPLE, size)
            assert len(segs) == 2, f"chunk size {size}"

    def test_braces_inside_quoted_text_do_not_break_parsing(self):
        raw = json.dumps(
            {
                "response_type": "answer",
                "segments": [
                    {"text": "It printed {error: 403} on screen", "citations": []}
                ],
                "message": "",
            }
        )
        segs = _feed_in_chunks(raw, 4)
        assert len(segs) == 1
        assert "{error: 403}" in segs[0]["text"]

    def test_no_segments_key_yields_nothing(self):
        parser = SegmentStreamParser()
        assert parser.feed('{"response_type": "no_answer",') == []
        assert parser.feed(' "message": "nope", "segments": []}') == []

    def test_streams_text_incrementally(self):
        # The whole point: text arrives before the segment object closes.
        assert _streamed_text(SAMPLE, 1) == "Users report crashes.Some love it."

    def test_text_deltas_precede_segment_event(self):
        events = _feed_events(SAMPLE, 3)
        kinds = [k for k, _ in events]
        # first a segment_start, then at least one text delta, then the segment
        first_seg = kinds.index("segment")
        assert "segment_start" in kinds[:first_seg]
        assert "text" in kinds[:first_seg]

    def test_text_with_escaped_quotes_and_unicode(self):
        raw = json.dumps(
            {
                "response_type": "answer",
                "segments": [{"text": 'He said "hi" — café', "citations": []}],
                "message": "",
            }
        )
        assert _streamed_text(raw, 1) == 'He said "hi" — café'


CITATION_FIRST_SAMPLE = json.dumps(
    {
        "response_type": "answer",
        "segments": [
            {"citations": [{"id": "r1", "quote": "it crashes"}], "text": "Users report crashes."},
            {"citations": [{"id": "r2", "quote": "i love it"}], "text": "Some love it."},
        ],
        "message": "",
    }
)


class TestCitationFirstParsing:
    """The parser is key-order agnostic and emits citations as soon as they close."""

    def test_citations_event_precedes_text_in_citation_first(self):
        events = _feed_events(CITATION_FIRST_SAMPLE, 3)
        kinds = [k for k, _ in events]
        first_citations = kinds.index("citations")
        first_text = kinds.index("text")
        assert first_citations < first_text, "ids must arrive before the prose"

    def test_citations_payload_parsed(self):
        cites = [p for k, p in _feed_events(CITATION_FIRST_SAMPLE, 4) if k == "citations"]
        assert len(cites) == 2
        assert cites[0][0]["id"] == "r1"

    def test_text_still_streams_incrementally(self):
        assert _streamed_text(CITATION_FIRST_SAMPLE, 1) == "Users report crashes.Some love it."

    def test_segments_still_complete(self):
        segs = _feed_in_chunks(CITATION_FIRST_SAMPLE, 5)
        assert [s["text"] for s in segs] == ["Users report crashes.", "Some love it."]

    def test_text_first_order_also_emits_citations_event(self):
        # Same event set for the original key order, just later in the stream.
        kinds = [k for k, _ in _feed_events(SAMPLE, 3)]
        assert "citations" in kinds
        assert kinds.index("text") < kinds.index("citations")

    def test_empty_citations_array(self):
        raw = json.dumps(
            {
                "response_type": "answer",
                "segments": [{"citations": [], "text": "No sources."}],
                "message": "",
            }
        )
        cites = [p for k, p in _feed_events(raw, 2) if k == "citations"]
        assert cites == [[]]


class TestValidation:
    def test_is_verbatim_substring_whitespace_case_tolerant(self):
        assert is_verbatim_substring("It Crashes", "well it   crashes a lot")
        assert not is_verbatim_substring("it crashed", "it crashes")
        assert not is_verbatim_substring("", "anything")

    def test_validate_citation_flags(self):
        retrieved = {"r1": "the app keeps crashing"}
        good = validate_citation({"id": "r1", "quote": "keeps crashing"}, retrieved)
        assert good.verified_id and good.verified_quote
        bad_quote = validate_citation({"id": "r1", "quote": "totally made up"}, retrieved)
        assert bad_quote.verified_id and not bad_quote.verified_quote
        hallucinated = validate_citation({"id": "nope", "quote": "x"}, retrieved)
        assert not hallucinated.verified_id

    def test_validate_segment_drops_hallucinated_ids(self):
        retrieved = {"r1": "real feedback text"}
        seg = validate_segment(
            {
                "text": "claim",
                "citations": [
                    {"id": "r1", "quote": "real feedback"},
                    {"id": "ghost", "quote": "x"},
                ],
            },
            retrieved,
        )
        assert [c.id for c in seg.citations] == ["r1"]


def _seg(text="Users report crashes.", rid="rec-001", quote="it crashes", verified=True):
    return AnswerSegment(
        text=text,
        citations=[
            ClaimCitation(id=rid, quote=quote, verified_id=True, verified_quote=verified)
        ],
    )


class TestInlineStyle:
    """The PROBLEM_STATEMENT format — the default."""

    def test_marker_and_blockquote_under_claim(self):
        fmt = CitationFormatter(style="inline")
        rendered = fmt.render_segment(_seg())
        assert rendered.startswith("Users report crashes. [rec-001]")
        assert '> "it crashes" — rec-001' in rendered

    def test_no_trailing_references_section(self):
        fmt = CitationFormatter(style="inline")
        fmt.render_segment(_seg())
        assert fmt.render_references() == ""

    def test_unverified_quote_omits_blockquote_but_keeps_marker(self):
        fmt = CitationFormatter(style="inline")
        rendered = fmt.render_segment(_seg(verified=False))
        assert "[rec-001]" in rendered
        assert ">" not in rendered

    def test_multi_cite_lists_every_id(self):
        fmt = CitationFormatter(style="inline")
        seg = AnswerSegment(
            text="Claim.",
            citations=[
                ClaimCitation(id="r1", quote="a", verified_id=True, verified_quote=True),
                ClaimCitation(id="r2", quote="b", verified_id=True, verified_quote=True),
            ],
        )
        rendered = fmt.render_segment(seg)
        assert "[r1] [r2]" in rendered
        assert '> "a" — r1' in rendered and '> "b" — r2' in rendered

    def test_no_citations_renders_plain_text(self):
        fmt = CitationFormatter(style="inline")
        assert fmt.render_segment(AnswerSegment(text="Plain.")) == "Plain."


class TestReferencesStyle:
    """The alternative style, selected via config."""

    def test_stable_handles_first_seen_order(self):
        fmt = CitationFormatter(style="references")
        assert fmt.handle("rB") == "S1"
        assert fmt.handle("rA") == "S2"
        assert fmt.handle("rB") == "S1"  # same record keeps its handle

    def test_render_segment_includes_ref_line(self):
        fmt = CitationFormatter(style="references")
        rendered = fmt.render_segment(_seg(rid="r1"))
        assert "Users report crashes." in rendered
        assert "S1" in rendered

    def test_references_section_lists_records(self):
        fmt = CitationFormatter(style="references")
        fmt.render_segment(_seg(rid="rec-xyz", quote="q"))
        refs = fmt.render_references()
        assert "References" in refs
        assert "rec-xyz" in refs
        assert "S1" in refs


class TestParseFinal:
    def test_parses_valid_json(self):
        resp = parse_final(SAMPLE, {"r1": "well it crashes", "r2": "i love it here"})
        assert resp.response_type == "answer"
        assert len(resp.segments) == 2
        assert resp.segments[0].citations[0].verified_quote

    def test_no_answer(self):
        raw = json.dumps({"response_type": "no_answer", "segments": [], "message": "Not covered."})
        resp = parse_final(raw, {})
        assert resp.response_type == "no_answer"
        assert resp.message == "Not covered."

    def test_malformed_json_falls_back_to_text(self):
        resp = parse_final("not json at all", {})
        assert resp.response_type == "answer"
        assert resp.rendered == "not json at all"

    def test_json_wrapped_in_fences(self):
        raw = "```json\n" + SAMPLE + "\n```"
        resp = parse_final(raw, {"r1": "well it crashes", "r2": "i love it here"})
        assert len(resp.segments) == 2


class TestParseMarkdown:
    def test_extracts_citations_and_quotes(self):
        raw = 'Users report crashes [rec-1].\n> "it crashes" — rec-1'
        resp = parse_markdown(raw, {"rec-1": "well it crashes badly"})
        assert resp.segments[0].citations[0].id == "rec-1"
        assert resp.segments[0].citations[0].verified_quote


class TestRenderResponse:
    def _resp(self):
        return RAGResponse(
            response_type="answer",
            segments=[AnswerSegment(text="Claim.", citations=[ClaimCitation(id="r1", quote="q", verified_id=True, verified_quote=True)])],
        )

    def _retrieved(self):
        return [SearchResult(content="s", feedback_summary={}, feedback_record={"id": "r1"}, score=1.0)]

    def test_answer_render_inline_default(self):
        out = render_response(self._resp(), self._retrieved())
        assert "Claim. [r1]" in out
        assert '> "q" — r1' in out
        assert "References" not in out

    def test_answer_render_references_style(self):
        out = render_response(self._resp(), self._retrieved(), style="references")
        assert "Claim." in out and "References" in out

    def test_no_answer_render(self):
        resp = RAGResponse(response_type="no_answer", message="Nothing here.")
        assert render_response(resp, []) == "Nothing here."
