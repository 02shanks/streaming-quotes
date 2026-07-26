"""Streaming, validation, and formatting for the segmented-answer method.

The chosen answer format is a single JSON object (constrained via Ollama's
``format`` schema) whose ``segments`` array carries one claim + its citations
each. Streaming this while keeping TTFT low means we cannot wait for the whole
object — so ``SegmentStreamParser`` incrementally extracts each ``segments[i]``
object the moment it closes, letting the pipeline render that claim (and its
validated citations) immediately.

Validation is *inline and cheap*: an id is valid iff it is in the retrieved set
(a set-membership test) and a quote is valid iff it is a whitespace/case-tolerant
substring of that record's verbatim content. Neither requires buffering the
whole answer, so streaming and TTFT are preserved.

Citations render research-paper style: each claim is followed by a compact
reference line using short handles (``[S1]``, ``[S2]`` ...) rather than raw
UUIDs, and a ``References`` section at the end maps each handle to its
``feedback_record_id``, source, and full verified quote.
"""

from __future__ import annotations

import json
import re

from src.models import AnswerSegment, ClaimCitation, RAGResponse, SearchResult

_CITATION_ITEMS: dict = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "quote": {"type": "string"}},
        "required": ["id"],
    },
}


def _build_schema(citation_first: bool) -> dict:
    """JSON schema handed to Ollama's ``format`` for constrained decoding.

    ``citation_first`` only changes the *key order* inside each segment —
    ``{citations, text}`` instead of ``{text, citations}``. Ollama preserves the
    property order when constraining generation, so this is what makes the model
    emit the ids before the claim's prose.
    """
    segment_props = (
        {"citations": _CITATION_ITEMS, "text": {"type": "string"}}
        if citation_first
        else {"text": {"type": "string"}, "citations": _CITATION_ITEMS}
    )
    required = ["citations", "text"] if citation_first else ["text", "citations"]
    return {
        "type": "object",
        "properties": {
            "response_type": {
                "type": "string",
                "enum": ["answer", "no_answer", "clarify"],
            },
            "segments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": segment_props,
                    "required": required,
                },
            },
            "message": {"type": "string"},
        },
        "required": ["response_type", "segments", "message"],
    }


SEGMENT_SCHEMA: dict = _build_schema(citation_first=False)
SEGMENT_SCHEMA_CITATION_FIRST: dict = _build_schema(citation_first=True)


# ---------------------------------------------------------------------------
# Incremental segment extraction
# ---------------------------------------------------------------------------


# Stream events emitted by SegmentStreamParser.feed():
#   ("segment_start", None) — a new segment object opened
#   ("citations", list)     — the current segment's `citations` array closed
#                             (arrives BEFORE the text in citation_first mode,
#                              so ids can be validated while the prose streams)
#   ("text", str)           — a decoded delta of the current segment's `text`
#   ("segment", dict)       — a segment object completed (full, authoritative)
StreamEvent = tuple


class SegmentStreamParser:
    """Incrementally parses the streaming JSON answer object.

    The key property for TTFT: it emits the current segment's ``text`` field
    **as it streams** (decoded, JSON-escapes resolved), rather than waiting for
    the whole segment object to close. So the user sees prose almost as soon as
    the model produces it; the segment's validated citations follow once the
    object closes. Braces/quotes inside text never confuse it (string/escape
    state is tracked).
    """

    def __init__(self) -> None:
        self._buf = ""
        self._i = 0
        self._in_segments = False
        self._segments_done = False
        self._depth = 0
        self._obj_start: int | None = None
        self._in_str = False
        self._escape = False
        # Incremental `text` field capture (per current segment).
        self._text_raw = ""          # raw (still JSON-escaped) chars of the value
        self._text_emitted = 0       # count of decoded chars already emitted
        self._capturing_text = False # currently inside the text value string
        # Start offset of the current segment's `citations` array (depth 1),
        # used to emit the citations as soon as that array closes.
        self._citations_start: int | None = None

    def feed(self, delta: str) -> list[StreamEvent]:
        self._buf += delta
        events: list[StreamEvent] = []

        if not self._in_segments:
            key = self._buf.find('"segments"')
            if key == -1:
                return events
            bracket = self._buf.find("[", key)
            if bracket == -1:
                return events
            self._in_segments = True
            self._i = bracket + 1

        if self._segments_done:
            return events

        n = len(self._buf)
        while self._i < n:
            ch = self._buf[self._i]

            # --- capturing the text-field value: stream decoded deltas
            if self._capturing_text:
                if self._escape:
                    self._text_raw += ch
                    self._escape = False
                elif ch == "\\":
                    self._text_raw += ch
                    self._escape = True
                elif ch == '"':
                    # value closed
                    self._capturing_text = False
                    self._in_str = False
                    self._flush_text(events, final=True)
                else:
                    self._text_raw += ch
                    self._flush_text(events, final=False)
                self._i += 1
                continue

            # --- generic string skipping (non-text strings: keys, ids, quotes)
            if self._in_str:
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_str = False
                self._i += 1
                continue

            if ch == '"':
                # Is this the start of a `text` value? Detect the `"text"` key
                # immediately preceding a colon just before this quote.
                if self._depth == 1 and self._looks_like_text_value():
                    self._capturing_text = True
                    self._text_raw = ""
                    self._text_emitted = 0
                else:
                    self._in_str = True
            elif ch == "{":
                if self._depth == 0:
                    self._obj_start = self._i
                    self._citations_start = None
                    events.append(("segment_start", None))
                self._depth += 1
            elif ch == "}":
                self._depth -= 1
                if self._depth == 0 and self._obj_start is not None:
                    raw_obj = self._buf[self._obj_start : self._i + 1]
                    try:
                        events.append(("segment", json.loads(raw_obj)))
                    except json.JSONDecodeError:
                        pass
                    self._obj_start = None
            elif ch == "[" and self._depth == 1:
                # The only array inside a segment object is `citations`.
                self._citations_start = self._i
            elif ch == "]" and self._depth == 1 and self._citations_start is not None:
                raw_arr = self._buf[self._citations_start : self._i + 1]
                self._citations_start = None
                try:
                    parsed = json.loads(raw_arr)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, list):
                    events.append(("citations", parsed))
            elif ch == "]" and self._depth == 0:
                self._segments_done = True
                self._i += 1
                break

            self._i += 1

        return events

    def _looks_like_text_value(self) -> bool:
        """True if the quote at self._i opens the value of a `"text":` key."""
        prefix = self._buf[: self._i]
        stripped = prefix.rstrip()
        if not stripped.endswith(":"):
            return False
        before_colon = stripped[:-1].rstrip()
        return before_colon.endswith('"text"')

    def _flush_text(self, events: list, final: bool) -> None:
        """Decode the captured raw text value and emit any new decoded suffix."""
        raw = self._text_raw
        decoded = None
        try:
            decoded = json.loads('"' + raw + '"')
        except json.JSONDecodeError:
            # Incomplete trailing escape (e.g. a lone '\\' or partial '\\uXXXX');
            # back off until it decodes.
            for trim in range(1, 7):
                if trim > len(raw):
                    break
                try:
                    decoded = json.loads('"' + raw[:-trim] + '"')
                    break
                except json.JSONDecodeError:
                    continue
        if decoded is None:
            return
        if len(decoded) > self._text_emitted:
            piece = decoded[self._text_emitted :]
            self._text_emitted = len(decoded)
            if piece:
                events.append(("text", piece))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def is_verbatim_substring(quote: str, source_text: str) -> bool:
    """Whether ``quote`` occurs in ``source_text``, tolerant of whitespace/case only."""
    if not quote or not source_text:
        return False
    return _normalize(quote) in _normalize(source_text)


def validate_citation(
    raw: dict, retrieved_contents: dict[str, str]
) -> ClaimCitation:
    """Validate one raw ``{id, quote}`` dict against the retrieved record set."""
    rid = str(raw.get("id", "")).strip()
    quote = str(raw.get("quote", "") or "")
    verified_id = rid in retrieved_contents
    verified_quote = bool(quote) and is_verbatim_substring(
        quote, retrieved_contents.get(rid, "")
    )
    return ClaimCitation(
        id=rid,
        quote=quote,
        verified_id=verified_id,
        verified_quote=verified_quote,
    )


def validate_segment(raw: dict, retrieved_contents: dict[str, str]) -> AnswerSegment:
    """Validate a raw segment dict; drop citations whose id is hallucinated."""
    text = str(raw.get("text", "") or "").strip()
    citations = [
        validate_citation(c, retrieved_contents)
        for c in raw.get("citations", []) or []
        if isinstance(c, dict)
    ]
    # A hallucinated id (not in the retrieved set) is dropped entirely — never
    # shown to the user — which is the core guarantee of inline validation.
    citations = [c for c in citations if c.verified_id]
    return AnswerSegment(text=text, citations=citations)


# ---------------------------------------------------------------------------
# Formatting (research-paper style handles + references)
# ---------------------------------------------------------------------------


class CitationFormatter:
    """Renders validated citations in one of two styles.

    ``inline`` (default) is the PROBLEM_STATEMENT format: the claim carries
    ``[feedback_record_id]`` markers and each supporting verbatim quote appears
    as a blockquote directly under that claim — no trailing section.

    ``references`` is the compact alternative: ``↳ S1✓ · S2`` handles per claim
    plus one trailing ``References`` section. Handles are assigned in first-seen
    order across the whole answer, so a record keeps one handle even when cited
    by several claims (multi-cite).
    """

    def __init__(
        self,
        retrieved: list[SearchResult] | None = None,
        style: str = "inline",
    ):
        self.style = style
        self._handles: dict[str, str] = {}
        self._meta: dict[str, dict] = {}
        # Seed metadata (source/language) from the retrieved set for the refs.
        for r in retrieved or []:
            self._meta[r.record_id] = {
                "source": r.record_source,
                "language": r.record_language,
            }

    def handle(self, record_id: str) -> str:
        if record_id not in self._handles:
            self._handles[record_id] = f"S{len(self._handles) + 1}"
        return self._handles[record_id]

    def register_segment(self, segment: AnswerSegment) -> None:
        """Assign handles and remember the best verified quote per record."""
        for c in segment.citations:
            self.handle(c.id)
            if c.verified_quote and c.quote and "quote" not in self._meta.get(c.id, {}):
                self._meta.setdefault(c.id, {})["quote"] = c.quote

    def render_refline(self, segment: AnswerSegment) -> str:
        """The citation block that follows one claim, per the configured style."""
        if not segment.citations:
            return ""
        if self.style == "inline":
            return self._render_inline(segment)
        return self._render_handles(segment)

    def _render_inline(self, segment: AnswerSegment) -> str:
        """PROBLEM_STATEMENT format: `[id]` markers, then verbatim blockquotes.

        Returned with a leading space so the markers attach to the claim's last
        sentence, e.g. ``…published sites [rec_abc123].`` followed by
        ``> "…" — rec_abc123`` lines for each verified quote.
        """
        markers = " ".join(f"[{c.id}]" for c in segment.citations)
        lines = [f" {markers}"]
        for c in segment.citations:
            if c.verified_quote and c.quote:
                lines.append(f'> "{c.quote}" — {c.id}')
        return "\n".join(lines)

    def _render_handles(self, segment: AnswerSegment) -> str:
        """Compact ``  ↳ S1✓ · S2`` reference line for one claim."""
        markers = []
        for c in segment.citations:
            h = self.handle(c.id)
            markers.append(f"{h}✓" if c.verified_quote else h)
        return f"  ↳ {' · '.join(markers)}"

    def render_segment(self, segment: AnswerSegment) -> str:
        """Render one claim: its prose followed by its citation block."""
        if not segment.text:
            return ""
        self.register_segment(segment)
        refline = self.render_refline(segment)
        if not refline:
            return segment.text
        # inline markers continue the claim's line (refline starts with a
        # space); handle-style reference lines sit on their own line.
        joiner = "" if self.style == "inline" else "\n"
        return f"{segment.text}{joiner}{refline}"

    def render_references(self) -> str:
        """Trailing References section (``references`` style only).

        The ``inline`` style puts ids and quotes under each claim, so there is
        deliberately no trailing section.
        """
        if self.style == "inline" or not self._handles:
            return ""
        out = ["", "References"]
        for record_id, handle in self._handles.items():
            meta = self._meta.get(record_id, {})
            src = meta.get("source", "unknown")
            quote = meta.get("quote")
            line = f"  [{handle}] {record_id}  ({src})"
            if quote:
                line += f'\n        “{quote}”'
            out.append(line)
        return "\n".join(out)


def render_response(
    resp: RAGResponse, retrieved: list[SearchResult], style: str = "inline"
) -> str:
    """Render a complete RAGResponse to user-facing markdown (used off the
    streaming path, e.g. by the server's non-incremental callers and eval)."""
    if resp.response_type == "no_answer":
        return resp.message or "The provided feedback does not address that question."
    if resp.response_type == "clarify":
        return resp.message or "Could you clarify your question?"

    fmt = CitationFormatter(retrieved, style=style)
    blocks = [fmt.render_segment(seg) for seg in resp.segments]
    blocks = [b for b in blocks if b]
    body = "\n\n".join(blocks)
    refs = fmt.render_references()
    return f"{body}\n{refs}" if refs else body


# ---------------------------------------------------------------------------
# Final authoritative parse (fallback-tolerant)
# ---------------------------------------------------------------------------


_MD_CITATION_RE = re.compile(r"\[([^\[\]\n]{3,80})\]")
_MD_BLOCKQUOTE_RE = re.compile(r'>\s*"(.*?)"\s*—\s*([^\s\n]+)', re.DOTALL)


def parse_markdown(raw: str, retrieved_contents: dict[str, str]) -> RAGResponse:
    """Extract citations/quotes from a markdown-method answer into a RAGResponse.

    The whole answer becomes one segment (markdown prose isn't claim-segmented);
    citations come from ``[id]`` markers and ``> "quote" — id`` blockquotes, each
    validated the same way the segmented path validates. Used only to produce the
    structured record for logging/eval — the user already saw ``raw`` verbatim.
    """
    raw = raw or ""
    quotes = {
        rid.strip(): q.strip() for q, rid in _MD_BLOCKQUOTE_RE.findall(raw)
    }
    citations: list[ClaimCitation] = []
    for rid in _MD_CITATION_RE.findall(raw):
        rid = rid.strip()
        quote = quotes.get(rid, "")
        citations.append(
            ClaimCitation(
                id=rid,
                quote=quote,
                verified_id=rid in retrieved_contents,
                verified_quote=bool(quote)
                and is_verbatim_substring(quote, retrieved_contents.get(rid, "")),
            )
        )
    segment = AnswerSegment(text=raw, citations=citations)
    return RAGResponse(
        response_type="answer",
        segments=[segment],
        message="",
        rendered=raw,
        raw_citations=list(citations),
    )


def parse_final(raw: str, retrieved_contents: dict[str, str]) -> RAGResponse:
    """Parse the complete raw model output into a validated RAGResponse.

    Constrained decoding should yield valid JSON; if it doesn't (e.g. a model
    that can't hold the schema), we fall back to treating the raw text as a
    plain answer so the pipeline degrades gracefully rather than crashing.
    """
    raw = (raw or "").strip()
    obj: dict | None = None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        # Tolerate leading/trailing prose or code fences around the JSON.
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
            except json.JSONDecodeError:
                obj = None

    if not isinstance(obj, dict):
        # Markdown-ish fallback: keep the text, no structured citations.
        return RAGResponse(response_type="answer", segments=[], message="", rendered=raw)

    response_type = obj.get("response_type", "answer")
    if response_type not in ("answer", "no_answer", "clarify"):
        response_type = "answer"
    message = str(obj.get("message", "") or "")

    segments = [
        validate_segment(s, retrieved_contents)
        for s in obj.get("segments", []) or []
        if isinstance(s, dict)
    ]
    # Raw citations (every id/quote the model emitted, validated flags but NOT
    # dropped) — for measuring the model's true grounding/verbatim accuracy.
    raw_citations = [
        validate_citation(c, retrieved_contents)
        for s in obj.get("segments", []) or []
        if isinstance(s, dict)
        for c in (s.get("citations") or [])
        if isinstance(c, dict)
    ]
    segments = [s for s in segments if s.text]

    return RAGResponse(
        response_type=response_type,
        segments=segments,
        message=message,
        raw_citations=raw_citations,
    )
